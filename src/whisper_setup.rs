//! Centralized `whisper.cpp` binary/model discovery and `curl`-based download helpers.
//!
//! Shared across Leonardo desktop apps (PreCut, StoryForge) and CLI pipelines so all tools
//! discover and reuse a single cross-platform cache of `whisper-cli` binaries and GGML models.

use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::{MediaError, Result};
use crate::models::WhisperModelSize;

/// Universal environment variable overriding the `whisper-cli` executable path.
pub const LEONARDO_WHISPER_CLI_ENV: &str = "LEONARDO_WHISPER_CLI";

/// Universal environment variable overriding the Whisper GGML model path or size alias.
pub const LEONARDO_WHISPER_MODEL_ENV: &str = "LEONARDO_WHISPER_MODEL";

/// GitHub Release tag hosting prebuilt `whisper-cli` binaries in `leonardo-core`.
pub const WHISPER_CLI_RELEASE_TAG: &str = "whisper-v1.9.6";

/// Base GitHub Releases download URL for prebuilt `whisper-cli` binaries.
pub const WHISPER_CLI_RELEASE_BASE_URL: &str =
    "https://github.com/samstone86/leonardo-core/releases/download/whisper-v1.9.6";

/// Subprocess poll interval while monitoring an active `curl` download.
const DOWNLOAD_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Minimum interval between progress callback emissions during an active download.
const PROGRESS_EMIT_INTERVAL: Duration = Duration::from_millis(300);

static DOWNLOAD_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Live progress snapshot emitted during a `curl` file download.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgress {
    /// Bytes written to the temporary download file (or final committed file) so far.
    pub downloaded_bytes: u64,
    /// Expected total file size in bytes, if known in advance.
    pub expected_bytes: Option<u64>,
    /// Estimated completion percentage in `0.0..=100.0` (clamped to `0.0..=99.0` while running).
    pub percent: f32,
}

/// Returns the default shared local AppData directory for storing downloaded Leonardo binaries
/// (`<local_app_data>/leonardo/bin`).
pub fn default_shared_bin_dir() -> PathBuf {
    local_app_data_dir()
        .unwrap_or_else(env::temp_dir)
        .join("leonardo")
        .join("bin")
}

/// Returns the default shared local AppData directory for storing downloaded Whisper GGML models
/// (`<local_app_data>/leonardo/whisper-models`).
pub fn default_shared_models_dir() -> PathBuf {
    local_app_data_dir()
        .unwrap_or_else(env::temp_dir)
        .join("leonardo")
        .join("whisper-models")
}

/// Returns the deduplicated, ordered list of default directories searched for `whisper-cli` /
/// `whisper-main`:
/// 1. Sibling directory of the running executable
/// 2. `<local_app_data>/leonardo/bin`
/// 3. `<local_app_data>/leonardo-storyforge/bin`
/// 4. `<roaming_app_data>/de.leonardostoryforge.tool/bin`
/// 5. `<local_app_data>/leonardo-precut/bin`
/// 6. `<roaming_app_data>/de.leonardoprecut.tool/bin`
pub fn default_whisper_bin_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(exe_dir) = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    {
        push_unique(&mut dirs, exe_dir);
    }

    let local = local_app_data_dir();
    let roaming = roaming_app_data_dir();

    if let Some(ref base) = local {
        push_unique(&mut dirs, base.join("leonardo").join("bin"));
        push_unique(&mut dirs, base.join("leonardo-storyforge").join("bin"));
    }
    if let Some(ref base) = roaming {
        push_unique(
            &mut dirs,
            base.join("de.leonardostoryforge.tool").join("bin"),
        );
    }
    if let Some(ref base) = local {
        push_unique(&mut dirs, base.join("leonardo-precut").join("bin"));
    }
    if let Some(ref base) = roaming {
        push_unique(&mut dirs, base.join("de.leonardoprecut.tool").join("bin"));
    }

    dirs
}

/// Returns the deduplicated, ordered list of default directories searched for Whisper GGML models:
/// 1. `<local_app_data>/leonardo/whisper-models`
/// 2. `<local_app_data>/leonardo-storyforge/whisper-models`
/// 3. `<roaming_app_data>/de.leonardostoryforge.tool/whisper-models`
/// 4. `<local_app_data>/leonardo-precut/whisper-models`
/// 5. `<roaming_app_data>/de.leonardoprecut.tool/whisper-models`
pub fn default_whisper_model_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let local = local_app_data_dir();
    let roaming = roaming_app_data_dir();

    if let Some(ref base) = local {
        push_unique(&mut dirs, base.join("leonardo").join("whisper-models"));
        push_unique(
            &mut dirs,
            base.join("leonardo-storyforge").join("whisper-models"),
        );
    }
    if let Some(ref base) = roaming {
        push_unique(
            &mut dirs,
            base.join("de.leonardostoryforge.tool")
                .join("whisper-models"),
        );
    }
    if let Some(ref base) = local {
        push_unique(
            &mut dirs,
            base.join("leonardo-precut").join("whisper-models"),
        );
    }
    if let Some(ref base) = roaming {
        push_unique(
            &mut dirs,
            base.join("de.leonardoprecut.tool").join("whisper-models"),
        );
    }

    dirs
}

/// Parses a model size label (`"tiny"`, `"base"`, `"small"`) or canonical GGML filename
/// (`"ggml-tiny.bin"`, `"ggml-base.bin"`, `"ggml-small.bin"`) case-insensitively.
pub fn parse_whisper_model_size(raw: &str) -> Option<WhisperModelSize> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "tiny" | "ggml-tiny.bin" => Some(WhisperModelSize::Tiny),
        "base" | "ggml-base.bin" => Some(WhisperModelSize::Base),
        "small" | "ggml-small.bin" => Some(WhisperModelSize::Small),
        _ => None,
    }
}

/// Returns the canonical lowercase string label (`"tiny"`, `"base"`, `"small"`) for `size`.
pub const fn whisper_model_size_label(size: WhisperModelSize) -> &'static str {
    match size {
        WhisperModelSize::Tiny => "tiny",
        WhisperModelSize::Base => "base",
        WhisperModelSize::Small => "small",
    }
}

/// Resolves the `whisper-cli` (or legacy `whisper-main`) executable path.
///
/// Resolution order:
/// 1. `env_names` in order (plus [`LEONARDO_WHISPER_CLI_ENV`] if not already present)
/// 2. `extra_bin_dirs` (exact names and target-triple suffixed `whisper-cli-<triple>[.exe]`)
/// 3. System `PATH` (`whisper-cli`, then `whisper-main`)
/// 4. [`default_whisper_bin_dirs()`] (exact names and target-triple suffixed binaries)
pub fn resolve_whisper_cli(env_names: &[&str], extra_bin_dirs: &[PathBuf]) -> Option<PathBuf> {
    let mut env_values: Vec<Option<String>> =
        env_names.iter().map(|name| env::var(name).ok()).collect();
    if !env_names.contains(&LEONARDO_WHISPER_CLI_ENV) {
        env_values.push(env::var(LEONARDO_WHISPER_CLI_ENV).ok());
    }
    let env_refs: Vec<Option<&str>> = env_values.iter().map(Option::as_deref).collect();
    let fallback_dirs = default_whisper_bin_dirs();

    resolve_whisper_cli_with_env(&env_refs, extra_bin_dirs, &fallback_dirs, true)
}

/// Pure, testable helper behind [`resolve_whisper_cli`].
///
/// Resolution order:
/// 1. First non-empty path in `env_values` pointing to an existing file
/// 2. `extra_bin_dirs` (`whisper-cli` then `whisper-main`, including target-triple suffixes)
/// 3. System `PATH` (`whisper-cli` then `whisper-main`) when `search_system_path` is `true`
/// 4. `fallback_dirs` (`whisper-cli` then `whisper-main`, including target-triple suffixes)
pub fn resolve_whisper_cli_with_env(
    env_values: &[Option<&str>],
    extra_bin_dirs: &[PathBuf],
    fallback_dirs: &[PathBuf],
    search_system_path: bool,
) -> Option<PathBuf> {
    for value in env_values {
        if let Some(path) = value
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .filter(|p| p.is_file())
        {
            return Some(path);
        }
    }

    if let Some(found) = find_whisper_in_dirs(extra_bin_dirs) {
        return Some(found);
    }

    if search_system_path {
        if let Some(found) =
            find_in_system_path("whisper-cli").or_else(|| find_in_system_path("whisper-main"))
        {
            return Some(found);
        }
    }

    find_whisper_in_dirs(fallback_dirs)
}

/// Resolves a Whisper GGML model file and inferred [`WhisperModelSize`].
///
/// Resolution order:
/// 1. Explicit `model_arg` (direct file path or size alias searched in `extra_dirs` +
///    [`default_whisper_model_dirs()`])
/// 2. First non-empty environment variable in `env_names` (plus [`LEONARDO_WHISPER_MODEL_ENV`]
///    if not already present)
/// 3. First available model in `[Base, Small, Tiny]` order across `extra_dirs` +
///    [`default_whisper_model_dirs()`]
pub fn resolve_whisper_model(
    model_arg: Option<&str>,
    env_names: &[&str],
    extra_dirs: &[PathBuf],
) -> Result<(PathBuf, WhisperModelSize)> {
    let env_override = first_non_empty_env(env_names, LEONARDO_WHISPER_MODEL_ENV);
    let search_dirs = merged_model_dirs(extra_dirs);
    resolve_whisper_model_with_env(model_arg, env_override.as_deref(), &search_dirs)
}

/// Pure, testable helper behind [`resolve_whisper_model`] that only inspects `search_dirs`.
///
/// Returns [`MediaError::InvalidInput`] with a descriptive message when the requested or fallback
/// Whisper GGML model cannot be located.
pub fn resolve_whisper_model_with_env(
    model_arg: Option<&str>,
    env_override: Option<&str>,
    search_dirs: &[PathBuf],
) -> Result<(PathBuf, WhisperModelSize)> {
    let effective_spec = model_arg
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| env_override.map(str::trim).filter(|s| !s.is_empty()));

    if let Some(spec) = effective_spec {
        let direct = Path::new(spec);
        if direct.is_file() {
            let inferred = infer_model_size_from_path(direct).unwrap_or(WhisperModelSize::Base);
            return Ok((direct.to_path_buf(), inferred));
        }

        if let Some(size) = parse_whisper_model_size(spec) {
            if let Some(found) = find_model_in_dirs(size, search_dirs) {
                return Ok((found, size));
            }
            return Err(MediaError::InvalidInput(format!(
                "Whisper model '{}' ({}) not found in searched directories: {}",
                spec,
                size.file_name(),
                format_dirs(search_dirs)
            )));
        }

        return Err(MediaError::InvalidInput(format!(
            "Whisper model path '{spec}' does not exist and is not a recognized size (tiny|base|small)"
        )));
    }

    for size in [
        WhisperModelSize::Base,
        WhisperModelSize::Small,
        WhisperModelSize::Tiny,
    ] {
        if let Some(found) = find_model_in_dirs(size, search_dirs) {
            return Ok((found, size));
        }
    }

    Err(MediaError::InvalidInput(format!(
        "No Whisper GGML model (ggml-base.bin / ggml-small.bin / ggml-tiny.bin) found in: {}",
        format_dirs(search_dirs)
    )))
}

/// Lists all installed (non-empty) Whisper GGML models found across `extra_dirs` and
/// [`default_whisper_model_dirs()`], deduplicated in `[Tiny, Base, Small]` order.
pub fn list_installed_whisper_models(extra_dirs: &[PathBuf]) -> Vec<WhisperModelSize> {
    let search_dirs = merged_model_dirs(extra_dirs);
    list_installed_whisper_models_in_dirs(&search_dirs)
}

/// Pure helper listing non-empty Whisper GGML models found within `search_dirs` in
/// `[Tiny, Base, Small]` order.
pub fn list_installed_whisper_models_in_dirs(search_dirs: &[PathBuf]) -> Vec<WhisperModelSize> {
    [
        WhisperModelSize::Tiny,
        WhisperModelSize::Base,
        WhisperModelSize::Small,
    ]
    .into_iter()
    .filter(|size| find_model_in_dirs(*size, search_dirs).is_some())
    .collect()
}

/// Returns the GitHub release asset filename for the current OS and CPU architecture,
/// or `None` if no prebuilt `whisper-cli` binary is published for this target.
pub fn whisper_release_asset_name() -> Option<&'static str> {
    whisper_release_asset_name_for(env::consts::OS, env::consts::ARCH)
}

/// Pure helper mapping `(os, arch)` (using `std::env::consts::{OS, ARCH}` values) to the
/// corresponding prebuilt `whisper-cli` release asset filename.
pub fn whisper_release_asset_name_for(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("windows", "x86_64") => Some("whisper-cli-windows-x64.exe"),
        ("macos", "aarch64") => Some("whisper-cli-macos-arm64"),
        ("macos", "x86_64") => Some("whisper-cli-macos-x64"),
        _ => None,
    }
}

/// Downloads `url` to `dest_path` using `curl` with a unique temporary `.part` file,
/// throttled live progress updates, non-empty validation, atomic commit, and cooperative
/// cancellation via `cancel`.
pub fn download_file_with_curl<F>(
    url: &str,
    dest_path: &Path,
    expected_bytes: Option<u64>,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<()>
where
    F: FnMut(DownloadProgress),
{
    if cancel.load(Ordering::SeqCst) {
        return Err(MediaError::Cancelled);
    }

    if let Some(parent) = dest_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|err| MediaError::io(parent, err))?;
        }
    }

    let tmp_path = temp_part_path(dest_path);
    let _ = fs::remove_file(&tmp_path);

    let mut cmd = Command::new("curl");
    cmd.args(["-fL", "--retry", "2", "--silent", "--show-error", "-o"])
        .arg(&tmp_path)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd.spawn().map_err(|err| MediaError::io(dest_path, err))?;

    let stderr_handle = child.stderr.take().map(|mut stderr| {
        thread::spawn(move || {
            let mut buf = String::new();
            let _ = stderr.read_to_string(&mut buf);
            buf
        })
    });

    let mut last_progress_emit = Instant::now();

    let status = loop {
        if cancel.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(handle) = stderr_handle {
                let _ = handle.join();
            }
            let _ = fs::remove_file(&tmp_path);
            return Err(MediaError::Cancelled);
        }

        match child.try_wait() {
            Ok(Some(exit_status)) => break exit_status,
            Ok(None) => {
                if last_progress_emit.elapsed() >= PROGRESS_EMIT_INTERVAL {
                    let downloaded_bytes = file_len(&tmp_path);
                    let percent = compute_download_percent(downloaded_bytes, expected_bytes, false);
                    on_progress(DownloadProgress {
                        downloaded_bytes,
                        expected_bytes,
                        percent,
                    });
                    last_progress_emit = Instant::now();
                }
                thread::sleep(DOWNLOAD_POLL_INTERVAL);
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(handle) = stderr_handle {
                    let _ = handle.join();
                }
                let _ = fs::remove_file(&tmp_path);
                return Err(MediaError::io(dest_path, err));
            }
        }
    };

    let stderr_text = stderr_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();

    if !status.success() {
        let _ = fs::remove_file(&tmp_path);
        let detail = stderr_text.trim();
        let message = if detail.is_empty() {
            format!("curl download from '{url}' failed (exit status: {status})")
        } else {
            format!("curl download from '{url}' failed: {detail}")
        };
        return Err(MediaError::io(dest_path, std::io::Error::other(message)));
    }

    let final_bytes = file_len(&tmp_path);
    if final_bytes == 0 {
        let _ = fs::remove_file(&tmp_path);
        return Err(MediaError::io(
            dest_path,
            std::io::Error::other(format!("Downloaded file from '{url}' is empty or missing")),
        ));
    }

    commit_temp_file(&tmp_path, dest_path)?;

    on_progress(DownloadProgress {
        downloaded_bytes: final_bytes,
        expected_bytes,
        percent: 100.0,
    });

    Ok(())
}

/// Downloads a Whisper GGML model (`tiny` | `base` | `small`) into `target_dir` with live
/// progress updates and cooperative cancellation.
///
/// Skips downloading when the target file is already present and non-empty unless `force` is `true`.
pub fn download_whisper_model_with_progress<F>(
    model: WhisperModelSize,
    target_dir: &Path,
    force: bool,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<PathBuf>
where
    F: FnMut(DownloadProgress),
{
    if cancel.load(Ordering::SeqCst) {
        return Err(MediaError::Cancelled);
    }

    fs::create_dir_all(target_dir).map_err(|err| MediaError::io(target_dir, err))?;
    let dest_path = target_dir.join(model.file_name());
    let expected_bytes = Some(u64::from(model.approx_size_mb()) * 1024 * 1024);

    if !force {
        let existing_bytes = file_len(&dest_path);
        if existing_bytes > 0 {
            on_progress(DownloadProgress {
                downloaded_bytes: existing_bytes,
                expected_bytes,
                percent: 100.0,
            });
            return Ok(dest_path);
        }
    }

    download_file_with_curl(
        model.download_url(),
        &dest_path,
        expected_bytes,
        cancel,
        on_progress,
    )?;

    Ok(dest_path)
}

/// Downloads the prebuilt `whisper-cli` binary for the current platform from
/// [`WHISPER_CLI_RELEASE_BASE_URL`] into `target_dir` (`whisper-cli[.exe]`) with live progress
/// updates and cooperative cancellation.
///
/// Sets executable permissions (`0o755`) on Unix and skips downloading when the target binary
/// is already present and non-empty unless `force` is `true`.
pub fn download_whisper_binary_with_progress<F>(
    target_dir: &Path,
    force: bool,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<PathBuf>
where
    F: FnMut(DownloadProgress),
{
    if cancel.load(Ordering::SeqCst) {
        return Err(MediaError::Cancelled);
    }

    let asset = whisper_release_asset_name().ok_or_else(|| {
        MediaError::InvalidInput(format!(
            "No prebuilt whisper-cli binary available for {}/{}. Install whisper.cpp manually and place whisper-cli on PATH or set {LEONARDO_WHISPER_CLI_ENV}.",
            env::consts::OS,
            env::consts::ARCH,
        ))
    })?;

    fs::create_dir_all(target_dir).map_err(|err| MediaError::io(target_dir, err))?;
    let bin_name = if cfg!(windows) {
        "whisper-cli.exe"
    } else {
        "whisper-cli"
    };
    let dest_path = target_dir.join(bin_name);

    if !force {
        let existing_bytes = file_len(&dest_path);
        if existing_bytes > 0 {
            on_progress(DownloadProgress {
                downloaded_bytes: existing_bytes,
                expected_bytes: None,
                percent: 100.0,
            });
            return Ok(dest_path);
        }
    }

    let url = format!("{WHISPER_CLI_RELEASE_BASE_URL}/{asset}");
    download_file_with_curl(&url, &dest_path, None, cancel, on_progress)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o755);
        fs::set_permissions(&dest_path, perms).map_err(|err| MediaError::io(&dest_path, err))?;
    }

    Ok(dest_path)
}

fn merged_model_dirs(extra_dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for dir in extra_dirs {
        push_unique(&mut dirs, dir.clone());
    }
    for dir in default_whisper_model_dirs() {
        push_unique(&mut dirs, dir);
    }
    dirs
}

fn first_non_empty_env(env_names: &[&str], fallback_env: &str) -> Option<String> {
    for name in env_names {
        if let Ok(val) = env::var(name) {
            if !val.trim().is_empty() {
                return Some(val);
            }
        }
    }
    if !env_names.contains(&fallback_env) {
        if let Ok(val) = env::var(fallback_env) {
            if !val.trim().is_empty() {
                return Some(val);
            }
        }
    }
    None
}

fn find_whisper_in_dirs(dirs: &[PathBuf]) -> Option<PathBuf> {
    find_binary_in_dirs(dirs, "whisper-cli").or_else(|| find_binary_in_dirs(dirs, "whisper-main"))
}

fn find_binary_in_dirs(dirs: &[PathBuf], base_name: &str) -> Option<PathBuf> {
    #[cfg(windows)]
    let candidates = [
        format!("{base_name}.exe"),
        format!("{base_name}-x86_64-pc-windows-msvc.exe"),
        base_name.to_string(),
    ];
    #[cfg(not(windows))]
    let candidates = [base_name.to_string()];

    for dir in dirs {
        for name in &candidates {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        if let Some(prefixed) = find_prefixed_binary_in_dir(dir, base_name) {
            return Some(prefixed);
        }
    }
    None
}

fn find_prefixed_binary_in_dir(dir: &Path, base_name: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let prefix = format!("{base_name}-");
    let mut matches = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !file_name.starts_with(&prefix) {
            continue;
        }
        let matches_ext = if cfg!(windows) {
            file_name.to_ascii_lowercase().ends_with(".exe")
        } else {
            !file_name.ends_with(".part")
                && !file_name.ends_with(".tmp")
                && !file_name.ends_with(".bak")
        };
        if matches_ext {
            matches.push(path);
        }
    }

    matches.sort();
    matches.into_iter().next()
}

fn find_in_system_path(base_name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    #[cfg(windows)]
    let candidates = [format!("{base_name}.exe"), base_name.to_string()];
    #[cfg(not(windows))]
    let candidates = [base_name.to_string()];

    for dir in env::split_paths(&path_var) {
        for name in &candidates {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn find_model_in_dirs(size: WhisperModelSize, dirs: &[PathBuf]) -> Option<PathBuf> {
    let file_name = size.file_name();
    for dir in dirs {
        let candidate = dir.join(file_name);
        if is_non_empty_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn infer_model_size_from_path(path: &Path) -> Option<WhisperModelSize> {
    let file_name = path.file_name()?.to_str()?.to_ascii_lowercase();
    if file_name.contains("tiny") {
        Some(WhisperModelSize::Tiny)
    } else if file_name.contains("small") {
        Some(WhisperModelSize::Small)
    } else if file_name.contains("base") {
        Some(WhisperModelSize::Base)
    } else {
        None
    }
}

fn compute_download_percent(
    downloaded_bytes: u64,
    expected_bytes: Option<u64>,
    completed: bool,
) -> f32 {
    if completed {
        return 100.0;
    }
    match expected_bytes {
        Some(expected) if expected > 0 => {
            ((downloaded_bytes as f64 / expected as f64) * 100.0).clamp(0.0, 99.0) as f32
        }
        _ => 0.0,
    }
}

fn temp_part_path(dest_path: &Path) -> PathBuf {
    let parent = dest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = dest_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("download");
    let pid = std::process::id();
    let seq = DOWNLOAD_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".{file_name}.{pid}.{seq}.part"))
}

fn commit_temp_file(tmp_path: &Path, dest_path: &Path) -> Result<()> {
    match fs::rename(tmp_path, dest_path) {
        Ok(()) => Ok(()),
        Err(_first_err) if dest_path.exists() => {
            let _ = fs::remove_file(dest_path);
            fs::rename(tmp_path, dest_path).map_err(|err| {
                let _ = fs::remove_file(tmp_path);
                MediaError::io(dest_path, err)
            })
        }
        Err(err) => {
            let _ = fs::remove_file(tmp_path);
            Err(MediaError::io(dest_path, err))
        }
    }
}

fn file_len(path: &Path) -> u64 {
    fs::metadata(path)
        .map(|meta| if meta.is_file() { meta.len() } else { 0 })
        .unwrap_or(0)
}

fn is_non_empty_file(path: &Path) -> bool {
    file_len(path) > 0
}

fn push_unique(dirs: &mut Vec<PathBuf>, dir: PathBuf) {
    if !dirs.contains(&dir) {
        dirs.push(dir);
    }
}

fn format_dirs(dirs: &[PathBuf]) -> String {
    if dirs.is_empty() {
        return "<none>".to_string();
    }
    dirs.iter()
        .map(|d| d.display().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn local_app_data_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .or_else(|| env::var_os("APPDATA").filter(|v| !v.is_empty()))
            .map(PathBuf::from)
    }
    #[cfg(target_os = "macos")]
    {
        env::var_os("HOME").filter(|v| !v.is_empty()).map(|home| {
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
        })
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        env::var_os("XDG_DATA_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                env::var_os("HOME")
                    .filter(|v| !v.is_empty())
                    .map(|home| PathBuf::from(home).join(".local").join("share"))
            })
    }
}

fn roaming_app_data_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        env::var_os("APPDATA")
            .filter(|v| !v.is_empty())
            .or_else(|| env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()))
            .map(PathBuf::from)
    }
    #[cfg(not(target_os = "windows"))]
    {
        local_app_data_dir()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "leonardo_core_whisper_setup_{label}_{}_{}",
                std::process::id(),
                seq
            ));
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self { path: dir }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn constants_match_expected_values() {
        assert_eq!(LEONARDO_WHISPER_CLI_ENV, "LEONARDO_WHISPER_CLI");
        assert_eq!(LEONARDO_WHISPER_MODEL_ENV, "LEONARDO_WHISPER_MODEL");
        assert_eq!(WHISPER_CLI_RELEASE_TAG, "whisper-v1.9.6");
        assert_eq!(
            WHISPER_CLI_RELEASE_BASE_URL,
            "https://github.com/samstone86/leonardo-core/releases/download/whisper-v1.9.6"
        );
    }

    #[test]
    fn parse_and_format_whisper_model_sizes() {
        assert_eq!(
            parse_whisper_model_size("tiny"),
            Some(WhisperModelSize::Tiny)
        );
        assert_eq!(
            parse_whisper_model_size("  GGML-TINY.BIN "),
            Some(WhisperModelSize::Tiny)
        );
        assert_eq!(
            parse_whisper_model_size("BASE"),
            Some(WhisperModelSize::Base)
        );
        assert_eq!(
            parse_whisper_model_size("ggml-base.bin"),
            Some(WhisperModelSize::Base)
        );
        assert_eq!(
            parse_whisper_model_size("Small"),
            Some(WhisperModelSize::Small)
        );
        assert_eq!(
            parse_whisper_model_size("ggml-small.bin"),
            Some(WhisperModelSize::Small)
        );
        assert_eq!(parse_whisper_model_size("large"), None);
        assert_eq!(parse_whisper_model_size(""), None);

        assert_eq!(whisper_model_size_label(WhisperModelSize::Tiny), "tiny");
        assert_eq!(whisper_model_size_label(WhisperModelSize::Base), "base");
        assert_eq!(whisper_model_size_label(WhisperModelSize::Small), "small");
    }

    #[test]
    fn default_shared_and_search_dirs_include_expected_ordered_paths() {
        assert!(default_shared_bin_dir().ends_with(Path::new("leonardo").join("bin")));
        assert!(default_shared_models_dir().ends_with(Path::new("leonardo").join("whisper-models")));

        let bin_dirs = default_whisper_bin_dirs();
        if let Some(exe_dir) = env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
        {
            assert_eq!(bin_dirs.first(), Some(&exe_dir));
        }
        let bin_pos = |app: &str| {
            bin_dirs
                .iter()
                .position(|d| d.ends_with(Path::new(app).join("bin")))
        };
        let p_leonardo = bin_pos("leonardo").expect("leonardo bin dir");
        let p_sf = bin_pos("leonardo-storyforge").expect("storyforge bin dir");
        let p_sf_tauri = bin_pos("de.leonardostoryforge.tool").expect("storyforge tauri bin dir");
        let p_pc = bin_pos("leonardo-precut").expect("precut bin dir");
        let p_pc_tauri = bin_pos("de.leonardoprecut.tool").expect("precut tauri bin dir");
        assert!(p_leonardo < p_sf);
        assert!(p_sf < p_sf_tauri);
        assert!(p_sf_tauri < p_pc);
        assert!(p_pc < p_pc_tauri);

        let model_dirs = default_whisper_model_dirs();
        let model_pos = |app: &str| {
            model_dirs
                .iter()
                .position(|d| d.ends_with(Path::new(app).join("whisper-models")))
        };
        let m_leonardo = model_pos("leonardo").expect("leonardo models dir");
        let m_sf = model_pos("leonardo-storyforge").expect("storyforge models dir");
        let m_sf_tauri =
            model_pos("de.leonardostoryforge.tool").expect("storyforge tauri models dir");
        let m_pc = model_pos("leonardo-precut").expect("precut models dir");
        let m_pc_tauri = model_pos("de.leonardoprecut.tool").expect("precut tauri models dir");
        assert!(m_leonardo < m_sf);
        assert!(m_sf < m_sf_tauri);
        assert!(m_sf_tauri < m_pc);
        assert!(m_pc < m_pc_tauri);

        // Verify deduplication on both lists.
        let mut unique_bins = bin_dirs.clone();
        unique_bins.sort();
        unique_bins.dedup();
        assert_eq!(unique_bins.len(), bin_dirs.len());

        let mut unique_models = model_dirs.clone();
        unique_models.sort();
        unique_models.dedup();
        assert_eq!(unique_models.len(), model_dirs.len());
    }

    #[test]
    fn resolve_whisper_cli_with_env_honors_env_precedence_and_fallbacks() {
        let env_dir = TempDirGuard::new("cli_env");
        let extra_dir = TempDirGuard::new("cli_extra");
        let fallback_dir = TempDirGuard::new("cli_fallback");

        let env_first = env_dir.path().join("first-whisper");
        let env_second = env_dir.path().join("second-whisper");
        fs::write(&env_first, b"bin1").expect("write env_first");
        fs::write(&env_second, b"bin2").expect("write env_second");

        let extra_cli = extra_dir.path().join(if cfg!(windows) {
            "whisper-cli.exe"
        } else {
            "whisper-cli"
        });
        fs::write(&extra_cli, b"extra").expect("write extra_cli");

        let fallback_cli = fallback_dir.path().join(if cfg!(windows) {
            "whisper-cli.exe"
        } else {
            "whisper-cli"
        });
        fs::write(&fallback_cli, b"fallback").expect("write fallback_cli");

        let env_first_str = env_first.to_string_lossy().to_string();
        let env_second_str = env_second.to_string_lossy().to_string();
        let extra_slice = [extra_dir.path().to_path_buf()];
        let fallback_slice = [fallback_dir.path().to_path_buf()];

        // 1. First valid env var wins over second env var and dirs.
        let found = resolve_whisper_cli_with_env(
            &[Some(&env_first_str), Some(&env_second_str)],
            &extra_slice,
            &fallback_slice,
            false,
        );
        assert_eq!(found, Some(env_first));

        // 2. Empty/missing env entries fall through to next valid env entry.
        let found = resolve_whisper_cli_with_env(
            &[
                None,
                Some("   "),
                Some("/no/such/file"),
                Some(&env_second_str),
            ],
            &extra_slice,
            &fallback_slice,
            false,
        );
        assert_eq!(found, Some(env_second));

        // 3. When no env entry matches, extra_bin_dirs wins over fallback_dirs.
        let found = resolve_whisper_cli_with_env(&[None], &extra_slice, &fallback_slice, false);
        assert_eq!(found, Some(extra_cli));

        // 4. When extra_bin_dirs is empty, fallback_dirs is used.
        let found = resolve_whisper_cli_with_env(&[None], &[], &fallback_slice, false);
        assert_eq!(found, Some(fallback_cli));

        // 5. Nothing found returns None.
        let found = resolve_whisper_cli_with_env(&[None], &[], &[], false);
        assert_eq!(found, None);
    }

    #[test]
    fn resolve_whisper_cli_supports_target_triple_suffix_and_whisper_main() {
        let dir = TempDirGuard::new("cli_suffix");
        let extra = [dir.path().to_path_buf()];

        // Ignore .part / .tmp artifacts.
        let part_name = if cfg!(windows) {
            "whisper-cli-x86_64-pc-windows-msvc.exe.part"
        } else {
            "whisper-cli-aarch64-apple-darwin.part"
        };
        fs::write(dir.path().join(part_name), b"partial").expect("write part");
        assert_eq!(resolve_whisper_cli_with_env(&[], &extra, &[], false), None);

        // Target-triple suffixed whisper-cli is discovered.
        let suffixed_name = if cfg!(windows) {
            "whisper-cli-x86_64-pc-windows-msvc.exe"
        } else {
            "whisper-cli-aarch64-apple-darwin"
        };
        let suffixed_path = dir.path().join(suffixed_name);
        fs::write(&suffixed_path, b"bin").expect("write suffixed");
        assert_eq!(
            resolve_whisper_cli_with_env(&[], &extra, &[], false),
            Some(suffixed_path)
        );

        // Plain whisper-cli takes precedence over suffixed.
        let plain_name = if cfg!(windows) {
            "whisper-cli.exe"
        } else {
            "whisper-cli"
        };
        let plain_path = dir.path().join(plain_name);
        fs::write(&plain_path, b"bin").expect("write plain");
        assert_eq!(
            resolve_whisper_cli_with_env(&[], &extra, &[], false),
            Some(plain_path)
        );

        // Falls back to whisper-main when whisper-cli is absent.
        let main_dir = TempDirGuard::new("cli_main");
        let main_name = if cfg!(windows) {
            "whisper-main.exe"
        } else {
            "whisper-main"
        };
        let main_path = main_dir.path().join(main_name);
        fs::write(&main_path, b"bin").expect("write main");
        assert_eq!(
            resolve_whisper_cli_with_env(&[], &[main_dir.path().to_path_buf()], &[], false),
            Some(main_path)
        );
    }

    #[test]
    fn resolve_whisper_model_with_env_handles_direct_env_size_and_fallback() {
        let dir = TempDirGuard::new("model_resolve");
        let direct_model = dir.path().join("custom-small.bin");
        let tiny_model = dir.path().join("ggml-tiny.bin");
        let base_model = dir.path().join("ggml-base.bin");
        fs::write(&direct_model, b"small-data").expect("write direct");
        fs::write(&tiny_model, b"tiny-data").expect("write tiny");
        fs::write(&base_model, b"base-data").expect("write base");

        let dirs = [dir.path().to_path_buf()];
        let direct_str = direct_model.to_string_lossy().to_string();

        // Explicit direct path beats env override.
        let (path, size) = resolve_whisper_model_with_env(Some(&direct_str), Some("tiny"), &dirs)
            .expect("direct path");
        assert_eq!(path, direct_model);
        assert_eq!(size, WhisperModelSize::Small);

        // Env override used when model_arg is None or blank.
        let (path, size) =
            resolve_whisper_model_with_env(Some("  "), Some("tiny"), &dirs).expect("env size");
        assert_eq!(path, tiny_model);
        assert_eq!(size, WhisperModelSize::Tiny);

        // Default fallback picks Base before Small and Tiny.
        let (path, size) =
            resolve_whisper_model_with_env(None, None, &dirs).expect("default fallback");
        assert_eq!(path, base_model);
        assert_eq!(size, WhisperModelSize::Base);

        // Missing requested size yields MediaError::InvalidInput.
        let missing_size = resolve_whisper_model_with_env(Some("small"), None, &dirs);
        assert!(matches!(missing_size, Err(MediaError::InvalidInput(_))));

        // Unrecognized non-existent path yields MediaError::InvalidInput.
        let missing_path =
            resolve_whisper_model_with_env(Some("nonexistent-model.bin"), None, &dirs);
        assert!(matches!(missing_path, Err(MediaError::InvalidInput(_))));

        // Empty search dirs with no spec yields MediaError::InvalidInput.
        let none_found = resolve_whisper_model_with_env(None, None, &[]);
        assert!(matches!(none_found, Err(MediaError::InvalidInput(_))));
    }

    #[test]
    fn list_installed_whisper_models_in_dirs_deduplicates_orders_and_ignores_empty() {
        let dir_a = TempDirGuard::new("list_a");
        let dir_b = TempDirGuard::new("list_b");

        fs::write(dir_a.join_name("ggml-small.bin"), b"small-a").expect("write small a");
        fs::write(dir_a.join_name("ggml-base.bin"), b"").expect("write empty base");
        fs::write(dir_b.join_name("ggml-tiny.bin"), b"tiny-b").expect("write tiny b");
        fs::write(dir_b.join_name("ggml-small.bin"), b"small-b").expect("write small b");

        let dirs = [dir_a.path().to_path_buf(), dir_b.path().to_path_buf()];
        let installed = list_installed_whisper_models_in_dirs(&dirs);
        assert_eq!(installed, [WhisperModelSize::Tiny, WhisperModelSize::Small]);
    }

    #[test]
    fn whisper_release_asset_name_maps_supported_targets() {
        assert_eq!(
            whisper_release_asset_name_for("windows", "x86_64"),
            Some("whisper-cli-windows-x64.exe")
        );
        assert_eq!(
            whisper_release_asset_name_for("macos", "aarch64"),
            Some("whisper-cli-macos-arm64")
        );
        assert_eq!(
            whisper_release_asset_name_for("macos", "x86_64"),
            Some("whisper-cli-macos-x64")
        );
        assert_eq!(whisper_release_asset_name_for("linux", "x86_64"), None);
        assert_eq!(whisper_release_asset_name_for("windows", "aarch64"), None);
    }

    #[test]
    fn download_progress_percent_and_serde_camel_case() {
        assert_eq!(compute_download_percent(0, None, false), 0.0);
        assert_eq!(compute_download_percent(50, Some(0), false), 0.0);
        assert_eq!(compute_download_percent(50, Some(100), false), 50.0);
        assert_eq!(compute_download_percent(200, Some(100), false), 99.0);
        assert_eq!(compute_download_percent(100, Some(100), true), 100.0);

        let progress = DownloadProgress {
            downloaded_bytes: 1024,
            expected_bytes: Some(2048),
            percent: 50.0,
        };
        let json = serde_json::to_string(&progress).expect("serialize DownloadProgress");
        assert!(json.contains("\"downloadedBytes\":1024"));
        assert!(json.contains("\"expectedBytes\":2048"));
        assert!(json.contains("\"percent\":50.0"));

        let decoded: DownloadProgress = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, progress);
    }

    #[test]
    fn download_file_with_curl_returns_cancelled_when_pre_cancelled() {
        let dir = TempDirGuard::new("pre_cancelled");
        let dest = dir.path().join("ggml-tiny.bin");
        let cancel = AtomicBool::new(true);
        let mut updates = Vec::new();

        let err = download_file_with_curl(
            "https://example.invalid/ggml-tiny.bin",
            &dest,
            Some(1024),
            &cancel,
            |p| updates.push(p),
        )
        .expect_err("expected Cancelled error");

        assert!(matches!(err, MediaError::Cancelled));
        assert!(!dest.exists());
        assert!(updates.is_empty());
    }

    #[test]
    fn download_wrappers_respect_pre_cancel_and_skip_existing_non_empty() {
        let dir = TempDirGuard::new("wrappers");
        let cancelled = AtomicBool::new(true);

        let err = download_whisper_model_with_progress(
            WhisperModelSize::Tiny,
            dir.path(),
            false,
            &cancelled,
            |_| {},
        )
        .expect_err("model pre-cancel");
        assert!(matches!(err, MediaError::Cancelled));

        let err = download_whisper_binary_with_progress(dir.path(), false, &cancelled, |_| {})
            .expect_err("binary pre-cancel");
        assert!(matches!(err, MediaError::Cancelled));

        let active = AtomicBool::new(false);
        let model_path = dir.path().join(WhisperModelSize::Base.file_name());
        fs::write(&model_path, b"existing-model-bytes").expect("write model");

        let mut model_updates = Vec::new();
        let returned = download_whisper_model_with_progress(
            WhisperModelSize::Base,
            dir.path(),
            false,
            &active,
            |p| model_updates.push(p),
        )
        .expect("skip existing model");
        assert_eq!(returned, model_path);
        assert_eq!(model_updates.len(), 1);
        assert_eq!(model_updates[0].percent, 100.0);
        assert_eq!(model_updates[0].downloaded_bytes, 20);
        assert_eq!(
            model_updates[0].expected_bytes,
            Some(u64::from(WhisperModelSize::Base.approx_size_mb()) * 1024 * 1024)
        );

        if whisper_release_asset_name().is_some() {
            let bin_name = if cfg!(windows) {
                "whisper-cli.exe"
            } else {
                "whisper-cli"
            };
            let bin_path = dir.path().join(bin_name);
            fs::write(&bin_path, b"existing-bin").expect("write bin");

            let mut bin_updates = Vec::new();
            let returned_bin =
                download_whisper_binary_with_progress(dir.path(), false, &active, |p| {
                    bin_updates.push(p)
                })
                .expect("skip existing bin");
            assert_eq!(returned_bin, bin_path);
            assert_eq!(bin_updates.len(), 1);
            assert_eq!(bin_updates[0].percent, 100.0);
            assert_eq!(bin_updates[0].downloaded_bytes, 12);
        }
    }

    #[test]
    fn temp_part_path_is_unique_and_in_parent_dir() {
        let dir = TempDirGuard::new("part_path");
        let dest = dir.path().join("ggml-base.bin");
        let first = temp_part_path(&dest);
        let second = temp_part_path(&dest);

        assert_ne!(first, second);
        assert_eq!(first.parent(), Some(dir.path()));
        assert_eq!(second.parent(), Some(dir.path()));
        assert!(first
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".part")));
    }

    impl TempDirGuard {
        fn join_name(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }
}
