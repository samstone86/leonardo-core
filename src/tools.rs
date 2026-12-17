//! Configuration and discovery of external media CLI binaries (`ffmpeg`, `ffprobe`, `whisper-cli`).

use std::env;
use std::path::{Path, PathBuf};

use crate::error::{MediaError, Result};

/// Paths to external CLI tools used by `leonardo-core` operations.
///
/// Consumers may populate explicit sidecar paths (e.g. from Tauri) via the builder
/// methods or auto-discover binaries on the system `PATH` via [`ToolPaths::from_system_path`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolPaths {
    /// Path to the `ffmpeg` executable.
    pub ffmpeg: Option<PathBuf>,
    /// Path to the `ffprobe` executable.
    pub ffprobe: Option<PathBuf>,
    /// Path to the `whisper-cli` executable.
    pub whisper_cli: Option<PathBuf>,
}

impl ToolPaths {
    /// Creates an empty [`ToolPaths`] with all tool paths unset.
    pub fn new() -> Self {
        Self::default()
    }

    /// Discovers `ffmpeg`, `ffprobe`, and `whisper-cli` on the current process `PATH`.
    pub fn from_system_path() -> Self {
        Self {
            ffmpeg: find_in_system_path("ffmpeg"),
            ffprobe: find_in_system_path("ffprobe"),
            whisper_cli: find_in_system_path("whisper-cli"),
        }
    }

    /// Sets the `ffmpeg` binary path.
    pub fn with_ffmpeg(mut self, path: impl Into<PathBuf>) -> Self {
        self.ffmpeg = Some(path.into());
        self
    }

    /// Sets the `ffprobe` binary path.
    pub fn with_ffprobe(mut self, path: impl Into<PathBuf>) -> Self {
        self.ffprobe = Some(path.into());
        self
    }

    /// Sets the `whisper-cli` binary path.
    pub fn with_whisper_cli(mut self, path: impl Into<PathBuf>) -> Self {
        self.whisper_cli = Some(path.into());
        self
    }

    /// Returns the configured `ffmpeg` binary path, or [`MediaError::MissingTool`] if unset.
    pub fn require_ffmpeg(&self) -> Result<&Path> {
        self.ffmpeg
            .as_deref()
            .ok_or_else(|| MediaError::MissingTool("ffmpeg".to_string()))
    }

    /// Returns the configured `ffprobe` binary path, or [`MediaError::MissingTool`] if unset.
    pub fn require_ffprobe(&self) -> Result<&Path> {
        self.ffprobe
            .as_deref()
            .ok_or_else(|| MediaError::MissingTool("ffprobe".to_string()))
    }

    /// Returns the configured `whisper-cli` binary path, or [`MediaError::MissingTool`] if unset.
    pub fn require_whisper_cli(&self) -> Result<&Path> {
        self.whisper_cli
            .as_deref()
            .ok_or_else(|| MediaError::MissingTool("whisper-cli".to_string()))
    }
}

/// Searches the process `PATH` environment variable for an executable named `binary_name`.
fn find_in_system_path(binary_name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    find_in_path_dirs(env::split_paths(&path_var), binary_name)
}

fn find_in_path_dirs<I>(dirs: I, binary_name: &str) -> Option<PathBuf>
where
    I: IntoIterator<Item = PathBuf>,
{
    #[cfg(windows)]
    let candidates = [format!("{binary_name}.exe"), binary_name.to_string()];
    #[cfg(not(windows))]
    let candidates = [binary_name.to_string()];

    for dir in dirs {
        for name in &candidates {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn empty_tool_paths_reports_missing_tools() {
        let tools = ToolPaths::new();
        assert!(matches!(
            tools.require_ffmpeg(),
            Err(MediaError::MissingTool(ref name)) if name == "ffmpeg"
        ));
        assert!(matches!(
            tools.require_ffprobe(),
            Err(MediaError::MissingTool(ref name)) if name == "ffprobe"
        ));
        assert!(matches!(
            tools.require_whisper_cli(),
            Err(MediaError::MissingTool(ref name)) if name == "whisper-cli"
        ));
    }

    #[test]
    fn builder_methods_configure_and_return_paths() {
        let tools = ToolPaths::new()
            .with_ffmpeg("/usr/bin/ffmpeg")
            .with_ffprobe("/usr/bin/ffprobe")
            .with_whisper_cli("/usr/bin/whisper-cli");

        assert_eq!(
            tools.require_ffmpeg().expect("ffmpeg"),
            Path::new("/usr/bin/ffmpeg")
        );
        assert_eq!(
            tools.require_ffprobe().expect("ffprobe"),
            Path::new("/usr/bin/ffprobe")
        );
        assert_eq!(
            tools.require_whisper_cli().expect("whisper-cli"),
            Path::new("/usr/bin/whisper-cli")
        );
    }

    #[test]
    fn find_in_path_dirs_locates_executable_file() {
        let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "leonardo_core_tools_test_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&dir).expect("create temp dir");

        #[cfg(windows)]
        let bin_file = dir.join("ffmpeg.exe");
        #[cfg(not(windows))]
        let bin_file = dir.join("ffmpeg");

        fs::write(&bin_file, b"stub").expect("write stub binary");

        let found = find_in_path_dirs([dir.clone()], "ffmpeg");
        assert_eq!(found, Some(bin_file));

        let missing = find_in_path_dirs([dir.clone()], "nonexistent_tool");
        assert!(missing.is_none());

        let _ = fs::remove_dir_all(&dir);
    }
}
