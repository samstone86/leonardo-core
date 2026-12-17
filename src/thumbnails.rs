//! Hover-scrubbing thumbnail generation via `ffmpeg`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{MediaError, Result};
use crate::tools::ToolPaths;

/// Default number of hover-scrubbing thumbnails generated per clip.
pub const DEFAULT_THUMBNAIL_COUNT: usize = 5;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Computes evenly spaced thumbnail timestamps in seconds (e.g. 10%, 30%, 50%, 70%, 90% for 5 frames),
/// safely clamped within `[0.0, max(0.0, duration_secs - 0.1)]`.
pub fn thumbnail_timestamps(duration_secs: f64, count: usize) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }

    let safe_duration = if duration_secs.is_finite() && duration_secs > 0.0 {
        duration_secs
    } else {
        0.0
    };
    let max_ts = (safe_duration - 0.1).max(0.0);

    (0..count)
        .map(|idx| {
            let fraction = (idx as f64 + 0.5) / (count as f64);
            (safe_duration * fraction).clamp(0.0, max_ts)
        })
        .collect()
}

/// Returns the expected thumbnail paths `thumb_0.jpg..thumb_{count-1}.jpg` inside `output_dir`
/// if all of them already exist and are non-empty files.
pub fn find_existing_thumbnails(output_dir: &Path, count: usize) -> Option<Vec<PathBuf>> {
    if count == 0 {
        return Some(Vec::new());
    }

    let paths: Vec<PathBuf> = (0..count)
        .map(|idx| output_dir.join(format!("thumb_{idx}.jpg")))
        .collect();

    if are_thumbnails_valid(&paths, count) {
        Some(paths)
    } else {
        None
    }
}

/// Returns `true` if `paths` contains at least `expected_count` paths and every file
/// exists on disk with a non-zero byte length.
pub fn are_thumbnails_valid(paths: &[PathBuf], expected_count: usize) -> bool {
    if expected_count == 0 {
        return true;
    }
    if paths.len() < expected_count {
        return false;
    }

    paths.iter().take(expected_count).all(|path| {
        fs::metadata(path)
            .map(|meta| meta.is_file() && meta.len() > 0)
            .unwrap_or(false)
    })
}

/// Generates `count` hover-scrubbing JPEG thumbnails inside `output_dir` using `ffmpeg`.
///
/// - Reuses existing `thumb_0.jpg..thumb_{count-1}.jpg` if all exist and are non-empty.
/// - Checks `cancel` before each frame and returns [`MediaError::Cancelled`] if cancelled.
pub fn generate_thumbnails(
    ffmpeg_bin: &Path,
    media_path: &Path,
    duration_secs: f64,
    output_dir: &Path,
    count: usize,
    cancel: &AtomicBool,
) -> Result<Vec<PathBuf>> {
    if count == 0 {
        return Ok(Vec::new());
    }

    if cancel.load(Ordering::SeqCst) {
        return Err(MediaError::Cancelled);
    }

    if let Some(existing) = find_existing_thumbnails(output_dir, count) {
        return Ok(existing);
    }

    fs::create_dir_all(output_dir).map_err(|err| MediaError::io(output_dir, err))?;

    let timestamps = thumbnail_timestamps(duration_secs, count);
    let mut output_paths = Vec::with_capacity(count);

    for (idx, ts) in timestamps.into_iter().enumerate() {
        if cancel.load(Ordering::SeqCst) {
            return Err(MediaError::Cancelled);
        }

        let out_jpg = output_dir.join(format!("thumb_{idx}.jpg"));
        let ts_arg = format!("{ts:.3}");

        let mut cmd = Command::new(ffmpeg_bin);
        cmd.args(["-v", "error", "-y", "-ss", &ts_arg, "-i"])
            .arg(media_path)
            .args(["-frames:v", "1", "-vf", "scale=320:-2", "-q:v", "5"])
            .arg(&out_jpg);

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let output = cmd.output().map_err(|err| {
            MediaError::thumbnail_failed(media_path, format!("failed to execute ffmpeg: {err}"))
        })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            let reason = if stderr.is_empty() {
                format!(
                    "ffmpeg exited with status {} while extracting frame {idx}",
                    output.status
                )
            } else {
                format!(
                    "ffmpeg exited with status {} while extracting frame {idx}: {stderr}",
                    output.status
                )
            };
            return Err(MediaError::thumbnail_failed(media_path, reason));
        }

        let is_non_empty = fs::metadata(&out_jpg)
            .map(|meta| meta.is_file() && meta.len() > 0)
            .unwrap_or(false);
        if !is_non_empty {
            return Err(MediaError::thumbnail_failed(
                media_path,
                format!(
                    "ffmpeg produced missing or empty thumbnail '{}'",
                    out_jpg.display()
                ),
            ));
        }

        output_paths.push(out_jpg);
    }

    Ok(output_paths)
}

/// Convenience wrapper around [`generate_thumbnails`] that resolves `ffmpeg` from [`ToolPaths`].
pub fn generate_thumbnails_with_tools(
    tools: &ToolPaths,
    media_path: &Path,
    duration_secs: f64,
    output_dir: &Path,
    count: usize,
    cancel: &AtomicBool,
) -> Result<Vec<PathBuf>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if cancel.load(Ordering::SeqCst) {
        return Err(MediaError::Cancelled);
    }
    if let Some(existing) = find_existing_thumbnails(output_dir, count) {
        return Ok(existing);
    }
    let ffmpeg_bin = tools.require_ffmpeg()?;
    generate_thumbnails(
        ffmpeg_bin,
        media_path,
        duration_secs,
        output_dir,
        count,
        cancel,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TEST_THUMB_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEST_THUMB_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "leonardo_core_thumb_{label}_{}_{}",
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
    fn thumbnail_timestamps_evenly_spaced_and_clamped() {
        let ts = thumbnail_timestamps(10.0, DEFAULT_THUMBNAIL_COUNT);
        assert_eq!(ts.len(), 5);
        assert!((ts[0] - 1.0).abs() < 1e-6);
        assert!((ts[1] - 3.0).abs() < 1e-6);
        assert!((ts[2] - 5.0).abs() < 1e-6);
        assert!((ts[3] - 7.0).abs() < 1e-6);
        assert!((ts[4] - 9.0).abs() < 1e-6);

        // Very short clip clamps safely to 0.0.
        let short_ts = thumbnail_timestamps(0.05, 5);
        assert_eq!(short_ts, [0.0; 5]);

        // Non-finite or zero duration clamps to 0.0.
        assert_eq!(thumbnail_timestamps(0.0, 3), [0.0; 3]);
        assert_eq!(thumbnail_timestamps(f64::NAN, 2), [0.0; 2]);
    }

    #[test]
    fn generate_thumbnails_reuses_existing_and_honors_cancel() {
        let tmp = TempDirGuard::new("reuse_cancel");
        let cancel = AtomicBool::new(false);

        // Pre-populate valid non-empty thumbnails; ffmpeg binary need not exist.
        for i in 0..DEFAULT_THUMBNAIL_COUNT {
            fs::write(tmp.path().join(format!("thumb_{i}.jpg")), b"fake-jpeg")
                .expect("write cached thumb");
        }

        let reused = generate_thumbnails(
            Path::new("nonexistent-ffmpeg"),
            Path::new("/clips/test.mp4"),
            10.0,
            tmp.path(),
            DEFAULT_THUMBNAIL_COUNT,
            &cancel,
        )
        .expect("reuse existing thumbnails");
        assert_eq!(reused.len(), DEFAULT_THUMBNAIL_COUNT);

        // ToolPaths wrapper also reuses cache without requiring ffmpeg.
        let empty_tools = ToolPaths::new();
        let reused_via_tools = generate_thumbnails_with_tools(
            &empty_tools,
            Path::new("/clips/test.mp4"),
            10.0,
            tmp.path(),
            DEFAULT_THUMBNAIL_COUNT,
            &cancel,
        )
        .expect("reuse via ToolPaths");
        assert_eq!(reused_via_tools.len(), DEFAULT_THUMBNAIL_COUNT);

        // Pre-cancelled flag returns Cancelled immediately.
        cancel.store(true, Ordering::SeqCst);
        let cancelled = generate_thumbnails(
            Path::new("nonexistent-ffmpeg"),
            Path::new("/clips/test.mp4"),
            10.0,
            tmp.path(),
            DEFAULT_THUMBNAIL_COUNT,
            &cancel,
        );
        assert!(matches!(cancelled, Err(MediaError::Cancelled)));
    }

    #[test]
    fn generate_thumbnails_with_tools_reports_missing_ffmpeg_on_cache_miss() {
        let tmp = TempDirGuard::new("missing_ffmpeg");
        let cancel = AtomicBool::new(false);
        let empty_tools = ToolPaths::new();
        let err = generate_thumbnails_with_tools(
            &empty_tools,
            Path::new("/clips/test.mp4"),
            10.0,
            tmp.path(),
            DEFAULT_THUMBNAIL_COUNT,
            &cancel,
        );
        assert!(matches!(
            err,
            Err(MediaError::MissingTool(ref name)) if name == "ffmpeg"
        ));
    }
}
