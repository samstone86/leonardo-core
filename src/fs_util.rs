//! Filesystem helpers for crash-safe atomic writes.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{MediaError, Result};

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Writes `bytes` to a unique temporary file in `path`'s parent directory,
/// flushes it to disk with `sync_all`, and atomically renames it over `path`.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().ok_or_else(|| {
        MediaError::InvalidInput(format!(
            "Target path '{}' has no parent directory",
            path.display()
        ))
    })?;

    let effective_parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        fs::create_dir_all(parent).map_err(|err| MediaError::io(parent, err))?;
        parent
    };

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("file");
    let pid = std::process::id();
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_path = effective_parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));

    let write_result = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = fs::remove_file(&temp_path);
        return Err(MediaError::io(&temp_path, err));
    }

    if let Err(err) = fs::rename(&temp_path, path) {
        let _ = fs::remove_file(&temp_path);
        return Err(MediaError::io(path, err));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_write_creates_and_overwrites_file() {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "leonardo_core_fs_util_{}_{}",
            std::process::id(),
            seq
        ));
        let target = dir.join("nested").join("data.json");

        atomic_write(&target, b"{\"v\":1}").expect("initial write");
        assert_eq!(fs::read(&target).expect("read initial"), b"{\"v\":1}");

        atomic_write(&target, b"{\"v\":2}").expect("overwrite");
        assert_eq!(fs::read(&target).expect("read overwrite"), b"{\"v\":2}");

        let _ = fs::remove_dir_all(&dir);
    }
}
