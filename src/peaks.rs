//! Waveform audio peak extraction via `ffmpeg` PCM streaming and optional disk caching.
//!
//! Computes compact peak-amplitude envelopes (`0.0..=1.0`) incrementally while streaming
//! mono 8 kHz `s16le` PCM samples from `ffmpeg`, keeping memory usage tiny even for
//! multi-hour music or video files.

use std::fs;
use std::io::{self, ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use serde::{Deserialize, Serialize};

use crate::error::{MediaError, Result};
use crate::fs_util::atomic_write;
use crate::models::AnalysisCacheKey;
use crate::tools::ToolPaths;

/// Default subdirectory name used by callers storing cached waveform peak JSON files.
pub const PEAKS_DIR_NAME: &str = "peaks";

/// Schema version for cached waveform peak envelopes; bump when the format changes.
pub const PEAKS_CACHE_VERSION: u32 = 1;

/// Default number of peak amplitude buckets computed per second of audio.
pub const DEFAULT_PEAKS_PER_SEC: u32 = 50;

/// Target mono PCM sample rate (Hz) used when decoding audio for waveform peaks.
pub const PEAKS_SAMPLE_RATE_HZ: u32 = 8_000;

/// Normalization divisor for signed 16-bit PCM amplitudes (`|i16::MIN| == 32768`).
const PCM_I16_SCALE: f32 = 32_768.0;

/// Streaming read buffer size in bytes (16 KiB = 8192 `s16le` samples ≈ 1 s at 8 kHz).
const STREAM_BUF_BYTES: usize = 16_384;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Compact peak-amplitude waveform envelope for an audio or video clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioPeaks {
    /// Sample rate in Hz at which PCM audio was decoded.
    pub sample_rate_hz: u32,
    /// Number of peak amplitude buckets per second.
    pub peaks_per_sec: u32,
    /// Total decoded audio duration in seconds.
    pub duration_secs: f64,
    /// Peak absolute amplitude per time bucket, normalized to `0.0..=1.0`.
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CachedAudioPeaks {
    #[serde(default)]
    peaks_version: u32,
    cache_key: AnalysisCacheKey,
    peaks: AudioPeaks,
}

/// Returns `<cache_dir>/<safe_id>.json`.
pub fn peaks_cache_path(cache_dir: &Path, target_id: &str) -> PathBuf {
    let safe_id = sanitize_cache_id(target_id);
    cache_dir.join(format!("{safe_id}.json"))
}

/// Loads cached [`AudioPeaks`] for `target_id` from `cache_dir` if present, version-compatible,
/// and matching `expected_key`.
///
/// Returns `None` on cache miss, corrupt JSON, version mismatch, or invalidated file metadata.
pub fn load_cached_peaks(
    cache_dir: &Path,
    target_id: &str,
    expected_key: &AnalysisCacheKey,
) -> Option<AudioPeaks> {
    let path = peaks_cache_path(cache_dir, target_id);
    let bytes = match fs::read(&path) {
        Ok(data) => data,
        Err(err) if err.kind() == ErrorKind::NotFound => return None,
        Err(err) => {
            tracing::warn!(
                target_id = %target_id,
                path = %path.display(),
                error = %err,
                "Failed to read audio peaks cache file"
            );
            return None;
        }
    };

    let cached: CachedAudioPeaks = match serde_json::from_slice(&bytes) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::warn!(
                target_id = %target_id,
                path = %path.display(),
                error = %err,
                "Ignoring corrupt audio peaks cache file"
            );
            return None;
        }
    };

    if cached.peaks_version != PEAKS_CACHE_VERSION || cached.cache_key != *expected_key {
        tracing::debug!(
            target_id = %target_id,
            path = %path.display(),
            "Audio peaks cache invalidated due to version or changed file metadata"
        );
        return None;
    }

    Some(cached.peaks)
}

/// Atomically writes [`AudioPeaks`] keyed by `cache_key` to `<cache_dir>/<safe_id>.json`.
pub fn save_cached_peaks(
    cache_dir: &Path,
    target_id: &str,
    cache_key: AnalysisCacheKey,
    peaks: &AudioPeaks,
) -> Result<()> {
    let path = peaks_cache_path(cache_dir, target_id);
    let payload = CachedAudioPeaks {
        peaks_version: PEAKS_CACHE_VERSION,
        cache_key,
        peaks: peaks.clone(),
    };
    let bytes = serde_json::to_vec(&payload).map_err(|err| {
        MediaError::serialization(format!("serializing audio peaks for {target_id}"), err)
    })?;

    atomic_write(&path, &bytes)?;
    Ok(())
}

/// Pure PCM-to-peaks computation over mono signed 16-bit PCM samples.
///
/// Splits `samples` into buckets of `(sample_rate_hz / peaks_per_sec).max(1)` samples and
/// computes each bucket's peak absolute amplitude normalized to `0.0..=1.0`.
pub fn compute_peaks_from_pcm_i16(
    samples: &[i16],
    sample_rate_hz: u32,
    peaks_per_sec: u32,
) -> AudioPeaks {
    if samples.is_empty() || sample_rate_hz == 0 || peaks_per_sec == 0 {
        return AudioPeaks {
            sample_rate_hz,
            peaks_per_sec,
            duration_secs: 0.0,
            values: Vec::new(),
        };
    }

    let bucket_size = (sample_rate_hz / peaks_per_sec).max(1) as usize;
    let mut values = Vec::with_capacity(samples.len().div_ceil(bucket_size));

    for chunk in samples.chunks(bucket_size) {
        let max_abs = chunk
            .iter()
            .map(|&sample| sample.unsigned_abs())
            .max()
            .unwrap_or(0);
        values.push(normalize_u16_peak(max_abs));
    }

    let duration_secs = samples.len() as f64 / f64::from(sample_rate_hz);

    AudioPeaks {
        sample_rate_hz,
        peaks_per_sec,
        duration_secs,
        values,
    }
}

/// Streams mono 8 kHz `s16le` PCM audio from `media_path` via `ffmpeg` and computes
/// waveform peaks incrementally with bounded memory usage.
///
/// Cooperative cancellation is checked before spawning and between streamed pipe chunks.
pub fn extract_audio_peaks(
    ffmpeg_bin: &Path,
    media_path: &Path,
    peaks_per_sec: u32,
    cancel: &AtomicBool,
) -> Result<AudioPeaks> {
    if cancel.load(Ordering::SeqCst) {
        return Err(MediaError::Cancelled);
    }

    if peaks_per_sec == 0 {
        return Err(MediaError::InvalidInput(
            "peaks_per_sec must be greater than zero".to_string(),
        ));
    }

    let sample_rate_arg = PEAKS_SAMPLE_RATE_HZ.to_string();
    let mut cmd = Command::new(ffmpeg_bin);
    cmd.args(["-nostdin", "-hide_banner", "-v", "error", "-i"])
        .arg(media_path)
        .args([
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            "1",
            "-ar",
            &sample_rate_arg,
            "-f",
            "s16le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd.spawn().map_err(|err| MediaError::io(ffmpeg_bin, err))?;

    let mut stdout = child.stdout.take().ok_or_else(|| {
        MediaError::io(
            media_path,
            io::Error::new(ErrorKind::BrokenPipe, "failed to capture ffmpeg stdout"),
        )
    })?;

    // Drain stderr concurrently so the child process can never deadlock on a full stderr pipe.
    let stderr_handle = child.stderr.take().map(|mut stderr| {
        thread::spawn(move || {
            let mut buf = String::new();
            let _ = stderr.read_to_string(&mut buf);
            buf
        })
    });

    let mut byte_buf = [0u8; STREAM_BUF_BYTES];
    let mut accumulator = PeakAccumulator::new(PEAKS_SAMPLE_RATE_HZ, peaks_per_sec);

    loop {
        if cancel.load(Ordering::SeqCst) {
            drop(stdout);
            let _ = child.kill();
            let _ = child.wait();
            if let Some(handle) = stderr_handle {
                let _ = handle.join();
            }
            return Err(MediaError::Cancelled);
        }

        match stdout.read(&mut byte_buf) {
            Ok(0) => break,
            Ok(bytes_read) => accumulator.push_s16le_bytes(&byte_buf[..bytes_read]),
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                drop(stdout);
                let _ = child.kill();
                let _ = child.wait();
                if let Some(handle) = stderr_handle {
                    let _ = handle.join();
                }
                return Err(MediaError::io(media_path, err));
            }
        }
    }

    drop(stdout);

    if cancel.load(Ordering::SeqCst) {
        let _ = child.kill();
        let _ = child.wait();
        if let Some(handle) = stderr_handle {
            let _ = handle.join();
        }
        return Err(MediaError::Cancelled);
    }

    let status = child
        .wait()
        .map_err(|err| MediaError::io(media_path, err))?;

    let stderr_text = stderr_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();

    if !status.success() {
        let trimmed = stderr_text.trim();
        let reason = if trimmed.is_empty() {
            format!("ffmpeg peaks decode exited with status {status}")
        } else {
            format!("ffmpeg peaks decode exited with status {status}: {trimmed}")
        };
        return Err(MediaError::io(media_path, io::Error::other(reason)));
    }

    Ok(accumulator.finish(PEAKS_SAMPLE_RATE_HZ, peaks_per_sec))
}

/// Convenience wrapper around [`extract_audio_peaks`] that resolves `ffmpeg` from [`ToolPaths`].
pub fn extract_audio_peaks_with_tools(
    tools: &ToolPaths,
    media_path: &Path,
    peaks_per_sec: u32,
    cancel: &AtomicBool,
) -> Result<AudioPeaks> {
    let ffmpeg_bin = tools.require_ffmpeg()?;
    extract_audio_peaks(ffmpeg_bin, media_path, peaks_per_sec, cancel)
}

/// Returns cached [`AudioPeaks`] for `target_id` when `cache_dir` is `Some` and valid,
/// otherwise computes them via [`extract_audio_peaks`] at [`DEFAULT_PEAKS_PER_SEC`] and
/// persists the result to `<cache_dir>/<safe_id>.json` when `cache_dir` is `Some`.
pub fn get_or_compute_audio_peaks(
    cache_dir: Option<&Path>,
    target_id: &str,
    media_path: &Path,
    cache_key: &AnalysisCacheKey,
    ffmpeg_bin: &Path,
    cancel: &AtomicBool,
) -> Result<AudioPeaks> {
    if cancel.load(Ordering::SeqCst) {
        return Err(MediaError::Cancelled);
    }

    if let Some(dir) = cache_dir {
        if let Some(cached) = load_cached_peaks(dir, target_id, cache_key) {
            return Ok(cached);
        }
    }

    let peaks = extract_audio_peaks(ffmpeg_bin, media_path, DEFAULT_PEAKS_PER_SEC, cancel)?;
    if let Some(dir) = cache_dir {
        save_cached_peaks(dir, target_id, cache_key.clone(), &peaks)?;
    }
    Ok(peaks)
}

/// Convenience wrapper around [`get_or_compute_audio_peaks`] that resolves `ffmpeg` from
/// [`ToolPaths`] (only when a cache miss requires invoking `ffmpeg`).
pub fn get_or_compute_audio_peaks_with_tools(
    cache_dir: Option<&Path>,
    target_id: &str,
    media_path: &Path,
    cache_key: &AnalysisCacheKey,
    tools: &ToolPaths,
    cancel: &AtomicBool,
) -> Result<AudioPeaks> {
    if cancel.load(Ordering::SeqCst) {
        return Err(MediaError::Cancelled);
    }

    if let Some(dir) = cache_dir {
        if let Some(cached) = load_cached_peaks(dir, target_id, cache_key) {
            return Ok(cached);
        }
    }

    let ffmpeg_bin = tools.require_ffmpeg()?;
    get_or_compute_audio_peaks(
        cache_dir, target_id, media_path, cache_key, ffmpeg_bin, cancel,
    )
}

/// Minimum onset flux threshold required to qualify as a beat candidate.
const BEAT_MIN_FLUX_THRESHOLD: f64 = 0.06;

/// Adaptive multiplier applied to the local mean onset flux.
const BEAT_ADAPTIVE_MULTIPLIER: f64 = 1.45;

/// Half-width in seconds of the sliding local mean window (`±0.5 s`).
const BEAT_LOCAL_WINDOW_HALF_SECS: f64 = 0.5;

/// Minimum spacing between consecutive detected beats in seconds.
const BEAT_MIN_SPACING_SECS: f64 = 0.32;

/// Pure-Rust onset/beat detector operating on a waveform [`AudioPeaks`] envelope.
///
/// Computes positive onset flux (`max(0, values[i] - values[i - 1])`), compares each
/// strict local maximum against an adaptive threshold over a `±0.5 s` sliding mean window,
/// enforces a minimum inter-beat spacing of `0.32 s`, and returns sorted beat timestamps
/// in seconds rounded to 3 decimal places.
pub fn detect_beats_from_peaks(peaks: &AudioPeaks) -> Vec<f64> {
    let n = peaks.values.len();
    if peaks.peaks_per_sec == 0 || n < 3 {
        return Vec::new();
    }

    let mut flux = Vec::with_capacity(n);
    flux.push(0.0_f64);
    for pair in peaks.values.windows(2) {
        let diff = f64::from(pair[1]) - f64::from(pair[0]);
        let positive = if diff.is_finite() && diff > 0.0 {
            diff
        } else {
            0.0
        };
        flux.push(positive);
    }

    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0.0_f64);
    let mut running = 0.0_f64;
    for &val in &flux {
        running += val;
        prefix.push(running);
    }

    let pps = f64::from(peaks.peaks_per_sec);
    let half_window = ((pps * BEAT_LOCAL_WINDOW_HALF_SECS).round() as usize).max(1);

    let mut beats = Vec::new();
    let mut last_beat_secs: Option<f64> = None;

    for i in 1..(n - 1) {
        let current = flux[i];
        if current < flux[i - 1] || current <= flux[i + 1] {
            continue;
        }

        let win_start = i.saturating_sub(half_window);
        let win_end = (i + half_window + 1).min(n);
        let local_mean = (prefix[win_end] - prefix[win_start]) / (win_end - win_start) as f64;
        let threshold = BEAT_MIN_FLUX_THRESHOLD.max(local_mean * BEAT_ADAPTIVE_MULTIPLIER);

        if current <= threshold {
            continue;
        }

        let time_secs = i as f64 / pps;
        if let Some(prev_secs) = last_beat_secs {
            let elapsed = time_secs - prev_secs;
            if elapsed + 1e-9 < BEAT_MIN_SPACING_SECS {
                continue;
            }
        }

        last_beat_secs = Some(time_secs);
        let rounded = (time_secs * 1_000.0).round() / 1_000.0;
        beats.push(rounded);
    }

    beats
}

/// Streaming incremental peak accumulator handling arbitrary byte chunk boundaries.
struct PeakAccumulator {
    bucket_size: usize,
    carry_byte: Option<u8>,
    current_max: u16,
    current_count: usize,
    total_samples: u64,
    values: Vec<f32>,
}

impl PeakAccumulator {
    fn new(sample_rate_hz: u32, peaks_per_sec: u32) -> Self {
        let bucket_size = (sample_rate_hz / peaks_per_sec).max(1) as usize;
        Self {
            bucket_size,
            carry_byte: None,
            current_max: 0,
            current_count: 0,
            total_samples: 0,
            values: Vec::new(),
        }
    }

    fn push_s16le_bytes(&mut self, bytes: &[u8]) {
        let mut iter = bytes.iter().copied();

        if let Some(prev) = self.carry_byte.take() {
            if let Some(next) = iter.next() {
                self.push_sample(i16::from_le_bytes([prev, next]));
            } else {
                self.carry_byte = Some(prev);
                return;
            }
        }

        while let Some(lo) = iter.next() {
            if let Some(hi) = iter.next() {
                self.push_sample(i16::from_le_bytes([lo, hi]));
            } else {
                self.carry_byte = Some(lo);
            }
        }
    }

    fn push_sample(&mut self, sample: i16) {
        let abs = sample.unsigned_abs();
        if abs > self.current_max {
            self.current_max = abs;
        }
        self.current_count += 1;
        self.total_samples += 1;

        if self.current_count == self.bucket_size {
            self.values.push(normalize_u16_peak(self.current_max));
            self.current_max = 0;
            self.current_count = 0;
        }
    }

    fn finish(mut self, sample_rate_hz: u32, peaks_per_sec: u32) -> AudioPeaks {
        if self.current_count > 0 {
            self.values.push(normalize_u16_peak(self.current_max));
        }

        let duration_secs = if sample_rate_hz == 0 {
            0.0
        } else {
            self.total_samples as f64 / f64::from(sample_rate_hz)
        };

        AudioPeaks {
            sample_rate_hz,
            peaks_per_sec,
            duration_secs,
            values: self.values,
        }
    }
}

fn normalize_u16_peak(max_abs: u16) -> f32 {
    (f32::from(max_abs) / PCM_I16_SCALE).clamp(0.0, 1.0)
}

fn sanitize_cache_id(target_id: &str) -> String {
    let sanitized: String = target_id
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect();

    if sanitized.is_empty() {
        "target".to_string()
    } else {
        sanitized
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;

    use super::*;

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "leonardo_core_peaks_test_{label}_{}_{}",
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
    fn compute_peaks_handles_silence() {
        let samples = vec![0_i16; 8_000];
        let peaks = compute_peaks_from_pcm_i16(&samples, PEAKS_SAMPLE_RATE_HZ, 50);

        assert_eq!(peaks.sample_rate_hz, PEAKS_SAMPLE_RATE_HZ);
        assert_eq!(peaks.peaks_per_sec, 50);
        assert!((peaks.duration_secs - 1.0).abs() < 1e-9);
        assert_eq!(peaks.values.len(), 50);
        assert!(peaks.values.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn compute_peaks_handles_full_scale_positive_and_negative() {
        // bucket_size = 8000 / 50 = 160 samples per bucket.
        let mut samples = vec![0_i16; 320];
        samples[10] = i16::MAX;
        samples[200] = i16::MIN;

        let peaks = compute_peaks_from_pcm_i16(&samples, PEAKS_SAMPLE_RATE_HZ, 50);

        assert_eq!(peaks.values.len(), 2);
        assert!((peaks.values[0] - (32_767.0 / 32_768.0)).abs() < 1e-6);
        assert!((peaks.values[1] - 1.0).abs() < 1e-6);
        assert!((0.0..=1.0).contains(&peaks.values[0]));
        assert!((0.0..=1.0).contains(&peaks.values[1]));
    }

    #[test]
    fn compute_peaks_multi_bucket_ramp_and_trailing_partial_bucket() {
        // sample_rate = 100 Hz, peaks_per_sec = 10 -> bucket_size = 10 samples.
        let mut samples = Vec::new();
        samples.extend([4_096_i16; 10]); // 0.125
        samples.extend([-8_192_i16; 10]); // 0.25
        samples.extend([16_384_i16; 10]); // 0.5
        samples.extend([-24_576_i16; 4]); // 0.75 (partial bucket)

        let peaks = compute_peaks_from_pcm_i16(&samples, 100, 10);

        assert_eq!(peaks.values.len(), 4);
        assert!((peaks.duration_secs - 0.34).abs() < 1e-9);
        assert!((peaks.values[0] - 0.125).abs() < 1e-6);
        assert!((peaks.values[1] - 0.25).abs() < 1e-6);
        assert!((peaks.values[2] - 0.5).abs() < 1e-6);
        assert!((peaks.values[3] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn compute_peaks_handles_empty_and_zero_params() {
        let empty = compute_peaks_from_pcm_i16(&[], PEAKS_SAMPLE_RATE_HZ, DEFAULT_PEAKS_PER_SEC);
        assert!(empty.values.is_empty());
        assert_eq!(empty.duration_secs, 0.0);

        let zero_rate = compute_peaks_from_pcm_i16(&[1000, -2000], 0, DEFAULT_PEAKS_PER_SEC);
        assert!(zero_rate.values.is_empty());
        assert_eq!(zero_rate.duration_secs, 0.0);

        let zero_pps = compute_peaks_from_pcm_i16(&[1000, -2000], PEAKS_SAMPLE_RATE_HZ, 0);
        assert!(zero_pps.values.is_empty());
        assert_eq!(zero_pps.duration_secs, 0.0);
    }

    #[test]
    fn streaming_accumulator_matches_slice_computation_across_odd_byte_chunks() {
        let samples = [0i16, 4096, -8192, i16::MIN, i16::MAX, -12000, 1024];
        let expected = compute_peaks_from_pcm_i16(&samples, 100, 25); // bucket_size = 4

        let raw_bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut acc = PeakAccumulator::new(100, 25);
        // Feed odd-sized 3-byte chunks to verify carry_byte across read boundaries.
        for chunk in raw_bytes.chunks(3) {
            acc.push_s16le_bytes(chunk);
        }
        let streamed = acc.finish(100, 25);

        assert_eq!(streamed, expected);
    }

    #[test]
    fn cache_round_trip_and_invalidation_on_key_change() {
        let tmp = TempDirGuard::new("cache_roundtrip");
        let key = AnalysisCacheKey {
            source_path: PathBuf::from("/music/theme.mp3"),
            file_size: 4_200_000,
            modified_unix_secs: 1_700_000_000,
        };
        let peaks = AudioPeaks {
            sample_rate_hz: PEAKS_SAMPLE_RATE_HZ,
            peaks_per_sec: DEFAULT_PEAKS_PER_SEC,
            duration_secs: 2.0,
            values: vec![0.1, 0.5, 0.9, 1.0],
        };

        assert_eq!(load_cached_peaks(tmp.path(), "music-001", &key), None);

        save_cached_peaks(tmp.path(), "music-001", key.clone(), &peaks)
            .expect("save audio peaks cache");

        let cache_file = peaks_cache_path(tmp.path(), "music-001");
        assert!(cache_file.exists());
        assert_eq!(cache_file, tmp.path().join("music-001.json"));

        let loaded = load_cached_peaks(tmp.path(), "music-001", &key).expect("load cached peaks");
        assert_eq!(loaded, peaks);

        // get_or_compute_audio_peaks hits cache without invoking ffmpeg.
        let cancel = AtomicBool::new(false);
        let from_get = get_or_compute_audio_peaks(
            Some(tmp.path()),
            "music-001",
            Path::new("/music/theme.mp3"),
            &key,
            Path::new("nonexistent-ffmpeg"),
            &cancel,
        )
        .expect("cache hit via get_or_compute_audio_peaks");
        assert_eq!(from_get, peaks);

        // Changing any field of AnalysisCacheKey must invalidate the cache.
        let changed_size_key = AnalysisCacheKey {
            file_size: key.file_size + 1,
            ..key.clone()
        };
        assert_eq!(
            load_cached_peaks(tmp.path(), "music-001", &changed_size_key),
            None
        );

        let changed_mtime_key = AnalysisCacheKey {
            modified_unix_secs: key.modified_unix_secs + 60,
            ..key.clone()
        };
        assert_eq!(
            load_cached_peaks(tmp.path(), "music-001", &changed_mtime_key),
            None
        );

        // Corrupt JSON must return None rather than panicking.
        fs::write(&cache_file, b"{corrupt json").expect("write corrupt cache");
        assert_eq!(load_cached_peaks(tmp.path(), "music-001", &key), None);
    }

    #[test]
    fn get_or_compute_without_cache_honors_cancel_and_missing_tool() {
        let key = AnalysisCacheKey {
            source_path: PathBuf::from("/music/theme.mp3"),
            file_size: 100,
            modified_unix_secs: 1_700_000_000,
        };
        let cancel = AtomicBool::new(true);
        let cancelled = get_or_compute_audio_peaks(
            None,
            "music-001",
            Path::new("/music/theme.mp3"),
            &key,
            Path::new("nonexistent-ffmpeg"),
            &cancel,
        );
        assert!(matches!(cancelled, Err(MediaError::Cancelled)));

        cancel.store(false, Ordering::SeqCst);
        let missing = get_or_compute_audio_peaks_with_tools(
            None,
            "music-001",
            Path::new("/music/theme.mp3"),
            &key,
            &ToolPaths::new(),
            &cancel,
        );
        assert!(matches!(
            missing,
            Err(MediaError::MissingTool(ref name)) if name == "ffmpeg"
        ));
    }

    #[test]
    fn detect_beats_returns_empty_for_silent_or_empty_peaks() {
        let empty = AudioPeaks {
            sample_rate_hz: PEAKS_SAMPLE_RATE_HZ,
            peaks_per_sec: DEFAULT_PEAKS_PER_SEC,
            duration_secs: 0.0,
            values: Vec::new(),
        };
        assert!(detect_beats_from_peaks(&empty).is_empty());

        let zero_pps = AudioPeaks {
            sample_rate_hz: PEAKS_SAMPLE_RATE_HZ,
            peaks_per_sec: 0,
            duration_secs: 1.0,
            values: vec![0.0, 0.9, 0.0],
        };
        assert!(detect_beats_from_peaks(&zero_pps).is_empty());

        let silent = AudioPeaks {
            sample_rate_hz: PEAKS_SAMPLE_RATE_HZ,
            peaks_per_sec: DEFAULT_PEAKS_PER_SEC,
            duration_secs: 5.0,
            values: vec![0.0; 250],
        };
        assert!(detect_beats_from_peaks(&silent).is_empty());
    }

    #[test]
    fn detect_beats_finds_synthetic_120_bpm_pulse_train() {
        let pps = DEFAULT_PEAKS_PER_SEC;
        let mut values = vec![0.05_f32; 200];
        let expected_beats = [0.5_f64, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];

        for &beat_secs in &expected_beats {
            let idx = (beat_secs * f64::from(pps)).round() as usize;
            values[idx] = 0.9;
            values[idx + 1] = 0.45;
            values[idx + 2] = 0.2;
        }

        let peaks = AudioPeaks {
            sample_rate_hz: PEAKS_SAMPLE_RATE_HZ,
            peaks_per_sec: pps,
            duration_secs: 4.0,
            values,
        };

        let beats = detect_beats_from_peaks(&peaks);
        assert_eq!(beats.len(), expected_beats.len());
        for (&detected, &expected) in beats.iter().zip(expected_beats.iter()) {
            let diff = (detected - expected).abs();
            assert!(diff <= 0.04);
        }
    }

    #[test]
    fn detect_beats_respects_minimum_inter_beat_spacing() {
        let pps = DEFAULT_PEAKS_PER_SEC;
        let mut values = vec![0.02_f32; 150];
        for idx in [25_usize, 32, 38, 50, 58, 75] {
            values[idx] = 0.9;
        }

        let peaks = AudioPeaks {
            sample_rate_hz: PEAKS_SAMPLE_RATE_HZ,
            peaks_per_sec: pps,
            duration_secs: 3.0,
            values,
        };

        let beats = detect_beats_from_peaks(&peaks);
        let expected = [0.5_f64, 1.0, 1.5];
        assert_eq!(beats.as_slice(), expected.as_slice());
        for pair in beats.windows(2) {
            assert!(pair[1] - pair[0] >= BEAT_MIN_SPACING_SECS);
        }
    }
}
