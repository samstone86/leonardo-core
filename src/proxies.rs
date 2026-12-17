//! Strictly-LGPL preview proxy generation and caching.
//!
//! Generates lightweight 960px-wide SDR MP4 proxies under a caller-specified directory
//! using only LGPL-compatible video encoders from [`crate::encoder`] (never GPL `libx264`
//! or `libx265`).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::encoder::{encoder_args, LgplVideoEncoder};
use crate::error::{MediaError, Result};
use crate::fs_util::atomic_write;
use crate::models::{AnalysisCacheKey, BatchProgress};
use crate::tools::ToolPaths;

pub use crate::encoder::preferred_lgpl_encoders;

/// Current proxy cache schema version; increment whenever proxy encoding parameters change.
pub const PROXY_CACHE_VERSION: u32 = 1;

/// Maximum proxy video width in pixels (aspect ratio preserved, even height enforced).
pub const PROXY_TARGET_WIDTH: u32 = 960;

/// Keyframe interval (GOP size) in frames for responsive timeline scrubbing.
pub const PROXY_GOP_SIZE: u32 = 15;

/// Default subdirectory name used by callers storing generated preview proxies and metadata.
pub const PROXIES_DIR_NAME: &str = "proxies";

/// Default video bitrate used for LGPL H.264 preview proxies.
const PROXY_H264_BITRATE: &str = "2500k";

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

static TEMP_PROXY_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Progress update emitted during parallel preview proxy generation.
pub type ProxyProgress = BatchProgress;

/// Project-agnostic source media descriptor for preview proxy generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProxySource {
    /// Stable identifier of the source clip.
    pub clip_id: String,
    /// Path to the original source media file on disk.
    pub source_path: PathBuf,
    /// Cache invalidation key based on file path, size, and modification time.
    pub cache_key: AnalysisCacheKey,
    /// Whether the source clip is HDR and requires SDR tonemapping.
    pub is_hdr: bool,
}

/// A ready-to-play preview proxy entry for a single clip.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProxyEntry {
    /// Identifier of the source clip.
    pub clip_id: String,
    /// Path to the cached MP4 proxy file on disk.
    pub proxy_path: PathBuf,
    /// Name of the LGPL `ffmpeg` video encoder used to produce this proxy.
    pub encoder_used: String,
    /// Whether an existing valid proxy was reused from disk cache.
    pub cached: bool,
}

/// Failure record for a single clip whose proxy could not be generated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProxyFailure {
    /// Identifier of the clip that failed proxy generation.
    pub clip_id: String,
    /// Human-readable reason explaining why proxy generation failed.
    pub reason: String,
}

/// Summary of a proxy generation batch.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProxyGenerationResult {
    /// Successfully reused or generated proxy entries, in input order.
    pub entries: Vec<ProxyEntry>,
    /// Number of proxies newly encoded during this run.
    pub generated: u64,
    /// Number of valid cached proxies reused without invoking `ffmpeg`.
    pub reused: u64,
    /// Per-clip failures encountered during this run.
    pub failed: Vec<ProxyFailure>,
    /// Whether the batch stopped early due to cooperative cancellation.
    pub cancelled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ProxyMeta {
    #[serde(default)]
    proxy_version: u32,
    cache_key: AnalysisCacheKey,
    encoder_used: String,
}

/// Sanitizes a clip identifier into a filesystem-safe cache filename stem.
pub fn sanitize_proxy_id(clip_id: &str) -> String {
    let sanitized: String = clip_id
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
        "clip".to_string()
    } else {
        sanitized
    }
}

/// Returns `<proxies_dir>/<safe_id>.mp4`.
pub fn proxy_video_path(proxies_dir: &Path, clip_id: &str) -> PathBuf {
    let safe_id = sanitize_proxy_id(clip_id);
    proxies_dir.join(format!("{safe_id}.mp4"))
}

/// Returns `<proxies_dir>/<safe_id>.meta.json`.
pub fn proxy_meta_path(proxies_dir: &Path, clip_id: &str) -> PathBuf {
    let safe_id = sanitize_proxy_id(clip_id);
    proxies_dir.join(format!("{safe_id}.meta.json"))
}

/// Checks whether a valid cached preview proxy already exists for `source` inside `proxies_dir`.
///
/// A cached proxy is valid only if `<safe_id>.mp4` exists with non-zero length and
/// `<safe_id>.meta.json` parses cleanly with a matching [`PROXY_CACHE_VERSION`] and
/// [`AnalysisCacheKey`].
pub fn is_proxy_valid(proxies_dir: &Path, source: &ProxySource) -> Option<ProxyEntry> {
    let video_path = proxy_video_path(proxies_dir, &source.clip_id);
    let has_video = fs::metadata(&video_path)
        .map(|meta| meta.is_file() && meta.len() > 0)
        .unwrap_or(false);
    if !has_video {
        return None;
    }

    let meta_path = proxy_meta_path(proxies_dir, &source.clip_id);
    let bytes = fs::read(&meta_path).ok()?;
    let meta: ProxyMeta = match serde_json::from_slice(&bytes) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::warn!(
                clip_id = %source.clip_id,
                path = %meta_path.display(),
                error = %err,
                "Ignoring corrupt proxy metadata cache file"
            );
            return None;
        }
    };

    if meta.proxy_version != PROXY_CACHE_VERSION
        || meta.cache_key != source.cache_key
        || meta.encoder_used.is_empty()
    {
        tracing::debug!(
            clip_id = %source.clip_id,
            path = %meta_path.display(),
            "Proxy cache invalidated due to version or changed file metadata"
        );
        return None;
    }

    Some(ProxyEntry {
        clip_id: source.clip_id.clone(),
        proxy_path: video_path,
        encoder_used: meta.encoder_used,
        cached: true,
    })
}

/// Builds the `ffmpeg` argument list for encoding a single preview proxy.
///
/// - Scales width to at most [`PROXY_TARGET_WIDTH`] preserving aspect ratio with even height.
/// - Enforces [`PROXY_GOP_SIZE`] keyframe spacing, `yuv420p`, and `+faststart`.
/// - Maps the primary video stream and optional audio stream (`0:a:0?`) cleanly.
/// - Applies SDR tonemapping for HDR clips when `use_tonemap_filter` is `true`, or a safe
///   LGPL Rec.709/eq fallback when `use_tonemap_filter` is `false`.
pub fn build_proxy_ffmpeg_args(
    source_path: &Path,
    output_path: &Path,
    encoder: &str,
    is_hdr: bool,
    use_tonemap_filter: bool,
) -> Vec<String> {
    let scale_expr = format!("scale='min({PROXY_TARGET_WIDTH},iw)':-2");
    let vf = if is_hdr && use_tonemap_filter {
        format!(
            "zscale=t=linear:npl=100,format=gbrpf32le,\
             tonemap=tonemap=hable:desat=0,\
             zscale=t=bt709:m=bt709:r=tv,{scale_expr},format=yuv420p"
        )
    } else if is_hdr {
        format!("{scale_expr},eq=gamma=1.05:saturation=1.05,format=yuv420p")
    } else {
        format!("{scale_expr},format=yuv420p")
    };

    let mut args = vec![
        "-v".to_string(),
        "error".to_string(),
        "-y".to_string(),
        "-i".to_string(),
        source_path.to_string_lossy().into_owned(),
        "-map".to_string(),
        "0:v:0".to_string(),
        "-map".to_string(),
        "0:a:0?".to_string(),
        "-vf".to_string(),
        vf,
    ];

    if let Some(lgpl_encoder) = LgplVideoEncoder::from_ffmpeg_name(encoder) {
        let bitrate = match lgpl_encoder {
            LgplVideoEncoder::Mpeg4 => None,
            LgplVideoEncoder::H264Nvenc
            | LgplVideoEncoder::H264Mf
            | LgplVideoEncoder::H264Videotoolbox
            | LgplVideoEncoder::LibOpenH264 => Some(PROXY_H264_BITRATE),
        };
        args.extend(encoder_args(lgpl_encoder, bitrate, Some(PROXY_GOP_SIZE)));
    } else {
        args.extend([
            "-c:v".to_string(),
            encoder.to_string(),
            "-pix_fmt".to_string(),
            "yuv420p".to_string(),
            "-g".to_string(),
            PROXY_GOP_SIZE.to_string(),
            "-b:v".to_string(),
            PROXY_H264_BITRATE.to_string(),
        ]);
    }

    args.extend([
        "-c:a".to_string(),
        "aac".to_string(),
        "-b:a".to_string(),
        "128k".to_string(),
        "-movflags".to_string(),
        "+faststart".to_string(),
        output_path.to_string_lossy().into_owned(),
    ]);

    args
}

enum ClipProxyOutcome {
    Entry(ProxyEntry),
    Failed(ProxyFailure),
    Cancelled,
}

fn generate_single_proxy(
    proxies_dir: &Path,
    source: &ProxySource,
    ffmpeg_bin: &Path,
    cancel: &AtomicBool,
) -> ClipProxyOutcome {
    if cancel.load(Ordering::SeqCst) {
        return ClipProxyOutcome::Cancelled;
    }

    if let Err(err) = fs::create_dir_all(proxies_dir) {
        return ClipProxyOutcome::Failed(ProxyFailure {
            clip_id: source.clip_id.clone(),
            reason: format!(
                "Failed to create proxies directory '{}': {err}",
                proxies_dir.display()
            ),
        });
    }

    let is_hdr = source.is_hdr;
    let safe_id = sanitize_proxy_id(&source.clip_id);
    let final_video_path = proxy_video_path(proxies_dir, &source.clip_id);
    let meta_path = proxy_meta_path(proxies_dir, &source.clip_id);

    let mut attempts: Vec<(&str, bool)> = Vec::new();
    for &encoder in preferred_lgpl_encoders() {
        if is_hdr {
            attempts.push((encoder, true));
            attempts.push((encoder, false));
        } else {
            attempts.push((encoder, false));
        }
    }

    let mut last_error = String::from("No LGPL video encoder succeeded");

    for (encoder, use_tonemap_filter) in attempts {
        if cancel.load(Ordering::SeqCst) {
            return ClipProxyOutcome::Cancelled;
        }

        let seq = TEMP_PROXY_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_video_path =
            proxies_dir.join(format!("{safe_id}.{}.{seq}.tmp.mp4", std::process::id()));
        let args = build_proxy_ffmpeg_args(
            &source.source_path,
            &temp_video_path,
            encoder,
            is_hdr,
            use_tonemap_filter,
        );

        let mut cmd = Command::new(ffmpeg_bin);
        cmd.args(args);

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let output = match cmd.output() {
            Ok(out) => out,
            Err(err) => {
                let _ = fs::remove_file(&temp_video_path);
                last_error = format!("failed to execute ffmpeg ({encoder}): {err}");
                tracing::warn!(
                    clip_id = %source.clip_id,
                    encoder = %encoder,
                    error = %err,
                    "Failed to spawn ffmpeg for proxy generation"
                );
                continue;
            }
        };

        if cancel.load(Ordering::SeqCst) {
            let _ = fs::remove_file(&temp_video_path);
            return ClipProxyOutcome::Cancelled;
        }

        if !output.status.success() {
            let _ = fs::remove_file(&temp_video_path);
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            last_error = if stderr.is_empty() {
                format!(
                    "ffmpeg ({encoder}, tonemap={use_tonemap_filter}) exited with status {}",
                    output.status
                )
            } else {
                format!(
                    "ffmpeg ({encoder}, tonemap={use_tonemap_filter}) exited with status {}: \
                     {stderr}",
                    output.status
                )
            };
            tracing::warn!(
                clip_id = %source.clip_id,
                encoder = %encoder,
                use_tonemap_filter = use_tonemap_filter,
                reason = %last_error,
                "Proxy encode attempt failed; trying next fallback"
            );
            continue;
        }

        let is_non_empty = fs::metadata(&temp_video_path)
            .map(|meta| meta.is_file() && meta.len() > 0)
            .unwrap_or(false);
        if !is_non_empty {
            let _ = fs::remove_file(&temp_video_path);
            last_error = format!(
                "ffmpeg ({encoder}) produced missing or empty proxy '{}'",
                temp_video_path.display()
            );
            tracing::warn!(
                clip_id = %source.clip_id,
                encoder = %encoder,
                reason = %last_error,
                "Proxy encode produced empty file; trying next fallback"
            );
            continue;
        }

        if let Err(err) = fs::rename(&temp_video_path, &final_video_path) {
            let _ = fs::remove_file(&temp_video_path);
            return ClipProxyOutcome::Failed(ProxyFailure {
                clip_id: source.clip_id.clone(),
                reason: format!(
                    "Failed to commit proxy file '{}': {err}",
                    final_video_path.display()
                ),
            });
        }

        let meta = ProxyMeta {
            proxy_version: PROXY_CACHE_VERSION,
            cache_key: source.cache_key.clone(),
            encoder_used: encoder.to_string(),
        };
        let meta_bytes = match serde_json::to_vec_pretty(&meta) {
            Ok(bytes) => bytes,
            Err(err) => {
                let _ = fs::remove_file(&final_video_path);
                return ClipProxyOutcome::Failed(ProxyFailure {
                    clip_id: source.clip_id.clone(),
                    reason: format!("Failed to serialize proxy metadata: {err}"),
                });
            }
        };

        if let Err(err) = atomic_write(&meta_path, &meta_bytes) {
            let _ = fs::remove_file(&final_video_path);
            return ClipProxyOutcome::Failed(ProxyFailure {
                clip_id: source.clip_id.clone(),
                reason: format!("Failed to write proxy metadata: {err}"),
            });
        }

        return ClipProxyOutcome::Entry(ProxyEntry {
            clip_id: source.clip_id.clone(),
            proxy_path: final_video_path,
            encoder_used: encoder.to_string(),
            cached: false,
        });
    }

    ClipProxyOutcome::Failed(ProxyFailure {
        clip_id: source.clip_id.clone(),
        reason: last_error,
    })
}

/// Generates or reuses a strictly-LGPL preview proxy for a single [`ProxySource`].
pub fn generate_proxy_for_source(
    proxies_dir: &Path,
    source: &ProxySource,
    tools: &ToolPaths,
    cancel: &AtomicBool,
) -> Result<ProxyEntry> {
    if cancel.load(Ordering::SeqCst) {
        return Err(MediaError::Cancelled);
    }

    if let Some(cached) = is_proxy_valid(proxies_dir, source) {
        return Ok(cached);
    }

    let ffmpeg_bin = tools.require_ffmpeg()?;
    match generate_single_proxy(proxies_dir, source, ffmpeg_bin, cancel) {
        ClipProxyOutcome::Entry(entry) => Ok(entry),
        ClipProxyOutcome::Failed(failure) => Err(MediaError::proxy_failed(
            &source.source_path,
            failure.reason,
        )),
        ClipProxyOutcome::Cancelled => Err(MediaError::Cancelled),
    }
}

/// Generates or reuses strictly-LGPL preview proxies in parallel for all unique `sources`.
///
/// - Deduplicates `clip_id`s from `sources` while preserving their first-seen order.
/// - Reuses valid cached proxies in `proxies_dir` without invoking `ffmpeg`.
/// - Tries encoders in [`preferred_lgpl_encoders`] order (and for HDR clips tries tonemapping
///   before falling back to the LGPL `eq` filter).
/// - Emits [`ProxyProgress`] after each completed source and stops cooperatively when `cancel`
///   is set.
pub fn generate_proxies_batch<F>(
    proxies_dir: &Path,
    sources: &[ProxySource],
    tools: &ToolPaths,
    cancel: &AtomicBool,
    on_progress: F,
) -> ProxyGenerationResult
where
    F: Fn(ProxyProgress) + Send + Sync,
{
    let mut seen: HashSet<&str> = HashSet::new();
    let mut unique_sources: Vec<&ProxySource> = Vec::new();
    for source in sources {
        if seen.insert(source.clip_id.as_str()) {
            unique_sources.push(source);
        }
    }

    let total = unique_sources.len() as u64;
    if total == 0 {
        return ProxyGenerationResult {
            entries: Vec::new(),
            generated: 0,
            reused: 0,
            failed: Vec::new(),
            cancelled: cancel.load(Ordering::SeqCst),
        };
    }

    if cancel.load(Ordering::SeqCst) {
        on_progress(ProxyProgress {
            done: 0,
            total,
            current_file: None,
            cancelled: true,
        });
        return ProxyGenerationResult {
            entries: Vec::new(),
            generated: 0,
            reused: 0,
            failed: Vec::new(),
            cancelled: true,
        };
    }

    let done_counter = AtomicU64::new(0);

    let outcomes: Vec<ClipProxyOutcome> = unique_sources
        .par_iter()
        .map(|&source| {
            if cancel.load(Ordering::SeqCst) {
                return ClipProxyOutcome::Cancelled;
            }

            let file_label = source
                .source_path
                .file_name()
                .and_then(|name| name.to_str())
                .map(ToString::to_string);

            if let Some(cached_entry) = is_proxy_valid(proxies_dir, source) {
                let done = done_counter.fetch_add(1, Ordering::SeqCst) + 1;
                on_progress(ProxyProgress {
                    done,
                    total,
                    current_file: file_label,
                    cancelled: cancel.load(Ordering::SeqCst),
                });
                return ClipProxyOutcome::Entry(cached_entry);
            }

            let ffmpeg_bin = match tools.require_ffmpeg() {
                Ok(bin) => bin,
                Err(err) => {
                    let done = done_counter.fetch_add(1, Ordering::SeqCst) + 1;
                    on_progress(ProxyProgress {
                        done,
                        total,
                        current_file: file_label,
                        cancelled: cancel.load(Ordering::SeqCst),
                    });
                    return ClipProxyOutcome::Failed(ProxyFailure {
                        clip_id: source.clip_id.clone(),
                        reason: err.to_string(),
                    });
                }
            };

            let outcome = generate_single_proxy(proxies_dir, source, ffmpeg_bin, cancel);
            if !matches!(outcome, ClipProxyOutcome::Cancelled) {
                let done = done_counter.fetch_add(1, Ordering::SeqCst) + 1;
                on_progress(ProxyProgress {
                    done,
                    total,
                    current_file: file_label,
                    cancelled: cancel.load(Ordering::SeqCst),
                });
            }
            outcome
        })
        .collect();

    let mut entries = Vec::new();
    let mut failed = Vec::new();
    let mut generated = 0u64;
    let mut reused = 0u64;
    let mut any_cancelled = false;

    for outcome in outcomes {
        match outcome {
            ClipProxyOutcome::Entry(entry) => {
                if entry.cached {
                    reused += 1;
                } else {
                    generated += 1;
                }
                entries.push(entry);
            }
            ClipProxyOutcome::Failed(failure) => {
                failed.push(failure);
            }
            ClipProxyOutcome::Cancelled => {
                any_cancelled = true;
            }
        }
    }

    let was_cancelled = cancel.load(Ordering::SeqCst) || any_cancelled;
    if was_cancelled {
        on_progress(ProxyProgress {
            done: done_counter.load(Ordering::SeqCst),
            total,
            current_file: None,
            cancelled: true,
        });
    }

    ProxyGenerationResult {
        entries,
        generated,
        reused,
        failed,
        cancelled: was_cancelled,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_PROXY_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEST_PROXY_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "leonardo_core_proxy_{label}_{}_{}",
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

    fn sample_source(id: &str, file_name: &str, size: u64, mtime: i64) -> ProxySource {
        let source_path = PathBuf::from(format!("/footage/{file_name}"));
        ProxySource {
            clip_id: id.to_string(),
            cache_key: AnalysisCacheKey {
                source_path: source_path.clone(),
                file_size: size,
                modified_unix_secs: mtime,
            },
            source_path,
            is_hdr: false,
        }
    }

    fn write_valid_proxy_cache(proxies_dir: &Path, source: &ProxySource, encoder: &str) {
        fs::create_dir_all(proxies_dir).expect("create proxies dir");
        fs::write(
            proxy_video_path(proxies_dir, &source.clip_id),
            b"fake-mp4-bytes",
        )
        .expect("write cached proxy video");
        let meta = ProxyMeta {
            proxy_version: PROXY_CACHE_VERSION,
            cache_key: source.cache_key.clone(),
            encoder_used: encoder.to_string(),
        };
        let bytes = serde_json::to_vec_pretty(&meta).expect("serialize proxy meta");
        fs::write(proxy_meta_path(proxies_dir, &source.clip_id), bytes).expect("write proxy meta");
    }

    fn arg_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        args.windows(2)
            .find(|pair| pair[0] == flag)
            .map(|pair| pair[1].as_str())
    }

    #[test]
    fn preferred_lgpl_encoders_never_contain_gpl_codecs() {
        let encoders = preferred_lgpl_encoders();
        assert!(!encoders.is_empty());
        assert!(encoders.contains(&"libopenh264"));
        assert_eq!(encoders.last().copied(), Some("mpeg4"));

        for encoder in encoders {
            let lower = encoder.to_ascii_lowercase();
            assert!(!lower.contains("libx264"), "GPL encoder found: {encoder}");
            assert!(!lower.contains("x264"), "GPL encoder found: {encoder}");
            assert!(!lower.contains("libx265"), "GPL encoder found: {encoder}");
            assert!(!lower.contains("x265"), "GPL encoder found: {encoder}");
        }
    }

    #[test]
    fn build_proxy_ffmpeg_args_sdr_and_encoders() {
        let src = Path::new("/media/clip_a.mov");
        let dst = Path::new("/proj/proxies/clip_a.tmp.mp4");

        for encoder in [
            "h264_nvenc",
            "h264_mf",
            "h264_videotoolbox",
            "libopenh264",
            "mpeg4",
        ] {
            let args = build_proxy_ffmpeg_args(src, dst, encoder, false, false);
            assert_eq!(arg_value(&args, "-c:v"), Some(encoder));
            assert_eq!(arg_value(&args, "-g"), Some("15"));
            assert_eq!(arg_value(&args, "-pix_fmt"), Some("yuv420p"));
            assert_eq!(arg_value(&args, "-movflags"), Some("+faststart"));
            assert_eq!(arg_value(&args, "-c:a"), Some("aac"));
            assert_eq!(arg_value(&args, "-b:a"), Some("128k"));
            assert!(args.windows(2).any(|w| w[0] == "-map" && w[1] == "0:v:0"));
            assert!(args.windows(2).any(|w| w[0] == "-map" && w[1] == "0:a:0?"));
            assert_eq!(
                args.last().map(String::as_str),
                Some(dst.to_string_lossy().as_ref())
            );

            let vf = arg_value(&args, "-vf").expect("missing -vf");
            assert!(vf.contains("scale='min(960,iw)':-2"));
            assert!(vf.contains("format=yuv420p"));
            assert!(!vf.contains("tonemap"));
            assert!(!vf.contains("zscale"));

            if encoder == "mpeg4" {
                assert_eq!(arg_value(&args, "-q:v"), Some("5"));
                assert_eq!(arg_value(&args, "-b:v"), None);
            } else {
                assert_eq!(arg_value(&args, "-b:v"), Some("2500k"));
                assert_eq!(arg_value(&args, "-q:v"), None);
            }
        }
    }

    #[test]
    fn build_proxy_ffmpeg_args_hdr_tonemap_and_fallback() {
        let src = Path::new("/media/hdr_clip.mov");
        let dst = Path::new("/proj/proxies/hdr_clip.tmp.mp4");

        let tonemap_args = build_proxy_ffmpeg_args(src, dst, "h264_mf", true, true);
        let tonemap_vf = arg_value(&tonemap_args, "-vf").expect("missing -vf");
        assert!(tonemap_vf.contains("zscale=t=linear:npl=100"));
        assert!(tonemap_vf.contains("format=gbrpf32le"));
        assert!(tonemap_vf.contains("tonemap=tonemap=hable:desat=0"));
        assert!(tonemap_vf.contains("zscale=t=bt709:m=bt709:r=tv"));
        assert!(tonemap_vf.contains("scale='min(960,iw)':-2"));
        assert!(tonemap_vf.ends_with("format=yuv420p"));

        let fallback_args = build_proxy_ffmpeg_args(src, dst, "libopenh264", true, false);
        let fallback_vf = arg_value(&fallback_args, "-vf").expect("missing -vf");
        assert!(!fallback_vf.contains("zscale"));
        assert!(!fallback_vf.contains("tonemap"));
        assert!(fallback_vf.contains("scale='min(960,iw)':-2"));
        assert!(fallback_vf.contains("eq=gamma=1.05:saturation=1.05"));
        assert!(fallback_vf.ends_with("format=yuv420p"));
    }

    #[test]
    fn cache_paths_sanitization_and_invalidation() {
        assert_eq!(sanitize_proxy_id("clip-01_A"), "clip-01_A");
        assert_eq!(sanitize_proxy_id("../weird/id:1 2"), "___weird_id_1_2");
        assert_eq!(sanitize_proxy_id(""), "clip");

        let tmp = TempDirGuard::new("cache_valid");
        let mut source = sample_source("cam/01:clip", "C0001.MP4", 1024, 1_700_000_000);

        let video_path = proxy_video_path(tmp.path(), &source.clip_id);
        let meta_path = proxy_meta_path(tmp.path(), &source.clip_id);
        assert_eq!(video_path, tmp.path().join("cam_01_clip.mp4"));
        assert_eq!(meta_path, tmp.path().join("cam_01_clip.meta.json"));

        // Cache miss when nothing exists.
        assert!(is_proxy_valid(tmp.path(), &source).is_none());

        // Write valid cache -> cache hit.
        write_valid_proxy_cache(tmp.path(), &source, "h264_mf");
        let hit = is_proxy_valid(tmp.path(), &source).expect("expected valid cached proxy");
        assert_eq!(hit.clip_id, source.clip_id);
        assert_eq!(hit.proxy_path, video_path);
        assert_eq!(hit.encoder_used, "h264_mf");
        assert!(hit.cached);

        // Changing file size invalidates the cache.
        source.cache_key.file_size += 1;
        assert!(is_proxy_valid(tmp.path(), &source).is_none());
        source.cache_key.file_size -= 1;
        assert!(is_proxy_valid(tmp.path(), &source).is_some());

        // Changing modification time invalidates the cache.
        source.cache_key.modified_unix_secs += 10;
        assert!(is_proxy_valid(tmp.path(), &source).is_none());
        source.cache_key.modified_unix_secs -= 10;
        assert!(is_proxy_valid(tmp.path(), &source).is_some());

        // Empty video file invalidates the cache.
        fs::write(&video_path, b"").expect("truncate video file");
        assert!(is_proxy_valid(tmp.path(), &source).is_none());
    }

    #[test]
    fn generate_proxies_batch_deduplicates_reuses_cache_and_honors_cancel() {
        let tmp = TempDirGuard::new("pipeline_reuse");
        let source_a = sample_source("clip-a", "A001.MP4", 2048, 1_700_000_001);
        let source_b = sample_source("clip-b", "B002.MP4", 4096, 1_700_000_002);

        write_valid_proxy_cache(tmp.path(), &source_a, "libopenh264");
        write_valid_proxy_cache(tmp.path(), &source_b, "h264_mf");

        // Sources list references clip_a twice and clip_b once.
        let sources = [source_a.clone(), source_b, source_a];
        let tools = ToolPaths::new().with_ffmpeg("nonexistent-ffmpeg-binary");
        let cancel = AtomicBool::new(false);
        let progress_events: Mutex<Vec<ProxyProgress>> = Mutex::new(Vec::new());

        let result = generate_proxies_batch(tmp.path(), &sources, &tools, &cancel, |progress| {
            progress_events
                .lock()
                .expect("lock progress")
                .push(progress);
        });

        assert!(!result.cancelled);
        assert_eq!(result.reused, 2);
        assert_eq!(result.generated, 0);
        assert!(result.failed.is_empty());
        assert_eq!(result.entries.len(), 2);
        assert_eq!(result.entries[0].clip_id, "clip-a");
        assert_eq!(result.entries[1].clip_id, "clip-b");
        assert!(result.entries.iter().all(|entry| entry.cached));

        let events = progress_events.lock().expect("lock progress");
        assert_eq!(events.len(), 2);
        assert!(events.iter().all(|e| e.total == 2 && !e.cancelled));
        drop(events);

        // Pre-cancelled run exits immediately without generating or reusing.
        cancel.store(true, Ordering::SeqCst);
        let cancelled = generate_proxies_batch(tmp.path(), &sources, &tools, &cancel, |_| {});
        assert!(cancelled.cancelled);
        assert_eq!(cancelled.reused, 0);
        assert_eq!(cancelled.generated, 0);
        assert!(cancelled.entries.is_empty());
        assert!(cancelled.failed.is_empty());
    }
}
