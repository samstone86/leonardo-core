//! Pure-Rust `whisper.cpp` transcription engine, filler/pause detector, and SRT subtitle exporter.
//!
//! Runs `whisper-cli` on a temporary 16 kHz mono WAV extracted via `ffmpeg`, optionally caches
//! parsed [`ClipTranscript`] payloads on disk, detects excluded transcript intervals (manual
//! exclusions, long pauses, and built-in + custom filler words), and generates frame-aligned
//! `.srt` subtitle files from timeline placements.

use std::fs;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::{MediaError, Result};
use crate::fs_util::atomic_write;
use crate::models::{
    AnalysisCacheKey, ClipTranscript, TimeRange, TranscriptSegment, TranscriptWord,
    WhisperModelSize,
};
use crate::tools::ToolPaths;

/// Default subdirectory name used by callers storing cached per-clip Whisper transcripts.
pub const WHISPER_DIR_NAME: &str = "whisper";

/// Schema version for cached Whisper transcripts; bump when the cache format changes.
pub const WHISPER_CACHE_VERSION: u32 = 1;

/// Padding in seconds preserved on each side of a detected long pause.
const PAUSE_PAD_SECS: f64 = 0.15;

/// Poll interval while waiting for external `ffmpeg`/`whisper-cli` subprocesses.
const SUBPROCESS_POLL_MS: u64 = 50;

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Project-agnostic timeline placement of a transcribed clip for SRT subtitle generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SrtClipPlacement {
    /// Start position of this clip on the output timeline in seconds.
    pub timeline_start_secs: f64,
    /// In-point within the source media file in seconds.
    pub source_in_secs: f64,
    /// Out-point within the source media file in seconds.
    pub source_out_secs: f64,
    /// Speech transcript associated with the source media file.
    pub transcript: ClipTranscript,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CachedClipTranscript {
    #[serde(default)]
    whisper_cache_version: u32,
    cache_key: AnalysisCacheKey,
    model: WhisperModelSize,
    language: String,
    transcript: ClipTranscript,
}

#[derive(Debug, Default, Deserialize)]
struct RawWhisperOutput {
    #[serde(default)]
    result: RawWhisperResult,
    #[serde(default)]
    transcription: Vec<RawWhisperSegment>,
}

#[derive(Debug, Default, Deserialize)]
struct RawWhisperResult {
    #[serde(default)]
    language: String,
}

#[derive(Debug, Default, Deserialize)]
struct RawWhisperOffsets {
    #[serde(default)]
    from: i64,
    #[serde(default)]
    to: i64,
}

#[derive(Debug, Default, Deserialize)]
struct RawWhisperToken {
    #[serde(default)]
    text: String,
    #[serde(default)]
    offsets: RawWhisperOffsets,
}

#[derive(Debug, Default, Deserialize)]
struct RawWhisperSegment {
    #[serde(default)]
    offsets: RawWhisperOffsets,
    #[serde(default)]
    text: String,
    #[serde(default)]
    tokens: Vec<RawWhisperToken>,
}

struct TempFilesGuard {
    paths: Vec<PathBuf>,
}

impl TempFilesGuard {
    fn new(paths: Vec<PathBuf>) -> Self {
        Self { paths }
    }
}

impl Drop for TempFilesGuard {
    fn drop(&mut self) {
        for path in &self.paths {
            let _ = fs::remove_file(path);
        }
    }
}

/// Returns `<cache_dir>/<safe_clip_id>.json`.
pub fn whisper_cache_path(cache_dir: &Path, clip_id: &str) -> PathBuf {
    let safe_id = sanitize_cache_id(clip_id);
    cache_dir.join(format!("{safe_id}.json"))
}

/// Normalizes a word for filler matching by trimming surrounding non-alphanumeric punctuation
/// and converting to lowercase.
fn normalize_word_for_matching(word: &str) -> String {
    word.trim_matches(|ch: char| !ch.is_alphanumeric())
        .to_lowercase()
}

/// Returns `true` if `word` (ignoring surrounding whitespace/punctuation and case) is a common
/// German or English speech filler word.
pub fn is_filler_word(word: &str) -> bool {
    let cleaned = normalize_word_for_matching(word);
    matches!(
        cleaned.as_str(),
        "äh" | "ähm" | "öhm" | "ehm" | "ähh" | "hm" | "hmm" | "uh" | "um" | "erm" | "uhh"
    )
}

/// Parses `whisper-cli -ojf` JSON output into a structured [`ClipTranscript`].
///
/// Skips special Whisper control tokens starting with `[` (such as `[_BEG_]` and `[_TT_...]`),
/// merges subword tokens into [`TranscriptWord`]s with filler-word flags, assigns sequential
/// 0-based segment IDs, and ignores empty or whitespace-only segments.
pub fn parse_whisper_json(json_str: &str, model: WhisperModelSize) -> Result<ClipTranscript> {
    let raw: RawWhisperOutput = serde_json::from_str(json_str)
        .map_err(|err| MediaError::serialization("parsing whisper-cli JSON output", err))?;

    let language = raw.result.language.trim().to_string();
    let mut segments: Vec<TranscriptSegment> = Vec::with_capacity(raw.transcription.len());

    for raw_seg in raw.transcription {
        let text = raw_seg.text.trim().to_string();
        if text.is_empty() {
            continue;
        }

        let start_secs = millis_to_secs(raw_seg.offsets.from);
        let end_secs = millis_to_secs(raw_seg.offsets.to).max(start_secs);
        let words = merge_whisper_tokens(&raw_seg.tokens);
        let id = segments.len();

        segments.push(TranscriptSegment {
            id,
            start_secs,
            end_secs,
            text,
            words,
            excluded: false,
        });
    }

    Ok(ClipTranscript {
        language,
        model,
        segments,
    })
}

/// Detects time ranges to exclude from a clip based on its [`ClipTranscript`] and caller-provided
/// filler/pause parameters.
///
/// Collects ranges for:
/// 1. Manually excluded segments (`segment.excluded == true`).
/// 2. Gaps exceeding `min_pause_secs` between consecutive non-excluded segments when
///    `remove_long_pauses` is enabled (preserving `0.15 s` padding on each side).
/// 3. Isolated filler words (either flagged `word.is_filler` or matching `custom_fillers`
///    case-insensitively after trimming punctuation) when `remove_fillers` is enabled.
pub fn detect_excluded_ranges(
    transcript: &ClipTranscript,
    remove_fillers: bool,
    remove_long_pauses: bool,
    min_pause_secs: f64,
    custom_fillers: &[String],
) -> Vec<TimeRange> {
    let normalized_custom: Vec<String> = custom_fillers
        .iter()
        .map(|entry| normalize_word_for_matching(entry))
        .filter(|entry| !entry.is_empty())
        .collect();

    let mut ranges: Vec<TimeRange> = Vec::new();
    let mut prev_included_end: Option<f64> = None;

    for segment in &transcript.segments {
        if segment.excluded {
            if segment.end_secs > segment.start_secs {
                ranges.push(TimeRange {
                    start_secs: segment.start_secs,
                    end_secs: segment.end_secs,
                });
            }
            continue;
        }

        if remove_long_pauses {
            if let Some(prev_end) = prev_included_end {
                let gap = segment.start_secs - prev_end;
                if gap > min_pause_secs {
                    let pause_start = prev_end + PAUSE_PAD_SECS;
                    let pause_end = segment.start_secs - PAUSE_PAD_SECS;
                    if pause_end > pause_start {
                        ranges.push(TimeRange {
                            start_secs: pause_start,
                            end_secs: pause_end,
                        });
                    }
                }
            }
        }

        if remove_fillers {
            for word in &segment.words {
                let matches_custom = !normalized_custom.is_empty() && {
                    let cleaned = normalize_word_for_matching(&word.text);
                    normalized_custom.iter().any(|custom| custom == &cleaned)
                };
                if (word.is_filler || matches_custom) && word.end_secs > word.start_secs {
                    ranges.push(TimeRange {
                        start_secs: word.start_secs,
                        end_secs: word.end_secs,
                    });
                }
            }
        }

        prev_included_end = Some(segment.end_secs);
    }

    merge_sorted_ranges(ranges)
}

/// Transcribes `media_path` using `whisper-cli` and `ffmpeg` resolved from `tools`, optionally
/// caching the parsed [`ClipTranscript`] inside `cache_dir` keyed by
/// `(cache_key, model_size, language)`.
#[allow(clippy::too_many_arguments)]
pub fn transcribe_media_with_whisper(
    tools: &ToolPaths,
    media_path: &Path,
    clip_id: &str,
    cache_key: &AnalysisCacheKey,
    model_path: &Path,
    model_size: WhisperModelSize,
    language: &str,
    cache_dir: Option<&Path>,
    cancel: &AtomicBool,
) -> Result<ClipTranscript> {
    if cancel.load(Ordering::SeqCst) {
        return Err(MediaError::Cancelled);
    }

    let normalized_lang = if language.trim().is_empty() {
        "auto"
    } else {
        language.trim()
    };

    if let Some(dir) = cache_dir {
        if let Some(cached) =
            load_cached_transcript(dir, clip_id, cache_key, model_size, normalized_lang)
        {
            return Ok(cached);
        }
    }

    let ffmpeg_bin = tools.require_ffmpeg()?;
    let whisper_bin = tools.require_whisper_cli()?;

    let work_dir = match cache_dir {
        Some(dir) => {
            fs::create_dir_all(dir).map_err(|err| MediaError::io(dir, err))?;
            dir.to_path_buf()
        }
        None => std::env::temp_dir(),
    };

    let safe_id = sanitize_cache_id(clip_id);
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let wav_path = work_dir.join(format!("tmp_{safe_id}_{pid}_{seq}.wav"));
    let out_prefix = work_dir.join(format!("tmp_{safe_id}_{pid}_{seq}_out"));
    let raw_json_path = append_extension(&out_prefix, ".json");

    let _cleanup = TempFilesGuard::new(vec![wav_path.clone(), raw_json_path.clone()]);

    let mut ffmpeg_cmd = Command::new(ffmpeg_bin);
    ffmpeg_cmd
        .args(["-nostdin", "-hide_banner", "-v", "error", "-i"])
        .arg(media_path)
        .args(["-vn", "-ac", "1", "-ar", "16000"])
        .args(["-c:a", "pcm_s16le", "-y"])
        .arg(&wav_path);
    run_cancellable_command(ffmpeg_cmd, media_path, "ffmpeg audio extraction", cancel)?;

    if cancel.load(Ordering::SeqCst) {
        return Err(MediaError::Cancelled);
    }

    let mut whisper_cmd = Command::new(whisper_bin);
    whisper_cmd
        .arg("-m")
        .arg(model_path)
        .arg("-f")
        .arg(&wav_path)
        .args(["-l", normalized_lang, "-ojf", "-of"])
        .arg(&out_prefix);
    run_cancellable_command(whisper_cmd, media_path, "whisper-cli transcription", cancel)?;

    if cancel.load(Ordering::SeqCst) {
        return Err(MediaError::Cancelled);
    }

    let raw_json =
        fs::read_to_string(&raw_json_path).map_err(|err| MediaError::io(&raw_json_path, err))?;
    let transcript = parse_whisper_json(&raw_json, model_size)?;

    if let Some(dir) = cache_dir {
        save_cached_transcript(
            dir,
            clip_id,
            cache_key.clone(),
            model_size,
            normalized_lang,
            &transcript,
        )?;
    }

    Ok(transcript)
}

/// Formats a timestamp in seconds as a SubRip (SRT) timestamp (`HH:MM:SS,mmm`).
pub fn format_srt_timestamp(secs: f64) -> String {
    let clamped = if secs.is_finite() && secs > 0.0 {
        secs
    } else {
        0.0
    };
    let total_ms = (clamped * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_secs = total_ms / 1000;
    let s = total_secs % 60;
    let total_mins = total_secs / 60;
    let m = total_mins % 60;
    let h = total_mins / 60;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

/// Generates standard 1-indexed SRT subtitle text mapped to timeline coordinates from `placements`.
///
/// For each [`SrtClipPlacement`], projects every non-excluded transcript segment overlapping
/// `[source_in_secs, source_out_secs]` into timeline time starting at `timeline_start_secs`.
pub fn generate_srt_from_placements(placements: &[SrtClipPlacement]) -> String {
    let mut output = String::new();
    let mut index: usize = 0;

    for placement in placements {
        let entry_in = placement.source_in_secs;
        let entry_out = placement.source_out_secs;
        let entry_offset = placement.timeline_start_secs;

        for segment in &placement.transcript.segments {
            if segment.excluded {
                continue;
            }
            let text = segment.text.trim();
            if text.is_empty() {
                continue;
            }

            let overlap_start = segment.start_secs.max(entry_in);
            let overlap_end = segment.end_secs.min(entry_out);
            if overlap_end <= overlap_start + 1e-6 {
                continue;
            }

            let tl_start = entry_offset + (overlap_start - entry_in);
            let tl_end = entry_offset + (overlap_end - entry_in);

            index += 1;
            let start_ts = format_srt_timestamp(tl_start);
            let end_ts = format_srt_timestamp(tl_end);
            output.push_str(&format!("{index}\n{start_ts} --> {end_ts}\n{text}\n\n"));
        }
    }

    output
}

/// Writes SRT subtitles generated from `placements` atomically to `srt_path`.
pub fn export_srt_to_file(srt_path: &Path, placements: &[SrtClipPlacement]) -> Result<()> {
    let content = generate_srt_from_placements(placements);
    atomic_write(srt_path, content.as_bytes())
}

/// Loads a cached [`ClipTranscript`] from `<cache_dir>/<safe_clip_id>.json` if present and
/// matching `(expected_key, model, language)`.
pub fn load_cached_transcript(
    cache_dir: &Path,
    clip_id: &str,
    expected_key: &AnalysisCacheKey,
    model: WhisperModelSize,
    language: &str,
) -> Option<ClipTranscript> {
    let path = whisper_cache_path(cache_dir, clip_id);
    let bytes = match fs::read(&path) {
        Ok(data) => data,
        Err(err) if err.kind() == ErrorKind::NotFound => return None,
        Err(err) => {
            tracing::warn!(
                clip_id = %clip_id,
                path = %path.display(),
                error = %err,
                "Failed to read whisper transcript cache file"
            );
            return None;
        }
    };

    let cached: CachedClipTranscript = match serde_json::from_slice(&bytes) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::warn!(
                clip_id = %clip_id,
                path = %path.display(),
                error = %err,
                "Ignoring corrupt whisper transcript cache file"
            );
            return None;
        }
    };

    if cached.whisper_cache_version != WHISPER_CACHE_VERSION
        || cached.cache_key != *expected_key
        || cached.model != model
        || cached.language != language
    {
        return None;
    }

    Some(cached.transcript)
}

/// Atomically writes a [`ClipTranscript`] to `<cache_dir>/<safe_clip_id>.json`.
pub fn save_cached_transcript(
    cache_dir: &Path,
    clip_id: &str,
    cache_key: AnalysisCacheKey,
    model: WhisperModelSize,
    language: &str,
    transcript: &ClipTranscript,
) -> Result<()> {
    let path = whisper_cache_path(cache_dir, clip_id);
    let payload = CachedClipTranscript {
        whisper_cache_version: WHISPER_CACHE_VERSION,
        cache_key,
        model,
        language: language.to_string(),
        transcript: transcript.clone(),
    };
    let bytes = serde_json::to_vec(&payload).map_err(|err| {
        MediaError::serialization(format!("serializing whisper transcript for {clip_id}"), err)
    })?;
    atomic_write(&path, &bytes)?;
    Ok(())
}

fn millis_to_secs(ms: i64) -> f64 {
    (ms.max(0) as f64) / 1000.0
}

fn merge_whisper_tokens(tokens: &[RawWhisperToken]) -> Vec<TranscriptWord> {
    let mut words: Vec<TranscriptWord> = Vec::new();
    let mut current: Option<TranscriptWord> = None;

    for token in tokens {
        let trimmed = token.text.trim();
        if trimmed.is_empty() || trimmed.starts_with('[') {
            continue;
        }

        let tok_start = millis_to_secs(token.offsets.from);
        let tok_end = millis_to_secs(token.offsets.to).max(tok_start);
        let starts_new_word = token.text.starts_with(char::is_whitespace) || current.is_none();

        if starts_new_word {
            if let Some(mut prev) = current.take() {
                prev.is_filler = is_filler_word(&prev.text);
                words.push(prev);
            }
            current = Some(TranscriptWord {
                text: trimmed.to_string(),
                start_secs: tok_start,
                end_secs: tok_end,
                is_filler: false,
            });
        } else if let Some(active) = current.as_mut() {
            active.text.push_str(trimmed);
            if tok_end > active.end_secs {
                active.end_secs = tok_end;
            }
        }
    }

    if let Some(mut last) = current.take() {
        last.is_filler = is_filler_word(&last.text);
        words.push(last);
    }

    words
}

fn merge_sorted_ranges(mut ranges: Vec<TimeRange>) -> Vec<TimeRange> {
    if ranges.is_empty() {
        return ranges;
    }

    ranges.sort_by(|a, b| {
        a.start_secs
            .total_cmp(&b.start_secs)
            .then_with(|| a.end_secs.total_cmp(&b.end_secs))
    });

    let mut merged: Vec<TimeRange> = Vec::with_capacity(ranges.len());
    for range in ranges {
        if let Some(last) = merged.last_mut() {
            if range.start_secs <= last.end_secs {
                if range.end_secs > last.end_secs {
                    last.end_secs = range.end_secs;
                }
                continue;
            }
        }
        merged.push(range);
    }

    merged
}

fn run_cancellable_command(
    mut cmd: Command,
    media_path: &Path,
    label: &str,
    cancel: &AtomicBool,
) -> Result<()> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|err| MediaError::whisper_failed(media_path, format!("{label}: {err}")))?;

    let stderr_handle = child.stderr.take().map(|mut stderr| {
        thread::spawn(move || {
            let mut buf = String::new();
            let _ = stderr.read_to_string(&mut buf);
            buf
        })
    });

    let status = loop {
        if cancel.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(handle) = stderr_handle {
                let _ = handle.join();
            }
            return Err(MediaError::Cancelled);
        }

        match child.try_wait() {
            Ok(Some(exit_status)) => break exit_status,
            Ok(None) => thread::sleep(Duration::from_millis(SUBPROCESS_POLL_MS)),
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(handle) = stderr_handle {
                    let _ = handle.join();
                }
                return Err(MediaError::whisper_failed(
                    media_path,
                    format!("{label}: {err}"),
                ));
            }
        }
    };

    let stderr_text = stderr_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();

    if !status.success() {
        let details = stderr_text.trim();
        let msg = if details.is_empty() {
            format!("{label} failed with status {status}")
        } else {
            format!("{label} failed with status {status}: {details}")
        };
        return Err(MediaError::whisper_failed(media_path, msg));
    }

    Ok(())
}

fn append_extension(base: &Path, suffix: &str) -> PathBuf {
    let mut os = base.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn sanitize_cache_id(clip_id: &str) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_WHISPER_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEST_WHISPER_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "leonardo_core_whisper_{label}_{}_{}",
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
    fn is_filler_word_matches_german_and_english_fillers() {
        for filler in [
            "äh", "Ähm,", "öhm...", "ehm!", "ähh", "hm?", "HMM", "uh", "um,", "erm.", "uhh",
        ] {
            assert!(is_filler_word(filler), "expected filler: {filler}");
        }

        for normal in ["Hallo", "Welt", "camera", "immer", "Uhr", ""] {
            assert!(!is_filler_word(normal), "unexpected filler: {normal}");
        }
    }

    #[test]
    fn parse_whisper_json_merges_subwords_and_skips_special_tokens() {
        let json = r#"{
            "result": { "language": "de" },
            "transcription": [
                {
                    "offsets": { "from": 0, "to": 500 },
                    "text": "   ",
                    "tokens": []
                },
                {
                    "offsets": { "from": 1000, "to": 3200 },
                    "text": " Ähm, Hallo Welt!",
                    "tokens": [
                        { "text": "[_BEG_]", "offsets": { "from": 1000, "to": 1000 } },
                        { "text": " Äh", "offsets": { "from": 1000, "to": 1200 } },
                        { "text": "m,", "offsets": { "from": 1200, "to": 1400 } },
                        { "text": " Hall", "offsets": { "from": 1500, "to": 1900 } },
                        { "text": "o", "offsets": { "from": 1900, "to": 2100 } },
                        { "text": " Welt", "offsets": { "from": 2200, "to": 2900 } },
                        { "text": "!", "offsets": { "from": 2900, "to": 3000 } },
                        { "text": "[_TT_150]", "offsets": { "from": 3000, "to": 3200 } }
                    ]
                }
            ]
        }"#;

        let parsed = parse_whisper_json(json, WhisperModelSize::Base);
        let transcript = parsed.expect("parse whisper json");

        assert_eq!(transcript.language, "de");
        assert_eq!(transcript.model, WhisperModelSize::Base);
        assert_eq!(transcript.segments.len(), 1);

        let seg = &transcript.segments[0];
        assert_eq!(seg.id, 0);
        assert!((seg.start_secs - 1.0).abs() < 1e-9);
        assert!((seg.end_secs - 3.2).abs() < 1e-9);
        assert_eq!(seg.text, "Ähm, Hallo Welt!");
        assert!(!seg.excluded);

        let word_texts: Vec<&str> = seg.words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(word_texts, ["Ähm,", "Hallo", "Welt!"]);
        assert!(seg.words[0].is_filler);
        assert!(!seg.words[1].is_filler);
        assert!(!seg.words[2].is_filler);
        assert!((seg.words[0].start_secs - 1.0).abs() < 1e-9);
        assert!((seg.words[0].end_secs - 1.4).abs() < 1e-9);
    }

    #[test]
    fn detect_excluded_ranges_handles_excluded_segments() {
        let transcript = ClipTranscript {
            language: "en".to_string(),
            model: WhisperModelSize::Tiny,
            segments: vec![
                TranscriptSegment {
                    id: 0,
                    start_secs: 0.0,
                    end_secs: 2.0,
                    text: "Cut me".to_string(),
                    words: Vec::new(),
                    excluded: true,
                },
                TranscriptSegment {
                    id: 1,
                    start_secs: 2.2,
                    end_secs: 4.5,
                    text: "Keep me".to_string(),
                    words: Vec::new(),
                    excluded: false,
                },
            ],
        };

        let ranges = detect_excluded_ranges(&transcript, false, false, 1.2, &[]);
        assert_eq!(ranges.len(), 1);
        assert!((ranges[0].start_secs - 0.0).abs() < 1e-9);
        assert!((ranges[0].end_secs - 2.0).abs() < 1e-9);
    }

    #[test]
    fn detect_excluded_ranges_detects_long_pauses_with_padding() {
        let transcript = ClipTranscript {
            language: "de".to_string(),
            model: WhisperModelSize::Base,
            segments: vec![
                TranscriptSegment {
                    id: 0,
                    start_secs: 0.5,
                    end_secs: 2.0,
                    text: "Erster Satz.".to_string(),
                    words: Vec::new(),
                    excluded: false,
                },
                TranscriptSegment {
                    id: 1,
                    start_secs: 5.0,
                    end_secs: 7.0,
                    text: "Zweiter Satz.".to_string(),
                    words: Vec::new(),
                    excluded: false,
                },
                TranscriptSegment {
                    id: 2,
                    start_secs: 7.5,
                    end_secs: 9.0,
                    text: "Kurze Pause.".to_string(),
                    words: Vec::new(),
                    excluded: false,
                },
            ],
        };

        let ranges = detect_excluded_ranges(&transcript, false, true, 1.2, &[]);
        assert_eq!(ranges.len(), 1);
        assert!((ranges[0].start_secs - 2.15).abs() < 1e-9);
        assert!((ranges[0].end_secs - 4.85).abs() < 1e-9);
    }

    #[test]
    fn detect_excluded_ranges_detects_builtin_and_custom_filler_words() {
        let transcript = ClipTranscript {
            language: "en".to_string(),
            model: WhisperModelSize::Base,
            segments: vec![TranscriptSegment {
                id: 0,
                start_secs: 1.0,
                end_secs: 3.0,
                text: "Um hello basically".to_string(),
                words: vec![
                    TranscriptWord {
                        text: "Um".to_string(),
                        start_secs: 1.0,
                        end_secs: 1.35,
                        is_filler: true,
                    },
                    TranscriptWord {
                        text: "hello".to_string(),
                        start_secs: 1.4,
                        end_secs: 2.0,
                        is_filler: false,
                    },
                    TranscriptWord {
                        text: "Basically,".to_string(),
                        start_secs: 2.1,
                        end_secs: 2.6,
                        is_filler: false,
                    },
                ],
                excluded: false,
            }],
        };

        let builtin_only = detect_excluded_ranges(&transcript, true, false, 1.2, &[]);
        assert_eq!(builtin_only.len(), 1);
        assert!((builtin_only[0].start_secs - 1.0).abs() < 1e-9);
        assert!((builtin_only[0].end_secs - 1.35).abs() < 1e-9);

        let custom = [String::from("basically")];
        let with_custom = detect_excluded_ranges(&transcript, true, false, 1.2, &custom);
        assert_eq!(with_custom.len(), 2);
        assert!((with_custom[1].start_secs - 2.1).abs() < 1e-9);
        assert!((with_custom[1].end_secs - 2.6).abs() < 1e-9);
    }

    #[test]
    fn format_srt_timestamp_formats_hours_minutes_seconds_millis() {
        assert_eq!(format_srt_timestamp(0.0), "00:00:00,000");
        assert_eq!(format_srt_timestamp(-5.0), "00:00:00,000");
        assert_eq!(format_srt_timestamp(1.25), "00:00:01,250");
        assert_eq!(format_srt_timestamp(3661.5), "01:01:01,500");
        assert_eq!(format_srt_timestamp(59.9999), "00:01:00,000");
    }

    #[test]
    fn generate_srt_from_placements_maps_coordinates_and_skips_excluded() {
        let placement = SrtClipPlacement {
            timeline_start_secs: 10.0,
            source_in_secs: 2.0,
            source_out_secs: 6.0,
            transcript: ClipTranscript {
                language: "de".to_string(),
                model: WhisperModelSize::Base,
                segments: vec![
                    TranscriptSegment {
                        id: 0,
                        start_secs: 1.0,
                        end_secs: 3.0,
                        text: "Willkommen!".to_string(),
                        words: Vec::new(),
                        excluded: false,
                    },
                    TranscriptSegment {
                        id: 1,
                        start_secs: 3.0,
                        end_secs: 4.5,
                        text: "Versprecher".to_string(),
                        words: Vec::new(),
                        excluded: true,
                    },
                    TranscriptSegment {
                        id: 2,
                        start_secs: 4.5,
                        end_secs: 7.0,
                        text: "Weiter geht es.".to_string(),
                        words: Vec::new(),
                        excluded: false,
                    },
                ],
            },
        };

        let srt = generate_srt_from_placements(std::slice::from_ref(&placement));
        let expected = concat!(
            "1\n00:00:10,000 --> 00:00:11,000\nWillkommen!\n\n",
            "2\n00:00:12,500 --> 00:00:14,000\nWeiter geht es.\n\n",
        );
        assert_eq!(srt, expected);

        let tmp = TempDirGuard::new("export_srt");
        let srt_path = tmp.path().join("timeline.srt");
        export_srt_to_file(&srt_path, std::slice::from_ref(&placement)).expect("export srt");
        let written = fs::read_to_string(&srt_path).expect("read exported srt");
        assert_eq!(written, expected);
    }

    #[test]
    fn transcribe_media_reuses_cache_and_honors_cancel() {
        let tmp = TempDirGuard::new("cache_reuse");
        let key = AnalysisCacheKey {
            source_path: PathBuf::from("/clips/talk.mp4"),
            file_size: 4096,
            modified_unix_secs: 1_700_000_000,
        };
        let transcript = ClipTranscript {
            language: "en".to_string(),
            model: WhisperModelSize::Base,
            segments: vec![TranscriptSegment {
                id: 0,
                start_secs: 0.0,
                end_secs: 1.5,
                text: "Hello world".to_string(),
                words: Vec::new(),
                excluded: false,
            }],
        };

        save_cached_transcript(
            tmp.path(),
            "clip-1",
            key.clone(),
            WhisperModelSize::Base,
            "en",
            &transcript,
        )
        .expect("save cached transcript");

        let cancel = AtomicBool::new(false);
        let loaded = transcribe_media_with_whisper(
            &ToolPaths::new(),
            Path::new("/clips/talk.mp4"),
            "clip-1",
            &key,
            Path::new("/models/ggml-base.bin"),
            WhisperModelSize::Base,
            "en",
            Some(tmp.path()),
            &cancel,
        )
        .expect("cache hit without requiring tools");
        assert_eq!(loaded, transcript);

        // Pre-cancelled returns Cancelled immediately.
        cancel.store(true, Ordering::SeqCst);
        let cancelled = transcribe_media_with_whisper(
            &ToolPaths::new(),
            Path::new("/clips/talk.mp4"),
            "clip-1",
            &key,
            Path::new("/models/ggml-base.bin"),
            WhisperModelSize::Base,
            "en",
            Some(tmp.path()),
            &cancel,
        );
        assert!(matches!(cancelled, Err(MediaError::Cancelled)));
    }
}
