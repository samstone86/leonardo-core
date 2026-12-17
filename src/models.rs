//! Shared project-neutral media domain models for `leonardo-core`.
//!
//! All public structs and enums serialize using `camelCase` JSON keys to maintain
//! 100% wire compatibility with Leonardo PreCut and downstream consumers.

use std::path::PathBuf;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

pub use crate::time::RationalTime;

/// Current schema version for [`MediaMetadata`] probing; bump when new probed fields are added.
pub const CURRENT_PROBE_VERSION: u32 = 3;

/// Half-open time interval in seconds (`start_secs <= end_secs`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TimeRange {
    /// Interval start in seconds.
    pub start_secs: f64,
    /// Interval end in seconds.
    pub end_secs: f64,
}

impl TimeRange {
    /// Returns the non-negative duration of this range in seconds.
    pub fn duration_secs(&self) -> f64 {
        (self.end_secs - self.start_secs).max(0.0)
    }

    /// Returns `true` if both endpoints are finite and `end_secs >= start_secs`.
    pub fn is_valid(&self) -> bool {
        self.start_secs.is_finite()
            && self.end_secs.is_finite()
            && self.start_secs >= 0.0
            && self.end_secs >= self.start_secs
    }
}

/// Display orientation of a video clip after applying rotation metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Orientation {
    /// Wider than tall (e.g. 16:9).
    Landscape,
    /// Taller than wide (e.g. 9:16 phone footage).
    Portrait,
    /// Equal display width and height (1:1).
    Square,
}

impl Orientation {
    /// Computes display [`Orientation`] from coded dimensions and rotation in degrees.
    pub fn from_dimensions(width: u32, height: u32, rotation: i32) -> Self {
        let normalized = rotation.rem_euclid(360);
        let (display_w, display_h) = if normalized == 90 || normalized == 270 {
            (height, width)
        } else {
            (width, height)
        };

        if display_w > display_h {
            Self::Landscape
        } else if display_h > display_w {
            Self::Portrait
        } else {
            Self::Square
        }
    }
}

/// Geographic coordinates extracted from camera metadata.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpsCoords {
    /// Latitude in decimal degrees.
    pub latitude: f64,
    /// Longitude in decimal degrees.
    pub longitude: f64,
    /// Optional altitude in meters.
    pub altitude: Option<f64>,
}

/// Technical metadata extracted from a media file via `ffprobe`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MediaMetadata {
    /// Total stream/container duration in seconds.
    pub duration_secs: f64,
    /// Frame rate numerator (e.g. `25`, `30000`).
    pub fps_num: u32,
    /// Frame rate denominator (e.g. `1`, `1001`).
    pub fps_den: u32,
    /// Coded video width in pixels.
    pub width: u32,
    /// Coded video height in pixels.
    pub height: u32,
    /// Rotation metadata in degrees (typically `0`, `90`, `-90`, `180`, `270`).
    pub rotation: i32,
    /// Effective display orientation after applying rotation.
    pub orientation: Orientation,
    /// Video codec name (e.g. `"h264"`, `"hevc"`, `"prores"`).
    pub codec: String,
    /// Optional pixel bit depth (e.g. `8`, `10`).
    pub bit_depth: Option<u8>,
    /// Whether the stream uses an HDR transfer function (PQ / HLG).
    pub is_hdr: bool,
    /// Whether the clip contains at least one audio stream.
    pub has_audio: bool,
    /// Audio sample rate in Hz (e.g. `48000`).
    pub audio_sample_rate: Option<u32>,
    /// Number of audio channels (e.g. `2` for stereo).
    pub audio_channels: Option<u8>,
    /// Camera recording timestamp in UTC, if present in container metadata.
    pub creation_time: Option<DateTime<Utc>>,
    /// Camera make/model string, if present.
    pub camera_model: Option<String>,
    /// GPS coordinates recorded by the camera, if present.
    pub gps: Option<GpsCoords>,
    /// Embedded SMPTE start timecode (e.g. `"11:42:07:00"` or `"11:42:07;00"`), if present.
    #[serde(default)]
    pub timecode: Option<String>,
    /// Optional numerator of the `tmcd` timecode stream frame rate (e.g. `30000` for 29.97fps `tmcd` in 59.94fps video).
    #[serde(default)]
    pub timecode_fps_num: Option<u32>,
    /// Optional denominator of the `tmcd` timecode stream frame rate (e.g. `1001`).
    #[serde(default)]
    pub timecode_fps_den: Option<u32>,
    /// Prober schema version used to populate this metadata (`0` for legacy cached projects).
    #[serde(default)]
    pub probe_version: u32,
}

impl MediaMetadata {
    /// Returns the floating-point frame rate, or `None` if `fps_den == 0`.
    pub fn fps(&self) -> Option<f64> {
        if self.fps_den == 0 {
            None
        } else {
            Some(f64::from(self.fps_num) / f64::from(self.fps_den))
        }
    }
}

/// Cache invalidation key based on file identity and filesystem metadata.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AnalysisCacheKey {
    /// Original source media path.
    pub source_path: PathBuf,
    /// File size in bytes.
    pub file_size: u64,
    /// File modification timestamp in Unix seconds.
    pub modified_unix_secs: i64,
}

/// Target timeline format settings for FCPXML export and rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TimelineSettings {
    /// Timeline frame rate numerator (default `25`).
    pub fps_num: u32,
    /// Timeline frame rate denominator (default `1`).
    pub fps_den: u32,
    /// Timeline frame width in pixels (default `3840` for 4K UHD).
    pub width: u32,
    /// Timeline frame height in pixels (default `2160` for 4K UHD).
    pub height: u32,
    /// Target FCPXML specification version (default `"1.9"` for DaVinci Resolve 21).
    pub fcpxml_version: String,
}

impl Default for TimelineSettings {
    fn default() -> Self {
        Self {
            fps_num: 25,
            fps_den: 1,
            width: 3840,
            height: 2160,
            fcpxml_version: "1.9".to_string(),
        }
    }
}

/// A background music audio track placed on the timeline's music lane.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MusicTrack {
    /// Stable unique identifier within the project.
    pub id: String,
    /// Absolute path to the original music file.
    pub source_path: PathBuf,
    /// Total duration of the music track in seconds.
    pub duration_secs: f64,
    /// Base volume trim in dB for this music track.
    pub gain_db: f32,
    /// Optional detected beat timestamps in seconds.
    #[serde(default)]
    pub beats_secs: Vec<f64>,
}

/// Background music and automatic speech-aware ducking rules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MusicRules {
    /// Master toggle for background music track playback and export.
    pub enabled: bool,
    /// Music fade-in duration at timeline start in seconds.
    pub fade_in_secs: f64,
    /// Music fade-out duration at timeline end in seconds.
    pub fade_out_secs: f64,
    /// Crossfade duration between consecutive music tracks in seconds.
    pub crossfade_secs: f64,
    /// Enable automatic ducking of music under detected speech.
    pub ducking_enabled: bool,
    /// Target music gain in dB while ducked under speech.
    pub duck_db: f32,
    /// Lead-in time in seconds to start ducking before speech begins.
    pub duck_lead_in_secs: f64,
    /// Hold-out time in seconds to stay ducked after speech ends.
    pub duck_hold_out_secs: f64,
    /// Ramp duration in seconds for ducking down and recovering back up.
    pub duck_ramp_secs: f64,
    /// Maximum pause between speech regions in seconds to bridge without pumping.
    pub gap_bridge_secs: f64,
    /// Optional O-Ton gain offset in dB for non-speech clips when music is active.
    pub non_speech_clip_gain_db: f32,
}

impl Default for MusicRules {
    fn default() -> Self {
        Self {
            enabled: false,
            fade_in_secs: 1.5,
            fade_out_secs: 2.0,
            crossfade_secs: 2.0,
            ducking_enabled: true,
            duck_db: -18.0,
            duck_lead_in_secs: 0.3,
            duck_hold_out_secs: 0.5,
            duck_ramp_secs: 0.3,
            gap_bridge_secs: 1.5,
            non_speech_clip_gain_db: -6.0,
        }
    }
}

/// Export strategy for music ducking in DaVinci Resolve FCPXML.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DuckingFallbackMode {
    /// Export volume automation via FCPXML `<keyframeAnimation>`.
    #[default]
    Keyframes,
    /// Split music clips into ducked/unducked segments with static `<adjust-volume>`.
    Segmented,
    /// Export FCPXML `<marker>` annotations only (no automated music gain changes).
    MarkersOnly,
}

fn default_true() -> bool {
    true
}

/// User-selectable FCPXML export options and Resolve compatibility fallbacks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportOptions {
    /// Include detached J/L-cut audio lanes and fades in exported FCPXML.
    pub include_jl_cuts: bool,
    /// Include the background music lane in exported FCPXML.
    pub include_music: bool,
    /// Include speech-aware music ducking in exported FCPXML.
    pub include_ducking: bool,
    /// Ducking representation used for Resolve compatibility.
    pub ducking_fallback_mode: DuckingFallbackMode,
    /// Include automatic day/location chapter markers in exported FCPXML.
    #[serde(default = "default_true")]
    pub include_chapter_markers: bool,
    /// Include per-clip status markers in exported FCPXML.
    #[serde(default)]
    pub include_clip_status_markers: bool,
    /// Export an `.srt` subtitle file alongside the FCPXML timeline.
    #[serde(default)]
    pub export_srt_subtitles: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            include_jl_cuts: true,
            include_music: true,
            include_ducking: true,
            ducking_fallback_mode: DuckingFallbackMode::Keyframes,
            include_chapter_markers: true,
            include_clip_status_markers: false,
            export_srt_subtitles: false,
        }
    }
}

const WHISPER_TINY_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin";
const WHISPER_BASE_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin";
const WHISPER_SMALL_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin";

/// Whisper GGML model size preset for local speech-to-text transcription.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum WhisperModelSize {
    /// Fastest, smallest model (~75 MB).
    Tiny,
    /// Balanced speed and accuracy (~142 MB).
    #[default]
    Base,
    /// Higher accuracy model (~466 MB).
    Small,
}

impl WhisperModelSize {
    /// Returns the GGML model filename on disk.
    pub fn file_name(self) -> &'static str {
        match self {
            Self::Tiny => "ggml-tiny.bin",
            Self::Base => "ggml-base.bin",
            Self::Small => "ggml-small.bin",
        }
    }

    /// Returns the Hugging Face download URL for this GGML model.
    pub fn download_url(self) -> &'static str {
        match self {
            Self::Tiny => WHISPER_TINY_URL,
            Self::Base => WHISPER_BASE_URL,
            Self::Small => WHISPER_SMALL_URL,
        }
    }

    /// Returns the approximate download size of this model in megabytes.
    pub fn approx_size_mb(self) -> u32 {
        match self {
            Self::Tiny => 75,
            Self::Base => 142,
            Self::Small => 466,
        }
    }
}

/// A single word-level timestamp entry inside a [`TranscriptSegment`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptWord {
    /// Spoken word text.
    pub text: String,
    /// Word start time in seconds relative to clip start.
    pub start_secs: f64,
    /// Word end time in seconds relative to clip start.
    pub end_secs: f64,
    /// Whether this word was classified as a filler word (e.g. "ähm", "um").
    #[serde(default)]
    pub is_filler: bool,
}

/// A timed speech segment inside a [`ClipTranscript`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptSegment {
    /// Stable 0-based segment index within the transcript.
    pub id: usize,
    /// Segment start time in seconds relative to clip start.
    pub start_secs: f64,
    /// Segment end time in seconds relative to clip start.
    pub end_secs: f64,
    /// Transcribed segment text.
    pub text: String,
    /// Optional word-level timestamps within this segment.
    #[serde(default)]
    pub words: Vec<TranscriptWord>,
    /// Whether the user excluded this segment from the cut plan.
    #[serde(default)]
    pub excluded: bool,
}

/// Local Whisper speech-to-text transcript for a media clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClipTranscript {
    /// Detected or configured ISO language code (e.g. `"de"`, `"en"`).
    pub language: String,
    /// Whisper model size used to produce this transcript.
    #[serde(default)]
    pub model: WhisperModelSize,
    /// Ordered speech segments for the clip.
    #[serde(default)]
    pub segments: Vec<TranscriptSegment>,
}

/// Progress update emitted during parallel media batch operations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchProgress {
    /// Number of items processed so far.
    pub done: u64,
    /// Total number of items queued for processing.
    pub total: u64,
    /// Basename of the item most recently processed, if any.
    pub current_file: Option<String>,
    /// Whether the batch was cancelled.
    pub cancelled: bool,
}

/// Backwards-compatible alias for [`BatchProgress`].
pub type ProbeProgress = BatchProgress;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orientation_accounts_for_rotation() {
        assert_eq!(
            Orientation::from_dimensions(1920, 1080, 0),
            Orientation::Landscape
        );
        assert_eq!(
            Orientation::from_dimensions(1920, 1080, 90),
            Orientation::Portrait
        );
        assert_eq!(
            Orientation::from_dimensions(1920, 1080, -90),
            Orientation::Portrait
        );
        assert_eq!(
            Orientation::from_dimensions(1080, 1080, 0),
            Orientation::Square
        );
    }

    #[test]
    fn camel_case_json_compatibility() {
        let progress = BatchProgress {
            done: 3,
            total: 10,
            current_file: Some("clip.mp4".to_string()),
            cancelled: false,
        };
        let json = serde_json::to_string(&progress).expect("serialize BatchProgress");
        assert!(json.contains("\"currentFile\":\"clip.mp4\""));

        let decoded: ProbeProgress = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, progress);

        let opts = ExportOptions::default();
        let opts_json = serde_json::to_string(&opts).expect("serialize ExportOptions");
        assert!(opts_json.contains("\"duckingFallbackMode\":\"keyframes\""));
        assert!(opts_json.contains("\"includeChapterMarkers\":true"));
    }

    #[test]
    fn whisper_model_size_metadata() {
        assert_eq!(WhisperModelSize::Tiny.file_name(), "ggml-tiny.bin");
        assert_eq!(WhisperModelSize::Base.file_name(), "ggml-base.bin");
        assert_eq!(WhisperModelSize::Small.file_name(), "ggml-small.bin");
        assert_eq!(WhisperModelSize::Base.approx_size_mb(), 142);
    }
}
