//! Strictly-LGPL FFmpeg MP4 renderer for mixed video clips, still images, and multi-track audio.
//!
//! Builds deterministic FFmpeg filtergraphs supporting 9:16 vertical shorts, 16:9 landscape,
//! and custom even resolutions with `CoverCrop` or `ContainPad` framing, slow-motion / speed
//! ramping (`setpts` + `atempo`), seamless clip looping, jitter-free Ken Burns zoom on still
//! images, `.ass`/`.srt` subtitle burn-in, per-track audio delays/fades, piecewise linear
//! ducking curves, live progress streaming, cooperative cancellation, and atomic output commits.
//!
//! Only strictly-LGPL video encoders from [`crate::encoder`] (`h264_nvenc`, `h264_mf`,
//! `h264_videotoolbox`, `libopenh264`, `mpeg4`) are ever used — GPL encoders such as `libx264`
//! and `libx265` are never emitted.

use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

use serde::{Deserialize, Serialize};

use crate::audio_mix::VolumeKeyframe;
use crate::encoder::{
    encoder_args, probe_available_encoders, select_lgpl_video_encoder_with_preference,
    LgplVideoEncoder,
};
use crate::error::{MediaError, Result};
use crate::tools::ToolPaths;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

static TEMP_RENDER_COUNTER: AtomicU64 = AtomicU64::new(0);

const fn default_speed() -> f32 {
    1.0
}

const fn default_true() -> bool {
    true
}

/// Target output resolution preset for MP4 rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ResolutionPreset {
    /// 9:16 vertical short-form video (`1080x1920`).
    Vertical9x16,
    /// 16:9 standard landscape video (`1920x1080`).
    #[default]
    Landscape16x9,
    /// Custom output dimensions in pixels (must be positive and even for `yuv420p`).
    Custom {
        /// Frame width in pixels.
        width: u32,
        /// Frame height in pixels.
        height: u32,
    },
}

impl ResolutionPreset {
    /// Returns the `(width, height)` pixel dimensions for this preset.
    pub const fn dimensions(self) -> (u32, u32) {
        match self {
            Self::Vertical9x16 => (1080, 1920),
            Self::Landscape16x9 => (1920, 1080),
            Self::Custom { width, height } => (width, height),
        }
    }
}

/// Scaling and framing strategy when source aspect ratios differ from the target resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FitMode {
    /// Scale to cover the entire target frame and center-crop any overflow (ideal for 9:16 shorts).
    #[default]
    CoverCrop,
    /// Scale to fit entirely inside the target frame and pad remaining borders with black.
    ContainPad,
}

/// Smooth Ken Burns camera motion effect applied to still images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum KenBurnsMode {
    /// Static still image with no zoom animation.
    #[default]
    None,
    /// Smooth slow zoom-in centered on the frame.
    ZoomIn,
    /// Smooth slow zoom-out centered on the frame.
    ZoomOut,
}

/// Subtitle burn-in configuration applied at the end of the video filtergraph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubtitleBurnIn {
    /// Path to the `.ass` or `.srt` subtitle file.
    pub path: PathBuf,
    /// Optional libass `force_style` override string (applied to `.srt` via `subtitles=`).
    #[serde(default)]
    pub force_style: Option<String>,
}

/// Visual timeline segment rendered sequentially into the output video stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RenderVisualItem {
    /// Trimmed video clip segment with optional speed scaling, looping, and audio mixing.
    VideoClip {
        /// Path to the source video file.
        source_path: PathBuf,
        /// Trim start time within the source video in seconds.
        in_secs: f64,
        /// Trim end time within the source video in seconds.
        out_secs: f64,
        /// Relative audio gain adjustment in dB when `mute_audio` is `false`.
        gain_db: f32,
        /// If `true`, exclude this clip's embedded audio stream from the mix.
        mute_audio: bool,
        /// Playback speed multiplier (default `1.0`; e.g. `0.5` for 2x slow-mo).
        #[serde(default = "default_speed")]
        speed: f32,
        /// If `true`, seamlessly loop the clip using `-stream_loop -1` trimmed to target duration.
        #[serde(default)]
        loop_clip: bool,
        /// Optional target timeline duration in seconds (used with `loop_clip` or explicit trim).
        #[serde(default)]
        target_duration_secs: Option<f64>,
    },
    /// Still image held for a fixed duration on the timeline with optional Ken Burns zoom.
    StillImage {
        /// Path to the source image file.
        source_path: PathBuf,
        /// Display duration in seconds.
        duration_secs: f64,
        /// Optional Ken Burns zoom animation (default [`KenBurnsMode::None`]).
        #[serde(default)]
        ken_burns: KenBurnsMode,
    },
}

impl RenderVisualItem {
    /// Returns the effective timeline duration of this visual item in seconds.
    pub fn duration_secs(&self) -> f64 {
        match self {
            Self::VideoClip {
                in_secs,
                out_secs,
                speed,
                target_duration_secs,
                ..
            } => {
                if let Some(target) = target_duration_secs {
                    *target
                } else {
                    (out_secs - in_secs) / f64::from(*speed)
                }
            }
            Self::StillImage { duration_secs, .. } => *duration_secs,
        }
    }
}

/// Explicit audio track (such as voiceover or background music) placed on the timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderAudioTrack {
    /// Path to the source audio file.
    pub source_path: PathBuf,
    /// Placement start offset on the output timeline in seconds.
    pub timeline_start_secs: f64,
    /// Start offset inside the source audio file in seconds.
    pub source_start_secs: f64,
    /// Played duration of this track in seconds.
    pub duration_secs: f64,
    /// Base track gain adjustment in dB.
    pub gain_db: f32,
    /// Fade-in duration in seconds at the start of the track.
    pub fade_in_secs: f64,
    /// Fade-out duration in seconds at the end of the track.
    pub fade_out_secs: f64,
    /// Whether timeline `ducking_keyframes` should attenuate this audio track (default `true`).
    ///
    /// Set to `false` for foreground tracks such as voiceover so only background music is ducked.
    #[serde(default = "default_true")]
    pub apply_ducking: bool,
}

/// Encoding and framing configuration for MP4 rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderConfig {
    /// Output frame resolution preset.
    pub resolution: ResolutionPreset,
    /// Target frame rate numerator (e.g. `30` or `30000`).
    pub fps_num: u32,
    /// Target frame rate denominator (e.g. `1` or `1001`).
    pub fps_den: u32,
    /// Aspect-ratio framing mode (`CoverCrop` or `ContainPad`).
    pub fit_mode: FitMode,
    /// Target video bitrate in kilobits per second.
    pub video_bitrate_kbps: u32,
    /// Target AAC audio bitrate in kilobits per second.
    pub audio_bitrate_kbps: u32,
    /// Output audio sample rate in Hz.
    pub audio_sample_rate_hz: u32,
    /// Optional preferred strictly-LGPL encoder (e.g. `Some(LgplVideoEncoder::H264Nvenc)`).
    ///
    /// Falls back to platform priority when `None` or unavailable.
    #[serde(default)]
    pub preferred_encoder: Option<LgplVideoEncoder>,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            resolution: ResolutionPreset::Landscape16x9,
            fps_num: 30,
            fps_den: 1,
            fit_mode: FitMode::CoverCrop,
            video_bitrate_kbps: 6000,
            audio_bitrate_kbps: 192,
            audio_sample_rate_hz: 48_000,
            preferred_encoder: None,
        }
    }
}

/// Complete declarative specification for rendering a timeline to MP4.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderSpec {
    /// Ordered visual items concatenated into the output video stream.
    pub visuals: Vec<RenderVisualItem>,
    /// Additional audio tracks (voiceover, music, SFX) mixed with clip audio.
    pub audio_tracks: Vec<RenderAudioTrack>,
    /// Optional timeline ducking keyframes applied as a piecewise linear volume envelope.
    pub ducking_keyframes: Vec<VolumeKeyframe>,
    /// Optional `.ass` or `.srt` subtitle burn-in applied at the end of the video chain.
    #[serde(default)]
    pub subtitle_burn_in: Option<SubtitleBurnIn>,
    /// Output encoding and framing configuration.
    pub config: RenderConfig,
    /// Final destination path for the rendered `.mp4` file.
    pub output_path: PathBuf,
}

/// Live progress update emitted during [`render_mp4`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderProgress {
    /// Current rendering phase (e.g. `"rendering"`, `"done"`, `"cancelled"`).
    pub phase: String,
    /// Completion percentage in `0.0..=100.0`.
    pub percent: f32,
    /// Currently encoded timeline position in seconds.
    pub current_secs: f64,
    /// Total expected timeline duration in seconds.
    pub total_secs: f64,
    /// Whether the render was cancelled.
    pub cancelled: bool,
}

/// Summary returned after a successful [`render_mp4`] execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderResult {
    /// Final path to the rendered MP4 file.
    pub output_path: PathBuf,
    /// Name of the strictly-LGPL FFmpeg video encoder used.
    pub encoder_used: String,
    /// Total rendered timeline duration in seconds.
    pub duration_secs: f64,
}

/// Validates a [`RenderSpec`] and returns the total visual timeline duration in seconds.
pub fn validate_render_spec(spec: &RenderSpec) -> Result<f64> {
    if spec.visuals.is_empty() {
        return Err(MediaError::InvalidInput(
            "RenderSpec must contain at least one visual item".to_string(),
        ));
    }

    let (width, height) = spec.config.resolution.dimensions();
    if width == 0 || height == 0 {
        return Err(MediaError::InvalidInput(format!(
            "Target resolution must be non-zero, got {width}x{height}"
        )));
    }
    if width % 2 != 0 || height % 2 != 0 {
        return Err(MediaError::InvalidInput(format!(
            "Target resolution dimensions must be even for yuv420p, got {width}x{height}"
        )));
    }

    if spec.config.fps_num == 0 || spec.config.fps_den == 0 {
        return Err(MediaError::InvalidInput(format!(
            "Invalid frame rate {}/{}",
            spec.config.fps_num, spec.config.fps_den
        )));
    }
    if spec.config.video_bitrate_kbps == 0 {
        return Err(MediaError::InvalidInput(
            "Video bitrate must be greater than zero".to_string(),
        ));
    }
    if spec.config.audio_bitrate_kbps == 0 {
        return Err(MediaError::InvalidInput(
            "Audio bitrate must be greater than zero".to_string(),
        ));
    }
    if spec.config.audio_sample_rate_hz == 0 {
        return Err(MediaError::InvalidInput(
            "Audio sample rate must be greater than zero".to_string(),
        ));
    }

    let mut total_duration = 0.0;
    for (idx, item) in spec.visuals.iter().enumerate() {
        match item {
            RenderVisualItem::VideoClip {
                in_secs,
                out_secs,
                gain_db,
                speed,
                target_duration_secs,
                ..
            } => {
                if !in_secs.is_finite()
                    || !out_secs.is_finite()
                    || !gain_db.is_finite()
                    || !speed.is_finite()
                {
                    return Err(MediaError::InvalidInput(format!(
                        "Visual item #{idx} contains non-finite timing, speed, or gain values"
                    )));
                }
                if *speed <= 0.0 {
                    return Err(MediaError::InvalidInput(format!(
                        "Visual item #{idx} speed must be positive, got {speed}"
                    )));
                }
                if *in_secs < 0.0 {
                    return Err(MediaError::InvalidInput(format!(
                        "Visual item #{idx} has negative in_secs ({in_secs})"
                    )));
                }
                let source_span = out_secs - in_secs;
                if source_span <= 0.0 {
                    return Err(MediaError::InvalidInput(format!(
                        "Visual item #{idx} must have positive duration (in={in_secs}, out={out_secs})"
                    )));
                }
                if let Some(target) = target_duration_secs {
                    if !target.is_finite() || *target <= 0.0 {
                        return Err(MediaError::InvalidInput(format!(
                            "Visual item #{idx} target_duration_secs must be positive and finite, got {target}"
                        )));
                    }
                }
                total_duration += item.duration_secs();
            }
            RenderVisualItem::StillImage { duration_secs, .. } => {
                if !duration_secs.is_finite() || *duration_secs <= 0.0 {
                    return Err(MediaError::InvalidInput(format!(
                        "StillImage item #{idx} must have positive finite duration, got {duration_secs}"
                    )));
                }
                total_duration += *duration_secs;
            }
        }
    }

    for (idx, track) in spec.audio_tracks.iter().enumerate() {
        if !track.timeline_start_secs.is_finite()
            || !track.source_start_secs.is_finite()
            || !track.duration_secs.is_finite()
            || !track.gain_db.is_finite()
            || !track.fade_in_secs.is_finite()
            || !track.fade_out_secs.is_finite()
        {
            return Err(MediaError::InvalidInput(format!(
                "Audio track #{idx} contains non-finite values"
            )));
        }
        if track.timeline_start_secs < 0.0 {
            return Err(MediaError::InvalidInput(format!(
                "Audio track #{idx} has negative timeline_start_secs ({})",
                track.timeline_start_secs
            )));
        }
        if track.source_start_secs < 0.0 {
            return Err(MediaError::InvalidInput(format!(
                "Audio track #{idx} has negative source_start_secs ({})",
                track.source_start_secs
            )));
        }
        if track.duration_secs <= 0.0 {
            return Err(MediaError::InvalidInput(format!(
                "Audio track #{idx} must have positive duration, got {}",
                track.duration_secs
            )));
        }
        if track.fade_in_secs < 0.0 || track.fade_out_secs < 0.0 {
            return Err(MediaError::InvalidInput(format!(
                "Audio track #{idx} fade durations must be non-negative"
            )));
        }
    }

    for (idx, kf) in spec.ducking_keyframes.iter().enumerate() {
        if !kf.time_secs.is_finite() || kf.time_secs < 0.0 || !kf.gain_db.is_finite() {
            return Err(MediaError::InvalidInput(format!(
                "Ducking keyframe #{idx} has invalid timestamp or gain"
            )));
        }
    }

    if let Some(sub) = &spec.subtitle_burn_in {
        if sub.path.as_os_str().is_empty() {
            return Err(MediaError::InvalidInput(
                "Subtitle burn-in path must not be empty".to_string(),
            ));
        }
    }

    Ok(total_duration)
}

fn format_secs(secs: f64) -> String {
    format!("{secs:.6}")
}

fn db_to_linear(db: f32) -> f64 {
    10.0_f64.powf(f64::from(db) / 20.0)
}

/// Chains FFmpeg `atempo` filters (each strictly within `[0.5, 2.0]`) to achieve any positive
/// playback speed multiplier.
pub fn build_atempo_filters(speed: f32) -> Vec<String> {
    if (speed - 1.0).abs() <= 1e-4 {
        return Vec::new();
    }

    let mut remaining = f64::from(speed);
    let mut filters = Vec::new();
    while remaining < 0.5 {
        filters.push("atempo=0.5".to_string());
        remaining /= 0.5;
    }
    while remaining > 2.0 {
        filters.push("atempo=2.0".to_string());
        remaining /= 2.0;
    }
    if (remaining - 1.0).abs() > 1e-4 || filters.is_empty() {
        filters.push(format!("atempo={remaining:.4}"));
    }
    filters
}

/// Escapes a filesystem path for safe embedding inside an FFmpeg `ass=` or `subtitles=` filter.
pub fn escape_ffmpeg_filter_path(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    let mut escaped = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        match ch {
            ':' | '\'' | ',' | '[' | ']' | ';' => {
                escaped.push('\\');
                escaped.push(ch);
            }
            _ => escaped.push(ch),
        }
    }
    escaped
}

fn escape_ffmpeg_filter_value(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len() + 8);
    for ch in value.chars() {
        match ch {
            '\\' | ':' | '\'' | '[' | ']' | ';' => {
                escaped.push('\\');
                escaped.push(ch);
            }
            _ => escaped.push(ch),
        }
    }
    escaped
}

fn build_subtitle_filter(sub: &SubtitleBurnIn) -> String {
    let escaped_path = escape_ffmpeg_filter_path(&sub.path);
    let is_ass = sub
        .path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ass") || ext.eq_ignore_ascii_case("ssa"));

    if is_ass {
        format!("ass='{escaped_path}'")
    } else if let Some(style) = sub.force_style.as_deref().filter(|s| !s.is_empty()) {
        let escaped_style = escape_ffmpeg_filter_value(style);
        format!("subtitles='{escaped_path}':force_style='{escaped_style}'")
    } else {
        format!("subtitles='{escaped_path}'")
    }
}

/// Builds a piecewise-linear FFmpeg `volume` filter expression (in linear amplitude)
/// from timeline [`VolumeKeyframe`] points.
///
/// The returned expression evaluates against FFmpeg's `t` (timestamp in seconds) variable
/// and is intended for use with `volume=volume='<expr>':eval=frame`.
pub fn build_ducking_volume_expr(keyframes: &[VolumeKeyframe]) -> String {
    if keyframes.is_empty() {
        return "1.000000".to_string();
    }

    let mut sorted: Vec<(f64, f64)> = keyframes
        .iter()
        .map(|kf| (kf.time_secs, db_to_linear(kf.gain_db)))
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

    if sorted.len() == 1 {
        return format!("{:.6}", sorted[0].1);
    }

    let mut expr = format!("{:.6}", sorted[sorted.len() - 1].1);

    for idx in (0..sorted.len() - 1).rev() {
        let (t0, v0) = sorted[idx];
        let (t1, v1) = sorted[idx + 1];
        let dt = t1 - t0;
        if dt <= 1e-6 {
            continue;
        }
        let seg_expr = if (v1 - v0).abs() <= 1e-6 {
            format!("{v0:.6}")
        } else {
            let dv = v1 - v0;
            format!("{v0:.6}+({dv:.6})*(t-{t0:.6})/{dt:.6}")
        };
        expr = format!("if(lt(t,{t1:.6}),{seg_expr},{expr})");
    }

    let (first_t, first_v) = sorted[0];
    if first_t > 1e-6 {
        expr = format!("if(lt(t,{first_t:.6}),{first_v:.6},{expr})");
    }

    expr
}

fn build_framing_filter(width: u32, height: u32, fit_mode: FitMode) -> String {
    match fit_mode {
        FitMode::CoverCrop => format!(
            "scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
        ),
        FitMode::ContainPad => format!(
            "scale={width}:{height}:force_original_aspect_ratio=decrease,\
             pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
        ),
    }
}

fn build_video_filter(
    input_idx: usize,
    item: &RenderVisualItem,
    config: &RenderConfig,
    fps_expr: &str,
) -> String {
    let (width, height) = config.resolution.dimensions();
    let fit_mode = config.fit_mode;
    match item {
        RenderVisualItem::StillImage {
            duration_secs,
            ken_burns: KenBurnsMode::ZoomIn | KenBurnsMode::ZoomOut,
            ..
        } => {
            let kb = match item {
                RenderVisualItem::StillImage { ken_burns, .. } => *ken_burns,
                _ => KenBurnsMode::None,
            };
            // Pre-upscale 4x before zoompan so sub-pixel crop coordinates stay smooth without jitter.
            let up_w = width.saturating_mul(4);
            let up_h = height.saturating_mul(4);
            let framing = build_framing_filter(up_w, up_h, fit_mode);
            let fps_f64 = f64::from(config.fps_num) / f64::from(config.fps_den.max(1));
            let total_frames = (duration_secs * fps_f64).round().max(1.0) as u64;
            let zoom_expr = match kb {
                KenBurnsMode::ZoomIn => format!("min(1.0+0.12*on/{total_frames},1.12)"),
                KenBurnsMode::ZoomOut => format!("max(1.12-0.12*on/{total_frames},1.0)"),
                KenBurnsMode::None => "1.0".to_string(),
            };
            format!(
                "[{input_idx}:v]{framing},\
                 zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':\
                 d={total_frames}:s={width}x{height}:fps={fps_expr},\
                 setsar=1,format=yuv420p[v{input_idx}]"
            )
        }
        RenderVisualItem::StillImage { .. } => {
            let framing = build_framing_filter(width, height, fit_mode);
            format!("[{input_idx}:v]{framing},setsar=1,fps={fps_expr},format=yuv420p[v{input_idx}]")
        }
        RenderVisualItem::VideoClip {
            speed,
            loop_clip,
            target_duration_secs,
            ..
        } => {
            let mut chain = vec![build_framing_filter(width, height, fit_mode)];
            if (speed - 1.0).abs() > 1e-4 {
                let pts_scale = 1.0 / f64::from(*speed);
                chain.push(format!("setpts={pts_scale:.6}*PTS"));
            }
            if *loop_clip || target_duration_secs.is_some() {
                let dur = item.duration_secs();
                chain.push(format!(
                    "trim=duration={},setpts=PTS-STARTPTS",
                    format_secs(dur)
                ));
            }
            chain.push("setsar=1".to_string());
            chain.push(format!("fps={fps_expr}"));
            chain.push("format=yuv420p".to_string());
            format!("[{input_idx}:v]{}[v{input_idx}]", chain.join(","))
        }
    }
}

/// Builds the complete, deterministic `ffmpeg` CLI argument vector for rendering `spec`
/// using the strictly-LGPL `encoder`.
pub fn build_render_ffmpeg_args(
    spec: &RenderSpec,
    encoder: LgplVideoEncoder,
) -> Result<Vec<String>> {
    build_render_ffmpeg_args_for_output(spec, &spec.output_path, encoder)
}

fn build_render_ffmpeg_args_for_output(
    spec: &RenderSpec,
    output_path: &Path,
    encoder: LgplVideoEncoder,
) -> Result<Vec<String>> {
    let total_duration = validate_render_spec(spec)?;
    let fps_expr = if spec.config.fps_den == 1 {
        spec.config.fps_num.to_string()
    } else {
        format!("{}/{}", spec.config.fps_num, spec.config.fps_den)
    };
    let sr = spec.config.audio_sample_rate_hz;

    let mut args = vec![
        "-v".to_string(),
        "error".to_string(),
        "-y".to_string(),
        "-progress".to_string(),
        "pipe:1".to_string(),
        "-nostats".to_string(),
    ];

    // Visual inputs: indices 0..spec.visuals.len()
    for item in &spec.visuals {
        match item {
            RenderVisualItem::VideoClip {
                source_path,
                in_secs,
                out_secs,
                speed,
                loop_clip,
                ..
            } => {
                if *loop_clip {
                    let source_needed = item.duration_secs() * f64::from(*speed);
                    args.push("-stream_loop".to_string());
                    args.push("-1".to_string());
                    if *in_secs > 1e-4 {
                        args.push("-ss".to_string());
                        args.push(format_secs(*in_secs));
                    }
                    args.push("-t".to_string());
                    args.push(format_secs(source_needed));
                } else {
                    args.push("-ss".to_string());
                    args.push(format_secs(*in_secs));
                    args.push("-to".to_string());
                    args.push(format_secs(*out_secs));
                }
                args.push("-i".to_string());
                args.push(source_path.to_string_lossy().into_owned());
            }
            RenderVisualItem::StillImage {
                source_path,
                duration_secs,
                ken_burns,
            } => {
                if *ken_burns == KenBurnsMode::None {
                    args.push("-loop".to_string());
                    args.push("1".to_string());
                    args.push("-t".to_string());
                    args.push(format_secs(*duration_secs));
                }
                args.push("-i".to_string());
                args.push(source_path.to_string_lossy().into_owned());
            }
        }
    }

    // Audio track inputs: indices spec.visuals.len()..
    for track in &spec.audio_tracks {
        args.push("-ss".to_string());
        args.push(format_secs(track.source_start_secs));
        args.push("-t".to_string());
        args.push(format_secs(track.duration_secs));
        args.push("-i".to_string());
        args.push(track.source_path.to_string_lossy().into_owned());
    }

    let mut filter_parts: Vec<String> = Vec::new();
    let mut video_concat_inputs = String::new();
    let mut audio_mix_labels: Vec<String> = Vec::new();
    let mut timeline_cursor_secs: f64 = 0.0;

    for (idx, item) in spec.visuals.iter().enumerate() {
        filter_parts.push(build_video_filter(idx, item, &spec.config, &fps_expr));
        video_concat_inputs.push_str(&format!("[v{idx}]"));

        if let RenderVisualItem::VideoClip {
            gain_db,
            mute_audio: false,
            speed,
            loop_clip,
            target_duration_secs,
            ..
        } = item
        {
            let mut chain = vec![
                format!("aresample={sr}"),
                "aformat=sample_fmts=fltp:channel_layouts=stereo".to_string(),
            ];
            chain.extend(build_atempo_filters(*speed));
            if *loop_clip || target_duration_secs.is_some() {
                let dur = item.duration_secs();
                chain.push(format!(
                    "atrim=duration={},asetpts=PTS-STARTPTS",
                    format_secs(dur)
                ));
            }
            if gain_db.abs() > 1e-4 {
                chain.push(format!("volume={gain_db:.2}dB"));
            }
            if timeline_cursor_secs > 1e-4 {
                let delay_ms = (timeline_cursor_secs * 1000.0).round() as u64;
                if delay_ms > 0 {
                    chain.push(format!("adelay={delay_ms}|{delay_ms}"));
                }
            }
            let label = format!("[aclip{idx}]");
            filter_parts.push(format!("[{idx}:a]{}{label}", chain.join(",")));
            audio_mix_labels.push(label);
        }

        timeline_cursor_secs += item.duration_secs();
    }

    if let Some(sub) = &spec.subtitle_burn_in {
        filter_parts.push(format!(
            "{video_concat_inputs}concat=n={}:v=1:a=0[vconcat]",
            spec.visuals.len()
        ));
        let sub_filter = build_subtitle_filter(sub);
        filter_parts.push(format!("[vconcat]{sub_filter},format=yuv420p[vout]"));
    } else {
        filter_parts.push(format!(
            "{video_concat_inputs}concat=n={}:v=1:a=0[vout]",
            spec.visuals.len()
        ));
    }

    let ducking_expr = if spec.ducking_keyframes.is_empty() {
        None
    } else {
        Some(build_ducking_volume_expr(&spec.ducking_keyframes))
    };

    for (track_idx, track) in spec.audio_tracks.iter().enumerate() {
        let input_idx = spec.visuals.len() + track_idx;
        let mut chain = vec![
            format!("aresample={sr}"),
            "aformat=sample_fmts=fltp:channel_layouts=stereo".to_string(),
        ];

        if track.gain_db.abs() > 1e-4 {
            chain.push(format!("volume={:.2}dB", track.gain_db));
        }

        if track.fade_in_secs > 1e-4 {
            let fade_in = track.fade_in_secs.min(track.duration_secs);
            chain.push(format!("afade=t=in:st=0:d={}", format_secs(fade_in)));
        }

        if track.fade_out_secs > 1e-4 {
            let fade_out = track.fade_out_secs.min(track.duration_secs);
            let fade_out_start = (track.duration_secs - fade_out).max(0.0);
            chain.push(format!(
                "afade=t=out:st={}:d={}",
                format_secs(fade_out_start),
                format_secs(fade_out)
            ));
        }

        if track.timeline_start_secs > 1e-4 {
            let delay_ms = (track.timeline_start_secs * 1000.0).round() as u64;
            if delay_ms > 0 {
                chain.push(format!("adelay={delay_ms}|{delay_ms}"));
            }
        }

        if track.apply_ducking {
            if let Some(expr) = &ducking_expr {
                chain.push(format!("volume=volume='{expr}':eval=frame"));
            }
        }

        let label = format!("[atrk{track_idx}]");
        filter_parts.push(format!("[{input_idx}:a]{}{label}", chain.join(",")));
        audio_mix_labels.push(label);
    }

    let dur_str = format_secs(total_duration);
    if audio_mix_labels.is_empty() {
        filter_parts.push(format!(
            "anullsrc=channel_layout=stereo:sample_rate={sr},atrim=duration={dur_str}[aout]"
        ));
    } else {
        let joined = audio_mix_labels.concat();
        filter_parts.push(format!(
            "{joined}amix=inputs={}:duration=longest:normalize=0,\
             apad=whole_dur={dur_str},atrim=duration={dur_str},alimiter=limit=0.95[aout]",
            audio_mix_labels.len()
        ));
    }

    let filter_complex = filter_parts.join(";");
    args.push("-filter_complex".to_string());
    args.push(filter_complex);
    args.push("-map".to_string());
    args.push("[vout]".to_string());
    args.push("-map".to_string());
    args.push("[aout]".to_string());

    let video_bitrate = format!("{}k", spec.config.video_bitrate_kbps);
    let gop_size = (spec.config.fps_num / spec.config.fps_den.max(1))
        .max(1)
        .saturating_mul(2);
    args.extend(encoder_args(
        encoder,
        Some(video_bitrate.as_str()),
        Some(gop_size),
    ));

    args.extend([
        "-c:a".to_string(),
        "aac".to_string(),
        "-b:a".to_string(),
        format!("{}k", spec.config.audio_bitrate_kbps),
        "-ar".to_string(),
        sr.to_string(),
        "-movflags".to_string(),
        "+faststart".to_string(),
        output_path.to_string_lossy().into_owned(),
    ]);

    Ok(args)
}

/// Parses a single `key=value` line from FFmpeg's `-progress pipe:1` output.
///
/// Returns `Some(seconds)` when an `out_time_us=<microseconds>` line contains a valid
/// non-negative timestamp.
fn parse_ffmpeg_out_time_us(line: &str) -> Option<f64> {
    let value = line.trim().strip_prefix("out_time_us=")?;
    let micros: i64 = value.trim().parse().ok()?;
    if micros < 0 {
        return None;
    }
    Some(micros as f64 / 1_000_000.0)
}

fn temp_render_path(output_path: &Path) -> PathBuf {
    let seq = TEMP_RENDER_COUNTER.fetch_add(1, Ordering::Relaxed);
    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("render");
    let ext = output_path
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty())
        .unwrap_or("mp4");
    let file_name = format!("{stem}.{}.{seq}.tmp.{ext}", std::process::id());
    match output_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

/// Renders a [`RenderSpec`] into an MP4 file using a strictly-LGPL FFmpeg video encoder.
///
/// - Resolves `ffmpeg` from `tools.require_ffmpeg()`.
/// - Discovers and selects the highest-priority strictly-LGPL encoder via [`crate::encoder`].
/// - Streams `-progress pipe:1` updates (`out_time_us=`) into `on_progress`.
/// - Terminates the child process cleanly when `cancel` is set, returning [`MediaError::Cancelled`].
/// - Writes output to a temporary sibling file and atomically renames it to `spec.output_path`.
pub fn render_mp4<F>(
    tools: &ToolPaths,
    spec: &RenderSpec,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<RenderResult>
where
    F: FnMut(RenderProgress),
{
    let total_secs = validate_render_spec(spec)?;

    if cancel.load(Ordering::SeqCst) {
        on_progress(RenderProgress {
            phase: "cancelled".to_string(),
            percent: 0.0,
            current_secs: 0.0,
            total_secs,
            cancelled: true,
        });
        return Err(MediaError::Cancelled);
    }

    let ffmpeg_bin = tools.require_ffmpeg()?;
    let available_encoders = probe_available_encoders(ffmpeg_bin)?;
    let encoder = select_lgpl_video_encoder_with_preference(
        &available_encoders,
        spec.config.preferred_encoder,
    )
    .ok_or_else(|| {
        MediaError::RenderFailed(
            "No strictly-LGPL video encoder available in ffmpeg (h264_nvenc, h264_mf, \
             h264_videotoolbox, libopenh264, mpeg4)"
                .to_string(),
        )
    })?;

    if let Some(parent) = spec.output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|err| MediaError::io(parent, err))?;
        }
    }

    let temp_path = temp_render_path(&spec.output_path);
    let args = build_render_ffmpeg_args_for_output(spec, &temp_path, encoder)?;

    on_progress(RenderProgress {
        phase: "rendering".to_string(),
        percent: 0.0,
        current_secs: 0.0,
        total_secs,
        cancelled: false,
    });

    let mut cmd = Command::new(ffmpeg_bin);
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd.spawn().map_err(|err| MediaError::io(ffmpeg_bin, err))?;

    let stderr_handle = child.stderr.take().map(|mut stderr_pipe| {
        thread::spawn(move || {
            let mut buf = String::new();
            let _ = stderr_pipe.read_to_string(&mut buf);
            buf
        })
    });

    let mut last_secs = 0.0;
    if let Some(stdout_pipe) = child.stdout.take() {
        let reader = BufReader::new(stdout_pipe);
        for line_res in reader.lines() {
            if cancel.load(Ordering::SeqCst) {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(&temp_path);
                on_progress(RenderProgress {
                    phase: "cancelled".to_string(),
                    percent: ((last_secs / total_secs) * 100.0).clamp(0.0, 100.0) as f32,
                    current_secs: last_secs,
                    total_secs,
                    cancelled: true,
                });
                return Err(MediaError::Cancelled);
            }

            let Ok(line) = line_res else {
                break;
            };

            if let Some(secs) = parse_ffmpeg_out_time_us(&line) {
                last_secs = secs.clamp(0.0, total_secs);
                let percent = ((last_secs / total_secs) * 100.0).clamp(0.0, 100.0) as f32;
                on_progress(RenderProgress {
                    phase: "rendering".to_string(),
                    percent,
                    current_secs: last_secs,
                    total_secs,
                    cancelled: false,
                });
            }
        }
    }

    let status = child
        .wait()
        .map_err(|err| MediaError::io(ffmpeg_bin, err))?;
    let stderr_text = stderr_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();

    if cancel.load(Ordering::SeqCst) {
        let _ = fs::remove_file(&temp_path);
        on_progress(RenderProgress {
            phase: "cancelled".to_string(),
            percent: ((last_secs / total_secs) * 100.0).clamp(0.0, 100.0) as f32,
            current_secs: last_secs,
            total_secs,
            cancelled: true,
        });
        return Err(MediaError::Cancelled);
    }

    if !status.success() {
        let _ = fs::remove_file(&temp_path);
        let trimmed = stderr_text.trim();
        let reason = if trimmed.is_empty() {
            format!("ffmpeg ({encoder}) exited with status {status}")
        } else {
            format!("ffmpeg ({encoder}) exited with status {status}: {trimmed}")
        };
        return Err(MediaError::RenderFailed(reason));
    }

    let is_non_empty = fs::metadata(&temp_path)
        .map(|meta| meta.is_file() && meta.len() > 0)
        .unwrap_or(false);
    if !is_non_empty {
        let _ = fs::remove_file(&temp_path);
        return Err(MediaError::RenderFailed(format!(
            "ffmpeg ({encoder}) produced missing or empty output '{}'",
            temp_path.display()
        )));
    }

    if let Err(rename_err) = fs::rename(&temp_path, &spec.output_path) {
        if spec.output_path.exists() {
            let _ = fs::remove_file(&spec.output_path);
            fs::rename(&temp_path, &spec.output_path).map_err(|err| {
                let _ = fs::remove_file(&temp_path);
                MediaError::io(&spec.output_path, err)
            })?;
        } else {
            let _ = fs::remove_file(&temp_path);
            return Err(MediaError::io(&spec.output_path, rename_err));
        }
    }

    on_progress(RenderProgress {
        phase: "done".to_string(),
        percent: 100.0,
        current_secs: total_secs,
        total_secs,
        cancelled: false,
    });

    Ok(RenderResult {
        output_path: spec.output_path.clone(),
        encoder_used: encoder.ffmpeg_name().to_string(),
        duration_secs: total_secs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arg_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        args.windows(2)
            .find(|pair| pair[0] == flag)
            .map(|pair| pair[1].as_str())
    }

    fn base_mixed_spec(fit_mode: FitMode) -> RenderSpec {
        RenderSpec {
            visuals: vec![
                RenderVisualItem::StillImage {
                    source_path: PathBuf::from("/assets/intro.png"),
                    duration_secs: 3.5,
                    ken_burns: KenBurnsMode::None,
                },
                RenderVisualItem::VideoClip {
                    source_path: PathBuf::from("/clips/scene1.mp4"),
                    in_secs: 1.0,
                    out_secs: 6.5,
                    gain_db: -2.0,
                    mute_audio: false,
                    speed: 1.0,
                    loop_clip: false,
                    target_duration_secs: None,
                },
                RenderVisualItem::VideoClip {
                    source_path: PathBuf::from("/clips/broll.mp4"),
                    in_secs: 0.0,
                    out_secs: 4.0,
                    gain_db: 0.0,
                    mute_audio: true,
                    speed: 1.0,
                    loop_clip: false,
                    target_duration_secs: None,
                },
            ],
            audio_tracks: Vec::new(),
            ducking_keyframes: Vec::new(),
            subtitle_burn_in: None,
            config: RenderConfig {
                resolution: ResolutionPreset::Vertical9x16,
                fit_mode,
                ..RenderConfig::default()
            },
            output_path: PathBuf::from("/out/short_9x16.mp4"),
        }
    }

    #[test]
    fn resolution_preset_dimensions_are_exact() {
        assert_eq!(ResolutionPreset::Vertical9x16.dimensions(), (1080, 1920));
        assert_eq!(ResolutionPreset::Landscape16x9.dimensions(), (1920, 1080));
        assert_eq!(
            ResolutionPreset::Custom {
                width: 1280,
                height: 720,
            }
            .dimensions(),
            (1280, 720)
        );
    }

    #[test]
    fn mixed_still_and_video_9x16_cover_crop_and_contain_pad_filtergraphs() {
        let cover_spec = base_mixed_spec(FitMode::CoverCrop);
        let cover_args =
            build_render_ffmpeg_args(&cover_spec, LgplVideoEncoder::H264Nvenc).expect("cover args");

        assert_eq!(arg_value(&cover_args, "-progress"), Some("pipe:1"));
        assert!(cover_args.iter().any(|arg| arg == "-nostats"));
        assert_eq!(arg_value(&cover_args, "-c:v"), Some("h264_nvenc"));
        assert_eq!(arg_value(&cover_args, "-c:a"), Some("aac"));
        assert_eq!(arg_value(&cover_args, "-b:a"), Some("192k"));
        assert_eq!(arg_value(&cover_args, "-ar"), Some("48000"));
        assert_eq!(arg_value(&cover_args, "-movflags"), Some("+faststart"));
        assert_eq!(
            cover_args.last().map(String::as_str),
            Some("/out/short_9x16.mp4")
        );

        assert!(cover_args
            .windows(2)
            .any(|w| w[0] == "-loop" && w[1] == "1"));
        assert!(cover_args
            .windows(2)
            .any(|w| w[0] == "-t" && w[1] == "3.500000"));

        let fc = arg_value(&cover_args, "-filter_complex").expect("missing -filter_complex");
        assert!(fc.contains(
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,\
             crop=1080:1920,setsar=1,fps=30,format=yuv420p[v0]"
        ));
        assert!(fc.contains(
            "[1:v]scale=1080:1920:force_original_aspect_ratio=increase,\
             crop=1080:1920,setsar=1,fps=30,format=yuv420p[v1]"
        ));
        assert!(fc.contains("[v0][v1][v2]concat=n=3:v=1:a=0[vout]"));
        assert!(fc.contains("[1:a]aresample=48000"));
        assert!(fc.contains("volume=-2.00dB"));
        assert!(fc.contains("adelay=3500|3500"));
        assert!(!fc.contains("[2:a]"));
        assert!(fc.contains("amix=inputs=1:duration=longest:normalize=0"));
        assert!(fc.contains("alimiter=limit=0.95[aout]"));

        let pad_spec = base_mixed_spec(FitMode::ContainPad);
        let pad_args =
            build_render_ffmpeg_args(&pad_spec, LgplVideoEncoder::LibOpenH264).expect("pad args");
        let pad_fc = arg_value(&pad_args, "-filter_complex").expect("missing -filter_complex");
        assert!(pad_fc.contains(
            "[0:v]scale=1080:1920:force_original_aspect_ratio=decrease,\
             pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps=30,format=yuv420p[v0]"
        ));
    }

    #[test]
    fn speed_slow_mo_and_atempo_chaining() {
        let spec = RenderSpec {
            visuals: vec![RenderVisualItem::VideoClip {
                source_path: PathBuf::from("/clips/flow_slowmo.mp4"),
                in_secs: 0.0,
                out_secs: 4.0,
                gain_db: 0.0,
                mute_audio: false,
                speed: 0.5,
                loop_clip: false,
                target_duration_secs: None,
            }],
            audio_tracks: Vec::new(),
            ducking_keyframes: Vec::new(),
            subtitle_burn_in: None,
            config: RenderConfig {
                resolution: ResolutionPreset::Vertical9x16,
                ..RenderConfig::default()
            },
            output_path: PathBuf::from("/out/slowmo.mp4"),
        };

        let total = validate_render_spec(&spec).expect("valid spec");
        assert!((total - 8.0).abs() < 1e-6);

        let args = build_render_ffmpeg_args(&spec, LgplVideoEncoder::H264Mf).expect("args");
        let fc = arg_value(&args, "-filter_complex").expect("missing -filter_complex");
        assert!(fc.contains("setpts=2.000000*PTS"));
        assert!(fc.contains("atempo=0.5000"));
        assert!(fc.contains("atrim=duration=8.000000"));

        // Verify extreme speed chaining stays within [0.5, 2.0] per atempo stage
        assert_eq!(build_atempo_filters(0.25), ["atempo=0.5", "atempo=0.5000"]);
        assert_eq!(build_atempo_filters(4.0), ["atempo=2.0", "atempo=2.0000"]);
    }

    #[test]
    fn loop_clip_uses_stream_loop_and_trims_to_target_duration() {
        let spec = RenderSpec {
            visuals: vec![RenderVisualItem::VideoClip {
                source_path: PathBuf::from("/clips/ambient_loop.mp4"),
                in_secs: 0.0,
                out_secs: 3.0,
                gain_db: -6.0,
                mute_audio: false,
                speed: 1.0,
                loop_clip: true,
                target_duration_secs: Some(12.0),
            }],
            audio_tracks: Vec::new(),
            ducking_keyframes: Vec::new(),
            subtitle_burn_in: None,
            config: RenderConfig {
                resolution: ResolutionPreset::Vertical9x16,
                ..RenderConfig::default()
            },
            output_path: PathBuf::from("/out/looped.mp4"),
        };

        let total = validate_render_spec(&spec).expect("valid spec");
        assert!((total - 12.0).abs() < 1e-6);

        let args = build_render_ffmpeg_args(&spec, LgplVideoEncoder::H264Nvenc).expect("args");
        assert!(args
            .windows(2)
            .any(|w| w[0] == "-stream_loop" && w[1] == "-1"));
        assert!(args.windows(2).any(|w| w[0] == "-t" && w[1] == "12.000000"));

        let fc = arg_value(&args, "-filter_complex").expect("missing -filter_complex");
        assert!(fc.contains("trim=duration=12.000000,setpts=PTS-STARTPTS"));
        assert!(fc.contains("atrim=duration=12.000000,asetpts=PTS-STARTPTS"));
    }

    #[test]
    fn ken_burns_zoom_in_and_zoom_out_pre_upscale_before_zoompan() {
        let spec = RenderSpec {
            visuals: vec![
                RenderVisualItem::StillImage {
                    source_path: PathBuf::from("/img/hero1.png"),
                    duration_secs: 4.0,
                    ken_burns: KenBurnsMode::ZoomIn,
                },
                RenderVisualItem::StillImage {
                    source_path: PathBuf::from("/img/hero2.png"),
                    duration_secs: 3.0,
                    ken_burns: KenBurnsMode::ZoomOut,
                },
            ],
            audio_tracks: Vec::new(),
            ducking_keyframes: Vec::new(),
            subtitle_burn_in: None,
            config: RenderConfig {
                resolution: ResolutionPreset::Vertical9x16,
                fps_num: 30,
                fps_den: 1,
                fit_mode: FitMode::CoverCrop,
                ..RenderConfig::default()
            },
            output_path: PathBuf::from("/out/ken_burns.mp4"),
        };

        let args = build_render_ffmpeg_args(&spec, LgplVideoEncoder::H264Nvenc).expect("args");
        // Ken Burns inputs must NOT pass -loop 1 (zoompan generates frames from a single image)
        assert!(!args.iter().any(|a| a == "-loop"));

        let fc = arg_value(&args, "-filter_complex").expect("missing -filter_complex");
        // 4x pre-upscale of 1080x1920 = 4320x7680
        assert!(fc.contains(
            "[0:v]scale=4320:7680:force_original_aspect_ratio=increase,crop=4320:7680,\
             zoompan=z='min(1.0+0.12*on/120,1.12)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':\
             d=120:s=1080x1920:fps=30,setsar=1,format=yuv420p[v0]"
        ));
        assert!(fc.contains(
            "[1:v]scale=4320:7680:force_original_aspect_ratio=increase,crop=4320:7680,\
             zoompan=z='max(1.12-0.12*on/90,1.0)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':\
             d=90:s=1080x1920:fps=30,setsar=1,format=yuv420p[v1]"
        ));
    }

    #[test]
    fn subtitle_burn_in_ass_and_srt_with_force_style_and_escaping() {
        // .ass on Windows path
        let mut ass_spec = base_mixed_spec(FitMode::CoverCrop);
        ass_spec.subtitle_burn_in = Some(SubtitleBurnIn {
            path: PathBuf::from(r"C:\Users\pwolf\subtitles\short_01.ass"),
            force_style: None,
        });
        let ass_args =
            build_render_ffmpeg_args(&ass_spec, LgplVideoEncoder::H264Nvenc).expect("ass args");
        let ass_fc = arg_value(&ass_args, "-filter_complex").expect("missing -filter_complex");
        assert!(ass_fc.contains("concat=n=3:v=1:a=0[vconcat]"));
        assert!(ass_fc.contains(
            "[vconcat]ass='C\\:/Users/pwolf/subtitles/short_01.ass',format=yuv420p[vout]"
        ));

        // .srt with force_style
        let mut srt_spec = base_mixed_spec(FitMode::CoverCrop);
        srt_spec.subtitle_burn_in = Some(SubtitleBurnIn {
            path: PathBuf::from("/tmp/captions/short.srt"),
            force_style: Some("FontName=Inter,FontSize=24,Alignment=2".to_string()),
        });
        let srt_args =
            build_render_ffmpeg_args(&srt_spec, LgplVideoEncoder::LibOpenH264).expect("srt args");
        let srt_fc = arg_value(&srt_args, "-filter_complex").expect("missing -filter_complex");
        assert!(srt_fc.contains(
            "[vconcat]subtitles='/tmp/captions/short.srt':\
             force_style='FontName=Inter,FontSize=24,Alignment=2',format=yuv420p[vout]"
        ));
    }

    #[test]
    fn audio_track_delay_fade_and_ducking_filtergraph() {
        let mut spec = base_mixed_spec(FitMode::CoverCrop);
        spec.audio_tracks = vec![
            RenderAudioTrack {
                source_path: PathBuf::from("/audio/voiceover.wav"),
                timeline_start_secs: 0.5,
                source_start_secs: 0.0,
                duration_secs: 8.0,
                gain_db: 1.5,
                fade_in_secs: 0.1,
                fade_out_secs: 0.25,
                apply_ducking: false,
            },
            RenderAudioTrack {
                source_path: PathBuf::from("/audio/music.mp3"),
                timeline_start_secs: 0.0,
                source_start_secs: 12.0,
                duration_secs: 13.0,
                gain_db: -14.0,
                fade_in_secs: 1.0,
                fade_out_secs: 2.0,
                apply_ducking: true,
            },
        ];
        spec.ducking_keyframes = vec![
            VolumeKeyframe {
                time_secs: 0.0,
                gain_db: 0.0,
            },
            VolumeKeyframe {
                time_secs: 1.0,
                gain_db: -12.0,
            },
            VolumeKeyframe {
                time_secs: 5.0,
                gain_db: -12.0,
            },
            VolumeKeyframe {
                time_secs: 6.0,
                gain_db: 0.0,
            },
        ];

        let args =
            build_render_ffmpeg_args(&spec, LgplVideoEncoder::H264Videotoolbox).expect("args");
        let fc = arg_value(&args, "-filter_complex").expect("missing -filter_complex");

        assert!(fc.contains("[3:a]"));
        assert!(fc.contains("[4:a]"));
        assert!(fc.contains("volume=1.50dB"));
        assert!(fc.contains("volume=-14.00dB"));
        assert!(fc.contains("afade=t=in:st=0:d=0.100000"));
        assert!(fc.contains("afade=t=out:st=7.750000:d=0.250000"));
        assert!(fc.contains("afade=t=in:st=0:d=1.000000"));
        assert!(fc.contains("afade=t=out:st=11.000000:d=2.000000"));
        assert!(fc.contains("adelay=500|500"));
        assert!(fc.contains("volume=volume='if(lt(t,1.000000)"));
        assert!(fc.contains(":eval=frame"));
        assert!(fc.contains("[aclip1][atrk0][atrk1]amix=inputs=3:duration=longest:normalize=0"));

        let voiceover_chain = fc
            .split(';')
            .find(|part| part.ends_with("[atrk0]"))
            .expect("voiceover chain");
        let music_chain = fc
            .split(';')
            .find(|part| part.ends_with("[atrk1]"))
            .expect("music chain");
        assert!(!voiceover_chain.contains(":eval=frame"));
        assert!(music_chain.contains(":eval=frame"));
    }

    #[test]
    fn silent_still_images_generate_anullsrc_audio() {
        let spec = RenderSpec {
            visuals: vec![RenderVisualItem::StillImage {
                source_path: PathBuf::from("/img/slide.jpg"),
                duration_secs: 5.0,
                ken_burns: KenBurnsMode::None,
            }],
            audio_tracks: Vec::new(),
            ducking_keyframes: Vec::new(),
            subtitle_burn_in: None,
            config: RenderConfig::default(),
            output_path: PathBuf::from("/out/silent.mp4"),
        };

        let args = build_render_ffmpeg_args(&spec, LgplVideoEncoder::Mpeg4).expect("args");
        let fc = arg_value(&args, "-filter_complex").expect("missing -filter_complex");
        assert!(fc.contains("anullsrc=channel_layout=stereo:sample_rate=48000"));
        assert!(fc.contains("atrim=duration=5.000000[aout]"));
        assert!(!fc.contains("amix="));
    }

    #[test]
    fn generated_args_never_contain_gpl_encoders() {
        let spec = base_mixed_spec(FitMode::CoverCrop);
        let encoders = [
            LgplVideoEncoder::H264Nvenc,
            LgplVideoEncoder::H264Mf,
            LgplVideoEncoder::H264Videotoolbox,
            LgplVideoEncoder::LibOpenH264,
            LgplVideoEncoder::Mpeg4,
        ];

        for encoder in encoders {
            let args = build_render_ffmpeg_args(&spec, encoder).expect("args");
            for arg in &args {
                let lower = arg.to_ascii_lowercase();
                assert!(!lower.contains("libx264"), "GPL encoder leaked: {arg}");
                assert!(!lower.contains("libx265"), "GPL encoder leaked: {arg}");
            }
        }
    }

    #[test]
    fn validation_rejects_invalid_specs() {
        let empty = RenderSpec {
            visuals: Vec::new(),
            audio_tracks: Vec::new(),
            ducking_keyframes: Vec::new(),
            subtitle_burn_in: None,
            config: RenderConfig::default(),
            output_path: PathBuf::from("/out/empty.mp4"),
        };
        assert!(matches!(
            build_render_ffmpeg_args(&empty, LgplVideoEncoder::LibOpenH264),
            Err(MediaError::InvalidInput(_))
        ));

        let mut bad_clip = base_mixed_spec(FitMode::CoverCrop);
        bad_clip.visuals = vec![RenderVisualItem::VideoClip {
            source_path: PathBuf::from("/clips/a.mp4"),
            in_secs: 5.0,
            out_secs: 5.0,
            gain_db: 0.0,
            mute_audio: true,
            speed: 1.0,
            loop_clip: false,
            target_duration_secs: None,
        }];
        assert!(matches!(
            build_render_ffmpeg_args(&bad_clip, LgplVideoEncoder::LibOpenH264),
            Err(MediaError::InvalidInput(_))
        ));

        let mut bad_speed = base_mixed_spec(FitMode::CoverCrop);
        bad_speed.visuals = vec![RenderVisualItem::VideoClip {
            source_path: PathBuf::from("/clips/a.mp4"),
            in_secs: 0.0,
            out_secs: 5.0,
            gain_db: 0.0,
            mute_audio: true,
            speed: 0.0,
            loop_clip: false,
            target_duration_secs: None,
        }];
        assert!(matches!(
            build_render_ffmpeg_args(&bad_speed, LgplVideoEncoder::LibOpenH264),
            Err(MediaError::InvalidInput(_))
        ));

        let mut bad_still = base_mixed_spec(FitMode::CoverCrop);
        bad_still.visuals = vec![RenderVisualItem::StillImage {
            source_path: PathBuf::from("/img/a.png"),
            duration_secs: -1.0,
            ken_burns: KenBurnsMode::None,
        }];
        assert!(matches!(
            build_render_ffmpeg_args(&bad_still, LgplVideoEncoder::LibOpenH264),
            Err(MediaError::InvalidInput(_))
        ));

        let mut odd_dims = base_mixed_spec(FitMode::CoverCrop);
        odd_dims.config.resolution = ResolutionPreset::Custom {
            width: 1081,
            height: 1920,
        };
        assert!(matches!(
            build_render_ffmpeg_args(&odd_dims, LgplVideoEncoder::LibOpenH264),
            Err(MediaError::InvalidInput(_))
        ));
    }

    #[test]
    fn parse_progress_out_time_us_handles_valid_and_invalid_lines() {
        assert_eq!(parse_ffmpeg_out_time_us("out_time_us=2500000"), Some(2.5));
        assert_eq!(parse_ffmpeg_out_time_us("out_time_us=0"), Some(0.0));
        assert_eq!(parse_ffmpeg_out_time_us("out_time_us=N/A"), None);
        assert_eq!(parse_ffmpeg_out_time_us("out_time_us=-500"), None);
        assert_eq!(parse_ffmpeg_out_time_us("frame=42"), None);
    }

    #[test]
    fn render_mp4_respects_pre_cancelled_flag() {
        let spec = base_mixed_spec(FitMode::CoverCrop);
        let tools = ToolPaths::new();
        let cancel = AtomicBool::new(true);
        let mut events = Vec::new();
        let result = render_mp4(&tools, &spec, &cancel, |p| events.push(p));

        assert!(matches!(result, Err(MediaError::Cancelled)));
        assert_eq!(events.len(), 1);
        assert!(events[0].cancelled);
    }
}
