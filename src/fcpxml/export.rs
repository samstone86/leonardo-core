//! Project-agnostic FCPXML 1.9 / 1.10 / 1.11 timeline exporter.
//!
//! Supports video clips, still images (e.g. 9:16 vertical stills), detached
//! J/L-cut dialogue audio on `lane="-1"`, anti-click fades, background music
//! on `lane="-2"` with speech-aware ducking (`Keyframes`, `Segmented`, or
//! `MarkersOnly`), and timeline/clip `<marker>` elements.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use quick_xml::events::{BytesEnd, BytesStart, Event};
use quick_xml::Writer;

use crate::audio_mix::{AudioMixPlan, MusicPlacement, VolumeKeyframe};
use crate::error::{MediaError, Result};
use crate::fs_util::atomic_write;
use crate::models::{DuckingFallbackMode, MediaMetadata, TimelineSettings};
use crate::time::{frame_duration, is_drop_frame, parse_smpte_timecode, RationalTime};
use crate::url_codec::path_to_file_url;

/// Small floating-point tolerance in seconds for keyframe and segment boundary checks.
const TIME_EPSILON: f64 = 1e-6;

/// Minimum allowed volume adjustment in dB for FCPXML `<adjust-volume>` and keyframes.
const MIN_VOLUME_DB: f32 = -96.0;

/// Maximum allowed volume adjustment in dB for FCPXML `<adjust-volume>` and keyframes.
const MAX_VOLUME_DB: f32 = 24.0;

/// Boundary fade duration in frames applied between adjacent segmented music clips.
const SEGMENT_BOUNDARY_FADE_FRAMES: i64 = 3;

/// Timeline or clip marker emitted as an FCPXML `<marker>` element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FcpxmlMarker {
    /// Offset relative to timeline start (for timeline markers) or clip start (for clip markers).
    pub offset: RationalTime,
    /// Human-readable marker label (`value="..."`).
    pub label: String,
}

impl FcpxmlMarker {
    /// Creates a new [`FcpxmlMarker`] at `offset` with `label`.
    pub fn new(offset: RationalTime, label: impl Into<String>) -> Self {
        Self {
            offset,
            label: label.into(),
        }
    }
}

/// Detached dialogue audio specification (J/L-cut overlap and fades) emitted on `lane="-1"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FcpxmlAudioClip {
    /// Positive J-cut pre-lap in timeline frames (clamped to timeline offset & source in-point).
    pub j_cut_frames: u32,
    /// Positive L-cut post-lap in timeline frames (clamped to remaining source duration).
    pub l_cut_frames: u32,
    /// Audio fade-in duration in timeline frames.
    pub fade_in_frames: u32,
    /// Audio fade-out duration in timeline frames.
    pub fade_out_frames: u32,
    /// FCPXML `audioRole` attribute (default `"dialogue"`).
    pub audio_role: String,
}

impl Default for FcpxmlAudioClip {
    fn default() -> Self {
        Self {
            j_cut_frames: 0,
            l_cut_frames: 0,
            fade_in_frames: 0,
            fade_out_frames: 0,
            audio_role: "dialogue".to_string(),
        }
    }
}

impl FcpxmlAudioClip {
    /// Returns `true` if any J/L overlap or audio fade is non-zero.
    pub fn has_any_effect(&self) -> bool {
        self.j_cut_frames > 0
            || self.l_cut_frames > 0
            || self.fade_in_frames > 0
            || self.fade_out_frames > 0
    }
}

/// A single visual item (video clip or still image) placed on the primary FCPXML `<spine>`.
#[derive(Debug, Clone, PartialEq)]
pub struct FcpxmlVideoItem {
    /// Path to the source video or still image file.
    pub source_path: PathBuf,
    /// Optional explicit display name; falls back to [`clip_display_name`] when `None`.
    pub display_name: Option<String>,
    /// When `true`, exported as a still image asset (`duration="0s"`, no audio).
    pub is_still_image: bool,
    /// Source in-point relative to the asset start (`0s` for still images).
    pub in_point: RationalTime,
    /// Played duration on the timeline.
    pub duration: RationalTime,
    /// Effective display width in pixels (falls back to timeline width if `None` or `0`).
    pub width: Option<u32>,
    /// Effective display height in pixels (falls back to timeline height if `None` or `0`).
    pub height: Option<u32>,
    /// Source frame rate numerator (falls back to timeline `fps_num` if `None` or `0`).
    pub fps_num: Option<u32>,
    /// Source frame rate denominator (falls back to timeline `fps_den` if `None` or `0`).
    pub fps_den: Option<u32>,
    /// Total snapped source media duration (used for `<asset duration="...">` and L-cut clamping).
    pub source_duration: Option<RationalTime>,
    /// Embedded SMPTE start timecode of the source asset (defaults to `0s`).
    pub source_start_tc: RationalTime,
    /// Whether the source asset uses drop-frame timecode (`None` infers from source fps).
    pub source_tc_is_drop_frame: Option<bool>,
    /// Whether the source asset contains audio (ignored when `is_still_image` is `true`).
    pub has_audio: bool,
    /// Source audio channel count (defaults to `2`).
    pub audio_channels: u8,
    /// Source audio sample rate in Hz (defaults to `48000`).
    pub audio_rate: u32,
    /// Optional clip volume adjustment in dB (omitted if `|db| < 0.05`).
    pub gain_db: Option<f32>,
    /// Optional detached J/L-cut dialogue audio configuration on `lane="-1"`.
    pub detached_audio: Option<FcpxmlAudioClip>,
    /// Optional per-clip markers anchored relative to this clip's start.
    pub markers: Vec<FcpxmlMarker>,
}

impl FcpxmlVideoItem {
    /// Creates a minimal video item with default format/audio settings.
    pub fn video(
        source_path: impl Into<PathBuf>,
        in_point: RationalTime,
        duration: RationalTime,
    ) -> Self {
        Self {
            source_path: source_path.into(),
            display_name: None,
            is_still_image: false,
            in_point,
            duration,
            width: None,
            height: None,
            fps_num: None,
            fps_den: None,
            source_duration: None,
            source_start_tc: RationalTime::zero(),
            source_tc_is_drop_frame: None,
            has_audio: false,
            audio_channels: 2,
            audio_rate: 48_000,
            gain_db: None,
            detached_audio: None,
            markers: Vec::new(),
        }
    }

    /// Creates a video item populated from probed [`MediaMetadata`] and fallback [`TimelineSettings`].
    pub fn from_metadata(
        source_path: impl Into<PathBuf>,
        in_point: RationalTime,
        duration: RationalTime,
        meta: &MediaMetadata,
        timeline: &TimelineSettings,
    ) -> Self {
        let (eff_w, eff_h) = effective_dimensions(meta.width, meta.height, meta.rotation);
        let width = (eff_w > 0).then_some(eff_w);
        let height = (eff_h > 0).then_some(eff_h);
        let fps_num = if meta.fps_num > 0 {
            meta.fps_num
        } else {
            timeline.fps_num
        };
        let fps_den = if meta.fps_den > 0 {
            meta.fps_den
        } else {
            timeline.fps_den
        };
        let (tc_fps_num, tc_fps_den) = match (meta.timecode_fps_num, meta.timecode_fps_den) {
            (Some(n), Some(d)) if n > 0 && d > 0 => (n, d),
            _ => (fps_num, fps_den),
        };
        let (source_start_tc, source_tc_is_drop_frame) = meta
            .timecode
            .as_deref()
            .and_then(|tc| parse_smpte_timecode(tc, tc_fps_num, tc_fps_den))
            .map(|(rt, is_df)| (rt, Some(is_df)))
            .unwrap_or_else(|| (RationalTime::zero(), Some(is_drop_frame(fps_num, fps_den))));

        let source_duration = if meta.duration_secs.is_finite() && meta.duration_secs > 0.0 {
            RationalTime::from_seconds_snapped(meta.duration_secs, fps_num, fps_den)
                .ok()
                .filter(|rt| rt.num > 0)
        } else {
            None
        };

        Self {
            source_path: source_path.into(),
            display_name: None,
            is_still_image: false,
            in_point,
            duration,
            width,
            height,
            fps_num: Some(fps_num),
            fps_den: Some(fps_den),
            source_duration,
            source_start_tc,
            source_tc_is_drop_frame,
            has_audio: meta.has_audio,
            audio_channels: meta.audio_channels.unwrap_or(2),
            audio_rate: meta.audio_sample_rate.unwrap_or(48_000),
            gain_db: None,
            detached_audio: None,
            markers: Vec::new(),
        }
    }

    /// Creates a still-image item (no audio, `duration="0s"` on `<asset>`).
    pub fn still_image(
        source_path: impl Into<PathBuf>,
        duration: RationalTime,
        width: Option<u32>,
        height: Option<u32>,
    ) -> Self {
        Self {
            source_path: source_path.into(),
            display_name: None,
            is_still_image: true,
            in_point: RationalTime::zero(),
            duration,
            width,
            height,
            fps_num: None,
            fps_den: None,
            source_duration: None,
            source_start_tc: RationalTime::zero(),
            source_tc_is_drop_frame: None,
            has_audio: false,
            audio_channels: 0,
            audio_rate: 48_000,
            gain_db: None,
            detached_audio: None,
            markers: Vec::new(),
        }
    }
}

/// Complete project-agnostic specification for exporting an FCPXML timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct FcpxmlTimelineSpec {
    /// Event and project name in `<event name="...">` and `<project name="...">`.
    pub project_name: String,
    /// Target timeline resolution, frame rate, and FCPXML version (`"1.9"`, `"1.10"`, `"1.11"`).
    pub timeline: TimelineSettings,
    /// Ordered primary-spine video clips and still images.
    pub items: Vec<FcpxmlVideoItem>,
    /// Optional precomputed music sequencing and ducking plan (`lane="-2"`).
    pub audio_mix: Option<AudioMixPlan>,
    /// Optional source durations (seconds) keyed by `MusicTrack::id` for music `<asset>` tags.
    pub music_track_durations: HashMap<String, f64>,
    /// Whether speech-aware ducking should be applied to music clips.
    pub ducking_active: bool,
    /// Ducking export strategy (`Keyframes`, `Segmented`, or `MarkersOnly`).
    pub ducking_mode: DuckingFallbackMode,
    /// Timeline-level markers (e.g. chapter markers), anchored to the first spine clip.
    pub timeline_markers: Vec<FcpxmlMarker>,
}

impl FcpxmlTimelineSpec {
    /// Creates a minimal timeline specification with no music, ducking, or timeline markers.
    pub fn new(
        project_name: impl Into<String>,
        timeline: TimelineSettings,
        items: Vec<FcpxmlVideoItem>,
    ) -> Self {
        Self {
            project_name: project_name.into(),
            timeline,
            items,
            audio_mix: None,
            music_track_durations: HashMap::new(),
            ducking_active: false,
            ducking_mode: DuckingFallbackMode::Keyframes,
            timeline_markers: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FormatKey {
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
}

#[derive(Debug, Clone)]
struct FormatResource {
    id: String,
    key: FormatKey,
    name: String,
    frame_duration: String,
    color_space: &'static str,
}

#[derive(Debug, Clone)]
struct AssetResource {
    id: String,
    name: String,
    src_url: String,
    format_id: String,
    start: RationalTime,
    start_str: String,
    duration: String,
    duration_time: Option<RationalTime>,
    tc_format: &'static str,
    has_audio: bool,
    audio_channels: u8,
    audio_rate: u32,
}

#[derive(Debug, Clone)]
struct AudioAssetResource {
    id: String,
    name: String,
    src_url: String,
    duration: String,
    audio_channels: u8,
    audio_rate: u32,
}

struct MusicRenderContext<'a> {
    timeline: &'a TimelineSettings,
    tc_format: &'static str,
    first_clip_start: RationalTime,
    one_frame_str: &'a str,
    music_asset_ids: &'a HashMap<PathBuf, String>,
    mix_plan: &'a AudioMixPlan,
    ducking_active: bool,
    ducking_mode: DuckingFallbackMode,
}

/// Generates a DaVinci Resolve compatible FCPXML document (`1.9`, `1.10`, or `1.11`) as a UTF-8
/// string from a project-agnostic [`FcpxmlTimelineSpec`].
pub fn export_fcpxml_timeline(spec: &FcpxmlTimelineSpec) -> Result<String> {
    let timeline = &spec.timeline;
    let version = timeline.fcpxml_version.trim();
    if !matches!(version, "1.9" | "1.10" | "1.11") {
        return Err(MediaError::FcpxmlExport(format!(
            "Unsupported FCPXML version '{version}' (supported: 1.9, 1.10, 1.11)"
        )));
    }

    if timeline.fps_num == 0 || timeline.fps_den == 0 {
        return Err(MediaError::FcpxmlExport(format!(
            "Invalid timeline frame rate {}/{}",
            timeline.fps_num, timeline.fps_den
        )));
    }
    if timeline.width == 0 || timeline.height == 0 {
        return Err(MediaError::FcpxmlExport(format!(
            "Invalid timeline dimensions {}x{}",
            timeline.width, timeline.height
        )));
    }

    let safe_project_name = if spec.project_name.trim().is_empty() {
        "Leonardo Timeline"
    } else {
        spec.project_name.trim()
    };

    let mut next_res_id: usize = 1;
    let mut formats: Vec<FormatResource> = Vec::new();
    let mut format_ids: HashMap<FormatKey, String> = HashMap::new();

    // r1 is always the timeline sequence format.
    let seq_format_key = FormatKey {
        width: timeline.width,
        height: timeline.height,
        fps_num: timeline.fps_num,
        fps_den: timeline.fps_den,
    };
    let seq_format_id = register_format(
        &mut formats,
        &mut format_ids,
        &mut next_res_id,
        seq_format_key,
    );

    // Collect distinct formats and assets referenced by spine items.
    let mut assets: Vec<AssetResource> = Vec::new();
    let mut asset_index_by_path: HashMap<PathBuf, usize> = HashMap::new();

    for item in &spec.items {
        if asset_index_by_path.contains_key(&item.source_path) {
            continue;
        }

        let width = item.width.filter(|&w| w > 0).unwrap_or(timeline.width);
        let height = item.height.filter(|&h| h > 0).unwrap_or(timeline.height);
        let (fps_num, fps_den) = if item.is_still_image {
            (timeline.fps_num, timeline.fps_den)
        } else {
            (
                item.fps_num.filter(|&n| n > 0).unwrap_or(timeline.fps_num),
                item.fps_den.filter(|&d| d > 0).unwrap_or(timeline.fps_den),
            )
        };

        let clip_format_key = FormatKey {
            width,
            height,
            fps_num,
            fps_den,
        };

        let asset_start = if item.is_still_image {
            RationalTime::zero()
        } else {
            item.source_start_tc
        };
        let is_df = if item.is_still_image {
            is_drop_frame(fps_num, fps_den)
        } else {
            item.source_tc_is_drop_frame
                .unwrap_or_else(|| is_drop_frame(fps_num, fps_den))
        };
        let asset_tc_format = if is_df { "DF" } else { "NDF" };

        let (asset_duration, asset_duration_time) = if item.is_still_image {
            ("0s".to_string(), None)
        } else if let Some(dur_rt) = item.source_duration.filter(|rt| rt.num > 0 && rt.den > 0) {
            (dur_rt.to_fcpxml_string(), Some(dur_rt))
        } else {
            ("0s".to_string(), None)
        };

        let has_audio = !item.is_still_image && item.has_audio;
        let audio_channels = if item.audio_channels > 0 {
            item.audio_channels
        } else {
            2
        };
        let audio_rate = if item.audio_rate > 0 {
            item.audio_rate
        } else {
            48_000
        };

        let format_id = register_format(
            &mut formats,
            &mut format_ids,
            &mut next_res_id,
            clip_format_key,
        );
        let asset_id = format!("r{next_res_id}");
        next_res_id += 1;

        let src_url = path_to_file_url(&item.source_path)?;
        let clip_name = item
            .display_name
            .clone()
            .unwrap_or_else(|| clip_display_name(&item.source_path));
        let start_str = asset_start.to_fcpxml_string();

        let idx = assets.len();
        assets.push(AssetResource {
            id: asset_id,
            name: clip_name,
            src_url,
            format_id,
            start: asset_start,
            start_str,
            duration: asset_duration,
            duration_time: asset_duration_time,
            tc_format: asset_tc_format,
            has_audio,
            audio_channels,
            audio_rate,
        });
        asset_index_by_path.insert(item.source_path.clone(), idx);
    }

    // Collect music assets from optional AudioMixPlan.
    let empty_mix = AudioMixPlan::default();
    let mix_plan = spec.audio_mix.as_ref().unwrap_or(&empty_mix);

    let mut music_assets: Vec<AudioAssetResource> = Vec::new();
    let mut music_asset_ids: HashMap<PathBuf, String> = HashMap::new();

    for placement in &mix_plan.music_placements {
        if music_asset_ids.contains_key(&placement.source_path) {
            continue;
        }
        let asset_id = format!("r{next_res_id}");
        next_res_id += 1;

        let src_url = path_to_file_url(&placement.source_path)?;
        let name = clip_display_name(&placement.source_path);
        let raw_dur = spec
            .music_track_durations
            .get(placement.track_id.as_str())
            .copied()
            .filter(|d| d.is_finite() && *d > 0.0)
            .unwrap_or(placement.source_start_secs + placement.duration_secs);
        let dur_str = if raw_dur.is_finite() && raw_dur > 0.0 {
            RationalTime::from_seconds_snapped(raw_dur, timeline.fps_num, timeline.fps_den)
                .unwrap_or_else(|_| RationalTime::zero())
                .to_fcpxml_string()
        } else {
            "0s".to_string()
        };

        music_asset_ids.insert(placement.source_path.clone(), asset_id.clone());
        music_assets.push(AudioAssetResource {
            id: asset_id,
            name,
            src_url,
            duration: dur_str,
            audio_channels: 2,
            audio_rate: 48_000,
        });
    }

    // Precompute exact rational timeline offsets and total sequence duration.
    let mut item_offsets: Vec<RationalTime> = Vec::with_capacity(spec.items.len());
    let mut running_offset = RationalTime::zero();
    for (idx, item) in spec.items.iter().enumerate() {
        if item.duration.den == 0 || item.in_point.den == 0 {
            return Err(MediaError::FcpxmlExport(format!(
                "Timeline item #{idx} ('{}') has an invalid zero timebase denominator",
                item.source_path.display()
            )));
        }
        item_offsets.push(running_offset);
        running_offset = running_offset.add(item.duration)?;
    }

    let total_duration_str = running_offset.to_fcpxml_string();
    let tc_format = if is_drop_frame(timeline.fps_num, timeline.fps_den) {
        "DF"
    } else {
        "NDF"
    };
    let one_frame_str = frame_duration(timeline.fps_num, timeline.fps_den).to_fcpxml_string();
    let has_music_or_markers = !mix_plan.music_placements.is_empty()
        || (spec.ducking_active
            && matches!(
                spec.ducking_mode,
                DuckingFallbackMode::Segmented | DuckingFallbackMode::MarkersOnly
            )
            && !mix_plan.duck_markers.is_empty());

    // Build XML body using quick-xml Writer with 4-space indentation.
    let mut writer = Writer::new_with_indent(Vec::new(), b' ', 4);

    let mut fcpxml_tag = BytesStart::new("fcpxml");
    fcpxml_tag.push_attribute(("version", version));
    write_event(&mut writer, Event::Start(fcpxml_tag))?;

    // <resources>
    write_event(&mut writer, Event::Start(BytesStart::new("resources")))?;

    for fmt in &formats {
        let mut elem = BytesStart::new("format");
        let w = fmt.key.width.to_string();
        let h = fmt.key.height.to_string();
        elem.push_attribute(("id", fmt.id.as_str()));
        elem.push_attribute(("name", fmt.name.as_str()));
        elem.push_attribute(("frameDuration", fmt.frame_duration.as_str()));
        elem.push_attribute(("width", w.as_str()));
        elem.push_attribute(("height", h.as_str()));
        elem.push_attribute(("colorSpace", fmt.color_space));
        write_event(&mut writer, Event::Empty(elem))?;
    }

    for asset in &assets {
        let mut elem = BytesStart::new("asset");
        elem.push_attribute(("id", asset.id.as_str()));
        elem.push_attribute(("name", asset.name.as_str()));
        elem.push_attribute(("start", asset.start_str.as_str()));
        elem.push_attribute(("duration", asset.duration.as_str()));
        elem.push_attribute(("hasVideo", "1"));
        elem.push_attribute(("videoSources", "1"));
        elem.push_attribute(("format", asset.format_id.as_str()));

        let channels_str = asset.audio_channels.to_string();
        let rate_str = asset.audio_rate.to_string();
        if asset.has_audio {
            elem.push_attribute(("hasAudio", "1"));
            elem.push_attribute(("audioSources", "1"));
            elem.push_attribute(("audioChannels", channels_str.as_str()));
            elem.push_attribute(("audioRate", rate_str.as_str()));
        }

        write_event(&mut writer, Event::Start(elem))?;
        let mut media_rep = BytesStart::new("media-rep");
        media_rep.push_attribute(("kind", "original-media"));
        media_rep.push_attribute(("src", asset.src_url.as_str()));
        write_event(&mut writer, Event::Empty(media_rep))?;
        write_event(&mut writer, Event::End(BytesEnd::new("asset")))?;
    }

    for music_asset in &music_assets {
        let mut elem = BytesStart::new("asset");
        let channels_str = music_asset.audio_channels.to_string();
        let rate_str = music_asset.audio_rate.to_string();
        elem.push_attribute(("id", music_asset.id.as_str()));
        elem.push_attribute(("name", music_asset.name.as_str()));
        elem.push_attribute(("start", "0s"));
        elem.push_attribute(("duration", music_asset.duration.as_str()));
        elem.push_attribute(("hasAudio", "1"));
        elem.push_attribute(("audioSources", "1"));
        elem.push_attribute(("audioChannels", channels_str.as_str()));
        elem.push_attribute(("audioRate", rate_str.as_str()));

        write_event(&mut writer, Event::Start(elem))?;
        let mut media_rep = BytesStart::new("media-rep");
        media_rep.push_attribute(("kind", "original-media"));
        media_rep.push_attribute(("src", music_asset.src_url.as_str()));
        write_event(&mut writer, Event::Empty(media_rep))?;
        write_event(&mut writer, Event::End(BytesEnd::new("asset")))?;
    }

    write_event(&mut writer, Event::End(BytesEnd::new("resources")))?;

    // <library><event><project><sequence><spine>
    write_event(&mut writer, Event::Start(BytesStart::new("library")))?;

    let mut event_tag = BytesStart::new("event");
    event_tag.push_attribute(("name", safe_project_name));
    write_event(&mut writer, Event::Start(event_tag))?;

    let mut project_tag = BytesStart::new("project");
    project_tag.push_attribute(("name", safe_project_name));
    write_event(&mut writer, Event::Start(project_tag))?;

    let mut seq_tag = BytesStart::new("sequence");
    seq_tag.push_attribute(("format", seq_format_id.as_str()));
    seq_tag.push_attribute(("duration", total_duration_str.as_str()));
    seq_tag.push_attribute(("tcStart", "0s"));
    seq_tag.push_attribute(("tcFormat", tc_format));
    write_event(&mut writer, Event::Start(seq_tag))?;

    write_event(&mut writer, Event::Start(BytesStart::new("spine")))?;

    for (item_idx, (item, offset)) in spec.items.iter().zip(item_offsets.iter()).enumerate() {
        let Some(&asset_idx) = asset_index_by_path.get(&item.source_path) else {
            return Err(MediaError::FcpxmlExport(format!(
                "Internal error: missing asset ID for '{}'",
                item.source_path.display()
            )));
        };
        let asset = &assets[asset_idx];

        let clip_name = item
            .display_name
            .clone()
            .unwrap_or_else(|| clip_display_name(&item.source_path));
        let offset_str = offset.to_fcpxml_string();
        let effective_in = if item.is_still_image {
            RationalTime::zero()
        } else {
            item.in_point
        };
        let clip_start = asset.start.add(effective_in)?;
        let start_str = clip_start.to_fcpxml_string();
        let duration_str = item.duration.to_fcpxml_string();

        let detached_cfg = item
            .detached_audio
            .as_ref()
            .filter(|cfg| asset.has_audio && cfg.has_any_effect());
        let use_detached_audio = detached_cfg.is_some();

        let mut clip_tag = BytesStart::new("asset-clip");
        clip_tag.push_attribute(("name", clip_name.as_str()));
        clip_tag.push_attribute(("ref", asset.id.as_str()));
        clip_tag.push_attribute(("offset", offset_str.as_str()));
        clip_tag.push_attribute(("start", start_str.as_str()));
        clip_tag.push_attribute(("duration", duration_str.as_str()));
        clip_tag.push_attribute(("format", asset.format_id.as_str()));
        clip_tag.push_attribute(("tcFormat", asset.tc_format));
        if use_detached_audio {
            clip_tag.push_attribute(("srcEnable", "video"));
        }
        clip_tag.push_attribute(("enabled", "1"));

        let volume_db = if item.is_still_image {
            None
        } else {
            item.gain_db.filter(|db| db.is_finite() && db.abs() >= 0.05)
        };
        let attach_music = item_idx == 0 && has_music_or_markers;
        let attach_timeline_markers = item_idx == 0 && !spec.timeline_markers.is_empty();
        let has_children = use_detached_audio
            || volume_db.is_some()
            || attach_music
            || attach_timeline_markers
            || !item.markers.is_empty();

        if has_children {
            write_event(&mut writer, Event::Start(clip_tag))?;

            if let Some(audio_cfg) = detached_cfg {
                write_detached_jl_audio(
                    &mut writer,
                    item,
                    audio_cfg,
                    asset,
                    &clip_name,
                    *offset,
                    clip_start,
                    volume_db,
                    timeline,
                )?;
            } else if let Some(db) = volume_db {
                let amount = format!("{db:+.1}dB");
                let mut vol_tag = BytesStart::new("adjust-volume");
                vol_tag.push_attribute(("amount", amount.as_str()));
                write_event(&mut writer, Event::Empty(vol_tag))?;
            }

            if attach_music {
                let music_ctx = MusicRenderContext {
                    timeline,
                    tc_format,
                    first_clip_start: clip_start,
                    one_frame_str: &one_frame_str,
                    music_asset_ids: &music_asset_ids,
                    mix_plan,
                    ducking_active: spec.ducking_active,
                    ducking_mode: spec.ducking_mode,
                };
                write_music_and_markers(&mut writer, &music_ctx)?;
            }

            if attach_timeline_markers {
                for marker in &spec.timeline_markers {
                    let marker_start = clip_start.add(marker.offset)?;
                    let marker_start_str = marker_start.to_fcpxml_string();
                    write_marker(
                        &mut writer,
                        &marker_start_str,
                        &one_frame_str,
                        &marker.label,
                    )?;
                }
            }

            for marker in &item.markers {
                let marker_start = clip_start.add(marker.offset)?;
                let marker_start_str = marker_start.to_fcpxml_string();
                write_marker(
                    &mut writer,
                    &marker_start_str,
                    &one_frame_str,
                    &marker.label,
                )?;
            }

            write_event(&mut writer, Event::End(BytesEnd::new("asset-clip")))?;
        } else {
            write_event(&mut writer, Event::Empty(clip_tag))?;
        }
    }

    write_event(&mut writer, Event::End(BytesEnd::new("spine")))?;
    write_event(&mut writer, Event::End(BytesEnd::new("sequence")))?;
    write_event(&mut writer, Event::End(BytesEnd::new("project")))?;
    write_event(&mut writer, Event::End(BytesEnd::new("event")))?;
    write_event(&mut writer, Event::End(BytesEnd::new("library")))?;
    write_event(&mut writer, Event::End(BytesEnd::new("fcpxml")))?;

    let body_bytes = writer.into_inner();
    let body = String::from_utf8(body_bytes).map_err(|err| {
        MediaError::FcpxmlExport(format!("Generated FCPXML is not valid UTF-8: {err}"))
    })?;

    Ok(format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE fcpxml>\n{body}\n"
    ))
}

/// Atomically exports an [`FcpxmlTimelineSpec`] to `output_path`.
pub fn export_fcpxml_timeline_to_file(spec: &FcpxmlTimelineSpec, output_path: &Path) -> Result<()> {
    let xml = export_fcpxml_timeline(spec)?;
    atomic_write(output_path, xml.as_bytes())
}

#[allow(clippy::too_many_arguments)]
fn write_detached_jl_audio(
    writer: &mut Writer<Vec<u8>>,
    item: &FcpxmlVideoItem,
    audio_cfg: &FcpxmlAudioClip,
    asset: &AssetResource,
    clip_name: &str,
    timeline_offset: RationalTime,
    parent_clip_start: RationalTime,
    volume_db: Option<f32>,
    timeline: &TimelineSettings,
) -> Result<()> {
    let one_frame = frame_duration(timeline.fps_num, timeline.fps_den);
    let j_frames = i64::from(audio_cfg.j_cut_frames);
    let l_frames = i64::from(audio_cfg.l_cut_frames);

    let raw_j = scale_frame_duration(one_frame, j_frames)?;
    let max_j_timeline = clamp_non_negative(timeline_offset);
    let max_j_source = clamp_non_negative(item.in_point);
    let j_time = rational_min(raw_j, rational_min(max_j_timeline, max_j_source));

    let raw_l = scale_frame_duration(one_frame, l_frames)?;
    let l_time = if let Some(src_dur) = asset.duration_time {
        let clip_out = item.in_point.add(item.duration)?;
        let remaining = clamp_non_negative(src_dur.sub(clip_out)?);
        rational_min(raw_l, remaining)
    } else {
        raw_l
    };

    let audio_local_offset = parent_clip_start.sub(j_time)?;
    let audio_start = asset.start.add(item.in_point)?.sub(j_time)?;
    let audio_duration = item.duration.add(j_time)?.add(l_time)?;

    let audio_name = format!("{clip_name} (Audio)");
    let offset_str = audio_local_offset.to_fcpxml_string();
    let start_str = audio_start.to_fcpxml_string();
    let duration_str = audio_duration.to_fcpxml_string();
    let audio_role = if audio_cfg.audio_role.trim().is_empty() {
        "dialogue"
    } else {
        audio_cfg.audio_role.as_str()
    };

    let mut audio_tag = BytesStart::new("asset-clip");
    audio_tag.push_attribute(("name", audio_name.as_str()));
    audio_tag.push_attribute(("ref", asset.id.as_str()));
    audio_tag.push_attribute(("lane", "-1"));
    audio_tag.push_attribute(("offset", offset_str.as_str()));
    audio_tag.push_attribute(("start", start_str.as_str()));
    audio_tag.push_attribute(("duration", duration_str.as_str()));
    audio_tag.push_attribute(("format", asset.format_id.as_str()));
    audio_tag.push_attribute(("tcFormat", asset.tc_format));
    audio_tag.push_attribute(("srcEnable", "audio"));
    audio_tag.push_attribute(("audioRole", audio_role));
    audio_tag.push_attribute(("enabled", "1"));

    let fade_in_rt = if audio_cfg.fade_in_frames > 0 {
        let rt = scale_frame_duration(one_frame, i64::from(audio_cfg.fade_in_frames))?;
        (rt.num > 0).then_some(rt)
    } else {
        None
    };
    let fade_out_rt = if audio_cfg.fade_out_frames > 0 {
        let rt = scale_frame_duration(one_frame, i64::from(audio_cfg.fade_out_frames))?;
        (rt.num > 0).then_some(rt)
    } else {
        None
    };

    let has_children = volume_db.is_some() || fade_in_rt.is_some() || fade_out_rt.is_some();
    if !has_children {
        return write_event(writer, Event::Empty(audio_tag));
    }

    write_event(writer, Event::Start(audio_tag))?;
    if let Some(db) = volume_db {
        let amount = format!("{db:+.1}dB");
        let mut vol_tag = BytesStart::new("adjust-volume");
        vol_tag.push_attribute(("amount", amount.as_str()));
        write_event(writer, Event::Empty(vol_tag))?;
    }
    if let Some(fade_in) = fade_in_rt {
        let dur_str = fade_in.to_fcpxml_string();
        write_fade(writer, "fadeIn", &dur_str, Some("easeInOut"))?;
    }
    if let Some(fade_out) = fade_out_rt {
        let dur_str = fade_out.to_fcpxml_string();
        write_fade(writer, "fadeOut", &dur_str, Some("easeInOut"))?;
    }
    write_event(writer, Event::End(BytesEnd::new("asset-clip")))
}

fn write_music_and_markers(
    writer: &mut Writer<Vec<u8>>,
    ctx: &MusicRenderContext<'_>,
) -> Result<()> {
    if !ctx.ducking_active {
        for placement in &ctx.mix_plan.music_placements {
            write_static_music_placement(writer, ctx, placement)?;
        }
        return Ok(());
    }

    match ctx.ducking_mode {
        DuckingFallbackMode::Keyframes => {
            for placement in &ctx.mix_plan.music_placements {
                write_keyframed_music_placement(writer, ctx, placement)?;
            }
        }
        DuckingFallbackMode::Segmented => {
            for placement in &ctx.mix_plan.music_placements {
                write_segmented_music_placement(writer, ctx, placement)?;
            }
            write_duck_markers(writer, ctx)?;
        }
        DuckingFallbackMode::MarkersOnly => {
            for placement in &ctx.mix_plan.music_placements {
                write_static_music_placement(writer, ctx, placement)?;
            }
            write_duck_markers(writer, ctx)?;
        }
    }

    Ok(())
}

fn write_static_music_placement(
    writer: &mut Writer<Vec<u8>>,
    ctx: &MusicRenderContext<'_>,
    placement: &MusicPlacement,
) -> Result<()> {
    let Some(asset_id) = ctx.music_asset_ids.get(&placement.source_path) else {
        return Ok(());
    };
    let fps_num = ctx.timeline.fps_num;
    let fps_den = ctx.timeline.fps_den;

    let tl_start_secs = placement.timeline_start_secs.max(0.0);
    let src_start_secs = placement.source_start_secs.max(0.0);
    let dur_secs = placement.duration_secs.max(0.0);

    let tl_start = RationalTime::from_seconds_snapped(tl_start_secs, fps_num, fps_den)?;
    let local_offset = ctx.first_clip_start.add(tl_start)?;
    let src_start = RationalTime::from_seconds_snapped(src_start_secs, fps_num, fps_den)?;
    let dur = RationalTime::from_seconds_snapped(dur_secs, fps_num, fps_den)?;
    if dur.num <= 0 {
        return Ok(());
    }

    let fade_in = snapped_optional_fade(placement.fade_in_secs, dur, fps_num, fps_den)?;
    let fade_out = snapped_optional_fade(placement.fade_out_secs, dur, fps_num, fps_den)?;
    let volume_db = (placement.gain_db.is_finite() && placement.gain_db.abs() >= 0.05)
        .then_some(placement.gain_db);

    let name = clip_display_name(&placement.source_path);
    let offset_str = local_offset.to_fcpxml_string();
    let start_str = src_start.to_fcpxml_string();
    let dur_str = dur.to_fcpxml_string();

    let clip_tag = build_music_clip_tag(
        &name,
        asset_id,
        &offset_str,
        &start_str,
        &dur_str,
        ctx.tc_format,
    );

    if volume_db.is_none() && fade_in.is_none() && fade_out.is_none() {
        return write_event(writer, Event::Empty(clip_tag));
    }

    write_event(writer, Event::Start(clip_tag))?;
    if let Some(db) = volume_db {
        let amount = format_db_value(db);
        let mut vol_tag = BytesStart::new("adjust-volume");
        vol_tag.push_attribute(("amount", amount.as_str()));
        write_event(writer, Event::Empty(vol_tag))?;
    }
    if let Some(fi) = fade_in {
        let fi_str = fi.to_fcpxml_string();
        write_fade(writer, "fadeIn", &fi_str, Some("easeInOut"))?;
    }
    if let Some(fo) = fade_out {
        let fo_str = fo.to_fcpxml_string();
        write_fade(writer, "fadeOut", &fo_str, Some("easeInOut"))?;
    }
    write_event(writer, Event::End(BytesEnd::new("asset-clip")))
}

fn write_keyframed_music_placement(
    writer: &mut Writer<Vec<u8>>,
    ctx: &MusicRenderContext<'_>,
    placement: &MusicPlacement,
) -> Result<()> {
    let Some(asset_id) = ctx.music_asset_ids.get(&placement.source_path) else {
        return Ok(());
    };
    let fps_num = ctx.timeline.fps_num;
    let fps_den = ctx.timeline.fps_den;

    let tl_start_secs = placement.timeline_start_secs.max(0.0);
    let src_start_secs = placement.source_start_secs.max(0.0);
    let dur_secs = placement.duration_secs.max(0.0);

    let tl_start = RationalTime::from_seconds_snapped(tl_start_secs, fps_num, fps_den)?;
    let local_offset = ctx.first_clip_start.add(tl_start)?;
    let src_start = RationalTime::from_seconds_snapped(src_start_secs, fps_num, fps_den)?;
    let dur = RationalTime::from_seconds_snapped(dur_secs, fps_num, fps_den)?;
    if dur.num <= 0 {
        return Ok(());
    }

    let fade_in = snapped_optional_fade(placement.fade_in_secs, dur, fps_num, fps_den)?;
    let fade_out = snapped_optional_fade(placement.fade_out_secs, dur, fps_num, fps_den)?;

    let name = clip_display_name(&placement.source_path);
    let offset_str = local_offset.to_fcpxml_string();
    let start_str = src_start.to_fcpxml_string();
    let dur_str = dur.to_fcpxml_string();

    let clip_tag = build_music_clip_tag(
        &name,
        asset_id,
        &offset_str,
        &start_str,
        &dur_str,
        ctx.tc_format,
    );
    write_event(writer, Event::Start(clip_tag))?;

    let snapped_kfs =
        collect_snapped_keyframes(placement, &ctx.mix_plan.ducking_keyframes, fps_num, fps_den)?;

    if !snapped_kfs.is_empty() {
        let base_amount = format_db_value(placement.gain_db);
        let mut vol_tag = BytesStart::new("adjust-volume");
        vol_tag.push_attribute(("amount", base_amount.as_str()));
        write_event(writer, Event::Start(vol_tag))?;

        let mut param_tag = BytesStart::new("param");
        param_tag.push_attribute(("name", "amount"));
        write_event(writer, Event::Start(param_tag))?;

        write_event(writer, Event::Start(BytesStart::new("keyframeAnimation")))?;
        for (kf_time, kf_db) in &snapped_kfs {
            let time_str = kf_time.to_fcpxml_string();
            let val_str = format_db_value(*kf_db);
            let mut kf_tag = BytesStart::new("keyframe");
            kf_tag.push_attribute(("time", time_str.as_str()));
            kf_tag.push_attribute(("value", val_str.as_str()));
            write_event(writer, Event::Empty(kf_tag))?;
        }
        write_event(writer, Event::End(BytesEnd::new("keyframeAnimation")))?;
        write_event(writer, Event::End(BytesEnd::new("param")))?;
        write_event(writer, Event::End(BytesEnd::new("adjust-volume")))?;
    } else if placement.gain_db.is_finite() && placement.gain_db.abs() >= 0.05 {
        let amount = format_db_value(placement.gain_db);
        let mut vol_tag = BytesStart::new("adjust-volume");
        vol_tag.push_attribute(("amount", amount.as_str()));
        write_event(writer, Event::Empty(vol_tag))?;
    }

    if let Some(fi) = fade_in {
        let fi_str = fi.to_fcpxml_string();
        write_fade(writer, "fadeIn", &fi_str, Some("easeInOut"))?;
    }
    if let Some(fo) = fade_out {
        let fo_str = fo.to_fcpxml_string();
        write_fade(writer, "fadeOut", &fo_str, Some("easeInOut"))?;
    }

    write_event(writer, Event::End(BytesEnd::new("asset-clip")))
}

fn write_segmented_music_placement(
    writer: &mut Writer<Vec<u8>>,
    ctx: &MusicRenderContext<'_>,
    placement: &MusicPlacement,
) -> Result<()> {
    let Some(asset_id) = ctx.music_asset_ids.get(&placement.source_path) else {
        return Ok(());
    };
    let fps_num = ctx.timeline.fps_num;
    let fps_den = ctx.timeline.fps_den;

    let tl_start_secs = placement.timeline_start_secs.max(0.0);
    let src_start_secs = placement.source_start_secs.max(0.0);
    let placement_start_rt = RationalTime::from_seconds_snapped(tl_start_secs, fps_num, fps_den)?;
    let placement_src_start_rt =
        RationalTime::from_seconds_snapped(src_start_secs, fps_num, fps_den)?;

    let mut sub_segments: Vec<(RationalTime, RationalTime, f32)> = Vec::new();
    if ctx.mix_plan.ducking_segments.is_empty() {
        let dur_secs = placement.duration_secs.max(0.0);
        let dur_rt = RationalTime::from_seconds_snapped(dur_secs, fps_num, fps_den)?;
        if dur_rt.num > 0 {
            sub_segments.push((placement_start_rt, dur_rt, 0.0));
        }
    } else {
        for seg in &ctx.mix_plan.ducking_segments {
            let sub_start = placement.timeline_start_secs.max(seg.start_secs);
            let sub_end = placement.timeline_end_secs.min(seg.end_secs);
            if sub_end <= sub_start + TIME_EPSILON {
                continue;
            }
            let start_rt =
                RationalTime::from_seconds_snapped(sub_start.max(0.0), fps_num, fps_den)?;
            let end_rt = RationalTime::from_seconds_snapped(sub_end.max(0.0), fps_num, fps_den)?;
            let dur_rt = end_rt.sub(start_rt)?;
            if dur_rt.num <= 0 {
                continue;
            }
            sub_segments.push((start_rt, dur_rt, seg.gain_db));
        }
    }

    let one_frame = frame_duration(fps_num, fps_den);
    let boundary_fade = scale_frame_duration(one_frame, SEGMENT_BOUNDARY_FADE_FRAMES)?;
    let base_name = clip_display_name(&placement.source_path);
    let total_subs = sub_segments.len();

    for (idx, &(seg_start_rt, seg_dur_rt, seg_gain_db)) in sub_segments.iter().enumerate() {
        let local_offset = ctx.first_clip_start.add(seg_start_rt)?;
        let delta_from_placement = clamp_non_negative(seg_start_rt.sub(placement_start_rt)?);
        let src_start = placement_src_start_rt.add(delta_from_placement)?;
        let combined_db = (placement.gain_db + seg_gain_db).clamp(MIN_VOLUME_DB, MAX_VOLUME_DB);

        let fade_in = if idx == 0 {
            snapped_optional_fade(placement.fade_in_secs, seg_dur_rt, fps_num, fps_den)?
        } else {
            let clamped = rational_min(boundary_fade, seg_dur_rt);
            (clamped.num > 0).then_some(clamped)
        };
        let fade_out = if idx + 1 == total_subs {
            snapped_optional_fade(placement.fade_out_secs, seg_dur_rt, fps_num, fps_den)?
        } else {
            let clamped = rational_min(boundary_fade, seg_dur_rt);
            (clamped.num > 0).then_some(clamped)
        };

        let offset_str = local_offset.to_fcpxml_string();
        let start_str = src_start.to_fcpxml_string();
        let dur_str = seg_dur_rt.to_fcpxml_string();
        let amount_str = format_db_value(combined_db);

        let clip_tag = build_music_clip_tag(
            &base_name,
            asset_id,
            &offset_str,
            &start_str,
            &dur_str,
            ctx.tc_format,
        );
        write_event(writer, Event::Start(clip_tag))?;

        let mut vol_tag = BytesStart::new("adjust-volume");
        vol_tag.push_attribute(("amount", amount_str.as_str()));
        write_event(writer, Event::Empty(vol_tag))?;

        if let Some(fi) = fade_in {
            let fi_str = fi.to_fcpxml_string();
            write_fade(writer, "fadeIn", &fi_str, Some("easeInOut"))?;
        }
        if let Some(fo) = fade_out {
            let fo_str = fo.to_fcpxml_string();
            write_fade(writer, "fadeOut", &fo_str, Some("easeInOut"))?;
        }

        write_event(writer, Event::End(BytesEnd::new("asset-clip")))?;
    }

    Ok(())
}

fn write_duck_markers(writer: &mut Writer<Vec<u8>>, ctx: &MusicRenderContext<'_>) -> Result<()> {
    let fps_num = ctx.timeline.fps_num;
    let fps_den = ctx.timeline.fps_den;
    for marker in &ctx.mix_plan.duck_markers {
        let secs = marker.time_secs.max(0.0);
        let snapped = RationalTime::from_seconds_snapped(secs, fps_num, fps_den)?;
        let marker_start = ctx.first_clip_start.add(snapped)?;
        let start_str = marker_start.to_fcpxml_string();
        write_marker(writer, &start_str, ctx.one_frame_str, &marker.label)?;
    }
    Ok(())
}

fn build_music_clip_tag<'a>(
    name: &'a str,
    asset_id: &'a str,
    offset: &'a str,
    start: &'a str,
    duration: &'a str,
    tc_format: &'a str,
) -> BytesStart<'a> {
    let mut clip = BytesStart::new("asset-clip");
    clip.push_attribute(("name", name));
    clip.push_attribute(("ref", asset_id));
    clip.push_attribute(("lane", "-2"));
    clip.push_attribute(("offset", offset));
    clip.push_attribute(("start", start));
    clip.push_attribute(("duration", duration));
    clip.push_attribute(("tcFormat", tc_format));
    clip.push_attribute(("srcEnable", "audio"));
    clip.push_attribute(("audioRole", "music"));
    clip.push_attribute(("enabled", "1"));
    clip
}

fn collect_snapped_keyframes(
    placement: &MusicPlacement,
    all_keyframes: &[VolumeKeyframe],
    fps_num: u32,
    fps_den: u32,
) -> Result<Vec<(RationalTime, f32)>> {
    if all_keyframes.is_empty() {
        return Ok(Vec::new());
    }

    let mut raw_points: Vec<(f64, f32)> = Vec::new();
    let start_duck = interpolate_ducking_gain(all_keyframes, placement.timeline_start_secs);
    raw_points.push((placement.timeline_start_secs, start_duck));

    for kf in all_keyframes {
        if kf.time_secs > placement.timeline_start_secs + TIME_EPSILON
            && kf.time_secs < placement.timeline_end_secs - TIME_EPSILON
        {
            raw_points.push((kf.time_secs, kf.gain_db));
        }
    }

    let end_duck = interpolate_ducking_gain(all_keyframes, placement.timeline_end_secs);
    raw_points.push((placement.timeline_end_secs, end_duck));

    let base_gain = if placement.gain_db.is_finite() {
        placement.gain_db
    } else {
        0.0
    };

    let mut snapped: Vec<(RationalTime, f32)> = Vec::with_capacity(raw_points.len());
    for (tl_time, duck_db) in raw_points {
        let local_secs =
            (placement.source_start_secs + (tl_time - placement.timeline_start_secs)).max(0.0);
        let local_rt = RationalTime::from_seconds_snapped(local_secs, fps_num, fps_den)?;
        let duck = if duck_db.is_finite() { duck_db } else { 0.0 };
        let combined = (base_gain + duck).clamp(MIN_VOLUME_DB, MAX_VOLUME_DB);

        if let Some(last) = snapped.last_mut() {
            if last.0 == local_rt {
                last.1 = combined;
                continue;
            }
        }
        snapped.push((local_rt, combined));
    }

    Ok(snapped)
}

fn interpolate_ducking_gain(keyframes: &[VolumeKeyframe], time_secs: f64) -> f32 {
    if keyframes.is_empty() {
        return 0.0;
    }
    if time_secs <= keyframes[0].time_secs {
        return keyframes[0].gain_db;
    }
    for pair in keyframes.windows(2) {
        if time_secs <= pair[1].time_secs {
            let span = pair[1].time_secs - pair[0].time_secs;
            if span <= TIME_EPSILON {
                return pair[1].gain_db;
            }
            let frac = ((time_secs - pair[0].time_secs) / span).clamp(0.0, 1.0) as f32;
            return pair[0].gain_db + (pair[1].gain_db - pair[0].gain_db) * frac;
        }
    }
    keyframes.last().map_or(0.0, |kf| kf.gain_db)
}

fn snapped_optional_fade(
    fade_secs: f64,
    max_duration: RationalTime,
    fps_num: u32,
    fps_den: u32,
) -> Result<Option<RationalTime>> {
    if !fade_secs.is_finite() || fade_secs <= 0.0 {
        return Ok(None);
    }
    let snapped = RationalTime::from_seconds_snapped(fade_secs, fps_num, fps_den)?;
    let clamped = rational_min(clamp_non_negative(snapped), max_duration);
    Ok((clamped.num > 0).then_some(clamped))
}

fn scale_frame_duration(one_frame: RationalTime, frames: i64) -> Result<RationalTime> {
    if frames <= 0 || one_frame.num <= 0 {
        return Ok(RationalTime::zero());
    }
    let scaled_num = one_frame.num.checked_mul(frames).ok_or_else(|| {
        MediaError::FcpxmlExport(format!("Frame count {frames} overflows rational time"))
    })?;
    RationalTime::new(scaled_num, one_frame.den)
}

fn clamp_non_negative(time: RationalTime) -> RationalTime {
    if time.num > 0 {
        time
    } else {
        RationalTime::zero()
    }
}

fn rational_cmp(a: RationalTime, b: RationalTime) -> Ordering {
    let lhs = i128::from(a.num) * i128::from(b.den);
    let rhs = i128::from(b.num) * i128::from(a.den);
    lhs.cmp(&rhs)
}

fn rational_min(a: RationalTime, b: RationalTime) -> RationalTime {
    if rational_cmp(a, b) == Ordering::Greater {
        b
    } else {
        a
    }
}

fn format_db_value(db: f32) -> String {
    if !db.is_finite() || db.abs() < 0.05 {
        "0.0dB".to_string()
    } else {
        format!("{db:+.1}dB")
    }
}

/// Writes a single `quick_xml` event into `writer`, mapping errors to [`MediaError::FcpxmlExport`].
pub fn write_event(writer: &mut Writer<Vec<u8>>, event: Event<'_>) -> Result<()> {
    writer
        .write_event(event)
        .map_err(|err| MediaError::FcpxmlExport(format!("XML writer error: {err}")))
}

/// Writes an empty FCPXML `<fadeIn>` or `<fadeOut>` element with optional `type` attribute.
pub fn write_fade(
    writer: &mut Writer<Vec<u8>>,
    tag_name: &str,
    duration: &str,
    fade_type: Option<&str>,
) -> Result<()> {
    let mut fade = BytesStart::new(tag_name);
    if let Some(kind) = fade_type {
        fade.push_attribute(("type", kind));
    }
    fade.push_attribute(("duration", duration));
    write_event(writer, Event::Empty(fade))
}

/// Writes an empty FCPXML `<marker start="..." duration="..." value="..."/>` element.
pub fn write_marker(
    writer: &mut Writer<Vec<u8>>,
    start: &str,
    duration: &str,
    value: &str,
) -> Result<()> {
    let mut marker = BytesStart::new("marker");
    marker.push_attribute(("start", start));
    marker.push_attribute(("duration", duration));
    marker.push_attribute(("value", value));
    write_event(writer, Event::Empty(marker))
}

fn register_format(
    formats: &mut Vec<FormatResource>,
    format_ids: &mut HashMap<FormatKey, String>,
    next_res_id: &mut usize,
    key: FormatKey,
) -> String {
    if let Some(existing) = format_ids.get(&key) {
        return existing.clone();
    }

    let id = format!("r{}", *next_res_id);
    *next_res_id += 1;

    let resource = FormatResource {
        id: id.clone(),
        key,
        name: build_format_name(key),
        frame_duration: frame_duration(key.fps_num, key.fps_den).to_fcpxml_string(),
        color_space: "1-1-1 (Rec. 709)",
    };

    formats.push(resource);
    format_ids.insert(key, id.clone());
    id
}

fn build_format_name(key: FormatKey) -> String {
    let fps_suffix = match (key.fps_num, key.fps_den) {
        (24_000, 1001) => "2398".to_string(),
        (30_000, 1001) => "2997".to_string(),
        (60_000, 1001) => "5994".to_string(),
        (n, d) if d > 0 && n % d == 0 => (n / d).to_string(),
        (n, d) if d > 0 => format!("{:.2}", f64::from(n) / f64::from(d)).replace('.', ""),
        _ => "25".to_string(),
    };

    match (key.width, key.height) {
        (1920, 1080) => format!("FFVideoFormat1080p{fps_suffix}"),
        (1280, 720) => format!("FFVideoFormat720p{fps_suffix}"),
        (w, h) => format!("FFVideoFormat{w}x{h}p{fps_suffix}"),
    }
}

fn effective_dimensions(width: u32, height: u32, rotation: i32) -> (u32, u32) {
    let normalized = rotation.rem_euclid(360);
    if normalized == 90 || normalized == 270 {
        (height, width)
    } else {
        (width, height)
    }
}

/// Extracts a clean display name (filename stem, cross-platform `/` and `\`) for an FCPXML clip.
pub fn clip_display_name(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let file_name = raw.rsplit(['/', '\\']).next().unwrap_or("");
    let stem = match file_name.rsplit_once('.') {
        Some((before, _)) if !before.is_empty() => before,
        _ => file_name,
    };
    if stem.is_empty() {
        "clip".to_string()
    } else {
        stem.to_string()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use quick_xml::events::Event;
    use quick_xml::Reader;

    use crate::audio_mix::{compute_audio_mix, SpeechInterval};
    use crate::models::{
        DuckingFallbackMode, MediaMetadata, MusicRules, MusicTrack, Orientation, TimelineSettings,
    };
    use crate::time::RationalTime;

    use super::{
        export_fcpxml_timeline, FcpxmlAudioClip, FcpxmlMarker, FcpxmlTimelineSpec, FcpxmlVideoItem,
    };

    fn assert_well_formed_xml(xml: &str) {
        let mut reader = Reader::from_str(xml);
        reader.config_mut().trim_text(true);
        let mut buf = Vec::new();
        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Eof) => break,
                Ok(_) => {}
                Err(err) => panic!("Generated XML is not well-formed: {err}"),
            }
            buf.clear();
        }
    }

    fn test_timeline() -> TimelineSettings {
        TimelineSettings {
            fps_num: 25,
            fps_den: 1,
            width: 1920,
            height: 1080,
            fcpxml_version: "1.9".to_string(),
        }
    }

    fn make_metadata(
        width: u32,
        height: u32,
        fps_num: u32,
        fps_den: u32,
        duration_secs: f64,
        has_audio: bool,
    ) -> MediaMetadata {
        MediaMetadata {
            duration_secs,
            fps_num,
            fps_den,
            width,
            height,
            rotation: 0,
            orientation: Orientation::from_dimensions(width, height, 0),
            codec: "h264".to_string(),
            bit_depth: Some(8),
            is_hdr: false,
            has_audio,
            audio_sample_rate: if has_audio { Some(48_000) } else { None },
            audio_channels: if has_audio { Some(2) } else { None },
            creation_time: None,
            camera_model: None,
            gps: None,
            timecode: None,
            timecode_fps_num: None,
            timecode_fps_den: None,
            probe_version: 3,
        }
    }

    fn make_three_video_items(timeline: &TimelineSettings) -> Vec<FcpxmlVideoItem> {
        let meta = make_metadata(1920, 1080, 25, 1, 6.0, true);

        let mut i1 = FcpxmlVideoItem::from_metadata(
            "C:/test/clip_01.mp4",
            RationalTime::zero(),
            RationalTime::new(4, 1).expect("4s"),
            &meta,
            timeline,
        );
        i1.gain_db = Some(-3.0);
        i1.detached_audio = Some(FcpxmlAudioClip {
            j_cut_frames: 10,
            l_cut_frames: 0,
            fade_in_frames: 3,
            fade_out_frames: 3,
            audio_role: "dialogue".to_string(),
        });

        let mut i2 = FcpxmlVideoItem::from_metadata(
            "C:/test/clip_02_speech.mp4",
            RationalTime::new(1, 1).expect("1s"),
            RationalTime::new(4, 1).expect("4s"),
            &meta,
            timeline,
        );
        i2.gain_db = Some(2.5);
        i2.detached_audio = Some(FcpxmlAudioClip {
            j_cut_frames: 10,
            l_cut_frames: 10,
            fade_in_frames: 3,
            fade_out_frames: 3,
            audio_role: "dialogue".to_string(),
        });

        let i3 = FcpxmlVideoItem::from_metadata(
            "C:/test/clip_03.mp4",
            RationalTime::new(1, 1).expect("1s"),
            RationalTime::new(4, 1).expect("4s"),
            &meta,
            timeline,
        );

        vec![i1, i2, i3]
    }

    fn make_music_mix() -> (crate::audio_mix::AudioMixPlan, HashMap<String, f64>) {
        let track = MusicTrack {
            id: "m1".to_string(),
            source_path: PathBuf::from("C:/test/music_bed.wav"),
            duration_secs: 20.0,
            gain_db: -6.0,
            beats_secs: Vec::new(),
        };
        let rules = MusicRules {
            enabled: true,
            fade_in_secs: 1.0,
            fade_out_secs: 1.0,
            crossfade_secs: 2.0,
            ducking_enabled: true,
            duck_db: -12.0,
            duck_lead_in_secs: 0.4,
            duck_hold_out_secs: 0.4,
            duck_ramp_secs: 0.4,
            gap_bridge_secs: 1.0,
            non_speech_clip_gain_db: -6.0,
        };
        let speech = [SpeechInterval::new(4.0, 8.0)];
        let mix = compute_audio_mix(&speech, &[track], &rules, 12.0);
        let mut durations = HashMap::new();
        durations.insert("m1".to_string(), 20.0);
        (mix, durations)
    }

    #[test]
    fn snapshot_fcpxml_1_9_exact_structure() {
        let timeline = test_timeline();
        let meta = make_metadata(1920, 1080, 25, 1, 10.0, true);
        let mut item = FcpxmlVideoItem::from_metadata(
            r"C:\Reise\Strand 1.mp4",
            RationalTime::from_frames(25, 25, 1).expect("1s"),
            RationalTime::from_frames(75, 25, 1).expect("3s"),
            &meta,
            &timeline,
        );
        item.gain_db = Some(-3.5);

        let spec = FcpxmlTimelineSpec::new("Sommerurlaub", timeline, vec![item]);
        let xml = export_fcpxml_timeline(&spec).expect("export");
        assert_well_formed_xml(&xml);

        let expected = "\
<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE fcpxml>
<fcpxml version=\"1.9\">
    <resources>
        <format id=\"r1\" name=\"FFVideoFormat1080p25\" frameDuration=\"1/25s\" width=\"1920\" height=\"1080\" colorSpace=\"1-1-1 (Rec. 709)\"/>
        <asset id=\"r2\" name=\"Strand 1\" start=\"0s\" duration=\"10/1s\" hasVideo=\"1\" videoSources=\"1\" format=\"r1\" hasAudio=\"1\" audioSources=\"1\" audioChannels=\"2\" audioRate=\"48000\">
            <media-rep kind=\"original-media\" src=\"file:///C:/Reise/Strand%201.mp4\"/>
        </asset>
    </resources>
    <library>
        <event name=\"Sommerurlaub\">
            <project name=\"Sommerurlaub\">
                <sequence format=\"r1\" duration=\"3/1s\" tcStart=\"0s\" tcFormat=\"NDF\">
                    <spine>
                        <asset-clip name=\"Strand 1\" ref=\"r2\" offset=\"0s\" start=\"1/1s\" duration=\"3/1s\" format=\"r1\" tcFormat=\"NDF\" enabled=\"1\">
                            <adjust-volume amount=\"-3.5dB\"/>
                        </asset-clip>
                    </spine>
                </sequence>
            </project>
        </event>
    </library>
</fcpxml>
";
        assert_eq!(xml, expected);
    }

    #[test]
    fn still_images_vertical_9x16_export_cleanly() {
        let timeline = TimelineSettings {
            fps_num: 30,
            fps_den: 1,
            width: 1080,
            height: 1920,
            fcpxml_version: "1.9".to_string(),
        };
        let still = FcpxmlVideoItem::still_image(
            "C:/slides/scene_01.png",
            RationalTime::new(4, 1).expect("4s"),
            Some(1080),
            Some(1920),
        );
        let meta = make_metadata(1080, 1920, 30, 1, 5.0, false);
        let video = FcpxmlVideoItem::from_metadata(
            "C:/clips/scene_02.mp4",
            RationalTime::zero(),
            RationalTime::new(3, 1).expect("3s"),
            &meta,
            &timeline,
        );

        let spec = FcpxmlTimelineSpec::new("Vertical Short", timeline, vec![still, video]);
        let xml = export_fcpxml_timeline(&spec).expect("export vertical");
        assert_well_formed_xml(&xml);

        assert!(xml.contains("width=\"1080\" height=\"1920\""));
        assert!(xml.contains("name=\"scene_01\" start=\"0s\" duration=\"0s\" hasVideo=\"1\""));
        assert!(xml.contains("src=\"file:///C:/slides/scene_01.png\""));
        assert!(xml.contains("offset=\"0s\" start=\"0s\" duration=\"4/1s\""));
        assert!(xml.contains("offset=\"4/1s\" start=\"0s\" duration=\"3/1s\""));
        assert!(xml.contains("duration=\"7/1s\" tcStart=\"0s\""));
        assert!(!xml.contains("hasAudio=\"1\""));
    }

    #[test]
    fn jl_cuts_emit_detached_audio_with_exact_rational_times_and_fades() {
        let timeline = test_timeline();
        let items = make_three_video_items(&timeline);
        let spec = FcpxmlTimelineSpec::new("JL Test", timeline, items);

        let xml = export_fcpxml_timeline(&spec).expect("jl export");
        assert_well_formed_xml(&xml);

        assert!(xml.contains("srcEnable=\"video\""));
        assert!(xml.contains("lane=\"-1\""));
        assert!(xml.contains("srcEnable=\"audio\""));
        assert!(xml.contains("audioRole=\"dialogue\""));

        // Clip 2: parent start=1s, j=10/25s=2/5s, l=10/25s=2/5s
        // -> local offset = 3/5s, start = 3/5s, duration = 24/5s
        assert!(xml.contains("offset=\"3/5s\" start=\"3/5s\" duration=\"24/5s\""));
        assert!(xml.contains("<adjust-volume amount=\"+2.5dB\"/>"));
        assert!(xml.contains("<fadeIn type=\"easeInOut\" duration=\"3/25s\"/>"));
        assert!(xml.contains("<fadeOut type=\"easeInOut\" duration=\"3/25s\"/>"));

        // Clip 1 at offset=0s clamps J-cut to 0s
        assert!(xml.contains("lane=\"-1\" offset=\"0s\" start=\"0s\" duration=\"4/1s\""));
        assert_eq!(xml.matches("lane=\"-1\"").count(), 2);
    }

    #[test]
    fn music_keyframes_and_segmented_fallback_with_markers() {
        let timeline = test_timeline();
        let (mix, durations) = make_music_mix();

        // Keyframes mode
        let mut kf_spec = FcpxmlTimelineSpec::new(
            "Music Keyframes",
            timeline.clone(),
            make_three_video_items(&timeline),
        );
        kf_spec.audio_mix = Some(mix.clone());
        kf_spec.music_track_durations = durations.clone();
        kf_spec.ducking_active = true;
        kf_spec.ducking_mode = DuckingFallbackMode::Keyframes;

        let kf_xml = export_fcpxml_timeline(&kf_spec).expect("keyframes export");
        assert_well_formed_xml(&kf_xml);
        assert!(kf_xml.contains("lane=\"-2\""));
        assert!(kf_xml.contains("audioRole=\"music\""));
        assert!(kf_xml.contains("<keyframeAnimation>"));
        assert!(kf_xml.contains("value=\"-6.0dB\""));
        assert!(kf_xml.contains("value=\"-18.0dB\""));
        assert!(kf_xml.contains("<fadeIn type=\"easeInOut\" duration=\"1/1s\"/>"));
        assert!(kf_xml.contains("<fadeOut type=\"easeInOut\" duration=\"1/1s\"/>"));

        // Segmented fallback mode
        let mut seg_spec = kf_spec.clone();
        seg_spec.project_name = "Music Segmented".to_string();
        seg_spec.ducking_mode = DuckingFallbackMode::Segmented;

        let seg_xml = export_fcpxml_timeline(&seg_spec).expect("segmented export");
        assert_well_formed_xml(&seg_xml);
        assert!(!seg_xml.contains("<keyframeAnimation>"));
        assert_eq!(seg_xml.matches("lane=\"-2\"").count(), 3);
        assert!(seg_xml.contains("<adjust-volume amount=\"-6.0dB\"/>"));
        assert!(seg_xml.contains("<adjust-volume amount=\"-18.0dB\"/>"));
        assert!(seg_xml.contains("<fadeIn type=\"easeInOut\" duration=\"3/25s\"/>"));
        assert!(seg_xml.contains("<fadeOut type=\"easeInOut\" duration=\"3/25s\"/>"));
        assert!(seg_xml.contains("Ducking Start"));
        assert!(seg_xml.contains("Ducking Ende"));
    }

    #[test]
    fn timeline_and_clip_markers_emit_expected_positions() {
        let timeline = test_timeline();
        let mut items = make_three_video_items(&timeline);
        items[0].detached_audio = None;
        items[1].detached_audio = None;
        items[1]
            .markers
            .push(FcpxmlMarker::new(RationalTime::zero(), "Clip: Sprache"));

        let mut spec = FcpxmlTimelineSpec::new("Markers Test", timeline, items);
        spec.timeline_markers = vec![
            FcpxmlMarker::new(RationalTime::zero(), "Kapitel 1"),
            FcpxmlMarker::new(RationalTime::new(4, 1).expect("4s"), "Kapitel 2"),
        ];

        let xml = export_fcpxml_timeline(&spec).expect("markers export");
        assert_well_formed_xml(&xml);
        assert!(xml.contains("value=\"Kapitel 1\""));
        assert!(xml.contains("value=\"Kapitel 2\""));
        assert!(xml.contains("value=\"Clip: Sprache\""));
        assert_eq!(xml.matches("<marker ").count(), 3);
    }
}
