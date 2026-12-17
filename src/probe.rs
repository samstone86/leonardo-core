//! Media metadata extraction via `ffprobe` and pure JSON parsing.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use chrono::{DateTime, NaiveDateTime, Utc};
use serde::Deserialize;
use serde_json::Value;

use crate::error::{MediaError, Result};
use crate::models::{GpsCoords, MediaMetadata, Orientation, CURRENT_PROBE_VERSION};
use crate::tools::ToolPaths;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Runs `ffprobe` on `media_path` and parses the resulting JSON metadata.
///
/// Uses the file's modification timestamp as a fallback for `creation_time`
/// when container metadata does not include a recording timestamp.
pub fn probe_media(ffprobe_bin: &Path, media_path: &Path) -> Result<MediaMetadata> {
    let fallback_mtime = fs::metadata(media_path)
        .ok()
        .and_then(|meta| meta.modified().ok())
        .map(DateTime::<Utc>::from);

    let stdout = run_ffprobe_json(ffprobe_bin, media_path)?;

    parse_ffprobe_json(&stdout, fallback_mtime).map_err(|err| match err {
        MediaError::ProbeFailed { reason, .. } => MediaError::probe_failed(media_path, reason),
        other => other,
    })
}

/// Convenience wrapper around [`probe_media`] that resolves `ffprobe` from [`ToolPaths`].
pub fn probe_media_with_tools(tools: &ToolPaths, media_path: &Path) -> Result<MediaMetadata> {
    let ffprobe_bin = tools.require_ffprobe()?;
    probe_media(ffprobe_bin, media_path)
}

/// Runs `ffprobe` on an audio (or video+audio) file and returns its positive duration in seconds.
///
/// Unlike [`probe_media`], this accepts audio-only media files (MP3, WAV, FLAC, M4A, AAC, OGG)
/// that contain no video stream.
pub fn probe_audio_duration(ffprobe_bin: &Path, media_path: &Path) -> Result<f64> {
    let stdout = run_ffprobe_json(ffprobe_bin, media_path)?;

    parse_audio_duration_json(&stdout).map_err(|err| match err {
        MediaError::ProbeFailed { reason, .. } => MediaError::probe_failed(media_path, reason),
        other => other,
    })
}

/// Convenience wrapper around [`probe_audio_duration`] that resolves `ffprobe` from [`ToolPaths`].
pub fn probe_audio_duration_with_tools(tools: &ToolPaths, media_path: &Path) -> Result<f64> {
    let ffprobe_bin = tools.require_ffprobe()?;
    probe_audio_duration(ffprobe_bin, media_path)
}

/// Pure parser extracting a positive audio duration in seconds from `ffprobe` JSON output.
///
/// Verifies at least one `codec_type == "audio"` stream exists and prefers the audio stream's
/// `duration`, falling back to `format.duration`.
pub fn parse_audio_duration_json(json: &str) -> Result<f64> {
    let parsed: FfprobeOutput = serde_json::from_str(json).map_err(|err| {
        MediaError::probe_failed(PathBuf::new(), format!("invalid ffprobe JSON: {err}"))
    })?;

    let audio_stream = parsed
        .streams
        .iter()
        .find(|stream| stream.codec_type.as_deref() == Some("audio"))
        .ok_or_else(|| {
            MediaError::probe_failed(PathBuf::new(), "no audio stream found in media file")
        })?;

    parse_positive_f64(audio_stream.duration.as_deref())
        .or_else(|| {
            parsed
                .format
                .as_ref()
                .and_then(|fmt| parse_positive_f64(fmt.duration.as_deref()))
        })
        .ok_or_else(|| {
            MediaError::probe_failed(
                PathBuf::new(),
                "audio file has missing or non-positive duration",
            )
        })
}

fn run_ffprobe_json(ffprobe_bin: &Path, media_path: &Path) -> Result<String> {
    let mut cmd = Command::new(ffprobe_bin);
    cmd.args([
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
    ])
    .arg(media_path);

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let output = cmd.output().map_err(|err| {
        MediaError::probe_failed(media_path, format!("failed to execute ffprobe: {err}"))
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let reason = if stderr.is_empty() {
            format!("ffprobe exited with status {}", output.status)
        } else {
            format!("ffprobe exited with status {}: {stderr}", output.status)
        };
        return Err(MediaError::probe_failed(media_path, reason));
    }

    String::from_utf8(output.stdout).map_err(|err| {
        MediaError::probe_failed(
            media_path,
            format!("ffprobe output is not valid UTF-8: {err}"),
        )
    })
}

/// Pure parser for `ffprobe -print_format json -show_format -show_streams` output.
pub fn parse_ffprobe_json(
    json: &str,
    fallback_mtime: Option<DateTime<Utc>>,
) -> Result<MediaMetadata> {
    let parsed: FfprobeOutput = serde_json::from_str(json).map_err(|err| {
        MediaError::probe_failed(PathBuf::new(), format!("invalid ffprobe JSON: {err}"))
    })?;

    let video_stream = select_primary_video_stream(&parsed.streams).ok_or_else(|| {
        MediaError::probe_failed(PathBuf::new(), "no video stream found in media file")
    })?;

    let audio_stream = parsed
        .streams
        .iter()
        .find(|stream| stream.codec_type.as_deref() == Some("audio"));

    let width = video_stream.width.filter(|&w| w > 0).ok_or_else(|| {
        MediaError::probe_failed(PathBuf::new(), "video stream has missing or zero width")
    })?;
    let height = video_stream.height.filter(|&h| h > 0).ok_or_else(|| {
        MediaError::probe_failed(PathBuf::new(), "video stream has missing or zero height")
    })?;

    // Prefer the primary video stream duration over container format duration so trailing
    // audio-packet padding never causes FCPXML clip durations to exceed the video stream.
    let duration_secs = parse_positive_f64(video_stream.duration.as_deref())
        .or_else(|| {
            parsed
                .format
                .as_ref()
                .and_then(|fmt| parse_positive_f64(fmt.duration.as_deref()))
        })
        .unwrap_or(0.0);

    let (fps_num, fps_den) = parse_frame_rate(video_stream.avg_frame_rate.as_deref())
        .or_else(|| parse_frame_rate(video_stream.r_frame_rate.as_deref()))
        .unwrap_or((25, 1));

    let rotation = extract_rotation(video_stream);
    let orientation = Orientation::from_dimensions(width, height, rotation);

    let codec = video_stream
        .codec_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown")
        .to_string();

    let bit_depth = extract_bit_depth(video_stream);
    let is_hdr = detect_hdr(video_stream);

    let has_audio = audio_stream.is_some();
    let audio_sample_rate = audio_stream
        .and_then(|s| s.sample_rate.as_deref())
        .and_then(|rate| rate.trim().parse::<u32>().ok())
        .filter(|&rate| rate > 0);
    let audio_channels = audio_stream
        .and_then(|s| s.channels)
        .filter(|&ch| ch > 0)
        .and_then(|ch| u8::try_from(ch).ok());

    let format_tags = parsed.format.as_ref().map(|f| &f.tags);
    let video_tags = Some(&video_stream.tags);

    let creation_time = extract_creation_time(format_tags, video_tags).or(fallback_mtime);
    let camera_model = extract_camera_model(format_tags, video_tags);
    let gps = extract_gps(format_tags, video_tags);
    let (timecode, timecode_fps_num, timecode_fps_den) =
        extract_timecode(&parsed.streams, format_tags, video_tags);

    Ok(MediaMetadata {
        duration_secs,
        fps_num,
        fps_den,
        width,
        height,
        rotation,
        orientation,
        codec,
        bit_depth,
        is_hdr,
        has_audio,
        audio_sample_rate,
        audio_channels,
        creation_time,
        camera_model,
        gps,
        timecode,
        timecode_fps_num,
        timecode_fps_den,
        probe_version: CURRENT_PROBE_VERSION,
    })
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    #[serde(default)]
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    #[serde(default)]
    duration: Option<String>,
    #[serde(default)]
    tags: HashMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    #[serde(default)]
    codec_type: Option<String>,
    #[serde(default)]
    codec_name: Option<String>,
    #[serde(default)]
    codec_tag_string: Option<String>,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    duration: Option<String>,
    #[serde(default)]
    avg_frame_rate: Option<String>,
    #[serde(default)]
    r_frame_rate: Option<String>,
    #[serde(default)]
    time_base: Option<String>,
    #[serde(default)]
    pix_fmt: Option<String>,
    #[serde(default)]
    bits_per_raw_sample: Option<String>,
    #[serde(default)]
    color_transfer: Option<String>,
    #[serde(default)]
    color_primaries: Option<String>,
    #[serde(default)]
    sample_rate: Option<String>,
    #[serde(default)]
    channels: Option<u32>,
    #[serde(default)]
    disposition: Option<FfprobeDisposition>,
    #[serde(default)]
    tags: HashMap<String, String>,
    #[serde(default)]
    side_data_list: Vec<FfprobeSideData>,
}

#[derive(Debug, Deserialize)]
struct FfprobeDisposition {
    #[serde(default)]
    attached_pic: Option<i32>,
}

#[derive(Debug, Deserialize)]
struct FfprobeSideData {
    #[serde(default)]
    side_data_type: Option<String>,
    #[serde(default)]
    rotation: Option<Value>,
}

fn select_primary_video_stream(streams: &[FfprobeStream]) -> Option<&FfprobeStream> {
    streams
        .iter()
        .find(|s| {
            s.codec_type.as_deref() == Some("video")
                && s.disposition.as_ref().and_then(|d| d.attached_pic) != Some(1)
        })
        .or_else(|| {
            streams
                .iter()
                .find(|s| s.codec_type.as_deref() == Some("video"))
        })
}

fn parse_positive_f64(raw: Option<&str>) -> Option<f64> {
    let val = raw?.trim().parse::<f64>().ok()?;
    if val.is_finite() && val > 0.0 {
        Some(val)
    } else {
        None
    }
}

fn parse_frame_rate(raw: Option<&str>) -> Option<(u32, u32)> {
    let text = raw?.trim();
    if text.is_empty() {
        return None;
    }

    if let Some((num_str, den_str)) = text.split_once('/') {
        let num = num_str.trim().parse::<u32>().ok()?;
        let den = den_str.trim().parse::<u32>().ok()?;
        if num > 0 && den > 0 {
            return Some((num, den));
        }
        return None;
    }

    let num = text.parse::<u32>().ok()?;
    if num > 0 {
        Some((num, 1))
    } else {
        None
    }
}

fn extract_rotation(stream: &FfprobeStream) -> i32 {
    if let Some(rotate_tag) = get_tag_ci(&stream.tags, "rotate") {
        if let Ok(deg) = rotate_tag.trim().parse::<i32>() {
            return deg;
        }
        if let Ok(deg_f) = rotate_tag.trim().parse::<f64>() {
            if deg_f.is_finite() {
                return deg_f.round() as i32;
            }
        }
    }

    // Prefer Display Matrix side_data rotation, then any side_data carrying rotation.
    for side in &stream.side_data_list {
        let is_display_matrix = side
            .side_data_type
            .as_deref()
            .map(|t| t.eq_ignore_ascii_case("Display Matrix"))
            .unwrap_or(false);
        if is_display_matrix {
            if let Some(rot) = side.rotation.as_ref().and_then(parse_json_rotation) {
                return rot;
            }
        }
    }

    for side in &stream.side_data_list {
        if let Some(rot) = side.rotation.as_ref().and_then(parse_json_rotation) {
            return rot;
        }
    }

    0
}

fn parse_json_rotation(value: &Value) -> Option<i32> {
    if let Some(i) = value.as_i64() {
        return i32::try_from(i).ok();
    }
    if let Some(f) = value.as_f64() {
        if f.is_finite() {
            return Some(f.round() as i32);
        }
    }
    if let Some(s) = value.as_str() {
        if let Ok(i) = s.trim().parse::<i32>() {
            return Some(i);
        }
        if let Ok(f) = s.trim().parse::<f64>() {
            if f.is_finite() {
                return Some(f.round() as i32);
            }
        }
    }
    None
}

fn extract_bit_depth(stream: &FfprobeStream) -> Option<u8> {
    if let Some(raw) = stream.bits_per_raw_sample.as_deref() {
        if let Ok(bits) = raw.trim().parse::<u8>() {
            if bits > 0 {
                return Some(bits);
            }
        }
    }

    let pix_fmt = stream.pix_fmt.as_deref()?.trim().to_ascii_lowercase();
    if pix_fmt.contains("16le") || pix_fmt.contains("16be") || pix_fmt.contains("p016") {
        return Some(16);
    }
    if pix_fmt.contains("12le") || pix_fmt.contains("12be") || pix_fmt.contains("p012") {
        return Some(12);
    }
    if pix_fmt.contains("10le") || pix_fmt.contains("10be") || pix_fmt.contains("p010") {
        return Some(10);
    }
    if matches!(
        pix_fmt.as_str(),
        "yuv420p"
            | "yuvj420p"
            | "yuv422p"
            | "yuvj422p"
            | "yuv444p"
            | "yuvj444p"
            | "nv12"
            | "nv21"
            | "rgb24"
            | "bgr24"
            | "rgba"
            | "bgra"
    ) {
        return Some(8);
    }

    None
}

fn detect_hdr(stream: &FfprobeStream) -> bool {
    let hdr_transfer = stream
        .color_transfer
        .as_deref()
        .map(|ct| {
            let lower = ct.trim().to_ascii_lowercase();
            lower == "smpte2084" || lower == "arib-std-b67"
        })
        .unwrap_or(false);

    let bt2020_primaries = stream
        .color_primaries
        .as_deref()
        .map(|cp| cp.trim().eq_ignore_ascii_case("bt2020"))
        .unwrap_or(false);

    hdr_transfer || bt2020_primaries
}

fn extract_creation_time(
    format_tags: Option<&HashMap<String, String>>,
    video_tags: Option<&HashMap<String, String>>,
) -> Option<DateTime<Utc>> {
    let candidates = [
        format_tags.and_then(|t| get_tag_ci(t, "creation_time")),
        format_tags.and_then(|t| get_tag_ci(t, "com.apple.quicktime.creationdate")),
        video_tags.and_then(|t| get_tag_ci(t, "creation_time")),
    ];

    for raw in candidates.into_iter().flatten() {
        if let Some(dt) = parse_timestamp(raw) {
            return Some(dt);
        }
    }
    None
}

fn parse_timestamp(raw: &str) -> Option<DateTime<Utc>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc));
    }

    // Handle Apple QuickTime / ISO-8601 offsets without colon (e.g. "2024-07-15T14:30:00+0200").
    for fmt in [
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S%.f%z",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S%.f%z",
    ] {
        if let Ok(dt) = DateTime::parse_from_str(trimmed, fmt) {
            return Some(dt.with_timezone(&Utc));
        }
    }

    // Handle naive UTC timestamps (e.g. "2024-07-15 14:30:00").
    for fmt in [
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S%.f",
    ] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(trimmed, fmt) {
            return Some(DateTime::from_naive_utc_and_offset(naive, Utc));
        }
    }

    None
}

fn extract_camera_model(
    format_tags: Option<&HashMap<String, String>>,
    video_tags: Option<&HashMap<String, String>>,
) -> Option<String> {
    if let Some(tags) = format_tags {
        if let Some(combined) = combine_make_model(
            get_tag_ci(tags, "com.apple.quicktime.make"),
            get_tag_ci(tags, "com.apple.quicktime.model"),
        ) {
            return Some(combined);
        }
        if let Some(combined) =
            combine_make_model(get_tag_ci(tags, "make"), get_tag_ci(tags, "model"))
        {
            return Some(combined);
        }
        if let Some(encoder) = get_tag_ci(tags, "encoder") {
            let trimmed = encoder.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }

    if let Some(tags) = video_tags {
        if let Some(encoder) = get_tag_ci(tags, "encoder") {
            let trimmed = encoder.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }

    None
}

fn extract_timecode(
    streams: &[FfprobeStream],
    format_tags: Option<&HashMap<String, String>>,
    video_tags: Option<&HashMap<String, String>>,
) -> (Option<String>, Option<u32>, Option<u32>) {
    for stream in streams {
        let is_tmcd = stream
            .codec_tag_string
            .as_deref()
            .is_some_and(|tag| tag.eq_ignore_ascii_case("tmcd"))
            || stream
                .codec_name
                .as_deref()
                .is_some_and(|name| name.eq_ignore_ascii_case("tmcd"));
        if is_tmcd {
            if let Some(tc) = get_tag_ci(&stream.tags, "timecode")
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let tc_fps = parse_frame_rate(stream.avg_frame_rate.as_deref())
                    .or_else(|| parse_frame_rate(stream.r_frame_rate.as_deref()))
                    .or_else(|| parse_time_base_as_fps(stream.time_base.as_deref()));
                let (tc_num, tc_den) = match tc_fps {
                    Some((n, d)) => (Some(n), Some(d)),
                    None => (None, None),
                };
                return (Some(tc.to_string()), tc_num, tc_den);
            }
        }
    }

    if let Some(tags) = video_tags {
        if let Some(tc) = get_tag_ci(tags, "timecode")
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return (Some(tc.to_string()), None, None);
        }
    }

    for stream in streams {
        if let Some(tc) = get_tag_ci(&stream.tags, "timecode")
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let tc_fps = parse_frame_rate(stream.avg_frame_rate.as_deref())
                .or_else(|| parse_frame_rate(stream.r_frame_rate.as_deref()))
                .or_else(|| parse_time_base_as_fps(stream.time_base.as_deref()));
            let (tc_num, tc_den) = match tc_fps {
                Some((n, d)) => (Some(n), Some(d)),
                None => (None, None),
            };
            return (Some(tc.to_string()), tc_num, tc_den);
        }
    }

    if let Some(tags) = format_tags {
        if let Some(tc) = get_tag_ci(tags, "timecode")
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return (Some(tc.to_string()), None, None);
        }
    }

    (None, None, None)
}

/// Converts a stream `time_base` string like `"1001/30000"` into an inverted FPS `(30000, 1001)`
/// when it represents a plausible video/timecode frame rate (`15..=120` fps).
fn parse_time_base_as_fps(raw: Option<&str>) -> Option<(u32, u32)> {
    let (tb_num, tb_den) = parse_frame_rate(raw)?;
    let fps = f64::from(tb_den) / f64::from(tb_num);
    if (15.0..=120.0).contains(&fps) {
        Some((tb_den, tb_num))
    } else {
        None
    }
}

fn combine_make_model(make: Option<&str>, model: Option<&str>) -> Option<String> {
    let make_clean = make.map(str::trim).filter(|s| !s.is_empty());
    let model_clean = model.map(str::trim).filter(|s| !s.is_empty());

    match (make_clean, model_clean) {
        (Some(mk), Some(md)) => {
            if md
                .to_ascii_lowercase()
                .starts_with(&mk.to_ascii_lowercase())
            {
                Some(md.to_string())
            } else {
                Some(format!("{mk} {md}"))
            }
        }
        (None, Some(md)) => Some(md.to_string()),
        (Some(mk), None) => Some(mk.to_string()),
        (None, None) => None,
    }
}

fn extract_gps(
    format_tags: Option<&HashMap<String, String>>,
    video_tags: Option<&HashMap<String, String>>,
) -> Option<GpsCoords> {
    let keys = [
        "com.apple.quicktime.location.iso6709",
        "location",
        "location-eng",
    ];

    for tags in [format_tags, video_tags].into_iter().flatten() {
        for key in keys {
            if let Some(raw) = get_tag_ci(tags, key) {
                if let Some(coords) = parse_iso6709(raw) {
                    return Some(coords);
                }
            }
        }
    }

    None
}

/// Parses an ISO 6709 coordinate string such as `"+47.3769+008.5417+408.0/"`
/// or `"+47.3769-008.5417/"`.
pub fn parse_iso6709(raw: &str) -> Option<GpsCoords> {
    let cleaned = raw.trim().trim_end_matches('/').trim();
    if cleaned.is_empty() {
        return None;
    }

    let mut parts: Vec<&str> = Vec::with_capacity(3);
    let mut start: Option<usize> = None;

    for (idx, ch) in cleaned.char_indices() {
        if ch == '+' || ch == '-' {
            if let Some(prev) = start {
                parts.push(&cleaned[prev..idx]);
            }
            start = Some(idx);
        }
    }
    if let Some(prev) = start {
        parts.push(&cleaned[prev..]);
    }

    if parts.len() < 2 {
        return None;
    }

    let latitude = parts[0].parse::<f64>().ok()?;
    let longitude = parts[1].parse::<f64>().ok()?;

    if !latitude.is_finite()
        || !longitude.is_finite()
        || !(-90.0..=90.0).contains(&latitude)
        || !(-180.0..=180.0).contains(&longitude)
    {
        return None;
    }

    let altitude = parts
        .get(2)
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|a| a.is_finite());

    Some(GpsCoords {
        latitude,
        longitude,
        altitude,
    })
}

fn get_tag_ci<'a>(tags: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    if let Some(exact) = tags.get(key) {
        return Some(exact.as_str());
    }
    tags.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn parse_iphone_10bit_hdr_portrait_with_display_matrix_and_gps() {
        let json = r#"{
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "codec_name": "hevc",
                    "width": 3840,
                    "height": 2160,
                    "pix_fmt": "yuv420p10le",
                    "color_transfer": "arib-std-b67",
                    "color_primaries": "bt2020",
                    "avg_frame_rate": "30000/1001",
                    "r_frame_rate": "30000/1001",
                    "duration": "18.451000",
                    "side_data_list": [
                        {
                            "side_data_type": "Display Matrix",
                            "rotation": -90
                        }
                    ]
                },
                {
                    "index": 1,
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "48000",
                    "channels": 2
                }
            ],
            "format": {
                "duration": "18.451000",
                "tags": {
                    "creation_time": "2025-08-12T10:15:30.000000Z",
                    "com.apple.quicktime.make": "Apple",
                    "com.apple.quicktime.model": "iPhone 15 Pro",
                    "com.apple.quicktime.location.ISO6709": "+47.3769+008.5417+408.0/"
                }
            }
        }"#;

        let meta = parse_ffprobe_json(json, None).expect("parse iPhone HDR JSON");
        assert!((meta.duration_secs - 18.451).abs() < 1e-6);
        assert_eq!(meta.fps_num, 30000);
        assert_eq!(meta.fps_den, 1001);
        assert_eq!(meta.width, 3840);
        assert_eq!(meta.height, 2160);
        assert_eq!(meta.rotation, -90);
        assert_eq!(meta.orientation, Orientation::Portrait);
        assert_eq!(meta.codec, "hevc");
        assert_eq!(meta.bit_depth, Some(10));
        assert!(meta.is_hdr);
        assert!(meta.has_audio);
        assert_eq!(meta.audio_sample_rate, Some(48_000));
        assert_eq!(meta.audio_channels, Some(2));
        assert_eq!(
            meta.creation_time,
            Some(Utc.with_ymd_and_hms(2025, 8, 12, 10, 15, 30).unwrap())
        );
        assert_eq!(meta.camera_model.as_deref(), Some("Apple iPhone 15 Pro"));

        let gps = meta.gps.expect("expected GPS coordinates");
        assert!((gps.latitude - 47.3769).abs() < 1e-6);
        assert!((gps.longitude - 8.5417).abs() < 1e-6);
        assert_eq!(gps.altitude, Some(408.0));
    }

    #[test]
    fn parse_dji_50fps_without_audio_and_fallback_mtime() {
        let json = r#"{
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 3840,
                    "height": 2160,
                    "pix_fmt": "yuv420p",
                    "bits_per_raw_sample": "8",
                    "avg_frame_rate": "50/1",
                    "r_frame_rate": "50/1",
                    "duration": "24.000000"
                }
            ],
            "format": {
                "duration": "24.000000",
                "tags": {
                    "encoder": "DJIMavic3Pro",
                    "location": "+47.3769-008.5417/"
                }
            }
        }"#;

        let fallback = Utc.with_ymd_and_hms(2025, 9, 1, 8, 0, 0).unwrap();
        let meta = parse_ffprobe_json(json, Some(fallback)).expect("parse DJI JSON");

        assert!((meta.duration_secs - 24.0).abs() < 1e-6);
        assert_eq!(meta.fps_num, 50);
        assert_eq!(meta.fps_den, 1);
        assert_eq!(meta.width, 3840);
        assert_eq!(meta.height, 2160);
        assert_eq!(meta.rotation, 0);
        assert_eq!(meta.orientation, Orientation::Landscape);
        assert_eq!(meta.codec, "h264");
        assert_eq!(meta.bit_depth, Some(8));
        assert!(!meta.is_hdr);
        assert!(!meta.has_audio);
        assert_eq!(meta.audio_sample_rate, None);
        assert_eq!(meta.audio_channels, None);
        assert_eq!(meta.creation_time, Some(fallback));
        assert_eq!(meta.camera_model.as_deref(), Some("DJIMavic3Pro"));

        let gps = meta.gps.expect("expected GPS without altitude");
        assert!((gps.latitude - 47.3769).abs() < 1e-6);
        assert!((gps.longitude - (-8.5417)).abs() < 1e-6);
        assert_eq!(gps.altitude, None);
    }

    #[test]
    fn parse_corrupt_or_videoless_json_returns_probe_failed() {
        let corrupt = parse_ffprobe_json("{not valid json", None);
        assert!(matches!(corrupt, Err(MediaError::ProbeFailed { .. })));

        let audio_only = r#"{
            "streams": [
                { "codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2 }
            ],
            "format": { "duration": "5.0" }
        }"#;
        let err = parse_ffprobe_json(audio_only, None);
        assert!(matches!(err, Err(MediaError::ProbeFailed { .. })));
    }

    #[test]
    fn parse_audio_duration_from_mp3_and_wav_json() {
        let mp3_json = r#"{
            "streams": [
                {
                    "index": 0,
                    "codec_type": "audio",
                    "codec_name": "mp3",
                    "sample_rate": "44100",
                    "channels": 2,
                    "duration": "184.512000"
                }
            ],
            "format": {
                "duration": "184.550000"
            }
        }"#;
        let mp3_duration = parse_audio_duration_json(mp3_json).expect("parse MP3 audio duration");
        assert!((mp3_duration - 184.512).abs() < 1e-6);

        let wav_fallback_json = r#"{
            "streams": [
                {
                    "index": 0,
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": "48000",
                    "channels": 2
                }
            ],
            "format": {
                "duration": "42.250000"
            }
        }"#;
        let wav_duration = parse_audio_duration_json(wav_fallback_json)
            .expect("parse WAV audio duration from format fallback");
        assert!((wav_duration - 42.25).abs() < 1e-6);
    }

    #[test]
    fn parse_audio_duration_rejects_missing_audio_stream() {
        let video_only = r#"{
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "codec_name": "h264",
                    "duration": "12.0"
                }
            ],
            "format": { "duration": "12.0" }
        }"#;
        let err = parse_audio_duration_json(video_only);
        assert!(matches!(err, Err(MediaError::ProbeFailed { .. })));

        let empty_streams = r#"{ "streams": [], "format": { "duration": "10.0" } }"#;
        let err = parse_audio_duration_json(empty_streams);
        assert!(matches!(err, Err(MediaError::ProbeFailed { .. })));
    }

    #[test]
    fn parse_audio_duration_rejects_invalid_or_missing_duration() {
        let missing_duration = r#"{
            "streams": [
                { "codec_type": "audio", "codec_name": "flac" }
            ],
            "format": {}
        }"#;
        let err = parse_audio_duration_json(missing_duration);
        assert!(matches!(err, Err(MediaError::ProbeFailed { .. })));

        let zero_duration = r#"{
            "streams": [
                { "codec_type": "audio", "codec_name": "mp3", "duration": "0.0" }
            ],
            "format": { "duration": "-2.5" }
        }"#;
        let err = parse_audio_duration_json(zero_duration);
        assert!(matches!(err, Err(MediaError::ProbeFailed { .. })));

        let non_numeric = r#"{
            "streams": [
                { "codec_type": "audio", "codec_name": "aac", "duration": "N/A" }
            ],
            "format": { "duration": "N/A" }
        }"#;
        let err = parse_audio_duration_json(non_numeric);
        assert!(matches!(err, Err(MediaError::ProbeFailed { .. })));

        let err = parse_audio_duration_json("{invalid");
        assert!(matches!(err, Err(MediaError::ProbeFailed { .. })));
    }

    #[test]
    fn with_tools_wrappers_require_ffprobe() {
        let empty_tools = ToolPaths::new();
        let media = Path::new("/media/sample.mp4");
        assert!(matches!(
            probe_media_with_tools(&empty_tools, media),
            Err(MediaError::MissingTool(ref name)) if name == "ffprobe"
        ));
        assert!(matches!(
            probe_audio_duration_with_tools(&empty_tools, media),
            Err(MediaError::MissingTool(ref name)) if name == "ffprobe"
        ));
    }
}
