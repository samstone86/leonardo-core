//! DaVinci Resolve FCPXML 1.8–1.11 importer.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;

use crate::error::{MediaError, Result};
use crate::models::{TimeRange, TimelineSettings};
use crate::time::{parse_fcpxml_time, RationalTime};
use crate::url_codec::file_url_to_path;

/// A single clip reference extracted from an imported FCPXML `<spine>`.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedClipRef {
    /// Display name of the clip from FCPXML (or filename stem fallback).
    pub name: String,
    /// Decoded local filesystem path to the source media file.
    pub source_path: PathBuf,
    /// 0-based sequential position on the primary `<spine>`.
    pub timeline_index: usize,
    /// Optional In/Out source bounds extracted from the clip's `start` and `duration`.
    pub source_bounds: Option<TimeRange>,
    /// Source format width in pixels, if declared in `<resources>`.
    pub format_width: Option<u32>,
    /// Source format height in pixels, if declared in `<resources>`.
    pub format_height: Option<u32>,
    /// Source frame rate numerator, if declared via `frameDuration`.
    pub fps_num: Option<u32>,
    /// Source frame rate denominator, if declared via `frameDuration`.
    pub fps_den: Option<u32>,
}

/// Parsed timeline metadata and ordered clip references from an FCPXML document.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedTimeline {
    /// FCPXML specification version found on `<fcpxml version="...">`.
    pub fcpxml_version: String,
    /// Project name from `<project name="...">`, if present.
    pub project_name: Option<String>,
    /// Timeline settings derived from `<sequence format="...">` (or defaults).
    pub timeline_settings: TimelineSettings,
    /// Ordered clips discovered on the primary `<spine>`.
    pub clips: Vec<ImportedClipRef>,
    /// Non-fatal warnings encountered while parsing (e.g. missing asset refs or unparseable URLs).
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
struct ParsedFormat {
    width: Option<u32>,
    height: Option<u32>,
    fps_num: Option<u32>,
    fps_den: Option<u32>,
}

#[derive(Debug, Clone)]
struct ParsedAsset {
    name: Option<String>,
    src: Option<String>,
    format_id: Option<String>,
    start: Option<RationalTime>,
}

#[derive(Debug, Clone)]
struct PendingSpineClip {
    name: Option<String>,
    asset_ref: Option<String>,
    start_attr: Option<String>,
    duration_attr: Option<String>,
}

/// Imports an FCPXML document from disk.
pub fn import_fcpxml_file(path: &Path) -> Result<ImportedTimeline> {
    let xml = fs::read_to_string(path).map_err(|err| MediaError::io(path, err))?;
    import_fcpxml(&xml)
}

/// Parses an FCPXML 1.8–1.11 XML string into an [`ImportedTimeline`].
///
/// Supports both FCPXML 1.8/1.9 `<asset src="..."/>` and FCPXML 1.10/1.11
/// `<asset><media-rep kind="original-media" src="..."/></asset>`, as well as
/// `<asset-clip>`, `<video>`, and `<clip>` elements on `<spine>`. Non-media spine
/// elements (`<gap>`, `<title>`, `<transition>`, `<marker>`) are skipped gracefully.
pub fn import_fcpxml(xml: &str) -> Result<ImportedTimeline> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);

    let mut found_fcpxml_root = false;
    let mut fcpxml_version = String::new();
    let mut project_name: Option<String> = None;
    let mut sequence_format_id: Option<String> = None;

    let mut formats: HashMap<String, ParsedFormat> = HashMap::new();
    let mut assets: HashMap<String, ParsedAsset> = HashMap::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut raw_spine_clips: Vec<PendingSpineClip> = Vec::new();

    // Element nesting state
    let mut in_resources = false;
    let mut current_asset_id: Option<String> = None;
    let mut in_spine = false;
    let mut spine_depth: usize = 0;
    let mut active_spine_clip: Option<PendingSpineClip> = None;

    loop {
        match reader.read_event() {
            Ok(Event::Start(ref e)) => {
                let tag = local_name_string(e);
                match tag.as_str() {
                    "fcpxml" => {
                        found_fcpxml_root = true;
                        fcpxml_version =
                            get_attr(e, "version").unwrap_or_else(|| "1.9".to_string());
                        if !matches!(fcpxml_version.as_str(), "1.8" | "1.9" | "1.10" | "1.11") {
                            warnings.push(format!(
                                "Unrecognized FCPXML version '{fcpxml_version}'; attempting best-effort import"
                            ));
                        }
                    }
                    "resources" => {
                        in_resources = true;
                    }
                    "format" if in_resources => {
                        parse_format_element(e, &mut formats, &mut warnings);
                    }
                    "asset" if in_resources => {
                        if let Some(id) = parse_asset_element(e, &mut assets, &mut warnings) {
                            current_asset_id = Some(id);
                        }
                    }
                    "media-rep" if in_resources => {
                        if let Some(ref asset_id) = current_asset_id {
                            apply_media_rep(e, asset_id, &mut assets);
                        }
                    }
                    "project" => {
                        if project_name.is_none() {
                            project_name = get_attr(e, "name");
                        }
                    }
                    "sequence" => {
                        if sequence_format_id.is_none() {
                            sequence_format_id = get_attr(e, "format");
                        }
                    }
                    "spine" => {
                        in_spine = true;
                        spine_depth = 0;
                    }
                    _ if in_spine => {
                        spine_depth += 1;
                        if spine_depth == 1 {
                            match tag.as_str() {
                                "asset-clip" | "video" | "clip" => {
                                    active_spine_clip = Some(PendingSpineClip {
                                        name: get_attr(e, "name"),
                                        asset_ref: get_attr(e, "ref"),
                                        start_attr: get_attr(e, "start"),
                                        duration_attr: get_attr(e, "duration"),
                                    });
                                }
                                // Gracefully skip gaps, titles, transitions, markers, etc.
                                _ => {}
                            }
                        } else if spine_depth == 2 {
                            // Handle `<clip>` wrapping a nested `<video ref="..."/>` or `<asset-clip ref="..."/>`.
                            if let Some(ref mut pending) = active_spine_clip {
                                if pending.asset_ref.is_none()
                                    && matches!(tag.as_str(), "video" | "asset-clip")
                                {
                                    pending.asset_ref = get_attr(e, "ref");
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Empty(ref e)) => {
                let tag = local_name_string(e);
                match tag.as_str() {
                    "fcpxml" => {
                        found_fcpxml_root = true;
                        fcpxml_version =
                            get_attr(e, "version").unwrap_or_else(|| "1.9".to_string());
                    }
                    "format" if in_resources => {
                        parse_format_element(e, &mut formats, &mut warnings);
                    }
                    "asset" if in_resources => {
                        let _ = parse_asset_element(e, &mut assets, &mut warnings);
                    }
                    "media-rep" if in_resources => {
                        if let Some(ref asset_id) = current_asset_id {
                            apply_media_rep(e, asset_id, &mut assets);
                        }
                    }
                    _ if in_spine => {
                        if spine_depth == 0 {
                            if matches!(tag.as_str(), "asset-clip" | "video" | "clip") {
                                raw_spine_clips.push(PendingSpineClip {
                                    name: get_attr(e, "name"),
                                    asset_ref: get_attr(e, "ref"),
                                    start_attr: get_attr(e, "start"),
                                    duration_attr: get_attr(e, "duration"),
                                });
                            }
                        } else if spine_depth == 1 {
                            if let Some(ref mut pending) = active_spine_clip {
                                if pending.asset_ref.is_none()
                                    && matches!(tag.as_str(), "video" | "asset-clip")
                                {
                                    pending.asset_ref = get_attr(e, "ref");
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::End(ref e)) => {
                let tag = String::from_utf8_lossy(e.local_name().as_ref()).into_owned();
                match tag.as_str() {
                    "resources" => {
                        in_resources = false;
                        current_asset_id = None;
                    }
                    "asset" if in_resources => {
                        current_asset_id = None;
                    }
                    "spine" => {
                        if let Some(pending) = active_spine_clip.take() {
                            raw_spine_clips.push(pending);
                        }
                        in_spine = false;
                        spine_depth = 0;
                    }
                    _ if in_spine => {
                        if spine_depth == 1 {
                            if let Some(pending) = active_spine_clip.take() {
                                raw_spine_clips.push(pending);
                            }
                        }
                        spine_depth = spine_depth.saturating_sub(1);
                    }
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Err(err) => {
                return Err(MediaError::FcpxmlParse(format!(
                    "XML syntax error at position {}: {err}",
                    reader.error_position()
                )));
            }
            _ => {}
        }
    }

    if !found_fcpxml_root {
        return Err(MediaError::FcpxmlParse(
            "Document does not contain an <fcpxml> root element".to_string(),
        ));
    }

    // Resolve timeline settings from sequence format (fallback to defaults).
    let mut timeline_settings = TimelineSettings::default();
    if matches!(fcpxml_version.as_str(), "1.9" | "1.10" | "1.11") {
        timeline_settings.fcpxml_version = fcpxml_version.clone();
    }

    let seq_format = sequence_format_id.as_deref().and_then(|id| formats.get(id));

    if let Some(fmt) = seq_format {
        if let Some(w) = fmt.width {
            timeline_settings.width = w;
        }
        if let Some(h) = fmt.height {
            timeline_settings.height = h;
        }
        if let (Some(n), Some(d)) = (fmt.fps_num, fmt.fps_den) {
            timeline_settings.fps_num = n;
            timeline_settings.fps_den = d;
        }
    }

    // Resolve spine clips against parsed assets and formats.
    let mut clips = Vec::with_capacity(raw_spine_clips.len());
    for pending in raw_spine_clips {
        let Some(ref asset_ref) = pending.asset_ref else {
            warnings.push(format!(
                "Skipping spine clip '{}' without an asset ref attribute",
                pending.name.as_deref().unwrap_or("<unnamed>")
            ));
            continue;
        };

        let Some(asset) = assets.get(asset_ref) else {
            warnings.push(format!(
                "Skipping spine clip '{}': referenced asset '{asset_ref}' not found in <resources>",
                pending.name.as_deref().unwrap_or("<unnamed>")
            ));
            continue;
        };

        let Some(ref src_url) = asset.src else {
            warnings.push(format!(
                "Skipping asset '{asset_ref}': missing src attribute / <media-rep>"
            ));
            continue;
        };

        let source_path = match file_url_to_path(src_url) {
            Ok(path) => path,
            Err(err) => {
                warnings.push(format!(
                    "Skipping asset '{asset_ref}' with invalid URL '{src_url}': {err}"
                ));
                continue;
            }
        };

        let clip_name = pending
            .name
            .or_else(|| asset.name.clone())
            .or_else(|| {
                source_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(ToOwned::to_owned)
            })
            .unwrap_or_else(|| format!("clip_{}", clips.len() + 1));

        let source_bounds = resolve_source_bounds(
            pending.start_attr.as_deref(),
            pending.duration_attr.as_deref(),
            asset.start,
            &mut warnings,
        );

        let clip_format = asset
            .format_id
            .as_deref()
            .and_then(|id| formats.get(id))
            .or(seq_format);

        let timeline_index = clips.len();
        clips.push(ImportedClipRef {
            name: clip_name,
            source_path,
            timeline_index,
            source_bounds,
            format_width: clip_format.and_then(|f| f.width),
            format_height: clip_format.and_then(|f| f.height),
            fps_num: clip_format.and_then(|f| f.fps_num),
            fps_den: clip_format.and_then(|f| f.fps_den),
        });
    }

    Ok(ImportedTimeline {
        fcpxml_version,
        project_name,
        timeline_settings,
        clips,
        warnings,
    })
}

fn local_name_string(e: &BytesStart<'_>) -> String {
    String::from_utf8_lossy(e.local_name().as_ref()).into_owned()
}

fn get_attr(e: &BytesStart<'_>, key: &str) -> Option<String> {
    for attr in e.attributes().flatten() {
        if attr.key.as_ref() == key.as_bytes() {
            if let Ok(val) = attr.unescape_value() {
                return Some(val.into_owned());
            }
        }
    }
    None
}

fn parse_format_element(
    e: &BytesStart<'_>,
    formats: &mut HashMap<String, ParsedFormat>,
    warnings: &mut Vec<String>,
) {
    let Some(id) = get_attr(e, "id") else {
        return;
    };

    let width = get_attr(e, "width").and_then(|v| v.parse::<u32>().ok());
    let height = get_attr(e, "height").and_then(|v| v.parse::<u32>().ok());
    let (fps_num, fps_den) = match get_attr(e, "frameDuration") {
        Some(raw) => match parse_fcpxml_time(&raw) {
            Ok(rt) if rt.num > 0 && rt.den > 0 => {
                // frameDuration = fps_den / fps_num -> fps = rt.den / rt.num
                match (u32::try_from(rt.den), u32::try_from(rt.num)) {
                    (Ok(n), Ok(d)) => (Some(n), Some(d)),
                    _ => {
                        warnings.push(format!(
                            "Format '{id}' has out-of-range frameDuration '{raw}'"
                        ));
                        (None, None)
                    }
                }
            }
            Ok(_) => {
                warnings.push(format!(
                    "Format '{id}' has non-positive frameDuration '{raw}'"
                ));
                (None, None)
            }
            Err(err) => {
                warnings.push(format!(
                    "Format '{id}' has unparseable frameDuration '{raw}': {err}"
                ));
                (None, None)
            }
        },
        None => (None, None),
    };

    formats.insert(
        id,
        ParsedFormat {
            width,
            height,
            fps_num,
            fps_den,
        },
    );
}

fn parse_asset_element(
    e: &BytesStart<'_>,
    assets: &mut HashMap<String, ParsedAsset>,
    warnings: &mut Vec<String>,
) -> Option<String> {
    let id = get_attr(e, "id")?;
    let name = get_attr(e, "name");
    let src = get_attr(e, "src");
    let format_id = get_attr(e, "format");
    let start = match get_attr(e, "start") {
        Some(raw) => match parse_fcpxml_time(&raw) {
            Ok(rt) => Some(rt),
            Err(err) => {
                warnings.push(format!("Asset '{id}' has invalid start '{raw}': {err}"));
                None
            }
        },
        None => None,
    };

    assets.insert(
        id.clone(),
        ParsedAsset {
            name,
            src,
            format_id,
            start,
        },
    );
    Some(id)
}

fn apply_media_rep(e: &BytesStart<'_>, asset_id: &str, assets: &mut HashMap<String, ParsedAsset>) {
    let Some(src) = get_attr(e, "src") else {
        return;
    };
    let kind = get_attr(e, "kind");
    if let Some(asset) = assets.get_mut(asset_id) {
        if asset.src.is_none() || kind.as_deref() == Some("original-media") {
            asset.src = Some(src);
        }
    }
}

fn resolve_source_bounds(
    start_attr: Option<&str>,
    duration_attr: Option<&str>,
    asset_start: Option<RationalTime>,
    warnings: &mut Vec<String>,
) -> Option<TimeRange> {
    let dur_str = duration_attr?;
    let dur_rt = match parse_fcpxml_time(dur_str) {
        Ok(rt) => rt,
        Err(err) => {
            warnings.push(format!("Invalid clip duration '{dur_str}': {err}"));
            return None;
        }
    };

    let raw_start_rt = match start_attr {
        Some(s) => match parse_fcpxml_time(s) {
            Ok(rt) => rt,
            Err(err) => {
                warnings.push(format!("Invalid clip start '{s}': {err}"));
                RationalTime::zero()
            }
        },
        None => RationalTime::zero(),
    };

    // Subtract non-zero camera timecode start on <asset> when clip start is relative to it.
    let relative_start = match asset_start {
        Some(base) if base.num > 0 => match raw_start_rt.sub(base) {
            Ok(diff) if diff.num >= 0 => diff,
            _ => raw_start_rt,
        },
        _ => raw_start_rt,
    };

    let start_secs = relative_start.to_seconds().max(0.0);
    let duration_secs = dur_rt.to_seconds().max(0.0);
    let range = TimeRange {
        start_secs,
        end_secs: start_secs + duration_secs,
    };

    if range.is_valid() {
        Some(range)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fcpxml::export::{
        export_fcpxml_timeline, export_fcpxml_timeline_to_file, FcpxmlTimelineSpec, FcpxmlVideoItem,
    };
    use crate::models::{MediaMetadata, Orientation};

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

    fn assert_xml_well_formed(xml: &str) {
        let mut reader = Reader::from_str(xml);
        loop {
            match reader.read_event() {
                Ok(Event::Eof) => break,
                Ok(_) => {}
                Err(err) => panic!("XML not well-formed at {}: {err}", reader.error_position()),
            }
        }
    }

    #[test]
    fn embedded_timecode_offsets_asset_and_clip_start_and_roundtrips() {
        let timeline = TimelineSettings {
            fps_num: 60,
            fps_den: 1,
            width: 3840,
            height: 2160,
            fcpxml_version: "1.9".to_string(),
        };

        let mut meta = make_metadata(2688, 1512, 60_000, 1001, 30.0, true);
        meta.timecode = Some("01:00:00:00".to_string());

        let item = FcpxmlVideoItem::from_metadata(
            r"D:\Videoschnitt\DJI_0154.MP4",
            RationalTime::from_frames(120, 60, 1).expect("2s"),
            RationalTime::from_frames(600, 60, 1).expect("10s"),
            &meta,
            &timeline,
        );
        let spec = FcpxmlTimelineSpec::new("DJI Test", timeline.clone(), vec![item]);
        let xml = export_fcpxml_timeline(&spec).expect("export");
        assert_xml_well_formed(&xml);

        // 01:00:00:00 @ 60000/1001 NDF = 216000 * 1001 / 60000 = 18018/5s
        assert!(xml.contains("start=\"18018/5s\""));
        assert!(xml.contains("videoSources=\"1\""));
        assert!(xml.contains(
            "<media-rep kind=\"original-media\" src=\"file:///D:/Videoschnitt/DJI_0154.MP4\"/>"
        ));
        // Clip start = 18018/5s + 2/1s = 18028/5s
        assert!(xml.contains("start=\"18028/5s\""));

        // Round-trip import resolves relative source_bounds back to [2.0, 12.0].
        let imported = import_fcpxml(&xml).expect("import");
        assert_eq!(imported.clips.len(), 1);
        let bounds = imported.clips[0].source_bounds.expect("bounds");
        assert!((bounds.start_secs - 2.0).abs() < 1e-6);
        assert!((bounds.end_secs - 12.0).abs() < 1e-6);

        // Verify half-rate 29.97fps tmcd stream inside 59.94fps DJI video (04:59:24;26 -> 269472203/15000s).
        let mut dji_meta = make_metadata(2688, 1512, 60_000, 1001, 33.166467, true);
        dji_meta.timecode = Some("04:59:24;26".to_string());
        dji_meta.timecode_fps_num = Some(30_000);
        dji_meta.timecode_fps_den = Some(1001);

        let dji_item = FcpxmlVideoItem::from_metadata(
            r"D:\Videoschnitt\DJI_0154.MP4",
            RationalTime::zero(),
            RationalTime::from_frames(600, 60, 1).expect("10s"),
            &dji_meta,
            &timeline,
        );
        let dji_spec = FcpxmlTimelineSpec::new("DJI TMCD", timeline, vec![dji_item]);
        let dji_xml = export_fcpxml_timeline(&dji_spec).expect("export");
        assert!(dji_xml.contains("start=\"269472203/15000s\""));
    }

    #[test]
    fn mixed_fps_portrait_volume_and_v110_media_rep_roundtrip() {
        let timeline = TimelineSettings {
            fps_num: 25,
            fps_den: 1,
            width: 3840,
            height: 2160,
            fcpxml_version: "1.10".to_string(),
        };

        let meta1 = make_metadata(3840, 2160, 50, 1, 8.0, true);
        let mut i1 = FcpxmlVideoItem::from_metadata(
            r"C:\Clips\01_drohne_50fps.mp4",
            RationalTime::from_frames(25, 25, 1).expect("1s"),
            RationalTime::from_frames(75, 25, 1).expect("3s"),
            &meta1,
            &timeline,
        );
        i1.gain_db = Some(6.2);

        let meta2 = make_metadata(1080, 1920, 25, 1, 6.0, false);
        let mut i2 = FcpxmlVideoItem::from_metadata(
            r"C:\Clips\02_handy_hochformat_öüä.mp4",
            RationalTime::zero(),
            RationalTime::from_frames(75, 25, 1).expect("3s"),
            &meta2,
            &timeline,
        );
        i2.gain_db = Some(0.02); // Below 0.05dB threshold -> omitted

        let spec = FcpxmlTimelineSpec::new("Mixed Test", timeline, vec![i1, i2]);
        let xml = export_fcpxml_timeline(&spec).expect("export v1.10");
        assert_xml_well_formed(&xml);

        assert!(xml.contains("frameDuration=\"1/25s\""));
        assert!(xml.contains("frameDuration=\"1/50s\""));
        assert!(xml.contains("width=\"1080\" height=\"1920\""));
        assert!(xml.contains(
            "<media-rep kind=\"original-media\" src=\"file:///C:/Clips/01_drohne_50fps.mp4\"/>"
        ));
        assert!(xml.contains("<media-rep kind=\"original-media\" src=\"file:///C:/Clips/02_handy_hochformat_%C3%B6%C3%BC%C3%A4.mp4\"/>"));
        assert!(xml.contains("<adjust-volume amount=\"+6.2dB\"/>"));
        assert!(!xml.contains("0.0dB"));
        assert!(!xml.contains("adjust-transform"));
        assert!(!xml.contains("adjust-crop"));

        let imported = import_fcpxml(&xml).expect("import v1.10");
        assert_eq!(imported.fcpxml_version, "1.10");
        assert_eq!(imported.project_name.as_deref(), Some("Mixed Test"));
        assert_eq!(imported.timeline_settings.width, 3840);
        assert_eq!(imported.timeline_settings.height, 2160);
        assert_eq!(imported.timeline_settings.fps_num, 25);
        assert_eq!(imported.timeline_settings.fps_den, 1);
        assert_eq!(imported.clips.len(), 2);
        assert_eq!(
            imported.clips[0].source_path,
            PathBuf::from(r"C:\Clips\01_drohne_50fps.mp4")
        );
        assert_eq!(imported.clips[0].fps_num, Some(50));
        assert_eq!(
            imported.clips[1].source_path,
            PathBuf::from(r"C:\Clips\02_handy_hochformat_öüä.mp4")
        );
        assert_eq!(imported.clips[1].format_width, Some(1080));
        assert_eq!(imported.clips[1].format_height, Some(1920));
        assert_eq!(
            imported.clips[0].source_bounds,
            Some(TimeRange {
                start_secs: 1.0,
                end_secs: 4.0
            })
        );
    }

    #[test]
    fn export_to_file_and_import_round_trip() {
        let timeline = TimelineSettings::default();
        let meta1 = make_metadata(3840, 2160, 25, 1, 8.0, true);
        let meta2 = make_metadata(3840, 2160, 25, 1, 6.0, false);

        let items = vec![
            FcpxmlVideoItem::from_metadata(
                "/media/alpha.mp4",
                RationalTime::new(1, 1).expect("1s"),
                RationalTime::new(4, 1).expect("4s"),
                &meta1,
                &timeline,
            ),
            FcpxmlVideoItem::from_metadata(
                "/media/beta.mp4",
                RationalTime::zero(),
                RationalTime::new(6, 1).expect("6s"),
                &meta2,
                &timeline,
            ),
        ];
        let spec = FcpxmlTimelineSpec::new("Roundtrip", timeline, items);

        let tmp_file = std::env::temp_dir().join(format!(
            "leonardo_core_fcpxml_roundtrip_{}.fcpxml",
            std::process::id()
        ));
        export_fcpxml_timeline_to_file(&spec, &tmp_file).expect("export to file");

        let imported = import_fcpxml_file(&tmp_file).expect("import from file");
        let _ = fs::remove_file(&tmp_file);

        assert_eq!(imported.clips.len(), 2);
        assert_eq!(
            imported.clips[0].source_path,
            PathBuf::from("/media/alpha.mp4")
        );
        assert_eq!(imported.clips[0].timeline_index, 0);
        assert_eq!(
            imported.clips[0].source_bounds,
            Some(TimeRange {
                start_secs: 1.0,
                end_secs: 5.0
            })
        );
        assert_eq!(
            imported.clips[1].source_path,
            PathBuf::from("/media/beta.mp4")
        );
        assert_eq!(imported.clips[1].timeline_index, 1);
        assert_eq!(
            imported.clips[1].source_bounds,
            Some(TimeRange {
                start_secs: 0.0,
                end_secs: 6.0
            })
        );
    }

    #[test]
    fn import_synthetic_resolve_1_9_video_clip_and_skipped_elements() {
        let synthetic_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.9">
    <resources>
        <format id="r1" name="FFVideoFormat1080p60" frameDuration="1/60s" width="1920" height="1080" colorSpace="1-1-1 (Rec. 709)"/>
        <asset id="r2" name="Intro_Shot" src="file:///C:/Videos/Intro%20Shot.mp4" start="0s" duration="600/60s" hasVideo="1" format="r1"/>
        <asset id="r3" name="Main_Shot" src="file:///C:/Videos/Main%20%C3%9Cberblick.mp4" start="0s" duration="480/60s" hasVideo="1" format="r1"/>
        <asset id="r4" name="Outro_Shot" src="file:///C:/Videos/Outro.mp4" start="0s" duration="300/60s" hasVideo="1" format="r1"/>
        <effect id="r5" name="Basic Title" uid=".../Basic Title.moti"/>
    </resources>
    <library>
        <event name="Synthetic Event">
            <project name="Synthetic_Resolve_Project">
                <sequence format="r1" duration="600/60s" tcStart="0s" tcFormat="NDF">
                    <spine>
                        <video name="Intro_Shot" ref="r2" offset="0/60s" start="60/60s" duration="240/60s">
                            <marker start="60/60s" duration="1/60s" value="Chapter 1"/>
                            <title name="Intro Title" lane="1" ref="r5" offset="60/60s" start="0s" duration="120/60s"/>
                        </video>
                        <gap name="Gap" offset="240/60s" duration="60/60s" start="0s"/>
                        <asset-clip name="Main_Shot" ref="r3" offset="300/60s" start="0s" duration="180/60s" tcFormat="NDF"/>
                        <transition name="Cross Dissolve" offset="465/60s" duration="30/60s"/>
                        <clip name="Outro_Wrapper" offset="480/60s" start="30/60s" duration="120/60s">
                            <video ref="r4" offset="0s" start="0s" duration="300/60s"/>
                        </clip>
                    </spine>
                </sequence>
            </project>
        </event>
    </library>
</fcpxml>"#;

        let imported = import_fcpxml(synthetic_xml).expect("import synthetic 1.9");
        assert_eq!(imported.fcpxml_version, "1.9");
        assert_eq!(
            imported.project_name.as_deref(),
            Some("Synthetic_Resolve_Project")
        );
        assert_eq!(imported.timeline_settings.width, 1920);
        assert_eq!(imported.timeline_settings.height, 1080);
        assert_eq!(imported.timeline_settings.fps_num, 60);
        assert_eq!(imported.timeline_settings.fps_den, 1);
        assert!(imported.warnings.is_empty());

        assert_eq!(imported.clips.len(), 3);
        assert_eq!(imported.clips[0].name, "Intro_Shot");
        assert_eq!(
            imported.clips[0].source_path,
            PathBuf::from(r"C:\Videos\Intro Shot.mp4")
        );
        assert_eq!(imported.clips[0].timeline_index, 0);
        assert_eq!(
            imported.clips[0].source_bounds,
            Some(TimeRange {
                start_secs: 1.0,
                end_secs: 5.0
            })
        );

        assert_eq!(imported.clips[1].name, "Main_Shot");
        assert_eq!(
            imported.clips[1].source_path,
            PathBuf::from(r"C:\Videos\Main Überblick.mp4")
        );
        assert_eq!(imported.clips[1].timeline_index, 1);
        assert_eq!(
            imported.clips[1].source_bounds,
            Some(TimeRange {
                start_secs: 0.0,
                end_secs: 3.0
            })
        );

        assert_eq!(imported.clips[2].name, "Outro_Wrapper");
        assert_eq!(
            imported.clips[2].source_path,
            PathBuf::from(r"C:\Videos\Outro.mp4")
        );
        assert_eq!(imported.clips[2].timeline_index, 2);
        assert_eq!(
            imported.clips[2].source_bounds,
            Some(TimeRange {
                start_secs: 0.5,
                end_secs: 2.5
            })
        );
    }
}
