//! Background music sequencing and speech-aware automatic music ducking.
//!
//! All calculations are deterministic and pure-Rust so preview playback,
//! DaVinci Resolve FCPXML export, and direct FFmpeg rendering share identical
//! audio mix data.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::models::{MusicRules, MusicTrack};

/// Small floating-point tolerance in seconds for boundary and timestamp comparisons.
const TIME_EPSILON: f64 = 1e-6;

/// Minimum allowed volume gain adjustment in dB.
const MIN_GAIN_DB: f32 = -96.0;

/// Maximum allowed volume gain adjustment in dB.
const MAX_GAIN_DB: f32 = 24.0;

/// Maximum crossfade ratio relative to the shorter of two adjacent music tracks.
const CROSSFADE_MAX_RATIO: f64 = 0.45;

/// Timeline interval containing speech or foreground audio that should duck music.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeechInterval {
    /// Interval start time on the timeline in seconds.
    pub start_secs: f64,
    /// Interval end time on the timeline in seconds.
    pub end_secs: f64,
}

impl SpeechInterval {
    /// Creates a new [`SpeechInterval`] from start and end timestamps in seconds.
    pub const fn new(start_secs: f64, end_secs: f64) -> Self {
        Self {
            start_secs,
            end_secs,
        }
    }
}

/// Single volume automation keyframe along the timeline.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VolumeKeyframe {
    /// Timeline timestamp in seconds.
    pub time_secs: f64,
    /// Relative volume gain in dB at `time_secs`.
    pub gain_db: f32,
}

/// Scheduled placement of a background music track on the timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MusicPlacement {
    /// Identifier of the referenced [`MusicTrack`].
    pub track_id: String,
    /// Original source file path of the music track.
    pub source_path: PathBuf,
    /// Timeline start time in seconds.
    pub timeline_start_secs: f64,
    /// Timeline end time in seconds.
    pub timeline_end_secs: f64,
    /// Start offset inside the source music file in seconds.
    pub source_start_secs: f64,
    /// Played duration of this placement in seconds.
    pub duration_secs: f64,
    /// Base track gain in dB copied from the [`MusicTrack`].
    pub gain_db: f32,
    /// Fade-in duration in seconds at the start of this placement.
    pub fade_in_secs: f64,
    /// Fade-out duration in seconds at the end of this placement.
    pub fade_out_secs: f64,
}

/// Contiguous timeline interval with a static ducked or unducked music gain.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MusicDuckSegment {
    /// Segment start time on the timeline in seconds.
    pub start_secs: f64,
    /// Segment end time on the timeline in seconds.
    pub end_secs: f64,
    /// Relative ducking gain in dB (`0.0` when unducked, `duck_db` when ducked).
    pub gain_db: f32,
    /// Whether music is ducked during this segment.
    pub is_ducked: bool,
}

/// Timeline marker indicating the start or end of a music ducking region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DuckMarker {
    /// Timeline timestamp in seconds.
    pub time_secs: f64,
    /// Human-readable marker label (e.g. `"Ducking Start (-18 dB)"`).
    pub label: String,
    /// `true` for ducking start markers, `false` for ducking end markers.
    pub is_duck_start: bool,
}

/// Complete music sequencing and speech-aware ducking plan for a timeline.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioMixPlan {
    /// Sequenced background music placements covering the timeline.
    pub music_placements: Vec<MusicPlacement>,
    /// Smooth linear volume automation keyframes for music ducking.
    pub ducking_keyframes: Vec<VolumeKeyframe>,
    /// Contiguous segmented ducking intervals for Resolve fallback export.
    pub ducking_segments: Vec<MusicDuckSegment>,
    /// Timeline markers annotating ducking start/end points.
    pub duck_markers: Vec<DuckMarker>,
}

/// Sequences background music tracks across `[0.0, total_duration_secs]`
/// with clamped crossfades between consecutive tracks and timeline boundary fades.
pub fn plan_music_sequence(
    music_tracks: &[MusicTrack],
    music_rules: &MusicRules,
    total_duration_secs: f64,
) -> Vec<MusicPlacement> {
    if !music_rules.enabled || !total_duration_secs.is_finite() || total_duration_secs <= 0.0 {
        return Vec::new();
    }

    let valid_tracks: Vec<&MusicTrack> = music_tracks
        .iter()
        .filter(|t| t.duration_secs.is_finite() && t.duration_secs > 0.0)
        .collect();
    if valid_tracks.is_empty() {
        return Vec::new();
    }

    let fade_in_rule = sanitize_non_negative(music_rules.fade_in_secs);
    let fade_out_rule = sanitize_non_negative(music_rules.fade_out_secs);
    let crossfade_rule = sanitize_non_negative(music_rules.crossfade_secs);

    let mut placements: Vec<MusicPlacement> = Vec::with_capacity(valid_tracks.len());
    let mut cursor = 0.0_f64;

    for track in valid_tracks {
        if cursor + TIME_EPSILON >= total_duration_secs {
            break;
        }

        let track_dur = track.duration_secs;
        let gain_db = if track.gain_db.is_finite() {
            track.gain_db
        } else {
            0.0
        };

        if let Some(prev) = placements.last_mut() {
            let max_cf = prev.duration_secs.min(track_dur) * CROSSFADE_MAX_RATIO;
            let cf = crossfade_rule.min(max_cf);
            let start = (cursor - cf).max(0.0);
            let overlap = (cursor - start).max(0.0);
            let end = (start + track_dur).min(total_duration_secs);
            let dur = end - start;
            if dur <= TIME_EPSILON {
                break;
            }

            prev.fade_out_secs = overlap.min(prev.duration_secs);
            placements.push(MusicPlacement {
                track_id: track.id.clone(),
                source_path: track.source_path.clone(),
                timeline_start_secs: start,
                timeline_end_secs: end,
                source_start_secs: 0.0,
                duration_secs: dur,
                gain_db,
                fade_in_secs: overlap.min(dur),
                fade_out_secs: 0.0,
            });
            cursor = end;
        } else {
            let start = 0.0;
            let end = track_dur.min(total_duration_secs);
            let dur = end - start;
            if dur <= TIME_EPSILON {
                break;
            }

            placements.push(MusicPlacement {
                track_id: track.id.clone(),
                source_path: track.source_path.clone(),
                timeline_start_secs: start,
                timeline_end_secs: end,
                source_start_secs: 0.0,
                duration_secs: dur,
                gain_db,
                fade_in_secs: fade_in_rule.min(dur),
                fade_out_secs: 0.0,
            });
            cursor = end;
        }
    }

    if let Some(last) = placements.last_mut() {
        last.fade_out_secs = fade_out_rule.min(last.duration_secs);
    }

    placements
}

/// Sequences background music tracks across `[0.0, total_duration_secs]`, automatically
/// looping the track list with crossfades until the full timeline duration is covered.
///
/// Behaves identically to [`plan_music_sequence`] when the tracks already cover or exceed
/// `total_duration_secs`, and applies boundary fade-in on the first placement and fade-out
/// on the final placement.
pub fn plan_music_sequence_looped(
    music_tracks: &[MusicTrack],
    music_rules: &MusicRules,
    total_duration_secs: f64,
) -> Vec<MusicPlacement> {
    if !music_rules.enabled || !total_duration_secs.is_finite() || total_duration_secs <= 0.0 {
        return Vec::new();
    }

    let valid_tracks: Vec<&MusicTrack> = music_tracks
        .iter()
        .filter(|t| t.duration_secs.is_finite() && t.duration_secs > TIME_EPSILON)
        .collect();
    if valid_tracks.is_empty() {
        return Vec::new();
    }

    let fade_in_rule = sanitize_non_negative(music_rules.fade_in_secs);
    let fade_out_rule = sanitize_non_negative(music_rules.fade_out_secs);
    let crossfade_rule = sanitize_non_negative(music_rules.crossfade_secs);

    let mut placements: Vec<MusicPlacement> = Vec::new();
    let mut cursor = 0.0_f64;
    let mut index: usize = 0;

    // Hard safety cap prevents runaway iteration on degenerate sub-millisecond tracks.
    const MAX_LOOP_PLACEMENTS: usize = 10_000;

    while cursor + TIME_EPSILON < total_duration_secs && placements.len() < MAX_LOOP_PLACEMENTS {
        let track = valid_tracks[index % valid_tracks.len()];
        index += 1;

        let track_dur = track.duration_secs;
        let gain_db = if track.gain_db.is_finite() {
            track.gain_db
        } else {
            0.0
        };

        if let Some(prev) = placements.last_mut() {
            let max_cf = prev.duration_secs.min(track_dur) * CROSSFADE_MAX_RATIO;
            let cf = crossfade_rule.min(max_cf);
            let start = (cursor - cf).max(0.0);
            let overlap = (cursor - start).max(0.0);
            let end = (start + track_dur).min(total_duration_secs);
            let dur = end - start;
            if dur <= TIME_EPSILON || end <= cursor + TIME_EPSILON {
                break;
            }

            prev.fade_out_secs = overlap.min(prev.duration_secs);
            placements.push(MusicPlacement {
                track_id: track.id.clone(),
                source_path: track.source_path.clone(),
                timeline_start_secs: start,
                timeline_end_secs: end,
                source_start_secs: 0.0,
                duration_secs: dur,
                gain_db,
                fade_in_secs: overlap.min(dur),
                fade_out_secs: 0.0,
            });
            cursor = end;
        } else {
            let start = 0.0;
            let end = track_dur.min(total_duration_secs);
            let dur = end - start;
            if dur <= TIME_EPSILON {
                break;
            }

            placements.push(MusicPlacement {
                track_id: track.id.clone(),
                source_path: track.source_path.clone(),
                timeline_start_secs: start,
                timeline_end_secs: end,
                source_start_secs: 0.0,
                duration_secs: dur,
                gain_db,
                fade_in_secs: fade_in_rule.min(dur),
                fade_out_secs: 0.0,
            });
            cursor = end;
        }
    }

    if let Some(last) = placements.last_mut() {
        last.fade_out_secs = fade_out_rule.min(last.duration_secs);
    }

    placements
}

/// Computes speech-aware music ducking keyframes, contiguous fallback segments,
/// and ducking markers across `[0.0, total_duration_secs]`.
pub fn compute_music_ducking(
    speech_intervals: &[SpeechInterval],
    music_rules: &MusicRules,
    total_duration_secs: f64,
) -> (Vec<VolumeKeyframe>, Vec<MusicDuckSegment>, Vec<DuckMarker>) {
    if !music_rules.ducking_enabled
        || !total_duration_secs.is_finite()
        || total_duration_secs <= 0.0
    {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let duck_regions =
        expand_and_merge_intervals(speech_intervals, music_rules, total_duration_secs);
    let duck_db = if music_rules.duck_db.is_finite() {
        music_rules.duck_db.clamp(MIN_GAIN_DB, MAX_GAIN_DB)
    } else {
        -18.0
    };

    let ducking_segments = build_ducking_segments(&duck_regions, total_duration_secs, duck_db);
    let ramp_secs = sanitize_non_negative(music_rules.duck_ramp_secs);
    let ducking_keyframes =
        build_ducking_keyframes(&duck_regions, total_duration_secs, duck_db, ramp_secs);
    let duck_markers = build_duck_markers(&duck_regions, duck_db);

    (ducking_keyframes, ducking_segments, duck_markers)
}

/// Computes the complete [`AudioMixPlan`] (music placements, ducking keyframes,
/// segmented ducking fallback, and ducking markers) from project-agnostic speech intervals.
pub fn compute_audio_mix(
    speech_intervals: &[SpeechInterval],
    music_tracks: &[MusicTrack],
    music_rules: &MusicRules,
    total_duration_secs: f64,
) -> AudioMixPlan {
    if !music_rules.enabled || !total_duration_secs.is_finite() || total_duration_secs <= 0.0 {
        return AudioMixPlan::default();
    }

    let music_placements = plan_music_sequence(music_tracks, music_rules, total_duration_secs);
    let (ducking_keyframes, ducking_segments, duck_markers) =
        compute_music_ducking(speech_intervals, music_rules, total_duration_secs);

    AudioMixPlan {
        music_placements,
        ducking_keyframes,
        ducking_segments,
        duck_markers,
    }
}

/// Expands raw speech intervals by lead-in / hold-out, clamps to `[0.0, total_duration]`,
/// sorts, and bridges gaps `<= gap_bridge_secs`.
fn expand_and_merge_intervals(
    raw: &[SpeechInterval],
    music_rules: &MusicRules,
    total_duration: f64,
) -> Vec<(f64, f64)> {
    if raw.is_empty() {
        return Vec::new();
    }

    let lead_in = sanitize_non_negative(music_rules.duck_lead_in_secs);
    let hold_out = sanitize_non_negative(music_rules.duck_hold_out_secs);
    let gap_bridge = sanitize_non_negative(music_rules.gap_bridge_secs);

    let mut expanded: Vec<(f64, f64)> = raw
        .iter()
        .filter_map(|interval| {
            if !interval.start_secs.is_finite()
                || !interval.end_secs.is_finite()
                || interval.end_secs <= interval.start_secs + TIME_EPSILON
            {
                return None;
            }
            let s = (interval.start_secs - lead_in).clamp(0.0, total_duration);
            let e = (interval.end_secs + hold_out).clamp(0.0, total_duration);
            if e > s + TIME_EPSILON {
                Some((s, e))
            } else {
                None
            }
        })
        .collect();

    expanded.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(expanded.len());
    for (start, end) in expanded {
        if let Some(last) = merged.last_mut() {
            if start <= last.1 + gap_bridge + TIME_EPSILON {
                last.1 = last.1.max(end);
                continue;
            }
        }
        merged.push((start, end));
    }

    merged
}

/// Builds contiguous [`MusicDuckSegment`] intervals covering `[0.0, total_duration]`.
fn build_ducking_segments(
    duck_regions: &[(f64, f64)],
    total_duration: f64,
    duck_db: f32,
) -> Vec<MusicDuckSegment> {
    let mut segments: Vec<MusicDuckSegment> = Vec::new();
    let mut cursor = 0.0_f64;

    for &(start, end) in duck_regions {
        if start > cursor + TIME_EPSILON {
            segments.push(MusicDuckSegment {
                start_secs: cursor,
                end_secs: start,
                gain_db: 0.0,
                is_ducked: false,
            });
        }
        segments.push(MusicDuckSegment {
            start_secs: start,
            end_secs: end,
            gain_db: duck_db,
            is_ducked: true,
        });
        cursor = end;
    }

    if cursor + TIME_EPSILON < total_duration {
        segments.push(MusicDuckSegment {
            start_secs: cursor,
            end_secs: total_duration,
            gain_db: 0.0,
            is_ducked: false,
        });
    }

    segments
}

/// Builds sorted, deduplicated [`VolumeKeyframe`] points with smooth linear ramps.
fn build_ducking_keyframes(
    duck_regions: &[(f64, f64)],
    total_duration: f64,
    duck_db: f32,
    ramp_secs: f64,
) -> Vec<VolumeKeyframe> {
    if duck_regions.is_empty() {
        return vec![
            VolumeKeyframe {
                time_secs: 0.0,
                gain_db: 0.0,
            },
            VolumeKeyframe {
                time_secs: total_duration,
                gain_db: 0.0,
            },
        ];
    }

    let mut raw: Vec<VolumeKeyframe> = Vec::with_capacity(duck_regions.len() * 4 + 2);

    if duck_regions[0].0 > TIME_EPSILON {
        raw.push(VolumeKeyframe {
            time_secs: 0.0,
            gain_db: 0.0,
        });
    }

    for &(start, end) in duck_regions {
        let region_dur = (end - start).max(0.0);
        let has_start_ramp = start > TIME_EPSILON;
        let has_end_ramp = end + TIME_EPSILON < total_duration;
        let max_ramp = if has_start_ramp && has_end_ramp {
            region_dur * 0.5
        } else {
            region_dur
        };
        let eff_ramp = ramp_secs.min(max_ramp);

        if has_start_ramp && eff_ramp > TIME_EPSILON {
            raw.push(VolumeKeyframe {
                time_secs: start,
                gain_db: 0.0,
            });
            raw.push(VolumeKeyframe {
                time_secs: start + eff_ramp,
                gain_db: duck_db,
            });
        } else {
            raw.push(VolumeKeyframe {
                time_secs: start,
                gain_db: duck_db,
            });
        }

        if has_end_ramp && eff_ramp > TIME_EPSILON {
            raw.push(VolumeKeyframe {
                time_secs: end - eff_ramp,
                gain_db: duck_db,
            });
            raw.push(VolumeKeyframe {
                time_secs: end,
                gain_db: 0.0,
            });
        } else {
            raw.push(VolumeKeyframe {
                time_secs: end,
                gain_db: duck_db,
            });
        }
    }

    if let Some(&(_, last_end)) = duck_regions.last() {
        if last_end + TIME_EPSILON < total_duration {
            raw.push(VolumeKeyframe {
                time_secs: total_duration,
                gain_db: 0.0,
            });
        }
    }

    raw.sort_by(|a, b| a.time_secs.total_cmp(&b.time_secs));

    let mut deduped: Vec<VolumeKeyframe> = Vec::with_capacity(raw.len());
    for kf in raw {
        if let Some(prev) = deduped.last_mut() {
            if (kf.time_secs - prev.time_secs).abs() <= TIME_EPSILON {
                prev.gain_db = kf.gain_db;
                continue;
            }
        }
        deduped.push(kf);
    }

    deduped
}

/// Builds [`DuckMarker`] annotations at the start and end of each duck region.
fn build_duck_markers(duck_regions: &[(f64, f64)], duck_db: f32) -> Vec<DuckMarker> {
    let start_label = format!("Ducking Start ({})", format_db_label(duck_db));
    let end_label = "Ducking Ende (0 dB)".to_string();

    let mut markers: Vec<DuckMarker> = Vec::with_capacity(duck_regions.len() * 2);
    for &(start, end) in duck_regions {
        markers.push(DuckMarker {
            time_secs: start,
            label: start_label.clone(),
            is_duck_start: true,
        });
        markers.push(DuckMarker {
            time_secs: end,
            label: end_label.clone(),
            is_duck_start: false,
        });
    }
    markers
}

/// Formats a dB gain value concisely (e.g. `"-18 dB"` or `"-12.5 dB"`).
fn format_db_label(db: f32) -> String {
    let rounded = (db * 10.0).round() / 10.0;
    if (rounded - rounded.round()).abs() < 1e-4 {
        format!("{} dB", rounded.round() as i32)
    } else {
        format!("{rounded:.1} dB")
    }
}

/// Returns `value` clamped to `>= 0.0`, or `0.0` if non-finite.
fn sanitize_non_negative(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_music_track(id: &str, duration_secs: f64, gain_db: f32) -> MusicTrack {
        MusicTrack {
            id: id.to_string(),
            source_path: PathBuf::from(format!("C:/music/{id}.mp3")),
            duration_secs,
            gain_db,
            beats_secs: Vec::new(),
        }
    }

    #[test]
    fn music_sequence_handles_crossfade_clamping_and_final_trim() {
        let tracks = [
            make_music_track("m1", 10.0, -3.0),
            make_music_track("m2", 10.0, -1.5),
            make_music_track("m3", 10.0, 0.0),
        ];
        let rules = MusicRules {
            enabled: true,
            fade_in_secs: 1.5,
            fade_out_secs: 2.0,
            crossfade_secs: 2.0,
            ..Default::default()
        };

        let placements = plan_music_sequence(&tracks, &rules, 15.0);
        assert_eq!(placements.len(), 2);

        let p0 = &placements[0];
        assert_eq!(p0.track_id, "m1");
        assert!((p0.timeline_start_secs - 0.0).abs() < 1e-6);
        assert!((p0.timeline_end_secs - 10.0).abs() < 1e-6);
        assert!((p0.duration_secs - 10.0).abs() < 1e-6);
        assert!((p0.fade_in_secs - 1.5).abs() < 1e-6);
        assert!((p0.fade_out_secs - 2.0).abs() < 1e-6);
        assert!((p0.gain_db - (-3.0)).abs() < 1e-6);

        let p1 = &placements[1];
        assert_eq!(p1.track_id, "m2");
        assert!((p1.timeline_start_secs - 8.0).abs() < 1e-6);
        assert!((p1.timeline_end_secs - 15.0).abs() < 1e-6);
        assert!((p1.duration_secs - 7.0).abs() < 1e-6);
        assert!((p1.fade_in_secs - 2.0).abs() < 1e-6);
        assert!((p1.fade_out_secs - 2.0).abs() < 1e-6);
        assert!((p1.gain_db - (-1.5)).abs() < 1e-6);
    }

    #[test]
    fn music_sequence_clamps_excessive_crossfade_to_ratio_and_empty_when_disabled() {
        let tracks = [
            make_music_track("short1", 4.0, 0.0),
            make_music_track("short2", 4.0, 0.0),
        ];
        let mut rules = MusicRules {
            enabled: false,
            crossfade_secs: 5.0,
            fade_in_secs: 1.0,
            fade_out_secs: 1.0,
            ..Default::default()
        };

        assert!(plan_music_sequence(&tracks, &rules, 10.0).is_empty());

        rules.enabled = true;
        let placements = plan_music_sequence(&tracks, &rules, 10.0);
        assert_eq!(placements.len(), 2);
        // 4.0 * 0.45 = 1.8s max crossfade.
        assert!((placements[0].fade_out_secs - 1.8).abs() < 1e-6);
        assert!((placements[1].timeline_start_secs - 2.2).abs() < 1e-6);
        assert!((placements[1].fade_in_secs - 1.8).abs() < 1e-6);
        assert!((placements[1].fade_out_secs - 1.0).abs() < 1e-6);
    }

    #[test]
    fn compute_audio_mix_generates_ramps_gap_bridging_segments_and_markers() {
        let speech = [
            SpeechInterval::new(2.0, 3.0),
            SpeechInterval::new(4.2, 5.0),
            SpeechInterval::new(9.0, 10.0),
        ];
        let tracks = [make_music_track("bgm", 20.0, -4.0)];
        let rules = MusicRules {
            enabled: true,
            ducking_enabled: true,
            duck_db: -18.0,
            duck_lead_in_secs: 0.3,
            duck_hold_out_secs: 0.5,
            duck_ramp_secs: 0.3,
            gap_bridge_secs: 1.5,
            ..Default::default()
        };

        let mix = compute_audio_mix(&speech, &tracks, &rules, 12.0);

        assert_eq!(mix.music_placements.len(), 1);
        assert!((mix.music_placements[0].duration_secs - 12.0).abs() < 1e-6);

        // Expanded: [1.7, 3.5] and [3.9, 5.5] -> gap 0.4 <= 1.5 -> bridged to [1.7, 5.5].
        // Second region: [8.7, 10.5] (gap 3.2 > 1.5 -> stays separate).
        assert_eq!(mix.ducking_segments.len(), 5);
        assert!(!mix.ducking_segments[0].is_ducked);
        assert!((mix.ducking_segments[0].start_secs - 0.0).abs() < 1e-6);
        assert!((mix.ducking_segments[0].end_secs - 1.7).abs() < 1e-6);

        assert!(mix.ducking_segments[1].is_ducked);
        assert!((mix.ducking_segments[1].start_secs - 1.7).abs() < 1e-6);
        assert!((mix.ducking_segments[1].end_secs - 5.5).abs() < 1e-6);
        assert!((mix.ducking_segments[1].gain_db - (-18.0)).abs() < 1e-6);

        assert!(!mix.ducking_segments[2].is_ducked);
        assert!((mix.ducking_segments[2].start_secs - 5.5).abs() < 1e-6);
        assert!((mix.ducking_segments[2].end_secs - 8.7).abs() < 1e-6);

        assert!(mix.ducking_segments[3].is_ducked);
        assert!((mix.ducking_segments[3].start_secs - 8.7).abs() < 1e-6);
        assert!((mix.ducking_segments[3].end_secs - 10.5).abs() < 1e-6);

        assert!(!mix.ducking_segments[4].is_ducked);
        assert!((mix.ducking_segments[4].start_secs - 10.5).abs() < 1e-6);
        assert!((mix.ducking_segments[4].end_secs - 12.0).abs() < 1e-6);

        // Keyframes: sorted, deduplicated, 0.3s ramps at 1.7..2.0, 5.2..5.5, 8.7..9.0, 10.2..10.5.
        assert_eq!(mix.ducking_keyframes.len(), 10);
        for pair in mix.ducking_keyframes.windows(2) {
            assert!(pair[1].time_secs > pair[0].time_secs);
        }
        assert!((mix.ducking_keyframes[0].time_secs - 0.0).abs() < 1e-6);
        assert!((mix.ducking_keyframes[1].time_secs - 1.7).abs() < 1e-6);
        assert!((mix.ducking_keyframes[1].gain_db - 0.0).abs() < 1e-6);
        assert!((mix.ducking_keyframes[2].time_secs - 2.0).abs() < 1e-6);
        assert!((mix.ducking_keyframes[2].gain_db - (-18.0)).abs() < 1e-6);
        assert!((mix.ducking_keyframes[3].time_secs - 5.2).abs() < 1e-6);
        assert!((mix.ducking_keyframes[3].gain_db - (-18.0)).abs() < 1e-6);
        assert!((mix.ducking_keyframes[4].time_secs - 5.5).abs() < 1e-6);
        assert!((mix.ducking_keyframes[4].gain_db - 0.0).abs() < 1e-6);

        // Markers at start and end of each duck region.
        assert_eq!(mix.duck_markers.len(), 4);
        assert_eq!(mix.duck_markers[0].label, "Ducking Start (-18 dB)");
        assert!(mix.duck_markers[0].is_duck_start);
        assert!((mix.duck_markers[0].time_secs - 1.7).abs() < 1e-6);
        assert_eq!(mix.duck_markers[1].label, "Ducking Ende (0 dB)");
        assert!(!mix.duck_markers[1].is_duck_start);
        assert!((mix.duck_markers[1].time_secs - 5.5).abs() < 1e-6);
    }

    #[test]
    fn compute_music_ducking_handles_full_duration_speech_and_fractional_db() {
        let speech = [SpeechInterval::new(0.0, 4.0)];
        let rules = MusicRules {
            enabled: true,
            ducking_enabled: true,
            duck_db: -12.5,
            duck_lead_in_secs: 0.2,
            duck_hold_out_secs: 0.2,
            duck_ramp_secs: 0.2,
            ..Default::default()
        };

        let (keyframes, segments, markers) = compute_music_ducking(&speech, &rules, 4.0);

        assert_eq!(segments.len(), 1);
        assert!(segments[0].is_ducked);
        assert!((segments[0].start_secs - 0.0).abs() < 1e-6);
        assert!((segments[0].end_secs - 4.0).abs() < 1e-6);
        assert_eq!(keyframes.len(), 2);
        assert!((keyframes[0].gain_db - (-12.5)).abs() < 1e-6);
        assert!((keyframes[1].gain_db - (-12.5)).abs() < 1e-6);
        assert_eq!(markers.len(), 2);
        assert_eq!(markers[0].label, "Ducking Start (-12.5 dB)");
        assert_eq!(markers[1].label, "Ducking Ende (0 dB)");
    }

    #[test]
    fn compute_music_ducking_returns_flat_keyframes_when_no_speech() {
        let rules = MusicRules {
            enabled: true,
            ducking_enabled: true,
            ..Default::default()
        };

        let (keyframes, segments, markers) = compute_music_ducking(&[], &rules, 10.0);
        assert_eq!(keyframes.len(), 2);
        assert!((keyframes[0].time_secs - 0.0).abs() < 1e-6);
        assert!((keyframes[1].time_secs - 10.0).abs() < 1e-6);
        assert_eq!(segments.len(), 1);
        assert!(!segments[0].is_ducked);
        assert!(markers.is_empty());
    }

    #[test]
    fn audio_mix_plan_serializes_with_camel_case_fields() {
        let plan = AudioMixPlan {
            music_placements: vec![MusicPlacement {
                track_id: "m1".to_string(),
                source_path: PathBuf::from("track.mp3"),
                timeline_start_secs: 0.0,
                timeline_end_secs: 10.0,
                source_start_secs: 0.0,
                duration_secs: 10.0,
                gain_db: -3.0,
                fade_in_secs: 1.0,
                fade_out_secs: 1.0,
            }],
            ducking_keyframes: vec![VolumeKeyframe {
                time_secs: 0.0,
                gain_db: 0.0,
            }],
            ducking_segments: vec![MusicDuckSegment {
                start_secs: 0.0,
                end_secs: 10.0,
                gain_db: 0.0,
                is_ducked: false,
            }],
            duck_markers: vec![DuckMarker {
                time_secs: 2.0,
                label: "Ducking Start (-18 dB)".to_string(),
                is_duck_start: true,
            }],
        };

        let json = serde_json::to_string(&plan).expect("serialize AudioMixPlan");
        assert!(json.contains("\"musicPlacements\""));
        assert!(json.contains("\"timelineStartSecs\""));
        assert!(json.contains("\"duckingKeyframes\""));
        assert!(json.contains("\"duckingSegments\""));
        assert!(json.contains("\"isDucked\""));
        assert!(json.contains("\"duckMarkers\""));
        assert!(json.contains("\"isDuckStart\""));

        let decoded: AudioMixPlan = serde_json::from_str(&json).expect("deserialize AudioMixPlan");
        assert_eq!(decoded, plan);
    }

    #[test]
    fn plan_music_sequence_looped_repeats_short_track_across_full_duration() {
        let track = MusicTrack {
            id: "bg-1".to_string(),
            source_path: PathBuf::from("bg.mp3"),
            duration_secs: 10.0,
            gain_db: -12.0,
            beats_secs: Vec::new(),
        };
        let rules = MusicRules {
            enabled: true,
            fade_in_secs: 1.5,
            fade_out_secs: 2.0,
            crossfade_secs: 2.0,
            ..MusicRules::default()
        };

        let placements = plan_music_sequence_looped(&[track], &rules, 25.0);
        // 1st: 0..10, 2nd: 8..18, 3rd: 16..25
        assert_eq!(placements.len(), 3);
        assert!((placements[0].timeline_start_secs - 0.0).abs() < 1e-6);
        assert!((placements[0].timeline_end_secs - 10.0).abs() < 1e-6);
        assert!((placements[0].fade_in_secs - 1.5).abs() < 1e-6);
        assert!((placements[0].fade_out_secs - 2.0).abs() < 1e-6);

        assert!((placements[1].timeline_start_secs - 8.0).abs() < 1e-6);
        assert!((placements[1].timeline_end_secs - 18.0).abs() < 1e-6);
        assert!((placements[1].fade_in_secs - 2.0).abs() < 1e-6);
        assert!((placements[1].fade_out_secs - 2.0).abs() < 1e-6);

        assert!((placements[2].timeline_start_secs - 16.0).abs() < 1e-6);
        assert!((placements[2].timeline_end_secs - 25.0).abs() < 1e-6);
        assert!((placements[2].fade_in_secs - 2.0).abs() < 1e-6);
        assert!((placements[2].fade_out_secs - 2.0).abs() < 1e-6);
    }
}
