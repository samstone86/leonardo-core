//! Exact rational time arithmetic, frame snapping, and FCPXML time string parsing.
//!
//! All timeline offsets and clip durations use exact reduced rational fractions
//! (`num / den` seconds) so accumulating hundreds or thousands of clips on PAL,
//! integer, or NTSC drop-frame timelines produces zero floating-point drift.

use serde::{Deserialize, Serialize};

use crate::error::{MediaError, Result};

/// Exact rational time (`num / den` seconds) for frame-accurate FCPXML timing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RationalTime {
    /// Numerator in timebase ticks.
    pub num: i64,
    /// Denominator (timebase per second, must be positive for valid durations).
    pub den: i64,
}

/// Computes the greatest common divisor of two non-negative 128-bit integers.
pub const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Computes the greatest common divisor of two `u64` values.
pub const fn gcd(a: u64, b: u64) -> u64 {
    gcd_u128(a as u128, b as u128) as u64
}

/// Reduces a signed `i128` fraction `(num / den)` to canonical form (`den > 0`,
/// `gcd(|num|, den) == 1`, and `0/1` when `num == 0`) and converts to [`RationalTime`].
fn normalize_i128(mut num: i128, mut den: i128) -> Result<RationalTime> {
    if den == 0 {
        return Err(MediaError::InvalidTime(
            "RationalTime denominator must not be zero".to_string(),
        ));
    }

    if num == 0 {
        return Ok(RationalTime::zero());
    }

    if den < 0 {
        num = num.checked_neg().ok_or_else(|| {
            MediaError::InvalidTime(
                "RationalTime numerator overflow during sign normalization".to_string(),
            )
        })?;
        den = den.checked_neg().ok_or_else(|| {
            MediaError::InvalidTime(
                "RationalTime denominator overflow during sign normalization".to_string(),
            )
        })?;
    }

    let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs()) as i128;
    let reduced_num = num / g;
    let reduced_den = den / g;

    let final_num = i64::try_from(reduced_num).map_err(|_| {
        MediaError::InvalidTime(format!(
            "RationalTime numerator {reduced_num} overflows i64"
        ))
    })?;
    let final_den = i64::try_from(reduced_den).map_err(|_| {
        MediaError::InvalidTime(format!(
            "RationalTime denominator {reduced_den} overflows i64"
        ))
    })?;

    Ok(RationalTime {
        num: final_num,
        den: final_den,
    })
}

impl RationalTime {
    /// Creates a canonical, GCD-reduced [`RationalTime`] (`den > 0`).
    ///
    /// Fails with [`MediaError::InvalidTime`] if `den == 0` or if sign normalization overflows `i64`.
    pub fn new(num: i64, den: i64) -> Result<Self> {
        normalize_i128(i128::from(num), i128::from(den))
    }

    /// Zero rational time (`0/1`).
    pub const fn zero() -> Self {
        Self { num: 0, den: 1 }
    }

    /// Converts an exact integer frame count at `fps_num / fps_den` fps into a [`RationalTime`].
    ///
    /// One frame lasts `fps_den / fps_num` seconds, so `frames` frames equal
    /// `(frames * fps_den) / fps_num` seconds.
    pub fn from_frames(frames: i64, fps_num: u32, fps_den: u32) -> Result<Self> {
        if fps_num == 0 || fps_den == 0 {
            return Err(MediaError::InvalidTime(format!(
                "Invalid frame rate {fps_num}/{fps_den}: numerator and denominator must be non-zero"
            )));
        }

        let num = i128::from(frames)
            .checked_mul(i128::from(fps_den))
            .ok_or_else(|| MediaError::InvalidTime("Frame count overflow".to_string()))?;
        let den = i128::from(fps_num);
        normalize_i128(num, den)
    }

    /// Snaps a floating-point duration in seconds to the nearest exact frame boundary
    /// of the given frame rate (`fps_num / fps_den`), eliminating floating-point drift.
    pub fn from_seconds_snapped(secs: f64, fps_num: u32, fps_den: u32) -> Result<Self> {
        if !secs.is_finite() {
            return Err(MediaError::InvalidTime(format!(
                "Cannot snap non-finite seconds value: {secs}"
            )));
        }
        if fps_num == 0 || fps_den == 0 {
            return Err(MediaError::InvalidTime(format!(
                "Invalid frame rate {fps_num}/{fps_den}: numerator and denominator must be non-zero"
            )));
        }

        let exact_frames = secs * f64::from(fps_num) / f64::from(fps_den);
        if !exact_frames.is_finite()
            || exact_frames < (i64::MIN as f64)
            || exact_frames > (i64::MAX as f64)
        {
            return Err(MediaError::InvalidTime(format!(
                "Seconds value {secs} overflows frame count at {fps_num}/{fps_den} fps"
            )));
        }

        let snapped_frames = exact_frames.round() as i64;
        Self::from_frames(snapped_frames, fps_num, fps_den)
    }

    /// Exact rational addition (`self + rhs`), reduced by GCD.
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: Self) -> Result<Self> {
        if self.den == 0 || rhs.den == 0 {
            return Err(MediaError::InvalidTime(
                "Cannot add RationalTime with zero denominator".to_string(),
            ));
        }

        let a_num = i128::from(self.num);
        let a_den = i128::from(self.den);
        let b_num = i128::from(rhs.num);
        let b_den = i128::from(rhs.den);

        // Divide out common denominator factor first to prevent intermediate i128 overflow.
        let g = gcd_u128(a_den.unsigned_abs(), b_den.unsigned_abs()) as i128;
        let a_den_red = a_den / g;
        let b_den_red = b_den / g;

        let term1 = a_num
            .checked_mul(b_den_red)
            .ok_or_else(|| MediaError::InvalidTime("RationalTime addition overflow".to_string()))?;
        let term2 = b_num
            .checked_mul(a_den_red)
            .ok_or_else(|| MediaError::InvalidTime("RationalTime addition overflow".to_string()))?;
        let num = term1
            .checked_add(term2)
            .ok_or_else(|| MediaError::InvalidTime("RationalTime addition overflow".to_string()))?;
        let den = a_den_red
            .checked_mul(b_den)
            .ok_or_else(|| MediaError::InvalidTime("RationalTime addition overflow".to_string()))?;

        normalize_i128(num, den)
    }

    /// Exact rational subtraction (`self - rhs`), reduced by GCD.
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: Self) -> Result<Self> {
        if rhs.den == 0 {
            return Err(MediaError::InvalidTime(
                "Cannot subtract RationalTime with zero denominator".to_string(),
            ));
        }
        let neg_rhs_num = i128::from(rhs.num).checked_neg().ok_or_else(|| {
            MediaError::InvalidTime("RationalTime subtraction overflow".to_string())
        })?;
        let neg_rhs = normalize_i128(neg_rhs_num, i128::from(rhs.den))?;
        self.add(neg_rhs)
    }

    /// Converts this rational time to floating-point seconds (`0.0` if `den == 0`).
    pub fn to_seconds(self) -> f64 {
        if self.den == 0 {
            0.0
        } else {
            self.num as f64 / self.den as f64
        }
    }

    /// Converts this rational time to floating-point seconds, or `None` if `den == 0`.
    pub fn to_secs(self) -> Option<f64> {
        if self.den == 0 {
            None
        } else {
            Some(self.num as f64 / self.den as f64)
        }
    }

    /// Formats this rational time in FCPXML notation (`"0s"` when `num == 0`, else `"<num>/<den>s"`).
    pub fn to_fcpxml_string(self) -> String {
        if self.num == 0 {
            "0s".to_string()
        } else {
            format!("{}/{}s", self.num, self.den)
        }
    }
}

/// Returns the duration of a single frame (`fps_den / fps_num` seconds), reduced by GCD.
///
/// Returns [`RationalTime::zero()`] if either `fps_num` or `fps_den` is zero.
pub fn frame_duration(fps_num: u32, fps_den: u32) -> RationalTime {
    if fps_num == 0 || fps_den == 0 {
        return RationalTime::zero();
    }
    normalize_i128(i128::from(fps_den), i128::from(fps_num))
        .unwrap_or_else(|_| RationalTime::zero())
}

/// Returns `true` if the frame rate uses NTSC drop-frame timecode (`29.97` or `59.94` fps).
///
/// Note that `23.976` (`24000/1001`) is always non-drop-frame (`NDF`) per SMPTE/FCPXML rules.
pub const fn is_drop_frame(fps_num: u32, fps_den: u32) -> bool {
    fps_den == 1001 && (fps_num == 30_000 || fps_num == 60_000)
}

/// Parses an embedded SMPTE timecode (`HH:MM:SS:FF` or drop-frame `HH:MM:SS;FF`) into a
/// reduced [`RationalTime`] at `(fps_num, fps_den)` along with a `is_drop_frame` flag.
///
/// Returns `None` if the timecode string is malformed or the frame rate is invalid.
pub fn parse_smpte_timecode(tc: &str, fps_num: u32, fps_den: u32) -> Option<(RationalTime, bool)> {
    if fps_num == 0 || fps_den == 0 {
        return None;
    }

    let trimmed = tc.trim();
    if trimmed.is_empty() {
        return None;
    }

    let (hms_part, ff_part, is_df) = if let Some((left, right)) = trimmed.rsplit_once(';') {
        (left, right, true)
    } else if let Some((left, right)) = trimmed.rsplit_once('.') {
        (left, right, true)
    } else if let Some((left, right)) = trimmed.rsplit_once(':') {
        (left, right, false)
    } else {
        return None;
    };

    let mut hms = hms_part.split(':');
    let hh: i64 = hms.next()?.parse().ok()?;
    let mm: i64 = hms.next()?.parse().ok()?;
    let ss: i64 = hms.next()?.parse().ok()?;
    if hms.next().is_some() {
        return None;
    }
    let ff: i64 = ff_part.parse().ok()?;

    let nominal_fps = (f64::from(fps_num) / f64::from(fps_den)).round() as i64;
    if nominal_fps <= 0 || hh < 0 || !(0..60).contains(&mm) || !(0..60).contains(&ss) {
        return None;
    }
    if ff < 0 || ff >= nominal_fps {
        return None;
    }

    let total_seconds = hh
        .checked_mul(3600)?
        .checked_add(mm * 60)?
        .checked_add(ss)?;
    let raw_frames = total_seconds.checked_mul(nominal_fps)?.checked_add(ff)?;

    let total_frames = if is_df {
        let drop_frames = match nominal_fps {
            30 => 2,
            60 => 4,
            _ => 0,
        };
        let total_minutes = hh.checked_mul(60)?.checked_add(mm)?;
        let dropped = drop_frames * (total_minutes - total_minutes / 10);
        raw_frames.saturating_sub(dropped)
    } else {
        raw_frames
    };

    let rational = RationalTime::from_frames(total_frames, fps_num, fps_den).ok()?;
    Some((rational, is_df))
}

/// Parses an FCPXML rational time string into a reduced [`RationalTime`].
///
/// Supported formats:
/// - `"0s"`
/// - `"257/60s"`, `"1001/30000s"`, `"-1/25s"`
/// - `"5s"`, `"-12s"`
/// - `"2.5s"`, `"-0.25s"`
pub fn parse_fcpxml_time(s: &str) -> Result<RationalTime> {
    let trimmed = s.trim();
    let Some(body) = trimmed.strip_suffix('s') else {
        return Err(MediaError::InvalidTime(format!(
            "FCPXML time '{s}' must end with 's'"
        )));
    };

    if body.is_empty() {
        return Err(MediaError::InvalidTime(format!(
            "FCPXML time '{s}' is empty before 's'"
        )));
    }

    if let Some((num_str, den_str)) = body.split_once('/') {
        if den_str.contains('/') {
            return Err(MediaError::InvalidTime(format!(
                "FCPXML time '{s}' contains multiple '/' separators"
            )));
        }
        let num: i64 = num_str.trim().parse().map_err(|_| {
            MediaError::InvalidTime(format!("Invalid numerator in FCPXML time '{s}'"))
        })?;
        let den: i64 = den_str.trim().parse().map_err(|_| {
            MediaError::InvalidTime(format!("Invalid denominator in FCPXML time '{s}'"))
        })?;
        return RationalTime::new(num, den);
    }

    if let Some((int_str, frac_str)) = body.split_once('.') {
        if frac_str.contains('.') {
            return Err(MediaError::InvalidTime(format!(
                "FCPXML time '{s}' contains multiple decimal points"
            )));
        }
        let negative = int_str.starts_with('-');
        let unsigned_int_str = int_str
            .strip_prefix('-')
            .or_else(|| int_str.strip_prefix('+'))
            .unwrap_or(int_str);

        if (unsigned_int_str.is_empty() && frac_str.is_empty())
            || !unsigned_int_str.chars().all(|c| c.is_ascii_digit())
            || !frac_str.chars().all(|c| c.is_ascii_digit())
        {
            return Err(MediaError::InvalidTime(format!(
                "Invalid decimal FCPXML time '{s}'"
            )));
        }

        let trimmed_frac = frac_str.trim_end_matches('0');
        let scale_exp = u32::try_from(trimmed_frac.len()).map_err(|_| {
            MediaError::InvalidTime(format!("Fractional part too long in FCPXML time '{s}'"))
        })?;
        let den = 10_i128.checked_pow(scale_exp).ok_or_else(|| {
            MediaError::InvalidTime(format!("Decimal precision overflow in FCPXML time '{s}'"))
        })?;

        let int_part: i128 = if unsigned_int_str.is_empty() {
            0
        } else {
            unsigned_int_str.parse().map_err(|_| {
                MediaError::InvalidTime(format!("Invalid integer part in FCPXML time '{s}'"))
            })?
        };
        let frac_part: i128 = if trimmed_frac.is_empty() {
            0
        } else {
            trimmed_frac.parse().map_err(|_| {
                MediaError::InvalidTime(format!("Invalid fractional part in FCPXML time '{s}'"))
            })?
        };

        let magnitude = int_part
            .checked_mul(den)
            .and_then(|v| v.checked_add(frac_part))
            .ok_or_else(|| {
                MediaError::InvalidTime(format!("Decimal overflow in FCPXML time '{s}'"))
            })?;
        let signed_num = if negative { -magnitude } else { magnitude };
        return normalize_i128(signed_num, den);
    }

    let whole: i64 = body
        .parse()
        .map_err(|_| MediaError::InvalidTime(format!("Invalid integer FCPXML time '{s}'")))?;
    RationalTime::new(whole, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gcd_and_normalization() {
        assert_eq!(gcd(0, 25), 25);
        assert_eq!(gcd(25, 0), 25);
        assert_eq!(gcd(100, 25), 25);
        assert_eq!(gcd(1001, 30_000), 1);

        let rt = RationalTime::new(100, 25).expect("valid");
        assert_eq!(rt, RationalTime { num: 4, den: 1 });
        assert_eq!(rt.to_fcpxml_string(), "4/1s");

        let neg = RationalTime::new(6, -8).expect("valid");
        assert_eq!(neg, RationalTime { num: -3, den: 4 });

        let zero = RationalTime::new(0, 60).expect("valid");
        assert_eq!(zero, RationalTime::zero());
        assert_eq!(zero.to_fcpxml_string(), "0s");

        assert!(matches!(
            RationalTime::new(1, 0),
            Err(MediaError::InvalidTime(_))
        ));
    }

    #[test]
    fn frame_snapping_pal_and_ntsc() {
        // 25 fps PAL
        let f25 = RationalTime::from_frames(75, 25, 1).expect("75 frames @ 25fps");
        assert_eq!(f25, RationalTime { num: 3, den: 1 });
        assert!((f25.to_seconds() - 3.0).abs() < 1e-12);

        // Snap 3.01s to 25fps (75.25 -> 75 frames = 3/1s)
        let snapped = RationalTime::from_seconds_snapped(3.01, 25, 1).expect("snap");
        assert_eq!(snapped, RationalTime { num: 3, den: 1 });

        // Snap 3.03s to 25fps (75.75 -> 76 frames = 76/25s)
        let snapped2 = RationalTime::from_seconds_snapped(3.03, 25, 1).expect("snap2");
        assert_eq!(snapped2, RationalTime { num: 76, den: 25 });

        // NTSC 23.976 (24000/1001)
        let ntsc23976 = RationalTime::from_frames(24, 24_000, 1001).expect("23.976");
        assert_eq!(
            ntsc23976,
            RationalTime {
                num: 1001,
                den: 1000
            }
        );
        assert_eq!(
            frame_duration(24_000, 1001).to_fcpxml_string(),
            "1001/24000s"
        );
        assert!(!is_drop_frame(24_000, 1001));

        // NTSC 29.97 (30000/1001)
        let ntsc2997 = RationalTime::from_frames(1, 30_000, 1001).expect("29.97");
        assert_eq!(ntsc2997.to_fcpxml_string(), "1001/30000s");
        assert_eq!(frame_duration(30_000, 1001), ntsc2997);
        assert!(is_drop_frame(30_000, 1001));

        // NTSC 59.94 (60000/1001)
        let ntsc5994 = RationalTime::from_frames(1, 60_000, 1001).expect("59.94");
        assert_eq!(ntsc5994.to_fcpxml_string(), "1001/60000s");
        assert!(is_drop_frame(60_000, 1001));

        // Non-finite rejected
        assert!(RationalTime::from_seconds_snapped(f64::NAN, 25, 1).is_err());
        assert!(RationalTime::from_seconds_snapped(f64::INFINITY, 25, 1).is_err());
    }

    #[test]
    fn zero_drift_across_1000_ntsc_clips() {
        // 1000 clips of 137 frames each at 29.97 fps (30000/1001)
        let clip_dur = RationalTime::from_frames(137, 30_000, 1001).expect("clip dur");
        let mut total = RationalTime::zero();
        for _ in 0..1000 {
            total = total.add(clip_dur).expect("add");
        }

        let expected = RationalTime::from_frames(137_000, 30_000, 1001).expect("expected");
        assert_eq!(total, expected);

        // Subtracting back 1000 times must land on exact zero.
        let mut remaining = total;
        for _ in 0..1000 {
            remaining = remaining.sub(clip_dur).expect("sub");
        }
        assert_eq!(remaining, RationalTime::zero());
    }

    #[test]
    fn parse_fcpxml_time_variants() {
        assert_eq!(parse_fcpxml_time("0s").expect("0s"), RationalTime::zero());
        assert_eq!(
            parse_fcpxml_time("257/60s").expect("257/60s"),
            RationalTime { num: 257, den: 60 }
        );
        assert_eq!(
            parse_fcpxml_time("1001/30000s").expect("1001/30000s"),
            RationalTime {
                num: 1001,
                den: 30_000
            }
        );
        assert_eq!(
            parse_fcpxml_time("5s").expect("5s"),
            RationalTime { num: 5, den: 1 }
        );
        assert_eq!(
            parse_fcpxml_time("2.5s").expect("2.5s"),
            RationalTime { num: 5, den: 2 }
        );
        assert_eq!(
            parse_fcpxml_time("-2.5s").expect("-2.5s"),
            RationalTime { num: -5, den: 2 }
        );
        assert_eq!(
            parse_fcpxml_time("0/60s").expect("0/60s"),
            RationalTime::zero()
        );

        assert!(parse_fcpxml_time("5").is_err());
        assert!(parse_fcpxml_time("s").is_err());
        assert!(parse_fcpxml_time("1/0s").is_err());
        assert!(parse_fcpxml_time("1/2/3s").is_err());
        assert!(parse_fcpxml_time("abc/2s").is_err());
    }

    #[test]
    fn parse_smpte_timecode_ndf_and_df() {
        let (zero, is_df) = parse_smpte_timecode("00:00:00:00", 25, 1).expect("zero");
        assert_eq!(zero, RationalTime::zero());
        assert!(!is_df);

        let (one_hr, is_df) = parse_smpte_timecode("01:00:00:00", 25, 1).expect("1h 25fps");
        assert_eq!(one_hr.to_fcpxml_string(), "3600/1s");
        assert!(!is_df);

        // 00:01:00;02 @ 29.97 DF = (60 * 30 + 2 - 2) = 1800 frames -> 1800 * 1001 / 30000 = 3003/50s
        let (df_tc, is_df) = parse_smpte_timecode("00:01:00;02", 30_000, 1001).expect("29.97 DF");
        assert_eq!(df_tc.to_fcpxml_string(), "3003/50s");
        assert!(is_df);

        assert!(parse_smpte_timecode("invalid", 25, 1).is_none());
        assert!(parse_smpte_timecode("00:00:00:25", 25, 1).is_none());
    }
}
