//! Strictly-LGPL video encoder discovery and FFmpeg argument construction.
//!
//! Only LGPL-compatible encoders (`h264_nvenc`, `h264_mf`, `h264_videotoolbox`,
//! `libopenh264`, `mpeg4`) are ever discovered or selected. GPL/nonfree encoders
//! such as `libx264` and `libx265` are explicitly excluded.

use std::fmt;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::error::{MediaError, Result};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Strictly-LGPL video encoders supported by `leonardo-core`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LgplVideoEncoder {
    /// NVIDIA NVENC hardware H.264 encoder (`h264_nvenc`).
    H264Nvenc,
    /// Windows Media Foundation hardware H.264 encoder (`h264_mf`).
    H264Mf,
    /// macOS VideoToolbox hardware H.264 encoder (`h264_videotoolbox`).
    H264Videotoolbox,
    /// Cisco OpenH264 software H.264 encoder (`libopenh264`).
    LibOpenH264,
    /// Built-in LGPL MPEG-4 Part 2 fallback encoder (`mpeg4`).
    Mpeg4,
}

impl LgplVideoEncoder {
    /// Returns the exact FFmpeg `-c:v` encoder name.
    pub const fn ffmpeg_name(self) -> &'static str {
        match self {
            Self::H264Nvenc => "h264_nvenc",
            Self::H264Mf => "h264_mf",
            Self::H264Videotoolbox => "h264_videotoolbox",
            Self::LibOpenH264 => "libopenh264",
            Self::Mpeg4 => "mpeg4",
        }
    }

    /// Parses an FFmpeg encoder name into an [`LgplVideoEncoder`] if it is on the strict LGPL allowlist.
    ///
    /// Returns `None` for any GPL/nonfree encoder (including `libx264` and `libx265`).
    pub fn from_ffmpeg_name(name: &str) -> Option<Self> {
        match name.trim() {
            "h264_nvenc" => Some(Self::H264Nvenc),
            "h264_mf" => Some(Self::H264Mf),
            "h264_videotoolbox" => Some(Self::H264Videotoolbox),
            "libopenh264" => Some(Self::LibOpenH264),
            "mpeg4" => Some(Self::Mpeg4),
            _ => None,
        }
    }

    /// Returns `true` if this encoder produces H.264 / AVC bitstreams.
    pub const fn is_h264(self) -> bool {
        !matches!(self, Self::Mpeg4)
    }
}

impl fmt::Display for LgplVideoEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.ffmpeg_name())
    }
}

/// Returns `true` if `name` is an allowed strictly-LGPL video encoder.
pub fn is_allowed_lgpl_encoder(name: &str) -> bool {
    LgplVideoEncoder::from_ffmpeg_name(name).is_some()
}

/// Returns the platform-ordered list of strictly-LGPL video encoder names.
///
/// Never includes GPL encoders such as `libx264` or `libx265`.
pub fn preferred_lgpl_encoders() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["h264_nvenc", "h264_mf", "libopenh264", "mpeg4"]
    }
    #[cfg(target_os = "macos")]
    {
        &["h264_videotoolbox", "libopenh264", "mpeg4"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        &["h264_nvenc", "libopenh264", "mpeg4"]
    }
}

/// Returns the platform-ordered list of [`LgplVideoEncoder`] variants.
pub fn preferred_lgpl_video_encoders() -> &'static [LgplVideoEncoder] {
    #[cfg(target_os = "windows")]
    {
        &[
            LgplVideoEncoder::H264Nvenc,
            LgplVideoEncoder::H264Mf,
            LgplVideoEncoder::LibOpenH264,
            LgplVideoEncoder::Mpeg4,
        ]
    }
    #[cfg(target_os = "macos")]
    {
        &[
            LgplVideoEncoder::H264Videotoolbox,
            LgplVideoEncoder::LibOpenH264,
            LgplVideoEncoder::Mpeg4,
        ]
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        &[
            LgplVideoEncoder::H264Nvenc,
            LgplVideoEncoder::LibOpenH264,
            LgplVideoEncoder::Mpeg4,
        ]
    }
}

/// Parses `ffmpeg -hide_banner -encoders` stdout and returns all available strictly-LGPL
/// video encoders (deduplicated, in order of appearance).
///
/// Any GPL or unknown encoder (e.g. `libx264`, `libx265`) is ignored.
pub fn parse_available_encoders(ffmpeg_encoders_stdout: &str) -> Vec<LgplVideoEncoder> {
    let mut found = Vec::new();
    for line in ffmpeg_encoders_stdout.lines() {
        let trimmed = line.trim();
        // Format: ` V..... h264_mf              H.264 via MediaFoundation`
        let mut parts = trimmed.split_whitespace();
        let Some(flags) = parts.next() else {
            continue;
        };
        if !flags.starts_with('V') || flags.len() < 2 {
            continue;
        }
        let Some(name) = parts.next() else {
            continue;
        };
        if let Some(encoder) = LgplVideoEncoder::from_ffmpeg_name(name) {
            if !found.contains(&encoder) {
                found.push(encoder);
            }
        }
    }
    found
}

/// Queries `ffmpeg_bin -hide_banner -encoders` and returns all available strictly-LGPL encoders.
pub fn probe_available_encoders(ffmpeg_bin: &Path) -> Result<Vec<LgplVideoEncoder>> {
    let mut cmd = Command::new(ffmpeg_bin);
    cmd.args(["-hide_banner", "-encoders"]);

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let output = cmd
        .output()
        .map_err(|err| MediaError::io(ffmpeg_bin, err))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(MediaError::RenderFailed(format!(
            "Failed to query ffmpeg encoders (status {}): {stderr}",
            output.status
        )));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    Ok(parse_available_encoders(&stdout))
}

/// Selects the highest-priority strictly-LGPL encoder for the current platform from `available`.
pub fn select_lgpl_video_encoder(available: &[LgplVideoEncoder]) -> Option<LgplVideoEncoder> {
    for &preferred in preferred_lgpl_video_encoders() {
        if available.contains(&preferred) {
            return Some(preferred);
        }
    }
    available.first().copied()
}

/// Selects `preferred` when it is present in `available`, otherwise falls back to
/// [`select_lgpl_video_encoder`].
pub fn select_lgpl_video_encoder_with_preference(
    available: &[LgplVideoEncoder],
    preferred: Option<LgplVideoEncoder>,
) -> Option<LgplVideoEncoder> {
    if let Some(pref) = preferred {
        if available.contains(&pref) {
            return Some(pref);
        }
    }
    select_lgpl_video_encoder(available)
}

/// Builds the video encoder FFmpeg CLI arguments (`-c:v`, `-pix_fmt`, optional `-g`, and bitrate/quality).
///
/// For `mpeg4`, uses `-q:v 5` unless `bitrate` is explicitly provided; for H.264 encoders,
/// uses `-b:v <bitrate>` (defaulting to `"5000k"` when `bitrate` is `None`).
pub fn encoder_args(
    encoder: LgplVideoEncoder,
    bitrate: Option<&str>,
    gop_size: Option<u32>,
) -> Vec<String> {
    let mut args = vec![
        "-c:v".to_string(),
        encoder.ffmpeg_name().to_string(),
        "-pix_fmt".to_string(),
        "yuv420p".to_string(),
    ];

    if let Some(gop) = gop_size {
        args.push("-g".to_string());
        args.push(gop.to_string());
    }

    match encoder {
        LgplVideoEncoder::Mpeg4 => {
            if let Some(br) = bitrate {
                args.push("-b:v".to_string());
                args.push(br.to_string());
            } else {
                args.push("-q:v".to_string());
                args.push("5".to_string());
            }
        }
        LgplVideoEncoder::H264Nvenc
        | LgplVideoEncoder::H264Mf
        | LgplVideoEncoder::H264Videotoolbox
        | LgplVideoEncoder::LibOpenH264 => {
            args.push("-b:v".to_string());
            args.push(bitrate.unwrap_or("5000k").to_string());
        }
    }

    args
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpl_encoders_are_never_allowed_or_selected() {
        assert!(!is_allowed_lgpl_encoder("libx264"));
        assert!(!is_allowed_lgpl_encoder("libx265"));
        assert!(!is_allowed_lgpl_encoder("libx264rgb"));
        assert!(!is_allowed_lgpl_encoder("libfdk_aac"));

        assert!(is_allowed_lgpl_encoder("h264_nvenc"));
        assert!(is_allowed_lgpl_encoder("h264_mf"));
        assert!(is_allowed_lgpl_encoder("h264_videotoolbox"));
        assert!(is_allowed_lgpl_encoder("libopenh264"));
        assert!(is_allowed_lgpl_encoder("mpeg4"));

        for &enc in preferred_lgpl_encoders() {
            assert_ne!(enc, "libx264");
            assert_ne!(enc, "libx265");
            assert!(is_allowed_lgpl_encoder(enc));
        }
    }

    #[test]
    fn parse_available_encoders_ignores_gpl_and_non_video() {
        let sample = "\
Encoders:
 V..... = Video
 A..... = Audio
 ------
 V....D libx264              libx264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10
 V....D libx265              libx265 H.265 / HEVC
 V....D h264_nvenc           NVIDIA NVENC H.264 encoder
 V..... h264_mf              H264 via MediaFoundation
 V..... libopenh264          OpenH264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10
 V.S... mpeg4                MPEG-4 part 2
 A....D aac                  AAC (Advanced Audio Coding)
";
        let parsed = parse_available_encoders(sample);
        assert_eq!(
            parsed,
            [
                LgplVideoEncoder::H264Nvenc,
                LgplVideoEncoder::H264Mf,
                LgplVideoEncoder::LibOpenH264,
                LgplVideoEncoder::Mpeg4,
            ]
        );
    }

    #[test]
    fn select_lgpl_video_encoder_respects_platform_priority() {
        let only_mpeg4 = [LgplVideoEncoder::Mpeg4];
        assert_eq!(
            select_lgpl_video_encoder(&only_mpeg4),
            Some(LgplVideoEncoder::Mpeg4)
        );
        assert_eq!(select_lgpl_video_encoder(&[]), None);

        let mixed = [LgplVideoEncoder::Mpeg4, LgplVideoEncoder::LibOpenH264];
        assert_eq!(
            select_lgpl_video_encoder(&mixed),
            Some(LgplVideoEncoder::LibOpenH264)
        );

        #[cfg(not(target_os = "macos"))]
        {
            let with_nvenc = [LgplVideoEncoder::LibOpenH264, LgplVideoEncoder::H264Nvenc];
            assert_eq!(
                select_lgpl_video_encoder(&with_nvenc),
                Some(LgplVideoEncoder::H264Nvenc)
            );
        }
    }

    #[test]
    fn encoder_args_formats_h264_and_mpeg4_correctly() {
        let nvenc_args = encoder_args(LgplVideoEncoder::H264Nvenc, Some("6000k"), Some(30));
        assert_eq!(
            nvenc_args,
            [
                "-c:v",
                "h264_nvenc",
                "-pix_fmt",
                "yuv420p",
                "-g",
                "30",
                "-b:v",
                "6000k",
            ]
        );
        let h264_args = encoder_args(LgplVideoEncoder::LibOpenH264, Some("2500k"), Some(15));
        assert_eq!(
            h264_args,
            [
                "-c:v",
                "libopenh264",
                "-pix_fmt",
                "yuv420p",
                "-g",
                "15",
                "-b:v",
                "2500k",
            ]
        );

        let mpeg4_args = encoder_args(LgplVideoEncoder::Mpeg4, None, None);
        assert_eq!(
            mpeg4_args,
            ["-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-q:v", "5"]
        );
    }

    #[test]
    fn select_with_preference_honors_available_choice_and_falls_back() {
        let available = [
            LgplVideoEncoder::H264Nvenc,
            LgplVideoEncoder::LibOpenH264,
            LgplVideoEncoder::Mpeg4,
        ];
        let picked_sw = select_lgpl_video_encoder_with_preference(
            &available,
            Some(LgplVideoEncoder::LibOpenH264),
        );
        assert_eq!(picked_sw, Some(LgplVideoEncoder::LibOpenH264));

        let picked_fallback = select_lgpl_video_encoder_with_preference(
            &available,
            Some(LgplVideoEncoder::H264Videotoolbox),
        );
        assert_eq!(picked_fallback, select_lgpl_video_encoder(&available));
    }
}
