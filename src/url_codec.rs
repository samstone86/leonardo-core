//! RFC 3986 `file://` URL encoding and decoding for cross-platform media paths.
//!
//! Handles Windows drive paths (`C:\...`), extended-length paths (`\\?\...`),
//! Windows UNC shares (`\\server\share\...`), and POSIX absolute paths (`/Users/...`)
//! with proper UTF-8 percent-encoding for spaces, umlauts, `#`, `%`, `?`, brackets, etc.

use std::path::{Path, PathBuf};

use crate::error::{MediaError, Result};

/// Returns `true` if `byte` is an RFC 3986 unreserved character (`ALPHA / DIGIT / "-" / "." / "_" / "~"`).
const fn is_unreserved(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~')
}

/// Percent-encodes a single URL path segment according to RFC 3986 using uppercase hex.
fn percent_encode_segment(segment: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for &b in segment.as_bytes() {
        if is_unreserved(b) {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
}

/// Decodes a single ASCII hex digit into its numeric value (`0..=15`).
const fn hex_val(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Percent-decodes an RFC 3986 string into a valid UTF-8 [`String`].
fn percent_decode(input: &str) -> Result<String> {
    let bytes = input.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(MediaError::InvalidUrl(format!(
                    "Truncated percent-encoding in URL '{input}'"
                )));
            }
            let hi = hex_val(bytes[i + 1]).ok_or_else(|| {
                MediaError::InvalidUrl(format!("Invalid percent-encoding hex digit in '{input}'"))
            })?;
            let lo = hex_val(bytes[i + 2]).ok_or_else(|| {
                MediaError::InvalidUrl(format!("Invalid percent-encoding hex digit in '{input}'"))
            })?;
            decoded.push((hi << 4) | lo);
            i += 3;
        } else {
            decoded.push(bytes[i]);
            i += 1;
        }
    }

    String::from_utf8(decoded).map_err(|err| {
        MediaError::InvalidUrl(format!(
            "Percent-decoded URL '{input}' is not valid UTF-8: {err}"
        ))
    })
}

/// Returns `true` if `s` begins with a Windows drive prefix like `C:\`, `C:/`, or exact `C:`.
fn is_windows_drive_path(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() >= 2
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes.len() == 2 || bytes[2] == b'\\' || bytes[2] == b'/')
}

/// Converts an absolute filesystem [`Path`] to an RFC 3986 `file://` URL.
///
/// Examples:
/// - `C:\Users\Max Müller\clip 1.mp4` -> `file:///C:/Users/Max%20M%C3%BCller/clip%201.mp4`
/// - `\\server\share\clip 1.mp4` -> `file://server/share/clip%201.mp4`
/// - `/Users/max/clip 1.mp4` -> `file:///Users/max/clip%201.mp4`
pub fn path_to_file_url(path: &Path) -> Result<String> {
    let raw = path.to_str().ok_or_else(|| {
        MediaError::InvalidUrl(format!(
            "Path '{}' contains non-UTF-8 characters",
            path.display()
        ))
    })?;

    if raw.is_empty() {
        return Err(MediaError::InvalidUrl(
            "Cannot convert an empty path to a file:// URL".to_string(),
        ));
    }

    // Handle Windows extended-length prefixes: `\\?\UNC\server\share\...` and `\\?\C:\...`.
    if let Some(unc_rest) = raw
        .strip_prefix(r"\\?\UNC\")
        .or_else(|| raw.strip_prefix(r"\\?\unc\"))
    {
        return encode_unc_path(unc_rest);
    }
    let normalized = raw.strip_prefix(r"\\?\").unwrap_or(raw);

    // Handle standard Windows UNC paths: `\\server\share\...`.
    if let Some(unc_rest) = normalized.strip_prefix(r"\\") {
        return encode_unc_path(unc_rest);
    }

    // Handle Windows drive paths: `C:\...` or `C:/...`.
    if is_windows_drive_path(normalized) {
        let drive_prefix = &normalized[..2]; // e.g. "C:"
        let rest = &normalized[2..];
        let mut url = String::with_capacity(normalized.len() + 16);
        url.push_str("file:///");
        url.push_str(drive_prefix);

        let slash_normalized = rest.replace('\\', "/");
        if slash_normalized.is_empty() {
            return Ok(url);
        }

        let trimmed = slash_normalized
            .strip_prefix('/')
            .unwrap_or(&slash_normalized);
        url.push('/');
        if !trimmed.is_empty() {
            encode_segments(trimmed, &mut url);
        }
        return Ok(url);
    }

    // Handle POSIX absolute paths: `/Users/...`.
    if let Some(posix_rest) = normalized.strip_prefix('/') {
        let mut url = String::with_capacity(normalized.len() + 16);
        url.push_str("file:///");
        if !posix_rest.is_empty() {
            encode_segments(posix_rest, &mut url);
        }
        return Ok(url);
    }

    Err(MediaError::InvalidUrl(format!(
        "Path '{}' must be an absolute path to convert to a file:// URL",
        path.display()
    )))
}

fn encode_unc_path(unc_without_leading_slashes: &str) -> Result<String> {
    let slash_normalized = unc_without_leading_slashes.replace('\\', "/");
    let mut parts = slash_normalized.splitn(2, '/');
    let host = parts.next().unwrap_or("");
    let rest = parts.next().unwrap_or("");

    if host.is_empty() {
        return Err(MediaError::InvalidUrl(format!(
            "UNC path '\\\\{unc_without_leading_slashes}' is missing a host name"
        )));
    }

    let mut url = String::with_capacity(slash_normalized.len() + 16);
    url.push_str("file://");
    percent_encode_segment(host, &mut url);
    if !rest.is_empty() {
        url.push('/');
        encode_segments(rest, &mut url);
    }
    Ok(url)
}

fn encode_segments(slash_path: &str, out: &mut String) {
    for (idx, segment) in slash_path.split('/').enumerate() {
        if idx > 0 {
            out.push('/');
        }
        percent_encode_segment(segment, out);
    }
}

/// Decodes a `file://` URL into a filesystem [`PathBuf`].
///
/// Supports:
/// - `file:///C:/Users/Max%20M%C3%BCller/clip%201.mp4` -> `C:\Users\Max Müller\clip 1.mp4`
/// - `file://localhost/C:/Users/...` -> `C:\Users\...`
/// - `file://server/share/clip%201.mp4` -> `\\server\share\clip 1.mp4`
/// - `file:///Users/max/clip%201.mp4` -> `/Users/max/clip 1.mp4`
pub fn file_url_to_path(url: &str) -> Result<PathBuf> {
    let trimmed = url.trim();
    if trimmed.len() < 7 || !trimmed[..7].eq_ignore_ascii_case("file://") {
        return Err(MediaError::InvalidUrl(format!(
            "URL '{url}' does not start with 'file://'"
        )));
    }

    let without_scheme = &trimmed[7..];
    let Some(slash_idx) = without_scheme.find('/') else {
        return Err(MediaError::InvalidUrl(format!(
            "file:// URL '{url}' is missing a path component"
        )));
    };

    let authority = &without_scheme[..slash_idx];
    let raw_path = &without_scheme[slash_idx..];

    if authority.is_empty() || authority.eq_ignore_ascii_case("localhost") {
        let decoded = percent_decode(raw_path)?;
        // Check for Windows drive letter path: `/C:/...` or `/C:`
        if let Some(after_slash) = decoded.strip_prefix('/') {
            if is_windows_drive_path(after_slash) {
                return Ok(PathBuf::from(after_slash.replace('/', "\\")));
            }
        }
        return Ok(PathBuf::from(decoded));
    }

    // Non-empty, non-localhost authority -> Windows UNC path `\\server\share\...`.
    let decoded_host = percent_decode(authority)?;
    let decoded_path = percent_decode(raw_path)?;
    let unc = format!(r"\\{}{}", decoded_host, decoded_path.replace('/', "\\"));
    Ok(PathBuf::from(unc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_drive_path_with_umlauts_spaces_and_specials() {
        let path = Path::new(r"C:\Users\Max Müller\Reise #1 [100%] ?\clip 1.mp4");
        let url = path_to_file_url(path).expect("encode windows path");
        assert_eq!(
            url,
            "file:///C:/Users/Max%20M%C3%BCller/Reise%20%231%20%5B100%25%5D%20%3F/clip%201.mp4"
        );

        let decoded = file_url_to_path(&url).expect("decode windows url");
        assert_eq!(decoded, PathBuf::from(path));
    }

    #[test]
    fn windows_localhost_and_lowercase_drive() {
        let decoded = file_url_to_path("file://localhost/C:/Users/Max%20M%C3%BCller/clip%201.mp4")
            .expect("decode localhost");
        assert_eq!(decoded, PathBuf::from(r"C:\Users\Max Müller\clip 1.mp4"));

        let lower =
            file_url_to_path("file:///c:/Users/tester/Videos/sample_project/clips/clip_01.mp4")
                .expect("decode lowercase drive");
        assert_eq!(
            lower,
            PathBuf::from(r"c:\Users\tester\Videos\sample_project\clips\clip_01.mp4")
        );
    }

    #[test]
    fn windows_unc_and_extended_length_paths() {
        let unc = Path::new(r"\\nas-box\Urlaub 2026\Drohne öüä.mp4");
        let url = path_to_file_url(unc).expect("encode unc");
        assert_eq!(
            url,
            "file://nas-box/Urlaub%202026/Drohne%20%C3%B6%C3%BC%C3%A4.mp4"
        );
        let decoded = file_url_to_path(&url).expect("decode unc");
        assert_eq!(decoded, PathBuf::from(unc));

        let extended = Path::new(r"\\?\C:\Videos\clip 1.mp4");
        assert_eq!(
            path_to_file_url(extended).expect("encode extended"),
            "file:///C:/Videos/clip%201.mp4"
        );

        let extended_unc = Path::new(r"\\?\UNC\nas-box\share\clip.mp4");
        assert_eq!(
            path_to_file_url(extended_unc).expect("encode extended unc"),
            "file://nas-box/share/clip.mp4"
        );
    }

    #[test]
    fn posix_path_round_trip() {
        let path = Path::new("/Users/max/Filme/Straße & Meer #2.mov");
        let url = path_to_file_url(path).expect("encode posix");
        assert_eq!(
            url,
            "file:///Users/max/Filme/Stra%C3%9Fe%20%26%20Meer%20%232.mov"
        );

        let decoded = file_url_to_path(&url).expect("decode posix");
        assert_eq!(decoded, PathBuf::from(path));
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(matches!(
            path_to_file_url(Path::new("")),
            Err(MediaError::InvalidUrl(_))
        ));
        assert!(matches!(
            path_to_file_url(Path::new("relative/clip.mp4")),
            Err(MediaError::InvalidUrl(_))
        ));
        assert!(matches!(
            file_url_to_path("https://example.com/clip.mp4"),
            Err(MediaError::InvalidUrl(_))
        ));
        assert!(matches!(
            file_url_to_path("file:///C:/bad%ZZ.mp4"),
            Err(MediaError::InvalidUrl(_))
        ));
        assert!(matches!(
            file_url_to_path("file:///C:/truncated%2"),
            Err(MediaError::InvalidUrl(_))
        ));
    }
}
