//! Project-neutral, strictly-LGPL Rust media processing core.
//!
//! Extracted from Leonardo PreCut for reuse across desktop video editors and CLI pipelines.
//! Optional capabilities are gated behind Cargo features (`probe`, `thumbnails`, `peaks`,
//! `proxies`, `whisper`, `audio-mix`, `fcpxml`, `ffmpeg-render`).

pub mod error;
pub mod fs_util;
pub mod models;
pub mod time;
pub mod tools;
pub mod url_codec;

#[cfg(any(feature = "proxies", feature = "ffmpeg-render"))]
pub mod encoder;

#[cfg(feature = "probe")]
pub mod probe;

#[cfg(feature = "thumbnails")]
pub mod thumbnails;

#[cfg(feature = "peaks")]
pub mod peaks;

#[cfg(feature = "proxies")]
pub mod proxies;

#[cfg(feature = "whisper")]
pub mod whisper;

#[cfg(feature = "whisper")]
pub mod whisper_setup;

#[cfg(feature = "audio-mix")]
pub mod audio_mix;

#[cfg(feature = "fcpxml")]
pub mod fcpxml;

#[cfg(feature = "ffmpeg-render")]
pub mod render;

pub use error::{MediaError, Result};
pub use tools::ToolPaths;
