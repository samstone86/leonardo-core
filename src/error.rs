//! Error types for the `leonardo-core` media crate.

use std::path::{Path, PathBuf};

/// Convenient result alias using [`MediaError`].
pub type Result<T> = std::result::Result<T, MediaError>;

/// Media processing, persistence, and FCPXML errors produced by `leonardo-core`.
#[derive(Debug, thiserror::Error)]
pub enum MediaError {
    /// Filesystem I/O failure associated with a specific path.
    #[error("I/O error at '{}': {source}", path.display())]
    Io {
        /// Path that caused the I/O failure.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// JSON serialization or deserialization failure.
    #[error("JSON serialization error ({context}): {source}")]
    Serialization {
        /// Human-readable context describing what was being serialized or parsed.
        context: String,
        /// Underlying `serde_json` error.
        #[source]
        source: serde_json::Error,
    },

    /// Generic invalid input parameter.
    #[error("Invalid input: {0}")]
    InvalidInput(String),

    /// Required external CLI binary (`ffmpeg`, `ffprobe`, `whisper-cli`) is not configured.
    #[error("Missing required tool: {0}")]
    MissingTool(String),

    /// Failed to parse an FCPXML document.
    #[error("FCPXML parse error: {0}")]
    FcpxmlParse(String),

    /// Failed to export an FCPXML document.
    #[error("FCPXML export error: {0}")]
    FcpxmlExport(String),

    /// Invalid rational time value or string representation.
    #[error("Invalid time: {0}")]
    InvalidTime(String),

    /// Invalid `file://` URL or filesystem path for URL conversion.
    #[error("Invalid URL: {0}")]
    InvalidUrl(String),

    /// Failed to probe media metadata via `ffprobe`.
    #[error("Failed to probe media '{}': {reason}", path.display())]
    ProbeFailed {
        /// Media file path that failed probing.
        path: PathBuf,
        /// Human-readable failure reason.
        reason: String,
    },

    /// Failed to generate thumbnails via `ffmpeg`.
    #[error("Failed to generate thumbnails for '{}': {reason}", path.display())]
    ThumbnailFailed {
        /// Media file path that failed thumbnail generation.
        path: PathBuf,
        /// Human-readable failure reason.
        reason: String,
    },

    /// Failed to generate a preview proxy via `ffmpeg`.
    #[error("Failed to generate proxy for '{}': {reason}", path.display())]
    ProxyFailed {
        /// Media file path that failed proxy generation.
        path: PathBuf,
        /// Human-readable failure reason.
        reason: String,
    },

    /// Failed to transcribe media via `whisper-cli`.
    #[error("Whisper transcription failed for '{}': {reason}", path.display())]
    WhisperFailed {
        /// Media file path that failed transcription.
        path: PathBuf,
        /// Human-readable failure reason.
        reason: String,
    },

    /// Failed to render output media via `ffmpeg`.
    #[error("Render failed: {0}")]
    RenderFailed(String),

    /// Operation was cooperatively cancelled by the caller.
    #[error("Operation cancelled")]
    Cancelled,
}

impl MediaError {
    /// Constructs a [`MediaError::Io`] from a path and `std::io::Error`.
    pub fn io(path: impl AsRef<Path>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.as_ref().to_path_buf(),
            source,
        }
    }

    /// Constructs a [`MediaError::Serialization`] from context and `serde_json::Error`.
    pub fn serialization(context: impl Into<String>, source: serde_json::Error) -> Self {
        Self::Serialization {
            context: context.into(),
            source,
        }
    }

    /// Constructs a [`MediaError::ProbeFailed`] from a path and reason string.
    pub fn probe_failed(path: impl AsRef<Path>, reason: impl Into<String>) -> Self {
        Self::ProbeFailed {
            path: path.as_ref().to_path_buf(),
            reason: reason.into(),
        }
    }

    /// Constructs a [`MediaError::ThumbnailFailed`] from a path and reason string.
    pub fn thumbnail_failed(path: impl AsRef<Path>, reason: impl Into<String>) -> Self {
        Self::ThumbnailFailed {
            path: path.as_ref().to_path_buf(),
            reason: reason.into(),
        }
    }

    /// Constructs a [`MediaError::ProxyFailed`] from a path and reason string.
    pub fn proxy_failed(path: impl AsRef<Path>, reason: impl Into<String>) -> Self {
        Self::ProxyFailed {
            path: path.as_ref().to_path_buf(),
            reason: reason.into(),
        }
    }

    /// Constructs a [`MediaError::WhisperFailed`] from a path and reason string.
    pub fn whisper_failed(path: impl AsRef<Path>, reason: impl Into<String>) -> Self {
        Self::WhisperFailed {
            path: path.as_ref().to_path_buf(),
            reason: reason.into(),
        }
    }
}
