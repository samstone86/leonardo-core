# leonardo-core

Project-neutral, strictly-LGPL Rust media foundation crate extracted from **Leonardo PreCut**.

## Features

All optional capabilities are gated behind Cargo feature flags so consumers (e.g. desktop editors, CLI video pipelines) only compile what they need:

| Feature | Default | Description |
|---|---|---|
| `probe` | yes | `ffprobe` metadata extraction (`MediaMetadata`) |
| `thumbnails` | yes | `ffmpeg` JPEG thumbnail extraction |
| `peaks` | yes | Audio waveform peak generation & caching |
| `proxies` | yes | Parallel strictly-LGPL preview proxy generation (`rayon`) |
| `whisper` | yes | Local `whisper.cpp` speech-to-text & SRT generation |
| `audio-mix` | yes | Music sequencing & speech-aware ducking plans |
| `fcpxml` | yes | FCPXML 1.9 import & export (`quick-xml`, `audio-mix`) |
| `ffmpeg-render` | no | Direct strictly-LGPL MP4 rendering (`audio-mix`) |
| `full` | no | Enables all features |

## License Policy (FFmpeg)

This crate strictly enforces **LGPL-compatible** video encoders only (`h264_nvenc`, `h264_mf`, `h264_videotoolbox`, `libopenh264`, `mpeg4`). GPL/nonfree encoders such as `libx264` and `libx265` are never used or selected.

## Usage

```toml
[dependencies]
leonardo-core = { git = "https://github.com/samstone86/leonardo-core.git", tag = "v0.1.0" }
```

Or with minimal features for a CLI pipeline:

```toml
[dependencies]
leonardo-core = { git = "https://github.com/samstone86/leonardo-core.git", tag = "v0.1.0", default-features = false, features = ["probe", "whisper", "audio-mix", "ffmpeg-render"] }
```

## License

MIT
