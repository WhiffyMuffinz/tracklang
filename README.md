# tracklang

Detects the spoken language of each audio track in a media file.

## Usage

`cargo run --release -p tracklang -- -m /path/to/model.gguf -f json input.mkv`

The model must be a multilingual ggml file, not a `*.en` model. `TRACKLANG_MODEL`
can supply it instead of `-m`. To select tracks, use `--track a:0`, `s:1`, or
`name:TEXT`. Run with `--help` for all options.


## Build requirements

- Rust 1.85 or newer (the workspace uses edition 2024).
- A C/C++ toolchain and libclang for bindgen. whisper-rs compiles its bundled whisper.cpp
  from source.
- FFmpeg 5.1 or newer development libraries (libavcodec, libavformat, libavutil,
  libswscale, libswresample) and pkg-config. On Debian/Ubuntu: `libavcodec-dev
  libavformat-dev libavutil-dev libswscale-dev libswresample-dev pkg-config`.

Optional cargo features:

- `vulkan` enables the ggml Vulkan backend and needs a Vulkan SDK, driver, and
  `glslc`/`glslangValidator`.
- `ffmpeg-static` builds and statically links FFmpeg from source instead of using system
  libraries. It needs a C toolchain, network access (or `FFMPEG_DIR`/`FFMPEG_GIT_URL`),
  and license flags.


## Vibe coded

Most of this code was written with a coding agent and has not had a careful human review.
