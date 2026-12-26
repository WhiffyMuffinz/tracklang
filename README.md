# tracklang

Detects the spoken language of each audio track in a media file.

## Usage

`cargo run --release -p tracklang -- -m /path/to/model.gguf -f json input.mkv`

The model must be a multilingual ggml file, not a `*.en` model. `TRACKLANG_MODEL`
can supply it instead of `-m`. To select tracks, use `--track a:0`, `s:1`, or
`name:TEXT`. Run with `--help` for all options.

Inference runs on a single GPU by default. `--gpu-devices 0,1` loads a separate
model copy onto each listed Vulkan device and spreads the concurrent inference
states across them, so peak video memory per card drops. `--gpu-device N` is a
legacy alias for one device. Device ids ggml cannot enumerate, such as on a
machine whose only Vulkan driver is software (lavapipe, llvmpipe), are dropped
with a warning; if no requested device is usable, inference runs on CPU.

## Sampling and silence handling

Chunks are planned across the middle of each track: `--skip-edge-percent`
(default 20, max 45) skips that percent of the duration at each end so
intros and credits get less vote weight. v0.1.0 sampled the full duration;
the edge skip is now the default, so offsets differ from older runs.
`--chunk-seconds` (default 30, range
5..60) sets the chunk length. Before inference, each chunk's mean volume is
measured; chunks below `--silence-db` (default -55 dB, range -200..0) are
skipped and excluded from the vote. Pass -200 to skip only digital silence.

The JSON report carries the per-chunk `volume_db`, whether a chunk was
skipped, and per-track `chunks_skipped` counts.

Volume is mean RMS in dB of the mono downmix, `10 * log10(mean(sample^2))`
with samples in [-1, 1]. The downmix weights per channel count are pinned to
the coefficients the ffmpeg CLI applies for `-ac 1` (measured with
constant-channel probes against ffmpeg 8.1, stored in `core/src/downmix.rs`),
so a chunk's `volume_db` equals what `ffmpeg -af volumedetect` reports for
the same window, on standard layouts (mono, stereo, quad, 5.0, 5.1, 7.1).
Other channel counts use a flat average.


## Build requirements

- Rust 1.88 or newer (the workspace uses edition 2024; `rust-version` is set
  in the workspace manifest and CI builds the minimum version).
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
