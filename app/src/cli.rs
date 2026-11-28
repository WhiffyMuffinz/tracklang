//! Command-line interface.

use std::path::PathBuf;

use clap::{Parser, ValueEnum};

/// tracklang: confidence-weighted per-track spoken-language detection.
///
/// Self-contained: no external ffmpeg/ffprobe. Decoding is in-process via ffmpeg-the-third.
#[derive(Parser, Debug, Clone)]
#[command(name = "tracklang", version, about, long_about = None)]
pub struct Cli {
    /// Media file (any FFmpeg-readable audio or video). Audio tracks are all processed.
    pub input: PathBuf,

    /// Whisper model, ggml .bin. MUST be a multilingual model (not `*.en`).
    #[arg(short = 'm', long = "model", env = "TRACKLANG_MODEL")]
    pub model: PathBuf,

    /// Max chunks per track. `c` is a max; if a track is too short, as many 30 s chunks as fit.
    #[arg(short = 'c', long = "max-chunks", default_value_t = 5, value_parser = clap::value_parser!(u64).range(1..))]
    pub max_chunks: u64,

    /// Concurrent decoder threads. Caps the decode pool size; per-decoder thread_count is forced to 1.
    #[arg(short = 'j', long = "jobs", default_value_t = num_cpus(), value_parser = clap::value_parser!(u64).range(1..))]
    pub jobs: u64,

    /// Concurrent inference workers sharing the single loaded model. Default: jobs (1 when Vulkan).
    #[arg(long = "jobs-inference", value_parser = clap::value_parser!(u64).range(1..))]
    pub jobs_inference: Option<u64>,

    /// whisper `n_threads` per `lang_detect` call. Keep 1 when inference is concurrent or on Vulkan.
    #[arg(long = "threads", default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
    pub threads: u64,

    /// Output format.
    #[arg(short = 'f', long = "format", value_enum, default_value_t = Format::Human)]
    pub format: Format,

    /// Repeatable. `a:N` (audio index) | `s:N` (stream index) | `name:TEXT`. Default: all tracks.
    #[arg(long = "track")]
    pub track: Vec<String>,

    /// Drop chunks whose top probability is below this before voting. [0,1]
    #[arg(long = "min-confidence", default_value_t = 0.0)]
    pub min_confidence: f32,

    /// Decode full tracks once to count samples exactly before chunk planning.
    #[arg(long = "exact-duration")]
    pub exact_duration: bool,

    /// Force CPU. Default uses Vulkan GPU when built with `--features vulkan`.
    #[arg(long = "no-gpu")]
    pub no_gpu: bool,

    /// Vulkan device id.
    #[arg(long = "gpu-device", default_value_t = 0)]
    pub gpu_device: i32,

    /// Enable flash attention (not combined with DTW; off by default).
    #[arg(long = "flash-attn")]
    pub flash_attn: bool,

    /// Pretty-print JSON (no effect on human format).
    #[arg(long = "pretty", default_value_t = true)]
    pub pretty: bool,

    /// Suppress progress on stderr.
    #[arg(short = 'q', long = "quiet")]
    pub quiet: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum Format {
    Human,
    Json,
}

fn num_cpus() -> u64 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1)
}

/// Parse `--track` selections into core selectors. Unknown -> dropped later by core::select_tracks.
pub fn parse_track_selectors(raw: &[String]) -> Vec<tracklang_core::track::TrackSelector> {
    use tracklang_core::track::TrackSelector;
    if raw.is_empty() {
        return vec![TrackSelector::All];
    }
    raw.iter()
        .filter_map(|s| {
            let s = s.trim();
            if s.eq_ignore_ascii_case("all") {
                return Some(TrackSelector::All);
            }
            if let Some(rest) = s.strip_prefix("a:").or_else(|| s.strip_prefix("audio:")) {
                return rest.parse::<usize>().ok().map(TrackSelector::Audio);
            }
            if let Some(rest) = s.strip_prefix("s:").or_else(|| s.strip_prefix("stream:")) {
                return rest.parse::<usize>().ok().map(TrackSelector::Stream);
            }
            if let Some(rest) = s.strip_prefix("name:") {
                return Some(TrackSelector::Named(rest.to_string()));
            }
            // bare integer => audio index
            s.parse::<usize>().ok().map(TrackSelector::Audio)
        })
        .collect()
}
