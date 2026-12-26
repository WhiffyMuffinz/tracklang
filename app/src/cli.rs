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

    /// Max chunks per track, evenly spaced across the planned region. `c` is a max; if a
    /// track is too short, as many chunks as fit (and the chunks fill the region).
    #[arg(short = 'c', long = "max-chunks", default_value_t = 5, value_parser = clap::value_parser!(u64).range(1..))]
    pub max_chunks: u64,

    /// Length of each detection chunk in seconds. Whisper reads ~30 s anyway.
    #[arg(long = "chunk-seconds", default_value_t = 30.0, value_parser = parse_chunk_seconds)]
    pub chunk_seconds: f64,

    /// Percent of the track duration skipped at each end when planning chunks,
    /// to avoid intros/credits. Parity with whisper-langdet.js.
    #[arg(long = "skip-edge-percent", default_value_t = 20.0, value_parser = parse_skip_edge_percent)]
    pub skip_edge_percent: f64,

    /// Chunks whose mean volume (dB, volumedetect-equivalent RMS) is below this
    /// are skipped as silent before voting. Pass -200 to skip only digital
    /// silence. Negative values may be passed as `--silence-db -55` as well as
    /// `--silence-db=-55`.
    #[arg(
        long = "silence-db",
        default_value_t = -55.0,
        value_parser = parse_silence_db,
        allow_negative_numbers = true
    )]
    pub silence_db: f64,

    /// Concurrent decoder threads. Caps the decode pool size; per-decoder thread_count is forced to 1.
    #[arg(short = 'j', long = "jobs", default_value_t = num_cpus(), value_parser = clap::value_parser!(u64).range(1..))]
    pub jobs: u64,

    /// Concurrent inference workers sharing the single loaded model. Default: jobs.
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

    /// Force CPU. Default uses Vulkan GPU when built with `--features vulkan`.
    #[arg(long = "no-gpu")]
    pub no_gpu: bool,

    /// Vulkan device ids to use, comma-separated (e.g. `0,1`). One model copy is
    /// loaded per device and inference work-steals across all of them, so peak
    /// video memory per card drops as devices are added. Ids ggml cannot
    /// enumerate are dropped with a warning. Default: device `0`.
    #[arg(long = "gpu-devices", value_delimiter = ',')]
    pub gpu_devices: Vec<i32>,

    /// Legacy single-device form of `--gpu-devices`, kept as a transparent alias.
    /// `--gpu-device N` is equivalent to `--gpu-devices N`.
    #[arg(long = "gpu-device")]
    pub gpu_device: Option<i32>,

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

/// Error type for clap value-parser functions (must implement `std::error::Error`).
#[derive(Debug)]
struct RangeError(String);

impl std::fmt::Display for RangeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for RangeError {}

fn range_check(s: &str, min: f64, max: f64, name: &str) -> Result<f64, RangeError> {
    let v: f64 = s
        .parse()
        .map_err(|_| RangeError(format!("'{s}' is not a number")))?;
    if !(min..=max).contains(&v) {
        return Err(RangeError(format!("{name}: {v} is outside {min}..={max}")));
    }
    Ok(v)
}

fn parse_chunk_seconds(s: &str) -> Result<f64, RangeError> {
    range_check(s, 5.0, 60.0, "--chunk-seconds")
}

fn parse_skip_edge_percent(s: &str) -> Result<f64, RangeError> {
    range_check(s, 0.0, 45.0, "--skip-edge-percent")
}

fn parse_silence_db(s: &str) -> Result<f64, RangeError> {
    range_check(s, -200.0, 0.0, "--silence-db")
}

/// Parse `--track` selections into core selectors. An absent (empty) input means
/// all tracks; that is the ONLY place "nothing was passed" becomes `All`.
/// Everything else must parse or this is an error: typos like `gibberish`,
/// `a:abc`, or `name:` are rejected instead of silently selecting everything.
pub fn parse_track_selectors(
    raw: &[String],
) -> anyhow::Result<Vec<tracklang_core::track::TrackSelector>> {
    use tracklang_core::track::TrackSelector;

    if raw.is_empty() {
        return Ok(vec![TrackSelector::All]);
    }

    raw.iter().map(|s| parse_track_selector(s)).collect()
}

fn parse_track_selector(raw: &str) -> anyhow::Result<tracklang_core::track::TrackSelector> {
    use anyhow::anyhow;
    use tracklang_core::track::TrackSelector;

    let s = raw.trim();
    if s.eq_ignore_ascii_case("all") {
        return Ok(TrackSelector::All);
    }
    if let Some(rest) = s.strip_prefix("a:").or_else(|| s.strip_prefix("audio:")) {
        return Ok(TrackSelector::Audio(parse_index(rest, raw)?));
    }
    if let Some(rest) = s.strip_prefix("s:").or_else(|| s.strip_prefix("stream:")) {
        return Ok(TrackSelector::Stream(parse_index(rest, raw)?));
    }
    if let Some(rest) = s.strip_prefix("name:") {
        if rest.trim().is_empty() {
            return Err(anyhow!(
                "--track {raw:?}: 'name:' needs a name after the colon"
            ));
        }
        return Ok(TrackSelector::Named(rest.trim().to_string()));
    }
    // bare integer => audio index
    if let Ok(i) = s.parse::<usize>() {
        return Ok(TrackSelector::Audio(i));
    }
    Err(anyhow!(
        "--track {raw:?}: expected 'all', 'a:N'/'audio:N', 's:N'/'stream:N', 'name:TEXT', or a bare audio index"
    ))
}

fn parse_index(rest: &str, raw: &str) -> anyhow::Result<usize> {
    rest.trim().parse::<usize>().map_err(|_| {
        anyhow::anyhow!("--track {raw:?}: {rest:?} is not a non-negative integer index")
    })
}

/// Union of the selector results, deduplicated, in original track order.
/// An empty selector list selects nothing; omission is handled by
/// [`parse_track_selectors`], never here.
pub fn select_tracks_by_selectors(
    all: &[tracklang_core::track::TrackMeta],
    selectors: &[tracklang_core::track::TrackSelector],
) -> Vec<tracklang_core::track::TrackMeta> {
    use tracklang_core::track::select_tracks;

    if selectors.is_empty() {
        return Vec::new();
    }

    let mut chosen_indices = std::collections::BTreeSet::new();
    for sel in selectors {
        for idx in select_tracks(all, sel) {
            chosen_indices.insert(idx);
        }
    }
    // map audio_index -> track, preserve original order
    all.iter()
        .filter(|t| chosen_indices.contains(&t.audio_index))
        .cloned()
        .collect()
}

/// Concurrency resolution shared by the CLI and tests: inference workers default
/// to the decode job count, floored at 1.
pub fn resolve_jobs_inference(jobs: usize, jobs_inference: Option<u64>) -> usize {
    jobs_inference.map_or(jobs, |n| n as usize).max(1)
}

/// Resolve the effective Vulkan device ids from `--gpu-devices` and the legacy
/// `--gpu-device` alias. Precedence: an explicit `--gpu-devices` list wins; else
/// the legacy single-device flag; else the default of device `0`. Like
/// [`parse_track_selectors`], this is the only place "nothing was passed" becomes
/// a default.
pub fn resolve_gpu_devices(gpu_devices: &[i32], gpu_device: Option<i32>) -> Vec<i32> {
    if !gpu_devices.is_empty() {
        return gpu_devices.to_vec();
    }
    if let Some(device) = gpu_device {
        return vec![device];
    }
    vec![0]
}
