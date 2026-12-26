//! tracklang CLI.

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Result, bail};
use clap::Parser;
use tracklang::cli;
use tracklang::cli::Cli;
use tracklang::cli::Format;
use tracklang::{detect, media, pipeline};
use tracklang_core::output::{Report, render_human, render_json};
use tracklang_core::sample::SAMPLE_RATE;

fn main() -> ExitCode {
    match real_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn real_main() -> Result<()> {
    let cli = Cli::parse();
    let input = PathBuf::from(&cli.input);

    media::init()?;

    let all_tracks = media::probe_tracks(&input)?;
    if all_tracks.is_empty() {
        bail!("no audio tracks found in {}", input.display());
    }

    let selectors = cli::parse_track_selectors(&cli.track)?;
    let selected = cli::select_tracks_by_selectors(&all_tracks, &selectors);
    if selected.is_empty() {
        bail!("no audio tracks match the requested --track selection");
    }

    let use_gpu = !cli.no_gpu;
    let model_str = cli.model.to_string_lossy().to_string();

    // Resolve --gpu-devices (and the legacy --gpu-device alias) into a device
    // list, warn if GPUs were explicitly requested but this build has no Vulkan
    // backend, and drop ids ggml cannot enumerate before loading anything
    // expensive. An empty list means no GPU is usable; inference runs on CPU.
    let devices = cli::resolve_gpu_devices(&cli.gpu_devices, cli.gpu_device);
    let gpu_explicit = !cli.gpu_devices.is_empty() || cli.gpu_device.is_some();
    if gpu_explicit && use_gpu && !cfg!(feature = "vulkan") {
        eprintln!(
            "warning: built without the `vulkan` feature; --gpu-devices {devices:?} is ignored, running on CPU"
        );
    }
    let devices = if use_gpu {
        detect::filter_gpu_devices(&devices)
    } else {
        devices
    };

    let ctxs = detect::load_models(&model_str, use_gpu, &devices, cli.flash_attn)?;
    let multilingual = ctxs[0].is_multilingual();
    if !multilingual {
        eprintln!(
            "warning: model '{}' is NOT multilingual; language detection will always answer 'en'. Use a multilingual ggml model.",
            model_str
        );
    }

    let jobs = cli.jobs as usize;
    // inference concurrency: default to the decode job count when the user doesn't set it.
    let jobs_inference = cli::resolve_jobs_inference(jobs, cli.jobs_inference);
    let threads = cli.threads as usize;

    if !cli.quiet {
        let gpus = if use_gpu && cfg!(feature = "vulkan") && !devices.is_empty() {
            format!("{devices:?}")
        } else {
            "cpu".to_string()
        };
        eprintln!(
            "tracklang: {} track(s) selected, -c {} -j {} jobs-inference {} threads {} gpus {} chunk={:.1}s sr={} edge={:.1}% silence={:.1}dB",
            selected.len(),
            cli.max_chunks,
            jobs,
            jobs_inference,
            threads,
            gpus,
            cli.chunk_seconds,
            SAMPLE_RATE,
            cli.skip_edge_percent,
            cli.silence_db
        );
    }

    let sampling = pipeline::Sampling {
        chunk_seconds: cli.chunk_seconds,
        skip_edge_percent: cli.skip_edge_percent,
        silence_db: cli.silence_db,
    };

    let tracks = pipeline::run(
        &input,
        selected,
        ctxs,
        cli.max_chunks as usize,
        jobs,
        jobs_inference,
        threads,
        cli.min_confidence,
        sampling,
    )?;

    let report = Report {
        input: input.to_string_lossy().to_string(),
        model: model_str,
        multilingual,
        sample_rate: SAMPLE_RATE,
        chunk_seconds: cli.chunk_seconds,
        max_chunks: cli.max_chunks as usize,
        jobs,
        tracks,
    };

    match cli.format {
        Format::Human => println!("{}", render_human(&report)),
        Format::Json => println!("{}", render_json(&report, cli.pretty)),
    }

    Ok(())
}
