//! tracklang CLI.

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Result, bail};
use clap::Parser;
use tracklang::cli::Cli;
use tracklang::cli::Format;
use tracklang::{cli, detect, media, pipeline};
use tracklang_core::output::{Report, render_human, render_json};
use tracklang_core::sample::SAMPLE_RATE;
use tracklang_core::track::{TrackSelector, select_tracks};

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

    let selectors = cli::parse_track_selectors(&cli.track);
    let selected = select_tracks_by_selectors(&all_tracks, &selectors);
    if selected.is_empty() {
        bail!("no audio tracks match the requested --track selection");
    }

    let use_gpu = !cli.no_gpu;
    let model_str = cli.model.to_string_lossy().to_string();
    let ctx = detect::load_model(&model_str, use_gpu, cli.gpu_device, cli.flash_attn)?;
    let multilingual = ctx.is_multilingual();
    if !multilingual {
        eprintln!(
            "warning: model '{}' is NOT multilingual; language detection will always answer 'en'. Use a multilingual ggml model.",
            model_str
        );
    }

    let jobs = cli.jobs as usize;
    // inference concurrency: default to the decode job count when the user doesn't set it.
    let jobs_inference = cli
        .jobs_inference
        .map(|n| n as usize)
        .unwrap_or(jobs)
        .max(1);
    let threads = cli.threads as usize;

    if !cli.quiet {
        eprintln!(
            "tracklang: {} track(s) selected, -c {} -j {} jobs-inference {} threads {} chunk={:.1}s sr={} edge={:.1}% silence={:.1}dB",
            selected.len(),
            cli.max_chunks,
            jobs,
            jobs_inference,
            threads,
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
        ctx,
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

fn select_tracks_by_selectors(
    all: &[tracklang_core::track::TrackMeta],
    selectors: &[TrackSelector],
) -> Vec<tracklang_core::track::TrackMeta> {
    if selectors.is_empty() || selectors.iter().any(|s| matches!(s, TrackSelector::All)) {
        return all.to_vec();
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
