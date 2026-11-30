//! Concurrency pipeline: parallel decode + concurrent inference on one shared model.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use rayon::prelude::*;
use tracklang_core::chunk::{Chunk, plan_chunks};
use tracklang_core::output::{ChunkResult, TrackResult};
use tracklang_core::sample::{SAMPLE_RATE, chunk_sample_range, duration_seconds};
use tracklang_core::track::TrackMeta;
use tracklang_core::vote::{ChunkObservation, vote};
use whisper_rs::WhisperContext;

use crate::detect;
use crate::media;

struct DecodedTrack {
    meta: TrackMeta,
    samples: Arc<Vec<f32>>,
    decode_error: Option<String>,
}

struct ChunkTask {
    track_slot: usize,
    chunk_index: usize,
    samples: Arc<Vec<f32>>,
    s0: usize,
    s1: usize,
    chunk: Chunk,
}

struct ChunkOutcome {
    track_slot: usize,
    chunk_index: usize,
    chunk: Chunk,
    language: Option<String>,
    confidence: Option<f32>,
    error: Option<String>,
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    input: &Path,
    tracks: Vec<TrackMeta>,
    ctx: Arc<WhisperContext>,
    max_chunks: usize,
    jobs: usize,
    jobs_inference: usize,
    threads: usize,
    min_confidence: f32,
) -> Result<Vec<TrackResult>> {
    // ---- Phase 1: parallel decode (-j caps concurrent decoder threads) ----
    let decode_pool = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
    let mut decoded: Vec<DecodedTrack> = decode_pool.install(|| {
        tracks
            .par_iter()
            .map(|meta| {
                let mut meta = meta.clone();
                match media::decode_track(input, &meta) {
                    Ok((samples, channels, sample_rate)) => {
                        meta.duration_seconds = Some(duration_seconds(samples.len(), SAMPLE_RATE));
                        meta.channels = channels;
                        meta.sample_rate = sample_rate;
                        DecodedTrack {
                            meta,
                            samples: Arc::new(samples),
                            decode_error: None,
                        }
                    }
                    Err(e) => {
                        eprintln!("warning: track a:{} decode failed: {e}", meta.audio_index);
                        DecodedTrack {
                            meta,
                            samples: Arc::new(Vec::new()),
                            decode_error: Some(e.to_string()),
                        }
                    }
                }
            })
            .collect()
    });

    // stable order; every track kept
    decoded.sort_by_key(|d| d.meta.audio_index);
    let n_tracks = decoded.len();

    // ---- Phase 2: plan chunks (exact duration from decoded samples) ----
    let mut tasks: Vec<ChunkTask> = Vec::new();
    for (slot, dt) in decoded.iter().enumerate() {
        let total = dt.samples.len();
        let dur = duration_seconds(total, SAMPLE_RATE);
        let chunks = plan_chunks(dur, max_chunks);
        for (chunk_index, chunk) in chunks.into_iter().enumerate() {
            let (s0, s1) = chunk_sample_range(chunk, total, SAMPLE_RATE);
            if s1 <= s0 {
                continue;
            }
            tasks.push(ChunkTask {
                track_slot: slot,
                chunk_index,
                samples: Arc::clone(&dt.samples),
                s0,
                s1,
                chunk,
            });
        }
    }

    // ---- Phase 3: concurrent inference on ONE shared model ----
    let infer_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs_inference)
        .build()?;
    let mut outcomes: Vec<ChunkOutcome> = infer_pool.install(|| {
        tasks
            .par_iter()
            .map_init(
                || detect::new_state(&ctx).expect("create whisper state from shared context"),
                |state, task| {
                    let samples = &task.samples[task.s0..task.s1];
                    match detect::detect_language(state, samples, threads) {
                        Ok((language, confidence)) => ChunkOutcome {
                            track_slot: task.track_slot,
                            chunk_index: task.chunk_index,
                            chunk: task.chunk,
                            language: Some(language),
                            confidence: Some(confidence),
                            error: None,
                        },
                        Err(e) => ChunkOutcome {
                            track_slot: task.track_slot,
                            chunk_index: task.chunk_index,
                            chunk: task.chunk,
                            language: None,
                            confidence: None,
                            error: Some(e.to_string()),
                        },
                    }
                },
            )
            .collect()
    });

    // deterministic ordering regardless of completion order
    outcomes.sort_by_key(|o| (o.track_slot, o.chunk_index));

    // ---- Phase 4: assemble per-track results + confidence-weighted vote ----
    let mut results: Vec<TrackResult> = Vec::with_capacity(n_tracks);

    for (slot, dt) in decoded.iter().enumerate() {
        let track_outcomes: Vec<&ChunkOutcome> =
            outcomes.iter().filter(|o| o.track_slot == slot).collect();

        let chunk_results: Vec<ChunkResult> = track_outcomes
            .iter()
            .map(|o| ChunkResult {
                index: o.chunk_index,
                start_seconds: o.chunk.start_seconds,
                length_seconds: o.chunk.length_seconds,
                language: o.language.clone(),
                confidence: o.confidence,
                counted: o.error.is_none()
                    && o.confidence
                        .is_some_and(|c| c.is_finite() && c >= min_confidence),
                error: o.error.clone(),
            })
            .collect();

        let observations: Vec<ChunkObservation> = track_outcomes
            .iter()
            .filter(|o| o.error.is_none())
            .filter_map(|o| match (o.language.clone(), o.confidence) {
                (Some(language), Some(confidence)) => Some(ChunkObservation {
                    language,
                    confidence,
                }),
                _ => None,
            })
            .collect();

        let tv = vote(&observations, min_confidence);
        let chunks_failed = chunk_results.iter().filter(|c| c.error.is_some()).count();
        let chunks_analyzed = chunk_results.len() - chunks_failed;

        // carry decode failure info into the track's chunks as a note via empty + null language
        let _ = &dt.decode_error;

        results.push(TrackResult {
            meta: dt.meta.clone(),
            duration_seconds: dt.meta.duration_seconds,
            chunks_analyzed,
            chunks_failed,
            language: tv.language,
            track_confidence: tv.track_confidence,
            n_votes: tv.n_votes,
            scores: tv.scores,
            chunks: chunk_results,
        });
    }

    Ok(results)
}
