//! Concurrency pipeline: parallel decode + concurrent inference on one shared model.
//!
//! Decoding and inference are injected through [`AudioDecoder`] and
//! [`DetectorFactory`] so the orchestration can be exercised without FFmpeg
//! or a Whisper model. [`run`] wires the real implementations; tests supply
//! fakes and call [`run_with`].

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
use rayon::prelude::*;
use tracklang_core::chunk::{Chunk, plan_chunks_region};
use tracklang_core::output::{ChunkResult, TrackResult};
use tracklang_core::sample::{SAMPLE_RATE, chunk_sample_range, duration_seconds};
use tracklang_core::track::TrackMeta;
use tracklang_core::volume::mean_volume_db;
use tracklang_core::vote::{ChunkObservation, vote};
use whisper_rs::WhisperContext;

use crate::detect;
use crate::media;

/// Chunk shape for one detection run.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    /// Length of each chunk in seconds (whisper reads ~30 s anyway).
    pub chunk_seconds: f64,
    /// Percent of the track length skipped at each end when planning chunks.
    pub skip_edge_percent: f64,
    /// Chunks with mean volume below this (dB) are skipped as silent.
    pub silence_db: f64,
}

/// One track's audio as 16 kHz mono f32, plus the source channel count and
/// sample rate (before resampling) so the caller can fill in `TrackMeta`.
pub trait AudioDecoder: Send + Sync {
    fn decode(&self, meta: &TrackMeta) -> Result<(Vec<f32>, u16, u32)>;
}

/// Per-chunk language detection on one worker; returns `(language, confidence)`.
pub trait ChunkDetector: Send {
    fn detect(&mut self, samples: &[f32], threads: usize) -> Result<(String, f32)>;
}

/// Creates one detector per inference worker from the shared model.
///
/// Returns `Result` so worker-initialization failures surface as chunk errors
/// instead of panicking the pool.
pub trait DetectorFactory: Send + Sync {
    fn create(&self) -> Result<Box<dyn ChunkDetector>>;
}

/// Decodes every track through [`media::decode_track`] against one input file.
pub struct MediaDecoder {
    input: PathBuf,
}

impl MediaDecoder {
    pub fn new(input: &Path) -> Self {
        Self {
            input: input.to_path_buf(),
        }
    }
}

impl AudioDecoder for MediaDecoder {
    fn decode(&self, meta: &TrackMeta) -> Result<(Vec<f32>, u16, u32)> {
        media::decode_track(&self.input, meta)
    }
}

/// Builds per-worker `WhisperState`s, spreading them round-robin across one
/// context per GPU. Each state is pinned to the context (and thus the device) it
/// came from; rayon's work-stealing balances chunks across the workers, so the
/// live states -- and therefore peak video memory -- divide across the devices.
pub struct WhisperDetectorFactory {
    ctxs: Vec<Arc<WhisperContext>>,
    next: AtomicUsize,
}

impl WhisperDetectorFactory {
    pub fn new(ctxs: Vec<Arc<WhisperContext>>) -> Self {
        Self {
            ctxs,
            next: AtomicUsize::new(0),
        }
    }
}

impl DetectorFactory for WhisperDetectorFactory {
    fn create(&self) -> Result<Box<dyn ChunkDetector>> {
        let idx = round_robin(self.next.fetch_add(1, Ordering::Relaxed), self.ctxs.len());
        detect::new_state(&self.ctxs[idx])
            .map(|state| Box::new(WhisperDetector(state)) as Box<dyn ChunkDetector>)
            .map_err(Into::into)
    }
}

/// Pick a context index in round-robin order from a monotonically increasing
/// counter. Pure so the rotation is unit-testable without a model. `num_contexts`
/// is always at least 1: the pipeline falls back to a single CPU context.
fn round_robin(counter: usize, num_contexts: usize) -> usize {
    counter % num_contexts
}

struct WhisperDetector(whisper_rs::WhisperState);

impl ChunkDetector for WhisperDetector {
    fn detect(&mut self, samples: &[f32], threads: usize) -> Result<(String, f32)> {
        detect::detect_language(&mut self.0, samples, threads).map_err(Into::into)
    }
}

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
    volume_db: f64,
    silence_reason: Option<String>,
}

struct ChunkOutcome {
    track_slot: usize,
    chunk_index: usize,
    chunk: Chunk,
    volume_db: f64,
    language: Option<String>,
    confidence: Option<f32>,
    skipped: Option<String>,
    error: Option<String>,
}

fn describe_volume(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.1} dB")
    } else {
        "-inf dB".to_string()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    input: &Path,
    tracks: Vec<TrackMeta>,
    ctxs: Vec<Arc<WhisperContext>>,
    max_chunks: usize,
    jobs: usize,
    jobs_inference: usize,
    threads: usize,
    min_confidence: f32,
    sampling: Sampling,
) -> Result<Vec<TrackResult>> {
    run_with(
        &MediaDecoder::new(input),
        &WhisperDetectorFactory::new(ctxs),
        tracks,
        max_chunks,
        jobs,
        jobs_inference,
        threads,
        min_confidence,
        sampling,
    )
}

/// Orchestration core, injectable for tests. [`run`] is this with the real
/// FFmpeg decoder and Whisper backend.
#[allow(clippy::too_many_arguments)]
pub fn run_with(
    decoder: &dyn AudioDecoder,
    model: &dyn DetectorFactory,
    tracks: Vec<TrackMeta>,
    max_chunks: usize,
    jobs: usize,
    jobs_inference: usize,
    threads: usize,
    min_confidence: f32,
    sampling: Sampling,
) -> Result<Vec<TrackResult>> {
    // Phase 1: parallel decode (-j caps concurrent decoder threads).
    let decode_pool = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
    let mut decoded: Vec<DecodedTrack> = decode_pool.install(|| {
        tracks
            .par_iter()
            .map(|meta| {
                let mut meta = meta.clone();
                match decoder.decode(&meta) {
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

    // Phase 2: plan chunks from the exact decoded duration; measure each chunk's
    // volume so silent stretches can be skipped before inference.
    let mut tasks: Vec<ChunkTask> = Vec::new();
    for (slot, dt) in decoded.iter().enumerate() {
        let total = dt.samples.len();
        let dur = duration_seconds(total, SAMPLE_RATE);
        let chunks = plan_chunks_region(
            dur,
            max_chunks,
            sampling.chunk_seconds,
            sampling.skip_edge_percent,
        );
        for (chunk_index, chunk) in chunks.into_iter().enumerate() {
            let (s0, s1) = chunk_sample_range(chunk, total, SAMPLE_RATE);
            if s1 <= s0 {
                continue;
            }
            let volume = mean_volume_db(&dt.samples[s0..s1]);
            let silence_reason = if volume < sampling.silence_db {
                Some(format!("silent ({})", describe_volume(volume)))
            } else {
                None
            };
            tasks.push(ChunkTask {
                track_slot: slot,
                chunk_index,
                samples: Arc::clone(&dt.samples),
                s0,
                s1,
                chunk,
                volume_db: volume,
                silence_reason,
            });
        }
    }

    // Phase 3: concurrent inference on the single shared model. Worker
    // creation is fallible: a worker whose state cannot be built reports
    // errors for the chunks it receives instead of panicking the pool.
    let infer_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs_inference)
        .build()?;
    let mut outcomes: Vec<ChunkOutcome> = infer_pool.install(|| {
        tasks
            .par_iter()
            .map_init(
                || {
                    model
                        .create()
                        .map_err(|e| format!("inference worker init failed: {e:#}"))
                },
                |state, task| {
                    if task.silence_reason.is_some() {
                        return ChunkOutcome {
                            track_slot: task.track_slot,
                            chunk_index: task.chunk_index,
                            chunk: task.chunk,
                            volume_db: task.volume_db,
                            language: None,
                            confidence: None,
                            skipped: task.silence_reason.clone(),
                            error: None,
                        };
                    }
                    let detector = match state {
                        Ok(detector) => detector,
                        Err(init_error) => {
                            return ChunkOutcome {
                                track_slot: task.track_slot,
                                chunk_index: task.chunk_index,
                                chunk: task.chunk,
                                volume_db: task.volume_db,
                                language: None,
                                confidence: None,
                                skipped: None,
                                error: Some(init_error.clone()),
                            };
                        }
                    };
                    let samples = &task.samples[task.s0..task.s1];
                    match detector.detect(samples, threads) {
                        Ok((language, confidence)) => ChunkOutcome {
                            track_slot: task.track_slot,
                            chunk_index: task.chunk_index,
                            chunk: task.chunk,
                            volume_db: task.volume_db,
                            language: Some(language),
                            confidence: Some(confidence),
                            skipped: None,
                            error: None,
                        },
                        Err(e) => ChunkOutcome {
                            track_slot: task.track_slot,
                            chunk_index: task.chunk_index,
                            chunk: task.chunk,
                            volume_db: task.volume_db,
                            language: None,
                            confidence: None,
                            skipped: None,
                            error: Some(e.to_string()),
                        },
                    }
                },
            )
            .collect()
    });

    // deterministic ordering regardless of completion order
    outcomes.sort_by_key(|o| (o.track_slot, o.chunk_index));

    // Phase 4: assemble per-track results and vote.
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
                volume_db: Some(o.volume_db),
                language: o.language.clone(),
                confidence: o.confidence,
                counted: o.error.is_none()
                    && o.skipped.is_none()
                    && o.confidence
                        .is_some_and(|c| c.is_finite() && c >= min_confidence),
                skipped: o.skipped.clone(),
                error: o.error.clone(),
            })
            .collect();

        let observations: Vec<ChunkObservation> = track_outcomes
            .iter()
            .filter(|o| o.error.is_none() && o.skipped.is_none())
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
        let chunks_skipped = chunk_results.iter().filter(|c| c.skipped.is_some()).count();
        let chunks_analyzed = chunk_results.len() - chunks_failed - chunks_skipped;

        results.push(TrackResult {
            meta: dt.meta.clone(),
            duration_seconds: dt.meta.duration_seconds,
            chunks_analyzed,
            chunks_skipped,
            chunks_failed,
            language: tv.language,
            track_confidence: tv.track_confidence,
            n_votes: tv.n_votes,
            scores: tv.scores,
            chunks: chunk_results,
            decode_error: dt.decode_error.clone(),
        });
    }

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::round_robin;

    #[test]
    fn round_robin_cycles_through_two_contexts() {
        assert_eq!(round_robin(0, 2), 0);
        assert_eq!(round_robin(1, 2), 1);
        assert_eq!(round_robin(2, 2), 0);
        assert_eq!(round_robin(3, 2), 1);
        assert_eq!(round_robin(4, 2), 0);
    }

    #[test]
    fn round_robin_single_context_is_always_zero() {
        for counter in 0..10 {
            assert_eq!(round_robin(counter, 1), 0);
        }
    }

    #[test]
    fn round_robin_three_contexts() {
        assert_eq!(round_robin(0, 3), 0);
        assert_eq!(round_robin(1, 3), 1);
        assert_eq!(round_robin(2, 3), 2);
        assert_eq!(round_robin(3, 3), 0);
        assert_eq!(round_robin(7, 3), 1);
    }

    /// Over a full sweep, every context gets an equal share; over a partial sweep
    /// the busiest context is never more than one ahead of the quietest.
    #[test]
    fn round_robin_stays_balanced() {
        for num_contexts in [1usize, 2, 3, 5] {
            for total in [0usize, 1, 7, 16] {
                let mut counts = vec![0usize; num_contexts];
                for counter in 0..total {
                    counts[round_robin(counter, num_contexts)] += 1;
                }
                let max = counts.iter().copied().max().unwrap();
                let min = counts.iter().copied().min().unwrap();
                assert!(
                    max <= min + 1,
                    "n={num_contexts} total={total}: counts {counts:?} are unbalanced"
                );
            }
        }
    }
}
