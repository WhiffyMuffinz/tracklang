//! Orchestration tests for the decode/inference pipeline with injected fakes.
//!
//! No FFmpeg, no Whisper model: [`run_with`] takes an [`AudioDecoder`] and a
//! [`DetectorFactory`], and these fakes record exactly which chunks reached
//! inference and in what shape results come back.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow};
use tracklang::pipeline::{AudioDecoder, ChunkDetector, DetectorFactory, Sampling, run_with};
use tracklang_core::output::TrackResult;
use tracklang_core::sample::SAMPLE_RATE;
use tracklang_core::track::TrackMeta;

/// Sine at a fixed amplitude and frequency.
fn sine(samples: usize, amplitude: f32, freq_hz: f64) -> Vec<f32> {
    let step = 2.0 * std::f64::consts::PI * freq_hz / SAMPLE_RATE as f64;
    (0..samples)
        .map(|i| (f64::from(amplitude) * (i as f64 * step).sin()) as f32)
        .collect()
}

fn meta(audio: usize, stream: usize) -> TrackMeta {
    TrackMeta {
        audio_index: audio,
        stream_index: stream,
        codec: "aac".into(),
        channels: 2,
        sample_rate: 48_000,
        ..Default::default()
    }
}

/// Decodes tracks from an in-memory battery keyed by stream index. Tracks that
/// are absent from the battery, or listed as forced failures, fail to decode.
struct FakeDecoder {
    battery: HashMap<usize, Vec<f32>>,
    fail_tracks: Mutex<Vec<usize>>,
}

impl FakeDecoder {
    fn new(battery: Vec<(usize, Vec<f32>)>) -> Self {
        Self {
            battery: battery.into_iter().collect(),
            fail_tracks: Mutex::new(Vec::new()),
        }
    }

    fn force_failure_on(&self, audio_indexes: &[usize]) {
        self.fail_tracks
            .lock()
            .unwrap()
            .extend_from_slice(audio_indexes);
    }
}

impl AudioDecoder for FakeDecoder {
    fn decode(&self, meta: &TrackMeta) -> Result<(Vec<f32>, u16, u32)> {
        if self.fail_tracks.lock().unwrap().contains(&meta.audio_index) {
            return Err(anyhow!(
                "fake decode failure for stream {}",
                meta.stream_index
            ));
        }
        match self.battery.get(&meta.stream_index) {
            Some(samples) => Ok((samples.clone(), 2, 48_000)),
            None => Err(anyhow!("no fake audio for stream {}", meta.stream_index)),
        }
    }
}

/// A fake model: every chunk it is asked to detect is recorded, shared across
/// all its workers.
#[derive(Clone)]
struct RecordingModel {
    calls: Arc<AtomicUsize>,
    per_chunk: Arc<Mutex<Vec<Recording>>>,
}

#[derive(Clone, Debug)]
struct Recording {
    samples_len: usize,
}

impl RecordingModel {
    fn new() -> Self {
        Self {
            calls: Arc::new(AtomicUsize::new(0)),
            per_chunk: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn recordings(&self) -> Vec<Recording> {
        self.per_chunk.lock().unwrap().clone()
    }
}

struct FakeDetector {
    model: RecordingModel,
}

impl ChunkDetector for FakeDetector {
    fn detect(&mut self, samples: &[f32], _threads: usize) -> Result<(String, f32)> {
        self.model.calls.fetch_add(1, Ordering::SeqCst);
        self.model.per_chunk.lock().unwrap().push(Recording {
            samples_len: samples.len(),
        });
        Ok(("en".to_string(), 0.9))
    }
}

impl DetectorFactory for RecordingModel {
    fn create(&self) -> Result<Box<dyn ChunkDetector>> {
        Ok(Box::new(FakeDetector {
            model: self.clone(),
        }))
    }
}

fn sampling() -> Sampling {
    Sampling {
        chunk_seconds: 30.0,
        skip_edge_percent: 20.0,
        silence_db: -55.0,
    }
}

const TRACK_SECONDS: usize = 300;

fn run(
    decoder: &dyn AudioDecoder,
    model: &dyn DetectorFactory,
    tracks: Vec<TrackMeta>,
) -> Vec<TrackResult> {
    run_with(decoder, model, tracks, 5, 4, 2, 1, 0.0, sampling()).expect("fake pipeline run")
}

/// One loud track: every planned chunk is analyzed and inferred, none skipped.
///
/// Chunk math: 300 s track, edge 20% -> region [60, 240], fit = floor(180/30) = 6,
/// max_chunks 5 -> 5 chunks of 30 s.
#[test]
fn loud_track_analyzes_all_chunks() {
    let audio = sine(TRACK_SECONDS * SAMPLE_RATE as usize, 0.5, 440.0);
    let decoder = FakeDecoder::new(vec![(2, audio)]);
    let model = RecordingModel::new();

    let results = run(&decoder, &model, vec![meta(0, 2)]);

    let t = &results[0];
    assert!(t.decode_error.is_none());
    assert_eq!(t.language.as_deref(), Some("en"));
    assert_eq!(t.chunks.len(), 5);
    assert_eq!(t.chunks_analyzed, 5);
    assert_eq!(t.chunks_skipped, 0);
    assert_eq!(t.chunks_failed, 0);
    assert_eq!(t.n_votes, 5);
    assert_eq!(
        model.call_count(),
        5,
        "inference sees exactly the analyzed chunks"
    );
    assert!(
        model
            .recordings()
            .iter()
            .all(|r| r.samples_len == 30 * SAMPLE_RATE as usize)
    );
}

/// Silent chunks never reach inference.
///
/// Chunk math: loud for the first 100 s, digital silence after. Chunks start at
/// 63, 99, 135, 171, 207 s (30 s wide). Chunk 0 is fully loud; chunk 1 is 99-129 s,
/// mostly silent but its 1 s of loud tail keeps the mean volume above the -55 dB
/// gate; chunks 2-4 are all zeros and must be skipped as silent.
#[test]
fn silent_chunks_never_invoke_inference() {
    let mut audio = vec![0.0f32; TRACK_SECONDS * SAMPLE_RATE as usize];
    let loud = sine(100 * SAMPLE_RATE as usize, 0.5, 440.0);
    audio[..loud.len()].copy_from_slice(&loud);

    let decoder = FakeDecoder::new(vec![(2, audio)]);
    let model = RecordingModel::new();

    let results = run(&decoder, &model, vec![meta(0, 2)]);
    let t = &results[0];

    assert_eq!(t.chunks_analyzed, 2);
    assert_eq!(t.chunks_skipped, 3);
    assert_eq!(model.call_count(), 2, "inference skipped the silent chunks");

    for c in t.chunks.iter().filter(|c| c.skipped.is_some()) {
        assert!(c.skipped.as_deref().unwrap().starts_with("silent ("));
        assert!(c.language.is_none());
        assert!(!c.counted);
    }
    for c in t
        .chunks
        .iter()
        .filter(|c| c.error.is_none() && c.skipped.is_none())
    {
        assert_eq!(c.language.as_deref(), Some("en"));
    }
}

/// A decode failure on one track must not eliminate the other tracks.
#[test]
fn decode_failure_does_not_drop_other_tracks() {
    let good_audio = sine(TRACK_SECONDS * SAMPLE_RATE as usize, 0.5, 440.0);
    // Stream 3 is deliberately absent from the battery: its decode fails.
    let decoder = FakeDecoder::new(vec![(2, good_audio)]);
    let model = RecordingModel::new();

    let results = run(&decoder, &model, vec![meta(0, 2), meta(1, 3)]);

    assert_eq!(
        results.len(),
        2,
        "both tracks must survive a decode failure"
    );
    // Stable ordering by audio index.
    assert_eq!(results[0].meta.audio_index, 0);
    assert_eq!(results[1].meta.audio_index, 1);

    let good = &results[0];
    assert!(good.decode_error.is_none());
    assert_eq!(good.chunks.len(), 5);

    let broken = &results[1];
    assert!(broken.decode_error.is_some());
    assert!(broken.chunks.is_empty());
    assert_eq!(broken.chunks_analyzed, 0);
    assert!(broken.language.is_none());
}

/// Forced decode failure via the failure list, independent of battery content.
#[test]
fn forced_decode_failure_is_reported_on_that_track_only() {
    let good_audio = sine(TRACK_SECONDS * SAMPLE_RATE as usize, 0.5, 440.0);
    let decoder = FakeDecoder::new(vec![(2, good_audio.clone()), (3, good_audio)]);
    decoder.force_failure_on(&[1]);
    let model = RecordingModel::new();

    let results = run(&decoder, &model, vec![meta(0, 2), meta(1, 3)]);

    assert_eq!(results.len(), 2);
    assert!(results[0].decode_error.is_none());
    assert!(
        results[1]
            .decode_error
            .as_deref()
            .unwrap()
            .contains("fake decode failure")
    );
}

/// Failed inference is a first-class chunk error: it does not fail the run,
/// does not enter the vote, and sibling chunks still count.
#[test]
fn inference_failure_is_first_class_not_fatal() {
    struct HalfFailingDetector {
        calls: AtomicUsize,
    }
    impl ChunkDetector for HalfFailingDetector {
        fn detect(&mut self, _samples: &[f32], _threads: usize) -> Result<(String, f32)> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n.is_multiple_of(2) {
                Err(anyhow!("fake whisper failure"))
            } else {
                Ok(("es".to_string(), 0.8))
            }
        }
    }
    struct AlwaysOneWorker;
    impl DetectorFactory for AlwaysOneWorker {
        fn create(&self) -> Result<Box<dyn ChunkDetector>> {
            // A fresh counter per worker; with one inference worker the
            // call sequence is deterministic: fail, pass, fail, pass, fail.
            Ok(Box::new(HalfFailingDetector {
                calls: AtomicUsize::new(0),
            }))
        }
    }

    let audio = sine(TRACK_SECONDS * SAMPLE_RATE as usize, 0.5, 440.0);
    let decoder = FakeDecoder::new(vec![(2, audio)]);

    let results = run_with(
        &decoder,
        &AlwaysOneWorker,
        vec![meta(0, 2)],
        5,
        2,
        1, // one inference worker: serial, so call order is submission order
        1,
        0.0,
        sampling(),
    )
    .expect("run");

    let t = &results[0];
    assert_eq!(t.chunks.len(), 5);
    assert_eq!(t.chunks_failed, 3, "calls 0, 2, 4 fail");
    assert_eq!(t.chunks_analyzed, 2);
    assert_eq!(t.language.as_deref(), Some("es"));
    assert_eq!(t.n_votes, 2);
    for c in t.chunks.iter().filter(|c| c.error.is_some()) {
        assert_eq!(c.error.as_deref(), Some("fake whisper failure"));
        assert!(c.language.is_none());
        assert!(!c.counted);
    }
}

/// Worker initialization failure becomes chunk errors rather than a panic.
#[test]
fn worker_init_failure_becomes_chunk_errors() {
    struct ExplodingFactory;
    impl DetectorFactory for ExplodingFactory {
        fn create(&self) -> Result<Box<dyn ChunkDetector>> {
            Err(anyhow!("vulkan device unavailable"))
        }
    }

    let audio = sine(TRACK_SECONDS * SAMPLE_RATE as usize, 0.5, 440.0);
    let decoder = FakeDecoder::new(vec![(2, audio)]);

    let results = run_with(
        &decoder,
        &ExplodingFactory,
        vec![meta(0, 2)],
        5,
        2,
        2,
        1,
        0.0,
        sampling(),
    )
    .expect("run");

    let t = &results[0];
    assert_eq!(t.chunks.len(), 5);
    assert_eq!(t.chunks_failed, 5);
    assert_eq!(t.chunks_analyzed, 0);
    assert!(t.language.is_none());
    assert_eq!(t.n_votes, 0);
    for c in &t.chunks {
        assert!(
            c.error
                .as_deref()
                .unwrap()
                .contains("inference worker init failed"),
            "error should name the init failure: {:?}",
            c.error
        );
    }
}

/// Results stay ordered regardless of which worker finished which chunk first:
/// the fake varies its sleep per completion slot, so later chunks often finish
/// first; the assembled chunk list must still be in index order.
#[test]
fn chunk_results_are_ordered_regardless_of_completion_order() {
    struct JitteredDetector {
        slots: Arc<AtomicUsize>,
    }
    impl ChunkDetector for JitteredDetector {
        fn detect(&mut self, _samples: &[f32], _threads: usize) -> Result<(String, f32)> {
            let n = self.slots.fetch_add(1, Ordering::SeqCst);
            // Later slots wait longer, so completion order diverges from
            // submission order under parallel workers.
            std::thread::sleep(std::time::Duration::from_millis(25 * (n as u64 % 4)));
            Ok(("fr".to_string(), 0.7))
        }
    }
    struct JitterFactory {
        slots: Arc<AtomicUsize>,
    }
    impl DetectorFactory for JitterFactory {
        fn create(&self) -> Result<Box<dyn ChunkDetector>> {
            Ok(Box::new(JitteredDetector {
                slots: self.slots.clone(),
            }))
        }
    }

    let audio = sine(TRACK_SECONDS * SAMPLE_RATE as usize, 0.5, 440.0);
    let decoder = FakeDecoder::new(vec![(2, audio)]);
    let factory = JitterFactory {
        slots: Arc::new(AtomicUsize::new(0)),
    };

    // Repeats: an ordering regression would surface as an out-of-order or
    // duplicate-index chunk list under at least one schedule.
    for _ in 0..10 {
        let results = run_with(
            &decoder,
            &factory,
            vec![meta(0, 2)],
            5,
            1,
            4,
            1,
            0.0,
            sampling(),
        )
        .expect("run");
        let t = &results[0];
        assert_eq!(t.chunks.len(), 5);
        for (i, c) in t.chunks.iter().enumerate() {
            assert_eq!(c.index, i, "chunks must be sorted by index");
        }
        for w in t.chunks.windows(2) {
            assert!(w[0].start_seconds < w[1].start_seconds);
        }
    }
}

/// Different inference worker and job counts must not change the final result.
#[test]
fn worker_count_does_not_change_results() {
    let tracks = vec![meta(0, 2), meta(1, 3)];
    let decoder = FakeDecoder::new(vec![
        (2, sine(TRACK_SECONDS * SAMPLE_RATE as usize, 0.5, 440.0)),
        (3, sine(90 * SAMPLE_RATE as usize, 0.5, 220.0)),
    ]);

    let reference = run_with(
        &decoder,
        &RecordingModel::new(),
        tracks.clone(),
        5,
        4,
        2,
        1,
        0.0,
        sampling(),
    )
    .expect("reference run");

    // More inference workers than tasks, and the degenerate single worker.
    for jobs_inference in [1usize, 2, 8, 32] {
        let got = run_with(
            &decoder,
            &RecordingModel::new(),
            tracks.clone(),
            5,
            4,
            jobs_inference,
            1,
            0.0,
            sampling(),
        )
        .expect("run");
        assert_eq!(
            got, reference,
            "jobs_inference={jobs_inference} changed results"
        );
    }
    // Likewise for decode worker counts.
    for jobs in [1usize, 2, 8] {
        let got = run_with(
            &decoder,
            &RecordingModel::new(),
            tracks.clone(),
            5,
            jobs,
            2,
            1,
            0.0,
            sampling(),
        )
        .expect("run");
        assert_eq!(got, reference, "jobs={jobs} changed results");
    }
}

/// The pipeline's vote must match what core::vote computes on the same
/// observations.
#[test]
fn pipeline_vote_matches_core_vote() {
    struct LangDetector;
    impl ChunkDetector for LangDetector {
        fn detect(&mut self, _samples: &[f32], _threads: usize) -> Result<(String, f32)> {
            Ok(("fr".to_string(), 0.6))
        }
    }
    struct LangFactory;
    impl DetectorFactory for LangFactory {
        fn create(&self) -> Result<Box<dyn ChunkDetector>> {
            Ok(Box::new(LangDetector))
        }
    }

    let audio = sine(TRACK_SECONDS * SAMPLE_RATE as usize, 0.5, 440.0);
    let decoder = FakeDecoder::new(vec![(2, audio)]);

    let results = run(&decoder, &LangFactory, vec![meta(0, 2)]);
    let t = &results[0];

    let observations: Vec<tracklang_core::vote::ChunkObservation> = t
        .chunks
        .iter()
        .filter(|c| c.counted)
        .filter_map(|c| {
            Some(tracklang_core::vote::ChunkObservation {
                language: c.language.clone()?,
                confidence: c.confidence?,
            })
        })
        .collect();
    let expected = tracklang_core::vote::vote(&observations, 0.0);

    assert_eq!(t.language, expected.language);
    assert_eq!(t.n_votes, expected.n_votes);
    assert_eq!(t.scores, expected.scores);
    assert_eq!(t.track_confidence, expected.track_confidence);
    assert_eq!(observations.len(), 5);
    assert_eq!(t.language.as_deref(), Some("fr"));
}

/// min_confidence filters votes in the pipeline the same way core::vote does.
#[test]
fn min_confidence_filters_votes_in_pipeline() {
    struct LowConfidenceDetector;
    impl ChunkDetector for LowConfidenceDetector {
        fn detect(&mut self, _samples: &[f32], _threads: usize) -> Result<(String, f32)> {
            Ok(("de".to_string(), 0.3))
        }
    }
    struct LowFactory;
    impl DetectorFactory for LowFactory {
        fn create(&self) -> Result<Box<dyn ChunkDetector>> {
            Ok(Box::new(LowConfidenceDetector))
        }
    }

    let audio = sine(TRACK_SECONDS * SAMPLE_RATE as usize, 0.5, 440.0);
    let decoder = FakeDecoder::new(vec![(2, audio)]);

    let results = run_with(
        &decoder,
        &LowFactory,
        vec![meta(0, 2)],
        5,
        1,
        1,
        1,
        0.5,
        sampling(),
    )
    .expect("run");

    let t = &results[0];
    assert!(
        t.chunks.iter().all(|c| !c.counted),
        "0.3 < 0.5 must not count"
    );
    assert_eq!(t.n_votes, 0);
    assert!(t.language.is_none());
}

/// Decoded metadata (duration, channels, sample rate) is filled from the
/// decoder's return values.
#[test]
fn decoded_metadata_is_filled_in() {
    let audio = sine(TRACK_SECONDS * SAMPLE_RATE as usize, 0.5, 440.0);
    let decoder = FakeDecoder::new(vec![(2, audio)]);
    let model = RecordingModel::new();

    let results = run(&decoder, &model, vec![meta(0, 2)]);
    let t = &results[0];

    let dur = t.duration_seconds.expect("duration filled");
    assert!((dur - TRACK_SECONDS as f64).abs() < 1e-6);
    assert_eq!(t.meta.channels, 2);
    assert_eq!(t.meta.sample_rate, 48_000);
}
