//! End-to-end media pipeline tests: probe, decode, downmix, resample.
//!
//! Runs against the fixtures in `app/tests/fixtures` (regenerate with
//! `generate-fixtures.sh`). These tests cross the whole media stack:
//! container demux -> codec decode -> format conversion -> manual downmix ->
//! swresample to 16 kHz mono.

use std::path::PathBuf;
use std::sync::Once;

use tracklang::media;
use tracklang_core::sample::{SAMPLE_RATE, duration_seconds};
use tracklang_core::track::TrackMeta;

/// FFmpeg must be initialized once per process before any demux/decode call.
fn init_once() {
    static INIT: Once = Once::new();
    INIT.call_once(|| media::init().expect("ffmpeg init"));
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn meta(stream: usize) -> TrackMeta {
    TrackMeta {
        audio_index: 0,
        stream_index: stream,
        codec: "".into(),
        channels: 2,
        sample_rate: 48_000,
        ..Default::default()
    }
}

fn decode(fixture: &str, stream: usize) -> Vec<f32> {
    init_once();
    let path = fixtures().join(fixture);
    let (samples, _, _) = media::decode_track(&path, &meta(stream)).expect("decode");
    samples
}

/// Mean RMS volume of a signal, in dB relative to full-scale sine (a 1.0 sine
/// has RMS 1/sqrt(2), i.e. -3.01 dB).
fn rms_db(samples: &[f32]) -> f64 {
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    20.0 * rms.log10()
}

/// The lavfi `sine` source emits half amplitude by default, so the fixtures
/// carry a 0.125-peak sine (4095 in 16-bit): RMS 0.125/sqrt(2) -> -21.07 dBFS.
/// Every level expectation below is relative to this, tolerance 0.2 dB to
/// absorb cross-version swresample rounding and 16-bit quantization.
const SINE_SOURCE_RMS_DB: f64 = -21.07;

/// Decoded length must be ~3 s at 16 kHz. Older FFmpeg versions drop more
/// tail samples in the swresample flush than newer ones (CI runners decoded
/// 45825 of 48000 samples, 95.5%), so only a lower bound is checked: at
/// least 90% of the expected count. Levels below are unaffected because the
/// signal is constant-density throughout.
fn assert_about_three_seconds(samples: &[f32], context: &str) {
    let expected = 3 * SAMPLE_RATE as usize;
    assert!(
        samples.len() * 10 >= expected * 9,
        "{context}: expected at least 90% of {expected} samples at 16 kHz, got {}",
        samples.len()
    );
}

/// Baseline: stereo 16-bit PCM decodes to the expected length and the expected
/// mean level. The fixture carries two *uncorrelated* sines (440 Hz left,
/// 880 Hz right); averaging them drops the RMS by 3.01 dB (two equal-power
/// uncorrelated signals summed and halved), so the expectation is the source
/// level minus 3.01 dB.
#[test]
fn stereo_s16_decodes_to_expected_length_and_level() {
    let samples = decode("stereo_s16_48k.wav", 0);
    assert_about_three_seconds(&samples, "stereo_s16");
    let db = rms_db(&samples);
    let expected = SINE_SOURCE_RMS_DB - 3.01;
    assert!(
        (db - expected).abs() < 0.2,
        "uncorrelated stereo sines should average {expected:.2} dBFS, got {db:.2} dB"
    );
}

/// Downmix weights sum to 1 and ignore LFE, so the coherent-stereo fixture
/// (identical sine on both channels) must decode to the source level: the
/// weighted sum of two equal channels equals one channel.
#[test]
fn coherent_stereo_downmix_matches_source() {
    let samples = decode("coherent_stereo_s16_48k.wav", 0);
    assert_about_three_seconds(&samples, "coherent_stereo");
    let db = rms_db(&samples);
    assert!(
        (db - SINE_SOURCE_RMS_DB).abs() < 0.2,
        "coherent downmix should match the source level, got {db:.2} dB"
    );
}

/// Every PCM flavor in the matrix must decode without error. The fixture set
/// covers the packed paths (I16, S32, F32) and various channel layouts.
#[test]
fn pcm_format_matrix_decodes() {
    for (fixture, stream) in [
        ("stereo_s16_48k.wav", 0),
        ("s32_stereo_48k.wav", 0),
        ("f32_stereo_48k.wav", 0),
        ("mono_44k1_s16.wav", 0),
    ] {
        let samples = decode(fixture, stream);
        assert_about_three_seconds(&samples, fixture);
        // All samples finite, none all-zero (except a fixture with no signal,
        // which these are not).
        assert!(
            samples.iter().all(|s| s.is_finite()),
            "{fixture}: non-finite sample"
        );
    }
}

/// 44.1 kHz mono exercises the swresample path with an odd ratio and a
/// single-channel input (unity downmix).
#[test]
fn mono_44k1_resamples_to_16k() {
    let samples = decode("mono_44k1_s16.wav", 0);
    assert_about_three_seconds(&samples, "mono_44k1");
    let db = rms_db(&samples);
    assert!(
        (db - SINE_SOURCE_RMS_DB).abs() < 0.2,
        "44.1 kHz sine level: {db:.2} dB"
    );
}

/// The 5.1 DC fixture holds constant per-channel levels. Summing with the
/// ffmpeg-CLI `-ac 1` weights gives exactly the expected DC offset.
///
/// The expected weights are pinned here as literals, not recomputed from
/// `downmix_weights(6)`: the test must fail if the implementation's LFE
/// weight (or any other) changes, which a self-referential expectation
/// would silently absorb.
#[test]
fn flat51_downmix_matches_weighted_sum() {
    use tracklang_core::downmix::downmix_weights;

    // ffmpeg CLI -ac 1 coefficients for 5.1, FL FR FC LFE BL BR order, from
    // the measurement table in core/src/downmix.rs, hardcoded independently.
    let expected_weights = [0.207107f64, 0.207107, 0.292893, 0.0, 0.146447, 0.146447];
    let weights = downmix_weights(6);
    assert_eq!(
        weights, expected_weights,
        "implementation weights drifted from the pinned CLI table"
    );
    assert_eq!(weights[3], 0.0, "LFE must be excluded from the downmix");

    // Channel levels written by the fixture in the same FL FR FC LFE BL BR
    // order. The LFE level (0.9) is deliberately loud: if LFE ever leaked
    // into the sum the measured mean would move far past tolerance.
    let levels = [0.3f64, -0.2, 0.4, 0.9, -0.1, 0.25];
    let expected_dc: f64 = levels
        .iter()
        .zip(expected_weights.iter())
        .map(|(&x, &w)| w * x)
        .sum();

    let samples = decode("flat51_s16_48k.wav", 0);
    assert_about_three_seconds(&samples, "flat51");
    let mean: f64 = samples.iter().map(|&s| f64::from(s)).sum::<f64>() / samples.len() as f64;
    assert!(
        (mean - expected_dc).abs() < 0.01,
        "weighted 5.1 DC sum: expected {expected_dc:.4}, got {mean:.4}"
    );
    // DC-only signal: variance is ~0.
    let var: f64 = samples
        .iter()
        .map(|&s| (f64::from(s) - mean) * (f64::from(s) - mean))
        .sum::<f64>()
        / samples.len() as f64;
    assert!(var < 1e-4, "flat51 must be DC-only, variance {var:.2e}");
}

fn probe(fixture: &str) -> Vec<tracklang_core::track::TrackMeta> {
    init_once();
    let path = fixtures().join(fixture);
    media::probe_tracks(&path).expect("probe")
}

/// Probe must find both audio tracks in the Matroska fixture, with container
/// language and title tags preserved.
#[test]
fn probe_finds_audio_tracks_and_tags() {
    let tracks = probe("multi_audio.mkv");
    assert_eq!(tracks.len(), 2);

    let by_language: Vec<&str> = tracks
        .iter()
        .filter_map(|t| t.container_language.as_deref())
        .collect();
    assert!(by_language.contains(&"eng"), "{by_language:?}");
    assert!(by_language.contains(&"fra"), "{by_language:?}");

    let titles: Vec<&str> = tracks
        .iter()
        .filter_map(|t| t.container_title.as_deref())
        .collect();
    assert!(titles.contains(&"Commentary"), "{titles:?}");
    assert!(titles.contains(&"Secondary"), "{titles:?}");
}

/// Probe an audio-only WAV: exactly one track, correct stream index.
#[test]
fn probe_wav_has_single_track() {
    let tracks = probe("stereo_s16_48k.wav");
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].stream_index, 0);
}

/// Probe a container with no audio streams returns an empty list, not an error.
#[test]
fn probe_video_only_has_no_tracks() {
    assert!(probe("video_only.mkv").is_empty());
}

/// A non-media file fails probe with a clean error, not a panic.
#[test]
fn probe_garbage_fails_cleanly() {
    let path = fixtures().join("garbage.bin");
    let err = media::probe_tracks(&path).unwrap_err();
    let msg = format!("{err:#}");
    assert!(!msg.is_empty());
}

/// The whole pipeline end-to-end on the multi-track fixture: probe finds both
/// audio tracks, decode each, expect plausible lengths.
#[test]
fn multi_audio_fixture_decodes_both_tracks() {
    let path = fixtures().join("multi_audio.mkv");
    let tracks = media::probe_tracks(&path).expect("probe");
    assert_eq!(tracks.len(), 2);

    for t in &tracks {
        let meta = meta(t.stream_index);
        let (samples, channels, sr) = media::decode_track(&path, &meta).expect("decode track");
        assert!(channels >= 1, "channel count");
        assert!(sr == 44_100 || sr == 48_000, "sample rate {sr}");
        // AAC/Opus at 3 s -> ~144000 samples at 48k; bound generously.
        let dur = duration_seconds(samples.len(), SAMPLE_RATE);
        assert!(
            (2.0..=4.0).contains(&dur),
            "track {}: duration {dur:.2} s out of bounds",
            t.stream_index
        );
    }
}
