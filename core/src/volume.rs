//! Mean volume in dB for a mono f32 slice, matching ffmpeg `volumedetect`.
//!
//! ffmpeg's volumedetect builds a histogram of s16 samples and reports
//! `mean_volume = 10 * log10(mean(x^2) / 32768^2)` (see `libavfilter/af_volumedetect.c`,
//! `logdb`/`print_stats`). On floats normalized to [-1, 1] that is simply
//! `10 * log10(mean(f^2))`. All-zero input maps to -inf, like volumedetect's
//! `-inf` line for digital silence.

/// Mean volume in dB over a mono slice of samples in [-1, 1].
///
/// Empty or all-zero slices are silent (`-inf`). NaN samples propagate to NaN.
pub fn mean_volume_db(samples: &[f32]) -> f64 {
    let n = samples.len();
    if n == 0 {
        return f64::NEG_INFINITY;
    }
    let mut mean_sq = 0.0f64;
    for &s in samples {
        let f = f64::from(s);
        mean_sq += f * f;
    }
    mean_sq /= n as f64;
    // All-zero input: log10(0) is -inf; NaN input propagates through log10.
    10.0 * mean_sq.log10()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::f64::consts::PI;

    fn sine(amplitude: f32, rate: u32, seconds: usize) -> Vec<f32> {
        let n = rate as usize * seconds;
        let step = 2.0 * PI * 1000.0 / rate as f64;
        (0..n)
            .map(|i| amplitude * (((i as f64 * step).sin()) as f32))
            .collect()
    }

    #[test]
    fn empty_is_silent() {
        assert_eq!(mean_volume_db(&[]), f64::NEG_INFINITY);
    }

    #[test]
    fn zeros_are_silent() {
        assert_eq!(mean_volume_db(&vec![0.0f32; 16000]), f64::NEG_INFINITY);
        assert_eq!(mean_volume_db(&[-0.0, 0.0, 0.0]), f64::NEG_INFINITY);
    }

    #[test]
    fn constant_level() {
        // mean(f^2) = v^2 -> 10*log10(v^2) = 20*log10(v).
        let v = vec![0.5f32; 3];
        assert!((mean_volume_db(&v) - (-6.0205999)).abs() < 1e-6);
        let v = vec![-0.25f32; 100];
        assert!((mean_volume_db(&v) - (-12.0411998)).abs() < 1e-6);
    }

    #[test]
    fn full_scale_sine_is_minus_3_db() {
        // RMS of a full-scale sine is 1/sqrt(2) -> 20*log10(0.7071) = -3.01 dB.
        let s = sine(1.0, 16000, 4);
        assert!((mean_volume_db(&s) - (-3.0102999)).abs() < 1e-2);
    }

    #[test]
    fn half_amplitude_sine_is_minus_9_db() {
        let s = sine(0.5, 16000, 4);
        assert!((mean_volume_db(&s) - (-9.0308998)).abs() < 1e-2);
    }

    #[test]
    fn nan_propagates() {
        assert!(mean_volume_db(&[0.5, f32::NAN, 0.5]).is_nan());
    }

    #[test]
    fn quieter_signal_is_lower_db() {
        let loud = sine(1.0, 16000, 2);
        let quiet = sine(0.01, 16000, 2);
        assert!(mean_volume_db(&loud) > mean_volume_db(&quiet));
    }

    proptest! {
        #[test]
        fn scale_shifts_by_20log10(
            samples in proptest::collection::vec(-1.0f32..1.0f32, 1..512),
            a in 0.001f64..1000.0f64,
        ) {
            // Skip inputs containing values whose float32 rounding under the
            // scale changes the result by more than the tolerance.
            let scaled: Vec<f32> = samples.iter().map(|s| (*s as f64 * a) as f32).collect();
            let base = mean_volume_db(&samples);
            let got = mean_volume_db(&scaled);
            if base.is_finite() {
                prop_assert!((got - (base + 20.0 * a.log10())).abs() < 1e-2,
                    "base={base} got={got} a={a}");
            }
        }

        #[test]
        fn bounded_by_unit_samples(samples in proptest::collection::vec(-1.0f32..1.0f32, 0..256)) {
            let v = mean_volume_db(&samples);
            if v.is_finite() {
                prop_assert!(v <= 1e-9);
            }
        }

        #[test]
        fn constant_signals_exactly_20log10(v in 0.001f32..1.0f32, n in 1usize..64) {
            let s = vec![v; n];
            let want = 20.0 * f64::from(v).log10();
            prop_assert!((mean_volume_db(&s) - want).abs() < 1e-5);
        }

        #[test]
        fn determinism(samples in proptest::collection::vec(-1.0f32..1.0f32, 0..64)) {
            prop_assert_eq!(mean_volume_db(&samples), mean_volume_db(&samples));
        }
    }
}
