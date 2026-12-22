//! CLI-equivalent mono downmix weights.
//!
//! `tracklang` mixes channels itself (via an explicit swr rematrix matrix) so the
//! per-channel weights match what the ffmpeg CLI computes for `-ac 1`, which the
//! retired FileFlows script measured with `volumedetect`. The bare libswresample
//! default matrix differs from the CLI's, so the weights are pinned explicitly
//! per channel count. Measured against ffmpeg 8.1 with constant-channel probes:
//! each row sums to ~1, so coherent sums (e.g. L=R=A) come out unchanged.
//!
//! Channel order is the standard FFmpeg ordering for each count
//! (FL FR FC LFE BL BR for 5.1, FL FR FC LFE BL BR SL SR for 7.1, ...). Counts
//! without a measured table (3, 7, 10, ...) fall back to a flat average.

/// Weights for downmixing `channel_count` channels to mono.
///
/// Rows are the measured ffmpeg-CLI `-ac 1` coefficients; anything else gets a
/// flat average. Weights are finite, non-negative, and the row sums to ~1
/// (exactly 1 for the fallback), so the downmix preserves coherent sums.
pub fn downmix_weights(channel_count: usize) -> Vec<f64> {
    match channel_count {
        0 => Vec::new(),
        1 => vec![1.0],
        2 => vec![0.5, 0.5],
        // quad: FL FR BL BR
        4 => vec![0.292893, 0.292893, 0.207107, 0.207107],
        // 5.0: FL FR FC BL BR
        5 => vec![0.207107, 0.207107, 0.292893, 0.146447, 0.146447],
        // 5.1: FL FR FC LFE BL BR (LFE dropped, like the CLI)
        6 => vec![0.207107, 0.207107, 0.292893, 0.0, 0.146447, 0.146447],
        // 7.1: FL FR FC LFE BL BR SL SR
        8 => vec![
            0.160189, 0.160189, 0.226541, 0.0, 0.11327, 0.11327, 0.11327, 0.11327,
        ],
        n => vec![1.0 / n as f64; n],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn mono_is_unity() {
        assert_eq!(downmix_weights(1), vec![1.0]);
    }

    #[test]
    fn stereo_is_simple_average() {
        assert_eq!(downmix_weights(2), vec![0.5, 0.5]);
    }

    #[test]
    fn five_one_drops_lfe() {
        let w = downmix_weights(6);
        assert_eq!(w.len(), 6);
        assert_eq!(w[3], 0.0, "LFE weight must be zero");
        assert!(close(w[0], 0.207107, 1e-6));
        assert!(close(w[2], 0.292893, 1e-6), "center keeps more energy");
        assert!(w[2] > w[0], "center weighted above front pair");
    }

    #[test]
    fn every_table_row_sums_to_one() {
        // Coherent-sum preservation: this is what keeps L=R=A at unity, the
        // property the CLI volumedetect numbers relied on.
        for n in [1, 2, 4, 5, 6, 8] {
            let sum: f64 = downmix_weights(n).iter().sum();
            assert!(close(sum, 1.0, 1e-4), "{n}ch row sums to {sum}");
        }
    }

    #[test]
    fn unknown_counts_fall_back_to_average() {
        for n in [3, 7, 10, 16] {
            let w = downmix_weights(n);
            assert_eq!(w.len(), n);
            for x in &w {
                assert!(close(*x, 1.0 / n as f64, 1e-12));
            }
        }
        assert!(downmix_weights(0).is_empty());
    }

    proptest! {
        #[test]
        fn weights_are_finite_and_in_range(n in 0..=32usize) {
            let w = downmix_weights(n);
            prop_assert_eq!(w.len(), n);
            for x in w {
                prop_assert!(x.is_finite());
                prop_assert!(x >= 0.0);
                prop_assert!(x <= 1.0);
            }
        }

        #[test]
        fn weights_preserve_the_sum(n in 1..=32usize) {
            let w = downmix_weights(n);
            let sum: f64 = w.iter().sum();
            prop_assert!(close(sum, 1.0, 1e-4));
        }

        #[test]
        fn weights_are_deterministic(n in 0..=32usize) {
            prop_assert_eq!(downmix_weights(n), downmix_weights(n));
        }
    }
}
