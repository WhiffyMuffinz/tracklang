//! Chunk planning. Pure, hermetic.
//!
//! Cuts a track of duration `D` into at most `c` evenly spaced chunks of length `t`.
//! `t` is `CHUNK_SECONDS` (30s) because whisper language detection only reads ~30s.
//!
//! Rule: `n = min(c, floor(D/t))` chunks spread across the whole track, chunk `k`
//! centered at `(k + 0.5) * D / n`. If `D <= t` the whole track is one chunk.

use serde::{Deserialize, Serialize};

pub const CHUNK_SECONDS: f64 = 30.0;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chunk {
    pub start_seconds: f64,
    pub length_seconds: f64,
}

/// Plan up to `max_chunks` evenly spaced chunks of `CHUNK_SECONDS`.
///
/// Chunk `k` (of `n`) is centered at `(k + 0.5) * D / n`, so the chunks are spread
/// across the whole track rather than packed at the start. `n = min(c, floor(D/t))`;
/// when `D <= t` the whole track is a single chunk.
pub fn plan_chunks(duration_seconds: f64, max_chunks: usize) -> Vec<Chunk> {
    plan_chunks_with(duration_seconds, max_chunks, CHUNK_SECONDS)
}

pub fn plan_chunks_with(
    duration_seconds: f64,
    max_chunks: usize,
    chunk_seconds: f64,
) -> Vec<Chunk> {
    let t = chunk_seconds;
    let d = duration_seconds;
    let c = max_chunks.max(1);

    // no chunks for bad duration or bad chunk length
    if !d.is_finite() || d <= 0.0 || !t.is_finite() || t <= 0.0 {
        return Vec::new();
    }

    // not enough for even one full chunk: use the whole track
    if d <= t {
        return vec![Chunk {
            start_seconds: 0.0,
            length_seconds: d,
        }];
    }

    // d > t: spread n chunks across the whole track, chunk k centered at (k + 0.5) * d / n.
    let fit = (d / t).floor().max(1.0) as usize;
    let n = c.min(fit);
    (0..n)
        .map(|k| {
            let center = (k as f64 + 0.5) * d / n as f64;
            Chunk {
                start_seconds: (center - t / 2.0).max(0.0),
                length_seconds: t,
            }
        })
        .collect()
}

/// Number of chunks `plan_chunks_with` will produce (pure; mirrors the rules).
pub fn expected_chunk_count(d: f64, c: usize, t: f64) -> usize {
    if !d.is_finite() || d <= 0.0 || !t.is_finite() || t <= 0.0 {
        return 0;
    }
    if d <= t {
        return 1;
    }
    let c = c.max(1);
    let fit = (d / t).floor().max(1.0) as usize;
    c.min(fit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    // ---- unit tests (worked table, t=30, c=5) ----
    #[test]
    fn whole_track_when_d_le_t() {
        let v = plan_chunks_with(20.0, 5, 30.0);
        assert_eq!(
            v,
            vec![Chunk {
                start_seconds: 0.0,
                length_seconds: 20.0
            }]
        );
    }

    #[test]
    fn exactly_one_chunk_when_d_eq_t() {
        let v = plan_chunks_with(30.0, 5, 30.0);
        assert_eq!(
            v,
            vec![Chunk {
                start_seconds: 0.0,
                length_seconds: 30.0
            }]
        );
    }

    #[test]
    fn centered_when_d_lt_2t() {
        let v = plan_chunks_with(15.0, 5, 30.0);
        // d=15 < 30 -> whole track (not 30, can't fit 30). So this is whole-track.
        assert_eq!(
            v,
            vec![Chunk {
                start_seconds: 0.0,
                length_seconds: 15.0
            }]
        );
        // d=59.9 (> t, < 2t): one centered 30
        let v = plan_chunks_with(59.9, 5, 30.0);
        assert_eq!(v.len(), 1);
        let s = (59.9 - 30.0) / 2.0;
        assert!((v[0].start_seconds - s).abs() < 1e-9);
        assert!((v[0].length_seconds - 30.0).abs() < 1e-9);
    }

    fn starts(v: &[Chunk]) -> Vec<f64> {
        v.iter().map(|c| c.start_seconds).collect()
    }
    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn evenly_spaced_when_fewer_than_fit() {
        // d=100, fit=3, c=5 -> n=3, step=100/3, centered at (k+0.5)*100/3
        let v = plan_chunks_with(100.0, 5, 30.0);
        let s = starts(&v);
        assert_eq!(v.len(), 3);
        assert!(approx(s[0], 100.0 / 3.0 / 2.0 - 15.0)); // 1.6667
        assert!(approx(s[1], 150.0 / 3.0 - 15.0)); // 35.0
        assert!(approx(s[2], 250.0 / 3.0 - 15.0)); // 68.3333
        assert!(v.iter().all(|c| (c.length_seconds - 30.0).abs() < 1e-9));
    }

    #[test]
    fn evenly_spaced_capped_by_c() {
        // d=300, fit=10, c=5 -> n=5, step=60, centered at (k+0.5)*60
        let v = plan_chunks_with(300.0, 5, 30.0);
        let s = starts(&v);
        assert_eq!(v.len(), 5);
        assert!(approx(s[0], 15.0));
        assert!(approx(s[1], 75.0));
        assert!(approx(s[2], 135.0));
        assert!(approx(s[3], 195.0));
        assert!(approx(s[4], 255.0));
        assert!(v.iter().all(|c| (c.length_seconds - 30.0).abs() < 1e-9));
    }

    #[test]
    fn covers_all_fit() {
        let v = plan_chunks_with(120.0, 100, 30.0); // fit=4 -> 4
        assert_eq!(v.len(), 4);
    }

    #[test]
    fn zero_and_negative() {
        assert!(plan_chunks_with(0.0, 5, 30.0).is_empty());
        assert!(plan_chunks_with(-1.0, 5, 30.0).is_empty());
        assert!(plan_chunks_with(f64::NAN, 5, 30.0).is_empty());
        assert!(plan_chunks_with(f64::INFINITY, 5, 30.0).is_empty());
    }

    #[test]
    fn bad_chunk_length() {
        assert!(plan_chunks_with(100.0, 5, 0.0).is_empty());
        assert!(plan_chunks_with(100.0, 5, -5.0).is_empty());
        assert!(plan_chunks_with(100.0, 5, f64::NAN).is_empty());
        assert!(plan_chunks_with(100.0, 5, f64::INFINITY).is_empty());
    }

    #[test]
    fn max_chunks_zero_treated_as_one() {
        let v = plan_chunks_with(100.0, 0, 30.0); // fit=3, c=max(0,1)=1 -> n=1 centered
        assert_eq!(v.len(), 1);
    }

    #[test]
    fn determinism() {
        let a = plan_chunks_with(123.456, 7, 30.0);
        let b = plan_chunks_with(123.456, 7, 30.0);
        assert_eq!(a, b);
    }

    // ---- property tests ----
    proptest! {
        #[test]
        fn properties(
            d in 0.0f64..1e6f64,
            c in 0usize..100usize,
            t in 0.5f64..200.0f64,
        ) {
            let chunks = plan_chunks_with(d, c, t);
            // count
            prop_assert_eq!(chunks.len(), expected_chunk_count(d, c, t));
            // bounds
            for ch in &chunks {
                prop_assert!(ch.start_seconds >= 0.0);
                prop_assert!(ch.length_seconds > 0.0 && ch.length_seconds <= t + 1e-9);
                prop_assert!(ch.start_seconds + ch.length_seconds <= d + 1e-9);
            }
            // sorted, non-overlapping
            for w in chunks.windows(2) {
                prop_assert!(w[0].start_seconds < w[1].start_seconds);
                prop_assert!(w[0].start_seconds + w[0].length_seconds <= w[1].start_seconds + 1e-9);
            }
            // evenly spaced for n>=2: chunk k centered at (k + 0.5) * d / n
            if chunks.len() > 1 {
                let n = chunks.len() as f64;
                for (k, ch) in chunks.iter().enumerate() {
                    let want = (k as f64 + 0.5) * d / n - t / 2.0;
                    prop_assert!((ch.start_seconds - want).abs() < 1e-9);
                }
            }
            // monotonic in c
            let more = plan_chunks_with(d, c + 5, t);
            prop_assert!(more.len() >= chunks.len());
        }

        #[test]
        fn n_one_len_rule(d in 0.0f64..1e6f64, t in 0.5f64..200.0f64) {
            let chunks = plan_chunks_with(d, 1, t);
            if !d.is_finite() || d <= 0.0 {
                prop_assert!(chunks.is_empty());
            } else if d <= t {
                prop_assert_eq!(chunks.len(), 1);
                prop_assert!((chunks[0].length_seconds - d).abs() < 1e-9);
                prop_assert!((chunks[0].start_seconds).abs() < 1e-9);
            } else {
                prop_assert_eq!(chunks.len(), 1);
                prop_assert!((chunks[0].length_seconds - t).abs() < 1e-9);
                let want = (d - t) / 2.0;
                prop_assert!((chunks[0].start_seconds - want).abs() < 1e-9);
            }
        }

    }

    #[test]
    fn default_chunk_seconds_is_30() {
        assert_eq!(CHUNK_SECONDS, 30.0);
    }
}
