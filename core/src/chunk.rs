//! Chunk planning for language detection. Whisper reads only ~30 s at a time, so
//! tracks are cut into evenly spaced `CHUNK_SECONDS` windows across the whole duration.

use serde::{Deserialize, Serialize};

pub const CHUNK_SECONDS: f64 = 30.0;

/// Largest accepted `skip_edge_percent` (parity with whisper-langdet.js).
pub const MAX_EDGE_PERCENT: f64 = 45.0;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chunk {
    pub start_seconds: f64,
    pub length_seconds: f64,
}

/// Plan up to `max_chunks` evenly spaced chunks of `CHUNK_SECONDS`, no edge skip.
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
    plan_chunks_region_with(duration_seconds, max_chunks, chunk_seconds, 0.0, 0.0)
}

/// Plan chunks inside a region of the track, skipping `skip_edge_percent` percent
/// of the duration at each end. Mirrors whisper-langdet.js `planSamples`: chunk `k`
/// is centered in slot `k` of `n` evenly spaced slots inside
/// `[d*e/100, d - d*e/100]`, with `n = min(c, floor(region/t))`. When the region
/// is shorter than one chunk the whole track is used instead. `skip_edge_percent`
/// is clamped to `[0, max_edge_percent]`. When `D <= t` the whole track is a
/// single chunk from the start.
pub fn plan_chunks_region(
    duration_seconds: f64,
    max_chunks: usize,
    chunk_seconds: f64,
    skip_edge_percent: f64,
) -> Vec<Chunk> {
    plan_chunks_region_with(
        duration_seconds,
        max_chunks,
        chunk_seconds,
        skip_edge_percent,
        MAX_EDGE_PERCENT,
    )
}

pub fn plan_chunks_region_with(
    duration_seconds: f64,
    max_chunks: usize,
    chunk_seconds: f64,
    skip_edge_percent: f64,
    max_edge_percent: f64,
) -> Vec<Chunk> {
    let t = chunk_seconds;
    let d = duration_seconds;

    if !d.is_finite() || d <= 0.0 || !t.is_finite() || t <= 0.0 || !skip_edge_percent.is_finite() {
        return Vec::new();
    }

    let edge = skip_edge_percent.clamp(0.0, max_edge_percent);

    if d <= t {
        return vec![Chunk {
            start_seconds: 0.0,
            length_seconds: d,
        }];
    }

    let mut start = d * edge / 100.0;
    let mut region = d - 2.0 * start;
    if region < t {
        start = 0.0;
        region = d;
    }

    let fit = (region / t).floor().max(1.0) as usize;
    let n = max_chunks.max(1).min(fit);
    let slot = region / n as f64;

    (0..n)
        .map(|i| {
            let mut ss = start + slot * (i as f64 + 0.5) - t / 2.0;
            if ss > d - t {
                ss = d - t;
            }
            if ss < 0.0 {
                ss = 0.0;
            }
            Chunk {
                start_seconds: ss,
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

/// Number of chunks `plan_chunks_region_with` will produce (pure; mirrors the rules).
pub fn expected_region_chunk_count(d: f64, c: usize, t: f64, skip_edge_percent: f64) -> usize {
    if !d.is_finite() || d <= 0.0 || !t.is_finite() || t <= 0.0 || !skip_edge_percent.is_finite() {
        return 0;
    }
    if d <= t {
        return 1;
    }
    let edge = skip_edge_percent.clamp(0.0, MAX_EDGE_PERCENT);
    let region = d - 2.0 * (d * edge / 100.0);
    let region = if region < t { d } else { region };
    let fit = (region / t).floor().max(1.0) as usize;
    c.max(1).min(fit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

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
        // d < t cannot fit a 30 s chunk, so the whole track is used.
        assert_eq!(
            v,
            vec![Chunk {
                start_seconds: 0.0,
                length_seconds: 15.0
            }]
        );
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
        assert!(approx(s[0], 100.0 / 3.0 / 2.0 - 15.0));
        assert!(approx(s[1], 150.0 / 3.0 - 15.0));
        assert!(approx(s[2], 250.0 / 3.0 - 15.0));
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

    proptest! {
        #[test]
        fn properties(
            d in 0.0f64..1e6f64,
            c in 0usize..100usize,
            t in 0.5f64..200.0f64,
        ) {
            let chunks = plan_chunks_with(d, c, t);
            prop_assert_eq!(chunks.len(), expected_chunk_count(d, c, t));
            for ch in &chunks {
                prop_assert!(ch.start_seconds >= 0.0);
                prop_assert!(ch.length_seconds > 0.0 && ch.length_seconds <= t + 1e-9);
                prop_assert!(ch.start_seconds + ch.length_seconds <= d + 1e-9);
            }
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

    // ---------- region planning (whisper-langdet.js `planSamples` parity) ----------

    #[test]
    fn region_edge_zero_matches_plan_chunks() {
        // With no edge skip the region planner must be identical to plan_chunks.
        for d in [31.0, 59.9, 100.0, 300.0, 1000.0] {
            for c in [1usize, 3, 5, 100] {
                assert_eq!(
                    plan_chunks_region(d, c, 30.0, 0.0),
                    plan_chunks_with(d, c, 30.0),
                    "d={d} c={c}"
                );
            }
        }
    }

    #[test]
    fn region_script_example() {
        // d=1000, edge=20%, t=30, c=5 -> region [200, 800], slot=120,
        // starts at 200 + 120*(i+0.5) - 15 = 245, 365, 485, 605, 725.
        let v = plan_chunks_region(1000.0, 5, 30.0, 20.0);
        assert_eq!(v.len(), 5);
        let s = starts(&v);
        assert!(approx(s[0], 245.0));
        assert!(approx(s[1], 365.0));
        assert!(approx(s[2], 485.0));
        assert!(approx(s[3], 605.0));
        assert!(approx(s[4], 725.0));
        assert!(v.iter().all(|c| (c.length_seconds - 30.0).abs() < 1e-9));
    }

    #[test]
    fn region_falls_back_when_region_shorter_than_chunk() {
        // d=50, edge=45% -> region [22.5, 27.5] is 5s < 30s, so the whole
        // track becomes the region: n=1, single chunk centered in [0, 50].
        let v = plan_chunks_region(50.0, 5, 30.0, 45.0);
        assert_eq!(v.len(), 1);
        assert!(approx(v[0].start_seconds, 10.0));
        assert!(approx(v[0].length_seconds, 30.0));
    }

    #[test]
    fn region_short_track_single_chunk() {
        // Tracks no longer than one chunk: single chunk from the start.
        for edge in [0.0, 20.0, 45.0] {
            let v = plan_chunks_region(20.0, 5, 30.0, edge);
            assert_eq!(
                v,
                vec![Chunk {
                    start_seconds: 0.0,
                    length_seconds: 20.0
                }],
                "edge={edge}"
            );
            let v = plan_chunks_region(30.0, 5, 30.0, edge);
            assert_eq!(v.len(), 1, "edge={edge}");
            assert!(approx(v[0].start_seconds, 0.0), "edge={edge}");
            assert!(approx(v[0].length_seconds, 30.0), "edge={edge}");
        }
    }

    #[test]
    fn region_full_range_fallback_example() {
        // d=100, edge=45% -> region [45, 55] is 10s < 30s, fallback to the
        // full track: n = min(5, floor(100/30)=3) = 3, slot=100/3.
        let v = plan_chunks_region(100.0, 5, 30.0, 45.0);
        assert_eq!(v.len(), 3);
        let s = starts(&v);
        assert!(approx(s[0], 100.0 / 3.0 / 2.0 - 15.0));
        assert!(approx(s[1], 150.0 / 3.0 - 15.0));
        assert!(approx(s[2], 250.0 / 3.0 - 15.0));
    }

    #[test]
    fn region_count_capped_by_fit() {
        // d=200, edge=0: floor(200/30)=6 < c=10 -> 6 chunks.
        let v = plan_chunks_region(200.0, 10, 30.0, 0.0);
        assert_eq!(v.len(), 6);
    }

    #[test]
    fn region_invalid_inputs() {
        assert!(plan_chunks_region(0.0, 5, 30.0, 20.0).is_empty());
        assert!(plan_chunks_region(-1.0, 5, 30.0, 20.0).is_empty());
        assert!(plan_chunks_region(f64::NAN, 5, 30.0, 20.0).is_empty());
        assert!(plan_chunks_region(f64::INFINITY, 5, 30.0, 20.0).is_empty());
        assert!(plan_chunks_region(100.0, 5, 0.0, 20.0).is_empty());
        assert!(plan_chunks_region(100.0, 5, f64::NAN, 20.0).is_empty());
        assert!(plan_chunks_region(100.0, 5, 30.0, f64::NAN).is_empty());
    }

    #[test]
    fn region_negative_edge_clamped_to_zero() {
        // Parity with the script, which clamps percent into [0, 45].
        assert_eq!(
            plan_chunks_region(1000.0, 5, 30.0, -10.0),
            plan_chunks_region(1000.0, 5, 30.0, 0.0)
        );
    }

    #[test]
    fn region_over_45_clamped() {
        assert_eq!(
            plan_chunks_region(1000.0, 5, 30.0, 90.0),
            plan_chunks_region(1000.0, 5, 30.0, 45.0)
        );
    }

    #[test]
    fn region_expected_count_matches() {
        let cases: &[(f64, usize, f64, f64)] = &[
            (1000.0, 5, 30.0, 20.0),
            (50.0, 5, 30.0, 45.0),
            (100.0, 5, 30.0, 45.0),
            (20.0, 5, 30.0, 20.0),
            (200.0, 10, 30.0, 0.0),
            (3000.0, 3, 30.0, 10.0),
        ];
        for &(d, c, t, e) in cases {
            assert_eq!(
                plan_chunks_region(d, c, t, e).len(),
                expected_region_chunk_count(d, c, t, e),
                "d={d} c={c} e={e}"
            );
        }
    }

    proptest! {
        #[test]
        fn region_properties(
            d in 0.0f64..1e6f64,
            c in 1usize..50,
            t in 0.5f64..120.0f64,
            edge in 0.0f64..45.0f64,
        ) {
            let chunks = plan_chunks_region_with(d, c, t, edge, 45.0);
            prop_assert_eq!(chunks.len(), expected_region_chunk_count(d, c, t, edge));
            for ch in &chunks {
                prop_assert!(ch.start_seconds >= 0.0);
                prop_assert!(ch.start_seconds + ch.length_seconds <= d + 1e-9);
                if d > t {
                    prop_assert!((ch.length_seconds - t).abs() < 1e-9);
                } else {
                    prop_assert_eq!(chunks.len(), 1);
                    prop_assert!(ch.start_seconds.abs() < 1e-9);
                    prop_assert!((ch.length_seconds - d).abs() < 1e-9);
                }
            }
            for w in chunks.windows(2) {
                prop_assert!(w[0].start_seconds < w[1].start_seconds);
            }
            // Chunk count grows (or stays) with more max chunks.
            let more = plan_chunks_region_with(d, c + 5, t, edge, 45.0);
            prop_assert!(more.len() >= chunks.len());
        }

        #[test]
        fn region_edge_zero_equals_plan_chunks(
            d in 0.05f64..1e6f64,
            c in 1usize..50,
            t in 0.5f64..120.0f64,
        ) {
            prop_assert_eq!(
                plan_chunks_region_with(d, c, t, 0.0, 45.0),
                plan_chunks_with(d, c, t),
            );
        }

        #[test]
        fn region_negative_or_huge_edge_clamped(
            d in 0.05f64..1e6f64,
            c in 1usize..20,
            t in 0.5f64..120.0f64,
            edge in -100.0f64..200.0f64,
        ) {
            let clamped = edge.clamp(0.0, 45.0);
            prop_assert_eq!(
                plan_chunks_region_with(d, c, t, edge, 45.0),
                plan_chunks_region_with(d, c, t, clamped, 45.0),
            );
        }
    }
}
