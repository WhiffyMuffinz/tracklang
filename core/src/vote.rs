//! Confidence-weighted vote. Pure, hermetic. Language carried as a `String`; no whisper-rs.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChunkObservation {
    pub language: String,
    pub confidence: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TrackVote {
    pub language: Option<String>,
    pub track_confidence: Option<f32>,
    pub n_votes: usize,
    /// `(language, weighted_score)` sorted by score descending; ties broken by language ascending.
    pub scores: Vec<(String, f32)>,
}

/// One weighted vote per chunk for its language, weight = confidence.
/// Chunks with non-finite confidence or `confidence < min_confidence` are skipped.
pub fn vote(chunks: &[ChunkObservation], min_confidence: f32) -> TrackVote {
    let min = if min_confidence.is_finite() {
        min_confidence
    } else {
        0.0
    };

    let mut acc: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
    let mut n_votes = 0usize;
    let mut total = 0.0f64;

    for c in chunks {
        if !c.confidence.is_finite() || c.confidence < min {
            continue;
        }
        n_votes += 1;
        let w = f64::from(c.confidence);
        *acc.entry(c.language.clone()).or_insert(0.0) += w;
        total += w;
    }

    let mut scores: Vec<(String, f64)> = acc.into_iter().collect();
    // score descending, then language ascending
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let scores_f32: Vec<(String, f32)> =
        scores.iter().map(|(k, v)| (k.clone(), *v as f32)).collect();

    // A zero weighted total means no chunk had meaningful confidence: no winner.
    let (language, track_confidence) = if total <= 0.0 {
        (None, None)
    } else {
        let winner = scores_f32.first().map(|(k, _)| k.clone());
        let conf = winner.as_ref().and_then(|l| {
            let w = scores.iter().find(|(k, _)| k == l).map(|(_, v)| *v)?;
            Some((w as f32) / (total as f32))
        });
        (winner, conf)
    };

    // drop zero-score languages is not required; keep all counted.
    TrackVote {
        language,
        track_confidence,
        n_votes,
        scores: scores_f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn obs(lang: &str, conf: f32) -> ChunkObservation {
        ChunkObservation {
            language: lang.to_string(),
            confidence: conf,
        }
    }

    #[test]
    fn empty_default() {
        let v = vote(&[], 0.0);
        assert_eq!(v.language, None);
        assert_eq!(v.track_confidence, None);
        assert_eq!(v.n_votes, 0);
        assert!(v.scores.is_empty());
    }

    #[test]
    fn single_chunk_full_confidence() {
        let v = vote(&[obs("en", 0.9)], 0.0);
        assert_eq!(v.language, Some("en".into()));
        assert!((v.track_confidence.unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(v.n_votes, 1);
        assert_eq!(v.scores, vec![("en".into(), 0.9f32)]);
    }

    #[test]
    fn below_min_dropped() {
        let v = vote(&[obs("en", 0.3), obs("es", 0.4)], 0.5);
        assert_eq!(v.n_votes, 0);
        assert_eq!(v.language, None);
    }

    #[test]
    fn min_boundary_included() {
        let v = vote(&[obs("en", 0.5)], 0.5);
        assert_eq!(v.n_votes, 1);
    }

    #[test]
    fn nonfinite_skipped() {
        let v = vote(
            &[
                obs("en", f32::NAN),
                obs("es", f32::INFINITY),
                obs("de", 0.5),
            ],
            0.0,
        );
        assert_eq!(v.n_votes, 1);
        assert_eq!(v.language, Some("de".into()));
    }

    #[test]
    fn high_confidence_minority_wins() {
        let v = vote(&[obs("en", 0.9), obs("es", 0.4), obs("es", 0.4)], 0.0);
        // en=0.9 > es=0.8
        assert_eq!(v.language, Some("en".into()));
    }

    #[test]
    fn tie_break_ascending() {
        let v = vote(&[obs("b", 0.5), obs("a", 0.5)], 0.0);
        assert_eq!(v.language, Some("a".into()));
        assert_eq!(v.scores[0].0, "a");
    }

    #[test]
    fn zero_total_no_winner() {
        let v = vote(&[obs("en", 0.0)], 0.0);
        assert_eq!(v.n_votes, 1);
        assert_eq!(v.language, None);
        assert_eq!(v.track_confidence, None);
    }

    #[test]
    fn confidence_share() {
        let v = vote(&[obs("en", 0.6), obs("es", 0.4)], 0.0);
        assert_eq!(v.language, Some("en".into()));
        assert!((v.track_confidence.unwrap() - 0.6).abs() < 1e-6);
        let en = v.scores.iter().find(|(k, _)| k == "en").unwrap().1;
        let es = v.scores.iter().find(|(k, _)| k == "es").unwrap().1;
        assert!((en - 0.6).abs() < 1e-6);
        assert!((es - 0.4).abs() < 1e-6);
    }

    #[test]
    fn scores_sorted_desc() {
        let v = vote(&[obs("a", 0.1), obs("b", 0.9), obs("c", 0.5)], 0.0);
        assert_eq!(v.scores[0].0, "b");
        assert_eq!(v.scores[1].0, "c");
        assert_eq!(v.scores[2].0, "a");
    }

    proptest::proptest! {
        #[test]
        fn n_votes_and_bounds(
            confs in proptest::collection::vec(0f32..1f32, 0..20),
            min in 0f32..1f32,
        ) {
            let obs_data: Vec<ChunkObservation> =
                confs.into_iter().enumerate().map(|(i, c)| obs(&format!("l{}", i), c)).collect();
            let v = vote(&obs_data, min);
            prop_assert!(v.n_votes <= obs_data.len());
            // sorted desc
            for w in v.scores.windows(2) {
                prop_assert!(w[0].1 >= w[1].1 - 1e-6);
            }
            // sum(scores) ~ total
            let sum: f32 = v.scores.iter().map(|(_,s)| s).sum();
            let counted: f32 = obs_data.iter().filter(|o| o.confidence.is_finite() && o.confidence >= min).map(|o| o.confidence).sum();
            prop_assert!((sum - counted).abs() < 1e-3);
            if v.track_confidence.is_some() {
                prop_assert!((0.0..=1.0).contains(&v.track_confidence.unwrap()));
            }
        }

        #[test]
        fn scale_invariance(
            confs in proptest::collection::vec(0.05f32..1.0f32, 0..15),
            k in 1.0f32..8.0f32,
        ) {
            let obs_data: Vec<ChunkObservation> =
                confs.into_iter().enumerate().map(|(i, c)| obs(&format!("l{}", i), c)).collect();
            let a = vote(&obs_data, 0.0);
            let scaled: Vec<_> = obs_data.iter().map(|o| obs(&o.language, o.confidence * k)).collect();
            let b = vote(&scaled, 0.0);
            prop_assert_eq!(a.language, b.language);
            prop_assert_eq!(a.n_votes, b.n_votes);
        }
    }
}
