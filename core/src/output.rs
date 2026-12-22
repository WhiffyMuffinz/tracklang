//! Output schema + rendering. Pure (returns `String`; caller prints).

use serde::{Deserialize, Serialize};

use crate::track::TrackMeta;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChunkResult {
    pub index: usize,
    pub start_seconds: f64,
    pub length_seconds: f64,
    /// Mean volume of the chunk in dB (RMS, volumedetect-equivalent).
    /// `None` when no samples were available (decode or seek failure);
    /// `-inf` for digital silence.
    pub volume_db: Option<f64>,
    pub language: Option<String>,
    pub confidence: Option<f32>,
    pub counted: bool,
    /// Set when detection was intentionally skipped, e.g. `"silent (-72.3 dB)"`.
    pub skipped: Option<String>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackResult {
    #[serde(flatten)]
    pub meta: TrackMeta,
    pub duration_seconds: Option<f64>,
    pub chunks_analyzed: usize,
    pub chunks_skipped: usize,
    pub chunks_failed: usize,
    pub language: Option<String>,
    pub track_confidence: Option<f32>,
    pub n_votes: usize,
    pub scores: Vec<(String, f32)>,
    pub chunks: Vec<ChunkResult>,
    /// Set when this track's audio could not be decoded; `chunks` is then empty.
    pub decode_error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub input: String,
    pub model: String,
    pub multilingual: bool,
    pub sample_rate: u32,
    pub chunk_seconds: f64,
    pub max_chunks: usize,
    pub jobs: usize,
    pub tracks: Vec<TrackResult>,
}

pub fn render_json(report: &Report, pretty: bool) -> String {
    // serde_json renders non-finite floats as null, so no NaN/inf tokens can appear.
    let value = serde_json::to_value(report).expect("report is serializable");
    if pretty {
        serde_json::to_string_pretty(&value).expect("valid json")
    } else {
        serde_json::to_string(&value).expect("valid json")
    }
}

pub fn render_human(report: &Report) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{}  model={}  sample_rate={}  multilingual={}  tracks={}\n\n",
        report.input,
        report.model,
        report.sample_rate,
        report.multilingual,
        report.tracks.len()
    ));
    for t in &report.tracks {
        out.push_str(&format!(
            "track a:{} (stream {}) {} {}x{}Hz  duration={}s  container-lang={}\n",
            t.meta.audio_index,
            t.meta.stream_index,
            t.meta.codec,
            t.meta.channels,
            t.meta.sample_rate,
            dur_str(t.duration_seconds),
            lang_str(&t.meta.container_language)
        ));
        if let Some(e) = &t.decode_error {
            out.push_str(&format!("  decode error: {}\n", e));
        }
        out.push_str(&format!(
            "  language: {}  confidence={}  votes={}/{}\n",
            lang_str(&t.language),
            conf_str(t.track_confidence),
            t.n_votes,
            t.chunks_analyzed
        ));
        if !t.scores.is_empty() {
            let sc: Vec<String> = t
                .scores
                .iter()
                .filter(|(_, s)| s.is_finite())
                .map(|(k, s)| format!("{}={:.2}", k, s))
                .collect();
            out.push_str(&format!("  scores: {}\n", sc.join("  ")));
        }
        out.push_str("  chunks:\n");
        for c in &t.chunks {
            let status = if let Some(reason) = &c.skipped {
                format!("skipped ({reason})")
            } else if let Some(e) = &c.error {
                format!("error: {e}")
            } else {
                format!("{}  conf={}", lang_str(&c.language), conf_str(c.confidence))
            };
            let vol = match c.volume_db {
                Some(v) if v.is_finite() => format!("  {:.1}dB", v),
                Some(_) => "  -infdB".to_string(),
                None => String::new(),
            };
            out.push_str(&format!(
                "    [{}]  {:.1}-{:.1}s  {}{}\n",
                c.index,
                c.start_seconds,
                c.start_seconds + c.length_seconds,
                status,
                vol
            ));
        }
    }
    out
}

fn lang_str(s: &Option<String>) -> String {
    s.clone().unwrap_or_else(|| "unknown".into())
}
fn conf_str(c: Option<f32>) -> String {
    match c {
        Some(x) if x.is_finite() => format!("{:.2}", x),
        _ => "-".into(),
    }
}
fn dur_str(d: Option<f64>) -> String {
    match d {
        Some(x) if x.is_finite() => format!("{:.1}", x),
        _ => "-".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::TrackMeta;
    use proptest::prelude::*;

    fn track() -> TrackResult {
        TrackResult {
            meta: TrackMeta {
                audio_index: 0,
                stream_index: 1,
                codec: "aac".into(),
                channels: 2,
                sample_rate: 48000,
                container_language: Some("eng".into()),
                container_title: None,
                duration_seconds: Some(120.0),
                start_time_seconds: None,
            },
            duration_seconds: Some(120.0),
            chunks_analyzed: 4,
            chunks_skipped: 1,
            chunks_failed: 0,
            language: Some("en".into()),
            track_confidence: Some(0.9),
            n_votes: 4,
            scores: vec![("en".into(), 3.6f32), ("es".into(), 0.1f32)],
            decode_error: None,
            chunks: vec![
                ChunkResult {
                    index: 0,
                    start_seconds: 0.0,
                    length_seconds: 30.0,
                    volume_db: Some(-23.4),
                    language: Some("en".into()),
                    confidence: Some(0.95),
                    counted: true,
                    skipped: None,
                    error: None,
                },
                ChunkResult {
                    index: 1,
                    start_seconds: 30.0,
                    length_seconds: 30.0,
                    volume_db: Some(-72.3),
                    language: None,
                    confidence: None,
                    counted: false,
                    skipped: Some("silent (-72.3 dB)".into()),
                    error: None,
                },
            ],
        }
    }

    fn report() -> Report {
        Report {
            input: "m.mkv".into(),
            model: "ggml-base.bin".into(),
            multilingual: true,
            sample_rate: 16000,
            chunk_seconds: 30.0,
            max_chunks: 5,
            jobs: 4,
            tracks: vec![track()],
        }
    }

    #[test]
    fn json_roundtrip() {
        let r = report();
        let json = render_json(&r, false);
        let back: Report = serde_json::from_str(&json).expect("parse");
        assert_eq!(r.input, back.input);
        assert_eq!(r.multilingual, back.multilingual);
        assert_eq!(r.tracks.len(), 1);
        assert_eq!(back.tracks[0].language, Some("en".into()));
        assert_eq!(back.tracks[0].n_votes, 4);
    }

    #[test]
    fn json_pretty_roundtrip() {
        let r = report();
        let back: Report = serde_json::from_str(&render_json(&r, true)).unwrap();
        assert_eq!(back.input, r.input);
    }

    #[test]
    fn json_no_nan() {
        let mut r = report();
        r.tracks[0].track_confidence = Some(f32::NAN);
        r.tracks[0].chunks[0].confidence = Some(f32::INFINITY);
        let json = render_json(&r, true);
        assert!(!json.contains("NaN"));
        assert!(!json.contains("Infinity"));
    }

    #[test]
    fn human_contains_lang() {
        let h = render_human(&report());
        assert!(h.contains("language: en"));
        assert!(h.contains("track a:0"));
        assert!(h.contains("votes=4/4"));
    }

    #[test]
    fn human_unknown_lang() {
        let mut r = report();
        r.tracks[0].language = None;
        let h = render_human(&r);
        assert!(h.contains("language: unknown"));
    }

    #[test]
    fn human_shows_skipped_chunk_with_volume() {
        let h = render_human(&report());
        assert!(h.contains("skipped (silent (-72.3 dB))"));
        assert!(h.contains("-23.4dB"));
    }

    #[test]
    fn json_keeps_volume_and_skip() {
        let r = report();
        let json = render_json(&r, false);
        let back: Report = serde_json::from_str(&json).expect("parse");
        assert_eq!(back.tracks[0].chunks_skipped, 1);
        let c0 = &back.tracks[0].chunks[0];
        assert!((c0.volume_db.unwrap() - (-23.4)).abs() < 1e-6);
        assert_eq!(
            back.tracks[0].chunks[1].skipped.as_deref(),
            Some("silent (-72.3 dB)")
        );
    }

    proptest! {
        #[test]
        fn roundtrip_property(
            input in proptest::string::string_regex("[a-zA-Z0-9_.]{1,16}").unwrap(),
            multilingual in proptest::bool::ANY,
            jobs in 1usize..8,
        ) {
            let r = Report {
                input,
                model: "m.bin".into(),
                multilingual,
                sample_rate: 16000,
                chunk_seconds: 30.0,
                max_chunks: 5,
                jobs,
                tracks: vec![track()],
            };
            let j = render_json(&r, true);
            let back: Report = serde_json::from_str(&j).unwrap();
            prop_assert_eq!(back.jobs, r.jobs);
            prop_assert_eq!(back.multilingual, r.multilingual);
            prop_assert!(!j.contains("NaN"));
        }
    }
}
