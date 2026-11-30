//! Pure track metadata handling. No FFmpeg types.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TrackMeta {
    pub audio_index: usize,
    pub stream_index: usize,
    pub codec: String,
    pub channels: u16,
    pub sample_rate: u32,
    pub container_language: Option<String>,
    pub container_title: Option<String>,
    pub duration_seconds: Option<f64>,
    pub start_time_seconds: Option<f64>,
}

/// Resolve a best-effort duration in seconds. Never negative; non-finite -> None.
///
/// Preference: `stream_duration_seconds` (finite, >=0) ->
/// `stream_duration_ts * time_base_num / time_base_den` (den != 0) ->
/// `format_duration_seconds`. `start_time_seconds` is not subtracted.
pub fn resolve_duration_seconds(
    stream_duration_ts: Option<i64>,
    time_base_num: i64,
    time_base_den: i64,
    stream_duration_seconds: Option<f64>,
    format_duration_seconds: Option<f64>,
    _start_time_seconds: Option<f64>,
) -> Option<f64> {
    if let Some(d) = stream_duration_seconds
        && d.is_finite()
        && d >= 0.0
    {
        return Some(d);
    }

    if let Some(ts) = stream_duration_ts
        && time_base_den != 0
        && ts >= 0
    {
        let d = (ts as f64) * (time_base_num as f64) / (time_base_den as f64);
        if d.is_finite() && d >= 0.0 {
            return Some(d);
        }
    }

    if let Some(d) = format_duration_seconds
        && d.is_finite()
        && d >= 0.0
    {
        return Some(d);
    }

    None
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrackSelector {
    All,
    Audio(usize),
    Stream(usize),
    Named(String),
}

/// Return `audio_index` list in order; unknown selections are dropped.
pub fn select_tracks(tracks: &[TrackMeta], selector: &TrackSelector) -> Vec<usize> {
    match selector {
        TrackSelector::All => tracks.iter().map(|t| t.audio_index).collect(),
        TrackSelector::Audio(i) => tracks
            .iter()
            .filter(|t| &t.audio_index == i)
            .map(|t| t.audio_index)
            .collect(),
        TrackSelector::Stream(i) => tracks
            .iter()
            .filter(|t| &t.stream_index == i)
            .map(|t| t.audio_index)
            .collect(),
        TrackSelector::Named(name) => tracks
            .iter()
            .filter(|t| {
                t.container_title
                    .as_ref()
                    .map(|s| s.eq_ignore_ascii_case(name))
                    .unwrap_or(false)
                    || t.container_language
                        .as_ref()
                        .map(|s| s.eq_ignore_ascii_case(name))
                        .unwrap_or(false)
            })
            .map(|t| t.audio_index)
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn meta(audio: usize, stream: usize, lang: Option<&str>, title: Option<&str>) -> TrackMeta {
        TrackMeta {
            audio_index: audio,
            stream_index: stream,
            codec: "aac".into(),
            channels: 2,
            sample_rate: 48000,
            container_language: lang.map(String::from),
            container_title: title.map(String::from),
            duration_seconds: None,
            start_time_seconds: None,
        }
    }

    #[test]
    fn duration_prefer_stream_seconds() {
        let d = resolve_duration_seconds(Some(100), 1, 100, Some(5.0), Some(99.0), None);
        assert!((d.unwrap() - 5.0).abs() < 1e-9);
    }

    #[test]
    fn duration_from_ts() {
        // ts=1000, tb=1/100 -> 10.0
        let d = resolve_duration_seconds(Some(1000), 1, 100, None, None, None);
        assert!((d.unwrap() - 10.0).abs() < 1e-9);
    }

    #[test]
    fn duration_den_zero_safe() {
        let d = resolve_duration_seconds(Some(1000), 1, 0, None, Some(7.0), None);
        assert!((d.unwrap() - 7.0).abs() < 1e-9);
    }

    #[test]
    fn duration_none() {
        assert_eq!(
            resolve_duration_seconds(None, 1, 100, None, None, None),
            None
        );
        assert_eq!(
            resolve_duration_seconds(Some(1), 1, 0, None, None, None),
            None
        );
    }

    #[test]
    fn duration_nonfinite_rejected() {
        assert_eq!(
            resolve_duration_seconds(None, 1, 100, Some(f64::NAN), Some(5.0), None),
            Some(5.0)
        );
        assert_eq!(
            resolve_duration_seconds(None, 1, 100, Some(f64::NAN), Some(f64::NAN), None),
            None
        );
    }

    #[test]
    fn select_all() {
        let ts = [meta(0, 1, None, None), meta(1, 2, None, None)];
        assert_eq!(select_tracks(&ts, &TrackSelector::All), vec![0, 1]);
    }

    #[test]
    fn select_audio_stream_named() {
        let ts = [
            meta(0, 1, Some("eng"), Some("English")),
            meta(1, 2, Some("fra"), Some("French")),
        ];
        assert_eq!(select_tracks(&ts, &TrackSelector::Audio(1)), vec![1]);
        assert_eq!(select_tracks(&ts, &TrackSelector::Stream(2)), vec![1]);
        assert_eq!(
            select_tracks(&ts, &TrackSelector::Named("FRENCH".to_string())),
            vec![1]
        );
        assert_eq!(
            select_tracks(&ts, &TrackSelector::Named("eng".to_string())),
            vec![0]
        );
        assert_eq!(
            select_tracks(&ts, &TrackSelector::Audio(9)),
            Vec::<usize>::new()
        );
    }

    proptest::proptest! {
        #[test]
        fn select_all_identity(
            audio in proptest::collection::vec(0usize..50, 0..20),
        ) {
            let tracks: Vec<TrackMeta> = audio
                .into_iter().enumerate()
                .map(|(i, a)| TrackMeta { audio_index: a, stream_index: i, ..Default::default() })
                .collect();
            let got = select_tracks(&tracks, &TrackSelector::All);
            prop_assert_eq!(got, tracks.iter().map(|t| t.audio_index).collect::<Vec<_>>());
        }

        #[test]
        fn duration_output_nonneg_or_none(
            ts in proptest::option::of(0i64..1_000_000),
            num in 1i64..100,
            den in 1i64..1000,
            s in proptest::option::of(0.0f64..1000.0),
            f in proptest::option::of(0.0f64..1000.0),
        ) {
            let d = resolve_duration_seconds(ts, num, den, s, f, None);
            if let Some(x) = d {
                prop_assert!(x.is_finite() && x >= 0.0);
            }
        }
    }
}
