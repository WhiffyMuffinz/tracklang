//! In-process CLI parsing tests: argument defaults, range validation, format
//! selection, and track-selector semantics. Environment-dependent arguments
//! (`TRACKLANG_MODEL`) are deliberately NOT tested here: mutating the test
//! process's environment is unsafe in edition 2024 and leaks into other
//! tests. `cli_binary.rs` covers that with child processes.
//!
//! Every parse here supplies `-m` so the tests do not depend on whether
//! `TRACKLANG_MODEL` happens to be set in the environment.

use clap::Parser;
use tracklang::cli::{self, Cli, Format};
use tracklang_core::track::{TrackMeta, TrackSelector};

fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
    Cli::try_parse_from(args)
}

fn ok(args: &[&str]) -> Cli {
    parse(args).unwrap_or_else(|e| panic!("expected parse of {args:?} to succeed: {e}"))
}

fn approx_eq(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9
}

fn meta(audio_index: usize, stream_index: usize) -> TrackMeta {
    TrackMeta {
        audio_index,
        stream_index,
        ..Default::default()
    }
}

#[test]
fn defaults() {
    let cli = ok(&["tracklang", "input.mkv", "-m", "model.ggml"]);
    assert_eq!(cli.input.to_string_lossy(), "input.mkv");
    assert_eq!(cli.model.to_string_lossy(), "model.ggml");
    assert_eq!(cli.max_chunks, 5);
    assert!(approx_eq(cli.chunk_seconds, 30.0));
    assert!(approx_eq(cli.skip_edge_percent, 20.0));
    assert!(approx_eq(cli.silence_db, -55.0));
    // jobs defaults to the CPU count, not a hardcoded worker count.
    assert_eq!(
        cli.jobs,
        std::thread::available_parallelism()
            .map(|n| n.get() as u64)
            .unwrap_or(1)
    );
    assert_eq!(cli.jobs_inference, None);
    assert_eq!(cli.threads, 1);
    assert_eq!(cli.format, Format::Human);
    assert!(cli.pretty);
    assert_eq!(cli.min_confidence, 0.0);
    assert!(!cli.no_gpu);
    assert!(cli.gpu_devices.is_empty());
    assert_eq!(cli.gpu_device, None);
    assert!(!cli.flash_attn);
    assert!(!cli.quiet);
    assert!(cli.track.is_empty());
}

#[test]
fn jobs_inference_defaults_to_jobs_at_least_one() {
    assert_eq!(cli::resolve_jobs_inference(4, None), 4);
    assert_eq!(cli::resolve_jobs_inference(1, None), 1);
    assert_eq!(cli::resolve_jobs_inference(0, None), 1, "floored at 1");
    assert_eq!(cli::resolve_jobs_inference(8, Some(0)), 1, "floored at 1");
    assert_eq!(cli::resolve_jobs_inference(8, Some(2)), 2);
    assert_eq!(cli::resolve_jobs_inference(2, Some(16)), 16, "user wins");
}

#[test]
fn gpu_devices_default_to_device_zero() {
    // No GPU flag at all: the resolved list is the single default device.
    let cli = ok(&["tracklang", "i", "-m", "m"]);
    assert!(cli.gpu_devices.is_empty());
    assert_eq!(cli.gpu_device, None);
    assert_eq!(
        cli::resolve_gpu_devices(&cli.gpu_devices, cli.gpu_device),
        vec![0]
    );
}

#[test]
fn gpu_devices_list_parses() {
    let cli = ok(&["tracklang", "i", "-m", "m", "--gpu-devices", "0,1"]);
    assert_eq!(cli.gpu_devices, vec![0, 1]);
    assert_eq!(cli.gpu_device, None);
    assert_eq!(
        cli::resolve_gpu_devices(&cli.gpu_devices, cli.gpu_device),
        vec![0, 1]
    );

    // A single value is a one-element list.
    let cli = ok(&["tracklang", "i", "-m", "m", "--gpu-devices", "2"]);
    assert_eq!(cli.gpu_devices, vec![2]);

    // Three devices, and repeated occurrences accumulate.
    let cli = ok(&[
        "tracklang",
        "i",
        "-m",
        "m",
        "--gpu-devices",
        "0,1",
        "--gpu-devices",
        "2",
    ]);
    assert_eq!(cli.gpu_devices, vec![0, 1, 2]);

    // Non-integer ids are rejected by the value parser.
    assert!(parse(&["tracklang", "i", "-m", "m", "--gpu-devices", "abc"]).is_err());
}

#[test]
fn gpu_device_legacy_alias() {
    // The legacy single-device flag maps to a one-element list.
    let cli = ok(&["tracklang", "i", "-m", "m", "--gpu-device", "1"]);
    assert!(cli.gpu_devices.is_empty());
    assert_eq!(cli.gpu_device, Some(1));
    assert_eq!(
        cli::resolve_gpu_devices(&cli.gpu_devices, cli.gpu_device),
        vec![1]
    );
}

#[test]
fn resolve_gpu_devices_precedence() {
    // An explicit --gpu-devices list wins over the legacy alias.
    assert_eq!(
        cli::resolve_gpu_devices(&[0, 2], Some(1)),
        vec![0, 2],
        "--gpu-devices wins when both are given"
    );
    // The legacy alias alone.
    assert_eq!(cli::resolve_gpu_devices(&[], Some(3)), vec![3]);
    // Neither: the default device 0.
    assert_eq!(cli::resolve_gpu_devices(&[], None), vec![0]);
}

#[test]
fn chunk_seconds_range() {
    for bad in ["4.9", "60.1", "0", "-5", "abc"] {
        assert!(
            parse(&["tracklang", "i", "-m", "m", "--chunk-seconds", bad]).is_err(),
            "{bad} should be rejected (range 5..=60)"
        );
    }
    for good in ["5", "30", "60"] {
        assert!(
            parse(&["tracklang", "i", "-m", "m", "--chunk-seconds", good]).is_ok(),
            "{good} should be accepted"
        );
    }
}

#[test]
fn silence_db_range() {
    // The arg allows negative numbers, so spaced negative values parse like
    // the `=` form; only value parsing (range) can reject them.
    for bad in ["0.1", "-200.1", "-999", "abc"] {
        assert!(
            parse(&["tracklang", "i", "-m", "m", "--silence-db", bad]).is_err(),
            "spaced {bad} should be rejected (range -200..=0)"
        );
        let spec = format!("--silence-db={bad}");
        assert!(
            parse(&["tracklang", "i", "-m", "m", &spec]).is_err(),
            "{bad} should be rejected (range -200..=0)"
        );
    }
    // Boundaries are inclusive: -200 skips only digital silence, 0 disables.
    for good in ["-200", "0", "-55"] {
        let spec = format!("--silence-db={good}");
        assert!(
            parse(&["tracklang", "i", "-m", "m", &spec]).is_ok(),
            "{good} should be accepted"
        );
        let spaced = ok(&["tracklang", "i", "-m", "m", "--silence-db", good]);
        assert!(
            approx_eq(spaced.silence_db, good.parse::<f64>().unwrap()),
            "spaced {good} should parse to {good}, got {}",
            spaced.silence_db
        );
    }
    // 0 also works as a bare token, and the default is -55.
    assert!(parse(&["tracklang", "i", "-m", "m", "--silence-db", "0"]).is_ok());
    assert!(approx_eq(
        ok(&["tracklang", "i", "-m", "m"]).silence_db,
        -55.0
    ));
}

#[test]
fn skip_edge_percent_range() {
    for bad in ["-0.1", "45.1", "46", "abc"] {
        assert!(
            parse(&["tracklang", "i", "-m", "m", "--skip-edge-percent", bad]).is_err(),
            "{bad} should be rejected (range 0..=45)"
        );
    }
    for good in ["0", "20", "45"] {
        assert!(
            parse(&["tracklang", "i", "-m", "m", "--skip-edge-percent", good]).is_ok(),
            "{good} should be accepted"
        );
    }
}

#[test]
fn positive_integer_args_reject_zero() {
    for flag in ["-j", "-c", "--threads", "--jobs-inference"] {
        assert!(
            parse(&["tracklang", "i", "-m", "m", flag, "0"]).is_err(),
            "{flag} 0 should be rejected (range 1..)"
        );
        assert!(
            parse(&["tracklang", "i", "-m", "m", flag, "1"]).is_ok(),
            "{flag} 1 should be accepted"
        );
    }
}

#[test]
fn format_selection() {
    assert_eq!(ok(&["tracklang", "i", "-m", "m"]).format, Format::Human);
    assert_eq!(
        ok(&["tracklang", "i", "-m", "m", "-f", "json"]).format,
        Format::Json
    );
    assert_eq!(
        ok(&["tracklang", "i", "-m", "m", "--format", "json"]).format,
        Format::Json
    );
    assert_eq!(
        ok(&["tracklang", "i", "-m", "m", "-f", "human"]).format,
        Format::Human
    );
    assert!(parse(&["tracklang", "i", "-m", "m", "-f", "yaml"]).is_err());
}

#[test]
fn track_selectors_no_argument_means_all() {
    // The parser is the only place an omitted selector becomes All.
    assert_eq!(
        cli::parse_track_selectors(&[]).unwrap(),
        vec![TrackSelector::All]
    );
    // And an absent --track on the CLI yields the same.
    let cli = ok(&["tracklang", "i", "-m", "m"]);
    assert_eq!(
        cli::parse_track_selectors(&cli.track).unwrap(),
        vec![TrackSelector::All]
    );
}

#[test]
fn track_selector_syntax() {
    let cases: &[(&[&str], Vec<TrackSelector>)] = &[
        (&["a:1"], vec![TrackSelector::Audio(1)]),
        (&["audio:1"], vec![TrackSelector::Audio(1)]),
        (&["2"], vec![TrackSelector::Audio(2)]),
        (&["s:3"], vec![TrackSelector::Stream(3)]),
        (&["stream:3"], vec![TrackSelector::Stream(3)]),
        (&["all"], vec![TrackSelector::All]),
        (&["ALL"], vec![TrackSelector::All]),
        (
            &["name:french"],
            vec![TrackSelector::Named("french".into())],
        ),
        (
            &[" all ", "a:0"],
            vec![TrackSelector::All, TrackSelector::Audio(0)],
        ),
    ];
    for (raw, want) in cases {
        let owned: Vec<String> = raw.iter().map(|s| s.to_string()).collect();
        assert_eq!(
            cli::parse_track_selectors(&owned).unwrap(),
            *want,
            "{raw:?}"
        );
    }
}

#[test]
fn track_selector_bogus_is_an_error() {
    // Regression guard for the old silently-drops-garbage behaviour: these
    // used to collapse to "select everything".
    for bad in [
        "gibberish",
        "a:abc",
        "a:",
        "s:x",
        "name:",
        "",
        "audio:-1",
        "3.5",
    ] {
        let owned = vec![bad.to_string()];
        let err = cli::parse_track_selectors(&owned).expect_err("bogus selection must be rejected");
        let msg = format!("{err:#}");
        assert!(msg.contains(bad), "{bad:?}: unhelpful error {msg:?}");
    }
}

#[test]
fn select_tracks_union_dedup_and_order() {
    let tracks = vec![meta(0, 2), meta(1, 3), meta(2, 9)];

    // a:1 + s:3 both pick audio track 1: union deduplicates to one track.
    let got = cli::select_tracks_by_selectors(
        &tracks,
        &[TrackSelector::Audio(1), TrackSelector::Stream(3)],
    );
    assert_eq!(got, vec![meta(1, 3)]);

    // Union across distinct selectors keeps original track order.
    let got = cli::select_tracks_by_selectors(
        &tracks,
        &[TrackSelector::Audio(2), TrackSelector::Audio(0)],
    );
    assert_eq!(got, vec![meta(0, 2), meta(2, 9)]);

    // All plus anything selects everything, in order.
    let got =
        cli::select_tracks_by_selectors(&tracks, &[TrackSelector::All, TrackSelector::Audio(0)]);
    assert_eq!(got, tracks);

    // An empty selector list selects NOTHING. Omission never reaches here
    // (parse_track_selectors maps it to All), so this cannot resurrect the
    // old "empty list means all" bug.
    let got = cli::select_tracks_by_selectors(&tracks, &[]);
    assert!(got.is_empty(), "empty selectors must not select everything");

    // Selectors that match nothing select nothing.
    let got = cli::select_tracks_by_selectors(&tracks, &[TrackSelector::Audio(99)]);
    assert!(got.is_empty());
}
