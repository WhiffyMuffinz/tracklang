//! Child-process CLI tests driven through `CARGO_BIN_EXE_tracklang`.
//!
//! These verify real exit codes and stderr/stdout. Environment-dependent
//! behaviour (`TRACKLANG_MODEL`) is exercised here with per-process
//! `Command::env` / `env_remove`, never by mutating the test process itself.

use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_tracklang");

fn run(args: &[&str], model: Option<&str>) -> (bool, Option<i32>, String, String) {
    let mut cmd = Command::new(BIN);
    match model {
        Some(m) => {
            cmd.env("TRACKLANG_MODEL", m);
        }
        None => {
            cmd.env_remove("TRACKLANG_MODEL");
        }
    }
    cmd.args(args);
    let out = cmd.output().expect("failed to spawn tracklang binary");
    (
        out.status.success(),
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn missing_model_argument_fails_with_usage_error() {
    let (success, code, _stdout, stderr) = run(&["input.mkv"], None);
    assert!(!success, "missing required --model must fail");
    // clap usage errors exit with code 2.
    assert_eq!(
        code,
        Some(2),
        "clap usage error expected exit code 2, got {code:?}"
    );
    assert!(
        stderr.contains("--model"),
        "stderr should name the missing arg: {stderr}"
    );
}

#[test]
fn model_from_env_is_accepted_and_runtime_failure_exit_code_is_one() {
    // clap must pick the model up from TRACKLANG_MODEL, so the run gets past
    // argument parsing and fails later on the nonexistent input file.
    let (success, code, _stdout, stderr) = run(&["definitely-nonexistent.mkv"], Some("m.ggml"));
    assert!(!success);
    assert_eq!(
        code,
        Some(1),
        "runtime failure expects exit code 1, got {code:?}"
    );
    assert!(
        stderr.contains("open input"),
        "expected the probe failure, not a missing --model complaint: {stderr}"
    );
    assert!(
        !stderr.contains("--model"),
        "the model came from the environment: {stderr}"
    );
}

#[test]
fn explicit_model_argument_beats_env() {
    // An explicit -m wins over TRACKLANG_MODEL; parse succeeds and the run
    // proceeds to the (nonexistent) input probe.
    let (success, code, _stdout, stderr) =
        run(&["-m", "explicit.ggml", "nope.mkv"], Some("env.ggml"));
    assert!(!success);
    assert_eq!(code, Some(1));
    assert!(stderr.contains("open input"), "{stderr}");
}

#[test]
fn invalid_format_value_is_a_usage_error() {
    let (success, code, _stdout, stderr) = run(&["-m", "m", "-f", "yaml", "input.mkv"], None);
    assert!(!success);
    assert_eq!(code, Some(2));
    assert!(stderr.contains("invalid value"), "{stderr}");
}

#[test]
fn version_flag_prints_and_exits_zero() {
    let (success, code, stdout, _stderr) = run(&["--version"], None);
    assert!(success);
    assert_eq!(code, Some(0));
    assert!(stdout.contains("tracklang"), "{stdout}");
}
