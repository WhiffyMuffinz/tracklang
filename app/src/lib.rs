//! tracklang library crate.
//!
//! The binary is a thin wrapper over this crate; the modules live here so
//! integration tests can drive them directly.
//!
//! Modules: [`cli`] (argument parsing and track-selector parsing), [`media`]
//! (FFmpeg probe and decode), [`pipeline`] (decode/inference orchestration),
//! and [`detect`] (whisper-rs loading and language detection, an implementation
//! detail behind the pipeline's inference seam).
//!
//! Pure logic (chunking, votes, volumes, output) lives in `tracklang-core`.

pub mod cli;
pub mod detect;
pub mod media;
pub mod pipeline;

pub use pipeline::{Sampling, run};
