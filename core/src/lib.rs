//! Pure, hermetic core for tracklang. No FFmpeg, no whisper.cpp, no Vulkan, no network, no filesystem.

pub mod chunk;
pub mod downmix;
pub mod output;
pub mod sample;
pub mod track;
pub mod volume;
pub mod vote;
