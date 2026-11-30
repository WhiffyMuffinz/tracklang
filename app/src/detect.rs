//! whisper-rs language detection. One model, many concurrent states.

use std::sync::Arc;

use anyhow::Result;
use whisper_rs::{WhisperContext, WhisperContextParameters, WhisperError, WhisperState};

/// Build `WhisperContextParameters`. The `'static` lifetime is fine because the
/// default DTW parameters borrow nothing. `use_gpu` comes from the caller (`--no-gpu`);
/// it only matters at runtime if the build has the `vulkan` feature.
pub fn context_params(
    use_gpu: bool,
    gpu_device: i32,
    flash_attn: bool,
) -> WhisperContextParameters<'static> {
    let mut p = WhisperContextParameters::new();
    p.use_gpu(use_gpu);
    p.gpu_device(gpu_device);
    p.flash_attn(flash_attn);
    p
}

/// Load model ONCE. Shared across all workers as `Arc<WhisperContext>`.
pub fn load_model(
    model_path: &str,
    use_gpu: bool,
    gpu_device: i32,
    flash_attn: bool,
) -> Result<Arc<WhisperContext>> {
    let ctx = WhisperContext::new_with_params(
        model_path,
        context_params(use_gpu, gpu_device, flash_attn),
    )
    .map_err(|e| anyhow::anyhow!("load whisper model {model_path}: {e}"))?;
    Ok(Arc::new(ctx))
}

/// Per-chunk language detection on a per-worker `WhisperState`.
///
/// Returns (language short code, top probability). 16 kHz mono f32; whisper pads to 30 s.
pub fn detect_language(
    state: &mut WhisperState,
    samples: &[f32],
    threads: usize,
) -> Result<(String, f32), WhisperError> {
    state.pcm_to_mel(samples, threads)?;
    let (lang_id, probs) = state.lang_detect(0, threads)?;
    let language = whisper_rs::get_lang_str(lang_id).unwrap_or("?").to_string();
    let confidence = probs.get(lang_id as usize).copied().unwrap_or(0.0);
    Ok((language, confidence))
}

/// Create a fresh per-worker state from a shared context.
pub fn new_state(ctx: &Arc<WhisperContext>) -> Result<WhisperState, WhisperError> {
    ctx.create_state()
}
