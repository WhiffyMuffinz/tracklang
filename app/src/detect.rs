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

/// Load one model context per Vulkan device id, in order. Each context binds to
/// a single device and the caller spreads inference states across them, so peak
/// video memory per card stays near `model + (workers / devices) * state_buffers`
/// instead of `model + workers * state_buffers` on one card.
///
/// When GPU inference is not actually available -- `--no-gpu`, or a build without
/// the `vulkan` feature -- whisper.cpp runs on CPU and the device id is inert, so
/// exactly one context is loaded regardless of `gpu_devices`.
pub fn load_models(
    model_path: &str,
    use_gpu: bool,
    gpu_devices: &[i32],
    flash_attn: bool,
) -> Result<Vec<Arc<WhisperContext>>> {
    let default = [0i32];
    let devices: &[i32] = if use_gpu && cfg!(feature = "vulkan") && !gpu_devices.is_empty() {
        gpu_devices
    } else {
        &default
    };

    let mut contexts = Vec::with_capacity(devices.len());
    for &device in devices {
        let ctx = load_model(model_path, use_gpu, device, flash_attn)
            .map_err(|e| anyhow::anyhow!("gpu device {device}: {e}"))?;
        contexts.push(ctx);
    }
    Ok(contexts)
}

/// Check that every requested device id exists. With the `vulkan` feature this
/// compares against the enumerated Vulkan devices and errors with the available
/// list when an id is out of range; without it, device ids are inert and this is
/// a no-op.
#[cfg(feature = "vulkan")]
pub fn validate_gpu_devices(devices: &[i32]) -> Result<()> {
    let available = whisper_rs::vulkan::list_devices();
    for &device in devices {
        if device < 0 || device as usize >= available.len() {
            let names: Vec<String> = available
                .iter()
                .map(|g| format!("{}={}", g.id, g.name))
                .collect();
            anyhow::bail!(
                "--gpu-devices {device}: no such Vulkan device; available: [{}]",
                names.join(", ")
            );
        }
    }
    Ok(())
}

/// Non-vulkan builds have no GPU devices to validate against.
#[cfg(not(feature = "vulkan"))]
pub fn validate_gpu_devices(_devices: &[i32]) -> Result<()> {
    Ok(())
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
