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
/// When GPU inference is not actually available -- `--no-gpu`, a build without
/// the `vulkan` feature, or an empty list after [`filter_gpu_devices`] dropped
/// every id -- whisper.cpp runs on CPU and the device id is inert, so exactly
/// one context is loaded regardless of `gpu_devices`.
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

/// Split requested device ids into the ones ggml enumerated and the ones it
/// did not. Pure so tests can drive it without a Vulkan driver. Only the
/// vulkan build has a real device list to split against; the test build keeps
/// it compiled so the unit tests run either way.
#[cfg(any(feature = "vulkan", test))]
fn partition_gpu_devices(requested: &[i32], available: &[i32]) -> (Vec<i32>, Vec<i32>) {
    let mut usable = Vec::with_capacity(requested.len());
    let mut dropped = Vec::new();
    for &device in requested {
        if available.contains(&device) {
            usable.push(device);
        } else {
            dropped.push(device);
        }
    }
    (usable, dropped)
}

/// Filter requested device ids down to the Vulkan devices ggml enumerated,
/// warning about the rest instead of failing the run. Software Vulkan drivers
/// (lavapipe, llvmpipe) present as CPU-type physical devices, which
/// ggml-vulkan never enumerates, so a software-only machine sees an empty list
/// and a hard failure would kill every GPU-enabled run at startup.
///
/// Result contract: the ids that exist, in requested order. If every id was
/// dropped, the result is `[0]` when ggml enumerated any device (whisper.cpp
/// binds its default GPU then) or empty when it enumerated none (whisper.cpp
/// then runs on its CPU backend). An empty input list passes through empty;
/// [`load_models`] applies its own default in that case.
#[cfg(feature = "vulkan")]
pub fn filter_gpu_devices(requested: &[i32]) -> Vec<i32> {
    let available = whisper_rs::vulkan::list_devices();
    let available_ids: Vec<i32> = available.iter().map(|g| g.id).collect();
    let (mut usable, dropped) = partition_gpu_devices(requested, &available_ids);
    if dropped.is_empty() {
        return usable;
    }
    let names = available
        .iter()
        .map(|g| format!("{}={}", g.id, g.name))
        .collect::<Vec<_>>()
        .join(", ");
    if usable.is_empty() {
        if available.is_empty() {
            eprintln!(
                "warning: no Vulkan devices enumerated (software drivers such as lavapipe are not visible to ggml); running inference on CPU"
            );
            return Vec::new();
        }
        eprintln!(
            "warning: Vulkan device(s) {dropped:?} not available ({names}); falling back to default device 0"
        );
        usable.push(0);
    } else {
        eprintln!(
            "warning: Vulkan device(s) {dropped:?} not available ({names}); continuing with {usable:?}"
        );
    }
    usable
}

/// Non-vulkan builds have no devices to filter against; ids are inert.
#[cfg(not(feature = "vulkan"))]
pub fn filter_gpu_devices(devices: &[i32]) -> Vec<i32> {
    devices.to_vec()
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

#[cfg(test)]
mod tests {
    use super::partition_gpu_devices;

    #[test]
    fn all_requested_devices_available() {
        let (usable, dropped) = partition_gpu_devices(&[0, 1], &[0, 1, 2]);
        assert_eq!(usable, vec![0, 1]);
        assert!(dropped.is_empty());
    }

    #[test]
    fn partially_available_drops_only_missing_ids() {
        let (usable, dropped) = partition_gpu_devices(&[0, 2], &[0, 1]);
        assert_eq!(usable, vec![0]);
        assert_eq!(dropped, vec![2]);
    }

    #[test]
    fn software_driver_sees_no_devices() {
        // ggml-vulkan never enumerates CPU-type Vulkan devices, so a
        // lavapipe-only machine hands the filter an empty available list and
        // every requested id must be dropped rather than crash the run.
        let (usable, dropped) = partition_gpu_devices(&[0], &[]);
        assert!(usable.is_empty());
        assert_eq!(dropped, vec![0]);
    }

    #[test]
    fn negative_ids_are_dropped() {
        let (usable, dropped) = partition_gpu_devices(&[-1, 0], &[0]);
        assert_eq!(usable, vec![0]);
        assert_eq!(dropped, vec![-1]);
    }

    #[test]
    fn empty_request_is_empty() {
        let (usable, dropped) = partition_gpu_devices(&[], &[0, 1]);
        assert!(usable.is_empty());
        assert!(dropped.is_empty());
    }

    #[test]
    fn duplicate_ids_are_kept() {
        // load_models loads one context per entry; dedup is not the filter's job.
        let (usable, dropped) = partition_gpu_devices(&[0, 0], &[0]);
        assert_eq!(usable, vec![0, 0]);
        assert!(dropped.is_empty());
    }
}
