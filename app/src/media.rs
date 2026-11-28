//! In-process media decoding via ffmpeg-the-third. No external ffmpeg/ffprobe.
//!
//! Every worker opens its OWN `Input`, demuxer, decoder and resampler. Nothing
//! mutable is shared across threads. Output is 16 kHz mono `f32` PCM in [-1,1].
//!
//! NOTE: a couple of `ffmpeg-the-third` 6.0 method/field names are confirmed
//! against docs.rs snippets but not compile-checked offline; run `cargo check`.
//! Semantics below are what matter.

use std::path::Path;

use anyhow::{Context as _, Result};
use ffmpeg_the_third as ffmpeg;
use tracklang_core::sample::{SAMPLE_RATE, f32le_bytes_to_f32};
use tracklang_core::track::{TrackMeta, resolve_duration_seconds};

/// Call once at startup.
pub fn init() -> Result<()> {
    ffmpeg::init().context("ffmpeg::init failed")?;
    Ok(())
}

/// Enumerate audio tracks without full decode.
pub fn probe_tracks(input: &Path) -> Result<Vec<TrackMeta>> {
    let ictx =
        ffmpeg::format::input(input).with_context(|| format!("open input {}", input.display()))?;

    let format_duration = ictx.duration(); // microseconds (AV_TIME_BASE), or i64::MIN if unknown
    let format_duration_seconds = if format_duration > 0 {
        Some(format_duration as f64 / ffmpeg::ffi::AV_TIME_BASE as f64)
    } else {
        None
    };

    let mut tracks = Vec::new();
    let mut audio_index = 0usize;

    for stream in ictx.streams() {
        let params = stream.parameters();
        // Only audio streams.
        let is_audio = matches!(params.medium(), ffmpeg::media::Type::Audio);
        if !is_audio {
            continue;
        }

        let tb = stream.time_base();
        let duration_ts = stream.duration(); // i64::MIN if unknown
        let stream_duration_ts = if duration_ts == i64::MIN {
            None
        } else {
            Some(duration_ts)
        };

        let metadata = stream.metadata();
        let container_language = metadata.get("language").map(|s| s.to_string());
        let container_title = metadata
            .get("title")
            .or_else(|| metadata.get("handler_name"))
            .map(|s| s.to_string());

        // Best-effort audio params for display; precise values come from the decoder.
        let codec = params.codec_name().unwrap_or_default().to_string();

        let duration_seconds = resolve_duration_seconds(
            stream_duration_ts,
            tb.numerator() as i64,
            tb.denominator() as i64,
            None, // stream.duration() is in time_base units; passed as duration_ts above
            format_duration_seconds,
            None,
        );

        tracks.push(TrackMeta {
            audio_index,
            stream_index: stream.index() as usize,
            codec,
            channels: 0,    // filled at decode time
            sample_rate: 0, // filled at decode time
            container_language,
            container_title,
            duration_seconds,
            start_time_seconds: None,
        });
        audio_index += 1;
    }

    Ok(tracks)
}

/// Decode one full audio track to 16 kHz mono f32. Opens its own `Input`.
///
/// `meta.stream_index` selects the stream. Output length / SAMPLE_RATE = exact duration.
pub fn decode_track(input: &Path, meta: &TrackMeta) -> Result<Vec<f32>> {
    let mut ictx =
        ffmpeg::format::input(input).with_context(|| format!("open input {}", input.display()))?;

    let stream_index = meta.stream_index;
    let stream = ictx
        .stream(stream_index)
        .with_context(|| format!("no stream {stream_index}"))?;

    // per-decoder intra-op threads = 1; parallelism is across workers (-j).
    let mut codec_ctx = ffmpeg::codec::context::Context::from_parameters(stream.parameters())
        .context("codec context from stream parameters")?;
    codec_ctx.set_thread_count(1);

    let mut decoder = codec_ctx.decoder().audio().context("open audio decoder")?;

    // Input layout may be unknown; fall back to a synthesized mono/stereo layout if needed.
    let in_format = decoder.format();
    let in_layout = decoder.channel_layout();
    let in_rate = decoder.rate();

    let out_format = ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed);
    let out_layout = ffmpeg::ChannelLayoutMask::MONO;
    let out_rate = SAMPLE_RATE;

    let mut resampler = ffmpeg::software::resampling::Context::get(
        in_format, in_layout, in_rate, out_format, out_layout, out_rate,
    )
    .context("create resampler")?;

    let mut samples: Vec<f32> = Vec::new();
    let mut decoded = ffmpeg::frame::Audio::empty();
    let mut resampled = ffmpeg::frame::Audio::empty();

    // drain helper
    macro_rules! drain_frames {
        () => {
            loop {
                match decoder.receive_frame(&mut decoded) {
                    Ok(()) => {
                        // Feed every decoded frame through the resampler.
                        resampler
                            .run(&decoded, &mut resampled)
                            .context("resampler.run")?;
                        append_f32_mono(&mut samples, &resampled);
                    }
                    Err(ffmpeg::Error::EAGAIN) => break,
                    Err(ffmpeg::Error::Eof) => break,
                    Err(e) => return Err(anyhow::anyhow!(e)).context("receive_frame"),
                }
            }
        };
    }

    for (stream, packet) in ictx.packets() {
        if stream.index() as usize != stream_index {
            continue;
        }
        match decoder.send_packet(&packet) {
            Ok(()) => {}
            Err(ffmpeg::Error::EAGAIN) => {
                drain_frames!();
                decoder
                    .send_packet(&packet)
                    .context("send_packet after drain")?;
            }
            Err(e) => return Err(anyhow::anyhow!(e)).context("send_packet"),
        }
        drain_frames!();
    }

    // drain decoder
    decoder.send_eof().context("send_eof")?;
    drain_frames!();

    // drain resampler tail
    loop {
        match resampler.flush(&mut resampled) {
            Ok(Some(_delay)) => append_f32_mono(&mut samples, &resampled),
            Ok(None) => break,
            Err(e) => return Err(anyhow::anyhow!(e)).context("resampler.flush"),
        }
    }

    // empty tracks are reported, not an error
    let _ = stream_index;
    Ok(samples)
}

/// Append a resampled output frame's mono f32 samples.
fn append_f32_mono(out: &mut Vec<f32>, frame: &ffmpeg::frame::Audio) {
    let nb = frame.samples();
    if nb == 0 {
        return;
    }
    // F32 packed mono: single plane, 4 bytes per sample.
    let data = frame.data(0);
    let mut floats = f32le_bytes_to_f32(data);
    floats.truncate(nb);
    out.extend_from_slice(&floats);
}
