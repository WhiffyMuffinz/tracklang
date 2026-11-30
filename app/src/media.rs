//! In-process media decoding via ffmpeg-the-third. No external ffmpeg/ffprobe.
//!
//! Every worker opens its OWN `Input`, demuxer, decoder and resampler. Nothing
//! mutable is shared across threads. Output is 16 kHz mono `f32` PCM in [-1,1].

use std::path::Path;

use anyhow::{Context as _, Result};
use ffmpeg_the_third as ffmpeg;
use ffmpeg_the_third::codec::threading;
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

        // Best-effort codec name for display; precise values come from the decoder.
        let codec = params.id().name().to_string();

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
            stream_index: stream.index(),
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

fn is_again(e: &ffmpeg::Error) -> bool {
    matches!(e, ffmpeg::Error::Other { errno } if *errno == libc::EAGAIN)
}

/// Decode one full audio track to 16 kHz mono f32. Opens its own `Input`.
///
/// `meta.stream_index` selects the stream. Returns the decoded samples plus the
/// source channel count and sample rate (the container's, before resampling to
/// 16 kHz mono) so the caller can fill in `TrackMeta`. Output length / SAMPLE_RATE = exact duration.
pub fn decode_track(input: &Path, meta: &TrackMeta) -> Result<(Vec<f32>, u16, u32)> {
    let mut ictx =
        ffmpeg::format::input(input).with_context(|| format!("open input {}", input.display()))?;

    let stream_index = meta.stream_index;
    let stream = ictx
        .stream(stream_index)
        .with_context(|| format!("no stream {stream_index}"))?;

    // Per-decoder intra-frame threads = 1. Parallelism is across workers (-j), not
    // inside a single codec context, so decoding stays deterministic and cheap per worker.
    let mut codec_ctx = ffmpeg::codec::context::Context::from_parameters(stream.parameters())
        .context("codec context from stream parameters")?;
    codec_ctx.set_threading(threading::Config {
        kind: threading::Type::Frame,
        count: 1,
    });

    let mut decoder = codec_ctx.decoder().audio().context("open audio decoder")?;

    // Input format/layout may be unknown until the first frame decodes; if the layout is
    // empty, synthesize a standard layout from the channel count so swresample can map it.
    let in_format = decoder.format();
    let in_layout = {
        let l = decoder.ch_layout();
        if l.channels() == 0 {
            ffmpeg::ChannelLayout::default_for_channels(1)
        } else {
            l
        }
    };
    // Report the source (container) channel count and sample rate, not the resampled ones.
    let in_channels = in_layout.channels() as u16;
    let in_rate = decoder.rate();

    let out_format = ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed);
    let out_layout = ffmpeg::ChannelLayout::MONO.to_owned();
    let out_rate = SAMPLE_RATE;

    let mut resampler = ffmpeg::software::resampling::Context::get2(
        in_format, in_layout, in_rate, out_format, out_layout, out_rate,
    )
    .context("create resampler")?;

    let mut samples: Vec<f32> = Vec::new();
    // `Audio` derefs to `Frame`, so the same buffer works for `receive_frame` and `run`.
    let mut decoded = ffmpeg::frame::Audio::empty();
    let mut resampled = ffmpeg::frame::Audio::empty();

    // Drain any buffered decoded frames through the resampler.
    macro_rules! drain_frames {
        () => {
            loop {
                match decoder.receive_frame(&mut decoded) {
                    Ok(()) => {
                        resampler
                            .run(&decoded, &mut resampled)
                            .context("resampler.run")?;
                        append_f32_mono(&mut samples, &resampled);
                    }
                    Err(e) if is_again(&e) => break,
                    Err(ffmpeg::Error::Eof) => break,
                    Err(e) => return Err(anyhow::anyhow!(e)).context("receive_frame"),
                }
            }
        };
    }

    for item in ictx.packets() {
        let (_stream, packet) = item.context("read packet")?;
        if packet.stream() != stream_index {
            continue;
        }
        match decoder.send_packet(&packet) {
            Ok(()) => {}
            Err(e) if is_again(&e) => {
                drain_frames!();
                decoder
                    .send_packet(&packet)
                    .context("send_packet after drain")?;
            }
            Err(e) => return Err(anyhow::anyhow!(e)).context("send_packet"),
        }
        drain_frames!();
    }

    // Drain the decoder.
    match decoder.send_eof() {
        Ok(()) => {}
        Err(ffmpeg::Error::Eof) => {} // some codecs report eof on send_eof
        Err(e) => return Err(anyhow::anyhow!(e)).context("send_eof"),
    }
    drain_frames!();

    // Drain the resampler tail (samples buffered inside swr).
    loop {
        match resampler.flush(&mut resampled) {
            Ok(Some(_delay)) => {
                if resampled.samples() == 0 {
                    break;
                }
                append_f32_mono(&mut samples, &resampled);
            }
            Ok(None) => break,
            Err(e) => return Err(anyhow::anyhow!(e)).context("resampler.flush"),
        }
    }

    Ok((samples, in_channels, in_rate))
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
