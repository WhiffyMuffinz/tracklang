//! In-process media decoding via ffmpeg-the-third; no external ffmpeg/ffprobe.
//! Each worker opens its own input, decoder and resampler, so nothing mutable is shared.
//! Output is 16 kHz mono `f32` PCM in [-1,1].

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

/// Decode one audio track to 16 kHz mono f32, opening its own input. Selects the stream by
/// `meta.stream_index` and returns samples plus the source channel count and sample rate
/// (before resampling) so the caller can fill in `TrackMeta`.
pub fn decode_track(input: &Path, meta: &TrackMeta) -> Result<(Vec<f32>, u16, u32)> {
    let mut ictx =
        ffmpeg::format::input(input).with_context(|| format!("open input {}", input.display()))?;

    let stream_index = meta.stream_index;
    let stream = ictx
        .stream(stream_index)
        .with_context(|| format!("no stream {stream_index}"))?;

    // One intra-frame thread per decoder; parallelism comes from workers (-j), not the
    // codec context, which keeps decoding deterministic and cheap per worker.
    let mut codec_ctx = ffmpeg::codec::context::Context::from_parameters(stream.parameters())
        .context("codec context from stream parameters")?;
    codec_ctx.set_threading(threading::Config {
        kind: threading::Type::Frame,
        count: 1,
    });

    let mut decoder = codec_ctx.decoder().audio().context("open audio decoder")?;

    // The layout may be unknown until the first frame; synthesize one from the channel
    // count when empty so swresample can map it.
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
    let out_layout_mask = out_layout.mask().unwrap();
    let out_rate = SAMPLE_RATE;

    // For simple integer/float decoder outputs, mix channels here with the
    // ffmpeg-CLI-equivalent weights and resample mono to 16 kHz. That keeps the
    // mix independent of libswresample's default rematrix, which differs from
    // what the ffmpeg CLI applies for `-ac 1` (and what whisper-langdet.js
    // measured through). Formats we can't read safely fall back to letting
    // swresample downmix as before.
    let manual_downmix = matches!(
        in_format,
        ffmpeg::format::Sample::I16(_)
            | ffmpeg::format::Sample::I32(_)
            | ffmpeg::format::Sample::F32(_)
    );
    let weights = tracklang_core::downmix::downmix_weights(in_channels as usize);

    let (res_in_format, res_in_layout) = if manual_downmix {
        (out_format, out_layout.clone())
    } else {
        (in_format, in_layout)
    };
    let mut resampler = ffmpeg::software::resampling::Context::get2(
        res_in_format,
        res_in_layout,
        in_rate,
        out_format,
        out_layout,
        out_rate,
    )
    .context("create resampler")?;

    let mut samples: Vec<f32> = Vec::new();
    // `Audio` derefs to `Frame`, so the same buffer works for `receive_frame`.
    let mut decoded = ffmpeg::frame::Audio::empty();
    // Staging frame for the manual downmix: one mono float plane per decoded frame.
    let mut mono = ffmpeg::frame::Audio::empty();
    // Per-channel float scratch, reused across frames (ch * samples floats).
    let mut scratch: Vec<f32> = Vec::new();

    macro_rules! drain_frames {
        () => {
            loop {
                match decoder.receive_frame(&mut decoded) {
                    Ok(()) => {
                        let resample_src: &ffmpeg::frame::Audio = if manual_downmix {
                            mix_to_mono(&mut mono, &decoded, &weights, &mut scratch)
                                .context("downmix frame")?;
                            &mono
                        } else {
                            &decoded
                        };

                        // A fresh output frame with room for the whole expected
                        // output, every call. Do not reuse one frame across
                        // calls: `swr_convert_frame` treats an attached output
                        // frame's `nb_samples` as a hard per-call limit, and the
                        // wrapper only refills it while the frame is empty, so a
                        // reused frame stays stuck at the sample count of the
                        // first write. That silently truncated the stream on
                        // FFmpeg 6.x (41031 of 48000 samples for the 5.1
                        // fixture) while newer FFmpeg tolerates it. The capacity
                        // is the expected output, rounded up, plus 64 samples of
                        // slack; anything that does not fit now stays buffered
                        // inside swr and comes out in the tail drain below.
                        let cap = (resample_src.samples() * SAMPLE_RATE as usize)
                            .div_ceil(in_rate as usize)
                            + 64;
                        let mut resampled =
                            ffmpeg::frame::Audio::new(out_format, cap, out_layout_mask);
                        resampler
                            .run(resample_src, &mut resampled)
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

    match decoder.send_eof() {
        Ok(()) => {}
        Err(ffmpeg::Error::Eof) => {} // some codecs report eof on send_eof
        Err(e) => return Err(anyhow::anyhow!(e)).context("send_eof"),
    }
    drain_frames!();

    // Drain the resampler tail with the canonical swr_convert(s, out, cap,
    // NULL, 0) loop, the same refresh the ffmpeg CLI uses. The wrapper's
    // `flush()` routes through `swr_convert_frame(NULL)`, which never handed
    // back the buffered samples on FFmpeg 6.x, and its `delay()` probe counts
    // whole seconds, hiding sub-second latencies. Without this drain the
    // filter priming (about 16 output samples at 48 to 16 kHz) is lost.
    // Verified against FFmpeg 6.1 and 8.1: totals match the CLI's exactly.
    const DRAIN_CAP: libc::c_int = SAMPLE_RATE as libc::c_int; // 1 s of output; the loop covers more
    let mut tail = ffmpeg::frame::Audio::new(out_format, DRAIN_CAP as usize, out_layout_mask);
    let tail_ptr: *mut u8 = tail.data(0).as_ptr() as *mut u8;
    let mut tail_ptrs = [tail_ptr];
    loop {
        let n = unsafe {
            ffmpeg::ffi::swr_convert(
                resampler.as_mut_ptr(),
                tail_ptrs.as_mut_ptr(),
                DRAIN_CAP,
                std::ptr::null_mut(),
                0,
            )
        };
        if n < 0 {
            return Err(anyhow::anyhow!(ffmpeg::Error::from(n)))
                .context("drain the resampler tail");
        }
        if n == 0 {
            break;
        }
        tail.set_samples(n as usize);
        append_f32_mono(&mut samples, &tail);
    }

    Ok((samples, in_channels, in_rate))
}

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

/// Mix one decoded multi-channel frame into `dest` (a stereo-free mono F32
/// frame whose geometry is set here), using `weights` per channel, matching
/// the ffmpeg CLI's `-ac 1` coefficients (see `tracklang_core::downmix`).
///
/// `scratch` holds `weights.len() * samples` floats (per-channel float views of
/// the source) and is reused across frames. Zero-weight channels (e.g. LFE)
/// are skipped.
fn mix_to_mono(
    dest: &mut ffmpeg::frame::Audio,
    src: &ffmpeg::frame::Audio,
    weights: &[f64],
    scratch: &mut Vec<f32>,
) -> Result<()> {
    let n = src.samples();
    let src_channels = src.ch_layout().channels() as usize;
    anyhow::ensure!(
        src_channels == weights.len(),
        "frame has {src_channels} channels but the downmix weights cover {}",
        weights.len()
    );

    // A frame that still owns a buffer keeps it on av_frame_get_buffer: the
    // old allocation is NOT resized. Unref first so the geometry set below
    // (which changes with the decoded frame size) gets a matching buffer.
    // Without this, a shrinking frame leaves an oversized buffer (harmless)
    // but a growing frame writes past the old allocation (heap corruption).
    unsafe { ffmpeg::ffi::av_frame_unref(dest.as_mut_ptr()) };
    dest.set_ch_layout(ffmpeg::ChannelLayout::MONO.to_owned());
    dest.set_format(ffmpeg::format::Sample::F32(
        ffmpeg::format::sample::Type::Packed,
    ));
    dest.set_rate(src.rate());
    dest.set_samples(n);
    let r = unsafe { ffmpeg::ffi::av_frame_get_buffer(dest.as_mut_ptr(), 0) };
    anyhow::ensure!(r >= 0, "allocating the mono staging frame failed ({r})");
    anyhow::ensure!(
        dest.data(0).len() >= n * std::mem::size_of::<f32>(),
        "mono staging frame too small: {} bytes for {n} samples",
        dest.data(0).len()
    );

    scratch.clear();
    scratch.resize(src_channels * n, 0.0);
    for c in 0..src_channels {
        fill_channel_f32(src, c, &mut scratch[c * n..(c + 1) * n])?;
    }

    let dst =
        unsafe { std::slice::from_raw_parts_mut(dest.data_mut(0).as_mut_ptr() as *mut f32, n) };
    for s in 0..n {
        let mut acc = 0.0f32;
        for (c, w) in weights.iter().enumerate() {
            if *w != 0.0 {
                acc += (*w as f32) * scratch[c * n + s];
            }
        }
        dst[s] = acc;
    }
    Ok(())
}

/// Convert source channel `c` of `src` to floats in [-1, 1], written to `out`
/// (length = frame sample count). Supports the s16/s32/f32 formats that
/// `decode_track` routes here; anything else panics at the plane-type check.
fn fill_channel_f32(src: &ffmpeg::frame::Audio, c: usize, out: &mut [f32]) -> Result<()> {
    let fmt = src.format();
    let n = out.len();
    if src.is_planar() {
        match fmt {
            ffmpeg::format::Sample::I16(_) => {
                let plane = src.plane::<i16>(c);
                for (o, x) in out.iter_mut().zip(plane) {
                    *o = *x as f32 / 32768.0;
                }
            }
            ffmpeg::format::Sample::I32(_) => {
                let plane = src.plane::<i32>(c);
                for (o, x) in out.iter_mut().zip(plane) {
                    *o = *x as f32 / 2147483648.0;
                }
            }
            ffmpeg::format::Sample::F32(_) => {
                let plane = src.plane::<f32>(c);
                out.copy_from_slice(&plane[..n]);
            }
            other => anyhow::bail!("unsupported planar sample format {}", other.name()),
        }
    } else {
        match fmt {
            ffmpeg::format::Sample::I16(_) => {
                let bytes = src.data(0);
                let whole = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const i16, bytes.len() / 2)
                };
                let ch = src.ch_layout().channels() as usize;
                for i in 0..n {
                    out[i] = whole[i * ch + c] as f32 / 32768.0;
                }
            }
            ffmpeg::format::Sample::I32(_) => {
                let bytes = src.data(0);
                let whole = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const i32, bytes.len() / 4)
                };
                let ch = src.ch_layout().channels() as usize;
                for i in 0..n {
                    out[i] = whole[i * ch + c] as f32 / 2147483648.0;
                }
            }
            ffmpeg::format::Sample::F32(_) => {
                let bytes = src.data(0);
                let whole = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4)
                };
                let ch = src.ch_layout().channels() as usize;
                for i in 0..n {
                    out[i] = whole[i * ch + c];
                }
            }
            other => anyhow::bail!("unsupported packed sample format {}", other.name()),
        }
    }
    Ok(())
}
