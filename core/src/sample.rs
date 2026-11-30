//! Pure PCM / time math. whisper wants 16 kHz mono `f32` in [-1,1].

use crate::chunk::Chunk;

pub const SAMPLE_RATE: u32 = 16_000;

pub fn i16_to_f32_sample(s: i16) -> f32 {
    (s as f32) / 32768.0
}

pub fn i16_slice_to_f32(samples: &[i16]) -> Vec<f32> {
    samples.iter().map(|&s| i16_to_f32_sample(s)).collect()
}

/// Little-endian `f32` bytes to `f32` vec. Trailing partial (< 4 bytes) is ignored.
pub fn f32le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 4;
    (0..n)
        .map(|i| {
            f32::from_le_bytes([
                bytes[4 * i],
                bytes[4 * i + 1],
                bytes[4 * i + 2],
                bytes[4 * i + 3],
            ])
        })
        .collect()
}

/// Seconds -> sample index. Round half away from zero, saturating to [0, usize::MAX].
/// NaN / negative -> 0. `sample_rate == 0` -> 0.
pub fn seconds_to_sample(seconds: f64, sample_rate: u32) -> usize {
    if sample_rate == 0 || !seconds.is_finite() || seconds < 0.0 {
        return 0;
    }
    let x = (seconds * sample_rate as f64).round();
    if x >= (usize::MAX as f64) {
        usize::MAX
    } else {
        x as usize
    }
}

pub fn sample_to_seconds(sample: usize, sample_rate: u32) -> f64 {
    if sample_rate == 0 {
        0.0
    } else {
        sample as f64 / sample_rate as f64
    }
}

pub fn duration_seconds(num_samples: usize, sample_rate: u32) -> f64 {
    sample_to_seconds(num_samples, sample_rate)
}

/// Sample index range [s0, s1) for a chunk, clamped to `total_samples`. s1 >= s0.
pub fn chunk_sample_range(chunk: Chunk, total_samples: usize, sample_rate: u32) -> (usize, usize) {
    let s0 = seconds_to_sample(chunk.start_seconds, sample_rate).min(total_samples);
    let s1 = seconds_to_sample(chunk.start_seconds + chunk.length_seconds, sample_rate)
        .min(total_samples);
    let s1 = s1.max(s0);
    (s0, s1)
}

pub fn slice_samples(samples: &[f32], range: (usize, usize)) -> &[f32] {
    let len = samples.len();
    let (a, b) = range;
    let a = a.min(len);
    let b = b.min(len);
    if a >= b { &[] } else { &samples[a..b] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn i16_bounds() {
        assert_eq!(i16_to_f32_sample(0), 0.0);
        assert_eq!(i16_to_f32_sample(i16::MIN), -1.0);
        assert!((i16_to_f32_sample(i16::MAX) - 32767.0 / 32768.0).abs() < 1e-7);
        assert!((i16_to_f32_sample(-16384) - (-0.5)).abs() < 1e-7);
    }

    #[test]
    fn i16_slice() {
        assert_eq!(i16_slice_to_f32(&[]), Vec::<f32>::new());
        assert_eq!(
            i16_slice_to_f32(&[0, -32768, 32767]),
            vec![0.0, -1.0, 32767.0 / 32768.0]
        );
    }

    #[test]
    fn f32le() {
        let b: Vec<u8> = [1.0f32, -0.5, 2.0]
            .iter()
            .flat_map(|x| x.to_le_bytes().into_iter())
            .collect();
        let v = f32le_bytes_to_f32(&b);
        assert_eq!(v, vec![1.0, -0.5, 2.0]);
        // trailing partial ignored
        assert_eq!(f32le_bytes_to_f32(&[1, 0, 0]), Vec::<f32>::new());
        assert_eq!(f32le_bytes_to_f32(&[]), Vec::<f32>::new());
    }

    #[test]
    fn seconds_to_sample_rounding() {
        assert_eq!(seconds_to_sample(0.0, 16000), 0);
        assert_eq!(seconds_to_sample(0.5, 1), 1); // 0.5 -> round away from zero = 1
        assert_eq!(seconds_to_sample(0.0, 16000), 0);
        assert_eq!(seconds_to_sample(10.0, 16000), 160000);
        assert_eq!(seconds_to_sample(-1.0, 16000), 0);
        assert_eq!(seconds_to_sample(f64::NAN, 16000), 0);
        assert_eq!(seconds_to_sample(1.0, 0), 0);
    }

    #[test]
    fn sample_to_seconds_works() {
        assert!((sample_to_seconds(16000, 16000) - 1.0).abs() < 1e-9);
        assert_eq!(sample_to_seconds(16000, 0), 0.0);
    }

    #[test]
    fn range_clamped() {
        let ch = Chunk {
            start_seconds: 0.0,
            length_seconds: 30.0,
        };
        // plenty of samples: full 30s maps to 480000
        assert_eq!(chunk_sample_range(ch, 500_000, 16000), (0, 480000));
        // total < chunk length: clamp to total
        assert_eq!(chunk_sample_range(ch, 50, 16000), (0, 50));
        // chunk beyond total: degenerate range at the end
        let ch2 = Chunk {
            start_seconds: 900.0,
            length_seconds: 30.0,
        };
        let r = chunk_sample_range(ch2, 100, 16000);
        assert_eq!(r, (100, 100));
    }

    #[test]
    fn slice_clamped() {
        let s = vec![0f32; 10];
        assert_eq!(slice_samples(&s, (2, 5)).len(), 3);
        assert_eq!(slice_samples(&s, (5, 2)).len(), 0);
        assert_eq!(slice_samples(&s, (8, 100)).len(), 2);
        assert_eq!(slice_samples(&s, (0, 0)).len(), 0);
    }

    proptest! {
        #[test]
        fn i16_in_unit_interval(s in i16::MIN..=i16::MAX) {
            let x = i16_to_f32_sample(s);
            prop_assert!((-1.0..=1.0).contains(&x));
            if s == i16::MIN { prop_assert_eq!(x, -1.0); }
        }

        #[test]
        fn f32le_roundtrip(x in 0f32..1e9f32) {
            let bytes = x.to_le_bytes();
            let v = f32le_bytes_to_f32(&bytes);
            prop_assert_eq!(v, vec![x]);
        }

        #[test]
        fn range_bounds(start in 0f64..1e5, len in 0f64..1e5, total in 0usize..1_000_000) {
            let ch = Chunk { start_seconds: start, length_seconds: len };
            let (s0, s1) = chunk_sample_range(ch, total, 16000);
            prop_assert!(s0 <= s1);
            prop_assert!(s1 <= total);
        }

        #[test]
        fn slice_never_panics(a in 0usize..1000, b in 0usize..1000, n in 0usize..1000) {
            let s = vec![0f32; n];
            let sl = slice_samples(&s, (a, b));
            let lo = a.min(n);
            let hi = b.min(n);
            let want = hi.saturating_sub(lo);
            prop_assert_eq!(sl.len(), want);
        }

        #[test]
        fn duration_inverse(n in 0usize..1_000_000, sr in 1u32..48000) {
            let d = duration_seconds(n, sr);
            prop_assert!((d * sr as f64 - n as f64).abs() < 1e-6);
        }
    }
}
