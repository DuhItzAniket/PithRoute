use std::sync::OnceLock;

use half::f16;
use pith_protocol::WireDType;
use thiserror::Error;

/// Errors arising from tensor view validation or sparse packing/reconstruction.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum TensorError {
    #[error("tensor byte length mismatch: expected {expected} bytes for shape {shape:?} ({dtype:?}), got {got}")]
    ByteLenMismatch {
        expected: usize,
        got: usize,
        shape: [usize; 4],
        dtype: WireDType,
    },

    #[error("bitmask buffer too small: need at least {need} bytes for {channels} channels, got {got}")]
    MaskTooSmall {
        need: usize,
        got: usize,
        channels: usize,
    },

    #[error("sparse payload byte length mismatch: expected {expected} bytes for {retained} retained channels, got {got}")]
    SparsePayloadMismatch {
        expected: usize,
        got: usize,
        retained: usize,
    },
}

/// Zero-copy borrowed view of an NCHW latent feature tensor (`[N, C, H, W]`).
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub data: &'a [u8],
    pub shape: [usize; 4],
    pub dtype: WireDType,
}

impl<'a> TensorView<'a> {
    /// Construct a validated zero-copy `TensorView`.
    pub fn new(data: &'a [u8], shape: [usize; 4], dtype: WireDType) -> Result<Self, TensorError> {
        let expected = shape[0] * shape[1] * shape[2] * shape[3] * dtype.elem_size();
        if data.len() != expected {
            return Err(TensorError::ByteLenMismatch {
                expected,
                got: data.len(),
                shape,
                dtype,
            });
        }
        Ok(Self { data, shape, dtype })
    }

    #[inline]
    pub const fn batch(&self) -> usize {
        self.shape[0]
    }

    #[inline]
    pub const fn channels(&self) -> usize {
        self.shape[1]
    }

    #[inline]
    pub const fn spatial_elems(&self) -> usize {
        self.shape[2] * self.shape[3]
    }

    #[inline]
    pub const fn channel_stride_bytes(&self) -> usize {
        self.spatial_elems() * self.dtype.elem_size()
    }

    /// Borrow the raw bytes for batch `n`, channel `c`.
    #[inline]
    pub fn channel_bytes(&self, n: usize, c: usize) -> &'a [u8] {
        let stride = self.channel_stride_bytes();
        let idx = (n * self.channels() + c) * stride;
        &self.data[idx..idx + stride]
    }

    /// Compute per-channel squared L2 energy (`||x_c||_2^2`) across batch and spatial dims,
    /// writing into `scores_out[0..C]`.
    pub fn compute_channel_l2_energy(&self, scores_out: &mut [f32]) {
        let n_batch = self.batch();
        let channels = self.channels();
        let stride = self.channel_stride_bytes();
        debug_assert!(scores_out.len() >= channels);

        scores_out[..channels].fill(0.0);

        match self.dtype {
            WireDType::F32 => {
                for n in 0..n_batch {
                    let batch_offset = n * channels * stride;
                    for (c, score) in scores_out[..channels].iter_mut().enumerate() {
                        let start = batch_offset + c * stride;
                        let slice = &self.data[start..start + stride];
                        *score += sum_sq_f32_le(slice);
                    }
                }
            }
            WireDType::F16 => {
                let lut = f16_sq_lut();
                for n in 0..n_batch {
                    let batch_offset = n * channels * stride;
                    for (c, score) in scores_out[..channels].iter_mut().enumerate() {
                        let start = batch_offset + c * stride;
                        let slice = &self.data[start..start + stride];
                        *score += sum_sq_f16_le(slice, lut);
                    }
                }
            }
            WireDType::BF16 => {
                for n in 0..n_batch {
                    let batch_offset = n * channels * stride;
                    for (c, score) in scores_out[..channels].iter_mut().enumerate() {
                        let start = batch_offset + c * stride;
                        let slice = &self.data[start..start + stride];
                        *score += sum_sq_bf16_le(slice);
                    }
                }
            }
            WireDType::I8 => {
                for n in 0..n_batch {
                    let batch_offset = n * channels * stride;
                    for (c, score) in scores_out[..channels].iter_mut().enumerate() {
                        let start = batch_offset + c * stride;
                        let slice = &self.data[start..start + stride];
                        let mut acc = 0i32;
                        for &b in slice {
                            let v = b as i8 as i32;
                            acc += v * v;
                        }
                        *score += acc as f32;
                    }
                }
            }
        }
    }
}

/// 4-way unrolled sum of squares for little-endian FP32 byte slices (auto-vectorizes to AVX2/FMA).
#[inline]
fn sum_sq_f32_le(bytes: &[u8]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let mut chunks = bytes.chunks_exact(16);
    for chunk in &mut chunks {
        let v0 = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let v1 = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let v2 = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let v3 = f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        acc0 += v0 * v0;
        acc1 += v1 * v1;
        acc2 += v2 * v2;
        acc3 += v3 * v3;
    }

    for tail in chunks.remainder().chunks_exact(4) {
        let v = f32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
        acc0 += v * v;
    }

    (acc0 + acc1) + (acc2 + acc3)
}

/// Precomputed 32,768-entry IEEE-754 FP16 squared-magnitude lookup table (128 KiB, L2-resident).
/// Sign bit is masked off (`bits & 0x7FFF`) since `(-x)^2 == x^2`.
fn f16_sq_lut() -> &'static [f32; 32768] {
    static LUT: OnceLock<Box<[f32; 32768]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![0.0f32; 32768].into_boxed_slice();
        for (bits, slot) in table.iter_mut().enumerate() {
            let v = f16::from_bits(bits as u16).to_f32();
            *slot = if v.is_finite() { v * v } else { 0.0 };
        }
        table.try_into().expect("exact length 32768")
    })
}

#[inline]
fn sum_sq_f16_le(bytes: &[u8], lut: &[f32; 32768]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let i0 = (u16::from_le_bytes([chunk[0], chunk[1]]) & 0x7FFF) as usize;
        let i1 = (u16::from_le_bytes([chunk[2], chunk[3]]) & 0x7FFF) as usize;
        let i2 = (u16::from_le_bytes([chunk[4], chunk[5]]) & 0x7FFF) as usize;
        let i3 = (u16::from_le_bytes([chunk[6], chunk[7]]) & 0x7FFF) as usize;
        acc0 += lut[i0];
        acc1 += lut[i1];
        acc2 += lut[i2];
        acc3 += lut[i3];
    }

    for tail in chunks.remainder().chunks_exact(2) {
        let idx = (u16::from_le_bytes([tail[0], tail[1]]) & 0x7FFF) as usize;
        acc0 += lut[idx];
    }

    (acc0 + acc1) + (acc2 + acc3)
}

#[inline]
fn sum_sq_bf16_le(bytes: &[u8]) -> f32 {
    let mut acc = 0.0f32;
    for pair in bytes.chunks_exact(2) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]) as u32;
        let v = f32::from_bits(bits << 16);
        acc += v * v;
    }
    acc
}
