use pith_protocol::{bitmask_byte_len, BitmaskView, WireDType};

use crate::policy::{ChannelContext, PruningDecision, PruningPolicy};
use crate::tensor::{TensorError, TensorView};

/// Pack only the retained channels from `tensor` (as specified by `mask`) into `out`.
///
/// `out` is cleared and reused so steady-state UPF routing performs zero heap allocations.
pub fn pack_pruned_tensor(
    tensor: &TensorView<'_>,
    mask: BitmaskView<'_>,
    out: &mut Vec<u8>,
) -> usize {
    let n_batch = tensor.batch();
    let channels = tensor.channels();
    let stride = tensor.channel_stride_bytes();
    let retained = mask.count_retained();
    let total_bytes = n_batch * retained * stride;

    out.clear();
    out.reserve(total_bytes);

    for n in 0..n_batch {
        let batch_base = n * channels * stride;
        for c in mask.iter_retained() {
            let start = batch_base + c * stride;
            out.extend_from_slice(&tensor.data[start..start + stride]);
        }
    }

    total_bytes
}

/// Reconstruct a dense `[N, C, H, W]` tensor at the egress edge by zero-filling pruned channels
/// and scattering retained channel slices back to their original indices.
pub fn reconstruct_tensor(
    sparse_payload: &[u8],
    shape: [usize; 4],
    dtype: WireDType,
    mask: BitmaskView<'_>,
    out: &mut Vec<u8>,
) -> Result<(), TensorError> {
    let [n_batch, channels, h, w] = shape;
    let stride = h * w * dtype.elem_size();
    let retained = mask.count_retained();
    let expected_sparse = n_batch * retained * stride;

    if sparse_payload.len() != expected_sparse {
        return Err(TensorError::SparsePayloadMismatch {
            expected: expected_sparse,
            got: sparse_payload.len(),
            retained,
        });
    }

    let dense_bytes = n_batch * channels * stride;
    out.clear();
    out.resize(dense_bytes, 0u8);

    let mut src_offset = 0usize;
    for n in 0..n_batch {
        let batch_base = n * channels * stride;
        for c in mask.iter_retained() {
            let dst_start = batch_base + c * stride;
            out[dst_start..dst_start + stride]
                .copy_from_slice(&sparse_payload[src_offset..src_offset + stride]);
            src_offset += stride;
        }
    }

    Ok(())
}

/// Reconstruct a dense `[N, C, H, W]` FP16/FP32 tensor at the egress edge using **BatchNorm /
/// Per-Channel Mean-Shift Compensation**: pruned channels are filled with their calibrated offline
/// channel mean `channel_means[c]` instead of `0.0`, preventing downstream BatchNorm covariate shift
/// under 60–85% deep-fade pruning.
pub fn reconstruct_tensor_mean_compensated(
    sparse_payload: &[u8],
    shape: [usize; 4],
    dtype: WireDType,
    mask: BitmaskView<'_>,
    channel_means: &[f32],
    out: &mut Vec<u8>,
) -> Result<(), TensorError> {
    reconstruct_tensor(sparse_payload, shape, dtype, mask, out)?;
    let [n_batch, channels, h, w] = shape;
    let stride = h * w * dtype.elem_size();

    for n in 0..n_batch {
        let batch_base = n * channels * stride;
        for (c, &mu) in channel_means.iter().take(channels).enumerate() {
            if mask.is_retained(c) || mu == 0.0 {
                continue;
            }
            let dst = &mut out[batch_base + c * stride..batch_base + (c + 1) * stride];
            match dtype {
                WireDType::F16 => {
                    let b = half::f16::from_f32(mu).to_le_bytes();
                    for slot in dst.as_chunks_mut::<2>().0 {
                        *slot = b;
                    }
                }
                WireDType::F32 => {
                    let b = mu.to_le_bytes();
                    for slot in dst.as_chunks_mut::<4>().0 {
                        *slot = b;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Fault-tolerant egress reconstruction for noisy 6G wireless links where residual bit flips
/// survive FEC in `mask` (causing `popcount(mask)` to differ from the transmitted channel count).
/// Never fails on payload-length mismatch: decodes up to the available bytes and fills remaining
/// or pruned channels with `channel_means` (BatchNorm mean-shift compensation) or zero.
pub fn reconstruct_tensor_tolerant(
    sparse_payload: &[u8],
    shape: [usize; 4],
    dtype: WireDType,
    mask: BitmaskView<'_>,
    channel_means: Option<&[f32]>,
    out: &mut Vec<u8>,
) {
    let [n_batch, channels, h, w] = shape;
    let stride = h * w * dtype.elem_size();
    let dense_bytes = n_batch * channels * stride;
    out.clear();
    out.resize(dense_bytes, 0u8);

    if let Some(means) = channel_means {
        for n in 0..n_batch {
            let batch_base = n * channels * stride;
            for (c, &mu) in means.iter().take(channels).enumerate() {
                if mu == 0.0 {
                    continue;
                }
                let dst = &mut out[batch_base + c * stride..batch_base + (c + 1) * stride];
                match dtype {
                    WireDType::F16 => {
                        let b = half::f16::from_f32(mu).to_le_bytes();
                        for slot in dst.as_chunks_mut::<2>().0 {
                            *slot = b;
                        }
                    }
                    WireDType::F32 => {
                        let b = mu.to_le_bytes();
                        for slot in dst.as_chunks_mut::<4>().0 {
                            *slot = b;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut src_offset = 0usize;
    for n in 0..n_batch {
        let batch_base = n * channels * stride;
        for c in mask.iter_retained() {
            if src_offset + stride > sparse_payload.len() {
                break;
            }
            let dst_start = batch_base + c * stride;
            out[dst_start..dst_start + stride]
                .copy_from_slice(&sparse_payload[src_offset..src_offset + stride]);
            src_offset += stride;
        }
    }
}

/// Execute full `PareUPF` channel scoring, bitmask generation, and sparse packing in one step.
pub fn prune_and_pack(
    policy: &dyn PruningPolicy,
    tensor: &TensorView<'_>,
    ctx: &ChannelContext<'_>,
    mask_out: &mut Vec<u8>,
    payload_out: &mut Vec<u8>,
) -> Result<PruningDecision, TensorError> {
    let channels = tensor.channels();
    let need_mask_bytes = bitmask_byte_len(channels);
    mask_out.resize(need_mask_bytes, 0u8);

    let decision = policy.select_channels(tensor, ctx, mask_out);
    let view = BitmaskView::new(mask_out, channels);
    pack_pruned_tensor(tensor, view, payload_out);

    Ok(decision)
}
