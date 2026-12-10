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
