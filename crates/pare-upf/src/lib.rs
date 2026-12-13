pub mod codec;
pub mod policy;
pub mod tensor;

pub use codec::{pack_pruned_tensor, prune_and_pack, reconstruct_tensor};
pub use policy::{
    ChannelContext, MagnitudePruner, PruningDecision, PruningPolicy, SensitivityPruner,
    SnrAdaptivePruner,
};
pub use tensor::{TensorError, TensorView};

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    use pith_protocol::{BitmaskView, WireDType};

    fn make_fp32_tensor(shape: [usize; 4]) -> Vec<u8> {
        let [n, c, h, w] = shape;
        let mut buf = Vec::with_capacity(n * c * h * w * 4);
        for _ in 0..n {
            for ch in 0..c {
                // Channel energy increases monotonically with channel index
                let val = (ch + 1) as f32;
                for _ in 0..(h * w) {
                    buf.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        buf
    }

    fn make_fp16_tensor(shape: [usize; 4]) -> Vec<u8> {
        let [n, c, h, w] = shape;
        let mut buf = Vec::with_capacity(n * c * h * w * 2);
        for _ in 0..n {
            for ch in 0..c {
                let val = f16::from_f32((ch + 1) as f32 * 0.1);
                for _ in 0..(h * w) {
                    buf.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        buf
    }

    #[test]
    fn magnitude_pruner_keeps_highest_energy_channels_and_reconstructs() {
        let shape = [1, 16, 4, 4];
        let raw = make_fp32_tensor(shape);
        let view = TensorView::new(&raw, shape, WireDType::F32).unwrap();

        let pruner = MagnitudePruner::new(0.5); // keep top 8 of 16 (channels 8..16)
        let ctx = ChannelContext::default();
        let mut mask = Vec::new();
        let mut packed = Vec::new();

        let dec = prune_and_pack(&pruner, &view, &ctx, &mut mask, &mut packed).unwrap();
        assert_eq!(dec.retained_channels, 8);
        assert_eq!(packed.len(), 8 * 4 * 4 * 4);

        let mask_view = BitmaskView::new(&mask, shape[1]);
        for ch in 0..8 {
            assert!(!mask_view.is_retained(ch), "channel {ch} should be pruned");
        }
        for ch in 8..16 {
            assert!(mask_view.is_retained(ch), "channel {ch} should be retained");
        }

        let mut reconstructed = Vec::new();
        reconstruct_tensor(
            &packed,
            shape,
            WireDType::F32,
            mask_view,
            &mut reconstructed,
        )
        .unwrap();
        assert_eq!(reconstructed.len(), raw.len());

        // Pruned channels must be zero-filled; retained channels must match exactly
        let stride = 4 * 4 * 4;
        for ch in 0..8 {
            assert!(reconstructed[ch * stride..(ch + 1) * stride]
                .iter()
                .all(|&b| b == 0));
        }
        for ch in 8..16 {
            assert_eq!(
                &reconstructed[ch * stride..(ch + 1) * stride],
                &raw[ch * stride..(ch + 1) * stride]
            );
        }
    }

    #[test]
    fn snr_adaptive_pruner_is_monotonic_with_snr_and_handles_fp16() {
        let shape = [1, 256, 8, 8];
        let raw = make_fp16_tensor(shape);
        let view = TensorView::new(&raw, shape, WireDType::F16).unwrap();

        let pruner = SnrAdaptivePruner::default();
        let low_snr_ctx = ChannelContext {
            snr_db: -2.0,
            accuracy_floor: 0.70,
            ..Default::default()
        };
        let high_snr_ctx = ChannelContext {
            snr_db: 20.0,
            accuracy_floor: 0.70,
            ..Default::default()
        };

        let p_low = pruner.compute_pruning_ratio(&view, &low_snr_ctx);
        let p_high = pruner.compute_pruning_ratio(&view, &high_snr_ctx);
        assert!(
            p_low > p_high + 0.3,
            "low SNR ({p_low}) should prune significantly more than high SNR ({p_high})"
        );

        let mut mask = Vec::new();
        let mut packed = Vec::new();
        let dec = prune_and_pack(&pruner, &view, &low_snr_ctx, &mut mask, &mut packed).unwrap();
        assert!(dec.retained_channels < 256);
        assert_eq!(packed.len(), dec.retained_channels * 8 * 8 * 2);
    }
}
