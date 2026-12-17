#![forbid(unsafe_code)]

pub mod codec;
pub mod policy;
pub mod rd;
pub mod tensor;

pub use codec::{
    pack_pruned_tensor, prune_and_pack, reconstruct_tensor, reconstruct_tensor_mean_compensated,
    reconstruct_tensor_tolerant,
};
pub use policy::{
    ChannelContext, MagnitudePruner, PruningDecision, PruningPolicy, SensitivityPruner,
    SnrAdaptivePruner,
};
pub use rd::{
    pack_pruned_f16_as_int8, reconstruct_int8_to_f16, reconstruct_int8_to_f16_tolerant,
    LagrangianRdPruner, RdOperatingPoint,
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

    #[test]
    fn lagrangian_rd_int8_and_mean_shift_compensation_reduce_mse() {
        let shape = [1, 32, 8, 8];
        // Create non-zero-mean activations (mean = 1.5 + 0.05*ch) like post-ReLU ResNet maps
        let mut raw = Vec::with_capacity(32 * 64 * 2);
        let mut means = Vec::with_capacity(32);
        for ch in 0..32 {
            let mu = 1.5 + (ch as f32) * 0.05;
            means.push(mu);
            for s in 0..64 {
                let jitter = ((s as f32) - 31.5) * 0.002;
                raw.extend_from_slice(&f16::from_f32(mu + jitter).to_le_bytes());
            }
        }
        let view = TensorView::new(&raw, shape, WireDType::F16).unwrap();

        let rd = LagrangianRdPruner::default();
        let low_snr_ctx = ChannelContext {
            snr_db: 2.0,
            target_bit_budget_bytes: Some(1_024),
            accuracy_floor: 0.85,
            deadline_us: 500,
            sensitivity_weights: None,
        };
        let op = rd.solve_operating_point(&view, &low_snr_ctx);
        assert_eq!(
            op.wire_dtype,
            WireDType::I8,
            "tight bit-budget at 2 dB should pick INT8 quantization"
        );

        let mut mask = vec![0u8; 4];
        let dec = rd.select_channels(&view, &low_snr_ctx, &mut mask);
        let mask_view = BitmaskView::new(&mask, 32);

        let mut int8_packed = Vec::new();
        let bytes_written = pack_pruned_f16_as_int8(&view, mask_view, &mut int8_packed).unwrap();
        assert_eq!(bytes_written, dec.retained_channels * (2 + 64));

        // Compare naive zero-fill vs BatchNorm mean-shift compensation MSE
        let mut recon_zero = Vec::new();
        let mut recon_mean = Vec::new();
        reconstruct_int8_to_f16(&int8_packed, shape, mask_view, None, &mut recon_zero).unwrap();
        reconstruct_int8_to_f16(
            &int8_packed,
            shape,
            mask_view,
            Some(&means),
            &mut recon_mean,
        )
        .unwrap();

        let mse = |a: &[u8], b: &[u8]| -> f64 {
            a.as_chunks::<2>()
                .0
                .iter()
                .zip(b.as_chunks::<2>().0.iter())
                .map(|(&x, &y)| {
                    let d = f16::from_le_bytes(x).to_f32() as f64
                        - f16::from_le_bytes(y).to_f32() as f64;
                    d * d
                })
                .sum::<f64>()
                / (a.len() / 2) as f64
        };
        let mse_zero = mse(&raw, &recon_zero);
        let mse_mean = mse(&raw, &recon_mean);
        assert!(
            mse_mean < mse_zero * 0.05,
            "mean-shift MSE ({mse_mean:.6}) should be >20x lower than zero-fill MSE ({mse_zero:.6})"
        );
    }
}
