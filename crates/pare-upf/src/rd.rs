use half::f16;
use pith_protocol::{BitmaskView, WireDType};

use crate::policy::{ChannelContext, PruningDecision, PruningPolicy};
use crate::tensor::{TensorError, TensorView};

/// Joint rate-distortion operating point selected by `LagrangianRdPruner`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RdOperatingPoint {
    /// Optimal pruning ratio `p in [0.0, 0.95]`.
    pub pruning_ratio: f32,
    /// Optimal wire quantization (`WireDType::F16` or `WireDType::I8`).
    pub wire_dtype: WireDType,
    /// Estimated normalized task distortion `D(p, q)`.
    pub estimated_distortion: f32,
    /// Estimated normalized wireless rate `R(p, q)` relative to full FP16.
    pub estimated_rate: f32,
}

/// Principled Lagrangian Rate-Distortion Optimizer (`min_{p, q} D(p, q) + lambda(SNR, budget) * R(p, q)`).
///
/// Models power-law semantic distortion `D(p, q) = alpha * p^beta + delta_q` calibrated against
/// Split ResNet-18 / ViT feature maps and jointly optimizes over channel pruning ratio `p` and
/// wire precision `q in {FP16, INT8}` under instantaneous Shannon slot capacity constraints.
#[derive(Debug, Clone, Copy)]
pub struct LagrangianRdPruner {
    /// Power-law distortion scale (`alpha > 0`).
    pub alpha: f32,
    /// Power-law distortion exponent (`beta > 1`, convex distortion in `p`).
    pub beta: f32,
    /// Additive distortion floor for symmetric per-channel INT8 quantization (`~0.004`).
    pub int8_quant_distortion: f32,
    /// Minimum SNR (dB) reference for Lagrange multiplier scaling.
    pub snr_ref_db: f32,
}

impl Default for LagrangianRdPruner {
    fn default() -> Self {
        Self {
            alpha: 0.42,
            beta: 2.15,
            int8_quant_distortion: 0.004,
            snr_ref_db: 12.0,
        }
    }
}

impl LagrangianRdPruner {
    /// Solve the joint discrete-continuous Lagrangian `min_{p, q} D(p, q) + lambda * R(p, q)`
    /// subject to hard slot bit-budget `B_t` and accuracy floor `A_min`.
    pub fn solve_operating_point(
        &self,
        tensor: &TensorView<'_>,
        ctx: &ChannelContext<'_>,
    ) -> RdOperatingPoint {
        let full_bytes = tensor.data.len().max(1) as f32;
        let max_dist = (1.0 - ctx.accuracy_floor.clamp(0.0, 0.99)).clamp(0.02, 0.60);

        // Channel scarcity shadow price lambda(SNR): increases sharply as SNR drops below snr_ref_db
        let snr_deficit = (self.snr_ref_db - ctx.snr_db).max(-6.0);
        let lambda = 0.08 * (0.24 * snr_deficit).exp();

        let candidates = [
            (WireDType::F16, 1.0f32, 0.0f32),
            (WireDType::I8, 0.52f32, self.int8_quant_distortion), // 1B/elem + 2B scale per 64-elem channel
        ];

        let mut best: Option<(f32, RdOperatingPoint)> = None;

        for (wire_dtype, rate_scale, q_dist) in candidates {
            // Unconstrained analytical optimum: d/dp [alpha * p^beta + lambda * (1 - p) * rate_scale] = 0
            // => alpha * beta * p^(beta - 1) = lambda * rate_scale
            let rhs = (lambda * rate_scale) / (self.alpha * self.beta).max(1e-6);
            let mut p = rhs.powf(1.0 / (self.beta - 1.0)).clamp(0.02, 0.92);

            // Accuracy floor bound: alpha * p^beta + q_dist <= max_dist (soft when budget forces more)
            if max_dist > q_dist {
                let p_acc_cap = ((max_dist - q_dist) / self.alpha)
                    .max(0.0)
                    .powf(1.0 / self.beta);
                p = p.min(p_acc_cap.clamp(0.05, 0.92));
            }

            // Hard Shannon slot bit-budget constraint: (1 - p) * rate_scale * full_bytes <= B_t
            if let Some(budget_bytes) = ctx.target_bit_budget_bytes {
                let eff_full = full_bytes * rate_scale;
                if (budget_bytes as f32) < eff_full {
                    let req_p = 1.0 - (budget_bytes as f32 / eff_full);
                    p = p.max(req_p.clamp(0.0, 0.96));
                }
            }

            let dist = self.alpha * p.powf(self.beta) + q_dist;
            let rate = (1.0 - p) * rate_scale;
            let cost = dist + lambda * rate;

            let pt = RdOperatingPoint {
                pruning_ratio: p,
                wire_dtype,
                estimated_distortion: dist,
                estimated_rate: rate,
            };

            if best.is_none_or(|(best_cost, _)| cost < best_cost) {
                best = Some((cost, pt));
            }
        }

        best.unwrap().1
    }
}

impl PruningPolicy for LagrangianRdPruner {
    fn name(&self) -> &'static str {
        "lagrangian-rd"
    }

    fn policy_id(&self) -> u8 {
        4
    }

    fn compute_pruning_ratio(&self, tensor: &TensorView<'_>, ctx: &ChannelContext<'_>) -> f32 {
        self.solve_operating_point(tensor, ctx).pruning_ratio
    }

    fn select_channels(
        &self,
        tensor: &TensorView<'_>,
        ctx: &ChannelContext<'_>,
        mask_out: &mut [u8],
    ) -> PruningDecision {
        let c = tensor.channels();
        let pt = self.solve_operating_point(tensor, ctx);
        let k = (((1.0 - pt.pruning_ratio) * c as f32).round() as usize).clamp(1.min(c), c);

        // Regime-adaptive hybrid ranking discovered in A100 ablation:
        // - High SNR (light pruning, p < 0.20) with Taylor weights => zero-scan Sensitivity ranking
        // - Low/Mid SNR (heavy pruning) => per-image dynamic L2 energy (modulated if weights provided)
        if pt.pruning_ratio < 0.20 {
            if let Some(weights) = ctx.sensitivity_weights {
                if weights.len() >= c {
                    crate::policy::select_top_k_into_mask(&weights[..c], k, mask_out);
                    return PruningDecision {
                        pruning_ratio: 1.0 - (k as f32 / c.max(1) as f32),
                        retained_channels: k,
                        total_channels: c,
                        policy_id: self.policy_id(),
                    };
                }
            }
        }

        let mut scores = [0.0f32; 1024];
        if c <= 1024 {
            let active = &mut scores[..c];
            tensor.compute_channel_l2_energy(active);
            crate::policy::select_top_k_into_mask(active, k, mask_out);
        } else {
            let mut heap = vec![0.0f32; c];
            tensor.compute_channel_l2_energy(&mut heap);
            crate::policy::select_top_k_into_mask(&heap, k, mask_out);
        }

        PruningDecision {
            pruning_ratio: if c == 0 {
                0.0
            } else {
                1.0 - (k as f32 / c as f32)
            },
            retained_channels: k,
            total_channels: c,
            policy_id: self.policy_id(),
        }
    }
}

/// Pack retained FP16 channels using symmetric per-channel INT8 quantization:
/// For each retained channel: `[2-byte FP16 scale | H*W signed i8 values]`.
/// Reduces payload bandwidth by ~48% on top of semantic channel pruning.
pub fn pack_pruned_f16_as_int8(
    tensor: &TensorView<'_>,
    mask: BitmaskView<'_>,
    out: &mut Vec<u8>,
) -> Result<usize, TensorError> {
    if tensor.dtype != WireDType::F16 {
        return Err(TensorError::ByteLenMismatch {
            expected: tensor.data.len(),
            got: tensor.data.len(),
            shape: tensor.shape,
            dtype: tensor.dtype,
        });
    }
    let n_batch = tensor.batch();
    let channels = tensor.channels();
    let spatial = tensor.spatial_elems();
    let stride = tensor.channel_stride_bytes();
    let retained = mask.count_retained();
    let per_ch_bytes = 2 + spatial;
    let total_bytes = n_batch * retained * per_ch_bytes;

    out.clear();
    out.reserve(total_bytes);

    for n in 0..n_batch {
        let batch_base = n * channels * stride;
        for c in mask.iter_retained() {
            let slice = &tensor.data[batch_base + c * stride..batch_base + (c + 1) * stride];
            // Find channel max absolute value for symmetric scaling
            let mut max_abs = 0.0f32;
            for &pair in slice.as_chunks::<2>().0 {
                let v = f16::from_le_bytes(pair).to_f32().abs();
                if v.is_finite() && v > max_abs {
                    max_abs = v;
                }
            }
            let scale = (max_abs / 127.0).max(1e-6);
            let inv_scale = 1.0 / scale;
            out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());

            for &pair in slice.as_chunks::<2>().0 {
                let v = f16::from_le_bytes(pair).to_f32();
                let q = if v.is_finite() {
                    (v * inv_scale).round().clamp(-127.0, 127.0) as i8
                } else {
                    0i8
                };
                out.push(q as u8);
            }
        }
    }

    Ok(total_bytes)
}

/// Dequantize a per-channel INT8 sparse payload back into a dense FP16 NCHW tensor,
/// optionally filling pruned channels with calibrated per-channel BatchNorm/feature means `channel_means`
/// (BatchNorm Mean-Shift Compensation) instead of naive zeros.
pub fn reconstruct_int8_to_f16(
    sparse_int8: &[u8],
    shape: [usize; 4],
    mask: BitmaskView<'_>,
    channel_means: Option<&[f32]>,
    out: &mut Vec<u8>,
) -> Result<(), TensorError> {
    let [n_batch, channels, h, w] = shape;
    let spatial = h * w;
    let per_ch_in = 2 + spatial;
    let retained = mask.count_retained();
    let expected = n_batch * retained * per_ch_in;
    if sparse_int8.len() != expected {
        return Err(TensorError::SparsePayloadMismatch {
            expected,
            got: sparse_int8.len(),
            retained,
        });
    }

    let stride_out = spatial * 2;
    let dense_bytes = n_batch * channels * stride_out;
    out.clear();
    out.resize(dense_bytes, 0u8);

    // Fill pruned channels with calibrated per-channel mean if supplied (eliminates covariate shift)
    if let Some(means) = channel_means {
        for n in 0..n_batch {
            let batch_base = n * channels * stride_out;
            for (c, &mu) in means.iter().take(channels).enumerate() {
                if !mask.is_retained(c) && mu != 0.0 {
                    let mu_bytes = f16::from_f32(mu).to_le_bytes();
                    let dst =
                        &mut out[batch_base + c * stride_out..batch_base + (c + 1) * stride_out];
                    for elem in dst.as_chunks_mut::<2>().0 {
                        *elem = mu_bytes;
                    }
                }
            }
        }
    }

    let mut src_off = 0usize;
    for n in 0..n_batch {
        let batch_base = n * channels * stride_out;
        for c in mask.iter_retained() {
            let scale =
                f16::from_le_bytes([sparse_int8[src_off], sparse_int8[src_off + 1]]).to_f32();
            src_off += 2;
            let q_slice = &sparse_int8[src_off..src_off + spatial];
            src_off += spatial;

            let dst = &mut out[batch_base + c * stride_out..batch_base + (c + 1) * stride_out];
            for (elem, &qb) in dst.as_chunks_mut::<2>().0.iter_mut().zip(q_slice.iter()) {
                let v = (qb as i8 as f32) * scale;
                *elem = f16::from_f32(v).to_le_bytes();
            }
        }
    }

    Ok(())
}

/// Fault-tolerant INT8-to-FP16 egress dequantizer for noisy wireless links where residual bit flips
/// corrupt `mask`. Safely decodes all retained channels that fit within `sparse_int8` and leaves
/// missing/pruned channels filled with calibrated `channel_means` (or zero).
pub fn reconstruct_int8_to_f16_tolerant(
    sparse_int8: &[u8],
    shape: [usize; 4],
    mask: BitmaskView<'_>,
    channel_means: Option<&[f32]>,
    out: &mut Vec<u8>,
) {
    let [n_batch, channels, h, w] = shape;
    let spatial = h * w;
    let per_ch_in = 2 + spatial;
    let stride_out = spatial * 2;
    let dense_bytes = n_batch * channels * stride_out;
    out.clear();
    out.resize(dense_bytes, 0u8);

    if let Some(means) = channel_means {
        for n in 0..n_batch {
            let batch_base = n * channels * stride_out;
            for (c, &mu) in means.iter().take(channels).enumerate() {
                if mu != 0.0 {
                    let mu_bytes = f16::from_f32(mu).to_le_bytes();
                    let dst =
                        &mut out[batch_base + c * stride_out..batch_base + (c + 1) * stride_out];
                    for elem in dst.as_chunks_mut::<2>().0 {
                        *elem = mu_bytes;
                    }
                }
            }
        }
    }

    let mut src_off = 0usize;
    for n in 0..n_batch {
        let batch_base = n * channels * stride_out;
        for c in mask.iter_retained() {
            if src_off + per_ch_in > sparse_int8.len() {
                break;
            }
            let scale_raw =
                f16::from_le_bytes([sparse_int8[src_off], sparse_int8[src_off + 1]]).to_f32();
            let scale = if scale_raw.is_finite() {
                scale_raw.clamp(-10.0, 10.0)
            } else {
                0.0
            };
            src_off += 2;
            let q_slice = &sparse_int8[src_off..src_off + spatial];
            src_off += spatial;

            let dst = &mut out[batch_base + c * stride_out..batch_base + (c + 1) * stride_out];
            for (elem, &qb) in dst.as_chunks_mut::<2>().0.iter_mut().zip(q_slice.iter()) {
                let v = (qb as i8 as f32) * scale;
                *elem = f16::from_f32(v).to_le_bytes();
            }
        }
    }
}
