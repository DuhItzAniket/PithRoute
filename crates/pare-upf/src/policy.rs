use pith_protocol::BitmaskMut;

use crate::tensor::TensorView;

/// Real-time channel and task constraints supplied by `GistUPF` to `PareUPF`.
#[derive(Debug, Clone, Copy)]
pub struct ChannelContext<'a> {
    /// Live link SNR in dB (from NVIDIA Sionna or mock fading oracle).
    pub snr_db: f32,
    /// Optional target maximum payload byte budget (e.g., MTU or slot TBS cap).
    pub target_bit_budget_bytes: Option<usize>,
    /// Minimum acceptable downstream AI task accuracy floor in `[0.0, 1.0]`.
    pub accuracy_floor: f32,
    /// End-to-end latency deadline in microseconds.
    pub deadline_us: u32,
    /// Optional per-channel gradient/sensitivity importance weights (length == `C`).
    pub sensitivity_weights: Option<&'a [f32]>,
}

impl<'a> Default for ChannelContext<'a> {
    fn default() -> Self {
        Self {
            snr_db: 10.0,
            target_bit_budget_bytes: None,
            accuracy_floor: 0.85,
            deadline_us: 500,
            sensitivity_weights: None,
        }
    }
}

/// Summary of a pruning decision made by a `PruningPolicy`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PruningDecision {
    /// Applied pruning ratio `p in [0.0, 1.0)`.
    pub pruning_ratio: f32,
    /// Number of retained channels `k >= 1`.
    pub retained_channels: usize,
    /// Total input channels `C`.
    pub total_channels: usize,
    /// Wire protocol policy identifier (`1 = magnitude, 2 = snr-adaptive, 3 = sensitivity`).
    pub policy_id: u8,
}

/// Modular pruning strategy trait for ablation studies across Magnitude, SNR-Adaptive,
/// and Gradient/Sensitivity-ranked policies.
pub trait PruningPolicy: Send + Sync {
    /// Human-readable policy name for benchmarks and CSV logs.
    fn name(&self) -> &'static str;

    /// Numeric identifier stored in `SemanticPduHeader::pruning_mode`.
    fn policy_id(&self) -> u8;

    /// Compute the target pruning ratio `p in [0.0, 1.0)` given channel conditions and tensor size.
    fn compute_pruning_ratio(&self, tensor: &TensorView<'_>, ctx: &ChannelContext<'_>) -> f32;

    /// Score channels and populate `mask_out` with 1-bits for retained channels.
    /// Guarantees at least 1 channel is retained when `C > 0`.
    fn select_channels(
        &self,
        tensor: &TensorView<'_>,
        ctx: &ChannelContext<'_>,
        mask_out: &mut [u8],
    ) -> PruningDecision;
}

/// Fast zero-allocation (for `C <= 1024`) top-k channel selection by descending score.
fn select_top_k_into_mask(scores: &[f32], k: usize, mask_out: &mut [u8]) {
    let c = scores.len();
    let mut writer = BitmaskMut::new(mask_out, c);
    writer.clear();

    if k == 0 || c == 0 {
        return;
    }
    if k >= c {
        writer.set_all();
        return;
    }

    // Stack-allocated path for common edge tensor channel counts (C <= 1024)
    if c <= 1024 {
        let mut indexed = [(0.0f32, 0u16); 1024];
        for (i, &s) in scores.iter().enumerate() {
            indexed[i] = (s, i as u16);
        }
        let active = &mut indexed[..c];
        active.select_nth_unstable_by(k - 1, |a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });
        for &(_, idx) in &active[..k] {
            writer.set(idx as usize);
        }
    } else {
        let mut indexed: Vec<(f32, usize)> = scores
            .iter()
            .copied()
            .enumerate()
            .map(|(i, s)| (s, i))
            .collect();
        indexed.select_nth_unstable_by(k - 1, |a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });
        for &(_, idx) in &indexed[..k] {
            writer.set(idx);
        }
    }
}

/// Helper to compute channel scores using a stack buffer when `C <= 1024`.
#[inline]
fn with_channel_scores<F>(tensor: &TensorView<'_>, f: F)
where
    F: FnOnce(&mut [f32]),
{
    let c = tensor.channels();
    if c <= 1024 {
        let mut stack_scores = [0.0f32; 1024];
        let scores = &mut stack_scores[..c];
        tensor.compute_channel_l2_energy(scores);
        f(scores);
    } else {
        let mut heap_scores = vec![0.0f32; c];
        tensor.compute_channel_l2_energy(&mut heap_scores);
        f(&mut heap_scores);
    }
}

/// Policy 1: Static / Magnitude-based L2 channel pruner.
/// Retains the top `(1 - fixed_ratio)` fraction of channels ranked by L2 energy.
#[derive(Debug, Clone, Copy)]
pub struct MagnitudePruner {
    pub fixed_ratio: f32,
}

impl MagnitudePruner {
    pub fn new(fixed_ratio: f32) -> Self {
        Self {
            fixed_ratio: fixed_ratio.clamp(0.0, 0.99),
        }
    }
}

impl PruningPolicy for MagnitudePruner {
    fn name(&self) -> &'static str {
        "magnitude"
    }

    fn policy_id(&self) -> u8 {
        1
    }

    fn compute_pruning_ratio(&self, _tensor: &TensorView<'_>, _ctx: &ChannelContext<'_>) -> f32 {
        self.fixed_ratio
    }

    fn select_channels(
        &self,
        tensor: &TensorView<'_>,
        ctx: &ChannelContext<'_>,
        mask_out: &mut [u8],
    ) -> PruningDecision {
        let c = tensor.channels();
        let ratio = self.compute_pruning_ratio(tensor, ctx);
        let k = (((1.0 - ratio) * c as f32).round() as usize).clamp(1.min(c), c);

        with_channel_scores(tensor, |scores| {
            select_top_k_into_mask(scores, k, mask_out);
        });

        let actual_ratio = if c == 0 {
            0.0
        } else {
            1.0 - (k as f32 / c as f32)
        };

        PruningDecision {
            pruning_ratio: actual_ratio,
            retained_channels: k,
            total_channels: c,
            policy_id: self.policy_id(),
        }
    }
}

/// Policy 2: Channel-adaptive SNR & Rate-Distortion pruner (`PareUPF` core algorithm).
///
/// Maps live SNR (dB) to an optimal pruning ratio `p in [min_pruning, max_pruning]`:
/// - At low SNR (deep fade), aggressively prunes low-importance latent channels so
///   the reduced payload fits inside the instantaneous Shannon/MCS transport block
///   without triggering ARQ stalls or deadline violations.
/// - At high SNR, relaxes pruning to maximize downstream AI task fidelity.
/// - Respects both `target_bit_budget_bytes` and `accuracy_floor` constraints.
#[derive(Debug, Clone, Copy)]
pub struct SnrAdaptivePruner {
    /// SNR (dB) below which maximum pruning is applied (default: -2.0 dB).
    pub snr_low_db: f32,
    /// SNR (dB) above which minimum pruning is applied (default: 18.0 dB).
    pub snr_high_db: f32,
    /// Minimum pruning ratio at high SNR (default: 0.05).
    pub min_pruning: f32,
    /// Maximum pruning ratio at deep fade (default: 0.85).
    pub max_pruning: f32,
    /// Logistic steepness controlling transition sharpness around midpoint SNR.
    pub steepness: f32,
}

impl Default for SnrAdaptivePruner {
    fn default() -> Self {
        Self {
            snr_low_db: -2.0,
            snr_high_db: 18.0,
            min_pruning: 0.05,
            max_pruning: 0.85,
            steepness: 0.30,
        }
    }
}

impl PruningPolicy for SnrAdaptivePruner {
    fn name(&self) -> &'static str {
        "snr-adaptive"
    }

    fn policy_id(&self) -> u8 {
        2
    }

    fn compute_pruning_ratio(&self, tensor: &TensorView<'_>, ctx: &ChannelContext<'_>) -> f32 {
        // 1. Smooth logistic rate-distortion mapping from instantaneous SNR (dB)
        let mid_snr = 0.5 * (self.snr_low_db + self.snr_high_db);
        let sigmoid = 1.0 / (1.0 + (self.steepness * (ctx.snr_db - mid_snr)).exp());
        let mut p = self.min_pruning + (self.max_pruning - self.min_pruning) * sigmoid;

        // 2. Enforce accuracy floor: higher required accuracy caps max allowable pruning
        // Empirical rate-distortion bound: p_cap = 1.0 - 0.5 * accuracy_floor^2
        let accuracy_cap = (1.0 - 0.5 * ctx.accuracy_floor.clamp(0.0, 1.0).powi(2)).clamp(0.0, 0.95);
        p = p.min(accuracy_cap);

        // 3. Enforce hard transport-block / MTU bit budget if specified
        if let Some(budget_bytes) = ctx.target_bit_budget_bytes {
            let full_bytes = tensor.data.len();
            if full_bytes > 0 && budget_bytes < full_bytes {
                let required_p = 1.0 - (budget_bytes as f32 / full_bytes as f32);
                p = p.max(required_p.clamp(0.0, 0.98));
            }
        }

        p.clamp(0.0, 0.98)
    }

    fn select_channels(
        &self,
        tensor: &TensorView<'_>,
        ctx: &ChannelContext<'_>,
        mask_out: &mut [u8],
    ) -> PruningDecision {
        let c = tensor.channels();
        let ratio = self.compute_pruning_ratio(tensor, ctx);
        let k = (((1.0 - ratio) * c as f32).round() as usize).clamp(1.min(c), c);

        with_channel_scores(tensor, |scores| {
            // Optional sensitivity-weighted modulation if task gating weights are supplied
            if let Some(weights) = ctx.sensitivity_weights {
                for (s, &w) in scores.iter_mut().zip(weights.iter()) {
                    *s *= w.max(0.0);
                }
            }
            select_top_k_into_mask(scores, k, mask_out);
        });

        let actual_ratio = if c == 0 {
            0.0
        } else {
            1.0 - (k as f32 / c as f32)
        };

        PruningDecision {
            pruning_ratio: actual_ratio,
            retained_channels: k,
            total_channels: c,
            policy_id: self.policy_id(),
        }
    }
}

/// Policy 3: Gradient / Sensitivity-ranked pruner for paper ablation studies.
/// Ranks channels by externally provided task sensitivity scores (falling back to L2 energy).
#[derive(Debug, Clone, Copy)]
pub struct SensitivityPruner {
    pub inner_snr_policy: SnrAdaptivePruner,
}

impl Default for SensitivityPruner {
    fn default() -> Self {
        Self {
            inner_snr_policy: SnrAdaptivePruner::default(),
        }
    }
}

impl PruningPolicy for SensitivityPruner {
    fn name(&self) -> &'static str {
        "sensitivity"
    }

    fn policy_id(&self) -> u8 {
        3
    }

    fn compute_pruning_ratio(&self, tensor: &TensorView<'_>, ctx: &ChannelContext<'_>) -> f32 {
        self.inner_snr_policy.compute_pruning_ratio(tensor, ctx)
    }

    fn select_channels(
        &self,
        tensor: &TensorView<'_>,
        ctx: &ChannelContext<'_>,
        mask_out: &mut [u8],
    ) -> PruningDecision {
        let c = tensor.channels();
        let ratio = self.compute_pruning_ratio(tensor, ctx);
        let k = (((1.0 - ratio) * c as f32).round() as usize).clamp(1.min(c), c);

        if let Some(weights) = ctx.sensitivity_weights {
            if weights.len() >= c {
                select_top_k_into_mask(&weights[..c], k, mask_out);
            } else {
                with_channel_scores(tensor, |scores| {
                    select_top_k_into_mask(scores, k, mask_out);
                });
            }
        } else {
            with_channel_scores(tensor, |scores| {
                select_top_k_into_mask(scores, k, mask_out);
            });
        }

        let actual_ratio = if c == 0 {
            0.0
        } else {
            1.0 - (k as f32 / c as f32)
        };

        PruningDecision {
            pruning_ratio: actual_ratio,
            retained_channels: k,
            total_channels: c,
            policy_id: self.policy_id(),
        }
    }
}
