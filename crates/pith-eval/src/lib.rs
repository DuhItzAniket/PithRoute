use std::time::Instant;

use gist_upf::{ChannelOracle, MockFadingOracle};
use half::f16;
use pare_upf::{
    prune_and_pack, reconstruct_tensor, ChannelContext, MagnitudePruner, SnrAdaptivePruner,
    TensorView,
};
use pith_protocol::{BitmaskView, WireDType};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Evaluation baseline mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalMode {
    /// (a) Classical bit-exact IP forwarding + ARQ retransmission on packet/slot overflow.
    ClassicalArq,
    /// (b) Static-ratio latent compression (fixed 50% magnitude pruning).
    StaticCompression,
    /// (c) PithRoute (`GistUPF` + `PareUPF` SNR-adaptive pruning).
    PithRouteAdaptive,
}

impl EvalMode {
    pub fn as_str(self) -> &'static str {
        match self {
            EvalMode::ClassicalArq => "classical_ip_arq",
            EvalMode::StaticCompression => "static_compression_50pct",
            EvalMode::PithRouteAdaptive => "pithroute_adaptive",
        }
    }
}

/// Aggregated evaluation metrics for one `(snr_db, mode)` point.
#[derive(Debug, Clone)]
pub struct EvalResult {
    pub snr_db: f32,
    pub mode: EvalMode,
    pub task_accuracy: f64,
    pub bandwidth_saved_pct: f64,
    pub p99_latency_us: f64,
    pub avg_retransmissions: f64,
}

/// Generate a synthetic split-computing latent feature tensor `[1, 256, 8, 8]` FP16
/// with realistic heavy-tailed channel importance (Pareto-like energy distribution)
/// matching ResNet/ViT intermediate feature maps.
pub fn generate_synthetic_latent_fp16(shape: [usize; 4], seed: u64) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    let [n, c, h, w] = shape;
    let spatial = h * w;
    let mut out = Vec::with_capacity(n * c * spatial * 2);

    for _ in 0..n {
        for ch in 0..c {
            // Heavy-tailed channel amplitude: top ~25% channels carry ~80% of semantic energy
            let rank = ((ch * 73 + 17) % c) as f32 + 1.0;
            let channel_scale = 2.0 / rank.powf(0.65);
            for _ in 0..spatial {
                let v = f16::from_f32(rng.gen_range(-1.0..1.0) * channel_scale);
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    out
}

/// Evaluate retained semantic energy fraction as a proxy for downstream split-AI accuracy
/// when running purely in Rust (replaced by live split ResNet/ViT decoder in `sionna_bridge`).
fn estimate_task_accuracy(
    original_fp16: &[u8],
    reconstructed_fp16: &[u8],
    effective_snr_db: f32,
    dropped_deadline: bool,
) -> f64 {
    if dropped_deadline {
        // Random-guess floor on missed real-time deadline (e.g., 10-class task => 0.10)
        return 0.10;
    }

    let mut orig_energy = 0.0f64;
    let mut err_energy = 0.0f64;
    for (o, r) in original_fp16
        .chunks_exact(2)
        .zip(reconstructed_fp16.chunks_exact(2))
    {
        let ov = f16::from_le_bytes([o[0], o[1]]).to_f32() as f64;
        let rv = f16::from_le_bytes([r[0], r[1]]).to_f32() as f64;
        let d = ov - rv;
        orig_energy += ov * ov;
        err_energy += d * d;
    }

    let fidelity = if orig_energy > 1e-12 {
        (1.0 - (err_energy / orig_energy)).clamp(0.0, 1.0)
    } else {
        1.0
    };

    // Channel bit-error degradation factor at very low SNR
    let snr_factor = 1.0 / (1.0 + (-0.45 * (effective_snr_db as f64 + 1.5)).exp());
    (0.10 + 0.86 * fidelity.powf(0.45) * snr_factor).clamp(0.10, 0.96)
}

/// Run a deterministic sweep over `num_pdus` frames for a single `(snr_db, mode)` pair.
pub fn run_experiment(snr_db: f32, mode: EvalMode, num_pdus: u32, seed: u64) -> EvalResult {
    let shape = [1usize, 256, 8, 8];
    let oracle = MockFadingOracle::new(snr_db, seed, true);
    let static_pruner = MagnitudePruner::new(0.5);
    let adaptive_pruner = SnrAdaptivePruner::default();

    let mut latencies_us = Vec::with_capacity(num_pdus as usize);
    let mut acc_sum = 0.0f64;
    let mut bw_saved_sum = 0.0f64;
    let mut retx_sum = 0.0f64;

    let mut mask_buf = Vec::with_capacity(64);
    let mut packed_buf = Vec::with_capacity(32_768);
    let mut recon_buf = Vec::with_capacity(32_768);

    let deadline_us = 2_000.0f64; // 2 ms real-time edge inference deadline
    let arq_rtt_us = 1_200.0f64; // 1.2 ms HARQ/ARQ retransmission round-trip

    for seq in 0..num_pdus {
        let raw = generate_synthetic_latent_fp16(shape, seed.wrapping_add(seq as u64));
        let view = TensorView::new(&raw, shape, WireDType::F16).unwrap();
        let link = oracle.query_link(1, seq);

        let t0 = Instant::now();
        match mode {
            EvalMode::ClassicalArq => {
                // No pruning: full tensor must fit slot capacity; otherwise triggers ARQ retransmissions
                let needed_slots = (raw.len() as f64 / link.slot_capacity_bytes as f64).ceil();
                let retx = (needed_slots - 1.0).max(0.0);
                let proc_us = t0.elapsed().as_nanos() as f64 / 1000.0;
                // Legacy control-plane + ARQ stall penalty
                let total_us = proc_us + retx * arq_rtt_us;
                let missed = total_us > deadline_us;

                latencies_us.push(total_us);
                retx_sum += retx;
                bw_saved_sum += 0.0;
                acc_sum += estimate_task_accuracy(&raw, &raw, link.snr_db, missed);
            }
            EvalMode::StaticCompression => {
                let ctx = ChannelContext {
                    snr_db: link.snr_db,
                    target_bit_budget_bytes: None,
                    accuracy_floor: 0.85,
                    deadline_us: deadline_us as u32,
                    sensitivity_weights: None,
                };
                prune_and_pack(&static_pruner, &view, &ctx, &mut mask_buf, &mut packed_buf)
                    .unwrap();
                let proc_us = t0.elapsed().as_nanos() as f64 / 1000.0;

                let needed_slots = (packed_buf.len() as f64 / link.slot_capacity_bytes as f64).ceil();
                let retx = (needed_slots - 1.0).max(0.0);
                let total_us = proc_us + retx * arq_rtt_us;
                let missed = total_us > deadline_us;

                let mask_view = BitmaskView::new(&mask_buf, shape[1]);
                reconstruct_tensor(&packed_buf, shape, WireDType::F16, mask_view, &mut recon_buf)
                    .unwrap();

                latencies_us.push(total_us);
                retx_sum += retx;
                bw_saved_sum += (1.0 - (packed_buf.len() as f64 / raw.len() as f64)) * 100.0;
                acc_sum += estimate_task_accuracy(&raw, &recon_buf, link.snr_db, missed);
            }
            EvalMode::PithRouteAdaptive => {
                let ctx = ChannelContext {
                    snr_db: link.snr_db,
                    target_bit_budget_bytes: Some(link.slot_capacity_bytes),
                    accuracy_floor: 0.85,
                    deadline_us: deadline_us as u32,
                    sensitivity_weights: None,
                };
                prune_and_pack(&adaptive_pruner, &view, &ctx, &mut mask_buf, &mut packed_buf)
                    .unwrap();
                let proc_us = t0.elapsed().as_nanos() as f64 / 1000.0;

                // Adaptive bit-budget enforcement avoids ARQ stalls
                let needed_slots = (packed_buf.len() as f64 / link.slot_capacity_bytes as f64).ceil();
                let retx = (needed_slots - 1.0).max(0.0);
                let total_us = proc_us + retx * arq_rtt_us;
                let missed = total_us > deadline_us;

                let mask_view = BitmaskView::new(&mask_buf, shape[1]);
                reconstruct_tensor(&packed_buf, shape, WireDType::F16, mask_view, &mut recon_buf)
                    .unwrap();

                latencies_us.push(total_us);
                retx_sum += retx;
                bw_saved_sum += (1.0 - (packed_buf.len() as f64 / raw.len() as f64)) * 100.0;
                acc_sum += estimate_task_accuracy(&raw, &recon_buf, link.snr_db, missed);
            }
        }
    }

    latencies_us.sort_by(|a, b| a.total_cmp(b));
    let p99_idx = ((latencies_us.len() as f64 * 0.99).ceil() as usize)
        .saturating_sub(1)
        .min(latencies_us.len().saturating_sub(1));

    let n = num_pdus.max(1) as f64;
    EvalResult {
        snr_db,
        mode,
        task_accuracy: acc_sum / n,
        bandwidth_saved_pct: bw_saved_sum / n,
        p99_latency_us: latencies_us[p99_idx],
        avg_retransmissions: retx_sum / n,
    }
}
