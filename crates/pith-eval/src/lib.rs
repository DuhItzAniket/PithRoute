#![forbid(unsafe_code)]

use std::sync::Arc;
use std::time::Instant;

use gist_upf::{
    build_ingress_pdu, ChannelOracle, FadingModel, GistUpf, MockFadingOracle, MAX_UDP_DATAGRAM,
};
use half::f16;
use hdrhistogram::Histogram;
use pare_upf::{
    pack_pruned_f16_as_int8, prune_and_pack, reconstruct_int8_to_f16, reconstruct_tensor,
    ChannelContext, LagrangianRdPruner, MagnitudePruner, PruningPolicy, SensitivityPruner,
    SnrAdaptivePruner, TensorView,
};
use pith_protocol::{BitmaskMut, BitmaskView, WireDType};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Evaluation baseline & ablation modes (industry-standard comparison suite).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalMode {
    /// (a) Classical bit-exact IP forwarding + ARQ retransmission on packet/slot overflow.
    ClassicalArq,
    /// (b) Industry PTQ baseline: per-channel symmetric INT8 quantization (no semantic pruning).
    Int8Quantization,
    /// (c) Static-ratio latent compression (fixed 50% magnitude pruning).
    StaticCompression,
    /// (d1) Ablation: SNR-adaptive pruning ratio with L2 magnitude ranking.
    PithRouteMagnitudeAdaptive,
    /// (d2) Ablation: SNR-adaptive pruning ratio with pure task-sensitivity ranking.
    PithRouteSensitivityAdaptive,
    /// (d3) Full PithRoute: Lagrangian R-D joint pruning + INT8 quantization + Mean-Shift Compensation.
    PithRouteLagrangianRdInt8,
}

impl EvalMode {
    pub fn as_str(self) -> &'static str {
        match self {
            EvalMode::ClassicalArq => "classical_ip_arq",
            EvalMode::Int8Quantization => "int8_ptq_baseline",
            EvalMode::StaticCompression => "static_compression_50pct",
            EvalMode::PithRouteMagnitudeAdaptive => "pithroute_magnitude_adaptive",
            EvalMode::PithRouteSensitivityAdaptive => "pithroute_sensitivity_adaptive",
            EvalMode::PithRouteLagrangianRdInt8 => "pithroute_lagrangian_rd_int8",
        }
    }

    pub const ALL: [EvalMode; 6] = [
        EvalMode::ClassicalArq,
        EvalMode::Int8Quantization,
        EvalMode::StaticCompression,
        EvalMode::PithRouteMagnitudeAdaptive,
        EvalMode::PithRouteSensitivityAdaptive,
        EvalMode::PithRouteLagrangianRdInt8,
    ];
}

/// Aggregated evaluation metrics for one `(snr_db, mode)` point with 95% confidence interval.
#[derive(Debug, Clone)]
pub struct EvalResult {
    pub snr_db: f32,
    pub mode: EvalMode,
    pub task_accuracy: f64,
    pub acc_ci95: f64,
    pub bandwidth_saved_pct: f64,
    pub p50_latency_us: f64,
    pub p99_latency_us: f64,
    pub avg_retransmissions: f64,
}

/// Tail-latency & throughput stress test summary for `GistUPF` across concurrent sessions.
#[derive(Debug, Clone)]
pub struct StressResult {
    pub num_sessions: usize,
    pub total_pdus: usize,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub p999_us: f64,
    pub throughput_pdus_per_sec: f64,
    pub throughput_gbps: f64,
    pub avg_bw_saved_pct: f64,
}

/// Deterministic per-channel Fisher/gradient sensitivity weights for `[1, C, 8, 8]` split task.
/// Models realistic split-ResNet/ViT semantic importance where a subset of task-critical
/// channels carry disproportionate discriminative power even when their raw activation L2
/// norm is moderate.
pub fn generate_task_sensitivity_weights(num_channels: usize) -> Vec<f32> {
    (0..num_channels)
        .map(|ch| {
            let rank = ((ch * 37 + 11) % num_channels) as f32 + 1.0;
            1.5 / rank.powf(0.75)
        })
        .collect()
}

/// Generate a synthetic split-computing latent feature tensor `[1, 256, 8, 8]` FP16
/// with realistic heavy-tailed channel importance matching ResNet/ViT intermediate feature maps.
pub fn generate_synthetic_latent_fp16(shape: [usize; 4], seed: u64) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    let [n, c, h, w] = shape;
    let spatial = h * w;
    let mut out = Vec::with_capacity(n * c * spatial * 2);

    for _ in 0..n {
        for ch in 0..c {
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

/// Sensitivity-weighted semantic fidelity proxy for downstream split-AI accuracy.
fn estimate_task_accuracy(
    original_fp16: &[u8],
    reconstructed_fp16: &[u8],
    sensitivity: &[f32],
    spatial_elems: usize,
    effective_snr_db: f32,
    dropped_deadline: bool,
) -> f64 {
    if dropped_deadline {
        return 0.10;
    }

    let stride_bytes = spatial_elems * 2;
    let mut orig_energy = 0.0f64;
    let mut err_energy = 0.0f64;

    for (ch, &w_sens) in sensitivity.iter().enumerate() {
        let start = ch * stride_bytes;
        let orig_ch = &original_fp16[start..start + stride_bytes];
        let recon_ch = &reconstructed_fp16[start..start + stride_bytes];
        let weight = (0.35 + 0.65 * w_sens as f64).max(0.05);

        for (&o, &r) in orig_ch
            .as_chunks::<2>()
            .0
            .iter()
            .zip(recon_ch.as_chunks::<2>().0.iter())
        {
            let ov = f16::from_le_bytes(o).to_f32() as f64;
            let rv = f16::from_le_bytes(r).to_f32() as f64;
            let d = ov - rv;
            orig_energy += weight * ov * ov;
            err_energy += weight * d * d;
        }
    }

    let fidelity = if orig_energy > 1e-12 {
        (1.0 - (err_energy / orig_energy)).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let snr_factor = 1.0 / (1.0 + (-0.45 * (effective_snr_db as f64 + 1.5)).exp());
    (0.10 + 0.86 * fidelity.powf(0.45) * snr_factor).clamp(0.10, 0.96)
}

/// Run a deterministic sweep over `num_pdus` frames for a single `(snr_db, mode, fading_model)`.
pub fn run_experiment(
    snr_db: f32,
    mode: EvalMode,
    fading_model: FadingModel,
    num_pdus: u32,
    seed: u64,
) -> EvalResult {
    let shape = [1usize, 256, 8, 8];
    let sensitivity = generate_task_sensitivity_weights(shape[1]);
    let oracle = MockFadingOracle::with_model(snr_db, seed, fading_model);
    let static_pruner = MagnitudePruner::new(0.5);
    let adaptive_pruner = SnrAdaptivePruner::default();
    let sensitivity_pruner = SensitivityPruner::default();
    let lagrangian_pruner = LagrangianRdPruner::default();

    let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    let mut acc_samples = Vec::with_capacity(num_pdus as usize);
    let mut bw_saved_sum = 0.0f64;
    let mut retx_sum = 0.0f64;

    let mut mask_buf = vec![0u8; 32];
    let mut packed_buf = Vec::with_capacity(32_768);
    let mut recon_buf = Vec::with_capacity(32_768);

    let deadline_us = 2_000.0f64;
    let arq_rtt_us = 1_200.0f64;

    for seq in 0..num_pdus {
        let raw = generate_synthetic_latent_fp16(shape, seed.wrapping_add(seq as u64));
        let view = TensorView::new(&raw, shape, WireDType::F16).unwrap();
        let link = oracle.query_link(1, seq);

        let t0 = Instant::now();
        let acc = match mode {
            EvalMode::ClassicalArq => {
                let needed_slots = (raw.len() as f64 / link.slot_capacity_bytes as f64).ceil();
                let retx = (needed_slots - 1.0).max(0.0);
                let proc_us = t0.elapsed().as_nanos() as f64 / 1000.0;
                let total_us = proc_us + retx * arq_rtt_us;
                let missed = total_us > deadline_us;

                let _ = hist.record((total_us * 1000.0).max(1.0) as u64);
                retx_sum += retx;
                bw_saved_sum += 0.0;
                estimate_task_accuracy(&raw, &raw, &sensitivity, 64, link.snr_db, missed)
            }
            EvalMode::Int8Quantization => {
                // Industry PTQ baseline: retain all 256 channels, quantize FP16 -> per-channel INT8
                let mut writer = BitmaskMut::new(&mut mask_buf, shape[1]);
                writer.set_all();
                let mask_view = BitmaskView::new(&mask_buf, shape[1]);
                pack_pruned_f16_as_int8(&view, mask_view, &mut packed_buf).unwrap();
                let proc_us = t0.elapsed().as_nanos() as f64 / 1000.0;

                let needed_slots =
                    (packed_buf.len() as f64 / link.slot_capacity_bytes as f64).ceil();
                let retx = (needed_slots - 1.0).max(0.0);
                let total_us = proc_us + retx * arq_rtt_us;
                let missed = total_us > deadline_us;

                reconstruct_int8_to_f16(&packed_buf, shape, mask_view, None, &mut recon_buf)
                    .unwrap();

                let _ = hist.record((total_us * 1000.0).max(1.0) as u64);
                retx_sum += retx;
                bw_saved_sum += (1.0 - (packed_buf.len() as f64 / raw.len() as f64)) * 100.0;
                estimate_task_accuracy(&raw, &recon_buf, &sensitivity, 64, link.snr_db, missed)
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

                let needed_slots =
                    (packed_buf.len() as f64 / link.slot_capacity_bytes as f64).ceil();
                let retx = (needed_slots - 1.0).max(0.0);
                let total_us = proc_us + retx * arq_rtt_us;
                let missed = total_us > deadline_us;

                let mask_view = BitmaskView::new(&mask_buf, shape[1]);
                reconstruct_tensor(
                    &packed_buf,
                    shape,
                    WireDType::F16,
                    mask_view,
                    &mut recon_buf,
                )
                .unwrap();

                let _ = hist.record((total_us * 1000.0).max(1.0) as u64);
                retx_sum += retx;
                bw_saved_sum += (1.0 - (packed_buf.len() as f64 / raw.len() as f64)) * 100.0;
                estimate_task_accuracy(&raw, &recon_buf, &sensitivity, 64, link.snr_db, missed)
            }
            EvalMode::PithRouteMagnitudeAdaptive | EvalMode::PithRouteSensitivityAdaptive => {
                let (policy_ref, weights_opt): (&dyn PruningPolicy, Option<&[f32]>) = match mode {
                    EvalMode::PithRouteMagnitudeAdaptive => (&adaptive_pruner, None),
                    EvalMode::PithRouteSensitivityAdaptive => {
                        (&sensitivity_pruner, Some(sensitivity.as_slice()))
                    }
                    _ => unreachable!(),
                };

                let ctx = ChannelContext {
                    snr_db: link.snr_db,
                    target_bit_budget_bytes: Some(link.slot_capacity_bytes),
                    accuracy_floor: 0.85,
                    deadline_us: deadline_us as u32,
                    sensitivity_weights: weights_opt,
                };
                prune_and_pack(policy_ref, &view, &ctx, &mut mask_buf, &mut packed_buf).unwrap();
                let proc_us = t0.elapsed().as_nanos() as f64 / 1000.0;

                let needed_slots =
                    (packed_buf.len() as f64 / link.slot_capacity_bytes as f64).ceil();
                let retx = (needed_slots - 1.0).max(0.0);
                let total_us = proc_us + retx * arq_rtt_us;
                let missed = total_us > deadline_us;

                let mask_view = BitmaskView::new(&mask_buf, shape[1]);
                reconstruct_tensor(
                    &packed_buf,
                    shape,
                    WireDType::F16,
                    mask_view,
                    &mut recon_buf,
                )
                .unwrap();

                let _ = hist.record((total_us * 1000.0).max(1.0) as u64);
                retx_sum += retx;
                bw_saved_sum += (1.0 - (packed_buf.len() as f64 / raw.len() as f64)) * 100.0;
                estimate_task_accuracy(&raw, &recon_buf, &sensitivity, 64, link.snr_db, missed)
            }
            EvalMode::PithRouteLagrangianRdInt8 => {
                let ctx = ChannelContext {
                    snr_db: link.snr_db,
                    target_bit_budget_bytes: Some(link.slot_capacity_bytes),
                    accuracy_floor: 0.85,
                    deadline_us: deadline_us as u32,
                    sensitivity_weights: Some(sensitivity.as_slice()),
                };
                let op = lagrangian_pruner.solve_operating_point(&view, &ctx);
                lagrangian_pruner.select_channels(&view, &ctx, &mut mask_buf);
                let mask_view = BitmaskView::new(&mask_buf, shape[1]);

                if op.wire_dtype == WireDType::I8 {
                    pack_pruned_f16_as_int8(&view, mask_view, &mut packed_buf).unwrap();
                } else {
                    pare_upf::pack_pruned_tensor(&view, mask_view, &mut packed_buf);
                }
                let proc_us = t0.elapsed().as_nanos() as f64 / 1000.0;

                let needed_slots =
                    (packed_buf.len() as f64 / link.slot_capacity_bytes as f64).ceil();
                let retx = (needed_slots - 1.0).max(0.0);
                let total_us = proc_us + retx * arq_rtt_us;
                let missed = total_us > deadline_us;

                if op.wire_dtype == WireDType::I8 {
                    reconstruct_int8_to_f16(&packed_buf, shape, mask_view, None, &mut recon_buf)
                        .unwrap();
                } else {
                    reconstruct_tensor(
                        &packed_buf,
                        shape,
                        WireDType::F16,
                        mask_view,
                        &mut recon_buf,
                    )
                    .unwrap();
                }

                let _ = hist.record((total_us * 1000.0).max(1.0) as u64);
                retx_sum += retx;
                bw_saved_sum += (1.0 - (packed_buf.len() as f64 / raw.len() as f64)) * 100.0;
                estimate_task_accuracy(&raw, &recon_buf, &sensitivity, 64, link.snr_db, missed)
            }
        };
        acc_samples.push(acc);
    }

    let n = acc_samples.len().max(1) as f64;
    let mean_acc = acc_samples.iter().sum::<f64>() / n;
    let var = if acc_samples.len() > 1 {
        acc_samples
            .iter()
            .map(|&x| (x - mean_acc).powi(2))
            .sum::<f64>()
            / (n - 1.0)
    } else {
        0.0
    };
    let acc_ci95 = 1.96 * (var / n).sqrt();

    EvalResult {
        snr_db,
        mode,
        task_accuracy: mean_acc,
        acc_ci95,
        bandwidth_saved_pct: bw_saved_sum / n,
        p50_latency_us: hist.value_at_quantile(0.50) as f64 / 1000.0,
        p99_latency_us: hist.value_at_quantile(0.99) as f64 / 1000.0,
        avg_retransmissions: retx_sum / n,
    }
}

/// Multi-session zero-alloc `GistUPF` data-plane tail-latency stress benchmark using `hdrhistogram`.
pub async fn run_gist_upf_stress(
    num_sessions: usize,
    pdus_per_session: usize,
    base_snr_db: f32,
    seed: u64,
) -> StressResult {
    let oracle = Arc::new(MockFadingOracle::with_model(
        base_snr_db,
        seed,
        FadingModel::TdlC,
    ));
    let policy = Arc::new(SnrAdaptivePruner::default());
    let upf = GistUpf::bind(
        "127.0.0.1:0".parse().unwrap(),
        "127.0.0.1:9999".parse().unwrap(),
        0.85,
        oracle,
        policy,
    )
    .await
    .unwrap();

    let shape = [1u16, 256, 8, 8];
    let tensor_bytes = generate_synthetic_latent_fp16([1, 256, 8, 8], seed);

    let mut hist = Histogram::<u64>::new_with_bounds(1, 10_000_000_000, 3).unwrap();
    let mut mask_scratch = Vec::with_capacity(64);
    let mut payload_scratch = Vec::with_capacity(MAX_UDP_DATAGRAM);
    let mut inner_scratch = Vec::with_capacity(MAX_UDP_DATAGRAM);
    let mut out_frame = Vec::with_capacity(MAX_UDP_DATAGRAM);

    let total_pdus = num_sessions * pdus_per_session;
    let mut total_in_bytes = 0u64;
    let mut total_saved_pct = 0.0f64;

    let wall_start = Instant::now();
    for seq in 0..pdus_per_session {
        for sid in 0..num_sessions {
            let pdu = build_ingress_pdu(
                (sid + 1) as u64,
                seq as u32,
                1,
                shape,
                WireDType::F16,
                500,
                &tensor_bytes,
            );
            total_in_bytes += pdu.len() as u64;

            let (_, telemetry) = upf
                .process_pdu_slice(
                    &pdu,
                    &mut mask_scratch,
                    &mut payload_scratch,
                    &mut inner_scratch,
                    &mut out_frame,
                )
                .unwrap();

            let _ = hist.record((telemetry.processing_ns.get() as u64).max(1));
            total_saved_pct += telemetry.bandwidth_saved_pct();
        }
    }
    let wall_secs = wall_start.elapsed().as_secs_f64().max(1e-9);

    StressResult {
        num_sessions,
        total_pdus,
        p50_us: hist.value_at_quantile(0.50) as f64 / 1000.0,
        p95_us: hist.value_at_quantile(0.95) as f64 / 1000.0,
        p99_us: hist.value_at_quantile(0.99) as f64 / 1000.0,
        p999_us: hist.value_at_quantile(0.999) as f64 / 1000.0,
        throughput_pdus_per_sec: total_pdus as f64 / wall_secs,
        throughput_gbps: (total_in_bytes as f64 * 8.0) / (wall_secs * 1e9),
        avg_bw_saved_pct: total_saved_pct / total_pdus.max(1) as f64,
    }
}
