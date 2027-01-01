#![forbid(unsafe_code)]
//! Times the router's packet function. Radio results live in `scripts/measure_link.py`.

use std::sync::Arc;
use std::time::Instant;

use gist_upf::{build_ingress_pdu, FadingModel, GistUpf, MockFadingOracle, MAX_UDP_DATAGRAM};
use half::f16;
use hdrhistogram::Histogram;
use pare_upf::SnrAdaptivePruner;
use pith_protocol::WireDType;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Random FP16 tensor whose channels have very different energy. Not taken from a network.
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

/// Timing of `process_pdu_slice` on one thread.
#[derive(Debug, Clone)]
pub struct TimingResult {
    pub num_sessions: usize,
    pub total_pdus: usize,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub p999_us: f64,
    pub throughput_pdus_per_sec: f64,
    pub input_gbps: f64,
    pub avg_bw_saved_pct: f64,
}

/// Call `process_pdu_slice` in a loop on one thread, cycling through `num_sessions` session IDs.
/// No socket is used and nothing runs in parallel, so this is function time, not forwarding latency.
pub async fn time_process_pdu(
    num_sessions: usize,
    pdus_per_session: usize,
    base_snr_db: f32,
    seed: u64,
) -> TimingResult {
    let oracle = Arc::new(MockFadingOracle::with_model(
        base_snr_db,
        seed,
        FadingModel::FourBranch,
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

    TimingResult {
        num_sessions,
        total_pdus,
        p50_us: hist.value_at_quantile(0.50) as f64 / 1000.0,
        p95_us: hist.value_at_quantile(0.95) as f64 / 1000.0,
        p99_us: hist.value_at_quantile(0.99) as f64 / 1000.0,
        p999_us: hist.value_at_quantile(0.999) as f64 / 1000.0,
        throughput_pdus_per_sec: total_pdus as f64 / wall_secs,
        input_gbps: (total_in_bytes as f64 * 8.0) / (wall_secs * 1e9),
        avg_bw_saved_pct: total_saved_pct / total_pdus.max(1) as f64,
    }
}
