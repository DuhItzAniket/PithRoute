use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use half::f16;
use pare_upf::{
    prune_and_pack, reconstruct_tensor, ChannelContext, MagnitudePruner, SnrAdaptivePruner,
    TensorView,
};
use pith_protocol::{BitmaskView, WireDType};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn gen_fp32_tensor(shape: [usize; 4], seed: u64) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    let total = shape[0] * shape[1] * shape[2] * shape[3];
    let mut out = Vec::with_capacity(total * 4);
    for _ in 0..total {
        let v: f32 = rng.gen_range(-2.0..2.0);
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn gen_fp16_tensor(shape: [usize; 4], seed: u64) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    let total = shape[0] * shape[1] * shape[2] * shape[3];
    let mut out = Vec::with_capacity(total * 2);
    for _ in 0..total {
        let v = f16::from_f32(rng.gen_range(-2.0..2.0));
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bench_pare_upf(c: &mut Criterion) {
    let shape = [1, 256, 8, 8];
    let fp32_bytes = gen_fp32_tensor(shape, 42);
    let fp16_bytes = gen_fp16_tensor(shape, 42);

    let fp32_view = TensorView::new(&fp32_bytes, shape, WireDType::F32).unwrap();
    let fp16_view = TensorView::new(&fp16_bytes, shape, WireDType::F16).unwrap();

    let mag_pruner = MagnitudePruner::new(0.5);
    let snr_pruner = SnrAdaptivePruner::default();
    let ctx = ChannelContext {
        snr_db: 6.0,
        target_bit_budget_bytes: None,
        accuracy_floor: 0.85,
        deadline_us: 500,
        sensitivity_weights: None,
    };

    let mut group = c.benchmark_group("pare_upf_1x256x8x8");

    group.throughput(Throughput::Bytes(fp32_bytes.len() as u64));
    group.bench_function("magnitude_fp32_prune_and_pack", |b| {
        let mut mask = Vec::with_capacity(32);
        let mut packed = Vec::with_capacity(fp32_bytes.len());
        b.iter(|| {
            let dec = prune_and_pack(
                &mag_pruner,
                black_box(&fp32_view),
                black_box(&ctx),
                &mut mask,
                &mut packed,
            )
            .unwrap();
            black_box(dec);
        });
    });

    group.bench_function("snr_adaptive_fp32_prune_and_pack", |b| {
        let mut mask = Vec::with_capacity(32);
        let mut packed = Vec::with_capacity(fp32_bytes.len());
        b.iter(|| {
            let dec = prune_and_pack(
                &snr_pruner,
                black_box(&fp32_view),
                black_box(&ctx),
                &mut mask,
                &mut packed,
            )
            .unwrap();
            black_box(dec);
        });
    });

    group.throughput(Throughput::Bytes(fp16_bytes.len() as u64));
    group.bench_function("snr_adaptive_fp16_prune_and_pack", |b| {
        let mut mask = Vec::with_capacity(32);
        let mut packed = Vec::with_capacity(fp16_bytes.len());
        b.iter(|| {
            let dec = prune_and_pack(
                &snr_pruner,
                black_box(&fp16_view),
                black_box(&ctx),
                &mut mask,
                &mut packed,
            )
            .unwrap();
            black_box(dec);
        });
    });

    // Benchmark egress reconstruction as well
    let mut mask = Vec::with_capacity(32);
    let mut packed = Vec::with_capacity(fp16_bytes.len());
    prune_and_pack(&snr_pruner, &fp16_view, &ctx, &mut mask, &mut packed).unwrap();
    let mask_view = BitmaskView::new(&mask, shape[1]);

    group.bench_function("egress_reconstruct_fp16", |b| {
        let mut dense = Vec::with_capacity(fp16_bytes.len());
        b.iter(|| {
            reconstruct_tensor(
                black_box(&packed),
                shape,
                WireDType::F16,
                mask_view,
                &mut dense,
            )
            .unwrap();
            black_box(&dense);
        });
    });

    group.finish();
}

criterion_group!(benches, bench_pare_upf);
criterion_main!(benches);
