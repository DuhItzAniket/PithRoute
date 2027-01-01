//! Counts heap allocations in `GistUpf::process_pdu_slice` after warm-up, for bare `PITH` frames
//! and GTP-U packets. Sockets, logging and QUIC are outside this test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use gist_upf::{
    build_ingress_pdu, FadingModel, ForwardRule, GistUpf, MockFadingOracle, MAX_UDP_DATAGRAM,
};
use half::f16;
use pare_upf::SnrAdaptivePruner;
use pith_protocol::{encode_gtpu_gpdu, GtpuView, SemanticPduView, WireDType};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to the system allocator while counting allocation calls when enabled.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[test]
fn process_pdu_slice_makes_no_heap_allocation_after_warm_up() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    let egress_addr = "127.0.0.1:9999".parse().unwrap();
    let oracle = Arc::new(MockFadingOracle::with_model(
        6.0,
        42,
        FadingModel::FourBranch,
    ));
    let policy = Arc::new(SnrAdaptivePruner::default());
    let upf = rt
        .block_on(GistUpf::bind(
            "127.0.0.1:0".parse().unwrap(),
            egress_addr,
            0.85,
            oracle,
            policy,
        ))
        .unwrap();

    upf.rules().install(ForwardRule {
        teid: 0xABCD_1234,
        qfi: 9,
        next_hop: egress_addr,
        outer_gtpu: Some((0xDEAD_0001, 9)),
        accuracy_floor: 0.85,
        max_pdu_bytes: Some(24_576),
    });

    // Build a [1, 256, 8, 8] FP16 latent tensor + the same tensor as a bare and a GTP-U packet
    let shape = [1u16, 256, 8, 8];
    let mut tensor_bytes = Vec::with_capacity(256 * 64 * 2);
    for ch in 0..256u16 {
        let v = f16::from_f32((ch + 1) as f32 * 0.05);
        for _ in 0..64 {
            tensor_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let pith_frame = build_ingress_pdu(42, 0, 7, shape, WireDType::F16, 500, &tensor_bytes);
    let mut gtpu_frame = Vec::with_capacity(pith_frame.len() + 16);
    encode_gtpu_gpdu(0xABCD_1234, 9, 1, &pith_frame, &mut gtpu_frame);

    // Pre-allocate reusable worker buffers and warm up lazy session table & FP16 LUT
    let mut mask_scratch = Vec::with_capacity(128);
    let mut payload_scratch = Vec::with_capacity(MAX_UDP_DATAGRAM);
    let mut inner_scratch = Vec::with_capacity(MAX_UDP_DATAGRAM);
    let mut out_frame = Vec::with_capacity(MAX_UDP_DATAGRAM);

    let (hop, _) = upf
        .process_pdu_slice(
            &gtpu_frame,
            &mut mask_scratch,
            &mut payload_scratch,
            &mut inner_scratch,
            &mut out_frame,
        )
        .unwrap();
    assert_eq!(hop, egress_addr);
    // Verify egress GTP-U re-encapsulation carrying outer TEID 0xDEAD_0001 & QFI 9
    let egress_gtpu = GtpuView::parse(&out_frame).expect("valid egress GTP-U frame");
    assert_eq!(egress_gtpu.teid, 0xDEAD_0001);
    assert_eq!(egress_gtpu.qfi, Some(9));
    let egress_pith = SemanticPduView::parse(egress_gtpu.payload).expect("valid inner PITH frame");
    assert!(egress_pith.header.is_pruned());

    // Count over 500 packets: 250 bare and 250 GTP-U
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    for i in 0..500 {
        let wire: &[u8] = if i % 2 == 0 { &pith_frame } else { &gtpu_frame };
        let _ = upf
            .process_pdu_slice(
                wire,
                &mut mask_scratch,
                &mut payload_scratch,
                &mut inner_scratch,
                &mut out_frame,
            )
            .unwrap();
    }

    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations across 500 steady-state PDUs, observed {allocs}"
    );

    // Verify Prometheus metrics output is populated
    let metrics = upf.export_prometheus_metrics();
    assert!(metrics.contains("pithroute_pdus_forwarded_total{session_id=\"42\"} 501"));
}
