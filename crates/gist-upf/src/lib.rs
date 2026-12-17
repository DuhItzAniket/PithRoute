#![deny(clippy::undocumented_unsafe_blocks)]

pub mod oracle;
pub mod pfcp;
pub mod quic;
pub mod router;
pub mod session;

#[cfg(feature = "sionna-pyo3")]
pub use oracle::PyO3SionnaOracle;
pub use oracle::{
    shannon_slot_capacity, ChannelOracle, ChannelState, FadingModel, MockFadingOracle,
    ShmChannelOracle, ShmCsiSlot,
};
pub use pfcp::{FarRule, PdrRule, PfcpTable, QerRule};
pub use quic::{make_self_signed_quic_configs, QuicError, QuicGistUpf};
pub use router::{build_ingress_pdu, GistUpf, RouterError, MAX_UDP_DATAGRAM};
pub use session::{SessionState, SessionTable};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bytes::BytesMut;
    use half::f16;
    use pare_upf::{reconstruct_tensor, SnrAdaptivePruner};
    use pith_protocol::{BitmaskView, SemanticPduView, WireDType};
    use tokio::net::UdpSocket;

    use super::*;

    #[tokio::test]
    async fn end_to_end_udp_semantic_routing_and_egress_reconstruction() {
        // Egress edge receiver socket
        let egress = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let egress_addr = egress.local_addr().unwrap();

        // Bind GistUPF with deterministic Rayleigh oracle and SnrAdaptivePruner
        let oracle = Arc::new(MockFadingOracle::new(4.0, 2026, true));
        let policy = Arc::new(SnrAdaptivePruner::default());
        let upf = Arc::new(
            GistUpf::bind(
                "127.0.0.1:0".parse().unwrap(),
                egress_addr,
                0.85,
                oracle,
                policy,
            )
            .await
            .unwrap(),
        );
        let upf_addr = upf.local_addr().unwrap();

        // Spawn single-packet forwarding task
        let upf_task = Arc::clone(&upf);
        let handle = tokio::spawn(async move {
            let mut rx = BytesMut::with_capacity(MAX_UDP_DATAGRAM);
            let mut tx = BytesMut::with_capacity(MAX_UDP_DATAGRAM);
            let mut mask = Vec::new();
            let mut payload = Vec::new();
            upf_task
                .step_once(&mut rx, &mut mask, &mut payload, &mut tx)
                .await
                .unwrap()
        });

        // Build [1, 256, 8, 8] FP16 latent tensor (32,768 bytes — fits comfortably in one UDP frame)
        let shape = [1u16, 256, 8, 8];
        let mut tensor_bytes = Vec::with_capacity(256 * 64 * 2);
        for ch in 0..256u16 {
            let val = f16::from_f32((ch + 1) as f32 * 0.05);
            for _ in 0..64 {
                tensor_bytes.extend_from_slice(&val.to_le_bytes());
            }
        }

        let ingress_pdu = build_ingress_pdu(1001, 7, 42, shape, WireDType::F16, 500, &tensor_bytes);

        let sender = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        sender.send_to(&ingress_pdu, upf_addr).await.unwrap();

        let telemetry = handle.await.unwrap();
        assert_eq!(telemetry.session_id.get(), 1001);
        assert_eq!(telemetry.seq_num.get(), 7);
        assert!(telemetry.bandwidth_saved_pct() > 0.0);
        assert_eq!(upf.sessions().len(), 1);

        // Receive pruned Semantic PDU at egress and reconstruct dense tensor
        let mut recv_buf = vec![0u8; MAX_UDP_DATAGRAM];
        let (n, _) = egress.recv_from(&mut recv_buf).await.unwrap();
        let egress_view = SemanticPduView::parse(&recv_buf[..n]).unwrap();
        assert!(egress_view.header.is_pruned());
        assert_eq!(egress_view.header.session_id.get(), 1001);
        assert!(egress_view.payload.len() < tensor_bytes.len());

        let mask_view = BitmaskView::new(egress_view.importance_mask, 256);
        let mut dense = Vec::new();
        reconstruct_tensor(
            egress_view.payload,
            egress_view.header.shape(),
            egress_view.dtype,
            mask_view,
            &mut dense,
        )
        .unwrap();
        assert_eq!(dense.len(), tensor_bytes.len());
    }

    #[test]
    fn shm_channel_oracle_zero_copy_roundtrip() {
        assert_eq!(ShmCsiSlot::SIZE, 32);
        let path = std::env::temp_dir().join("pithroute_test_csi.shm");
        let num_slots = 64;
        let mut writer = ShmChannelOracle::create_backing_file(&path, num_slots).unwrap();

        let oracle = ShmChannelOracle::open(&path, 5.0).unwrap();
        // Unwritten slot falls back cleanly
        let fallback = oracle.query_link(42, 0);
        assert!((fallback.snr_db - 5.0).abs() < 1e-4);

        // Publish live CSI into slot and verify instant zero-copy visibility
        ShmChannelOracle::write_slot(
            &mut writer,
            num_slots,
            ShmCsiSlot {
                session_id: 42,
                seq_num: 7,
                snr_db: 13.25,
                fading_gain_db: 1.25,
                slot_capacity_bytes: 24_576,
                generation: 1,
            },
        );
        let live = oracle.query_link(42, 7);
        assert!((live.snr_db - 13.25).abs() < 1e-4);
        assert_eq!(live.slot_capacity_bytes, 24_576);
        let _ = std::fs::remove_file(&path);
    }
}
