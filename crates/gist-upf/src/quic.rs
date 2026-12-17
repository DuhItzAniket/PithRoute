use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use bytes::{BufMut, Bytes, BytesMut};
use pare_upf::{prune_and_pack, ChannelContext, PruningPolicy, TensorView};
use pith_protocol::{SemanticPduView, TelemetryRecord, FLAG_HAS_BITMASK, FLAG_PRUNED};
use quinn::{ClientConfig, Endpoint, ServerConfig, TransportConfig};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use thiserror::Error;
use zerocopy::byteorder::network_endian::{U16, U32};
use zerocopy::IntoBytes;

use crate::oracle::ChannelOracle;
use crate::router::RouterError;
use crate::session::SessionTable;

#[derive(Debug, Error)]
pub enum QuicError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("certificate generation error: {0}")]
    CertGen(String),

    #[error("TLS config error: {0}")]
    Tls(String),

    #[error("QUIC connection error: {0}")]
    Connection(#[from] quinn::ConnectionError),

    #[error("QUIC connect error: {0}")]
    Connect(#[from] quinn::ConnectError),

    #[error("QUIC datagram send error: {0}")]
    SendDatagram(#[from] quinn::SendDatagramError),

    #[error("router processing error: {0}")]
    Router(#[from] RouterError),
}

/// Generate a self-signed TLS certificate + matching QUIC server & client configs
/// with **RFC 9221 Unreliable Datagrams** enabled (zero head-of-line blocking).
pub fn make_self_signed_quic_configs(
    max_udp_payload_size: u16,
) -> Result<(ServerConfig, ClientConfig), QuicError> {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();

    let cert = rcgen::generate_simple_self_signed(vec!["localhost".to_string()])
        .map_err(|e| QuicError::CertGen(e.to_string()))?;
    let cert_der = CertificateDer::from(cert.cert);
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(cert.key_pair.serialize_der()));

    let mut transport = TransportConfig::default();
    transport.datagram_receive_buffer_size(Some(2 * 1024 * 1024));
    transport.datagram_send_buffer_size(2 * 1024 * 1024);
    transport.initial_mtu(max_udp_payload_size.max(1200));
    transport.min_mtu(max_udp_payload_size.max(1200));
    let transport = Arc::new(transport);

    // Server TLS config
    let mut server_config = ServerConfig::with_single_cert(vec![cert_der.clone()], key_der)
        .map_err(|e| QuicError::Tls(e.to_string()))?;
    server_config.transport_config(Arc::clone(&transport));

    // Client TLS config trusting the generated certificate
    let mut roots = rustls::RootCertStore::empty();
    roots
        .add(cert_der)
        .map_err(|e| QuicError::Tls(e.to_string()))?;
    let mut client_config = ClientConfig::with_root_certificates(Arc::new(roots))
        .map_err(|e| QuicError::Tls(e.to_string()))?;
    client_config.transport_config(transport);

    Ok((server_config, client_config))
}

/// QUIC (RFC 9221 Unreliable Datagram) Semantic 6G UPF endpoint.
///
/// Terminates encrypted, authenticated Semantic PDU Sessions with zero head-of-line
/// blocking, parses `Bytes` datagrams zero-copy via `zerocopy`, invokes `PareUPF`
/// adaptive pruning, and emits compact sparse datagrams to the egress peer.
pub struct QuicGistUpf {
    endpoint: Endpoint,
    sessions: Arc<SessionTable>,
    oracle: Arc<dyn ChannelOracle>,
    policy: Arc<dyn PruningPolicy>,
}

impl QuicGistUpf {
    pub fn bind(
        bind_addr: SocketAddr,
        server_config: ServerConfig,
        default_next_hop: SocketAddr,
        default_accuracy_floor: f32,
        oracle: Arc<dyn ChannelOracle>,
        policy: Arc<dyn PruningPolicy>,
    ) -> Result<Self, QuicError> {
        let endpoint = Endpoint::server(server_config, bind_addr)?;
        let sessions = Arc::new(SessionTable::new(default_next_hop, default_accuracy_floor));
        Ok(Self {
            endpoint,
            sessions,
            oracle,
            policy,
        })
    }

    pub fn local_addr(&self) -> Result<SocketAddr, QuicError> {
        Ok(self.endpoint.local_addr()?)
    }

    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// Prune one incoming QUIC datagram `Bytes` zero-copy into a compact egress `Bytes` datagram.
    pub fn prune_datagram(
        &self,
        raw_frame: &Bytes,
        mask_scratch: &mut Vec<u8>,
        payload_scratch: &mut Vec<u8>,
    ) -> Result<(Bytes, TelemetryRecord), RouterError> {
        let t0 = Instant::now();
        let view = SemanticPduView::parse(raw_frame)?;
        let session_id = view.header.session_id.get();
        let seq_num = view.header.seq_num.get();
        let shape = view.header.shape();

        let session = self.sessions.get_or_lazy_create(session_id);
        let link = self.oracle.query_link(session_id, seq_num);

        let tensor = TensorView::new(view.payload, shape, view.dtype)?;
        let ctx = ChannelContext {
            snr_db: link.snr_db,
            target_bit_budget_bytes: Some(link.slot_capacity_bytes),
            accuracy_floor: session.accuracy_floor,
            deadline_us: view.header.deadline_us.get(),
            sensitivity_weights: None,
        };

        let decision = prune_and_pack(
            self.policy.as_ref(),
            &tensor,
            &ctx,
            mask_scratch,
            payload_scratch,
        )?;

        let mut out_hdr = *view.header;
        out_hdr.flags |= FLAG_PRUNED | FLAG_HAS_BITMASK;
        out_hdr.pruning_mode = decision.policy_id;
        out_hdr.set_pruning_ratio(decision.pruning_ratio);
        out_hdr.set_snr_db(link.snr_db);
        out_hdr.mask_len = U16::new(mask_scratch.len() as u16);
        out_hdr.payload_len = U32::new(payload_scratch.len() as u32);

        let mut out = BytesMut::with_capacity(out_hdr.total_frame_len());
        out.put_slice(out_hdr.as_bytes());
        out.put_slice(mask_scratch);
        out.put_slice(payload_scratch);

        let proc_ns = t0.elapsed().as_nanos().min(u32::MAX as u128) as u32;
        session.record_forward(raw_frame.len() as u64, out.len() as u64, proc_ns as u64);

        let telemetry = TelemetryRecord::new(
            session_id,
            seq_num,
            raw_frame.len() as u32,
            out.len() as u32,
            proc_ns,
            link.snr_db,
            decision.pruning_ratio,
        );

        Ok((out.freeze(), telemetry))
    }

    /// Accept one QUIC Semantic PDU Session, prune its RFC 9221 datagram, and send it back.
    /// Returns the active `Connection` alongside `TelemetryRecord` so the caller controls shutdown.
    pub async fn serve_one_datagram(
        &self,
    ) -> Result<(quinn::Connection, TelemetryRecord), QuicError> {
        let incoming = self
            .endpoint
            .accept()
            .await
            .ok_or_else(|| QuicError::Tls("QUIC endpoint closed".into()))?;
        let conn = incoming.await?;
        let raw = conn.read_datagram().await?;

        let mut mask_scratch = Vec::with_capacity(64);
        let mut payload_scratch = Vec::with_capacity(raw.len());
        let (pruned_frame, telemetry) =
            self.prune_datagram(&raw, &mut mask_scratch, &mut payload_scratch)?;

        conn.send_datagram(pruned_frame)?;
        Ok((conn, telemetry))
    }

    /// Continuously prune and echo/forward all incoming RFC 9221 unreliable datagrams on one
    /// active QUIC session using reusable scratch buffers (zero head-of-line blocking).
    pub async fn serve_session(self: Arc<Self>, conn: quinn::Connection) -> usize {
        let mut mask_scratch = Vec::with_capacity(64);
        let mut payload_scratch = Vec::with_capacity(2048);
        let mut served = 0usize;

        while let Ok(raw) = conn.read_datagram().await {
            if let Ok((pruned_frame, _telemetry)) =
                self.prune_datagram(&raw, &mut mask_scratch, &mut payload_scratch)
            {
                if conn.send_datagram(pruned_frame).is_ok() {
                    served += 1;
                }
            }
        }
        served
    }

    /// Run a concurrent multi-session QUIC RFC 9221 Semantic UPF server spawning one async task per session.
    pub async fn serve_forever(self: Arc<Self>) {
        while let Some(incoming) = self.endpoint.accept().await {
            let upf = Arc::clone(&self);
            tokio::spawn(async move {
                if let Ok(conn) = incoming.await {
                    upf.serve_session(conn).await;
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle::{FadingModel, MockFadingOracle};
    use crate::router::build_ingress_pdu;
    use half::f16;
    use pare_upf::{reconstruct_tensor, SnrAdaptivePruner};
    use pith_protocol::{BitmaskView, WireDType};

    #[tokio::test]
    async fn end_to_end_quic_rfc9221_semantic_routing() {
        let (server_cfg, client_cfg) = make_self_signed_quic_configs(1400).unwrap();
        let oracle = Arc::new(MockFadingOracle::with_model(4.0, 2026, FadingModel::TdlC));
        let policy = Arc::new(SnrAdaptivePruner::default());

        let upf = Arc::new(
            QuicGistUpf::bind(
                "127.0.0.1:0".parse().unwrap(),
                server_cfg,
                "127.0.0.1:9999".parse().unwrap(),
                0.85,
                oracle,
                policy,
            )
            .unwrap(),
        );
        let upf_addr = upf.local_addr().unwrap();

        let server_task = {
            let upf = Arc::clone(&upf);
            tokio::spawn(async move { upf.serve_one_datagram().await.unwrap() })
        };

        // Connect QUIC client with RFC 9221 datagrams enabled
        let mut client = Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
        client.set_default_client_config(client_cfg);
        let conn = client
            .connect(upf_addr, "localhost")
            .unwrap()
            .await
            .unwrap();

        // Build [1, 32, 4, 4] FP16 latent tensor (1,024 bytes — fits inside standard 1,400B QUIC datagram)
        let shape = [1u16, 32, 4, 4];
        let mut tensor_bytes = Vec::with_capacity(32 * 16 * 2);
        for ch in 0..32u16 {
            let v = f16::from_f32((ch + 1) as f32 * 0.1);
            for _ in 0..16 {
                tensor_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let ingress = build_ingress_pdu(777, 3, 12, shape, WireDType::F16, 500, &tensor_bytes);
        conn.send_datagram(ingress).unwrap();

        let (_server_conn, telemetry) = server_task.await.unwrap();
        let pruned_reply = conn.read_datagram().await.unwrap();

        assert_eq!(telemetry.session_id.get(), 777);
        assert!(telemetry.bandwidth_saved_pct() > 0.0);

        let view = SemanticPduView::parse(&pruned_reply).unwrap();
        assert!(view.header.is_pruned());
        assert!(view.payload.len() < tensor_bytes.len());

        let mask_view = BitmaskView::new(view.importance_mask, 32);
        let mut dense = Vec::new();
        reconstruct_tensor(
            view.payload,
            view.header.shape(),
            view.dtype,
            mask_view,
            &mut dense,
        )
        .unwrap();
        assert_eq!(dense.len(), tensor_bytes.len());
    }
}
