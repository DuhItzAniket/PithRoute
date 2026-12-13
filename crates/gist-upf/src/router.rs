use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use bytes::{BufMut, Bytes, BytesMut};
use pare_upf::{prune_and_pack, ChannelContext, PruningPolicy, TensorError, TensorView};
use pith_protocol::{
    PduError, SemanticPduHeader, SemanticPduView, TelemetryRecord, FLAG_HAS_BITMASK, FLAG_PRUNED,
};
use thiserror::Error;
use tokio::net::UdpSocket;
use tracing::{debug, warn};
use zerocopy::byteorder::network_endian::{U16, U32};
use zerocopy::IntoBytes;

use crate::oracle::ChannelOracle;
use crate::session::SessionTable;

/// Maximum UDP datagram payload buffer (65,507 bytes for IPv4 UDP).
pub const MAX_UDP_DATAGRAM: usize = 65_535;

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("PDU parse error: {0}")]
    Pdu(#[from] PduError),

    #[error("tensor error: {0}")]
    Tensor(#[from] TensorError),
}

/// Core async Semantic 6G User Plane Function (`GistUPF`).
///
/// Terminates Semantic PDU sessions over UDP, parses headers zero-copy via `zerocopy`,
/// queries live channel SNR/CSI via `ChannelOracle`, invokes `PareUPF` to adaptively
/// prune latent feature channels, and forwards the compact sparse PDU to the egress edge.
pub struct GistUpf {
    socket: UdpSocket,
    sessions: Arc<SessionTable>,
    oracle: Arc<dyn ChannelOracle>,
    policy: Arc<dyn PruningPolicy>,
}

impl GistUpf {
    pub async fn bind(
        bind_addr: SocketAddr,
        default_next_hop: SocketAddr,
        default_accuracy_floor: f32,
        oracle: Arc<dyn ChannelOracle>,
        policy: Arc<dyn PruningPolicy>,
    ) -> Result<Self, RouterError> {
        let socket = UdpSocket::bind(bind_addr).await?;
        let sessions = Arc::new(SessionTable::new(default_next_hop, default_accuracy_floor));
        Ok(Self {
            socket,
            sessions,
            oracle,
            policy,
        })
    }

    pub fn local_addr(&self) -> Result<SocketAddr, RouterError> {
        Ok(self.socket.local_addr()?)
    }

    pub fn sessions(&self) -> &Arc<SessionTable> {
        &self.sessions
    }

    /// Process a single raw Semantic PDU `Bytes` buffer (zero-copy ingress parsing)
    /// and produce a pruned egress frame + `TelemetryRecord`.
    pub fn process_pdu(
        &self,
        raw_frame: &Bytes,
        mask_scratch: &mut Vec<u8>,
        payload_scratch: &mut Vec<u8>,
        out_frame: &mut BytesMut,
    ) -> Result<(SocketAddr, TelemetryRecord), RouterError> {
        let t0 = Instant::now();

        // 1. Zero-copy header + payload view directly over `Bytes`
        let view = SemanticPduView::parse(raw_frame)?;
        let session_id = view.header.session_id.get();
        let seq_num = view.header.seq_num.get();
        let shape = view.header.shape();

        // 2. Lazy lock-free session lookup (zero control-plane setup stall)
        let session = self.sessions.get_or_lazy_create(session_id);

        // 3. Query live per-link wireless SNR/CSI
        let link = self.oracle.query_link(session_id, seq_num);

        // 4. Invoke PareUPF channel-adaptive pruning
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

        // 5. Assemble egress Semantic PDU frame (header + bitmask + sparse payload)
        let mut out_hdr = *view.header;
        out_hdr.flags |= FLAG_PRUNED | FLAG_HAS_BITMASK;
        out_hdr.pruning_mode = decision.policy_id;
        out_hdr.set_pruning_ratio(decision.pruning_ratio);
        out_hdr.set_snr_db(link.snr_db);
        out_hdr.mask_len = U16::new(mask_scratch.len() as u16);
        out_hdr.payload_len = U32::new(payload_scratch.len() as u32);

        out_frame.clear();
        out_frame.reserve(out_hdr.total_frame_len());
        out_frame.put_slice(out_hdr.as_bytes());
        out_frame.put_slice(mask_scratch);
        out_frame.put_slice(payload_scratch);

        let proc_ns = t0.elapsed().as_nanos().min(u32::MAX as u128) as u32;
        session.record_forward(
            raw_frame.len() as u64,
            out_frame.len() as u64,
            proc_ns as u64,
        );

        let telemetry = TelemetryRecord::new(
            session_id,
            seq_num,
            raw_frame.len() as u32,
            out_frame.len() as u32,
            proc_ns,
            link.snr_db,
            decision.pruning_ratio,
        );

        Ok((session.next_hop, telemetry))
    }

    /// Receive and forward a single UDP Semantic PDU.
    pub async fn step_once(
        &self,
        rx_buf: &mut BytesMut,
        mask_scratch: &mut Vec<u8>,
        payload_scratch: &mut Vec<u8>,
        tx_buf: &mut BytesMut,
    ) -> Result<TelemetryRecord, RouterError> {
        rx_buf.clear();
        rx_buf.resize(MAX_UDP_DATAGRAM, 0);
        let (n, src) = self.socket.recv_from(rx_buf).await?;
        rx_buf.truncate(n);

        // Freeze into immutable `Bytes` view without copying tensor payload
        let raw_frame = rx_buf.split().freeze();
        let (next_hop, telemetry) =
            self.process_pdu(&raw_frame, mask_scratch, payload_scratch, tx_buf)?;

        self.socket.send_to(tx_buf, next_hop).await?;
        debug!(
            src = %src,
            dst = %next_hop,
            session_id = telemetry.session_id.get(),
            seq = telemetry.seq_num.get(),
            snr_db = telemetry.snr_centidb.get() as f32 / 100.0,
            saved_pct = format_args!("{:.1}%", telemetry.bandwidth_saved_pct()),
            proc_us = format_args!("{:.1}", telemetry.processing_ns.get() as f64 / 1000.0),
            "forwarded semantic PDU"
        );

        Ok(telemetry)
    }

    /// Run the async `GistUPF` forwarding loop until cancelled.
    pub async fn run_forever(&self) -> Result<(), RouterError> {
        let mut rx_buf = BytesMut::with_capacity(MAX_UDP_DATAGRAM);
        let mut tx_buf = BytesMut::with_capacity(MAX_UDP_DATAGRAM);
        let mut mask_scratch = Vec::with_capacity(64);
        let mut payload_scratch = Vec::with_capacity(MAX_UDP_DATAGRAM);

        loop {
            if let Err(err) = self
                .step_once(
                    &mut rx_buf,
                    &mut mask_scratch,
                    &mut payload_scratch,
                    &mut tx_buf,
                )
                .await
            {
                warn!(error = %err, "dropped malformed semantic PDU");
            }
        }
    }
}

/// Helper to build an unpruned ingress Semantic PDU frame for tests and clients.
pub fn build_ingress_pdu(
    session_id: u64,
    seq_num: u32,
    task_id: u32,
    shape: [u16; 4],
    dtype: pith_protocol::WireDType,
    deadline_us: u32,
    tensor_bytes: &[u8],
) -> Bytes {
    let hdr = SemanticPduHeader::new(
        session_id,
        seq_num,
        task_id,
        shape,
        dtype,
        deadline_us,
        0,
        tensor_bytes.len() as u32,
    );
    let mut buf = BytesMut::with_capacity(hdr.total_frame_len());
    buf.put_slice(hdr.as_bytes());
    buf.put_slice(tensor_bytes);
    buf.freeze()
}
