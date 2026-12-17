use std::fmt::Write as _;
use std::net::SocketAddr;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use bytes::{BufMut, Bytes, BytesMut};
use pare_upf::{prune_and_pack, ChannelContext, PruningPolicy, TensorError, TensorView};
use pith_protocol::{
    encode_gtpu_gpdu, GtpuError, GtpuView, PduError, SemanticPduHeader, SemanticPduView,
    TelemetryRecord, FLAG_HAS_BITMASK, FLAG_PRUNED, PITH_MAGIC,
};
use thiserror::Error;
use tokio::net::UdpSocket;
use tracing::{debug, warn};
use zerocopy::byteorder::network_endian::{U16, U32};
use zerocopy::IntoBytes;

use crate::oracle::ChannelOracle;
use crate::pfcp::PfcpTable;
use crate::session::SessionTable;

/// Maximum UDP datagram payload buffer (65,507 bytes for IPv4 UDP).
pub const MAX_UDP_DATAGRAM: usize = 65_535;

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("PDU parse error: {0}")]
    Pdu(#[from] PduError),

    #[error("3GPP GTP-U parse error: {0}")]
    Gtpu(#[from] GtpuError),

    #[error("tensor error: {0}")]
    Tensor(#[from] TensorError),
}

/// Core async Semantic 6G User Plane Function (`GistUPF`).
///
/// Supports both:
/// - **3GPP TS 29.281 N3/N9 GTP-U encapsulated** Semantic PDUs routed via lock-free
///   **3GPP TS 29.244 PDR → FAR → QER** rules (`PfcpTable`), and
/// - **Native `PITH` Semantic PDUs** with lazy `DashMap` session creation.
///
/// Steady-state packet processing (`process_pdu_slice` + `step_once_zero_alloc`) executes
/// with **0 heap allocations** over pre-allocated reusable buffers.
pub struct GistUpf {
    socket: UdpSocket,
    sessions: Arc<SessionTable>,
    pfcp: Arc<PfcpTable>,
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
        let pfcp = Arc::new(PfcpTable::new());
        Ok(Self {
            socket,
            sessions,
            pfcp,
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

    pub fn pfcp(&self) -> &Arc<PfcpTable> {
        &self.pfcp
    }

    /// True **zero-allocation** steady-state packet processing over a borrowed wire slice `&[u8]`.
    ///
    /// Automatically detects 3GPP TS 29.281 GTP-U encapsulation (`0x30..=0x37` + `0xFF`) vs.
    /// native `PITH` frames, applies PDR→FAR→QER rules, queries `ChannelOracle`, invokes `PareUPF`,
    /// and writes the egress frame (optionally GTP-U re-encapsulated) into `out_frame`.
    pub fn process_pdu_slice(
        &self,
        raw_wire: &[u8],
        mask_scratch: &mut Vec<u8>,
        payload_scratch: &mut Vec<u8>,
        inner_scratch: &mut Vec<u8>,
        out_frame: &mut Vec<u8>,
    ) -> Result<(SocketAddr, TelemetryRecord), RouterError> {
        let t0 = Instant::now();

        // 1. Optional 3GPP TS 29.281 GTP-U decapsulation + TS 29.244 PDR->FAR->QER lookup
        let (pith_slice, pdr_rule) =
            if raw_wire.len() >= 8 && &raw_wire[..4] != PITH_MAGIC.as_slice() {
                let gtpu = GtpuView::parse(raw_wire)?;
                let qfi = gtpu.qfi.unwrap_or(0);
                let rule = self.pfcp.lookup(gtpu.teid, qfi);
                (gtpu.payload, rule)
            } else {
                (raw_wire, None)
            };

        // 2. Zero-copy SemanticPduHeader + payload view
        let view = SemanticPduView::parse(pith_slice)?;
        let session_id = view.header.session_id.get();
        let seq_num = view.header.seq_num.get();
        let shape = view.header.shape();

        // 3. Lock-free lazy session state (zero PFCP setup stall for native flows)
        let session = self.sessions.get_or_lazy_create(session_id);

        let (next_hop, accuracy_floor, qer_cap, outer_gtpu) = match pdr_rule {
            Some(ref r) => (
                r.far.next_hop,
                r.qer.accuracy_floor,
                r.qer.max_pdu_bytes,
                r.far.outer_gtpu,
            ),
            None => (session.next_hop, session.accuracy_floor, None, None),
        };

        // 4. Query live per-link wireless SNR/CSI (Mock / zero-GIL ShmChannelOracle / PyO3)
        let link = self.oracle.query_link(session_id, seq_num);
        let effective_budget = match qer_cap {
            Some(cap) => link.slot_capacity_bytes.min(cap),
            None => link.slot_capacity_bytes,
        };

        // 5. Invoke PareUPF channel-adaptive pruning (stack-allocated top-k for C <= 1024)
        let tensor = TensorView::new(view.payload, shape, view.dtype)?;
        let ctx = ChannelContext {
            snr_db: link.snr_db,
            target_bit_budget_bytes: Some(effective_budget),
            accuracy_floor,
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

        // 6. Assemble egress Semantic PDU (and optional 3GPP GTP-U outer header) into pre-allocated buffers
        let mut out_hdr = *view.header;
        out_hdr.flags |= FLAG_PRUNED | FLAG_HAS_BITMASK;
        out_hdr.pruning_mode = decision.policy_id;
        out_hdr.set_pruning_ratio(decision.pruning_ratio);
        out_hdr.set_snr_db(link.snr_db);
        out_hdr.mask_len = U16::new(mask_scratch.len() as u16);
        out_hdr.payload_len = U32::new(payload_scratch.len() as u32);

        if let Some((out_teid, out_qfi)) = outer_gtpu {
            inner_scratch.clear();
            inner_scratch.extend_from_slice(out_hdr.as_bytes());
            inner_scratch.extend_from_slice(mask_scratch);
            inner_scratch.extend_from_slice(payload_scratch);
            encode_gtpu_gpdu(out_teid, out_qfi, seq_num as u16, inner_scratch, out_frame);
        } else {
            out_frame.clear();
            out_frame.extend_from_slice(out_hdr.as_bytes());
            out_frame.extend_from_slice(mask_scratch);
            out_frame.extend_from_slice(payload_scratch);
        }

        let proc_ns = t0.elapsed().as_nanos().min(u32::MAX as u128) as u32;
        session.record_forward(
            raw_wire.len() as u64,
            out_frame.len() as u64,
            proc_ns as u64,
        );

        let telemetry = TelemetryRecord::new(
            session_id,
            seq_num,
            raw_wire.len() as u32,
            out_frame.len() as u32,
            proc_ns,
            link.snr_db,
            decision.pruning_ratio,
        );

        Ok((next_hop, telemetry))
    }

    /// Backwards-compatible `Bytes` / `BytesMut` wrapper around `process_pdu_slice`.
    pub fn process_pdu(
        &self,
        raw_frame: &Bytes,
        mask_scratch: &mut Vec<u8>,
        payload_scratch: &mut Vec<u8>,
        out_frame: &mut BytesMut,
    ) -> Result<(SocketAddr, TelemetryRecord), RouterError> {
        let mut inner_scratch = Vec::new();
        let mut out_vec = Vec::with_capacity(raw_frame.len());
        let res = self.process_pdu_slice(
            raw_frame,
            mask_scratch,
            payload_scratch,
            &mut inner_scratch,
            &mut out_vec,
        )?;
        out_frame.clear();
        out_frame.put_slice(&out_vec);
        Ok(res)
    }

    /// Receive and forward a single UDP Semantic PDU with **zero per-packet heap allocations**.
    pub async fn step_once_zero_alloc(
        &self,
        rx_slab: &mut [u8],
        mask_scratch: &mut Vec<u8>,
        payload_scratch: &mut Vec<u8>,
        inner_scratch: &mut Vec<u8>,
        tx_buf: &mut Vec<u8>,
    ) -> Result<TelemetryRecord, RouterError> {
        let (n, src) = self.socket.recv_from(rx_slab).await?;
        let (next_hop, telemetry) = self.process_pdu_slice(
            &rx_slab[..n],
            mask_scratch,
            payload_scratch,
            inner_scratch,
            tx_buf,
        )?;

        self.socket.send_to(tx_buf, next_hop).await?;
        debug!(
            src = %src,
            dst = %next_hop,
            session_id = telemetry.session_id.get(),
            seq = telemetry.seq_num.get(),
            snr_db = telemetry.snr_centidb.get() as f32 / 100.0,
            saved_pct = format_args!("{:.1}%", telemetry.bandwidth_saved_pct()),
            proc_us = format_args!("{:.1}", telemetry.processing_ns.get() as f64 / 1000.0),
            "forwarded semantic PDU (zero-alloc)"
        );

        Ok(telemetry)
    }

    /// Backwards-compatible single-packet step helper.
    pub async fn step_once(
        &self,
        rx_buf: &mut BytesMut,
        mask_scratch: &mut Vec<u8>,
        payload_scratch: &mut Vec<u8>,
        tx_buf: &mut BytesMut,
    ) -> Result<TelemetryRecord, RouterError> {
        rx_buf.resize(MAX_UDP_DATAGRAM, 0);
        let (n, _src) = self.socket.recv_from(rx_buf).await?;
        let mut inner_scratch = Vec::with_capacity(MAX_UDP_DATAGRAM);
        let mut tx_vec = Vec::with_capacity(MAX_UDP_DATAGRAM);
        let (next_hop, telemetry) = self.process_pdu_slice(
            &rx_buf[..n],
            mask_scratch,
            payload_scratch,
            &mut inner_scratch,
            &mut tx_vec,
        )?;
        tx_buf.clear();
        tx_buf.put_slice(&tx_vec);
        self.socket.send_to(tx_buf, next_hop).await?;
        Ok(telemetry)
    }

    /// Run the zero-allocation async `GistUPF` forwarding loop until cancelled.
    pub async fn run_forever(&self) -> Result<(), RouterError> {
        let mut rx_slab = vec![0u8; MAX_UDP_DATAGRAM];
        let mut tx_buf = Vec::with_capacity(MAX_UDP_DATAGRAM);
        let mut inner_scratch = Vec::with_capacity(MAX_UDP_DATAGRAM);
        let mut mask_scratch = Vec::with_capacity(128);
        let mut payload_scratch = Vec::with_capacity(MAX_UDP_DATAGRAM);

        loop {
            if let Err(err) = self
                .step_once_zero_alloc(
                    &mut rx_slab,
                    &mut mask_scratch,
                    &mut payload_scratch,
                    &mut inner_scratch,
                    &mut tx_buf,
                )
                .await
            {
                warn!(error = %err, "dropped malformed semantic PDU");
            }
        }
    }

    /// Render a Prometheus / OpenMetrics text-format telemetry scrape snapshot of all active sessions.
    pub fn export_prometheus_metrics(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("# HELP pithroute_pdus_forwarded_total Total Semantic PDUs forwarded\n");
        out.push_str("# TYPE pithroute_pdus_forwarded_total counter\n");
        out.push_str("# HELP pithroute_bytes_in_total Total ingress payload bytes\n");
        out.push_str("# TYPE pithroute_bytes_in_total counter\n");
        out.push_str("# HELP pithroute_bytes_out_total Total pruned egress payload bytes\n");
        out.push_str("# TYPE pithroute_bytes_out_total counter\n");

        for entry in self.sessions.iter() {
            let s = entry.value();
            let sid = s.session_id;
            let _ = writeln!(
                out,
                "pithroute_pdus_forwarded_total{{session_id=\"{sid}\"}} {}",
                s.pdus_forwarded.load(Ordering::Relaxed)
            );
            let _ = writeln!(
                out,
                "pithroute_bytes_in_total{{session_id=\"{sid}\"}} {}",
                s.bytes_in.load(Ordering::Relaxed)
            );
            let _ = writeln!(
                out,
                "pithroute_bytes_out_total{{session_id=\"{sid}\"}} {}",
                s.bytes_out.load(Ordering::Relaxed)
            );
        }
        out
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
