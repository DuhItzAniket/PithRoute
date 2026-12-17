use std::net::SocketAddr;
use std::sync::Arc;

use dashmap::DashMap;

/// 3GPP TS 29.244 Forwarding Action Rule (FAR).
#[derive(Debug, Clone, Copy)]
pub struct FarRule {
    pub far_id: u32,
    /// Destination egress edge inference server / next-hop UPF socket address.
    pub next_hop: SocketAddr,
    /// Optional egress 3GPP TS 29.281 GTP-U encapsulation `(outer_teid, outer_qfi)`.
    pub outer_gtpu: Option<(u32, u8)>,
}

/// 3GPP TS 29.244 QoS Enforcement Rule (QER) extended for 6G Semantic PDU Sessions.
#[derive(Debug, Clone, Copy)]
pub struct QerRule {
    pub qer_id: u32,
    /// Minimum downstream split-AI accuracy floor in `[0.0, 1.0]`.
    pub accuracy_floor: f32,
    /// Optional hard per-PDU payload cap in bytes (MBR / slot budget override).
    pub max_pdu_bytes: Option<usize>,
    /// Enable Rate-1/3 TMR-FEC + MTU tiling on egress.
    pub enable_mtu_tiling: bool,
}

/// 3GPP TS 29.244 Packet Detection Rule (PDR) linking `(teid, qfi)` to a FAR and QER.
#[derive(Debug, Clone, Copy)]
pub struct PdrRule {
    pub pdr_id: u16,
    pub teid: u32,
    pub qfi: u8,
    pub far: FarRule,
    pub qer: QerRule,
}

/// Lock-free 3GPP TS 29.244 PDR → FAR → QER forwarding table for N3/N9 GTP-U Semantic PDU Sessions.
#[derive(Debug, Default)]
pub struct PfcpTable {
    /// Keyed by `((teid as u64) << 8) | (qfi as u64)`.
    rules: DashMap<u64, Arc<PdrRule>>,
}

impl PfcpTable {
    pub fn new() -> Self {
        Self {
            rules: DashMap::new(),
        }
    }

    #[inline]
    fn key(teid: u32, qfi: u8) -> u64 {
        ((teid as u64) << 8) | ((qfi & 0x3F) as u64)
    }

    /// Install or update a 3GPP PDR → FAR → QER rule (equivalent to PFCP Session Establishment/Modification).
    pub fn install_pdr(&self, rule: PdrRule) {
        self.rules
            .insert(Self::key(rule.teid, rule.qfi), Arc::new(rule));
    }

    /// Lock-free lookup by `(teid, qfi)` with fallback to wildcard `qfi = 0` for TEID-wide rules.
    #[inline]
    pub fn lookup(&self, teid: u32, qfi: u8) -> Option<Arc<PdrRule>> {
        if let Some(r) = self.rules.get(&Self::key(teid, qfi)) {
            return Some(Arc::clone(r.value()));
        }
        if qfi != 0 {
            if let Some(r) = self.rules.get(&Self::key(teid, 0)) {
                return Some(Arc::clone(r.value()));
            }
        }
        None
    }

    pub fn len(&self) -> usize {
        self.rules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }
}
