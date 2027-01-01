use std::net::SocketAddr;
use std::sync::Arc;

use dashmap::DashMap;

/// What to do with packets that arrive on one GTP-U tunnel.
#[derive(Debug, Clone, Copy)]
pub struct ForwardRule {
    pub teid: u32,
    /// QoS flow this rule applies to. Zero matches every flow of the tunnel.
    pub qfi: u8,
    pub next_hop: SocketAddr,
    /// Re-encapsulate on egress with this `(teid, qfi)`.
    pub outer_gtpu: Option<(u32, u8)>,
    /// Passed to the pruning policy, which uses it to cap the pruning ratio. Not a guarantee.
    pub accuracy_floor: f32,
    /// Extra cap on the pruned payload size.
    pub max_pdu_bytes: Option<usize>,
}

/// In-memory lookup table from `(teid, qfi)` to a [`ForwardRule`].
///
/// Rules are installed by calling [`RuleTable::install`]. There is no PFCP (TS 29.244) here:
/// no messages, no association, no usage reports.
#[derive(Debug, Default)]
pub struct RuleTable {
    /// Keyed by `((teid as u64) << 8) | (qfi as u64)`.
    rules: DashMap<u64, Arc<ForwardRule>>,
}

impl RuleTable {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn key(teid: u32, qfi: u8) -> u64 {
        ((teid as u64) << 8) | ((qfi & 0x3F) as u64)
    }

    /// Add a rule, replacing any earlier rule for the same `(teid, qfi)`.
    pub fn install(&self, rule: ForwardRule) {
        self.rules
            .insert(Self::key(rule.teid, rule.qfi), Arc::new(rule));
    }

    pub fn remove(&self, teid: u32, qfi: u8) -> bool {
        self.rules.remove(&Self::key(teid, qfi)).is_some()
    }

    /// Exact match first, then the tunnel-wide rule (`qfi = 0`).
    #[inline]
    pub fn lookup(&self, teid: u32, qfi: u8) -> Option<Arc<ForwardRule>> {
        let exact = self.rules.get(&Self::key(teid, qfi));
        if let Some(r) = exact {
            return Some(Arc::clone(r.value()));
        }
        self.rules
            .get(&Self::key(teid, 0))
            .map(|r| Arc::clone(r.value()))
    }

    pub fn len(&self) -> usize {
        self.rules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }
}
