use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use dashmap::DashMap;

/// Lock-free per-session routing state maintained by `GistUPF`.
///
/// Sessions are created lazily upon first Semantic PDU arrival, eliminating legacy
/// 10–50 ms 5G/6G control-plane PFCP session establishment stalls.
#[derive(Debug)]
pub struct SessionState {
    pub session_id: u64,
    pub next_hop: SocketAddr,
    pub accuracy_floor: f32,
    pub pdus_forwarded: AtomicU64,
    pub bytes_in: AtomicU64,
    pub bytes_out: AtomicU64,
    pub total_processing_ns: AtomicU64,
}

impl SessionState {
    pub fn new(session_id: u64, next_hop: SocketAddr, accuracy_floor: f32) -> Self {
        Self {
            session_id,
            next_hop,
            accuracy_floor,
            pdus_forwarded: AtomicU64::new(0),
            bytes_in: AtomicU64::new(0),
            bytes_out: AtomicU64::new(0),
            total_processing_ns: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn record_forward(&self, bytes_in: u64, bytes_out: u64, proc_ns: u64) {
        self.pdus_forwarded.fetch_add(1, Ordering::Relaxed);
        self.bytes_in.fetch_add(bytes_in, Ordering::Relaxed);
        self.bytes_out.fetch_add(bytes_out, Ordering::Relaxed);
        self.total_processing_ns
            .fetch_add(proc_ns, Ordering::Relaxed);
    }

    pub fn avg_processing_us(&self) -> f64 {
        let count = self.pdus_forwarded.load(Ordering::Relaxed);
        if count == 0 {
            return 0.0;
        }
        (self.total_processing_ns.load(Ordering::Relaxed) as f64 / count as f64) / 1000.0
    }
}

/// Concurrent sharded session table (`DashMap`) with lock-free atomic telemetry counters.
#[derive(Debug)]
pub struct SessionTable {
    sessions: DashMap<u64, Arc<SessionState>>,
    default_next_hop: SocketAddr,
    default_accuracy_floor: f32,
}

impl SessionTable {
    pub fn new(default_next_hop: SocketAddr, default_accuracy_floor: f32) -> Self {
        Self {
            sessions: DashMap::new(),
            default_next_hop,
            default_accuracy_floor,
        }
    }

    /// Explicitly register a session with a custom next-hop and accuracy floor.
    pub fn register(&self, session_id: u64, next_hop: SocketAddr, accuracy_floor: f32) {
        self.sessions.insert(
            session_id,
            Arc::new(SessionState::new(session_id, next_hop, accuracy_floor)),
        );
    }

    /// Look up an existing session or lazily create one on the first packet (zero setup stall).
    #[inline]
    pub fn get_or_lazy_create(&self, session_id: u64) -> Arc<SessionState> {
        if let Some(existing) = self.sessions.get(&session_id) {
            return Arc::clone(existing.value());
        }
        let entry = self.sessions.entry(session_id).or_insert_with(|| {
            Arc::new(SessionState::new(
                session_id,
                self.default_next_hop,
                self.default_accuracy_floor,
            ))
        });
        Arc::clone(entry.value())
    }

    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    pub fn iter(&self) -> dashmap::iter::Iter<'_, u64, Arc<SessionState>> {
        self.sessions.iter()
    }
}
