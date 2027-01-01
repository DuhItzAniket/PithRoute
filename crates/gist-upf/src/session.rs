use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use dashmap::mapref::entry::Entry;
use dashmap::DashMap;
use thiserror::Error;

/// Bounds on the session table. Senders choose session IDs, so without a limit they could
/// exhaust memory.
#[derive(Debug, Clone, Copy)]
pub struct SessionLimits {
    pub max_sessions: usize,
    /// Sessions created by traffic are dropped after this long without a packet.
    pub idle_timeout: Duration,
}

impl Default for SessionLimits {
    fn default() -> Self {
        Self {
            max_sessions: 4_096,
            idle_timeout: Duration::from_secs(60),
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
#[error("session table is full ({0} sessions)")]
pub struct SessionTableFull(pub usize);

/// Per-session routing state and counters.
#[derive(Debug)]
pub struct SessionState {
    pub session_id: u64,
    pub next_hop: SocketAddr,
    pub accuracy_floor: f32,
    pub pdus_forwarded: AtomicU64,
    pub bytes_in: AtomicU64,
    pub bytes_out: AtomicU64,
    pub total_processing_ns: AtomicU64,
    /// Registered by the operator: never expires.
    registered: bool,
    /// Milliseconds since the table was created.
    last_seen_ms: AtomicU64,
}

impl SessionState {
    fn new(
        session_id: u64,
        next_hop: SocketAddr,
        accuracy_floor: f32,
        registered: bool,
        now_ms: u64,
    ) -> Self {
        Self {
            session_id,
            next_hop,
            accuracy_floor,
            pdus_forwarded: AtomicU64::new(0),
            bytes_in: AtomicU64::new(0),
            bytes_out: AtomicU64::new(0),
            total_processing_ns: AtomicU64::new(0),
            registered,
            last_seen_ms: AtomicU64::new(now_ms),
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

    fn expired(&self, now_ms: u64, idle_ms: u64) -> bool {
        !self.registered
            && now_ms.saturating_sub(self.last_seen_ms.load(Ordering::Relaxed)) > idle_ms
    }
}

/// Bounded session table on a sharded map. Each shard has a reader-writer lock.
#[derive(Debug)]
pub struct SessionTable {
    sessions: DashMap<u64, Arc<SessionState>>,
    /// Number of sessions, kept apart because `DashMap::len` locks every shard.
    count: AtomicUsize,
    limits: SessionLimits,
    started: Instant,
    /// Earliest time of the next cleanup, so a flood of new IDs cannot force a scan per packet.
    next_sweep_ms: AtomicU64,
    default_next_hop: SocketAddr,
    default_accuracy_floor: f32,
}

const SWEEP_INTERVAL_MS: u64 = 1_000;

impl SessionTable {
    pub fn new(default_next_hop: SocketAddr, default_accuracy_floor: f32) -> Self {
        Self::with_limits(
            default_next_hop,
            default_accuracy_floor,
            SessionLimits::default(),
        )
    }

    pub fn with_limits(
        default_next_hop: SocketAddr,
        default_accuracy_floor: f32,
        limits: SessionLimits,
    ) -> Self {
        Self {
            sessions: DashMap::new(),
            count: AtomicUsize::new(0),
            limits,
            started: Instant::now(),
            next_sweep_ms: AtomicU64::new(0),
            default_next_hop,
            default_accuracy_floor,
        }
    }

    /// An empty table with the same defaults and other limits.
    pub(crate) fn reconfigured(&self, limits: SessionLimits) -> Self {
        Self::with_limits(self.default_next_hop, self.default_accuracy_floor, limits)
    }

    fn now_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    fn idle_ms(&self) -> u64 {
        self.limits.idle_timeout.as_millis() as u64
    }

    /// Take one place, or give it back and refuse when the table is full.
    fn reserve(&self) -> Result<(), SessionTableFull> {
        let max = self.limits.max_sessions;
        if self.count.fetch_add(1, Ordering::Relaxed) >= max {
            self.count.fetch_sub(1, Ordering::Relaxed);
            return Err(SessionTableFull(max));
        }
        Ok(())
    }

    /// Register a session that does not expire. It still counts towards the limit.
    pub fn register(
        &self,
        session_id: u64,
        next_hop: SocketAddr,
        accuracy_floor: f32,
    ) -> Result<(), SessionTableFull> {
        let state = SessionState::new(session_id, next_hop, accuracy_floor, true, self.now_ms());
        match self.sessions.entry(session_id) {
            Entry::Occupied(mut e) => {
                e.insert(Arc::new(state));
            }
            Entry::Vacant(e) => {
                self.reserve()?;
                e.insert(Arc::new(state));
            }
        }
        Ok(())
    }

    /// Look up a session, creating it on its first packet if the table has room.
    #[inline]
    pub fn get_or_create(&self, session_id: u64) -> Result<Arc<SessionState>, SessionTableFull> {
        self.get_or_create_at(session_id, self.now_ms())
    }

    fn get_or_create_at(
        &self,
        session_id: u64,
        now_ms: u64,
    ) -> Result<Arc<SessionState>, SessionTableFull> {
        if let Some(found) = self.sessions.get(&session_id) {
            if !found.expired(now_ms, self.idle_ms()) {
                found.last_seen_ms.fetch_max(now_ms, Ordering::Relaxed);
                return Ok(Arc::clone(found.value()));
            }
        }
        if self.count.load(Ordering::Relaxed) >= self.limits.max_sessions {
            self.sweep_at(now_ms);
        }
        let fresh = || {
            Arc::new(SessionState::new(
                session_id,
                self.default_next_hop,
                self.default_accuracy_floor,
                false,
                now_ms,
            ))
        };
        match self.sessions.entry(session_id) {
            Entry::Occupied(mut e) => {
                if e.get().expired(now_ms, self.idle_ms()) {
                    e.insert(fresh());
                }
                Ok(Arc::clone(e.get()))
            }
            Entry::Vacant(e) => {
                self.reserve()?;
                Ok(Arc::clone(e.insert(fresh()).value()))
            }
        }
    }

    /// Remove idle sessions, at most once per [`SWEEP_INTERVAL_MS`].
    fn sweep_at(&self, now_ms: u64) {
        let due = self.next_sweep_ms.load(Ordering::Relaxed);
        if now_ms < due
            || self
                .next_sweep_ms
                .compare_exchange(
                    due,
                    now_ms + SWEEP_INTERVAL_MS,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_err()
        {
            return;
        }
        let idle_ms = self.idle_ms();
        let mut removed = 0;
        self.sessions.retain(|_, s| {
            let drop = s.expired(now_ms, idle_ms);
            removed += usize::from(drop);
            !drop
        });
        self.count.fetch_sub(removed, Ordering::Relaxed);
    }

    pub fn len(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn iter(&self) -> dashmap::iter::Iter<'_, u64, Arc<SessionState>> {
        self.sessions.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(max_sessions: usize) -> SessionTable {
        let limits = SessionLimits {
            max_sessions,
            idle_timeout: Duration::from_millis(100),
        };
        SessionTable::with_limits("127.0.0.1:1".parse().unwrap(), 0.85, limits)
    }

    #[test]
    fn full_table_refuses_new_sessions_but_keeps_existing_ones() {
        let t = table(3);
        for id in 0..3 {
            t.get_or_create_at(id, 0).unwrap();
        }
        for id in 3..1_000 {
            assert_eq!(t.get_or_create_at(id, 50).unwrap_err(), SessionTableFull(3));
        }
        assert!(t.get_or_create_at(1, 50).is_ok());
        assert_eq!((t.len(), t.sessions.len()), (3, 3));
    }

    #[test]
    fn idle_sessions_expire_and_make_room() {
        let t = table(2);
        t.get_or_create_at(1, 0).unwrap();
        t.get_or_create_at(2, 0).unwrap();
        t.get_or_create_at(2, 90).unwrap(); // session 2 stays active
        t.get_or_create_at(3, 150).unwrap();
        assert!(!t.sessions.contains_key(&1));
        assert!(t.sessions.contains_key(&2));
        assert_eq!((t.len(), t.sessions.len()), (2, 2));
    }

    #[test]
    fn a_session_that_returns_after_expiry_starts_again() {
        let t = table(2);
        t.get_or_create_at(1, 0).unwrap().record_forward(1, 1, 1);
        let back = t.get_or_create_at(1, 500).unwrap();
        assert_eq!(back.pdus_forwarded.load(Ordering::Relaxed), 0);
        assert_eq!(t.len(), 1);
    }

    #[test]
    fn registered_sessions_never_expire_but_count_towards_the_limit() {
        let t = table(1);
        let hop = "127.0.0.1:2".parse().unwrap();
        t.register(7, hop, 0.9).unwrap();
        assert!(t.get_or_create_at(8, 1_000_000).is_err());
        assert_eq!(t.get_or_create_at(7, 1_000_000).unwrap().next_hop, hop);
        assert!(t.register(8, hop, 0.9).is_err());
    }

    #[test]
    fn concurrent_senders_cannot_exceed_the_limit() {
        let t = table(50);
        std::thread::scope(|s| {
            for worker in 0..8u64 {
                let t = &t;
                s.spawn(move || {
                    for i in 0..500 {
                        let _ = t.get_or_create_at(worker * 1_000 + i, 0);
                    }
                });
            }
        });
        assert_eq!((t.len(), t.sessions.len()), (50, 50));
    }
}
