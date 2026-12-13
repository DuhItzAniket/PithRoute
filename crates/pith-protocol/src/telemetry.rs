use zerocopy::byteorder::network_endian::{I16, U16, U32, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

/// Zero-copy per-PDU telemetry record emitted by `GistUPF` for latency/rate-distortion analysis.
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout, Unaligned,
)]
pub struct TelemetryRecord {
    pub session_id: U64,
    pub seq_num: U32,
    pub original_bytes: U32,
    pub forwarded_bytes: U32,
    pub processing_ns: U32,
    pub snr_centidb: I16,
    pub pruning_ratio_bps: U16,
}

impl TelemetryRecord {
    pub const SIZE: usize = core::mem::size_of::<Self>();

    pub fn new(
        session_id: u64,
        seq_num: u32,
        original_bytes: u32,
        forwarded_bytes: u32,
        processing_ns: u32,
        snr_db: f32,
        pruning_ratio: f32,
    ) -> Self {
        Self {
            session_id: U64::new(session_id),
            seq_num: U32::new(seq_num),
            original_bytes: U32::new(original_bytes),
            forwarded_bytes: U32::new(forwarded_bytes),
            processing_ns: U32::new(processing_ns),
            snr_centidb: I16::new((snr_db * 100.0).clamp(i16::MIN as f32, i16::MAX as f32) as i16),
            pruning_ratio_bps: U16::new((pruning_ratio.clamp(0.0, 1.0) * 10_000.0).round() as u16),
        }
    }

    #[inline]
    pub fn bandwidth_saved_pct(&self) -> f64 {
        let orig = self.original_bytes.get() as f64;
        if orig == 0.0 {
            return 0.0;
        }
        let fwd = self.forwarded_bytes.get() as f64;
        ((orig - fwd) / orig).clamp(0.0, 1.0) * 100.0
    }
}
