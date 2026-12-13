use thiserror::Error;
use zerocopy::byteorder::network_endian::{I16, U16, U32, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

/// 4-byte protocol magic identifying a PithRoute Semantic PDU frame.
pub const PITH_MAGIC: [u8; 4] = *b"PITH";

/// Current wire protocol version.
pub const PITH_VERSION: u8 = 1;

/// Flag indicating the payload has been semantically pruned by `PareUPF`.
pub const FLAG_PRUNED: u8 = 0b0000_0001;

/// Flag indicating an explicit importance bitmask is embedded after the fixed header.
pub const FLAG_HAS_BITMASK: u8 = 0b0000_0010;

/// Flag indicating this PDU carries a control/telemetry heartbeat rather than a tensor.
pub const FLAG_TELEMETRY: u8 = 0b0000_0100;

/// Tensor element data type encoded on the wire.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireDType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I8 = 3,
}

impl WireDType {
    /// Size of one tensor element in bytes.
    #[inline]
    pub const fn elem_size(self) -> usize {
        match self {
            WireDType::F32 => 4,
            WireDType::F16 | WireDType::BF16 => 2,
            WireDType::I8 => 1,
        }
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(WireDType::F32),
            1 => Some(WireDType::F16),
            2 => Some(WireDType::BF16),
            3 => Some(WireDType::I8),
            _ => None,
        }
    }
}

/// Errors encountered when parsing or framing a Semantic PDU.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PduError {
    #[error("buffer too short for SemanticPduHeader: got {got} bytes, need {need}")]
    BufferTooShort { got: usize, need: usize },

    #[error("invalid protocol magic: expected {PITH_MAGIC:?}, got {0:?}")]
    InvalidMagic([u8; 4]),

    #[error("unsupported protocol version: {0}")]
    UnsupportedVersion(u8),

    #[error("unknown wire dtype: {0}")]
    UnknownDType(u8),

    #[error(
        "frame truncated: header declares {declared} bytes after header, buffer has {available}"
    )]
    TruncatedFrame { declared: usize, available: usize },
}

/// Compact, zero-copy Semantic PDU fixed binary header (48 bytes, network byte order).
///
/// Layout on the wire:
/// ```text
/// +---------------------------------------------------------------+
/// | SemanticPduHeader (48 bytes, fixed)                           |
/// +---------------------------------------------------------------+
/// | importance_mask (mask_len bytes, 1 bit per latent channel)    |
/// +---------------------------------------------------------------+
/// | sparse_payload (payload_len bytes, retained channel slices)   |
/// +---------------------------------------------------------------+
/// ```
///
/// Implements `zerocopy::{FromBytes, IntoBytes, Immutable, KnownLayout, Unaligned}` so
/// `GistUPF` can cast incoming UDP/QUIC buffers into `&SemanticPduHeader` with zero copies
/// and zero alignment assumptions.
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout, Unaligned,
)]
pub struct SemanticPduHeader {
    /// Protocol magic: `b"PITH"`.
    pub magic: [u8; 4],
    /// Wire protocol version (`PITH_VERSION`).
    pub version: u8,
    /// Bitflags (`FLAG_PRUNED`, `FLAG_HAS_BITMASK`, `FLAG_TELEMETRY`).
    pub flags: u8,
    /// Wire element dtype (`WireDType as u8`).
    pub dtype: u8,
    /// Pruning policy identifier (0 = none, 1 = magnitude, 2 = snr-adaptive, 3 = sensitivity).
    pub pruning_mode: u8,
    /// Unique 6G Semantic PDU Session identifier.
    pub session_id: U64,
    /// Per-session monotonically increasing sequence number.
    pub seq_num: U32,
    /// Downstream AI inference task identifier (e.g., ResNet split point, anomaly detector).
    pub task_id: U32,
    /// Original unpruned tensor shape `[N, C, H, W]` in NCHW layout.
    pub tensor_shape: [U16; 4],
    /// End-to-end latency deadline budget in microseconds.
    pub deadline_us: U32,
    /// Applied pruning ratio in basis points (`0..=10000` => `0.0..=1.0`).
    pub pruning_ratio_bps: U16,
    /// Channel SNR observed at routing time in 0.01 dB increments (centi-dB).
    pub snr_centidb: I16,
    /// Byte length of the trailing `importance_mask` slice.
    pub mask_len: U16,
    /// Reserved for future QoS / 5QI / slice differentiation.
    pub reserved: U16,
    /// Byte length of the trailing sparse tensor payload.
    pub payload_len: U32,
}

impl SemanticPduHeader {
    /// Fixed byte size of `SemanticPduHeader`.
    pub const SIZE: usize = core::mem::size_of::<Self>();

    /// Construct a new header in network byte order.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        session_id: u64,
        seq_num: u32,
        task_id: u32,
        shape: [u16; 4],
        dtype: WireDType,
        deadline_us: u32,
        mask_len: u16,
        payload_len: u32,
    ) -> Self {
        Self {
            magic: PITH_MAGIC,
            version: PITH_VERSION,
            flags: if mask_len > 0 { FLAG_HAS_BITMASK } else { 0 },
            dtype: dtype as u8,
            pruning_mode: 0,
            session_id: U64::new(session_id),
            seq_num: U32::new(seq_num),
            task_id: U32::new(task_id),
            tensor_shape: [
                U16::new(shape[0]),
                U16::new(shape[1]),
                U16::new(shape[2]),
                U16::new(shape[3]),
            ],
            deadline_us: U32::new(deadline_us),
            pruning_ratio_bps: U16::new(0),
            snr_centidb: I16::new(0),
            mask_len: U16::new(mask_len),
            reserved: U16::new(0),
            payload_len: U32::new(payload_len),
        }
    }

    /// Validate header magic, version, and dtype.
    #[inline]
    pub fn validate(&self) -> Result<WireDType, PduError> {
        if self.magic != PITH_MAGIC {
            return Err(PduError::InvalidMagic(self.magic));
        }
        if self.version != PITH_VERSION {
            return Err(PduError::UnsupportedVersion(self.version));
        }
        WireDType::from_u8(self.dtype).ok_or(PduError::UnknownDType(self.dtype))
    }

    #[inline]
    pub fn shape(&self) -> [usize; 4] {
        [
            self.tensor_shape[0].get() as usize,
            self.tensor_shape[1].get() as usize,
            self.tensor_shape[2].get() as usize,
            self.tensor_shape[3].get() as usize,
        ]
    }

    #[inline]
    pub fn snr_db(&self) -> f32 {
        self.snr_centidb.get() as f32 / 100.0
    }

    #[inline]
    pub fn set_snr_db(&mut self, snr_db: f32) {
        let clamped = (snr_db * 100.0).clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        self.snr_centidb = I16::new(clamped);
    }

    #[inline]
    pub fn pruning_ratio(&self) -> f32 {
        self.pruning_ratio_bps.get() as f32 / 10_000.0
    }

    #[inline]
    pub fn set_pruning_ratio(&mut self, ratio: f32) {
        let bps = (ratio.clamp(0.0, 1.0) * 10_000.0).round() as u16;
        self.pruning_ratio_bps = U16::new(bps);
    }

    #[inline]
    pub fn is_pruned(&self) -> bool {
        (self.flags & FLAG_PRUNED) != 0
    }

    #[inline]
    pub fn total_frame_len(&self) -> usize {
        Self::SIZE + self.mask_len.get() as usize + self.payload_len.get() as usize
    }
}

/// Zero-copy borrowed view of a complete Semantic PDU frame on the wire.
#[derive(Debug, Clone, Copy)]
pub struct SemanticPduView<'a> {
    pub header: &'a SemanticPduHeader,
    pub dtype: WireDType,
    pub importance_mask: &'a [u8],
    pub payload: &'a [u8],
}

impl<'a> SemanticPduView<'a> {
    /// Parse a wire buffer into a zero-copy `SemanticPduView`.
    /// Performs zero allocations and zero payload copies.
    #[inline]
    pub fn parse(buf: &'a [u8]) -> Result<Self, PduError> {
        let (header, rest) =
            SemanticPduHeader::ref_from_prefix(buf).map_err(|_| PduError::BufferTooShort {
                got: buf.len(),
                need: SemanticPduHeader::SIZE,
            })?;

        let dtype = header.validate()?;
        let mask_len = header.mask_len.get() as usize;
        let payload_len = header.payload_len.get() as usize;
        let declared = mask_len + payload_len;

        if rest.len() < declared {
            return Err(PduError::TruncatedFrame {
                declared,
                available: rest.len(),
            });
        }

        let (importance_mask, after_mask) = rest.split_at(mask_len);
        let payload = &after_mask[..payload_len];

        Ok(Self {
            header,
            dtype,
            importance_mask,
            payload,
        })
    }
}
