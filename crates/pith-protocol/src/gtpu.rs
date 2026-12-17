use thiserror::Error;
use zerocopy::byteorder::network_endian::{U16, U32};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

/// Standard 3GPP TS 29.281 GTP-U UDP port (N3 / N9 user plane interfaces).
pub const GTPU_UDP_PORT: u16 = 2152;

/// GTPv1-U version (1) + Protocol Type (1 = GTP) with Extension Header flag (`E = 0x04`).
pub const GTPU_FLAGS_BASE: u8 = 0x30;
pub const GTPU_FLAG_EXT: u8 = 0x04;
pub const GTPU_FLAG_SEQ: u8 = 0x02;
pub const GTPU_FLAG_NPDU: u8 = 0x01;

/// GTP-U G-PDU Message Type (0xFF = T-PDU user-plane data).
pub const GTPU_MSG_GPDU: u8 = 0xFF;

/// 3GPP TS 29.281 Next Extension Header Type: PDU Session Container (0x85).
pub const GTPU_EXT_PDU_SESSION_CONTAINER: u8 = 0x85;
pub const GTPU_EXT_NONE: u8 = 0x00;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GtpuError {
    #[error("buffer too short for GTP-U header: got {got} bytes, need at least {need}")]
    BufferTooShort { got: usize, need: usize },

    #[error("unsupported GTP-U version/flags byte: 0x{0:02x}")]
    InvalidFlags(u8),

    #[error("unsupported GTP-U message type: 0x{0:02x} (expected G-PDU 0xFF)")]
    UnsupportedMessageType(u8),

    #[error("malformed GTP-U extension header chain")]
    MalformedExtension,

    #[error("GTP-U payload truncated: header declares {declared} bytes, buffer has {available}")]
    TruncatedPayload { declared: usize, available: usize },
}

/// Fixed 8-byte 3GPP TS 29.281 GTPv1-U mandatory header (network byte order, zero-copy).
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout, Unaligned,
)]
pub struct GtpuMandatoryHeader {
    /// Bits: [7..5]=Version(1), [4]=PT(1), [3]=0, [2]=E, [1]=S, [0]=PN.
    pub flags: u8,
    /// Message type (`0xFF` for G-PDU).
    pub message_type: u8,
    /// Length of payload in octets following the 8-byte mandatory header.
    pub length: U16,
    /// 32-bit Tunnel Endpoint Identifier (TEID) identifying the 5G/6G PDU Session.
    pub teid: U32,
}

impl GtpuMandatoryHeader {
    pub const SIZE: usize = core::mem::size_of::<Self>();

    #[inline]
    pub fn has_optional_fields(&self) -> bool {
        (self.flags & (GTPU_FLAG_EXT | GTPU_FLAG_SEQ | GTPU_FLAG_NPDU)) != 0
    }

    #[inline]
    pub fn has_extension_header(&self) -> bool {
        (self.flags & GTPU_FLAG_EXT) != 0
    }
}

/// Zero-copy borrowed view of a parsed 3GPP TS 29.281 GTP-U G-PDU packet.
#[derive(Debug, Clone, Copy)]
pub struct GtpuView<'a> {
    pub teid: u32,
    pub seq_num: Option<u16>,
    /// 6-bit 5G/6G QoS Flow Identifier (QFI) extracted from PDU Session Container (TS 38.415), if present.
    pub qfi: Option<u8>,
    /// Inner user-plane payload (e.g., a `SemanticPduHeader` or `SemanticTileHeader` frame).
    pub payload: &'a [u8],
}

impl<'a> GtpuView<'a> {
    /// Parse a 3GPP TS 29.281 GTP-U packet zero-copy without heap allocations.
    pub fn parse(buf: &'a [u8]) -> Result<Self, GtpuError> {
        let (hdr, rest) =
            GtpuMandatoryHeader::ref_from_prefix(buf).map_err(|_| GtpuError::BufferTooShort {
                got: buf.len(),
                need: GtpuMandatoryHeader::SIZE,
            })?;

        // Check Version == 1 (bits 7..5) and PT == 1 (bit 4)
        if (hdr.flags & 0xF0) != GTPU_FLAGS_BASE {
            return Err(GtpuError::InvalidFlags(hdr.flags));
        }
        if hdr.message_type != GTPU_MSG_GPDU {
            return Err(GtpuError::UnsupportedMessageType(hdr.message_type));
        }

        let declared_len = hdr.length.get() as usize;
        if rest.len() < declared_len {
            return Err(GtpuError::TruncatedPayload {
                declared: declared_len,
                available: rest.len(),
            });
        }
        let body = &rest[..declared_len];
        let mut cursor = 0usize;
        let mut seq_num = None;
        let mut qfi = None;

        if hdr.has_optional_fields() {
            if body.len() < 4 {
                return Err(GtpuError::BufferTooShort {
                    got: body.len(),
                    need: 4,
                });
            }
            if (hdr.flags & GTPU_FLAG_SEQ) != 0 {
                seq_num = Some(u16::from_be_bytes([body[0], body[1]]));
            }
            let mut next_ext = body[3];
            cursor = 4;

            while next_ext != GTPU_EXT_NONE {
                if cursor >= body.len() {
                    return Err(GtpuError::MalformedExtension);
                }
                let ext_len_words = body[cursor] as usize;
                if ext_len_words == 0 {
                    return Err(GtpuError::MalformedExtension);
                }
                let ext_len_bytes = ext_len_words * 4;
                if cursor + ext_len_bytes > body.len() {
                    return Err(GtpuError::MalformedExtension);
                }
                if next_ext == GTPU_EXT_PDU_SESSION_CONTAINER && ext_len_bytes >= 4 {
                    // 3GPP TS 38.415: byte[cursor+2] low 6 bits carry QFI (0..=63)
                    qfi = Some(body[cursor + 2] & 0x3F);
                }
                next_ext = body[cursor + ext_len_bytes - 1];
                cursor += ext_len_bytes;
            }
        }

        Ok(Self {
            teid: hdr.teid.get(),
            seq_num,
            qfi,
            payload: &body[cursor..],
        })
    }
}

/// Encapsulate an inner user-plane payload into a 16-byte 3GPP TS 29.281 GTP-U G-PDU
/// with a 3GPP TS 38.415 PDU Session Container carrying `qfi` (zero allocations when `out` has capacity).
pub fn encode_gtpu_gpdu(teid: u32, qfi: u8, seq_num: u16, inner_payload: &[u8], out: &mut Vec<u8>) {
    // 4B optional (seq + npdu + next_ext) + 4B PDU Session Container ext = 8B after mandatory header
    let length = (8 + inner_payload.len()) as u16;
    let hdr = GtpuMandatoryHeader {
        flags: GTPU_FLAGS_BASE | GTPU_FLAG_EXT | GTPU_FLAG_SEQ,
        message_type: GTPU_MSG_GPDU,
        length: U16::new(length),
        teid: U32::new(teid),
    };

    out.clear();
    out.reserve(16 + inner_payload.len());
    out.extend_from_slice(hdr.as_bytes());
    // Optional fields: seq_num (2B BE), N-PDU (1B = 0), Next Extension Header = 0x85
    out.extend_from_slice(&seq_num.to_be_bytes());
    out.push(0);
    out.push(GTPU_EXT_PDU_SESSION_CONTAINER);
    // 4-byte PDU Session Container (TS 38.415 UL PDU Session Info: PDU Type = 1, QFI = 6 bits)
    out.push(1); // length = 1 * 4 bytes
    out.push(0x10); // PDU Type = 1 (UL PDU Session Information)
    out.push(qfi & 0x3F);
    out.push(GTPU_EXT_NONE);
    out.extend_from_slice(inner_payload);
}
