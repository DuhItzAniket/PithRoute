use thiserror::Error;
use zerocopy::byteorder::network_endian::{U16, U32, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

/// 4-byte magic identifying an MTU-safe PithRoute Semantic Tile packet (`<= 1,280 B`).
pub const TILE_MAGIC: [u8; 4] = *b"PTIL";

/// Standard IPv6 / 5G / QUIC RFC 9221 safe Path MTU budget (bytes) avoiding IP fragmentation.
pub const DEFAULT_SAFE_PMTU: usize = 1_280;

/// Flag indicating the trailing tile bitmask is protected by Rate-1/3 TMR-FEC (Unequal Error Protection).
pub const TILE_FLAG_TMR_FEC: u8 = 0b0000_0001;

/// Flag indicating the tile payload uses symmetric per-channel INT8 quantization (scale FP16 + i8 data).
pub const TILE_FLAG_INT8_QUANT: u8 = 0b0000_0010;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum TileError {
    #[error("tile buffer too short: got {got} bytes, need {need}")]
    BufferTooShort { got: usize, need: usize },

    #[error("invalid tile magic: expected {TILE_MAGIC:?}, got {0:?}")]
    InvalidMagic([u8; 4]),

    #[error("tile truncated: header declares {declared} bytes, buffer has {available}")]
    TruncatedTile { declared: usize, available: usize },

    #[error("TMR-FEC encoded buffer length {0} is not a multiple of 3")]
    InvalidTmrLen(usize),
}

/// Compact 28-byte MTU-safe Semantic Tile header (`<= 1,280 B` datagram, zero-copy `Unaligned`).
///
/// Allows a 32 KiB `[1, 256, 8, 8]` FP16 tensor to be transported over standard 1,500 B
/// Ethernet / 5G N3 / QUIC RFC 9221 links without IP fragmentation: losing 1 datagram drops
/// only a small subset of channels while all remaining tiles are decoded cleanly at the egress.
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout, Unaligned,
)]
pub struct SemanticTileHeader {
    pub magic: [u8; 4],
    pub session_id: U64,
    pub seq_num: U32,
    pub tile_idx: U16,
    pub total_tiles: U16,
    pub first_channel: U16,
    pub channel_count: U16,
    pub mask_len: U16,
    pub flags: u8,
    pub dtype: u8,
    pub payload_len: U16,
    pub reserved: U16,
}

impl SemanticTileHeader {
    pub const SIZE: usize = core::mem::size_of::<Self>();

    #[inline]
    pub fn total_len(&self) -> usize {
        Self::SIZE + self.mask_len.get() as usize + self.payload_len.get() as usize
    }

    #[inline]
    pub fn is_tmr_protected(&self) -> bool {
        (self.flags & TILE_FLAG_TMR_FEC) != 0
    }

    #[inline]
    pub fn is_int8_quantized(&self) -> bool {
        (self.flags & TILE_FLAG_INT8_QUANT) != 0
    }
}

/// Zero-copy view over a parsed MTU-safe Semantic Tile datagram.
#[derive(Debug, Clone, Copy)]
pub struct SemanticTileView<'a> {
    pub header: &'a SemanticTileHeader,
    pub mask_bytes: &'a [u8],
    pub payload: &'a [u8],
}

impl<'a> SemanticTileView<'a> {
    #[inline]
    pub fn parse(buf: &'a [u8]) -> Result<Self, TileError> {
        let (header, rest) =
            SemanticTileHeader::ref_from_prefix(buf).map_err(|_| TileError::BufferTooShort {
                got: buf.len(),
                need: SemanticTileHeader::SIZE,
            })?;
        if header.magic != TILE_MAGIC {
            return Err(TileError::InvalidMagic(header.magic));
        }
        let mask_len = header.mask_len.get() as usize;
        let payload_len = header.payload_len.get() as usize;
        let declared = mask_len + payload_len;
        if rest.len() < declared {
            return Err(TileError::TruncatedTile {
                declared,
                available: rest.len(),
            });
        }
        let (mask_bytes, after_mask) = rest.split_at(mask_len);
        Ok(Self {
            header,
            mask_bytes,
            payload: &after_mask[..payload_len],
        })
    }
}

/// Rate-1/3 Triple Modular Redundancy (TMR-FEC) encoder for Unequal Error Protection (UEP)
/// of critical semantic metadata (channel bitmasks). Writes three adjacent copies. They do not
/// protect against burst loss: if one code block carries all three, they fail together.
pub fn tmr_fec_encode(raw: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(raw.len() * 3);
    out.extend_from_slice(raw);
    out.extend_from_slice(raw);
    out.extend_from_slice(raw);
}

/// Hardware-friendly bitwise majority decoder for Rate-1/3 TMR-FEC:
/// `majority(a, b, c) = (a & b) | (b & c) | (a & c)`.
/// Corrects any single bit flip per bit-position across the 3 copies in O(N) bitwise ops.
pub fn tmr_fec_decode(encoded: &[u8], out: &mut Vec<u8>) -> Result<(), TileError> {
    if !encoded.len().is_multiple_of(3) {
        return Err(TileError::InvalidTmrLen(encoded.len()));
    }
    let n = encoded.len() / 3;
    let c0 = &encoded[..n];
    let c1 = &encoded[n..2 * n];
    let c2 = &encoded[2 * n..3 * n];

    out.clear();
    out.reserve(n);
    for i in 0..n {
        let a = c0[i];
        let b = c1[i];
        let c = c2[i];
        out.push((a & b) | (b & c) | (a & c));
    }
    Ok(())
}

/// Partition a packed sparse tensor + retained channel indices into MTU-safe (`<= max_pmtu`)
/// self-describing Semantic Tile datagrams with optional Rate-1/3 TMR-FEC bitmask protection.
#[allow(clippy::too_many_arguments)]
pub fn packetize_into_mtu_tiles(
    session_id: u64,
    seq_num: u32,
    dtype: u8,
    channel_stride_bytes: usize,
    retained_channels: &[usize],
    sparse_payload: &[u8],
    max_pmtu: usize,
    tmr_fec: bool,
    int8_quantized: bool,
) -> Vec<Vec<u8>> {
    if retained_channels.is_empty() || channel_stride_bytes == 0 {
        return Vec::new();
    }

    // Reserve headroom for 28B header + up to 24B local bitmask (or 72B TMR-FEC)
    let overhead = SemanticTileHeader::SIZE + if tmr_fec { 72 } else { 24 };
    let usable = max_pmtu.saturating_sub(overhead).max(channel_stride_bytes);
    let channels_per_tile = (usable / channel_stride_bytes).max(1);
    let total_tiles = retained_channels.len().div_ceil(channels_per_tile);

    let mut tiles = Vec::with_capacity(total_tiles);
    let mut tmr_buf = Vec::new();

    for (tile_idx, ch_chunk) in retained_channels.chunks(channels_per_tile).enumerate() {
        let first_ch = *ch_chunk.first().unwrap_or(&0);
        let last_ch = *ch_chunk.last().unwrap_or(&first_ch);
        let span = (last_ch - first_ch) + 1;
        let raw_mask_len = span.div_ceil(8);
        let mut raw_mask = vec![0u8; raw_mask_len];
        for &c in ch_chunk {
            let rel = c - first_ch;
            raw_mask[rel >> 3] |= 1u8 << (rel & 7);
        }

        let mask_slice: &[u8] = if tmr_fec {
            tmr_fec_encode(&raw_mask, &mut tmr_buf);
            &tmr_buf
        } else {
            &raw_mask
        };

        let start_ch_offset = tile_idx * channels_per_tile;
        let byte_start = start_ch_offset * channel_stride_bytes;
        let byte_len = ch_chunk.len() * channel_stride_bytes;
        let payload_slice = &sparse_payload[byte_start..byte_start + byte_len];

        let mut flags = 0u8;
        if tmr_fec {
            flags |= TILE_FLAG_TMR_FEC;
        }
        if int8_quantized {
            flags |= TILE_FLAG_INT8_QUANT;
        }

        let hdr = SemanticTileHeader {
            magic: TILE_MAGIC,
            session_id: U64::new(session_id),
            seq_num: U32::new(seq_num),
            tile_idx: U16::new(tile_idx as u16),
            total_tiles: U16::new(total_tiles as u16),
            first_channel: U16::new(first_ch as u16),
            channel_count: U16::new(span as u16),
            mask_len: U16::new(mask_slice.len() as u16),
            flags,
            dtype,
            payload_len: U16::new(payload_slice.len() as u16),
            reserved: U16::new(0),
        };

        let mut frame = Vec::with_capacity(hdr.total_len());
        frame.extend_from_slice(hdr.as_bytes());
        frame.extend_from_slice(mask_slice);
        frame.extend_from_slice(payload_slice);
        tiles.push(frame);
    }

    tiles
}
