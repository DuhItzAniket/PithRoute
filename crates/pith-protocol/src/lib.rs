#![forbid(unsafe_code)]

pub mod bitmask;
pub mod gtpu;
pub mod header;
pub mod telemetry;
pub mod tiling;

pub use bitmask::{bitmask_byte_len, pack_bool_mask, unpack_bool_mask, BitmaskMut, BitmaskView};
pub use gtpu::{encode_gtpu_gpdu, GtpuError, GtpuMandatoryHeader, GtpuView, GTPU_UDP_PORT};
pub use header::{
    PduError, SemanticPduHeader, SemanticPduView, WireDType, FLAG_HAS_BITMASK, FLAG_PRUNED,
    FLAG_TELEMETRY, PITH_MAGIC, PITH_VERSION,
};
pub use telemetry::TelemetryRecord;
pub use tiling::{
    packetize_into_mtu_tiles, tmr_fec_decode, tmr_fec_encode, SemanticTileHeader, SemanticTileView,
    TileError, DEFAULT_SAFE_PMTU, TILE_FLAG_INT8_QUANT, TILE_FLAG_TMR_FEC, TILE_MAGIC,
};

#[cfg(test)]
mod tests {
    use super::*;
    use zerocopy::IntoBytes;

    #[test]
    fn header_size_and_zero_copy_roundtrip() {
        assert_eq!(SemanticPduHeader::SIZE, 48);

        let mask = pack_bool_mask(&[true, false, true, true, false, false, true, false, true]);
        assert_eq!(mask.len(), 2);

        let payload = vec![0xABu8; 64];
        let mut hdr = SemanticPduHeader::new(
            0xDEAD_BEEF_CAFE_BABE,
            42,
            7,
            [1, 256, 8, 8],
            WireDType::F16,
            500,
            mask.len() as u16,
            payload.len() as u32,
        );
        hdr.set_snr_db(14.75);
        hdr.set_pruning_ratio(0.375);
        hdr.flags |= FLAG_PRUNED;

        // Serialize with zero intermediate structs
        let mut frame = Vec::with_capacity(hdr.total_frame_len());
        frame.extend_from_slice(hdr.as_bytes());
        frame.extend_from_slice(&mask);
        frame.extend_from_slice(&payload);

        // Parse from an unaligned offset (+1 byte) to verify Unaligned zero-copy safety
        let mut unaligned = Vec::with_capacity(frame.len() + 1);
        unaligned.push(0xFF);
        unaligned.extend_from_slice(&frame);

        let view = SemanticPduView::parse(&unaligned[1..]).expect("valid frame");
        assert_eq!(view.header.session_id.get(), 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(view.header.seq_num.get(), 42);
        assert_eq!(view.header.task_id.get(), 7);
        assert_eq!(view.header.shape(), [1, 256, 8, 8]);
        assert_eq!(view.dtype, WireDType::F16);
        assert!((view.header.snr_db() - 14.75).abs() < 1e-3);
        assert!((view.header.pruning_ratio() - 0.375).abs() < 1e-4);
        assert!(view.header.is_pruned());
        assert_eq!(view.importance_mask, mask.as_slice());
        assert_eq!(view.payload, payload.as_slice());
    }

    #[test]
    fn header_rejects_bad_magic_and_truncation() {
        let mut bad = vec![0u8; SemanticPduHeader::SIZE];
        bad[0..4].copy_from_slice(b"NOPE");
        assert_eq!(
            SemanticPduView::parse(&bad).unwrap_err(),
            PduError::InvalidMagic(*b"NOPE")
        );

        let hdr = SemanticPduHeader::new(1, 0, 1, [1, 16, 4, 4], WireDType::F32, 1000, 2, 128);
        let truncated = hdr.as_bytes();
        assert_eq!(
            SemanticPduView::parse(truncated).unwrap_err(),
            PduError::TruncatedFrame {
                declared: 130,
                available: 0
            }
        );
    }

    #[test]
    fn bitmask_pack_unpack_and_iter_exact() {
        let num_channels = 259; // Non-multiple of 8 to test tail bits
        let expected: Vec<bool> = (0..num_channels)
            .map(|i| (i % 3 == 0) || (i % 7 == 0))
            .collect();
        let packed = pack_bool_mask(&expected);
        assert_eq!(packed.len(), bitmask_byte_len(num_channels));

        let unpacked = unpack_bool_mask(&packed, num_channels);
        assert_eq!(unpacked, expected);

        let view = BitmaskView::new(&packed, num_channels);
        let expected_indices: Vec<usize> = expected
            .iter()
            .enumerate()
            .filter_map(|(i, &keep)| keep.then_some(i))
            .collect();
        assert_eq!(view.count_retained(), expected_indices.len());
        let actual_indices: Vec<usize> = view.iter_retained().collect();
        assert_eq!(actual_indices, expected_indices);
    }

    #[test]
    fn telemetry_record_zero_copy_and_bandwidth_saved() {
        let rec = TelemetryRecord::new(99, 10, 65536, 16384, 18_500, 6.5, 0.75);
        assert!((rec.bandwidth_saved_pct() - 75.0).abs() < 1e-6);
        let raw = rec.as_bytes();
        assert_eq!(raw.len(), TelemetryRecord::SIZE);
    }

    #[test]
    fn gtpu_3gpp_ts29281_roundtrip_with_qfi() {
        let inner = b"PITH_SEMANTIC_PAYLOAD_BYTES";
        let mut wire = Vec::new();
        encode_gtpu_gpdu(0x1234_5678, 9, 55, inner, &mut wire);

        let view = GtpuView::parse(&wire).expect("valid 3GPP GTP-U packet");
        assert_eq!(view.teid, 0x1234_5678);
        assert_eq!(view.seq_num, Some(55));
        assert_eq!(view.qfi, Some(9));
        assert_eq!(view.payload, inner);
    }

    #[test]
    fn mtu_semantic_tiling_respects_pmtu_and_tmr_fec_corrects_bitflips() {
        // 128 retained channels of FP16 [8x8] = 128 bytes/channel => 16 KiB sparse tensor
        let retained: Vec<usize> = (0..128).map(|i| i * 2).collect();
        let sparse_payload = vec![0x5Au8; retained.len() * 128];

        let tiles = packetize_into_mtu_tiles(
            777,
            12,
            WireDType::F16 as u8,
            128,
            &retained,
            &sparse_payload,
            DEFAULT_SAFE_PMTU,
            true,
            false,
        );
        assert!(tiles.len() >= 14, "16 KiB must split into MTU-safe tiles");

        let mut decoded_mask = Vec::new();
        for (idx, tile_bytes) in tiles.iter().enumerate() {
            assert!(
                tile_bytes.len() <= DEFAULT_SAFE_PMTU,
                "tile {idx} exceeded PMTU: {} > {}",
                tile_bytes.len(),
                DEFAULT_SAFE_PMTU
            );
            let view = SemanticTileView::parse(tile_bytes).unwrap();
            assert_eq!(view.header.tile_idx.get() as usize, idx);
            assert!(view.header.is_tmr_protected());

            // Corrupt 1 bit in every byte of copy 0 of the TMR-FEC bitmask and verify 100% recovery
            let mut corrupted = view.mask_bytes.to_vec();
            let third = corrupted.len() / 3;
            for b in &mut corrupted[..third] {
                *b ^= 0b0010_0000;
            }
            tmr_fec_decode(&corrupted, &mut decoded_mask).unwrap();
            assert_eq!(decoded_mask.as_slice(), &view.mask_bytes[third..2 * third]);
        }
    }
}
