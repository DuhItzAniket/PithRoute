"""Unit tests for `sionna_bridge.channel_sim`."""

from sionna_bridge.channel_sim import get_channel_snr, simulate_transmission


def test_simulate_transmission_deterministic_and_length_preserving():
    payload = bytes(range(256)) * 4  # 1 KiB
    rx1, ber1, snr1 = simulate_transmission(payload, snr_db=2.0, channel_model="awgn", seed=123)
    rx2, ber2, snr2 = simulate_transmission(payload, snr_db=2.0, channel_model="awgn", seed=123)

    assert len(rx1) == len(payload)
    assert rx1 == rx2
    assert ber1 == ber2
    assert snr1 == snr2


def test_ber_decreases_with_higher_snr():
    payload = bytes([0xAA, 0x55]) * 1024  # 2 KiB = 16,384 bits
    _, ber_low, _ = simulate_transmission(payload, snr_db=-2.0, channel_model="awgn", seed=42)
    _, ber_mid, _ = simulate_transmission(payload, snr_db=4.0, channel_model="awgn", seed=42)
    _, ber_high, _ = simulate_transmission(payload, snr_db=14.0, channel_model="awgn", seed=42)

    assert ber_low > ber_mid >= ber_high
    assert ber_high < 1e-4


def test_rayleigh_channel_snr_reproducible():
    s1 = get_channel_snr(session_id=7, seq_num=10, base_snr_db=8.0, channel_model="rayleigh", seed=42)
    s2 = get_channel_snr(session_id=7, seq_num=10, base_snr_db=8.0, channel_model="rayleigh", seed=42)
    s3 = get_channel_snr(session_id=7, seq_num=11, base_snr_db=8.0, channel_model="rayleigh", seed=42)

    assert s1 == s2
    assert s1 != s3


def test_shm_csi_publisher_binary_layout(tmp_path):
    from sionna_bridge.shm_csi import SLOT_STRUCT, ShmCsiPublisher

    shm_path = tmp_path / "csi.shm"
    with ShmCsiPublisher(shm_path, num_slots=16) as pub:
        pub.publish(session_id=7, seq_num=42, snr_db=11.5, fading_gain_db=-0.5, slot_capacity_bytes=20480)

    raw = shm_path.read_bytes()
    assert len(raw) == 16 * 32
    offset = 7 * 32
    sid, seq, snr, fade, cap, gen = SLOT_STRUCT.unpack(raw[offset : offset + 32])
    assert sid == 7
    assert seq == 42
    assert abs(snr - 11.5) < 1e-5
    assert abs(fade - (-0.5)) < 1e-5
    assert cap == 20480
    assert gen == 1


def test_split_resnet_shannon_capacity():
    from sionna_bridge.split_resnet import shannon_slot_capacity

    cap_low = shannon_slot_capacity(-2.0, ref_slot_bytes=32_768)
    cap_ref = shannon_slot_capacity(10.0, ref_slot_bytes=32_768)
    cap_high = shannon_slot_capacity(18.0, ref_slot_bytes=32_768)
    assert cap_low < cap_ref < cap_high
    assert abs(cap_ref - 32_768) <= 2


def test_3gpp_amc_tmr_fec_uep_and_harq_ofdm_link():
    from sionna_bridge.ofdm_phy import (
        select_3gpp_mcs,
        simulate_3gpp_ofdm_uep_transmission,
        tmr_fec_decode_bytes,
        tmr_fec_encode_bytes,
    )

    m_low = select_3gpp_mcs(-2.0)
    m_mid = select_3gpp_mcs(9.0)
    m_high = select_3gpp_mcs(18.0)
    assert m_low.modulation_name == "QPSK"
    assert m_mid.modulation_name == "16-QAM"
    assert m_high.modulation_name == "64-QAM"
    assert m_low.spectral_efficiency < m_mid.spectral_efficiency < m_high.spectral_efficiency

    # Rate-1/3 TMR-FEC UEP must correct 1 bit flip in every byte of copy 0
    mask = bytes([0xA5, 0x3C, 0xF0, 0x0F] * 8)
    enc = bytearray(tmr_fec_encode_bytes(mask))
    for i in range(len(mask)):
        enc[i] ^= 0b0100_0000
    assert tmr_fec_decode_bytes(bytes(enc)) == mask

    # High-SNR link should pass CRC on first transmission with 0 mask bit errors
    res = simulate_3gpp_ofdm_uep_transmission(
        payload_bytes=bytes(range(256)) * 2,
        mask_bytes=mask,
        snr_db=20.0,
        seed=42,
    )
    assert res.crc_passed
    assert res.harq_transmissions == 1
    assert res.mask_bit_errors == 0
    assert res.received_mask == mask
