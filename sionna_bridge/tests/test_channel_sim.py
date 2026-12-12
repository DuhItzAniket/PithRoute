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
