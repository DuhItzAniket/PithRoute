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
