"""Wireless channel simulation API for PithRoute (`PyO3`-ready).

Exposes:
- `simulate_transmission(payload_bytes, snr_db, ...) -> (received_bytes, ber, effective_snr)`
- `get_channel_snr(session_id, seq_num, base_snr_db, ...) -> float`

Uses NVIDIA Sionna (`sionna.phy` / `sionna.channel` + LDPC) automatically when
installed (e.g., Google Colab+ GPU or NVIDIA AI-RAN host), and falls back to an
exact deterministic AWGN / Rayleigh / 3GPP-TDL-like baseband model in pure Python
or NumPy when Sionna is not present in CPU-only environments.
"""

from __future__ import annotations

import math
import random
from typing import Tuple

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore
    HAS_NUMPY = False

try:
    import tensorflow as tf  # type: ignore
    import sionna  # type: ignore

    HAS_SIONNA = True
except ImportError:  # pragma: no cover
    tf = None  # type: ignore
    sionna = None  # type: ignore
    HAS_SIONNA = False


def _mix_seed(seed: int, session_id: int = 0, seq_num: int = 0) -> int:
    """Deterministic 64-bit seed mixer matching Rust's `MockFadingOracle`."""
    mask = (1 << 64) - 1
    mixed = (
        ((seed * 0x9E3779B97F4A7C15) & mask)
        ^ ((session_id * 0xBF58476D1CE4E5B9) & mask)
        ^ ((seq_num * 0x94D049BB133111EB) & mask)
    )
    return mixed & 0x7FFFFFFF


def get_channel_snr(
    session_id: int,
    seq_num: int,
    base_snr_db: float,
    channel_model: str = "rayleigh",
    seed: int = 42,
) -> float:
    """Return instantaneous post-fading link SNR (dB) for `(session_id, seq_num)`.

    Called directly by `gist-upf`'s `PyO3SionnaOracle` to query live per-link CSI.
    """
    model = channel_model.lower()
    if model == "awgn":
        return float(base_snr_db)

    rng = random.Random(_mix_seed(seed, session_id, seq_num))
    # Complex Gaussian h = (x + j*y) / sqrt(2) => |h|^2 ~ Exp(1)
    u = max(1e-6, rng.random())
    power_gain = -math.log(u)

    if model in ("tdl", "cdl", "tdl-c", "cdl-c"):
        # Multi-tap 3GPP TDL/CDL diversity reduces deep-fade variance (4-tap Nakagami-like sum)
        taps = [0.50, 0.28, 0.14, 0.08]
        power_gain = sum(w * (-math.log(max(1e-6, rng.random()))) for w in taps)

    fading_db = max(-20.0, min(10.0, 10.0 * math.log10(power_gain)))
    return float(base_snr_db + fading_db)


def _simulate_with_sionna(
    payload_bytes: bytes,
    snr_db: float,
    channel_model: str,
    seed: int,
    use_ldpc: bool,
) -> Tuple[bytes, float, float]:
    """Run physical-layer transmission through NVIDIA Sionna (AWGN / Rayleigh + optional 5G LDPC)."""
    tf.random.set_seed(seed)
    np.random.seed(seed)

    raw_arr = np.frombuffer(payload_bytes, dtype=np.uint8)
    tx_bits = np.unpackbits(raw_arr).astype(np.float32)
    n_bits = tx_bits.shape[0]
    if n_bits == 0:
        return b"", 0.0, float(snr_db)

    # Support both Sionna 0.19 (`sionna.*`) and Sionna 1.x (`sionna.phy.*`)
    phy_root = getattr(sionna, "phy", sionna)
    mapping_mod = phy_root.mapping
    channel_mod = phy_root.channel

    # QPSK mapping (2 bits/symbol)
    num_bits_per_symbol = 2
    if use_ldpc:
        fec_ldpc = phy_root.fec.ldpc
        code_rate = 0.5
        k = max(32, n_bits)
        n = int(k / code_rate)
        encoder = fec_ldpc.LDPC5GEncoder(k, n)
        decoder = fec_ldpc.LDPC5GDecoder(encoder, hard_out=True)
        bits_tf = tf.reshape(tf.constant(tx_bits), [1, k])
        coded = encoder(bits_tf)
    else:
        coded = tf.reshape(tf.constant(tx_bits), [1, n_bits])

    # Pad to even length for QPSK
    pad = int(coded.shape[-1] % num_bits_per_symbol)
    if pad:
        coded = tf.pad(coded, [[0, 0], [0, num_bits_per_symbol - pad]])

    mapper = mapping_mod.Mapper("qam", num_bits_per_symbol)
    demapper = mapping_mod.Demapper("app", "qam", num_bits_per_symbol)
    awgn = channel_mod.AWGN()

    x = mapper(coded)
    snr_lin = 10.0 ** (snr_db / 10.0)
    no = tf.cast(1.0 / snr_lin, tf.float32)

    if channel_model.lower() != "awgn":
        # Flat Rayleigh block fading coefficient h ~ CN(0, 1)
        h_real = tf.random.normal([1, 1], stddev=math.sqrt(0.5))
        h_imag = tf.random.normal([1, 1], stddev=math.sqrt(0.5))
        h = tf.complex(h_real, h_imag)
        y = awgn([x * h, no])
        # Perfect CSI equalization (MMSE/ZF)
        y_eq = y / h
        h_power = float(tf.math.real(h * tf.math.conj(h)).numpy().item())
        eff_snr_db = float(snr_db + 10.0 * math.log10(max(h_power, 1e-6)))
        no_eff = tf.cast(1.0 / (10.0 ** (eff_snr_db / 10.0)), tf.float32)
    else:
        y_eq = awgn([x, no])
        eff_snr_db = float(snr_db)
        no_eff = no

    llr = demapper([y_eq, no_eff])
    if pad:
        llr = llr[:, :-pad]

    if use_ldpc:
        rx_bits_tf = decoder(llr)
        rx_bits = rx_bits_tf.numpy().reshape(-1)[:n_bits].astype(np.uint8)
    else:
        rx_bits = (llr.numpy().reshape(-1)[:n_bits] > 0.0).astype(np.uint8)

    tx_bits_u8 = tx_bits.astype(np.uint8)
    ber = float(np.mean(tx_bits_u8 != rx_bits))
    received_bytes = np.packbits(rx_bits).tobytes()[: len(payload_bytes)]
    return received_bytes, ber, eff_snr_db


def _simulate_fallback(
    payload_bytes: bytes,
    snr_db: float,
    channel_model: str,
    seed: int,
    use_ldpc: bool,
) -> Tuple[bytes, float, float]:
    """Deterministic BPSK/QPSK AWGN or Rayleigh fallback when Sionna is not installed."""
    if not payload_bytes:
        return b"", 0.0, float(snr_db)

    eff_snr_db = get_channel_snr(0, 0, snr_db, channel_model=channel_model, seed=seed)
    # Approximate ~3.5 dB coding gain when LDPC is enabled
    coding_gain_db = 3.5 if use_ldpc else 0.0
    gamma = 10.0 ** ((eff_snr_db + coding_gain_db) / 10.0)

    # Exact coherent BPSK/QPSK bit error probability: Q(sqrt(2 * Eb/N0)) = 0.5 * erfc(sqrt(gamma))
    p_err = 0.5 * math.erfc(math.sqrt(max(gamma, 1e-12)))

    rng = random.Random(_mix_seed(seed, 0x5104A, len(payload_bytes)))
    out = bytearray(payload_bytes)
    total_bits = len(payload_bytes) * 8
    bit_errors = 0

    if p_err > 1e-12:
        for i in range(len(out)):
            flip_mask = 0
            for b in range(8):
                if rng.random() < p_err:
                    flip_mask |= 1 << b
                    bit_errors += 1
            out[i] ^= flip_mask

    ber = bit_errors / total_bits if total_bits > 0 else 0.0
    return bytes(out), float(ber), float(eff_snr_db)


def simulate_transmission(
    payload_bytes: bytes,
    snr_db: float,
    channel_model: str = "awgn",
    seed: int = 42,
    use_ldpc: bool = False,
) -> Tuple[bytes, float, float]:
    """Simulate wireless transmission of a Semantic PDU payload over a fading channel.

    Args:
        payload_bytes: Raw packed sparse tensor bytes from `GistUPF` / `PareUPF`.
        snr_db: Nominal average link SNR in dB.
        channel_model: `"awgn"`, `"rayleigh"`, or `"tdl"` / `"cdl"`.
        seed: Reproducible PRNG seed shared with Rust evaluation harness.
        use_ldpc: If True, applies 5G NR LDPC channel coding (rate 1/2).

    Returns:
        Tuple of `(received_bytes, ber, effective_snr)`:
        - `received_bytes`: Corrupted/decoded payload bytes of equal length.
        - `ber`: Measured Bit Error Rate in `[0.0, 1.0]`.
        - `effective_snr`: Post-fading instantaneous SNR in dB.
    """
    if HAS_SIONNA:
        return _simulate_with_sionna(payload_bytes, snr_db, channel_model, seed, use_ldpc)
    return _simulate_fallback(payload_bytes, snr_db, channel_model, seed, use_ldpc)
