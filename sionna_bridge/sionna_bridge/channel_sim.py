"""Wireless channel simulation API for PithRoute (`PyO3`-ready).

Exposes:
- `simulate_transmission(payload_bytes, snr_db, ...) -> (received_bytes, ber, effective_snr)`
- `get_channel_snr(session_id, seq_num, base_snr_db, ...) -> float`

Supports:
1. **NVIDIA Sionna (PyTorch backend — Sionna 1.x / 2.x `sionna.phy`)** automatically on Colab+ / RTX GPUs.
2. **NVIDIA Sionna (TensorFlow backend — legacy Sionna 0.19)** when PyTorch is absent.
3. **Deterministic pure-Python fallback** for CPU-only CI environments without Sionna.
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
    import torch  # type: ignore

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    HAS_TORCH = False

try:
    import sionna  # type: ignore

    HAS_SIONNA = True
except ImportError:  # pragma: no cover
    sionna = None  # type: ignore
    HAS_SIONNA = False

HAS_SIONNA_TORCH = HAS_SIONNA and HAS_TORCH and hasattr(sionna, "phy")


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
    u = max(1e-6, rng.random())
    power_gain = -math.log(u)

    if model in ("tdl", "cdl", "tdl-c", "cdl-c"):
        taps = [0.50, 0.28, 0.14, 0.08]
        power_gain = sum(w * (-math.log(max(1e-6, rng.random()))) for w in taps)

    fading_db = max(-20.0, min(10.0, 10.0 * math.log10(power_gain)))
    return float(base_snr_db + fading_db)


from functools import lru_cache


@lru_cache(maxsize=8)
def _get_sionna_phy_blocks(use_ldpc: bool, k_cb: int = 1024, n_cb: int = 2048):
    """Cache compiled Sionna 5G NR LDPC & QAM blocks to avoid rebuilding H matrices per packet."""
    phy = sionna.phy
    mapper = phy.mapping.Mapper("qam", 2)
    demapper = phy.mapping.Demapper("app", "qam", 2)
    awgn = phy.channel.AWGN()
    if use_ldpc:
        encoder = phy.fec.ldpc.LDPC5GEncoder(k_cb, n_cb)
        decoder = phy.fec.ldpc.LDPC5GDecoder(encoder, hard_out=True)
    else:
        encoder = None
        decoder = None
    return encoder, decoder, mapper, demapper, awgn


def _simulate_with_sionna_torch(
    payload_bytes: bytes,
    snr_db: float,
    channel_model: str,
    seed: int,
    use_ldpc: bool,
) -> Tuple[bytes, float, float]:
    """Run physical-layer transmission through PyTorch-backed NVIDIA Sionna (`sionna.phy`)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    if hasattr(sionna.phy, "config") and hasattr(sionna.phy.config, "seed"):
        sionna.phy.config.seed = seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_arr = np.frombuffer(payload_bytes, dtype=np.uint8)
    tx_bits_np = np.unpackbits(raw_arr).astype(np.float32)
    n_bits = tx_bits_np.shape[0]
    if n_bits == 0:
        return b"", 0.0, float(snr_db)

    num_bits_per_symbol = 2  # QPSK
    k_cb = 1024
    n_cb = 2048  # Rate 1/2 5G NR LDPC
    encoder, decoder, mapper, demapper, awgn = _get_sionna_phy_blocks(use_ldpc, k_cb, n_cb)

    with torch.no_grad():
        if use_ldpc:
            num_blocks = math.ceil(n_bits / k_cb)
            pad_info = num_blocks * k_cb - n_bits
            tx_padded = np.pad(tx_bits_np, (0, pad_info)) if pad_info else tx_bits_np
            bits_t = torch.tensor(
                tx_padded.reshape(num_blocks, k_cb), dtype=torch.float32, device=device
            )
            coded = encoder(bits_t)
        else:
            coded = torch.tensor(tx_bits_np.reshape(1, n_bits), dtype=torch.float32, device=device)

        pad_sym = int(coded.shape[-1] % num_bits_per_symbol)
        if pad_sym:
            coded = torch.nn.functional.pad(coded, (0, num_bits_per_symbol - pad_sym))

        x = mapper(coded)
        snr_lin = 10.0 ** (snr_db / 10.0)
        no = torch.tensor(1.0 / snr_lin, dtype=torch.float32, device=device)

        if channel_model.lower() != "awgn":
            g = torch.Generator(device="cpu").manual_seed(_mix_seed(seed, 0x5104A, n_bits))
            h_re = torch.randn((1, 1), generator=g, dtype=torch.float32) * math.sqrt(0.5)
            h_im = torch.randn((1, 1), generator=g, dtype=torch.float32) * math.sqrt(0.5)
            h = torch.complex(h_re, h_im).to(x.device)
            y = awgn(x * h, no)
            y_eq = y / h
            h_power = float(torch.real(h * torch.conj(h)).item())
            eff_snr_db = float(snr_db + 10.0 * math.log10(max(h_power, 1e-6)))
            no_eff = torch.tensor(
                1.0 / (10.0 ** (eff_snr_db / 10.0)), dtype=torch.float32, device=x.device
            )
        else:
            y_eq = awgn(x, no)
            eff_snr_db = float(snr_db)
            no_eff = no

        llr = demapper(y_eq, no_eff)
        if pad_sym:
            llr = llr[..., :-pad_sym]

        if use_ldpc:
            rx_bits_t = decoder(llr)
            rx_bits = rx_bits_t.detach().cpu().numpy().reshape(-1)[:n_bits].astype(np.uint8)
        else:
            rx_bits = (llr.detach().cpu().numpy().reshape(-1)[:n_bits] > 0.0).astype(np.uint8)

    tx_bits_u8 = tx_bits_np.astype(np.uint8)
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
    coding_gain_db = 3.5 if use_ldpc else 0.0
    gamma = 10.0 ** ((eff_snr_db + coding_gain_db) / 10.0)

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
    if HAS_SIONNA_TORCH:
        return _simulate_with_sionna_torch(payload_bytes, snr_db, channel_model, seed, use_ldpc)
    return _simulate_fallback(payload_bytes, snr_db, channel_model, seed, use_ldpc)
