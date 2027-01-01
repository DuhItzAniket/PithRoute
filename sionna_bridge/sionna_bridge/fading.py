"""Scalar fading model for the Rust router's optional Python channel source.

Not a 3GPP channel: it draws one power gain per packet, with no delay, Doppler, OFDM or
channel estimation. It is not used for any result. For those, see `link.py`.
"""

from __future__ import annotations

import math
import random

_MASK64 = (1 << 64) - 1


def _mix_seed(seed: int, session_id: int, seq_num: int) -> int:
    """Same key mixing as Rust's `MockFadingOracle`. The generators differ, so draws differ."""
    mixed = (
        ((seed * 0x9E3779B97F4A7C15) & _MASK64)
        ^ ((session_id * 0xBF58476D1CE4E5B9) & _MASK64)
        ^ ((seq_num * 0x94D049BB133111EB) & _MASK64)
    )
    return mixed & 0x7FFFFFFF


def get_channel_snr(
    session_id: int, seq_num: int, base_snr_db: float, channel_model: str = "rayleigh", seed: int = 42
) -> float:
    """Average SNR plus one random gain. Models: "awgn", "rayleigh", "four-branch"."""
    weights = {"awgn": (), "rayleigh": (1.0,), "four-branch": (0.50, 0.28, 0.14, 0.08)}
    if channel_model not in weights:
        raise ValueError(f"unknown channel model {channel_model!r}")
    if channel_model == "awgn":
        return float(base_snr_db)
    rng = random.Random(_mix_seed(seed, session_id, seq_num))
    gain = sum(-w * math.log(max(1e-6, rng.random())) for w in weights[channel_model])
    return float(base_snr_db + max(-20.0, min(10.0, 10.0 * math.log10(gain))))
