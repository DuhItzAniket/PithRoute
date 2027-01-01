"""NumPy version of the Rust packing format, so evaluation needs no compiled extension.

`tests/test_packing.py` compares the bytes with `pare_py` when that extension is installed.
"""

from __future__ import annotations

import numpy as np


def prune_and_pack(z: np.ndarray, keep: int, int8: bool) -> tuple[bytes, bytes]:
    """Keep the `keep` channels of an FP16 `[1, C, H, W]` tensor with the most energy.

    Returns `(mask, payload)`. INT8 channels are an FP16 scale followed by signed bytes.
    """
    x = np.asarray(z, dtype="<f2")[0]
    channels = x.shape[0]
    if not 1 <= keep <= channels:
        raise ValueError(f"keep must be in 1..{channels}")
    flat = x.reshape(channels, -1).astype(np.float32)
    energy = (flat**2).sum(axis=1)
    kept = np.sort(np.argsort(-energy, kind="stable")[:keep])
    flags = np.zeros(channels, dtype=np.uint8)
    flags[kept] = 1
    mask = np.packbits(flags, bitorder="little").tobytes()
    if not int8:
        return mask, x[kept].tobytes()
    flat = flat[kept]
    scale = np.maximum(np.abs(flat).max(axis=1) / np.float32(127.0), np.float32(1e-6))
    scaled = flat * (np.float32(1.0) / scale)[:, None]
    rounded = np.trunc(scaled + np.copysign(np.float32(0.5), scaled))  # half away from zero
    q = np.clip(rounded, -127, 127).astype(np.int8)
    head = scale.astype("<f2").reshape(-1, 1).view(np.uint8)
    return mask, np.concatenate([head, q.view(np.uint8)], axis=1).tobytes()
