"""5G NR PUSCH link for split-AI tensors, assembled from NVIDIA Sionna's own NR blocks.

One transport block (TB) fills one slot of the allocation. Each TB carries its own CRC,
so the receiver knows exactly which bytes it may trust. A failed TB is sent again and the
soft values (LLRs) of all its receptions are added before decoding (Chase combining).

Simulated: CP-OFDM PUSCH, 30 kHz spacing, one layer, one receive antenna, DMRS-based
channel estimation, LMMSE equalisation, LDPC with NR rate matching and bit interleaving.

Not simulated: redundancy versions other than RV0, control channels and feedback delay,
timing or frequency offset, interference, and time correlation between slots (every slot
sees an independent TDL realisation). Nothing here measures or predicts latency.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import sionna.phy as _phy
    import torch

    HAS_SIONNA_PHY = True
except ImportError:  # pragma: no cover
    _phy = None
    torch = None
    HAS_SIONNA_PHY = False

NUM_PRB = 25
MAX_TX = 4
MASK_COPIES = 3
CALIBRATION_FILE = Path(__file__).with_name("mcs_calibration.json")


@lru_cache(maxsize=1)
def calibration() -> dict:
    """MCS thresholds measured by `scripts/calibrate_mcs.py`."""
    return json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))


def select_mcs(snr_db: float) -> int:
    """Highest MCS (TS 38.214 Table 5.1.3.1-1) whose first-try block error rate was
    measured at 10% or less at this average SNR; the lowest calibrated MCS otherwise."""
    table = calibration()["thresholds"]
    usable = [e["mcs"] for e in table if e["snr_db_at_10pct_bler"] <= snr_db]
    return max(usable) if usable else min(e["mcs"] for e in table)


@dataclass
class BlockOutcome:
    """Result of sending a batch of transport blocks."""

    bits: np.ndarray  # [blocks, tb_size]; only rows with ok=True may be used
    ok: np.ndarray  # CRC result after the last transmission
    transmissions: np.ndarray  # slots spent on each block
    undetected_errors: int  # CRC passed but bits differ (simulation-only knowledge)
    failed_after: list[int]  # blocks still failing after 1, 2, ... transmissions

    @property
    def slots_used(self) -> int:
        return int(self.transmissions.sum())


class PuschLink:
    """PUSCH link for one MCS. `estimator` is "lin", "nn" or "perfect"; `channel` is
    "tdl-c" or "awgn"."""

    def __init__(
        self,
        mcs: int,
        channel: str = "tdl-c",
        estimator: str = "lin",
        num_prb: int = NUM_PRB,
        delay_spread_s: float = 100e-9,
        speed_mps: float = 15.0,
        carrier_hz: float = 3.5e9,
    ) -> None:
        if not HAS_SIONNA_PHY:
            raise RuntimeError("PuschLink needs NVIDIA Sionna; there is no fallback model")
        if channel not in ("tdl-c", "awgn") or estimator not in ("lin", "nn", "perfect"):
            raise ValueError(f"unsupported link: channel={channel}, estimator={estimator}")
        from sionna.phy.nr import (
            LayerDemapper,
            PUSCHConfig,
            PUSCHLSChannelEstimator,
            PUSCHTransmitter,
            TBDecoder,
        )
        from sionna.phy.ofdm import LinearDetector

        cfg = PUSCHConfig()
        cfg.carrier.subcarrier_spacing = 30
        cfg.carrier.n_size_grid = num_prb
        cfg.num_layers = 1
        cfg.num_antenna_ports = 1
        cfg.dmrs.additional_position = 1
        cfg.tb.mcs_table = 1
        cfg.tb.mcs_index = mcs
        self.mcs = mcs
        self.channel = channel
        self.estimator = estimator
        self._tx = PUSCHTransmitter(cfg, return_bits=False)
        self.tb_size = int(self._tx._tb_size)
        self.bits_per_symbol = int(self._tx._num_bits_per_symbol)
        self.num_code_blocks = int(self._tx._tb_encoder.num_cbs)
        grid = self._tx.resource_grid
        if channel == "tdl-c":
            tdl = _phy.channel.tr38901.TDL(
                model="C",
                delay_spread=delay_spread_s,
                carrier_frequency=carrier_hz,
                min_speed=speed_mps,
                max_speed=speed_mps,
            )
            # TDL has unit power on average. `normalize_channel=True` would rescale every slot to
            # the same power and so remove the deep fades that retries exist for.
            self._fading = _phy.channel.OFDMChannel(
                tdl, grid, normalize_channel=False, return_channel=True
            )
        else:
            self._awgn = _phy.channel.AWGN()
        if estimator != "perfect":
            self._estimate = PUSCHLSChannelEstimator(
                grid,
                cfg.dmrs.length,
                cfg.dmrs.additional_position,
                cfg.dmrs.num_cdm_groups_without_data,
                interpolation_type=estimator,
            )
        self._detect = LinearDetector(
            "lmmse",
            "bit",
            "maxlog",
            grid,
            _phy.mimo.StreamManagement(np.array([[1]]), 1),
            "qam",
            self.bits_per_symbol,
        )
        self._demap_layers = LayerDemapper(
            self._tx._layer_mapper, num_bits_per_symbol=self.bits_per_symbol
        )
        self._decode = TBDecoder(self._tx._tb_encoder)

    def _llrs(self, x: "torch.Tensor", no: "torch.Tensor") -> "torch.Tensor":
        if self.channel == "tdl-c":
            y, h = self._fading(x, no)
        else:
            y = self._awgn(x, no)
            h = torch.ones_like(y)[:, :, :, None, None]
        if self.estimator == "perfect":
            err_var = torch.zeros(1, dtype=h.real.dtype, device=h.device)
        else:
            h, err_var = self._estimate(y, no)
        return self._demap_layers(self._detect(y, h, err_var, no))

    def send_blocks(
        self,
        bits: np.ndarray,
        snr_db: float,
        seed: int,
        max_tx: int = MAX_TX,
        combine: bool = True,
    ) -> BlockOutcome:
        """Send `[blocks, tb_size]` bits at a constant average SNR, resending failed blocks."""
        bits = np.asarray(bits)
        if bits.ndim != 2 or bits.shape[1] != self.tb_size:
            raise ValueError(f"expected [blocks, {self.tb_size}] bits, got {bits.shape}")
        if max_tx < 1:
            raise ValueError("max_tx must be at least 1")
        _phy.config.seed = seed
        with torch.no_grad():
            b = torch.tensor(bits, dtype=torch.float32, device=_phy.config.device)
            x = self._tx(b[:, None, :])
            no = torch.tensor(10.0 ** (-snr_db / 10.0), dtype=torch.float32, device=b.device)
            out = torch.zeros_like(b)
            ok = torch.zeros(len(b), dtype=torch.bool, device=b.device)
            used = torch.zeros(len(b), dtype=torch.long, device=b.device)
            soft = None
            failed_after = []
            for _ in range(max_tx):
                todo = torch.nonzero(~ok).flatten()
                if len(todo):
                    llr = self._llrs(x[todo], no)
                    if soft is None:
                        soft = torch.zeros((len(b), *llr.shape[1:]), device=b.device)
                    soft[todo] = soft[todo] + llr if combine else llr
                    decoded, crc = self._decode(soft[todo])
                    out[todo] = decoded[:, 0]
                    ok[todo] = crc.reshape(-1)
                    used[todo] += 1
                failed_after.append(int((~ok).sum()))
            wrong = (out != b).any(dim=1)
        return BlockOutcome(
            bits=out.cpu().numpy().astype(np.uint8),
            ok=ok.cpu().numpy(),
            transmissions=used.cpu().numpy(),
            undetected_errors=int((wrong & ok).sum()),
            failed_after=failed_after,
        )


def check_not_saturated(ok: np.ndarray, transmissions: np.ndarray, max_tx: int) -> None:
    """Stop if no block was delivered or every block used every retry: the link is broken or
    the operating point is useless, and accuracy measured over it would mean nothing."""
    if max_tx > 1 and (np.asarray(transmissions) >= max_tx).all():
        raise RuntimeError("every block hit the retry limit")
    if not np.asarray(ok).any():
        raise RuntimeError("no block was delivered")


@dataclass
class TensorOutcome:
    """What the receiver knows after one tensor: data, and which bytes are valid."""

    payload: np.ndarray
    payload_ok: np.ndarray
    mask: Optional[bytes]  # None when every copy was lost
    blocks: BlockOutcome

    @property
    def intact(self) -> bool:
        return self.mask is not None and bool(self.payload_ok.all())


def frame_tensor(payload: bytes, mask: bytes, tb_bytes: int) -> tuple[np.ndarray, int]:
    """Lay out a tensor as `[blocks, tb_bytes]`. Each of the first `MASK_COPIES` blocks starts
    with a full copy of the channel mask, so one good block among them is enough."""
    if tb_bytes <= len(mask):
        raise ValueError("transport block too small for the channel mask")
    blocks = 1
    while blocks * tb_bytes - min(blocks, MASK_COPIES) * len(mask) < len(payload):
        blocks += 1
    copies = min(blocks, MASK_COPIES)
    frame = np.zeros((blocks, tb_bytes), dtype=np.uint8)
    data = np.frombuffer(payload, dtype=np.uint8)
    pos = 0
    for i in range(blocks):
        start = len(mask) if i < copies else 0
        frame[i, :start] = np.frombuffer(mask, dtype=np.uint8)[:start]
        part = data[pos : pos + tb_bytes - start]
        frame[i, start : start + len(part)] = part
        pos += len(part)
    return frame, copies


def unframe_tensor(
    frame: np.ndarray, ok: np.ndarray, payload_len: int, mask_len: int
) -> tuple[np.ndarray, np.ndarray, Optional[bytes]]:
    """Inverse of `frame_tensor`. Bytes from failed blocks are zeroed and marked invalid."""
    copies = min(len(frame), MASK_COPIES)
    mask = next((frame[i, :mask_len].tobytes() for i in range(copies) if ok[i]), None)
    starts = [mask_len if i < copies else 0 for i in range(len(frame))]
    data = np.concatenate([np.where(g, r[s:], 0) for r, g, s in zip(frame, ok, starts)])
    valid = np.concatenate([np.full(len(r) - s, g) for r, g, s in zip(frame, ok, starts)])
    return data[:payload_len].astype(np.uint8), valid[:payload_len].astype(bool), mask


def send_tensor(
    link: PuschLink, payload: bytes, mask: bytes, snr_db: float, seed: int, max_tx: int = MAX_TX
) -> TensorOutcome:
    """Send a packed tensor. Lengths and shape are assumed known to the receiver."""
    tb_bytes = link.tb_size // 8
    frame, _ = frame_tensor(payload, mask, tb_bytes)
    bits = np.zeros((len(frame), link.tb_size), dtype=np.uint8)
    bits[:, : tb_bytes * 8] = np.unpackbits(frame, axis=1)
    res = link.send_blocks(bits, snr_db, seed, max_tx)
    rx = np.packbits(res.bits[:, : tb_bytes * 8], axis=1)
    data, valid, rx_mask = unframe_tensor(rx, res.ok, len(payload), len(mask))
    return TensorOutcome(data, valid, rx_mask, res)


def rebuild_tensor(
    payload: np.ndarray,
    payload_ok: np.ndarray,
    mask: Optional[bytes],
    shape: tuple[int, int, int, int],
    int8: bool,
    channel_means: np.ndarray,
) -> np.ndarray:
    """Dense FP32 tensor. Pruned channels and erased values take the channel mean; an INT8
    channel whose scale was erased is filled entirely."""
    n, channels, h, w = shape
    if n != 1:
        raise ValueError("one tensor at a time")
    spatial = h * w
    means = np.asarray(channel_means, dtype=np.float32)
    dense = np.repeat(means[:, None], spatial, axis=1)
    if mask is None:
        return dense.reshape(shape)
    kept = np.flatnonzero(
        np.unpackbits(np.frombuffer(mask, dtype=np.uint8), bitorder="little")[:channels]
    )
    per_channel = spatial + 2 if int8 else spatial * 2
    if len(payload) != len(kept) * per_channel:
        raise ValueError("payload length does not match the channel mask")
    rows = payload.reshape(len(kept), per_channel)
    good = payload_ok.reshape(len(kept), per_channel)
    if int8:
        scale = np.frombuffer(rows[:, :2].tobytes(), dtype="<f2").astype(np.float32)
        values = rows[:, 2:].view(np.int8).astype(np.float32) * scale[:, None]
        valid = good[:, 2:] & good[:, :2].all(axis=1, keepdims=True)
    else:
        values = np.frombuffer(rows.tobytes(), dtype="<f2").reshape(len(kept), spatial)
        values = values.astype(np.float32)
        valid = good.reshape(len(kept), spatial, 2).all(axis=2)
    dense[kept] = np.where(valid, values, dense[kept])
    return dense.reshape(shape)

