"""Zero-copy shared-memory CSI publisher for `GistUPF` (`ShmChannelOracle`).

Matches the exact 32-byte `#[repr(C)]` layout of `gist_upf::ShmCsiSlot` (`<QIffIQ`),
allowing NVIDIA Sionna (or a BorrowPHY L1 receiver) to stream live per-session SNR
and transport-block capacity into `GistUPF` without Python GIL contention on the
hot packet forwarding path.
"""

from __future__ import annotations

import mmap
import os
import struct
from pathlib import Path

# <Q (u64 session_id), I (u32 seq_num), f (f32 snr_db), f (f32 fading_gain_db),
#  I (u32 slot_capacity_bytes), Q (u64 generation) -> 32 bytes
SLOT_STRUCT = struct.Struct("<QIffIQ")
assert SLOT_STRUCT.size == 32


class ShmCsiPublisher:
    """Memory-mapped CSI writer compatible with Rust's `ShmChannelOracle`."""

    def __init__(self, path: str | os.PathLike[str], num_slots: int = 256) -> None:
        self.path = Path(path)
        self.num_slots = num_slots
        total_bytes = num_slots * SLOT_STRUCT.size

        self._file = open(self.path, "w+b")
        self._file.truncate(total_bytes)
        self._mmap = mmap.mmap(self._file.fileno(), total_bytes)
        self._generation = 0

    def publish(
        self,
        session_id: int,
        seq_num: int,
        snr_db: float,
        fading_gain_db: float = 0.0,
        slot_capacity_bytes: int = 0,
    ) -> None:
        """Write live CSI for `session_id` into its fixed shared-memory slot."""
        self._generation += 1
        idx = session_id % self.num_slots
        offset = idx * SLOT_STRUCT.size
        packed = SLOT_STRUCT.pack(
            session_id,
            seq_num,
            float(snr_db),
            float(fading_gain_db),
            int(slot_capacity_bytes),
            self._generation,
        )
        self._mmap[offset : offset + SLOT_STRUCT.size] = packed

    def close(self) -> None:
        self._mmap.close()
        self._file.close()

    def __enter__(self) -> "ShmCsiPublisher":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
