"""Measure, for each MCS, the average SNR at which the first transmission fails 10% of the time.

Writes `sionna_bridge/sionna_bridge/mcs_calibration.json`, which `link.select_mcs` reads.
Seeds start at 10,000,000, so calibration never shares channel draws with tests or results.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor

from link_common import ROOT, run_info, wilson, write_json

SEED = 10_000_000
TARGET = 0.10


def calibrate(job: tuple[int, int, int]) -> dict:
    mcs, blocks, threads = job
    import numpy as np
    import torch

    from sionna_bridge.link import PuschLink

    torch.set_num_threads(threads)
    link = PuschLink(mcs)
    rng = np.random.default_rng(SEED + mcs)
    draws = 0

    def failures(snr: float, n: int) -> int:
        nonlocal draws
        errors = 0
        for start in range(0, n, 100):
            size = min(100, n - start)
            draws += 1
            bits = rng.integers(0, 2, (size, link.tb_size))
            res = link.send_blocks(bits, snr, SEED + mcs * 10_000 + draws, max_tx=1)
            errors += res.failed_after[0]
        return errors

    low, high = -4.0, 24.0  # coarse bisection
    while high - low > 1.0:
        mid = (low + high) / 2
        low, high = (mid, high) if failures(mid, 40) / 40 > TARGET else (low, mid)
    points = {}
    snr = round(2 * (low + high) / 2) / 2
    for _ in range(8):  # widen on a 1 dB grid until 10% is bracketed
        if snr not in points:
            points[snr] = failures(snr, blocks)
        above = [s for s, e in points.items() if e / blocks > TARGET]
        below = [s for s, e in points.items() if e / blocks <= TARGET]
        if above and below:
            break
        snr = snr + 1.0 if above else snr - 1.0
    else:
        raise RuntimeError(f"MCS {mcs}: 10% point not bracketed: {points}")
    a, b = max(above), min(below)
    la, lb = (math.log10(max(points[s], 0.5) / blocks) for s in (a, b))
    threshold = a + (b - a) * (la - math.log10(TARGET)) / (la - lb)
    print(f"MCS {mcs}: {threshold:.2f} dB", flush=True)
    return {
        "mcs": mcs,
        "bits_per_symbol": link.bits_per_symbol,
        "tb_size": link.tb_size,
        "code_blocks_per_tb": link.num_code_blocks,
        "snr_db_at_10pct_bler": round(threshold, 2),
        "points": [
            {
                "snr_db": s,
                "blocks": blocks,
                "failed": e,
                "bler": e / blocks,
                "ci95": wilson(e, blocks),
            }
            for s, e in sorted(points.items())
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mcs", type=int, nargs="+", default=[3, 6, 9, 12, 15, 18])
    ap.add_argument("--blocks", type=int, default=600)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        table = list(pool.map(calibrate, [(m, args.blocks, args.threads) for m in args.mcs]))
    write_json(
        ROOT / "sionna_bridge/sionna_bridge/mcs_calibration.json",
        {
            "args": vars(args),
            "info": run_info(),
            "link": "PUSCH, TS 38.214 Table 5.1.3.1-1, 25 PRB, 30 kHz, 1 layer, 1 RX, TDL-C "
            "100 ns, 15 m/s, 3.5 GHz, linear DMRS interpolation, first transmission only",
            "thresholds": sorted(table, key=lambda e: e["mcs"]),
        },
    )


if __name__ == "__main__":
    main()
