"""Compare the published OFDM link with the repaired one on the same 32 KiB tensor size.

`legacy` runs `ofdm_phy.py` exactly as released in v2.0.1 (read from git, commit 5750edc) and
counts code-block errors inside it. Its retries add 10*log10(n) dB instead of combining.
`repaired` runs `sionna_bridge.link` at constant SNR. The two links use different bandwidths
(1.9 and 9 MHz), so this shows that the fault is gone; it is not a receiver comparison.
`ablation` changes one part of the repaired link at a time, at a fixed MCS and SNR.
"""

from __future__ import annotations

import argparse
import sys
import types
from concurrent.futures import ProcessPoolExecutor

from link_common import ROOT, git, run_info, wilson, write_json

LEGACY = "5750edc"
SNRS = [0.0, 4.0, 8.0, 12.0, 16.0]
PAYLOAD, MASK = 32_768, 32
SEED = 20_000_000


def payload(index: int):
    import numpy as np

    data = np.random.default_rng(SEED + index).integers(0, 256, PAYLOAD + MASK, dtype=np.uint8)
    return data[:PAYLOAD].tobytes(), data[PAYLOAD:].tobytes()


def legacy(snr: float, tensors: int) -> dict:
    import numpy as np

    source = git("show", f"{LEGACY}:sionna_bridge/sionna_bridge/ofdm_phy.py")
    old = types.ModuleType("legacy_ofdm_phy")
    sys.modules[old.__name__] = old
    exec(compile(source, "ofdm_phy.py@" + LEGACY, "exec"), old.__dict__)
    counts: list[list[int]] = []
    send = old._transmit_bits_ofdm_sionna

    def counted(tx, *args, **kwargs):
        rx, ber = send(tx, *args, **kwargs)
        pad = -len(tx) % 1024
        wrong = np.pad(tx.astype(np.uint8) != rx, (0, pad)).reshape(-1, 1024).any(axis=1)
        counts[-1].append((int(wrong.sum()), len(wrong)))
        return rx, ber

    old._transmit_bits_ofdm_sionna = counted
    intact = used = 0
    for i in range(tensors):
        counts.append([])
        data, mask = payload(i)
        res = old.simulate_3gpp_ofdm_uep_transmission(
            data, mask, snr_db=snr, seed=SEED + i, max_harq_tx=3
        )
        intact += res.crc_passed
        used += res.harq_transmissions
    tries = [[t[k] for t in counts if len(t) > k] for k in range(3)]
    return {
        "modulation": res.mcs.modulation_name,
        "code_rate": res.mcs.code_rate,
        "code_block_errors_by_attempt": [
            {
                "failed": sum(f for f, _ in t),
                "sent": sum(n for _, n in t),
                "ci95": wilson(sum(f for f, _ in t), sum(n for _, n in t)) if t else None,
            }
            for t in tries
        ],
        "whole_tensor_sends": used,
        "tensors_intact": intact,
    }


def repaired(snr: float, tensors: int) -> dict:
    import numpy as np

    from sionna_bridge.link import PuschLink, select_mcs, send_tensor

    link = PuschLink(select_mcs(snr))
    failed, blocks, slots, intact, bad, lost, undetected = np.zeros(4, int), 0, 0, 0, 0, 0, 0
    for i in range(tensors):
        data, mask = payload(i)
        out = send_tensor(link, data, mask, snr, SEED + i)
        failed += out.blocks.failed_after
        blocks += len(out.blocks.ok)
        slots += out.blocks.slots_used
        intact += out.intact
        lost += int((~out.payload_ok).sum())
        undetected += out.blocks.undetected_errors
        good = out.payload_ok
        bad += int((out.payload[good] != np.frombuffer(data, np.uint8)[good]).sum())
    return {
        "mcs": link.mcs,
        "tb_size": link.tb_size,
        "blocks": blocks,
        "blocks_failed_after_tx": failed.tolist(),
        "ci95_after_tx": [wilson(int(f), blocks) for f in failed],
        "slots_used": slots,
        "slots_per_tensor": slots / tensors,
        "tensors_intact": intact,
        "payload_bytes_erased": lost,
        "payload_bytes_wrong_but_trusted": bad,
        "undetected_block_errors": undetected,
    }


def ablation(name: str, blocks: int) -> dict:
    import numpy as np

    from sionna_bridge.link import PuschLink, calibration

    mcs = 12
    entry = next(e for e in calibration()["thresholds"] if e["mcs"] == mcs)
    snr = entry["snr_db_at_10pct_bler"] - 3.0  # 3 dB below calibration, where retries matter
    link = PuschLink(mcs, estimator={"nn": "nn", "perfect": "perfect"}.get(name, "lin"))
    failed = np.zeros(4, int)
    for start in range(0, blocks, 100):
        bits = np.random.default_rng(SEED + start).integers(0, 2, (100, link.tb_size))
        res = link.send_blocks(bits, snr, SEED + start, combine=name != "no_combining")
        failed += res.failed_after
    return {
        "mcs": mcs,
        "snr_db": snr,
        "blocks": blocks,
        "blocks_failed_after_tx": failed.tolist(),
        "ci95_after_tx": [wilson(int(f), blocks) for f in failed],
    }


def run(job: tuple) -> dict:
    arm, key, n, threads = job
    import torch

    torch.set_num_threads(threads)
    record = {"arm": arm, **({"variant": key} if arm == "ablation" else {"snr_db": key, "tensors": n})}
    record |= {"legacy": legacy, "repaired": repaired, "ablation": ablation}[arm](key, n)
    print(record, flush=True)
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tensors", type=int, default=20)
    ap.add_argument("--ablation-blocks", type=int, default=600)
    ap.add_argument("--arms", nargs="+", default=["legacy", "repaired", "ablation"])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="docs/data/link_before_after.json")
    args = ap.parse_args()
    jobs = [(a, s, args.tensors, args.threads) for a in ("legacy", "repaired") for s in SNRS]
    jobs += [
        ("ablation", v, args.ablation_blocks, args.threads)
        for v in ("as_built", "nn", "perfect", "no_combining")
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        records = list(pool.map(run, [j for j in jobs if j[0] in args.arms]))
    write_json(
        ROOT / args.out,
        {
            "args": vars(args),
            "info": run_info() | {"legacy_commit": LEGACY},
            "payload_bytes": PAYLOAD,
            "records": records,
        },
    )


if __name__ == "__main__":
    main()
