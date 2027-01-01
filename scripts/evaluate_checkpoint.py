"""Accuracy of a split ResNet-18 over the simulated radio link, on the full CIFAR-10 test set.

No accuracy from this script has been published yet. Check a setup first with
`--random-weights --synthetic`; such runs are marked and only show that the pipeline works.

For each SNR and channel seed the link is simulated once, as a pass/fail trace with one row
per image. Every method reads the same rows, so methods can be compared image by image. This
is exact because a block that passes its CRC is delivered unchanged (the script stops if an
undetected error occurs) and a failed block becomes erasures, whatever it carried.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from link_common import public, run_info, wilson, write_json

from sionna_bridge.link import (
    MAX_TX,
    PuschLink,
    check_not_saturated,
    frame_tensor,
    rebuild_tensor,
    select_mcs,
    unframe_tensor,
)
from sionna_bridge.packing import prune_and_pack
from sionna_bridge.split_resnet import SplitResNet18

SHAPE = (1, 256, 8, 8)
METHODS = {  # channels kept, INT8
    "fp16_all": (256, False),
    "int8_all": (256, True),
    "fp16_half": (128, False),
    "int8_half": (128, True),
}


def load_images(args) -> tuple[torch.Tensor, torch.Tensor]:
    if args.synthetic:
        gen = torch.Generator().manual_seed(0)
        n = args.images or 16
        return torch.randn(n, 3, 32, 32, generator=gen), torch.randint(0, 10, (n,), generator=gen)
    from torchvision.datasets import CIFAR10

    test = CIFAR10(args.data, train=False, download=args.download)
    x = torch.tensor(test.data).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)
    n = args.images or len(x)
    return ((x - mean) / std)[:n], torch.tensor(test.targets)[:n]


def training_means(model, args, device) -> np.ndarray:
    """Mean of each split channel over training images, never test images."""
    if args.synthetic:
        x = torch.randn(64, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    else:
        from torchvision.datasets import CIFAR10

        data = CIFAR10(args.data, train=True, download=args.download).data[:2000]
        x = torch.tensor(data).permute(0, 3, 1, 2).float() / 255
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
        x = (x - mean) / torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)
    parts = [model.encoder(b.to(device)).mean(dim=(0, 2, 3)).cpu() for b in x.split(100)]
    return torch.stack(parts).mean(dim=0).numpy()


def trace(link: PuschLink, rows: int, cols: int, snr: float, seed: int, max_tx: int, batch: int):
    """Pass/fail and slots used for `rows x cols` transport blocks carrying random bits."""
    total = rows * cols
    ok, used = np.zeros(total, bool), np.zeros(total, int)
    rng = np.random.default_rng(seed)
    for i, start in enumerate(range(0, total, batch)):
        size = min(batch, total - start)
        bits = rng.integers(0, 2, (size, link.tb_size), dtype=np.uint8)
        # Seeds of different runs must not overlap: 100,000 batches per channel seed.
        res = link.send_blocks(bits, snr, seed * 100_000 + i, max_tx)
        if res.undetected_errors:
            raise RuntimeError("CRC passed on a wrong block; the pass/fail trace is not valid")
        ok[start : start + size], used[start : start + size] = res.ok, res.transmissions
    return ok.reshape(rows, cols), used.reshape(rows, cols)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--random-weights", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="random images and labels")
    ap.add_argument("--data", default="data/cifar10")
    ap.add_argument("--download", action="store_true", help="fetch CIFAR-10 if missing")
    ap.add_argument("--images", type=int, default=0, help="0 means the whole test set")
    ap.add_argument("--snr", type=float, nargs="+", default=[4.0, 8.0, 12.0, 16.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--max-tx", type=int, default=MAX_TX)
    ap.add_argument("--batch", type=int, default=100, help="transport blocks simulated at once")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.synthetic and not args.random_weights:
        ap.error("--synthetic has no meaning for a trained checkpoint")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = SplitResNet18().to(device).eval()
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))

    images, labels = load_images(args)
    with torch.no_grad():
        means = training_means(model, args, device)
        z = torch.cat([model.encoder(b.to(device)).cpu() for b in images.split(100)])
        latents = z.numpy().astype(np.float16)

        def correct(dense: list[np.ndarray]) -> np.ndarray:
            batches = torch.from_numpy(np.concatenate(dense)).split(100)
            pred = torch.cat([model.decoder(b.to(device)).argmax(1).cpu() for b in batches])
            return (pred == labels).numpy()

        records, per_image = [], {}

        def record(hits: np.ndarray, method: str, **extra) -> None:
            row = {"method": method, **extra, "images": len(hits), "correct": int(hits.sum())}
            row["ci95_images_only"] = wilson(row["correct"], row["images"])
            records.append(row)
            per_image[f"{method}|{extra.get('snr_db')}|{extra.get('seed')}"] = np.packbits(hits)
            print(row, flush=True)

        record(correct([latents.astype(np.float32)]), "no_radio_no_packing")
        packed = {
            m: [prune_and_pack(x[None], k, i8) for x in latents] for m, (k, i8) in METHODS.items()
        }
        for m, (_, i8) in METHODS.items():
            full = [
                rebuild_tensor(np.frombuffer(p, np.uint8), np.ones(len(p), bool), b, SHAPE, i8, means)
                for b, p in packed[m]
            ]
            record(correct(full), m)

        for snr in args.snr:
            link = PuschLink(select_mcs(snr))
            tb = link.tb_size // 8
            frames = {m: [frame_tensor(p, b, tb)[0] for b, p in v] for m, v in packed.items()}
            cols = max(len(f[0]) for f in frames.values())
            for seed in args.seeds:
                ok, used = trace(link, len(images), cols, snr, seed, args.max_tx, args.batch)
                check_not_saturated(ok, used, args.max_tx)
                for m, (_, i8) in METHODS.items():
                    n = len(frames[m][0])
                    dense = []
                    for i, frame in enumerate(frames[m]):
                        size = len(packed[m][i][1])
                        data, good, mask = unframe_tensor(frame, ok[i, :n], size, 32)
                        dense.append(rebuild_tensor(data, good, mask, SHAPE, i8, means))
                    record(
                        correct(dense),
                        m,
                        snr_db=snr,
                        seed=seed,
                        mcs=link.mcs,
                        blocks_per_image=n,
                        blocks_lost=int((~ok[:, :n]).sum()),
                        tensors_intact=int(ok[:, :n].all(axis=1).sum()),
                        slots_used=int(used[:, :n].sum()),
                    )

    plain = {k: public(v) for k, v in vars(args).items()}
    weights = "random (pipeline test only, accuracy is meaningless)"
    if args.checkpoint:
        weights = "sha256 " + hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    write_json(
        args.out,
        {
            "args": plain,
            "info": run_info(device.type),
            "weights": weights,
            "images": "synthetic" if args.synthetic else "CIFAR-10 test",
            "records": records,
        },
    )
    np.savez_compressed(args.out.with_suffix(".npz"), **per_image)


if __name__ == "__main__":
    main()
