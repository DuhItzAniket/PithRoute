"""Train the split ResNet-18 on CIFAR-10 with the v2.0.1 recipe (15 epochs, SGD, cosine).

The last epoch is saved, never the best one on the test set. The log records the accuracy on
all 10,000 test images after each epoch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

from link_common import run_info, write_json

from sionna_bridge.split_resnet import SplitResNet18


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="checkpoint path (.pt)")
    ap.add_argument("--data", default="data/cifar10")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalize = [T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]
    augment = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()]
    cifar = torchvision.datasets.CIFAR10
    train = cifar(args.data, train=True, download=True, transform=T.Compose(augment + normalize))
    test = cifar(args.data, train=False, download=True, transform=T.Compose(normalize))
    train_loader = DataLoader(train, batch_size=128, shuffle=True, num_workers=args.workers)
    test_loader = DataLoader(test, batch_size=256, num_workers=args.workers)

    model = SplitResNet18().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    log = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x.to(device)), y.to(device)).backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            hits = sum(int((model(x.to(device)).argmax(1).cpu() == y).sum()) for x, y in test_loader)
        log.append({"epoch": epoch, "correct": hits, "images": len(test)})
        print(log[-1], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    plain = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(
        args.out.with_suffix(".json"),
        {"args": plain, "info": run_info(device.type), "records": log},
    )


if __name__ == "__main__":
    main()
