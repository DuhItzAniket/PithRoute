"""ResNet-18 for CIFAR-10, split after `layer3` into a phone part and a server part.

The tensor sent over the radio has shape `[B, 256, 8, 8]`. Parameter names are unchanged
since v1.0, so checkpoints trained with the v2.0.1 notebook still load.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class SplitResNet18Encoder(nn.Module):
    """Phone side: CIFAR-10 `[B, 3, 32, 32]` -> latent `[B, 256, 8, 8]`."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(64, 64, stride=1)    # [B, 64, 32, 32]
        self.layer2 = self._make_layer(64, 128, stride=2)   # [B, 128, 16, 16]
        self.layer3 = self._make_layer(128, 256, stride=2)  # [B, 256, 8, 8]

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, stride: int) -> nn.Sequential:
        return nn.Sequential(
            BasicBlock(in_ch, out_ch, stride=stride),
            BasicBlock(out_ch, out_ch, stride=1),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        return self.layer3(x)


class SplitResNet18Decoder(nn.Module):
    """Server side: latent `[B, 256, 8, 8]` -> 10-class logits."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.layer4 = nn.Sequential(
            BasicBlock(256, 512, stride=2),  # [B, 512, 4, 4]
            BasicBlock(512, 512, stride=1),
        )
        self.head = nn.Linear(512, num_classes)

    def forward(self, z: "torch.Tensor") -> "torch.Tensor":
        x = self.layer4(z)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.head(x)


class SplitResNet18(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.encoder = SplitResNet18Encoder()
        self.decoder = SplitResNet18Decoder(num_classes=num_classes)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return self.decoder(self.encoder(x))


def compute_taylor_channel_sensitivity(
    model: SplitResNet18,
    dataloader,
    device: "torch.device",
    max_batches: int = 20,
) -> List[float]:
    """Compute first-order Taylor expansion importance per latent channel:
    `I_c = E[ | sum_{h,w} (z_{c,h,w} * dL/dz_{c,h,w}) | ]`.
    """
    model.eval()
    accum = torch.zeros(256, dtype=torch.float64, device=device)
    count = 0

    for b_idx, (images, labels) in enumerate(dataloader):
        if b_idx >= max_batches:
            break
        images = images.to(device)
        labels = labels.to(device)

        model.zero_grad(set_to_none=True)
        z = model.encoder(images)
        z.retain_grad()
        logits = model.decoder(z)
        loss = F.cross_entropy(logits, labels)
        loss.backward()

        assert z.grad is not None
        # Taylor score per sample & channel: |sum_{h,w} z * grad|
        scores = (z.detach() * z.grad.detach()).sum(dim=(2, 3)).abs().mean(dim=0).double()
        accum += scores
        count += 1

    if count == 0:
        return [1.0] * 256
    mean_scores = (accum / count).detach().cpu().numpy()
    mean_val = float(mean_scores.mean()) + 1e-12
    return [float(s / mean_val) for s in mean_scores]
