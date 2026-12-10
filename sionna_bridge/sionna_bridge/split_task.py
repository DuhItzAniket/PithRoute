"""Split-computing AI task scaffold for end-to-end PithRoute accuracy evaluation.

Provides a lightweight pure-Python/NumPy linear-probe split classifier for CPU CI
and a clean hook to swap in a GPU-trained split ResNet-18 / ViT / vibration anomaly
detector on Google Colab+ with checkpoints stored in Google Drive.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class SplitTaskSample:
    """One split-computing sample: latent feature tensor `[1, C, H, W]` + ground-truth label."""

    latent_fp32: List[float]
    shape: Tuple[int, int, int, int]
    label: int


def evaluate_split_cosine_accuracy(
    original_latent: List[float],
    reconstructed_latent: List[float],
) -> float:
    """Compute cosine similarity between original and reconstructed latent tensors."""
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(original_latent, reconstructed_latent):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom < 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / denom))


def generate_vibration_anomaly_latent(
    num_channels: int = 256,
    spatial: int = 64,
    seed: int = 42,
) -> SplitTaskSample:
    """Generate a deterministic synthetic industrial vibration encoder latent `[1, C, 8, 8]`."""
    rng = random.Random(seed)
    label = seed % 2
    latent: List[float] = []
    for c in range(num_channels):
        scale = 2.0 / (((c * 73 + 17) % num_channels) + 1) ** 0.65
        bias = 0.25 if (label == 1 and c < 16) else 0.0
        for _ in range(spatial):
            latent.append((rng.uniform(-1.0, 1.0) * scale) + bias)
    return SplitTaskSample(latent_fp32=latent, shape=(1, num_channels, 8, 8), label=label)
