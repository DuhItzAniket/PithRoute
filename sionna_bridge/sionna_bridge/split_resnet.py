"""Real Split ResNet-18 (CIFAR-10) encoder/decoder split at `[B, 256, 8, 8]`
for end-to-end PithRoute (`pare_py` Rust pruning + live NVIDIA Sionna + 5G LDPC) evaluation.

Matches the exact `[1, 256, 8, 8]` FP16/FP32 edge feature tensor shape benchmarked
in `pare-upf` and `gist-upf`.
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .channel_sim import get_channel_snr, simulate_transmission

try:
    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False

try:
    import pare_py  # type: ignore

    HAS_PARE_PY = True
except ImportError:  # pragma: no cover
    pare_py = None  # type: ignore
    HAS_PARE_PY = False


def shannon_slot_capacity(snr_db: float, ref_slot_bytes: int = 32_768) -> int:
    """Shannon-scaled 6G slot transport-block capacity in bytes (matches Rust `shannon_slot_capacity`)."""
    snr_lin = 10.0 ** (snr_db / 10.0)
    ref_se = math.log2(1.0 + 10.0)
    cur_se = math.log2(1.0 + snr_lin)
    return max(256, int(ref_slot_bytes * (cur_se / ref_se)))


if HAS_TORCH:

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
        """Edge UE encoder: CIFAR-10 `[B, 3, 32, 32]` -> latent `[B, 256, 8, 8]`."""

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
        """Egress edge server decoder: latent `[B, 256, 8, 8]` -> 10-class logits."""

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
        dataloader: object,
        device: "torch.device",
        max_batches: int = 20,
    ) -> List[float]:
        """Compute first-order Taylor expansion importance per latent channel:
        `I_c = E[ | sum_{h,w} (z_{c,h,w} * dL/dz_{c,h,w}) | ]`.
        """
        model.eval()
        accum = torch.zeros(256, dtype=torch.float64, device=device)
        count = 0

        for b_idx, (images, labels) in enumerate(dataloader):  # type: ignore[arg-type]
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

    def _prune_and_reconstruct_rust_or_torch(
        z_single_fp16: "torch.Tensor",
        policy: str,
        snr_db: float,
        slot_cap_bytes: int,
        sensitivity_weights: Optional[List[float]],
        use_sionna_channel: bool,
        channel_model: str,
        seed: int,
        use_ldpc: bool,
    ) -> Tuple["torch.Tensor", int, float, float]:
        """Route one `[1, 256, 8, 8]` FP16 tensor through Rust `pare_py` + Sionna PHY + reconstruct."""
        raw_np = z_single_fp16.detach().cpu().contiguous().numpy().astype(np.float16)
        raw_bytes = raw_np.tobytes()
        shape = [1, 256, 8, 8]

        if policy == "classical_ip_arq":
            tx_bytes = raw_bytes
            proc_us = 0.2
            rx_bytes, ber, _ = (
                simulate_transmission(
                    tx_bytes, snr_db=snr_db, channel_model=channel_model, seed=seed, use_ldpc=use_ldpc
                )
                if use_sionna_channel
                else (tx_bytes, 0.0, snr_db)
            )
            arr = np.frombuffer(rx_bytes, dtype=np.float16).copy().reshape(shape)
            # Sanitize NaN/Inf induced by bit flips in FP16 exponent bits (realistic clamping)
            arr = np.nan_to_num(arr, nan=0.0, posinf=6.0, neginf=-6.0)
            return torch.from_numpy(arr), len(tx_bytes), proc_us, ber

        if HAS_PARE_PY:
            rust_policy = {
                "static_compression_50pct": "magnitude",
                "pithroute_magnitude_adaptive": "snr-adaptive",
                "pithroute_sensitivity_adaptive": "sensitivity",
                "pithroute_joint_pareto": "joint-pareto",
            }[policy]
            budget = None if policy == "static_compression_50pct" else slot_cap_bytes
            weights = (
                sensitivity_weights
                if policy in ("pithroute_sensitivity_adaptive", "pithroute_joint_pareto")
                else None
            )
            mask_b, packed_b, _, _, prune_us = pare_py.pare_prune_and_pack(
                raw_bytes,
                shape,
                dtype="f16",
                policy=rust_policy,
                snr_db=float(snr_db),
                fixed_ratio=0.5,
                target_budget_bytes=budget,
                accuracy_floor=0.85,
                sensitivity_weights=weights,
            )
            rx_packed, ber, _ = (
                simulate_transmission(
                    packed_b, snr_db=snr_db, channel_model=channel_model, seed=seed, use_ldpc=use_ldpc
                )
                if use_sionna_channel
                else (packed_b, 0.0, snr_db)
            )
            dense_b, recon_us = pare_py.pare_reconstruct(rx_packed, mask_b, shape, dtype="f16")
            arr = np.frombuffer(dense_b, dtype=np.float16).copy().reshape(shape)
            arr = np.nan_to_num(arr, nan=0.0, posinf=6.0, neginf=-6.0)
            return torch.from_numpy(arr), len(packed_b) + len(mask_b), prune_us + recon_us, ber

        # Pure-PyTorch fallback if pare_py extension is not built yet
        t0 = time.perf_counter()
        z_f32 = z_single_fp16.float()
        l2 = (z_f32 ** 2).sum(dim=(0, 2, 3))
        if policy == "static_compression_50pct":
            p = 0.5
            scores = l2
        else:
            mid = 8.0
            sig = 1.0 / (1.0 + math.exp(0.30 * (snr_db - mid)))
            p = min(0.05 + 0.80 * sig, 1.0 - 0.5 * (0.85**2))
            if slot_cap_bytes < len(raw_bytes):
                p = max(p, min(0.98, 1.0 - slot_cap_bytes / len(raw_bytes)))
            if policy == "pithroute_sensitivity_adaptive" and sensitivity_weights is not None:
                scores = torch.tensor(sensitivity_weights, device=l2.device)
            elif policy == "pithroute_joint_pareto" and sensitivity_weights is not None:
                scores = l2 * torch.tensor(sensitivity_weights, device=l2.device)
            else:
                scores = l2
        k = max(1, min(256, round((1.0 - p) * 256)))
        topk_idx = torch.topk(scores, k).indices
        pruned = torch.zeros_like(z_single_fp16)
        pruned[:, topk_idx, :, :] = z_single_fp16[:, topk_idx, :, :]
        proc_us = (time.perf_counter() - t0) * 1e6
        return pruned.cpu(), k * 64 * 2 + 32, proc_us, 0.0

    def evaluate_resnet18_over_sionna(
        model: SplitResNet18,
        test_samples: Sequence[Tuple["torch.Tensor", int]],
        sensitivity_weights: List[float],
        device: "torch.device",
        snr_points: Sequence[float] = (-2.0, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0),
        channel_model: str = "tdl-c",
        seed: int = 42,
        use_sionna_channel: bool = True,
        use_ldpc: bool = True,
        output_csv: Optional[Path] = None,
    ) -> List[Dict[str, object]]:
        """Run full 5-policy Split ResNet-18 Top-1 Accuracy vs. SNR sweep over live NVIDIA Sionna."""
        model.eval()
        modes = [
            "classical_ip_arq",
            "static_compression_50pct",
            "pithroute_magnitude_adaptive",
            "pithroute_sensitivity_adaptive",
            "pithroute_joint_pareto",
        ]
        deadline_us = 2_000.0
        arq_rtt_us = 1_200.0
        full_bytes = 256 * 64 * 2  # 32,768 bytes (FP16 [1, 256, 8, 8])

        # Precompute encoder latents once on GPU for exact comparability across all 5 modes
        latents: List[Tuple["torch.Tensor", int]] = []
        with torch.no_grad():
            for img, lbl in test_samples:
                z = model.encoder(img.unsqueeze(0).to(device)).half()
                latents.append((z, int(lbl)))

        rows: List[Dict[str, object]] = []
        for snr_db in snr_points:
            for mode in modes:
                correct = 0
                bw_saved_sum = 0.0
                retx_sum = 0.0
                ber_sum = 0.0
                latencies: List[float] = []

                with torch.no_grad():
                    for seq, (z_fp16, label) in enumerate(latents):
                        inst_snr = get_channel_snr(1, seq, snr_db, channel_model=channel_model, seed=seed)
                        slot_cap = shannon_slot_capacity(inst_snr, ref_slot_bytes=full_bytes)

                        # `inst_snr` already incorporates 3GPP TDL-C/Rayleigh fading; pass AWGN at `inst_snr`
                        # to Sionna 5G NR LDPC to avoid double-fading.
                        z_recon_fp16, tx_bytes, proc_us, ber = _prune_and_reconstruct_rust_or_torch(
                            z_fp16,
                            policy=mode,
                            snr_db=inst_snr,
                            slot_cap_bytes=slot_cap,
                            sensitivity_weights=sensitivity_weights,
                            use_sionna_channel=use_sionna_channel,
                            channel_model="awgn",
                            seed=seed + seq,
                            use_ldpc=use_ldpc,
                        )

                        needed_slots = math.ceil(tx_bytes / slot_cap)
                        retx = max(0, needed_slots - 1)
                        total_us = proc_us + retx * arq_rtt_us
                        missed = total_us > deadline_us

                        latencies.append(total_us)
                        retx_sum += retx
                        ber_sum += ber
                        bw_saved_sum += max(0.0, (1.0 - tx_bytes / full_bytes) * 100.0)

                        if not missed:
                            logits = model.decoder(z_recon_fp16.float().to(device))
                            pred = int(logits.argmax(dim=1).item())
                            if pred == label:
                                correct += 1

                latencies.sort()
                n = max(1, len(latencies))
                p50 = latencies[int(0.50 * (n - 1))]
                p99 = latencies[int(0.99 * (n - 1))]
                row = {
                    "snr_db": f"{snr_db:.1f}",
                    "channel": channel_model,
                    "mode": mode,
                    "task_accuracy": f"{correct / n:.4f}",
                    "bandwidth_saved_pct": f"{bw_saved_sum / n:.2f}",
                    "p50_latency_us": f"{p50:.2f}",
                    "p99_latency_us": f"{p99:.2f}",
                    "avg_retransmissions": f"{retx_sum / n:.3f}",
                    "avg_ber": f"{ber_sum / n:.6f}",
                }
                rows.append(row)

        if output_csv is not None:
            output_csv.parent.mkdir(parents=True, exist_ok=True)
            with open(output_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

        return rows
