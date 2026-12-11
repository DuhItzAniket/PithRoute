<div align="center">

# PithRoute

**Semantic-Aware 6G User Plane Function (UPF) & Channel-Adaptive Edge Routing Engine in Rust**

[![CI](https://github.com/DuhItzAniket/PithRoute/actions/workflows/ci.yml/badge.svg)](https://github.com/DuhItzAniket/PithRoute/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-2021-orange?logo=rust)](https://www.rust-lang.org/)
[![NVIDIA Sionna](https://img.shields.io/badge/NVIDIA-Sionna%206G-76B900?logo=nvidia)](https://github.com/NVlabs/sionna)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Ua5bkhKByKk3DpkuwbJKhR1saPa0EVie)

*Dynamically pruning split-AI latent feature tensors in `< 20 µs` based on real-time 6G wireless CSI/SNR simulated in NVIDIA Sionna.*

</div>

---

## Overview

In 6G **split-computing** and **AI-RAN** deployments, edge devices offload intermediate neural network feature tensors (e.g., `[1, 256, 8, 8]` FP16/FP32) to edge inference servers over volatile fading wireless links. Classical bit-exact IP forwarding + HARQ/ARQ triggers multi-millisecond retransmission stalls and missed real-time deadlines during deep fades, while static compression wastes accuracy at high SNR.

**PithRoute** introduces a memory-safe, zero-copy Rust 6G User Plane Function (**GistUPF**) paired with a channel-adaptive semantic pruning engine (**PareUPF**):

- **Zero-Copy Wire Parsing:** 48-byte network-endian `SemanticPduHeader` cast directly from incoming `bytes::Bytes` buffers via `zerocopy` with zero heap copies.
- **Lock-Free Lazy Session Plane:** Sharded `DashMap` + atomic telemetry counters eliminate legacy 10–50 ms 5G/6G PFCP control-plane setup stalls.
- **Sub-20 µs Semantic Pruning (`PareUPF`):** Modular `PruningPolicy` trait (`MagnitudePruner`, `SnrAdaptivePruner`, `SensitivityPruner`) scores and packs `[1, 256, 8, 8]` FP32/FP16 tensors in **9–17 µs** with zero-fill egress reconstruction in **1.4 µs**.
- **Zero-GIL Shared-Memory CSI & NVIDIA Sionna Bridge:** Supports deterministic Rust-native fading traces (`AWGN`, `Rayleigh`, `3GPP TDL-C`), zero-copy `mmap` shared-memory CSI (`ShmChannelOracle`), and embedded `PyO3` bindings to **NVIDIA Sionna** (+ 5G NR LDPC).

---

## System Architecture

```mermaid
flowchart LR
    UE["Edge UE<br/>Split AI Encoder<br/>[1, 256, 8, 8]"] -->|"Semantic PDU<br/>(UDP + 48B zerocopy hdr)"| GIST

    subgraph UPF["PithRoute 6G User Plane (Rust, Zero-Copy)"]
        GIST["GistUPF<br/>Lock-Free DashMap<br/>Lazy Session Router"]
        PARE["PareUPF<br/>PruningPolicy Engine<br/>(Magnitude / SNR / Sensitivity)"]
        GIST <-->|"TensorView + ChannelContext"| PARE
    end

    subgraph PHY["Wireless CSI & Channel Simulation"]
        SIONNA["NVIDIA Sionna<br/>3GPP TDL-C / CDL-C<br/>+ 5G NR LDPC"]
        ORACLE["ChannelOracle<br/>ShmChannelOracle (mmap)<br/>or PyO3SionnaOracle"]
        SIONNA -->|"Live SNR / TBS<br/>(Zero-GIL SHM / PyO3)"| ORACLE
    end

    ORACLE -->|"Instantaneous CSI"| GIST
    GIST -->|"Pruned Sparse Tensor<br/>+ Compact Bitmask"| CH(("6G Wireless<br/>Fading Link"))
    CH --> EGRESS["Egress Edge<br/>Zero-Fill Reconstructor<br/>(1.4 µs)"]
    EGRESS --> DEC["Split AI Decoder<br/>Downstream Inference"]
```

### Wire Format (`pith-protocol`)

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                     Magic ("PITH", 4B)                        |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|  Version (1B) |   Flags (1B)  |   DType (1B)  | PruneMode(1B) |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      Session ID (8B, BE)                      |
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       Seq Num (4B, BE)                        |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       Task ID (4B, BE)                        |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|     N (2B)    |     C (2B)    |     H (2B)    |     W (2B)    |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                     Deadline_us (4B, BE)                      |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|    PruningRatio_bps (2B)      |      SNR_centidB (2B, i16)    |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|        MaskLen (2B)           |         Reserved (2B)         |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      PayloadLen (4B, BE)                      |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|              importance_mask (MaskLen bytes)                  |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|          sparse_retained_payload (PayloadLen bytes)           |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

---

## Repository Layout

```text
├── crates/
│   ├── pith-protocol/       # Zero-copy SemanticPduHeader (48B), BitmaskView/Mut, TelemetryRecord
│   ├── pare-upf/            # PruningPolicy trait, Magnitude / SNR-Adaptive / Sensitivity pruners + Criterion benches
│   ├── gist-upf/            # Async UDP Semantic UPF (tokio + DashMap + Mock/SHM/PyO3 ChannelOracle)
│   └── pith-eval/           # 5-policy ablation harness & hdrhistogram multi-session stress benchmark
├── sionna_bridge/           # Python NVIDIA Sionna channel simulator (AWGN/Rayleigh/TDL + LDPC) & ShmCsiPublisher
├── scripts/
│   └── generate_ieee_figures.py  # Publication-ready vector SVG generator from pith-eval CSVs
├── notebooks/
│   └── 01_pithroute_sionna_eval.ipynb  # Google Colab+ GPU + Google Drive sync notebook
├── docs/figures/            # Generated vector IEEE evaluation figures
└── .github/workflows/ci.yml # Automated Rust (clippy/test) & Python (pytest) CI
```

---

## Key Experimental Results

### 1. `PareUPF` Sub-50 µs Pruning Microbenchmarks (`[1, 256, 8, 8]`)

Measured via Criterion (`cargo bench -p pare-upf --bench pruning_bench`, release profile):

| Operation | Tensor Format | Median Latency | Throughput |
| :--- | :---: | :---: | :---: |
| `magnitude_fp32_prune_and_pack` | `[1, 256, 8, 8]` FP32 (64 KiB) | **9.35 µs** | 6.53 GiB/s |
| `snr_adaptive_fp32_prune_and_pack` | `[1, 256, 8, 8]` FP32 (64 KiB) | **9.03 µs** | 6.76 GiB/s |
| `snr_adaptive_fp16_prune_and_pack` | `[1, 256, 8, 8]` FP16 (32 KiB) | **17.12 µs** | 1.78 GiB/s |
| `egress_reconstruct_fp16` | `[1, 256, 8, 8]` FP16 (32 KiB) | **1.40 µs** | 21.80 GiB/s |

### 2. `GistUPF` Multi-Session Tail-Latency Scaling (`hdrhistogram`)

Lock-free scaling from 1 to 100 concurrent 6G Semantic PDU sessions (`[1, 256, 8, 8]` FP16, 3GPP TDL-C @ 6 dB):

| Concurrent Sessions | P50 (µs) | P95 (µs) | P99 (µs) | P99.9 (µs) | Throughput | Avg BW Saved |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 18.51 | 29.12 | 82.24 | 206.46 | 44,740 PDUs/s (11.75 Gbps) | 56.03% |
| **10** | 18.59 | 23.82 | 56.86 | 110.97 | 46,894 PDUs/s (12.31 Gbps) | 56.36% |
| **100** | **18.51** | **25.02** | **68.42** | **118.33** | **46,461 PDUs/s (12.20 Gbps)** | **56.30%** |

### 3. 5-Policy Ablation Over 3GPP TDL-C Fading (`--num-pdus 300 --seed 42`)

<p align="center">
  <img src="docs/figures/fig1_accuracy_vs_snr.svg" width="49%" alt="Task Accuracy vs SNR" />
  <img src="docs/figures/fig2_p99_latency_vs_snr.svg" width="49%" alt="P99 Forwarding Latency vs SNR" />
</p>
<p align="center">
  <img src="docs/figures/fig3_bandwidth_saved_vs_snr.svg" width="49%" alt="Bandwidth Saved vs SNR" />
  <img src="docs/figures/fig4_tail_latency_scaling.svg" width="49%" alt="GistUPF Tail-Latency Scaling" />
</p>

---

## Quickstart

### Prerequisites
- Rust toolchain (`1.80+`, `cargo`, `clippy`)
- Python `3.10+` (`pytest`, and optionally `sionna` + `tensorflow` for GPU runs)

### Build, Test & Lint
```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
PYTHONPATH=sionna_bridge pytest -v sionna_bridge/tests
```

### Run Criterion Pruning Benchmarks
```bash
cargo bench -p pare-upf --bench pruning_bench
```

### Run 5-Policy Ablation & Generate IEEE Figures
```bash
cargo run --release -p pith-eval -- \
  --num-pdus 300 \
  --channel tdl-c \
  --seed 42 \
  --output-csv pith_eval_ablation.csv \
  --stress-csv gist_upf_stress.csv

python3 scripts/generate_ieee_figures.py \
  --ablation-csv pith_eval_ablation.csv \
  --stress-csv gist_upf_stress.csv \
  --out-dir docs/figures
```

### Run `GistUPF` Semantic Router Daemon
```bash
cargo run --release -p gist-upf -- \
  --bind 127.0.0.1:9000 \
  --egress 127.0.0.1:9001 \
  --snr-db 6.0 \
  --policy snr-adaptive
```

### Embedded `PyO3` + NVIDIA Sionna (Colab+ GPU / RTX Host)
```bash
pip install -e "sionna_bridge[sionna,dev]"
PYO3_PYTHON=$(which python3) cargo build --release -p gist-upf --features sionna-pyo3
```

---

## Companion AI-RAN Stack
- **L1 / PHY Neural Receiver Runtime:** [`DuhItzAniket/BorrowPHY`](https://github.com/DuhItzAniket/BorrowPHY) — Memory-safe, zero-copy Rust + TensorRT runtime for Sionna-trained 5G/6G PUSCH neural receivers.
- **L3 / Semantic UPF (This Repo):** `DuhItzAniket/PithRoute` — Channel-adaptive semantic pruning and edge routing engine.

---

## Citation

If you use **PithRoute** in academic work, please cite:

```bibtex
@misc{pithroute2026,
  title  = {PithRoute: A Memory-Safe, Zero-Copy Semantic 6G User Plane Function for Channel-Adaptive Split AI Inference},
  author = {Aniket Kumar and PithRoute Contributors},
  year   = {2026},
  url    = {https://github.com/DuhItzAniket/PithRoute}
}
```
