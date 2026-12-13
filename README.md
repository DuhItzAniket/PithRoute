<div align="center">

# PithRoute

**Semantic-Aware 6G User Plane Function (UPF) & Channel-Adaptive Edge Routing Engine in Rust**

[![CI](https://github.com/DuhItzAniket/PithRoute/actions/workflows/ci.yml/badge.svg)](https://github.com/DuhItzAniket/PithRoute/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-2021-orange?logo=rust)](https://www.rust-lang.org/)
[![NVIDIA Sionna](https://img.shields.io/badge/NVIDIA-Sionna%206G-76B900?logo=nvidia)](https://github.com/NVlabs/sionna)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Colab 01: Sionna Bridge](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Ua5bkhKByKk3DpkuwbJKhR1saPa0EVie)
[![Colab 02: Split ResNet-18](https://img.shields.io/badge/Colab-Split%20ResNet--18%20%2B%20Sionna-F9AB00?logo=googlecolab)](https://colab.research.google.com/drive/1G9FM8x5jqeCgG4w257YxO5i6S4kdKH1Y)

*Dynamically pruning split-AI latent feature tensors in `< 20 µs` based on real-time 6G wireless CSI/SNR simulated in NVIDIA Sionna.*

</div>

---

## Overview

In 6G **split-computing** and **AI-RAN** deployments, edge devices offload intermediate neural network feature tensors (e.g., `[1, 256, 8, 8]` FP16/FP32) to edge inference servers over volatile fading wireless links. Classical bit-exact IP forwarding + HARQ/ARQ triggers multi-millisecond retransmission stalls and missed real-time deadlines during deep fades, while static compression wastes accuracy at high SNR.

**PithRoute** introduces a memory-safe, zero-copy Rust 6G User Plane Function (**GistUPF**) paired with a channel-adaptive semantic pruning engine (**PareUPF**):

- **Zero-Copy Wire Parsing:** 48-byte network-endian `SemanticPduHeader` cast directly from incoming `bytes::Bytes` buffers via `zerocopy` with zero heap copies.
- **Lock-Free UDP & QUIC RFC 9221 Session Plane:** Sharded `DashMap` + atomic telemetry counters eliminate legacy 10–50 ms 5G/6G PFCP control-plane setup stalls, supporting both raw UDP and encrypted **QUIC Unreliable Datagrams (`quinn`, RFC 9221)** with zero head-of-line blocking.
- **Sub-20 µs Semantic Pruning (`PareUPF` + `pare-py`):** Modular `PruningPolicy` trait (`MagnitudePruner`, `SnrAdaptivePruner`, `SensitivityPruner`) scores and packs `[1, 256, 8, 8]` FP32/FP16 tensors in **9–17 µs** with zero-fill egress reconstruction in **1.4 µs**, exposed natively to PyTorch via `crates/pare-py` (`PyO3`/`maturin`).
- **Zero-GIL Shared-Memory CSI & NVIDIA Sionna Bridge:** Supports deterministic Rust-native fading traces (`AWGN`, `Rayleigh`, `3GPP TDL-C`), zero-copy `mmap` shared-memory CSI (`ShmChannelOracle`), and PyTorch-backed **NVIDIA Sionna 2.x (`sionna.phy`) + 5G NR LDPC** with real **Split ResNet-18 (CIFAR-10)** evaluation.

---

## System Architecture

```mermaid
flowchart LR
    UE["Edge UE<br/>Split ResNet-18 Encoder<br/>[1, 256, 8, 8]"] -->|"Semantic PDU<br/>(UDP / QUIC RFC 9221)"| GIST

    subgraph UPF["PithRoute 6G User Plane (Rust, Zero-Copy)"]
        GIST["GistUPF<br/>Lock-Free DashMap<br/>UDP + QUIC RFC 9221"]
        PARE["PareUPF / pare-py<br/>PruningPolicy Engine<br/>(Magnitude / SNR / Taylor)"]
        GIST <-->|"TensorView + ChannelContext"| PARE
    end

    subgraph PHY["Wireless CSI & Channel Simulation"]
        SIONNA["NVIDIA Sionna 2.x<br/>3GPP TDL-C / CDL-C<br/>+ 5G NR LDPC"]
        ORACLE["ChannelOracle<br/>ShmChannelOracle (mmap)<br/>or PyO3SionnaOracle"]
        SIONNA -->|"Live SNR / TBS<br/>(Zero-GIL SHM / PyO3)"| ORACLE
    end

    ORACLE -->|"Instantaneous CSI"| GIST
    GIST -->|"Pruned Sparse Tensor<br/>+ Compact Bitmask"| CH(("6G Wireless<br/>Fading Link"))
    CH --> EGRESS["Egress Edge<br/>Zero-Fill Reconstructor<br/>(1.4 µs)"]
    EGRESS --> DEC["Split ResNet-18 Decoder<br/>Top-1 Classification"]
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
│   ├── pare-py/             # Native PyO3/maturin Python extension calling Rust PareUPF directly from PyTorch
│   ├── gist-upf/            # Async UDP + QUIC RFC 9221 Semantic UPF (tokio + quinn + DashMap + SHM/PyO3 Oracle)
│   └── pith-eval/           # 5-policy ablation harness & hdrhistogram multi-session stress benchmark
├── sionna_bridge/           # NVIDIA Sionna 2.x (+ 5G LDPC), ShmCsiPublisher, & Split ResNet-18 CIFAR-10 pipeline
├── notebooks/
│   ├── 01_pithroute_sionna_eval.ipynb       # Colab+ GPU: Sionna bridge + Rust pith-eval + PyO3 verification
│   └── 02_split_resnet18_sionna_eval.ipynb  # Colab+ GPU: Split ResNet-18 + pare_py + live Sionna 5G LDPC sweep
├── paper/
│   ├── main.tex             # IEEEtran two-column manuscript draft
│   └── references.bib       # BibTeX citations (Sionna, RFC 9221, Semantic Comms)
├── scripts/
│   └── generate_ieee_figures.py  # Publication-ready vector SVG generator from evaluation CSVs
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

Lock-free scaling from 1 to 100 concurrent 6G Semantic PDU sessions (`[1, 256, 8, 8]` FP16, 3GPP TDL-C @ 6 dB, measured on Colab+):

| Concurrent Sessions | P50 (µs) | P95 (µs) | P99 (µs) | P99.9 (µs) | Throughput | Avg BW Saved |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 28.13 | 35.94 | 44.70 | 75.39 | 32,574 PDUs/s (8.55 Gbps) | 56.03% |
| **10** | 28.62 | 41.73 | 72.89 | 253.31 | 30,989 PDUs/s (8.14 Gbps) | 56.36% |
| **100** | **27.25** | **33.44** | **45.12** | **67.78** | **33,867 PDUs/s (8.89 Gbps)** | **56.30%** |

*(On local x86_64 Xeon hardware, `GistUPF` sustains **46,461 PDUs/s / 12.20 Gbps** at **18.51 µs P50** across 100 sessions.)*

### 3. Real Split ResNet-18 (CIFAR-10) over Live NVIDIA Sionna 2.x + 5G NR LDPC (A100 GPU)

Evaluated on 200 real CIFAR-10 test images split at `[1, 256, 8, 8]` FP16, pruned via native Rust **`pare_py`**, and transmitted bit-by-bit through **NVIDIA Sionna 2.x (`sionna.phy`) QPSK + Rate-1/2 5G NR LDPC** under 3GPP TDL-C fading (`--seed 42`, 2 ms inference deadline):

| SNR (dB) | 5G LDPC BER | Policy | Top-1 Acc (%) | BW Saved (%) | P50 (µs) | P99 (µs) | Avg Retx |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **-2.0** | 0.242 | `classical_ip_arq` | 0.00% | 0.00% | 6,000.2 | 24,000.2 | 6.070 |
| **-2.0** | 0.242 | `static_compression_50pct` | 12.00% | 49.90% | 2,433.5 | 12,029.8 | 2.810 |
| **-2.0** | 0.242 | **`pithroute_magnitude_adaptive`** | **37.50%** | **80.21%** | 1,229.4 | **1,247.0** | **0.770** |
| **3.0** | 0.050 | `classical_ip_arq` | 33.50% | 0.00% | 2,400.2 | 8,400.2 | 2.180 |
| **3.0** | 0.050 | `static_compression_50pct` | 66.50% | 49.90% | 1,231.7 | 3,630.9 | 0.810 |
| **3.0** | 0.050 | **`pithroute_magnitude_adaptive`** | **74.50%** | **65.56%** | **29.1** | **1,237.9** | **0.255** |
| **9.0** | 0.0014 | `classical_ip_arq` | 88.50% | 0.00% | 1,200.2 | 2,400.2 | 0.780 |
| **9.0** | 0.0014 | `static_compression_50pct` | 90.00% | 49.90% | 33.1 | 1,234.4 | 0.060 |
| **9.0** | 0.0014 | **`pithroute_magnitude_adaptive`** | **90.50%** | **42.28%** | **28.5** | **44.5** | **0.000** |
| **18.0** | 0.0000 | `classical_ip_arq` | 93.50% | 0.00% | 0.2 | 0.2 | 0.005 |
| **18.0** | 0.0000 | `static_compression_50pct` | 90.50% | 49.90% | 27.1 | 46.1 | 0.000 |
| **18.0** | 0.0000 | **`pithroute_sensitivity_adaptive`** | **93.00%** | **10.74%** | **10.3** | **19.6** | **0.000** |

> **Key Ablation Findings:**
> - **Deep Fades (-2 dB to 3 dB):** Per-image dynamic L2 energy (`pithroute_magnitude_adaptive`) beats Classical IP+ARQ by **+41.0 pp** at 3 dB (**74.5% vs 33.5%**) and **+37.5 pp** at -2 dB while cutting P99 latency by **6.8×–19.2×** and saving **65.6%–80.2%** wireless bandwidth.
> - **Moderate SNR (9 dB):** PithRoute achieves **90.5% Top-1 accuracy** (beating both baselines) with **0.000 retransmissions** and **44.5 µs P99 latency** (**53.9× lower** than Classical IP+ARQ, **27.7× lower** than Static 50%).
> - **High SNR (18 dB):** Static 50% suffers a permanent **-3.0 pp** accuracy tax (90.5%), whereas `pithroute_sensitivity_adaptive` recovers **93.0% Top-1 accuracy** (within 0.5% of the bit-exact ceiling) in just **10.3 µs P50 / 19.6 µs P99** by skipping per-packet L2 scans.

<p align="center">
  <img src="docs/figures/fig1_accuracy_vs_snr.svg" width="49%" alt="Top-1 Accuracy vs SNR" />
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
