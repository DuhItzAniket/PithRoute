<p align="center">
  <img src="assets/pithroute_banner.svg" alt="PithRoute — Semantic-Aware 6G User Plane Function & Edge Routing Engine in Rust" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/DuhItzAniket/PithRoute/actions/workflows/ci.yml"><img src="https://github.com/DuhItzAniket/PithRoute/actions/workflows/ci.yml/badge.svg" alt="PithRoute CI"/></a>
  <a href="https://github.com/DuhItzAniket/PithRoute/releases/latest"><img src="https://img.shields.io/github/v/release/DuhItzAniket/PithRoute?color=76B900&label=Release" alt="Latest Release"/></a>
  <img src="https://img.shields.io/badge/Rust-2021-000000?logo=rust&logoColor=white" alt="Rust 2021"/>
  <img src="https://img.shields.io/badge/NVIDIA%206G-Sionna%202.x%20%C2%B7%20TR%2038.901%20OFDM-76B900?logo=nvidia&logoColor=white" alt="NVIDIA Sionna 2.x OFDM"/>
  <img src="https://img.shields.io/badge/3GPP-GTP--U%20%C2%B7%20PFCP%20%C2%B7%20QUIC%209221-F59E0B" alt="3GPP GTP-U & QUIC RFC 9221"/>
  <img src="https://img.shields.io/badge/RustSec-0%20Vulnerabilities-10B981" alt="0 Vulnerabilities"/>
  <img src="https://img.shields.io/badge/RT%20Hot--Path-0%20Heap%20Allocs-00D4FF" alt="0 Heap Allocations"/>
  <a href="https://github.com/DuhItzAniket/TESSERON"><img src="https://img.shields.io/badge/Ecosystem-TESSERON%206G%20Stack-A855F7" alt="TESSERON Ecosystem"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-334155" alt="Apache-2.0 License"/></a>
</p>

<p align="center">
  <a href="https://colab.research.google.com/drive/1Ua5bkhKByKk3DpkuwbJKhR1saPa0EVie"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open Colab 01: Sionna Bridge"/></a>
  <a href="https://colab.research.google.com/drive/1G9FM8x5jqeCgG4w257YxO5i6S4kdKH1Y"><img src="https://img.shields.io/badge/Colab%2B-02%20Split%20ResNet--18%20(A100)-F9AB00?logo=googlecolab&logoColor=white" alt="Open Colab 02: Split ResNet-18 A100"/></a>
  <a href="https://colab.research.google.com/drive/1KvCwf3HHPAGA5NGSf9ej1qcQs56XyEMn"><img src="https://img.shields.io/badge/Colab%2B-03%203GPP%20OFDM%20%2B%20DevTools%20Proof-76B900?logo=googlecolab&logoColor=white" alt="Open Colab 03: 3GPP OFDM + NVIDIA DevTools Proof"/></a>
</p>

---

## Overview

**PithRoute** is a memory-safe, zero-copy **3GPP-compliant 6G Semantic User Plane Function (`GistUPF`)** and **channel-adaptive latent tensor pruning & quantization engine (`PareUPF`)** written in Rust and integrated with **NVIDIA Sionna 2.x** (`sionna.phy`, 3GPP TR 38.901 TDL-C OFDM + TS 38.214 Adaptive MCS + Rate-1/2 5G NR LDPC).

In 6G **split-computing** and **AI-RAN** deployments, edge devices offload intermediate neural feature tensors (e.g., `[1, 256, 8, 8]` FP16/FP32) to edge inference servers across volatile fading wireless channels. Conventional bit-exact IP forwarding + HARQ/ARQ triggers multi-millisecond retransmission stalls and deadline collapses during deep fades, while static compression imposes a permanent accuracy tax at high SNR.

**PithRoute** closes this gap directly in the 6G user plane with industry-standard hardening:

- **3GPP Standards & Zero-Copy Framing ([`pith-protocol`](crates/pith-protocol), `#![forbid(unsafe_code)]`):** Zero-copy **3GPP TS 29.281 GTP-U** (TEID + TS 38.415 6-bit QFI), 48-byte network-endian `SemanticPduHeader`, **MTU-safe (`<= 1,280 B`) Semantic Tiling**, and **Rate-1/3 TMR-FEC Unequal Error Protection (UEP)** for bitmasks.
- **Zero-Alloc 3GPP PDR→FAR→QER UPF & QUIC RFC 9221 ([`gist-upf`](crates/gist-upf)):** Lock-free **3GPP TS 29.244 PDR → FAR → QER** table (`PfcpTable`), lazy `DashMap` sessions, concurrent multi-session TLS 1.3 **QUIC RFC 9221** unreliable datagrams, Prometheus metrics export, and a formal **`CountingAllocator` proof verifying `0` heap allocations** across 500 steady-state native + 3GPP GTP-U packets.
- **Principled Lagrangian R-D, INT8 Quantization & Mean-Shift Compensation ([`pare-upf`](crates/pare-upf) & [`pare-py`](crates/pare-py), `#![forbid(unsafe_code)]`):** Solves $\min_{p,q} D(p, q) + \lambda(\gamma_t, B_t) R(p, q)$ jointly over pruning ratio $p$ and symmetric per-channel **INT8 quantization** with **BatchNorm Mean-Shift Compensation** (`> 20×` lower reconstruction MSE than zero-fill).
- **Full 3GPP TR 38.901 OFDM PHY & Zero-Vulnerability Supply Chain ([`sionna_bridge`](sionna_bridge)):** Real Sionna 2.x `TR 38.901 TDL-C` multipath OFDM resource grid + LS pilot estimation + LMMSE equalization + **TS 38.214 AMC** (QPSK / 16-QAM / 64-QAM) + CRC HARQ + noisy-channel Bitmask TMR-FEC UEP. Audited with **`cargo audit` (0 RustSec CVEs across 231 dependencies)** and CWE-502 hardened (`weights_only=True`).

---

## Performance & Verification At a Glance

| Metric / Gate | PithRoute Result | Baseline / Guarantee |
| :--- | :---: | :---: |
| **`PareUPF` Prune + Pack (`[1, 256, 8, 8]` FP32 / FP16)** | **9.03 µs / 17.12 µs** | `< 50 µs` 6G slot budget |
| **Egress Zero-Fill Reconstruction (`[1, 256, 8, 8]` FP16)** | **1.40 µs (21.80 GiB/s)** | Hardware `POPCNT`/`TZCNT` |
| **Hot-Path Heap Allocation Gate (`zero_alloc_hotpath.rs`)** | **`0` Heap Allocs** | 500 native + 3GPP GTP-U PDUs |
| **Supply-Chain Security (`cargo audit` + CI)** | **`0` Vulnerabilities** | 231 Rust deps (`pyo3 0.29.3`) |
| **100-Session `GistUPF` Scaling (Colab+ / Xeon)** | **45.12 µs P99 (8.89–12.20 Gbps)** | Lock-free `DashMap` |
| **Split ResNet-18 Top-1 Acc @ 3 dB (Sionna 5G LDPC, TDL-C)** | **74.50% (+41.0 pp)** | 33.50% (Classical IP+ARQ) |
| **P99 Forwarding Latency @ 9 dB (Sionna 5G LDPC, TDL-C)** | **44.5 µs (53.9× lower)** | 2,400.2 µs (Classical IP+ARQ) |
| **High-SNR Recovery @ 18 dB (`SensitivityPruner`)** | **93.00% Top-1 @ 10.3 µs P50** | 90.50% cap (Static 50%) |

---

## System Architecture

<p align="center">
  <img src="assets/pithroute_architecture.svg" alt="PithRoute End-to-End Architecture and TESSERON Ecosystem" width="100%"/>
</p>

### Crate Breakdown & Data-Plane Responsibilities

| Crate / Package | Role | Key Mechanisms & Guarantees |
| :--- | :--- | :--- |
| [`crates/pith-protocol`](crates/pith-protocol) | 3GPP Wire, Tiling & UEP | `#![forbid(unsafe_code)]`, 3GPP TS 29.281 **GTP-U** (TEID + TS 38.415 QFI), 48 B `SemanticPduHeader`, `<= 1,280 B` **MTU Semantic Tiling**, Rate-1/3 **TMR-FEC** UEP bitmasks. |
| [`crates/pare-upf`](crates/pare-upf) | R-D Pruning & Quantization | `#![forbid(unsafe_code)]`, `PruningPolicy` trait (`MagnitudePruner`, `SnrAdaptivePruner`, `SensitivityPruner`, **`LagrangianRdPruner`**), per-channel **INT8 quantization**, **BatchNorm Mean-Shift Compensation**. |
| [`crates/pare-py`](crates/pare-py) | Native PyTorch Extension | Standalone `PyO3 0.29.3`/`maturin` wheel exposing `pare_prune_and_pack` (incl. `lagrangian-rd` & `quantize_int8`) and `pare_reconstruct` (incl. `channel_means`) directly to PyTorch. |
| [`crates/gist-upf`](crates/gist-upf) | Lock-Free 3GPP Semantic UPF | 3GPP TS 29.244 **PDR→FAR→QER** (`PfcpTable`), `0`-alloc `process_pdu_slice` hot path (`CountingAllocator` verified), UDP + concurrent **QUIC RFC 9221**, Prometheus exporter, `< 50 ns` `ShmChannelOracle`. |
| [`crates/pith-eval`](crates/pith-eval) | Industry Eval Harness | `#![forbid(unsafe_code)]`, seeded 6-baseline sweep (Classical ARQ, **INT8 PTQ**, Static 50%, Magnitude, Sensitivity, **Lagrangian R-D + INT8**) with **95% CIs** & `hdrhistogram` stress tests. |
| [`sionna_bridge`](sionna_bridge) | 3GPP OFDM PHY & Split-AI | Real Sionna 2.x **TR 38.901 TDL-C OFDM** + LS/LMMSE + **TS 38.214 AMC** + CRC HARQ + noisy Bitmask TMR-FEC UEP (`ofdm_phy.py`), `ShmCsiPublisher`, `SplitResNet18`, & NVIDIA DevTools proof capture. |

### Binary Wire Format (`SemanticPduHeader`, 48 Bytes, Network Byte Order)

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

### Zero-GIL Shared-Memory CSI Contract (`ShmCsiSlot`, 32 Bytes, Little-Endian)

```rust
#[repr(C)] // Python struct: "<QIffIQ" (32 bytes exact), indexed by session_id % num_slots
pub struct ShmCsiSlot {
    pub session_id: u64,          // 0..8
    pub seq_num: u32,             // 8..12
    pub snr_db: f32,              // 12..16  Instantaneous post-fading SNR (dB)
    pub fading_gain_db: f32,      // 16..20  Instantaneous fading gain (dB)
    pub slot_capacity_bytes: u32, // 20..24  0 => auto-compute via Shannon scaling
    pub generation: u64,          // 24..32  >0 marks slot valid/populated
}
```

> Deep technical specifications: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/INTERFACES_AND_PROTOCOLS.md`](docs/INTERFACES_AND_PROTOCOLS.md) · [`docs/BENCHMARKS_AND_RESULTS.md`](docs/BENCHMARKS_AND_RESULTS.md)

---

## Part of the TESSERON 6G AI-RAN Ecosystem

**PithRoute** is one of four standalone memory-safe Rust 6G systems prototypes that were unified and evolved into **[`TESSERON`](https://github.com/DuhItzAniket/TESSERON)**—a complete **sub-250 µs (`184.82 µs` P50) Spatial-to-Semantic 6G AI-RAN stack** closing the `Sense → Calibrate → Control → Decode → Route` loop inside a single $\mu=2$ (`250 µs`) millimeter-wave slot.

Within **TESSERON**, PithRoute's semantic pruning, bitmask codec, and QUIC RFC 9221 UPF architecture directly evolved into the **`Oktara` (`oktara-upf`)** engine (adding TBS-atomic pre-blockage pruning, per-task BatchNorm mean-shift compensation with `54.23×` lower deep-fade MSE, and Rate-1/3 TMR-FEC bitmasks).

| Repository | Layer / Standalone Focus | Role in Unified [`TESSERON`](https://github.com/DuhItzAniket/TESSERON) Stack |
| :--- | :--- | :--- |
| **[`DuhItzAniket/TESSERON`](https://github.com/DuhItzAniket/TESSERON)** | **Unified 6-Engine 6G AI-RAN Stack** (`184.82 µs` P50 loop, `0` RT heap allocs, `91.94%` NLoS ResNet-18 acc, `1.31%` 28 GHz NLoS BLER) | Integrates all 4 standalone prototypes plus `Zevrik` (64 B atomic seqlock + Aerial E3 SHM) and `Collima` (28 GHz Sionna RT digital twin & zero-drop RCU hot-swap). |
| **[`DuhItzAniket/PithRoute`](https://github.com/DuhItzAniket/PithRoute)** *(this repo)* | **L3 Semantic UPF & Pruning** (`GistUPF` + `PareUPF`, `< 20 µs` pruning, QUIC RFC 9221, `ShmChannelOracle`, Sionna 2.x 5G LDPC) | Evolved into **`Oktara` (`oktara-upf`)** — Class D Semantic UPF (`19.25 µs` P50, `#![forbid(unsafe_code)]`, `1,400 B` PMTU QUIC RFC 9221). |
| **[`DuhItzAniket/BorrowPHY`](https://github.com/DuhItzAniket/BorrowPHY)** | **L1 Neural PHY Runtime** (Memory-safe zero-copy Rust + TensorRT 10/11 FP16 DMA, typestate CUDA stream safety, `128 µs` $\mu=2$ real-time) | Evolved into **`Kymara` (`kymara-phy`)** — Class A Multi-Profile CUDA-Graph + TensorRT FP16 Neural Receiver (`164.46 µs` P50, `5/5` `compile_fail` DMA proofs). |
| **[`DuhItzAniket/GlintSDF`](https://github.com/DuhItzAniket/GlintSDF)** | **6G ISAC Sensing Data Function** (Lock-free zero-alloc 2D Range-Doppler DSP, live ONNX Runtime, 2D Gauss-Newton fusion & Sionna RT) | Evolved into **`Kovara` (`kovara-sdf`)** — Class C Wait-Free ISAC & 3D Fresnel Time-to-Blockage predictor (`0.28 µs` tap, `#![forbid(unsafe_code)]`). |
| **[`DuhItzAniket/Ferricage`](https://github.com/DuhItzAniket/Ferricage)** | **6G O-RAN DU AI dApp Sandbox** (Deterministic zero-alloc Rust + Wasmtime AOT sandbox for sub-millisecond RAN control) | Evolved into **`Apsidal` (`apsidal-du`)** — Class B Wasmtime 27 Cranelift AOT SIMD128 DU host (`0.85 µs` P50, `174 ns` fault-swap containment). |

---

## Verified Experimental Results

### 1. `PareUPF` Sub-50 µs Pruning Microbenchmarks (`[1, 256, 8, 8]`)

Measured via Criterion (`cargo bench -p pare-upf --bench pruning_bench`, release profile):

| Operation | Tensor Format | Median Latency | Throughput |
| :--- | :---: | :---: | :---: |
| `magnitude_fp32_prune_and_pack` | `[1, 256, 8, 8]` FP32 (64 KiB) | **9.35 µs** | 6.53 GiB/s |
| `snr_adaptive_fp32_prune_and_pack` | `[1, 256, 8, 8]` FP32 (64 KiB) | **9.03 µs** | **6.76 GiB/s** |
| `snr_adaptive_fp16_prune_and_pack` | `[1, 256, 8, 8]` FP16 (32 KiB) | **17.12 µs** | 1.78 GiB/s |
| `egress_reconstruct_fp16` | `[1, 256, 8, 8]` FP16 (32 KiB) | **1.40 µs** | **21.80 GiB/s** |

### 2. `GistUPF` Multi-Session Tail-Latency Scaling (`hdrhistogram`)

Lock-free scaling from 1 to 100 concurrent 6G Semantic PDU sessions (`[1, 256, 8, 8]` FP16, 3GPP TDL-C @ 6 dB, Colab+ runtime):

| Concurrent Sessions | P50 (µs) | P95 (µs) | P99 (µs) | P99.9 (µs) | Throughput | Avg BW Saved |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 28.13 | 35.94 | 44.70 | 75.39 | 32,574 PDUs/s (8.55 Gbps) | 56.03% |
| **10** | 28.62 | 41.73 | 72.89 | 253.31 | 30,989 PDUs/s (8.14 Gbps) | 56.36% |
| **100** | **27.25** | **33.44** | **45.12** | **67.78** | **33,867 PDUs/s (8.89 Gbps)** | **56.30%** |

*(On local x86_64 Xeon hardware, `GistUPF` sustains **46,461 PDUs/s / 12.20 Gbps** at **18.51 µs P50** across 100 sessions.)*

### 3. Split ResNet-18 (CIFAR-10) over Live NVIDIA Sionna 2.x + 5G NR LDPC (A100 GPU)

Evaluated on 200 real CIFAR-10 test images split at `[1, 256, 8, 8]` FP16, pruned via native Rust **`pare_py`**, and transmitted bit-by-bit through **NVIDIA Sionna 2.x (`sionna.phy`) QPSK + Rate-1/2 5G NR LDPC** under 3GPP TDL-C fading (`--seed 42`, 2 ms inference deadline; full 40-row dataset in [`docs/data/resnet18_sionna_ablation.csv`](docs/data/resnet18_sionna_ablation.csv)):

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

> **Key Regime-Dependent Ablation Findings:**
> - **Deep Fades (-2 dB to 3 dB):** Per-image dynamic L2 energy (`pithroute_magnitude_adaptive`) beats Classical IP+ARQ by **+41.0 pp** at 3 dB (**74.5% vs 33.5%**) and **+37.5 pp** at -2 dB while cutting P99 latency **6.8×–19.2×** and saving **65.6%–80.2%** wireless bandwidth.
> - **Moderate SNR (9 dB):** PithRoute achieves **90.5% Top-1 accuracy** (beating both baselines) with **0.000 retransmissions** and **44.5 µs P99 latency** (**53.9× lower** than Classical IP+ARQ, **27.7× lower** than Static 50%).
> - **High SNR (18 dB):** Static 50% suffers a permanent **-3.0 pp** accuracy tax (90.5%), whereas `pithroute_sensitivity_adaptive` recovers **93.0% Top-1 accuracy** (within 0.5% of the bit-exact ceiling) in **10.3 µs P50 / 19.6 µs P99** by skipping per-packet L2 scans.

<p align="center">
  <img src="docs/figures/fig1_accuracy_vs_snr.svg" width="49%" alt="Top-1 Accuracy vs SNR"/>
  <img src="docs/figures/fig2_p99_latency_vs_snr.svg" width="49%" alt="P99 Forwarding Latency vs SNR"/>
</p>
<p align="center">
  <img src="docs/figures/fig3_bandwidth_saved_vs_snr.svg" width="49%" alt="Bandwidth Saved vs SNR"/>
  <img src="docs/figures/fig4_tail_latency_scaling.svg" width="49%" alt="GistUPF Tail-Latency Scaling"/>
</p>

### 4. Realistic 3GPP TR 38.901 TDL-C OFDM + LS/LMMSE + TS 38.214 AMC + Noisy Bitmask UEP (A100 GPU)

Evaluated on an **NVIDIA A100-SXM4-40GB** via [`notebooks/03_industry_3gpp_ofdm_vit_eval.ipynb`](notebooks/03_industry_3gpp_ofdm_vit_eval.ipynb) using live **NVIDIA Sionna 2.2.1** (`sionna.phy.ofdm.ResourceGrid`, `TDL("C", delay_spread=100ns, ue_speed=15 m/s)`, `LSChannelEstimator`, `LMMSEEqualizer`, **3GPP TS 38.214** QPSK/16-QAM/64-QAM AMC, CRC-32 HARQ, and Rate-1/3 TMR-FEC UEP transmitted over the *same* noisy channel with fault-tolerant Rust egress decoding; full CSV in [`docs/data/industry_3gpp_ofdm_eval.csv`](docs/data/industry_3gpp_ofdm_eval.csv)):

| SNR (dB) | AMC MCS | Avg OFDM BER | `classical_ip_harq` (FP16) | `int8_ptq_baseline` | `static_50pct` | **`pithroute_rd_int8_meanshift`** | PithRoute BW Saved | Avg Mask Bit Errs (TMR-FEC) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.0** | QPSK | 5.03% | 19.0% ± 7.7% | 8.0% ± 5.3% | 18.0% ± 7.6% | 14.0% ± 6.8% | **79.77%** | 7.34 |
| **4.0** | QPSK | 0.88% | 10.0% ± 5.9% | 16.0% ± 7.2% | 15.0% ± 7.0% | **21.0% ± 8.0%** *(2.1×)* | **67.08%** | 1.48 |
| **8.0** | 16-QAM | 0.68% | 12.0% ± 6.4% | 18.0% ± 7.6% | 18.0% ± 7.6% | **26.0% ± 8.6%** *(2.2×)* | **56.40%** | 1.45 |
| **12.0** | 16-QAM | 0.61% | 7.0% ± 5.0% | 18.0% ± 7.6% | 16.0% ± 7.2% | **34.0% ± 9.3%** *(4.9×)* | **51.77%** | 0.83 |
| **16.0** | 64-QAM | 2.01% | 11.0% ± 6.2% | 15.0% ± 7.0% | 15.0% ± 7.0% | 9.0% ± 5.6% | **49.76%** | 0.92 |

> **Key Multipath OFDM & PHY Co-Design Insights:**
> - **FP16 Exponent Fragility vs. INT8 Semantic Resilience:** Under 15 m/s TDL-C multipath and nearest-neighbor LS pilot estimation, even a `0.6%` residual OFDM BER flips IEEE 754 FP16 exponent bits (injecting ±Inf/NaN spikes that drop `classical_ip_harq` to `7%–12%`). **`pithroute_rd_int8_meanshift`** eliminates exponent fragility via symmetric per-channel INT8 quantization, restores pruned activations via BatchNorm mean-shift compensation, and absorbs residual bitmask errors via `reconstruct_int8_to_f16_tolerant`, achieving **4.9× higher accuracy at 12 dB (`34.0%` vs `7.0%`)** while saving **51.8%–67.1%** bandwidth.
> - **64-QAM Pilot Interpolation Floor at 16 dB:** Promoting to 64-QAM under 15 m/s Doppler with nearest-neighbor LS pilot estimation induces a `2.0%` BER jump (`0.58% → 2.01%`), empirically motivating LMMSE pilot interpolation or neural PHY channel estimation ([`BorrowPHY`](https://github.com/DuhItzAniket/BorrowPHY) / `TESSERON` `Kymara`) for high-order 6G constellations.

---

## NVIDIA DevTools & Hardware Execution Proof

All GPU channel simulations and kernel profiles are reproducibly verified on an **NVIDIA A100-SXM4-40GB** running **CUDA 13.0**, **PyTorch 2.14.1+cu130**, **NVIDIA Sionna 2.2.1 (`sionna.phy.ofdm`)**, and **NVIDIA Nsight Systems `2025.3.1.0`** (captured at `2026-12-17T20:28:27Z`; raw logs in [`docs/devtools_proof/`](docs/devtools_proof/)):

<p align="center">
  <img src="docs/devtools_proof/nvidia_devtools_proof.png" alt="NVIDIA DevTools Execution Proof — A100-SXM4-40GB, CUDA 13.0, Sionna 2.2.1, Nsight Systems 2025.3.1.0" width="96%"/>
</p>

| NVIDIA DevTool / Component | Verified Runtime Evidence (`docs/devtools_proof/`) |
| :--- | :--- |
| **GPU & Driver** | `NVIDIA A100-SXM4-40GB`, Driver `580.82.07`, CUDA `13.0` (`nvcc 13.0.88`) — [`nvidia_devtools_inventory.txt`](docs/devtools_proof/nvidia_devtools_inventory.txt) |
| **NVIDIA Sionna PHY** | **Sionna `2.2.1`** (`sionna.phy.ofdm=True`) executing 3GPP TR 38.901 TDL-C OFDM + LS/LMMSE + 5G NR LDPC (`0.0` BER @ 16-QAM Nsight profile run) |
| **NVIDIA Nsight Systems (`nsys 2025.3.1.0`)** | **5,503 `cudaLaunchKernel` calls** (median `6.96 µs`), **107 `cudaMemcpyAsync`** (`3.66 MB` D2D / `1.34 MB` H2D / `0.55 MB` D2H), executing real Ampere complex LMMSE/LDPC kernels (`ampere_cgemm_64x32_nt`, `potrf_cta_lower_batch<float2>`, `trsm_batch_right_upper/lower`, `reduction_prod_kernel`, CUB `DeviceSelect::Flagged` & `DeviceReduce::Sum`) — [`nsys_profile_stats.txt`](docs/devtools_proof/nsys_profile_stats.txt) |

---

## Repository Layout

```text
PithRoute/
├── assets/
│   ├── pithroute_banner.svg                  # Project hero banner (NVIDIA Green / Obsidian / Multi-Accent)
│   └── pithroute_architecture.svg            # End-to-end Semantic UPF & TESSERON ecosystem schematic
├── crates/
│   ├── pith-protocol/                        # 3GPP TS 29.281 GTP-U + QFI, 48B header, <=1280B tiling, Rate-1/3 TMR-FEC
│   ├── pare-upf/                             # PruningPolicy (Magnitude/SNR/Sensitivity/Lagrangian R-D), INT8, Mean-Shift
│   ├── pare-py/                              # Standalone PyO3 0.29.3 / maturin extension calling Rust PareUPF from PyTorch
│   ├── gist-upf/                             # Zero-alloc 3GPP PDR->FAR->QER UPF, UDP + QUIC RFC 9221, Prometheus, SHM/PyO3
│   └── pith-eval/                            # 6-baseline ablation (with 95% CIs) & hdrhistogram multi-session stress suite
├── sionna_bridge/                            # Sionna 2.2.1 TR 38.901 OFDM + LS/LMMSE + AMC + LDPC, SHM CSI, Split ResNet-18
├── notebooks/
│   ├── 01_pithroute_sionna_eval.ipynb        # Colab+ GPU: Sionna bridge + Rust pith-eval + PyO3 verification
│   ├── 02_split_resnet18_sionna_eval.ipynb   # Colab+ GPU: Split ResNet-18 + pare_py + live Sionna 5G LDPC sweep
│   └── 03_industry_3gpp_ofdm_vit_eval.ipynb  # Colab+ A100: 3GPP TR 38.901 OFDM + AMC + Nsight Systems & DevTools proof
├── docs/
│   ├── ARCHITECTURE.md                       # Deep-dive crate architecture, invariants & Lagrangian R-D formulation
│   ├── INTERFACES_AND_PROTOCOLS.md           # Binary wire layouts, 32B ShmCsiSlot IPC & Rust/Python API contracts
│   ├── BENCHMARKS_AND_RESULTS.md             # Criterion, hdrhistogram, 5G LDPC & 3GPP TR 38.901 OFDM tables
│   ├── data/                                 # Verified CSV logs (resnet18_sionna_ablation, gist_upf_stress, industry_3gpp_ofdm_eval)
│   ├── devtools_proof/                       # Timestamped A100 nvidia-smi/Sionna proof PNG + nsys CUDA kernel stats
│   └── figures/                              # Vector SVG evaluation plots (fig1–fig4)
├── scripts/
│   └── generate_ieee_figures.py              # Zero-dependency vector SVG plot generator from evaluation CSVs
├── CHANGELOG.md · CONTRIBUTING.md · SECURITY.md · LICENSE
└── .github/workflows/ci.yml                  # Automated Rust (fmt / clippy / test), cargo audit (RustSec) & Python pytest CI
```

---

## Quickstart

### Prerequisites
- Rust toolchain (`1.80+`, `cargo`, `clippy`, `rustfmt`, optional `cargo-audit`)
- Python `3.10+` (`pytest`, and optionally `torch`, `torchvision`, `sionna>=1.0`, `maturin` for GPU runs)

### 1. Format, Lint, Audit & Run All Tests (Rust + Zero-Alloc Proof + QUIC RFC 9221 + Python)
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo audit
PYTHONPATH=sionna_bridge pytest -v sionna_bridge/tests
```

### 2. Run Criterion Pruning Benchmarks
```bash
cargo bench -p pare-upf --bench pruning_bench
```

### 3. Run 5-Policy Ablation & Regenerate Vector SVG Figures
```bash
cargo run --release -p pith-eval -- \
  --num-pdus 300 --channel tdl-c --seed 42 \
  --output-csv pith_eval_ablation.csv \
  --stress-csv gist_upf_stress.csv

python3 scripts/generate_ieee_figures.py \
  --ablation-csv docs/data/resnet18_sionna_ablation.csv \
  --stress-csv docs/data/gist_upf_stress.csv \
  --out-dir docs/figures
```

### 4. Build Native Rust `pare_py` Wheel for PyTorch & Colab+
```bash
cd crates/pare-py
maturin build --release -i $(which python3)
pip install --force-reinstall target/wheels/pare_py-*.whl
```

### 5. Run `GistUPF` Semantic Router Daemon
```bash
cargo run --release -p gist-upf -- \
  --bind 127.0.0.1:9000 --egress 127.0.0.1:9001 \
  --snr-db 6.0 --policy snr-adaptive --accuracy-floor 0.85
```

---

## License & Security

Licensed under [Apache-2.0](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [CHANGELOG.md](CHANGELOG.md).
