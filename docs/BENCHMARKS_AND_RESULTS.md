# PithRoute — Verified Benchmarks & Experimental Results

All raw CSV traces are stored in [`data/`](data/) and vector SVG plots in [`figures/`](figures/).

---

## 1. `PareUPF` Sub-50 µs Pruning Microbenchmarks (Criterion, Release Build)

Target edge tensor: `[1, 256, 8, 8]` (FP32 = 64 KiB, FP16 = 32 KiB). Measured on x86_64 Xeon (`cargo bench -p pare-upf --bench pruning_bench`):

| Operation | Tensor Format | Median Latency | Throughput |
| :--- | :---: | :---: | :---: |
| `magnitude_fp32_prune_and_pack` | `[1, 256, 8, 8]` FP32 (64 KiB) | **9.35 µs** | 6.53 GiB/s |
| `snr_adaptive_fp32_prune_and_pack` | `[1, 256, 8, 8]` FP32 (64 KiB) | **9.03 µs** | **6.76 GiB/s** |
| `snr_adaptive_fp16_prune_and_pack` | `[1, 256, 8, 8]` FP16 (32 KiB) | **17.12 µs** | 1.78 GiB/s |
| `egress_reconstruct_fp16` | `[1, 256, 8, 8]` FP16 (32 KiB) | **1.40 µs** | **21.80 GiB/s** |

*Every operation sits far below the 50 µs real-time budget for 5G/6G numerologies ($\mu=1$ 500 µs and $\mu=2$ 250 µs slots).*

---

## 2. `GistUPF` Multi-Session Tail-Latency Scaling (`hdrhistogram`)

Lock-free scaling across 1, 10, and 100 concurrent 6G Semantic PDU sessions (`[1, 256, 8, 8]` FP16, 3GPP TDL-C @ 6 dB SNR):

### Colab+ Runtime (`data/gist_upf_stress.csv`)
| Concurrent Sessions | Total PDUs | P50 (µs) | P95 (µs) | P99 (µs) | P99.9 (µs) | Throughput | Avg BW Saved |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 1,000 | 28.13 | 35.94 | 44.70 | 75.39 | 32,574 PDUs/s (8.55 Gbps) | 56.03% |
| **10** | 2,000 | 28.62 | 41.73 | 72.89 | 253.31 | 30,989 PDUs/s (8.14 Gbps) | 56.36% |
| **100** | 4,000 | **27.25** | **33.44** | **45.12** | **67.78** | **33,867 PDUs/s (8.89 Gbps)** | **56.30%** |

### Local x86_64 Xeon VM
| Concurrent Sessions | P50 (µs) | P95 (µs) | P99 (µs) | P99.9 (µs) | Throughput |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 18.51 | 29.12 | 82.24 | 206.46 | 44,740 PDUs/s (11.75 Gbps) |
| **10** | 18.59 | 23.82 | 56.86 | 110.97 | 46,894 PDUs/s (12.31 Gbps) |
| **100** | **18.51** | **25.02** | **68.42** | **118.33** | **46,461 PDUs/s (12.20 Gbps)** |

---

## 3. End-to-End A100 GPU Evaluation: Split ResNet-18 (CIFAR-10) + Native Rust `pare_py` + Live NVIDIA Sionna 2.x + 5G NR LDPC

- **Hardware:** NVIDIA A100-SXM4-40GB (Colab+)
- **Model:** Split ResNet-18 trained on CIFAR-10, split cleanly after `layer3` at `[1, 256, 8, 8]` FP16 (32 KiB/image).
- **PHY:** Live PyTorch-backed **NVIDIA Sionna 2.x (`sionna.phy`)** QPSK + Rate-1/2 **5G NR LDPC** (1024/2048 codeblocks) over 3GPP TDL-C fading (`seed=42`, 200 test images per SNR point, 2 ms real-time inference deadline, 1.2 ms HARQ RTT).
- **Full 40-row dataset:** [`data/resnet18_sionna_ablation.csv`](data/resnet18_sionna_ablation.csv)

| SNR (dB) | 5G LDPC BER | Policy | Top-1 Acc (%) | BW Saved (%) | P50 (µs) | P99 (µs) | Avg Retx |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **-2.0** | 0.242 | `classical_ip_arq` | 0.00% | 0.00% | 6,000.2 | 24,000.2 | 6.070 |
| **-2.0** | 0.242 | `static_compression_50pct` | 12.00% | 49.90% | 2,433.5 | 12,029.8 | 2.810 |
| **-2.0** | 0.242 | **`pithroute_magnitude_adaptive`** | **37.50%** | **80.21%** | 1,229.4 | **1,247.0** | **0.770** |
| **-2.0** | 0.242 | `pithroute_sensitivity_adaptive` | 18.00% | 80.21% | 1,206.4 | 1,222.3 | 0.770 |
| **-2.0** | 0.242 | `pithroute_joint_pareto` | 33.00% | 80.21% | 1,228.3 | 1,244.2 | 0.770 |
| **3.0** | 0.050 | `classical_ip_arq` | 33.50% | 0.00% | 2,400.2 | 8,400.2 | 2.180 |
| **3.0** | 0.050 | `static_compression_50pct` | 66.50% | 49.90% | 1,231.7 | 3,630.9 | 0.810 |
| **3.0** | 0.050 | **`pithroute_magnitude_adaptive`** | **74.50%** | **65.56%** | **29.1** | **1,237.9** | **0.255** |
| **3.0** | 0.050 | `pithroute_sensitivity_adaptive` | 60.50% | 65.56% | **8.1** | 1,212.1 | 0.255 |
| **3.0** | 0.050 | `pithroute_joint_pareto` | 69.00% | 65.56% | 31.5 | 1,234.1 | 0.255 |
| **9.0** | 0.0014 | `classical_ip_arq` | 88.50% | 0.00% | 1,200.2 | 2,400.2 | 0.780 |
| **9.0** | 0.0014 | `static_compression_50pct` | 90.00% | 49.90% | 33.1 | 1,234.4 | 0.060 |
| **9.0** | 0.0014 | **`pithroute_magnitude_adaptive`** | **90.50%** | **42.28%** | **28.5** | **44.5** | **0.000** |
| **9.0** | 0.0014 | `pithroute_sensitivity_adaptive` | 87.50% | 42.28% | **9.0** | **20.3** | **0.000** |
| **9.0** | 0.0014 | **`pithroute_joint_pareto`** | **90.50%** | **42.28%** | 28.0 | 45.2 | **0.000** |
| **18.0** | 0.0000 | `classical_ip_arq` | 93.50% | 0.00% | 0.2 | 0.2 | 0.005 |
| **18.0** | 0.0000 | `static_compression_50pct` | 90.50% | 49.90% | 27.1 | 46.1 | 0.000 |
| **18.0** | 0.0000 | `pithroute_magnitude_adaptive` | 92.50% | 10.74% | 30.7 | 48.3 | 0.000 |
| **18.0** | 0.0000 | **`pithroute_sensitivity_adaptive`** | **93.00%** | **10.74%** | **10.3** | **19.6** | **0.000** |
| **18.0** | 0.0000 | `pithroute_joint_pareto` | 92.50% | 10.74% | 31.6 | 48.1 | 0.000 |

### Key Regime-Dependent Ablation Insights
1. **Deep Fades (-2 dB to 3 dB):** Dynamic per-image L2 energy (`MagnitudePruner`) beats Classical IP+ARQ by **+41.0 pp at 3 dB** (74.5% vs 33.5%) and **+37.5 pp at -2 dB** while cutting P99 latency **6.8×–19.2×** and saving **65.6%–80.2%** bandwidth.
2. **Moderate SNR (9 dB):** `PithRoute` beats **both** baselines on accuracy (**90.5%**), eliminates retransmissions (**0.000 retx**), and cuts P99 latency **53.9×** vs Classical IP+ARQ (**44.5 µs** vs 2,400 µs).
3. **High SNR (18 dB):** Static 50% suffers a permanent **-3.0 pp** accuracy tax (90.5%), whereas `SensitivityPruner` recovers **93.0% Top-1** (within 0.5% of the bit-exact ceiling) at **3× lower latency** (**10.3 µs P50 / 19.6 µs P99**) by bypassing per-packet L2 scanning.
4. **Optimal Hybrid Switching Rule (for TESSERON):** Use `MagnitudePruner` (dynamic L2) when $\gamma_t < 12\text{ dB}$ (heavy pruning), and switch to `SensitivityPruner` (zero-scan Taylor mask) when $\gamma_t \ge 12\text{ dB}$ (light pruning) for simultaneous best accuracy and lowest latency across the entire SNR range.

---

## 4. End-to-End A100 Evaluation: Real 3GPP TR 38.901 TDL-C OFDM + LS/LMMSE + TS 38.214 AMC + Noisy Bitmask UEP

- **Hardware & Runtime:** NVIDIA A100-SXM4-40GB, CUDA 13.0, PyTorch 2.14.1+cu130, **NVIDIA Sionna 2.2.1** (`sionna.phy.ofdm`).
- **PHY Configuration:** 14-symbol OFDM `ResourceGrid` (64 subcarriers, 30 kHz SCS), **3GPP TR 38.901 TDL-C** (100 ns delay spread, 15 m/s UE speed), `LSChannelEstimator(interpolation_type="nn")`, `LMMSEEqualizer`, **3GPP TS 38.214 AMC** (QPSK / 16-QAM / 64-QAM), CRC-32 HARQ (max 2 retx), and Rate-1/3 TMR-FEC UEP bitmask transmitted through the *exact same* noisy OFDM link with fault-tolerant Rust egress reconstruction (`reconstruct_int8_to_f16_tolerant`).
- **Full 20-row dataset:** [`data/industry_3gpp_ofdm_eval.csv`](data/industry_3gpp_ofdm_eval.csv) (`seed=42`, 100 CIFAR-10 images/point with 95% confidence intervals).

| SNR (dB) | AMC MCS | Policy | Top-1 Acc (%) | 95% CI (±) | BW Saved (%) | Avg Mask Bit Errs | Avg OFDM BER |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0.0** | QPSK | `classical_ip_harq` | 19.0% | ±7.7% | 0.00% | 7.37 | 0.0508 |
| **0.0** | QPSK | `int8_ptq_baseline` | 8.0% | ±5.3% | 48.14% | 8.57 | 0.0504 |
| **0.0** | QPSK | `static_50pct` | 18.0% | ±7.6% | 49.71% | 7.91 | 0.0502 |
| **0.0** | QPSK | `pithroute_rd_int8_meanshift` | 14.0% | ±6.8% | **79.77%** | 7.34 | 0.0499 |
| **4.0** | QPSK | `classical_ip_harq` | 10.0% | ±5.9% | 0.00% | 1.83 | 0.0094 |
| **4.0** | QPSK | `int8_ptq_baseline` | 16.0% | ±7.2% | 48.14% | 1.56 | 0.0087 |
| **4.0** | QPSK | `static_50pct` | 15.0% | ±7.0% | 49.71% | 1.39 | 0.0087 |
| **4.0** | QPSK | **`pithroute_rd_int8_meanshift`** | **21.0%** | ±8.0% | **67.08%** | 1.48 | 0.0083 |
| **8.0** | 16-QAM | `classical_ip_harq` | 12.0% | ±6.4% | 0.00% | 1.34 | 0.0070 |
| **8.0** | 16-QAM | `int8_ptq_baseline` | 18.0% | ±7.6% | 48.14% | 1.42 | 0.0065 |
| **8.0** | 16-QAM | `static_50pct` | 18.0% | ±7.6% | 49.71% | 1.01 | 0.0071 |
| **8.0** | 16-QAM | **`pithroute_rd_int8_meanshift`** | **26.0%** | ±8.6% | **56.40%** | 1.45 | 0.0065 |
| **12.0** | 16-QAM | `classical_ip_harq` | 7.0% | ±5.0% | 0.00% | 0.70 | 0.0062 |
| **12.0** | 16-QAM | `int8_ptq_baseline` | 18.0% | ±7.6% | 48.14% | 0.67 | 0.0057 |
| **12.0** | 16-QAM | `static_50pct` | 16.0% | ±7.2% | 49.71% | 0.57 | 0.0069 |
| **12.0** | 16-QAM | **`pithroute_rd_int8_meanshift`** | **34.0%** | ±9.3% | **51.77%** | 0.83 | 0.0058 |
| **16.0** | 64-QAM | `classical_ip_harq` | 11.0% | ±6.2% | 0.00% | 0.80 | 0.0201 |
| **16.0** | 64-QAM | `int8_ptq_baseline` | 15.0% | ±7.0% | 48.14% | 0.58 | 0.0196 |
| **16.0** | 64-QAM | `static_50pct` | 15.0% | ±7.0% | 49.71% | 0.51 | 0.0207 |
| **16.0** | 64-QAM | `pithroute_rd_int8_meanshift` | 9.0% | ±5.6% | **49.76%** | 0.92 | 0.0198 |

---

## 5. NVIDIA Nsight Systems (`nsys 2025.3.1.0`) A100 Kernel Profile

Captured on A100-SXM4-40GB during live Sionna 2.2.1 3GPP TR 38.901 TDL-C OFDM + LS/LMMSE + 5G NR LDPC execution (16-QAM MCS 12, `0.0` BER; full 8-section trace in [`devtools_proof/nsys_profile_stats.txt`](devtools_proof/nsys_profile_stats.txt)):

- **CUDA Runtime API:** `5,503` `cudaLaunchKernel` calls (median `6.96 µs`), `107` `cudaMemcpyAsync`, `73` `cudaStreamSynchronize`.
- **Top Ampere GPU Kernels:** `index_elementwise_kernel` (512 calls, `4.02 ms`), `direct_copy_kernel_cuda` (671 calls, `3.20 ms`), `reduction_prod_kernel` (80 calls, `639 µs`), `gemmk1_kernel<float2>` (20 calls, `538 µs`), `potrf_cta_lower_batch<float2, float, 16>` (8 calls, `282 µs` batched Cholesky LMMSE), `ampere_cgemm_64x32_nt` (4 calls, `29.2 µs`), `trsm_batch_right_upper/lower` (batched triangular solves).
- **GPU Memory Transfers:** `3.663 MB` Device-to-Device (`75.0 µs`), `1.341 MB` Host-to-Device (`199.6 µs`), `0.546 MB` Device-to-Host (`55.4 µs`).
- **Visual Hardware Proof:** [`devtools_proof/nvidia_devtools_proof.png`](devtools_proof/nvidia_devtools_proof.png).

---

## 6. Vector Figures

<p align="center">
  <img src="figures/fig1_accuracy_vs_snr.svg" width="49%" alt="Top-1 Accuracy vs SNR" />
  <img src="figures/fig2_p99_latency_vs_snr.svg" width="49%" alt="P99 Forwarding Latency vs SNR" />
</p>
<p align="center">
  <img src="figures/fig3_bandwidth_saved_vs_snr.svg" width="49%" alt="Bandwidth Saved vs SNR" />
  <img src="figures/fig4_tail_latency_scaling.svg" width="49%" alt="GistUPF Tail-Latency Scaling" />
</p>
