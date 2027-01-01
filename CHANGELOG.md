# Changelog

All notable changes to **PithRoute** are documented in this file.

## [Unreleased]
Corrects the project. Claims withdrawn here are listed in [CORRECTIONS.md](CORRECTIONS.md); the entries below are kept as written at the time.
- **Link:** replaced the OFDM link with a Sionna PUSCH link: CRC per block, soft combining, resending of failed blocks only, measured code rate thresholds, and erasures filled with channel means.
- **Results:** removed every latency and deadline formula, the synthetic accuracy estimate, and the figures, notebooks and paper draft built on them.
- **Router:** drops packets on unknown tunnels; limits and expires sessions; the "PFCP table" is now `RuleTable`, a lookup table; the shared-memory reader ignores slots of other sessions.
- **Tests:** link tests on real Sionna, with no fallback model.
- **Added:** `calibrate_mcs.py`, `measure_link.py`, `evaluate_checkpoint.py` and `train_split_resnet.py`.

## [v2.0.1] — 2026-12-17
### Verified A100 3GPP TR 38.901 OFDM Evaluation & NVIDIA DevTools Proof Artifacts
- **Committed A100 3GPP TR 38.901 TDL-C OFDM Results (`docs/data/industry_3gpp_ofdm_eval.csv`):** Full 20-row sweep across `0–16 dB` (QPSK / 16-QAM / 64-QAM AMC, 15 m/s UE Doppler, LS pilot estimation + LMMSE equalization + noisy Rate-1/3 TMR-FEC UEP bitmask), demonstrating **`4.9×` higher Top-1 accuracy** for `pithroute_rd_int8_meanshift` vs FP16 `classical_ip_harq` at 12 dB (`34.0%` vs `7.0%`) alongside `51.8%–79.8%` bandwidth savings.
- **Fault-Tolerant Noisy Bitmask Egress Decoding (`pare-upf` & `pare-py`):** Added `reconstruct_tensor_tolerant` and `reconstruct_int8_to_f16_tolerant` (`tolerant=True` in `pare_py.pare_reconstruct`) to gracefully recover from residual post-FEC bitmask bit flips at extreme 0 dB fading.
- **Timestamped NVIDIA DevTools & Nsight Systems Proofs (`docs/devtools_proof/`):** Committed `nvidia_devtools_proof.png`, `nvidia_devtools_inventory.txt`, and `nsys_profile_stats.txt` proving live **NVIDIA A100-SXM4-40GB**, Driver `580.82.07`, **CUDA 13.0**, **NVIDIA Sionna `2.2.1` (`sionna.phy.ofdm`)**, and **NVIDIA Nsight Systems `2025.3.1.0`** (`5,503` CUDA kernel launches incl. `ampere_cgemm_64x32_nt`, batched complex Cholesky `potrf_cta_lower_batch<float2>`, and LMMSE triangular solves).

## [v2.0.0] — 2026-12-17
### Industry-Standard 3GPP UPF, Zero-Alloc Proof, Lagrangian R-D, 3GPP OFDM & Zero-CVE Hardening
- **3GPP Standards Compliance (`pith-protocol` & `gist-upf`):** Added zero-copy **3GPP TS 29.281 GTP-U** encapsulation/decapsulation (`GtpuView` with TS 38.415 6-bit QFI), lock-free **3GPP TS 29.244 PDR → FAR → QER** forwarding table (`PfcpTable`), **`<= 1,280 B` MTU Semantic Tiling** (`SemanticTileHeader`), **Rate-1/3 TMR-FEC UEP** bitmask protection, concurrent multi-session **QUIC RFC 9221** server (`serve_session` / `serve_forever`), and Prometheus/OpenMetrics telemetry export.
- **Formal Zero-Heap-Allocation Proof:** Eliminated per-packet 64 KiB `BytesMut::split` allocations in `GistUpf::process_pdu_slice` and verified **`0` heap allocations** across 500 consecutive native `PITH` + 3GPP GTP-U packets via `CountingAllocator` (`crates/gist-upf/tests/zero_alloc_hotpath.rs`).
- **Principled Rate-Distortion & Quantization (`pare-upf` & `pare-py`):** Added `LagrangianRdPruner` solving $\min_{p,q} D(p,q) + \lambda R(p,q)$ jointly over pruning ratio $p$ and symmetric per-channel **INT8 quantization**, plus **BatchNorm Mean-Shift Compensation** (`> 20×` lower MSE than zero-fill) and 6-baseline evaluation with **95% confidence intervals** (`pith-eval`).
- **Real 3GPP TR 38.901 OFDM PHY & NVIDIA DevTools Proof (`sionna_bridge` & Notebook 03):** Added `sionna_bridge/ofdm_phy.py` (Sionna 2.x `TR 38.901 TDL-C` multipath OFDM resource grid, LS pilot estimation, LMMSE equalization, **TS 38.214 AMC**, CRC HARQ, and noisy-channel Bitmask TMR-FEC UEP) and Colab+ A100 Notebook 03 capturing timestamped `nvidia-smi`, CUDA, Sionna 2.x, and Nsight Systems (`nsys`) visual proof PNGs.
- **Zero-Vulnerability Security Audit:** Patched `RUSTSEC-2025-0020` and `RUSTSEC-2026-0177` by upgrading `pyo3` to `0.29.3` (verified **0 vulnerabilities** via `cargo audit` across all 231 workspace + `pare-py` dependencies), added `#![forbid(unsafe_code)]` to `pith-protocol`/`pare-upf`/`pith-eval`, hardened PyTorch `torch.load(..., weights_only=True)` (CWE-502), and added automated `rustsec/audit-check` to CI.

## [v1.1.0] — 2026-12-13
### Visual Identity & TESSERON Ecosystem Alignment
- Added precision vector hero banner (`assets/pithroute_banner.svg`) and end-to-end architecture schematic (`assets/pithroute_architecture.svg`) styled in NVIDIA Green (`#76B900`), Obsidian Black, Pure White, and multi-accent systems colors (`#00D4FF`, `#F59E0B`, `#A855F7`).
- Updated `README.md` with full lineage and architecture mapping across the completed **`TESSERON`** unified 6G AI-RAN stack (`PithRoute → Oktara`, `BorrowPHY → Kymara`, `GlintSDF → Kovara`, `Ferricage → Apsidal`), removing all venue-specific references.
- Updated repository description and full 20-tag GitHub topic set including `tesseron`, `nvidia-6g`, and `real-time-systems`.

## [v1.0.1] — 2026-12-13
### Polished & Documented
- Enforced canonical `rustfmt` formatting across all Rust crates and added `cargo fmt --all -- --check` to GitHub Actions CI.
- Added complete self-contained technical documentation under `docs/` (`ARCHITECTURE.md`, `INTERFACES_AND_PROTOCOLS.md`, `BENCHMARKS_AND_RESULTS.md`, and raw verified CSV traces in `docs/data/`).
- Updated `sionna_bridge/pyproject.toml` (`v1.0.0`) and `sionna_bridge/README.md` for PyTorch-backed NVIDIA Sionna 2.x and `maturin build` workflows.
- Added `CHANGELOG.md`, `SECURITY.md`, expanded repository topics, and polished flagship `README.md` with cross-links to the TESSERON 6G Rust ecosystem (`BorrowPHY`, `GlintSDF`, `Ferricage`, `TESSERON`).

## [v1.0.0] — 2026-12-13
### Camera-Ready A100 + Live NVIDIA Sionna 2.x 5G NR LDPC Results
- Completed end-to-end NVIDIA A100-SXM4-40GB evaluation of Split ResNet-18 (CIFAR-10, `[1, 256, 8, 8]` FP16) routed through native Rust `pare_py` and live **NVIDIA Sionna 2.x QPSK + Rate-1/2 5G NR LDPC** over 3GPP TDL-C fading.
- Cached compiled Sionna 5G NR LDPC (`k=1024, n=2048`) blocks with `@lru_cache` + `torch.no_grad()` (~50× GPU sweep speedup) and fixed double-fading in `split_resnet.py`.
- Embedded verified A100 tables, regime-dependent ablation insights, and 4 vector IEEE SVG figures in `README.md` and `paper/main.tex`.

## [v0.2.0] — 2026-12-12
### Added
- **QUIC RFC 9221 Unreliable Datagrams** (`crates/gist-upf/src/quic.rs`) using `quinn` + `rustls` + `rcgen` with end-to-end encrypted loopback Semantic PDU test.
- **Native Rust → Python Extension (`crates/pare-py`)** via `PyO3`/`maturin` exposing `pare_prune_and_pack` and `pare_reconstruct` directly to PyTorch.
- **Split ResNet-18 (CIFAR-10) + First-Order Taylor Channel Sensitivity** (`sionna_bridge/split_resnet.py`) and Colab+ GPU notebook `02_split_resnet18_sionna_eval.ipynb`.
- **IEEEtran LaTeX Manuscript Scaffold** (`paper/main.tex`, `paper/references.bib`).

## [v0.1.0] — 2026-12-10
### Initial Release
- Rust Cargo workspace: `pith-protocol` (48B zero-copy `SemanticPduHeader`, bitmasks, `TelemetryRecord`), `pare-upf` (`PruningPolicy` trait, `MagnitudePruner`, `SnrAdaptivePruner`, `SensitivityPruner`, sub-20 µs Criterion benchmarks), `gist-upf` (lock-free UDP UPF, `DashMap` lazy sessions, `MockFadingOracle`, zero-GIL `ShmChannelOracle`, `PyO3SionnaOracle`), `pith-eval` (5-policy ablation + `hdrhistogram` stress suite), and `sionna_bridge`.
