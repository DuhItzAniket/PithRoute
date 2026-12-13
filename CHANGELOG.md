# Changelog

All notable changes to **PithRoute** are documented in this file.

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
