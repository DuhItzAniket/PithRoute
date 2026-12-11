# Contributing to PithRoute

Thank you for contributing to **PithRoute**! To maintain publication-grade systems rigor and full experimental reproducibility across Rust and NVIDIA Sionna, please follow these invariants:

## Strict Systems & Research Invariants
1. **Zero-Copy Data Plane:** Do not copy full tensor payloads during ingress packet framing or routing in `crates/gist-upf`. Use `bytes::Bytes`, slice views, and `zerocopy` header parsing.
2. **Modular Pruning Policies:** New pruning algorithms must implement `pare_upf::PruningPolicy` so they plug directly into `pith-eval` ablation sweeps and Criterion microbenchmarks.
3. **Deterministic Seeding:** Any wireless channel model or synthetic workload must accept an explicit `seed` so all baselines observe identical fading realizations.
4. **Zero-Warning CI:** All pull requests must pass:
   ```bash
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   PYTHONPATH=sionna_bridge pytest -v sionna_bridge/tests
   ```

## Submitting Changes
- Open a feature branch from `main` (`feat/<short-name>` or `fix/<short-name>`).
- Include unit tests and Criterion benchmarks when touching `pith-protocol`, `pare-upf`, or `gist-upf`.
- Do not commit large binary artifacts (`.engine`, `.onnx`, datasets, or raw `.csv` dumps); sync those to Google Drive (`6G_Research_Artifacts/`).
