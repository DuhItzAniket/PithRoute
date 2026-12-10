# `sionna_bridge` — NVIDIA Sionna & PyO3 Channel Bridge

This Python package bridges **PithRoute** (`gist-upf` / `pare-upf`) with **NVIDIA Sionna** wireless channel models (AWGN, Rayleigh, 3GPP TDL/CDL + 5G NR LDPC) and split-computing AI tasks.

## Quickstart (CPU / Dev & Unit Tests)

```bash
cd sionna_bridge
pip install -e ".[dev]"
pytest
```

## Full GPU Setup (Google Colab+ / NVIDIA RTX)

```bash
pip install -e ".[sionna,dev]"
```

## Building `gist-upf` with Embedded `PyO3` -> Sionna Binding

Ensure your Python environment has `sionna_bridge` installed (`pip install -e sionna_bridge`), then build `gist-upf` with the `sionna-pyo3` feature enabled:

```bash
PYO3_PYTHON=$(which python3) cargo build --release -p gist-upf --features sionna-pyo3
```

Alternatively, to expose Rust `pare-upf` pruning kernels as a Python extension module for Colab notebooks using `maturin`:

```bash
pip install maturin
# In a dedicated pyo3 extension crate or maturin workspace:
maturin develop --release
```
