# `sionna_bridge` — NVIDIA Sionna 2.x, Zero-Copy SHM CSI & Split-AI Bridge

This Python package bridges **PithRoute** (`gist-upf`, `pare-upf`, `pare-py`) with PyTorch-backed **NVIDIA Sionna 2.x** (`sionna.phy`) wireless channel models (AWGN, Rayleigh, 3GPP TDL-C/CDL-C + Rate-1/2 5G NR LDPC) and real **Split ResNet-18 (CIFAR-10)** edge inference.

## Modules

| Module | Purpose |
| :--- | :--- |
| `sionna_bridge.channel_sim` | `simulate_transmission(payload_bytes, snr_db, ...)` with `@lru_cache` fixed-block 5G NR LDPC (`k=1024, n=2048`) and `get_channel_snr(...)` matching Rust's deterministic seed mixer. |
| `sionna_bridge.shm_csi` | `ShmCsiPublisher` writing 32-byte `<QIffIQ` records directly into `mmap` memory for Rust's zero-GIL `ShmChannelOracle`. |
| `sionna_bridge.split_resnet` | `SplitResNet18` (split at `[B, 256, 8, 8]`), first-order Taylor channel sensitivity (`compute_taylor_channel_sensitivity`), and end-to-end 5-policy evaluation over `pare_py` + Sionna. |
| `sionna_bridge.split_task` | Lightweight zero-dependency synthetic scaffold for CPU CI. |

## Quickstart (CPU CI & Unit Tests)

```bash
PYTHONPATH=sionna_bridge pytest -v sionna_bridge/tests
```

## Full GPU Setup (Google Colab+ A100 / NVIDIA RTX)

```bash
pip install -e "sionna_bridge[sionna,dev]"
```

## Building Native Rust `pare_py` Wheel (`maturin`)

Works directly on system Python (including Google Colab without a virtualenv):

```bash
cd crates/pare-py
maturin build --release -i $(which python3)
pip install --force-reinstall target/wheels/pare_py-*.whl
```

## Building `gist-upf` with Embedded `PyO3` Oracle

```bash
PYO3_PYTHON=$(which python3) cargo build --release -p gist-upf --features sionna-pyo3
```
