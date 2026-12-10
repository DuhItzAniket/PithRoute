# PithRoute — Semantic-Aware 6G User Plane Function (UPF) & Edge Routing Engine

**PithRoute** is a memory-safe, zero-copy Rust 6G User Plane Function (`GistUPF`) and channel-adaptive semantic pruning engine (`PareUPF`) bridged with **NVIDIA Sionna** for real-time split-computing AI inference over fading wireless channels.

## Workspace Layout

```text
├── crates/
│   ├── pith-protocol/   # Zero-copy SemanticPduHeader (zerocopy), bitmask pack/unpack, TelemetryRecord
│   ├── pare-upf/        # PruningPolicy trait, MagnitudePruner, SnrAdaptivePruner, SensitivityPruner + Criterion benches
│   ├── gist-upf/        # Lock-free async UDP Semantic UPF router (tokio + DashMap + ChannelOracle / PyO3)
│   └── pith-eval/       # 3-baseline SNR sweep harness (Classical IP+ARQ vs Static Compression vs PithRoute) -> CSV
└── sionna_bridge/       # Python NVIDIA Sionna channel simulator (AWGN/Rayleigh/TDL + LDPC) & split-AI task
```

## Quickstart

### 1. Run Rust Unit & Integration Tests
```bash
cargo test --workspace
```

### 2. Run `pare-upf` Sub-50 µs Pruning Microbenchmarks
```bash
cargo bench -p pare-upf
```

### 3. Run End-to-End 3-Baseline SNR Sweep (`pith-eval`)
```bash
cargo run --release -p pith-eval -- --num-pdus 200 --seed 42 --output-csv results.csv
```

### 4. Run `GistUPF` Semantic Router Daemon
```bash
cargo run --release -p gist-upf -- --bind 127.0.0.1:9000 --egress 127.0.0.1:9001 --snr-db 6.0 --policy snr-adaptive
```

### 5. Run Python `sionna_bridge` Tests
```bash
PYTHONPATH=sionna_bridge pytest -v sionna_bridge/tests
```

## Embedded `PyO3` + NVIDIA Sionna (Colab+ GPU / Local GPU)
```bash
pip install -e "sionna_bridge[sionna,dev]"
PYO3_PYTHON=$(which python3) cargo build --release -p gist-upf --features sionna-pyo3
```
