# Security & Memory-Safety Policy

## Memory-Safety Guarantees
- **Zero-Copy Parsing (`pith-protocol`):** Wire header parsing uses safe `zerocopy` derives (`FromBytes`, `IntoBytes`, `Immutable`, `KnownLayout`, `Unaligned`) — no raw pointer casts, no unaligned UB, and explicit length validation against frame truncation.
- **Minimal `unsafe` Footprint:** The entire workspace contains only two small `unsafe` blocks, both isolated inside `crates/gist-upf/src/oracle.rs` to invoke `memmap2::Mmap::map` / `MmapMut::map_mut` over fixed-size POD `ShmCsiSlot` backing files. All packet framing, bitmask operations, pruning kernels (`pare-upf`), and QUIC/UDP routing are **100% safe Rust**.
- **Transport Security (`QUIC RFC 9221`):** `make_self_signed_quic_configs` in `crates/gist-upf/src/quic.rs` generates ephemeral self-signed certificates strictly for local development and benchmarking. For production 6G UPF deployments, load CA-issued certificates into `quinn::ServerConfig` / `ClientConfig`.

## Reporting a Vulnerability
Please open a GitHub Security Advisory or private issue on [`DuhItzAniket/PithRoute`](https://github.com/DuhItzAniket/PithRoute/security) with reproduction steps.
