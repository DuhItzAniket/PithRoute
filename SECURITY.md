# Security & Zero-Vulnerability Audit Policy

## Supply-Chain & CVE Verification (`0` Known Vulnerabilities)
- **Automated RustSec CI Gate:** Every commit and pull request runs `rustsec/audit-check@v2` (`cargo audit`) against the RustSec Advisory Database (`1,659+` advisories).
- **Verified Clean (`v2.0.0`):**
  - `Cargo.lock` (`206` crate dependencies): **0 vulnerabilities** (`pyo3` upgraded to `0.29.3`, patching `RUSTSEC-2025-0020` and `RUSTSEC-2026-0177`).
  - `crates/pare-py/Cargo.lock` (`25` crate dependencies): **0 vulnerabilities**.
- **Python Deserialization Hardening (CWE-502):** All PyTorch model checkpoint loads (`notebooks/02_*`, `notebooks/03_*`) enforce `torch.load(..., weights_only=True)` to prevent arbitrary pickle code execution.

## Memory-Safety Guarantees
- **`#![forbid(unsafe_code)]` Crates:** `pith-protocol` (GTP-U, Semantic PDU, MTU tiling, TMR-FEC), `pare-upf` (Lagrangian R-D, INT8 quantization, mean-shift reconstruction), and `pith-eval` are **100% safe Rust**.
- **Minimal Audited `unsafe` Footprint (`gist-upf`):** Enforced via `#![deny(clippy::undocumented_unsafe_blocks)]`. Only two documented `unsafe` blocks exist in `crates/gist-upf/src/oracle.rs` strictly for `memmap2::Mmap::map` / `MmapMut::map_mut` over fixed-size POD `ShmCsiSlot` files.
- **Transport Security (`QUIC RFC 9221`):** `make_self_signed_quic_configs` generates ephemeral self-signed TLS 1.3 certificates strictly for local development/testing. Production deployments must load CA-signed certificates into `quinn::ServerConfig` / `ClientConfig`.

## Reporting a Vulnerability
Please open a GitHub Security Advisory on [`DuhItzAniket/PithRoute`](https://github.com/DuhItzAniket/PithRoute/security) with reproduction steps.
