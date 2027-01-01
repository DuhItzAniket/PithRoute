# Security

This is a research prototype. Do not expose the router to an untrusted network.

- `pith-protocol`, `pare-upf` and `pith-eval` forbid `unsafe` code. `gist-upf` has two `unsafe` blocks, both for memory-mapping the SNR file in `oracle.rs`.
- The router does not authenticate senders. Packets on unknown GTP-U tunnels are dropped, and the session table is bounded, but a sender can still fill it and block new sessions until old ones expire.
- The QUIC endpoint uses a self-signed certificate made at start-up, for tests only.
- Checkpoints are loaded with `torch.load(..., weights_only=True)`.
- CI runs `cargo audit` on the root lock file. That covers published Rust advisories only, not `crates/pare-py`, Python packages or NVIDIA software.

Report problems through a [GitHub security advisory](https://github.com/DuhItzAniket/PithRoute/security).
