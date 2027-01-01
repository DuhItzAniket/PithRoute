# Architecture

![Data path](../assets/pithroute_architecture.svg)

## The measured path

| Step | Code | What it does |
|---|---|---|
| Encode | `sionna_bridge/split_resnet.py` | First part of ResNet-18: one CIFAR-10 image becomes a `[1, 256, 8, 8]` tensor |
| Prune and pack | `crates/pare-upf` (Rust), `sionna_bridge/packing.py` (NumPy) | Keeps the channels with the most energy, as FP16 or as INT8 with one FP16 scale per channel. A test checks that both versions give the same bytes |
| Frame | `link.frame_tensor` | Splits the tensor into transport blocks. The first three each start with the 32-byte channel mask |
| Radio | `link.PuschLink` | Sionna 5G uplink (PUSCH). Failed blocks are resent and soft combined |
| Rebuild | `link.rebuild_tensor` | Puts channels back. Pruned channels and lost values take the channel's training mean |
| Decode | `split_resnet.py` | Second part of ResNet-18 |

## The radio link

- **Sionna components:** transport block encoder and decoder (CRC, LDPC, rate matching, bit interleaving, scrambling), DMRS pilots, channel estimator, LMMSE detector, TDL-C channel.
- **Settings:** 25 resource blocks at 30 kHz (9 MHz), 14 symbols, 1 layer, 1 receive antenna, 3.5 GHz, 100 ns delay spread, 15 m/s.
- **One block, one slot, one CRC.** Each block spans the whole 9 MHz. Modulation and code rate come from TS 38.214 Table 5.1.3.1-1.
- **Code rate choice:** the highest of six calibrated rates whose first try was measured to fail at most 10% of the time at that average SNR (`mcs_calibration.json`).
- **Retries:** up to 4 transmissions at the same SNR, each through a new channel draw. Soft values are added before decoding. Every retry repeats the same bits (redundancy version 0).

**Interleaving.** Blocks are not interleaved across slots. Diversity comes from the 9 MHz bandwidth and from retries. The old link put each codeword in 1.9 MHz.

**Not simulated:** feedback delay, control channels, interference, timing or frequency error, and time correlation between slots. Independent slots make retries look better than they would on a slow-moving phone.

**Known to the receiver in advance:** tensor shape, format and length.

## The router prototype

`crates/gist-upf` is a UDP program that prunes tensors using the same Rust code. It sits **after** the radio in an uplink, so it can only reduce wired traffic. It is not part of any result.

- GTP-U packets need a rule in an in-memory lookup table. Packets on unknown tunnels are dropped. There is no PFCP.
- Sessions are limited in number and expire when idle.
- It must read the tensor, so it cannot work on end-to-end encrypted traffic.
- It uses 32 KiB UDP datagrams, which rely on IP fragmentation.
- The QUIC endpoint returns data to the sender and only takes tensors that fit one datagram.
- The MTU tiling functions in `pith-protocol` are not connected to the router.
