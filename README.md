<p align="center">
  <img src="assets/pithroute_banner.svg" alt="PithRoute: a research prototype for sending split-AI tensors over a simulated 5G radio link" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-Research%20prototype-76B900" alt="Research prototype"/>
  <img src="https://img.shields.io/badge/Rust-2021-000000?logo=rust&logoColor=white" alt="Rust 2021"/>
  <img src="https://img.shields.io/badge/Uses-NVIDIA%20Sionna%202.2.1-76B900" alt="Uses NVIDIA Sionna 2.2.1"/>
  <a href="CORRECTIONS.md"><img src="https://img.shields.io/badge/Read-Corrections-F59E0B" alt="Corrections"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-334155" alt="Apache-2.0 License"/></a>
</p>

> **Earlier published figures are withdrawn.** They claimed 53.9x lower latency, +41 points of accuracy, 4.9x accuracy, 3GPP compliance and lock-free tables. None of these hold. [CORRECTIONS.md](CORRECTIONS.md) says what was wrong and why.

## What this is

Some AI models can be split: the phone runs the first layers, sends the intermediate tensor over the radio, and a server finishes the job. That tensor is large (32 KiB here), and the radio loses some of it.

PithRoute is a small testbed for that one step. It prunes and packs the tensor, sends it over a simulated 5G uplink, and rebuilds it on the other side, filling in whatever was lost.

<p align="center">
  <img src="assets/pithroute_architecture.svg" alt="The phone encodes, prunes and frames a tensor, a simulated 5G radio carries it, and a server rebuilds it" width="100%"/>
</p>

**It is not** a 5G user plane function, a product, or evidence that pruning improves accuracy or latency. It does not use NVIDIA Aerial. NVIDIA has not reviewed or endorsed it.

## What has been measured

Simulation only, on a laptop CPU, with Sionna 2.2.1. Accuracy and latency are not reported.

### The radio link, before and after the repair

Each row sends 20 random 32 KiB tensors, uncompressed. "Failed" counts radio blocks still wrong after that many transmissions.

| Average SNR | Old: failed after 1 / 2 / 3 | Old: tensors intact | New: failed after 1 / 2 / 3 / 4 | New: tensors intact | New: slots per tensor |
|---|---|---|---|---|---|
| 0 dB | 100.0% / 100.0% / 43.4% | 0/20 | 50.7% / 10.6% / 1.0% / <0.1% | 19/20 | 239 |
| 4 dB | 100.0% / 35.0% / 9.6% | 0/20 | 13.8% / 0.2% / 0 / 0 | 20/20 | 168 |
| 8 dB | 99.4% / 15.6% / 5.8% | 0/20 | 1.2% / 0 / 0 / 0 | 20/20 | 149 |
| 12 dB | 61.9% / 12.1% / 7.5% | 0/20 | 1.2% / 0 / 0 / 0 | 20/20 | 83 |
| 16 dB | 57.0% / 17.4% / 13.3% | 0/20 | 1.0% / 0 / 0 / 0 | 20/20 | 44 |

- **Sample size:** 5,140 old-link blocks per row; 2,940, 2,940, 2,940, 1,640, 880 new-link blocks from top to bottom. Zero failures in 880 blocks still allows a true rate of up to 0.4% (95% interval).
- **The one damaged tensor** at 0 dB lost 225 of 32,768 bytes. The receiver knew which ones. No wrong byte was ever accepted as good.
- **This is not a fair receiver contest.** The old link used 1.9 MHz, the new one 9 MHz with lower code rates, and the old retries were given extra SNR (up to 4.8 dB). The point is only that the fault is gone.

Log: [`docs/data/link_before_after.json`](docs/data/link_before_after.json). Command: `python scripts/measure_link.py --tensors 20 --jobs 2 --threads 3`.

### What each part contributes

600 blocks each, 16-QAM at code rate 0.42, 9.5 dB, which is 3 dB below this rate's 10% point.

| Link | Failed after 1 / 2 / 3 / 4 |
|---|---|
| As built | 31.0% / 1.0% / 0 / 0 |
| Retries without soft combining | 31.0% / 9.5% / 2.2% / 1.0% |
| Nearest-neighbour channel estimate | 33.7% / 2.3% / 0 / 0 |
| Perfect channel knowledge | 20.8% / 0.5% / 0 / 0 |

Soft combining clearly helps. The gap between linear and nearest-neighbour estimation is too small to call with 600 blocks.

### Code rate thresholds

The average SNR at which 10% of first tries fail, interpolated between measured points of 600 blocks each.

| MCS index | Bits per symbol | Bits per block | SNR for 10% failures |
|---|---|---|---|
| 3 | 2 | 1,800 | 4.6 dB |
| 6 | 2 | 3,240 | 8.1 dB |
| 9 | 2 | 4,736 | 12.3 dB |
| 12 | 4 | 6,016 | 12.5 dB |
| 15 | 4 | 8,712 | 17.1 dB |
| 18 | 6 | 9,736 | 18.0 dB |

Counts and intervals are in [`mcs_calibration.json`](sionna_bridge/sionna_bridge/mcs_calibration.json). Command: `python scripts/calibrate_mcs.py --jobs 2 --threads 3`.

### Limits

- Each slot sees an independent channel, so retries look better than they would for a slow-moving phone.
- Feedback delay, interference, and timing and frequency errors are not simulated.
- One antenna at each end, one channel model (TDL-C, 100 ns, 15 m/s), one bandwidth (9 MHz).
- Retries repeat the same bits. Real 5G can send new parity bits, which usually works better.

## Not measured yet

**Accuracy.** [`scripts/evaluate_checkpoint.py`](scripts/evaluate_checkpoint.py) evaluates a trained model on all 10,000 CIFAR-10 test images with several channel seeds. So far it has only been run with random weights and random images, to check that it works. No trained model is included.

## Run it

Python 3.10 or newer. A GPU is not needed.

```bash
pip install -e "sionna_bridge[sionna,dev]"
pytest sionna_bridge/tests                      # includes link tests on real Sionna
python scripts/measure_link.py                  # the tables above
python scripts/calibrate_mcs.py                 # code rate thresholds

# Check the accuracy script, then use a real checkpoint
python scripts/evaluate_checkpoint.py --random-weights --synthetic --images 4 --snr 16 --seeds 1 2 --out smoke.json
python scripts/train_split_resnet.py --out model.pt
python scripts/evaluate_checkpoint.py --checkpoint model.pt --download --out accuracy.json
```

`measure_link.py` needs the full git history, because it reads the old link from commit `5750edc`.

```bash
cargo test --workspace
cargo bench -p pare-upf --bench pruning_bench   # pruning and packing speed
pip install ./crates/pare-py                    # optional Python binding
```

The link tests run on real Sionna, on the CPU. The CI workflow is set up to do the same and to fail if Sionna is missing, but **this version of the workflow has not run on GitHub yet**.

## What is in the repository

| Path | Contents |
|---|---|
| [`sionna_bridge/`](sionna_bridge) | Radio link, framing, packing and the split ResNet-18 |
| [`scripts/`](scripts) | Calibration, link measurement, training and accuracy evaluation |
| [`crates/pare-upf`](crates/pare-upf), [`pare-py`](crates/pare-py) | Pruning and packing in Rust, and its Python binding |
| [`crates/gist-upf`](crates/gist-upf), [`pith-protocol`](crates/pith-protocol) | Router prototype with GTP-U framing and a lookup table. Not used in the results |
| [`crates/pith-eval`](crates/pith-eval) | Times the router's packet function on one thread |
| [`docs/`](docs) | [Architecture](docs/ARCHITECTURE.md), [formats and APIs](docs/INTERFACES_AND_PROTOCOLS.md), measurement logs, withdrawn data |

## License

[Apache-2.0](LICENSE). See also [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [CHANGELOG.md](CHANGELOG.md).
