# Corrections

Earlier published figures and descriptions of this project do not hold. This page lists what was said, what is true, and why. The faults were found in an audit of commit `5750edc` on 1 January 2027.

If you used any of the numbers below, please stop.

## Withdrawn results

| Claim | What is true | Why |
|---|---|---|
| **53.9x lower P99 latency** (44.5 vs 2,400.2 us), also 6.8x to 19.2x | No latency was measured | The code charged 1,200 us for each extra slot a tensor needed and called that a retransmission. 2,400.2 is 0.2 + 2 x 1,200. The baseline's latency figures can be reproduced without simulating a radio. |
| **+41.0 pp accuracy at 3 dB** (74.5% vs 33.5%), +37.5 pp at -2 dB | Mostly the effect of the same formula | Images whose computed time passed 2,000 us were scored wrong. At 3 dB that was 127 of 200 baseline images. Against static 50% pruning the gap was 8 pp on 200 images, which is not statistically clear (p = 0.10). |
| **4.9x accuracy at 12 dB** (34% vs 7%) | Both systems were broken | There are 10 classes, so guessing gives 10%. The same model scores about 93% on a clean link. The radio link used every retry for every tensor and mostly delivered corrupt data. |
| "93.0% at 18 dB", "90.5% at 9 dB" | Withdrawn with the rest | 200 images, and the channel was not the one named |
| "3GPP TDL-C" in the ResNet-18 table | One random gain per image, then plain noise | There was no delay, movement, OFDM or channel estimation. The LDPC code was real. |
| "FP16 exponent fragility", "64-QAM pilot interpolation floor" | Unsupported explanations | No experiment isolated either effect |
| **45.12 us P99 with 100 concurrent sessions**, 8.89 to 12.20 Gbps | Time of one function in a loop | One thread, no sockets, nothing concurrent. The 12.20 Gbps figure has no log. |
| 65.6% and 80.2% bandwidth saved | Payload bytes removed by the pruning rule | That is the setting, not a finding. Radio slots were not counted. |
| 9.03, 17.12 and 1.40 us kernels | Plausible, but no log was kept | The benchmark is still here: `cargo bench -p pare-upf` |
| More than 20x lower error from mean fill | Only on artificial data | The test used channels that were almost constant |
| Shared-memory reads under 50 ns | Never measured | |

## Withdrawn descriptions

| Said | True |
|---|---|
| **"3GPP-compliant" user plane function** | A UDP prototype with GTP-U framing. No compliance was tested |
| PFCP, "PDR, FAR, QER" | An in-memory lookup table. No PFCP message was ever implemented |
| **"Lock-free"** tables | A sharded map with reader-writer locks |
| "Zero-copy" | Headers are parsed in place. The payload is copied |
| "Formal proof" of zero allocations | A test that counts allocations in one function over 500 packets |
| QUIC routing | The endpoint sends data back to the sender |
| Pruning in the network saves radio capacity | Not in an uplink: the router comes after the radio. Pruning must run on the phone |
| "Hardware execution proof" | Version logs and a text image drawn with matplotlib |
| ViT evaluation | There never was one |
| "0 vulnerabilities" | A check of published Rust advisories only |
| Triple-copy mask protection | All three copies shared one code block, so they failed together |
| Same fading draws in Rust and Python | Same seed mixing, different generators |

## What was wrong with the radio link

1. One CRC covered about 257 code blocks, so a single bad block failed the whole tensor.
2. Each block sat in a narrow 1.9 MHz channel, with the crudest channel estimate.
3. Code rates were set by guess, and too high.
4. A retry raised the SNR on paper and sent everything again, instead of combining receptions.
5. Every slot was rescaled to the same power, which hid deep fades and made the link look better than it was. (The first version of the repair copied this mistake; it was found and fixed before any result was published.)
6. Corrupt data was passed to the network as if it were good.
7. CI used a simplified stand-in with no errors at high SNR, so it never saw this. With real Sionna, the link test failed.

Rerun on 100 random tensors from 0 to 16 dB, the old link delivered none of them intact.

The repaired link and its measurements are in the [README](README.md#what-has-been-measured).

## Where the old material is

- Old data: [`docs/data/withdrawn/`](docs/data/withdrawn/), for checking only.
- Old code, notebooks, figures and paper draft: in git history up to commit `5750edc`. The draft was never corrected and should not be cited.
