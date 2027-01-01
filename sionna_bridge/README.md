# sionna_bridge

Radio link and split-network tools. See the [main README](../README.md) for results and limits.

| Module | Purpose | Needs |
|---|---|---|
| `link.py` | Sionna 5G uplink, tensor framing, erasures | Sionna for the link, NumPy for the rest |
| `packing.py` | NumPy copy of the Rust packing format | NumPy |
| `split_resnet.py` | ResNet-18 split after `layer3` | PyTorch |
| `fading.py`, `shm_csi.py` | SNR sources for the router prototype | none |

```bash
pip install -e "sionna_bridge[sionna,dev]"
pytest sionna_bridge/tests
```

Without Sionna the link tests are skipped. There is no fallback model.
