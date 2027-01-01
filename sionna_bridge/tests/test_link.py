"""The five link checks from the v2.0.1 audit, run on real Sionna (CPU is enough).

There is no fallback model. Without Sionna these tests are skipped, and CI sets
`PITHROUTE_REQUIRE_SIONNA=1` so that a missing install fails instead.
"""

import math
import os

import numpy as np
import pytest

from sionna_bridge import link as L

if not L.HAS_SIONNA_PHY:
    if os.environ.get("PITHROUTE_REQUIRE_SIONNA"):
        raise RuntimeError("Sionna is required but not installed")
    pytest.skip("NVIDIA Sionna is not installed", allow_module_level=True)

import torch

MCS = 6  # QPSK, small blocks, to keep CPU time low


def bits(link, n, seed=0):
    return np.random.default_rng(seed).integers(0, 2, (n, link.tb_size), dtype=np.uint8)


def threshold(mcs):
    table = L.calibration()["thresholds"]
    return next(e["snr_db_at_10pct_bler"] for e in table if e["mcs"] == mcs)


@pytest.fixture(scope="module")
def tdl():
    return L.PuschLink(MCS)


@pytest.mark.parametrize("mcs", [MCS, 12])
def test_1a_awgn_blocks_follow_the_shannon_limit(mcs):
    """No block may pass below capacity; at least 99% must pass 4 dB above it."""
    link = L.PuschLink(mcs, channel="awgn", estimator="perfect")
    rate = link.tb_size / link._tx._num_coded_bits * link.bits_per_symbol
    limit = 10 * math.log10(2**rate - 1)
    assert not link.send_blocks(bits(link, 30), limit - 0.5, 1, max_tx=1).ok.any()
    good = link.send_blocks(bits(link, 100), limit + 4.0, 2, max_tx=1)
    assert good.ok.mean() >= 0.99 and good.undetected_errors == 0


def test_1b_uncoded_qpsk_bit_errors_match_theory():
    """Catches a wrong noise scale or LLR sign."""
    link = L.PuschLink(MCS, channel="awgn", estimator="perfect")
    b = torch.tensor(bits(link, 40), dtype=torch.float32)[:, None]
    L._phy.config.seed = 3
    for snr in (0.0, 4.0):
        with torch.no_grad():
            llr = link._llrs(link._tx(b), torch.tensor(10 ** (-snr / 10))).reshape(-1)
            sent = link._tx._tb_encoder(b).reshape(-1)
        theory = 0.5 * math.erfc(math.sqrt(10 ** (snr / 10) / 2))
        measured = float(((llr > 0) != (sent > 0.5)).float().mean())
        sigma = math.sqrt(theory * (1 - theory) / sent.numel())
        assert abs(measured - theory) < 5 * sigma


def test_1c_slots_fade_independently_around_unit_power(tdl):
    """Catches per-slot power normalisation, which hid deep fades in the v2.0.1 link."""
    L._phy.config.seed = 4
    with torch.no_grad():
        x = tdl._tx(torch.zeros(400, 1, tdl.tb_size))
        _, h = tdl._fading(x, torch.tensor(1e-3))
    power = (h.abs() ** 2).flatten(1).mean(dim=1)
    assert 0.9 < float(power.mean()) < 1.1
    assert float((10 * torch.log10(power)).std()) > 1.5


def test_2_first_try_block_errors_match_calibration(tdl):
    """About 10% at the calibrated SNR, on channel draws the calibration never saw."""
    res = tdl.send_blocks(bits(tdl, 300), threshold(MCS), 11, max_tx=1)
    assert 0.05 <= (~res.ok).mean() <= 0.15


def test_3_retransmissions_fall_with_snr_and_do_not_saturate(tdl):
    mean_tx = []
    for snr in (threshold(MCS) - 4, threshold(MCS), threshold(MCS) + 8):
        res = tdl.send_blocks(bits(tdl, 60), snr, 12)
        L.check_not_saturated(res.ok, res.transmissions, L.MAX_TX)
        mean_tx.append(res.transmissions.mean())
    assert mean_tx[0] > mean_tx[1] > mean_tx[2]
    assert mean_tx[2] < 1.05


def test_4_soft_combining_keeps_resolving_blocks_and_beats_plain_resending(tdl):
    snr = threshold(MCS) - 6
    soft = tdl.send_blocks(bits(tdl, 100), snr, 13)
    plain = tdl.send_blocks(bits(tdl, 100), snr, 13, combine=False)
    assert soft.failed_after[0] == plain.failed_after[0] > 0
    assert soft.failed_after[1] < soft.failed_after[0]
    assert all(b <= a for a, b in zip(soft.failed_after, soft.failed_after[1:]))
    assert soft.failed_after[-1] < plain.failed_after[-1]
    assert soft.undetected_errors == 0


def test_5_at_high_snr_every_method_returns_to_its_lossless_result():
    from sionna_bridge.packing import prune_and_pack
    from sionna_bridge.split_resnet import SplitResNet18

    torch.manual_seed(0)
    model = SplitResNet18().eval()
    link = L.PuschLink(18)
    snr = threshold(18) + 12
    with torch.no_grad():
        z = model.encoder(torch.randn(1, 3, 32, 32)).numpy().astype(np.float16)
    means = z[0].astype(np.float32).mean(axis=(1, 2))
    shape = (1, 256, 8, 8)
    for seed, (keep, int8) in enumerate([(256, False), (256, True), (128, False), (128, True)]):
        mask, payload = prune_and_pack(z, keep, int8)
        out = L.send_tensor(link, payload, mask, snr, 14 + seed)
        assert out.intact and out.mask == mask and out.payload.tobytes() == payload
        sent = np.frombuffer(payload, np.uint8)
        want = L.rebuild_tensor(sent, np.ones(len(sent), bool), mask, shape, int8, means)
        got = L.rebuild_tensor(out.payload, out.payload_ok, out.mask, shape, int8, means)
        assert (got == want).all()
        with torch.no_grad():
            assert torch.equal(model.decoder(torch.tensor(got)), model.decoder(torch.tensor(want)))
        if keep == 256 and not int8:
            assert (got == z.astype(np.float32)).all()
