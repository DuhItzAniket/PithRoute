"""Framing, erasures and packing. These tests need NumPy only."""

import struct

import numpy as np
import pytest

from sionna_bridge.fading import get_channel_snr
from sionna_bridge.link import check_not_saturated, frame_tensor, rebuild_tensor, unframe_tensor
from sionna_bridge.packing import prune_and_pack

SHAPE = (1, 256, 8, 8)
MEANS = np.linspace(-1, 1, 256, dtype=np.float32)


def latent(seed=0):
    rng = np.random.default_rng(seed)
    scale = rng.permutation(256).reshape(1, 256, 1, 1) / 64 + 0.1
    return (rng.normal(size=SHAPE) * scale).astype(np.float16)


@pytest.mark.parametrize("size", [1, 400, 868, 869, 1736, 1737, 2604, 2605, 32_768])
def test_frame_round_trip(size):
    data = np.random.default_rng(size).integers(0, 256, size, dtype=np.uint8)
    mask = bytes(range(32))
    frame, copies = frame_tensor(data.tobytes(), mask, 900)
    assert copies == min(len(frame), 3)
    got, valid, got_mask = unframe_tensor(frame, np.ones(len(frame), bool), size, 32)
    assert got_mask == mask and valid.all() and (got == data).all()


def test_mask_survives_loss_of_any_two_of_its_three_blocks():
    mask = bytes(range(32))
    frame, _ = frame_tensor(bytes(32_768), mask, 900)
    for alive in range(3):
        ok = np.ones(len(frame), bool)
        ok[:3] = False
        ok[alive] = True
        assert unframe_tensor(frame, ok, 32_768, 32)[2] == mask
    ok[:3] = False
    assert unframe_tensor(frame, ok, 32_768, 32)[2] is None


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("keep", [100, 256])
def test_lost_blocks_become_channel_means_and_nothing_else_changes(keep, int8):
    mask, payload = prune_and_pack(latent(), keep, int8)
    frame, _ = frame_tensor(payload, mask, 900)
    sent = np.frombuffer(payload, np.uint8)
    clean = rebuild_tensor(sent, np.ones(len(sent), bool), mask, SHAPE, int8, MEANS)
    ok = np.ones(len(frame), bool)
    ok[1::3] = False
    frame[~ok] = 255  # contents of failed blocks must never be used
    data, valid, got_mask = unframe_tensor(frame, ok, len(payload), 32)
    dense = rebuild_tensor(data, valid, got_mask, SHAPE, int8, MEANS)
    means = np.broadcast_to(MEANS.reshape(1, 256, 1, 1), SHAPE)
    assert np.logical_or(dense == clean, dense == means).all()
    assert not valid.all() and not (dense == clean).all()


def test_losing_an_int8_scale_erases_its_whole_channel():
    mask, payload = prune_and_pack(latent(), 256, True)
    valid = np.ones(len(payload), bool)
    valid[0] = False
    dense = rebuild_tensor(np.frombuffer(payload, np.uint8), valid, mask, SHAPE, True, MEANS)
    assert (dense[0, 0] == MEANS[0]).all()
    assert not (dense[0, 1] == MEANS[1]).all()


def test_losing_every_mask_copy_gives_all_means():
    empty = np.zeros(0, np.uint8)
    dense = rebuild_tensor(empty, empty.astype(bool), None, SHAPE, True, MEANS)
    assert (dense == MEANS.reshape(1, 256, 1, 1)).all()


def test_saturated_link_is_refused():
    check_not_saturated(np.array([True, False]), np.array([1, 4]), 4)
    with pytest.raises(RuntimeError, match="retry limit"):
        check_not_saturated(np.array([True, True]), np.array([4, 4]), 4)
    with pytest.raises(RuntimeError, match="no block"):
        check_not_saturated(np.array([False]), np.array([1]), 1)


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("keep", [64, 128, 256])
def test_packing_matches_rust(keep, int8):
    pare_py = pytest.importorskip("pare_py", reason="Rust extension not installed")
    z = latent(keep)
    mask, payload, _, kept, _ = pare_py.pare_prune_and_pack(
        z.tobytes(),
        list(SHAPE),
        dtype="f16",
        policy="magnitude",
        fixed_ratio=1 - keep / 256,
        quantize_int8=int8,
    )
    assert kept == keep
    assert (mask, payload) == prune_and_pack(z, keep, int8)


def test_scalar_fading_is_reproducible():
    first = get_channel_snr(7, 10, 8.0, "four-branch")
    assert first == get_channel_snr(7, 10, 8.0, "four-branch")
    assert first != get_channel_snr(7, 11, 8.0, "four-branch")
    with pytest.raises(ValueError):
        get_channel_snr(7, 10, 8.0, "tdl-c")


def test_csi_slot_layout(tmp_path):
    from sionna_bridge.shm_csi import ShmCsiPublisher

    path = tmp_path / "csi.shm"
    with ShmCsiPublisher(path, num_slots=16) as pub:
        pub.publish(7, 42, 11.5, fading_gain_db=-0.5, slot_capacity_bytes=20_480)
    slot = struct.unpack_from("<QIffIQ", path.read_bytes(), 7 * 32)
    assert slot == (7, 42, 11.5, -0.5, 20_480, 1)
