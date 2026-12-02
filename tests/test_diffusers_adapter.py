"""Tests for the diffusers VAE tiling adapter and its regression fixtures."""

import numpy as np

from tileguard.checks import first_tensor
from tileguard.diffusers_adapter import (
    DiffusersVAEChecker,
    _DecoderOutput,
    _EncoderOutput,
    _LatentDist,
    make_magvit_regression_vae,
    make_refiner_regression_vae,
)


def _sample(h=58, w=58, c=3):
    rng = np.random.default_rng(0)
    return rng.random((c, h, w), dtype=np.float64)


def test_first_tensor_unwraps_dataclasses_and_distribution():
    arr = np.zeros((2, 3))
    assert first_tensor(_DecoderOutput(arr)) is arr
    assert first_tensor(_EncoderOutput(_LatentDist(arr))) is arr
    assert first_tensor({"sample": arr}) is arr
    assert first_tensor((arr, "meta")) is arr


def test_dataclass_unwrap_is_bounded():
    # A self-referential object must not hang first_tensor.
    class Loop:
        pass

    obj = Loop()
    obj.sample = obj
    assert first_tensor(obj) is obj


def test_magvit_bug_is_detected_and_fix_passes():
    x = _sample()
    bugged = DiffusersVAEChecker(make_magvit_regression_vae(bugged=True)).check_encode(x)
    assert not bugged.passed
    assert not bugged.comparison.shape_match, bugged.message
    assert bugged.comparison.mae is None  # shape mismatch short-circuits MAE

    fixed = DiffusersVAEChecker(make_magvit_regression_vae(bugged=False)).check_encode(x)
    assert fixed.passed, str(fixed)
    assert fixed.comparison.shape_match
    assert fixed.comparison.mae == 0.0


def test_refiner_bug_is_detected_and_fix_passes():
    x = _sample()
    bugged = DiffusersVAEChecker(make_refiner_regression_vae(bugged=True)).check_encode(x)
    assert not bugged.passed
    assert not bugged.comparison.shape_match, bugged.message

    fixed = DiffusersVAEChecker(make_refiner_regression_vae(bugged=False)).check_encode(x)
    assert fixed.passed, str(fixed)


def test_config_inferred_from_vae_attributes():
    checker = DiffusersVAEChecker(make_magvit_regression_vae(bugged=False))
    cfg = checker._resolve("encode")
    assert cfg.tile_size == (32, 32)
    assert cfg.stride == (16, 16)
    assert cfg.overlap == (16, 16)
    assert cfg.compression_ratio == 2


def test_coverage_reports_drop_with_observed_tiles_via_audit():
    # Correct grid anchors the last tile; a plain range() grid leaves a hole.
    from tileguard.checks import audit_coverage
    from tileguard.grid import TileSpec

    spec = TileSpec((58, 58), (32, 32), (16, 16))
    assert audit_coverage(spec.tiles(), (58, 58)).passed
    dropped = [t for t in spec.tiles() if not (t.y0 == 26 or t.x0 == 26)]
    assert not audit_coverage(dropped, (58, 58)).passed
