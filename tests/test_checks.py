import numpy as np

from tileguard import TileSpec, audit_coverage, check_tiling, compare_outputs, seam_energy, to_numpy
from tileguard.cli import copy_tiles, gradient


def test_check_tiling_accepts_correct_grid_and_rejects_dropped_tile():
    x = gradient((64, 64))
    spec = TileSpec((64, 64), (16, 16), (4, 4))
    good_tiles = spec.tiles()
    bad_tiles = good_tiles[:-1]

    good = check_tiling(
        lambda arr: arr,
        lambda arr: copy_tiles(arr, good_tiles),
        x,
        (16, 16),
        (4, 4),
        observed_tiles=good_tiles,
    )
    bad = check_tiling(
        lambda arr: arr,
        lambda arr: copy_tiles(arr, bad_tiles),
        x,
        (16, 16),
        (4, 4),
        observed_tiles=bad_tiles,
    )

    assert good.passed
    assert good.comparison.mae == 0.0
    assert good.coverage.holes == 0
    assert not bad.passed
    assert bad.comparison.max_abs_error > 0.5
    assert bad.coverage.holes > 0


def test_compare_outputs_detects_shape_mismatch_and_nan_mismatch():
    shape_report = compare_outputs(np.zeros((2, 2)), np.zeros((2, 3)))
    assert not shape_report.passed
    assert not shape_report.shape_match

    nan_report = compare_outputs(
        np.array([[1.0, np.nan]]),
        np.array([[1.0, 0.0]]),
    )
    assert not nan_report.passed
    assert nan_report.nan_mismatch == 1


def test_audit_coverage_reports_holes():
    spec = TileSpec((32, 32), (8, 8), (0, 0))
    report = audit_coverage(spec.tiles()[:-1], (32, 32))
    assert not report.passed
    assert report.holes == 64
    assert report.covered == 960


def test_seam_energy_is_higher_for_broken_output():
    x = gradient((64, 64))
    spec = TileSpec((64, 64), (16, 16), (0, 0))
    good = copy_tiles(x, spec.tiles())
    broken = good.copy()
    broken[..., 40:48, :] = 0.0
    assert seam_energy(broken, spec.tiles()) > seam_energy(good, spec.tiles())


def test_to_numpy_unwraps_duck_typed_tensors():
    class FakeTensor:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.array([[1, 2], [3, 4]])

    arr = to_numpy(FakeTensor())
    assert arr.shape == (2, 2)
    assert arr.dtype == np.float64
