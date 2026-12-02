import numpy as np
import pytest

from tileguard import TileSpec, coverage_map


def test_last_tile_is_anchored_to_edge():
    spec = TileSpec((22, 22), (8, 8), (2, 2))
    assert spec.stride == (6, 6)
    assert spec.ys == [0, 6, 12, 14]
    assert spec.xs == [0, 6, 12, 14]
    tiles = spec.tiles()
    assert len(tiles) == 16
    assert all(t.y1 <= 22 and t.x1 <= 22 for t in tiles)
    assert max(t.y1 for t in tiles) == 22
    assert max(t.x1 for t in tiles) == 22


def test_full_grid_has_no_holes():
    spec = TileSpec((64, 64), (16, 16), (4, 4))
    cov = coverage_map(spec.iter_tiles(), (64, 64))
    assert cov.min() >= 1
    assert cov.max() >= 1


def test_missing_last_tile_creates_hole():
    spec = TileSpec((64, 64), (16, 16), (4, 4))
    cov = coverage_map(spec.tiles()[:-1], (64, 64))
    assert np.count_nonzero(cov == 0) > 0


def test_tile_larger_than_image_is_rejected():
    with pytest.raises(ValueError):
        TileSpec((8, 8), (16, 16))


def test_overlap_must_be_smaller_than_tile():
    with pytest.raises(ValueError):
        TileSpec((16, 16), (8, 8), (8, 2))
