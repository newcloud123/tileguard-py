"""Smallest possible example: detect a dropped last tile."""

import numpy as np

from tileguard import TileSpec, check_tiling
from tileguard.cli import copy_tiles, gradient

x = gradient((64, 64))
spec = TileSpec((64, 64), tile_size=(16, 16), overlap=(4, 4))
good_tiles = spec.tiles()
buggy_tiles = good_tiles[:-1]

good = check_tiling(
    lambda arr: arr,
    lambda arr: copy_tiles(arr, good_tiles),
    x,
    (16, 16),
    (4, 4),
    observed_tiles=good_tiles,
)
buggy = check_tiling(
    lambda arr: arr,
    lambda arr: copy_tiles(arr, buggy_tiles),
    x,
    (16, 16),
    (4, 4),
    observed_tiles=buggy_tiles,
)

print("good:", good.passed)
print("buggy:", buggy.passed)
print(buggy)
