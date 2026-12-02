"""Tile-grid math shared by all TileGuard checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence, Tuple, Union

import numpy as np

Shape2D = Tuple[int, int]
Pair = Union[int, Sequence[int]]


def normalize_pair(value: Pair, name: str) -> Shape2D:
    """Return a 2-D pair, accepting an int as a square shorthand."""
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
        return value, value
    if len(value) != 2:
        raise ValueError(f"{name} must have exactly two elements, got {value!r}")
    pair = (int(value[0]), int(value[1]))
    if pair[0] <= 0 or pair[1] <= 0:
        raise ValueError(f"{name} must be positive, got {pair}")
    return pair


def normalize_overlap(value: Pair, name: str) -> Shape2D:
    """Return a 2-D overlap pair, accepting an int as a square shorthand."""
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
        return value, value
    if len(value) != 2:
        raise ValueError(f"{name} must have exactly two elements, got {value!r}")
    pair = (int(value[0]), int(value[1]))
    if pair[0] < 0 or pair[1] < 0:
        raise ValueError(f"{name} must be non-negative, got {pair}")
    return pair


@dataclass(frozen=True)
class TileRect:
    """A half-open rectangle in (H, W) order."""

    y0: int
    y1: int
    x0: int
    x1: int

    @property
    def shape(self) -> Shape2D:
        return self.y1 - self.y0, self.x1 - self.x0

    def slices(self) -> Tuple[slice, slice]:
        return slice(self.y0, self.y1), slice(self.x0, self.x1)

    def __str__(self) -> str:
        return f"Tile[y={self.y0}:{self.y1}, x={self.x0}:{self.x1}]"


def _axis_starts(length: int, tile: int, overlap: int) -> list[int]:
    if tile > length:
        raise ValueError(f"tile size {tile} exceeds axis length {length}")
    if overlap >= tile:
        raise ValueError(f"overlap {overlap} must be smaller than tile size {tile}")
    stride = tile - overlap
    starts = [0]
    pos = 0
    while pos + tile < length:
        pos += stride
        if pos + tile >= length:
            break
        starts.append(pos)
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


@dataclass(frozen=True)
class TileSpec:
    """Describe a tiling layout and generate edge-anchored tiles.

    The last tile is always anchored to the far edge. This is the single most
    common source of silent tiling bugs: using ``range(0, H, stride)`` alone
    can drop the final strip whenever ``H`` is not aligned to ``stride``.
    """

    shape: Shape2D
    tile_size: Pair
    overlap: Pair = 0

    def __post_init__(self) -> None:
        shape = normalize_pair(self.shape, "shape")
        tile_size = normalize_pair(self.tile_size, "tile_size")
        overlap = normalize_overlap(self.overlap, "overlap")
        if overlap[0] >= tile_size[0] or overlap[1] >= tile_size[1]:
            raise ValueError(f"overlap {overlap} must be smaller than tile_size {tile_size}")
        if tile_size[0] > shape[0] or tile_size[1] > shape[1]:
            raise ValueError(f"tile_size {tile_size} exceeds shape {shape}")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "tile_size", tile_size)
        object.__setattr__(self, "overlap", overlap)

    @property
    def stride(self) -> Shape2D:
        return self.tile_size[0] - self.overlap[0], self.tile_size[1] - self.overlap[1]

    @property
    def ys(self) -> list[int]:
        return _axis_starts(self.shape[0], self.tile_size[0], self.overlap[0])

    @property
    def xs(self) -> list[int]:
        return _axis_starts(self.shape[1], self.tile_size[1], self.overlap[1])

    def iter_tiles(self) -> Iterator[TileRect]:
        th, tw = self.tile_size
        for y in self.ys:
            for x in self.xs:
                yield TileRect(y, y + th, x, x + tw)

    def tiles(self) -> list[TileRect]:
        return list(self.iter_tiles())


def coverage_map(tiles: Iterable[TileRect], shape: Pair) -> np.ndarray:
    """Count how many tiles cover each pixel of ``shape``."""
    h, w = normalize_pair(shape, "shape")
    cov = np.zeros((h, w), dtype=np.int16)
    for tile in tiles:
        y0, y1 = max(0, tile.y0), min(h, tile.y1)
        x0, x1 = max(0, tile.x0), min(w, tile.x1)
        if y1 > y0 and x1 > x0:
            cov[y0:y1, x0:x1] += 1
    return cov
