"""Command-line interface for TileGuard."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np

from .checks import check_tiling
from .grid import TileRect, TileSpec


def gradient(shape: tuple[int, int] = (64, 64)) -> np.ndarray:
    """A smooth synthetic image with known expected tile boundaries."""
    h, w = shape
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    return (xs + ys)[None, None, :, :]


def copy_tiles(x: np.ndarray, tiles: Sequence[TileRect]) -> np.ndarray:
    """Reference tiled implementation: copy each observed rectangle."""
    out = np.zeros_like(x)
    for tile in tiles:
        ys, xs = tile.slices()
        out[..., ys, xs] = x[..., ys, xs]
    return out


def run_demo() -> int:
    x = gradient((64, 64))
    spec = TileSpec((64, 64), (16, 16), (4, 4))
    good_tiles = spec.tiles()
    bad_tiles = good_tiles[:-1]  # emulate dropping the last tile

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

    print("TileGuard demo: shape 64x64, tile 16x16, overlap 4")
    print("GOOD implementation:")
    print(good)
    print()
    print("BUGGY implementation (last tile dropped):")
    print(bad)
    print()
    if good.passed and not bad.passed:
        print("Demo succeeded: TileGuard accepted the good grid and caught the dropped tile.")
        return 0
    print("Demo failed: expected good to pass and buggy to fail.")
    return 1


def print_spec(shape: Sequence[int], tile: Sequence[int], overlap: Sequence[int]) -> None:
    spec = TileSpec(tuple(shape), tuple(tile), tuple(overlap))
    print(f"shape={spec.shape} tile={spec.tile_size} overlap={spec.overlap} stride={spec.stride}")
    for tile_rect in spec.iter_tiles():
        print(f"  {tile_rect} shape={tile_rect.shape}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tileguard", description="Catch silent tiled-inference bugs."
    )
    sub = parser.add_subparsers(dest="command")

    check = sub.add_parser("check", help="run checks")
    check.add_argument("--demo", action="store_true", help="run a self-contained synthetic demo")

    spec = sub.add_parser("spec", help="print a tile grid")
    spec.add_argument("--shape", nargs=2, type=int, required=True, metavar=("H", "W"))
    spec.add_argument("--tile", nargs=2, type=int, required=True, metavar=("TH", "TW"))
    spec.add_argument("--overlap", nargs=2, type=int, default=[0, 0], metavar=("OH", "OW"))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check":
        if args.demo:
            return run_demo()
        parser.error("check requires --demo; direct model adapters are coming in 0.2")
    if args.command == "spec":
        print_spec(args.shape, args.tile, args.overlap)
        return 0
    parser.print_help()
    return 0
