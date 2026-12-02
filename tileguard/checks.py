"""Runtime checks for tiled / sliced inference implementations."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Callable, Iterable, Optional, Tuple

import numpy as np

from .grid import TileRect, TileSpec, coverage_map, normalize_pair


def first_tensor(output: Any, _depth: int = 0) -> Any:
    """Unwrap common model outputs such as diffusers dataclasses/tuples/dicts.

    Handles ``DecoderOutput``/``AutoencoderKLOutput`` style dataclasses, plain
    dicts with a ``sample`` key, tuples/lists, and ``DiagonalGaussianDistribution``
    style objects exposing ``sample``/``mode``/``mean``. Recursion is bounded so
    a self-referential object cannot hang the check.
    """
    if _depth > 8:
        return output
    if isinstance(output, dict):
        if "sample" in output:
            return first_tensor(output["sample"], _depth + 1)
        for value in output.values():
            if hasattr(value, "shape") or isinstance(value, (np.ndarray, list, tuple)):
                return first_tensor(value, _depth + 1)
        return output
    if isinstance(output, (tuple, list)):
        return first_tensor(output[0], _depth + 1) if output else output
    if is_dataclass(output) and not isinstance(output, type):
        for name in ("sample", "mean", "mode", "latent_dist", "latents"):
            if hasattr(output, name):
                return first_tensor(getattr(output, name), _depth + 1)
        for f in fields(output):
            return first_tensor(getattr(output, f.name), _depth + 1)
    # DiagonalGaussianDistribution-like: sample() is a method, but some expose
    # .sample/.mode/.mean as attributes. Only unwrap non-callable attributes.
    for name in ("sample", "mode", "mean"):
        value = getattr(output, name, None)
        if value is not None and not callable(value) and hasattr(value, "shape"):
            return first_tensor(value, _depth + 1)
    return output


def to_numpy(value: Any) -> np.ndarray:
    """Convert NumPy arrays, PyTorch tensors and duck-typed tensors to NumPy."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    arr = np.asarray(value)
    if arr.dtype.kind in "biufc":
        return arr.astype(np.float64, copy=False)
    return arr


@dataclass
class ComparisonReport:
    passed: bool
    shape_match: bool
    mae: Optional[float]
    max_abs_error: Optional[float]
    mismatch_ratio: Optional[float]
    nan_mismatch: int
    message: str

    def __str__(self) -> str:
        if not self.shape_match:
            return self.message
        return (
            f"{self.message}; mae={self.mae:.3g}, max={self.max_abs_error:.3g}, "
            f"mismatch={self.mismatch_ratio:.2%}, nan_mismatch={self.nan_mismatch}"
        )


@dataclass
class CoverageReport:
    passed: bool
    holes: int
    covered: int
    total: int
    max_coverage: int
    message: str

    def __str__(self) -> str:
        return (
            f"{self.message}; holes={self.holes}, covered={self.covered}/{self.total}, "
            f"max_coverage={self.max_coverage}"
        )


@dataclass
class TilingReport:
    passed: bool
    comparison: ComparisonReport
    coverage: CoverageReport
    seam_energy: Optional[float]
    tile_count: int
    message: str

    def __str__(self) -> str:
        seam = "n/a" if self.seam_energy is None else f"{self.seam_energy:.3g}"
        return (
            f"{self.message}\n"
            f"  comparison: {self.comparison}\n"
            f"  coverage:   {self.coverage}\n"
            f"  seam_energy: {seam}, tiles: {self.tile_count}"
        )


def compare_outputs(
    full: Any,
    tiled: Any,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> ComparisonReport:
    """Compare full-inference and tiled-inference outputs element-wise."""
    a = to_numpy(first_tensor(full))
    b = to_numpy(first_tensor(tiled))
    if a.shape != b.shape:
        return ComparisonReport(
            passed=False,
            shape_match=False,
            mae=None,
            max_abs_error=None,
            mismatch_ratio=None,
            nan_mismatch=0,
            message=f"output shape mismatch: full={a.shape}, tiled={b.shape}",
        )
    if a.size == 0:
        return ComparisonReport(True, True, 0.0, 0.0, 0.0, 0, "empty outputs match")

    nan_mismatch = int(np.count_nonzero(np.isnan(a) != np.isnan(b)))
    close = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
    finite = np.isfinite(a) & np.isfinite(b)
    if finite.any():
        diff = np.abs(a[finite] - b[finite])
        mae = float(diff.mean())
        max_err = float(diff.max())
    else:
        mae = max_err = 0.0
    mismatch_ratio = float(np.count_nonzero(~close)) / a.size
    passed = bool(np.all(close))
    if passed:
        message = "tiled output matches full output"
    else:
        message = "tiled output differs from full output"
    return ComparisonReport(
        passed=passed,
        shape_match=True,
        mae=mae,
        max_abs_error=max_err,
        mismatch_ratio=mismatch_ratio,
        nan_mismatch=nan_mismatch,
        message=message,
    )


def audit_coverage(tiles: Iterable[TileRect], shape: Tuple[int, int]) -> CoverageReport:
    """Check that the observed tile list covers the whole spatial surface."""
    h, w = normalize_pair(shape, "shape")
    cov = coverage_map(tiles, (h, w))
    holes = int(np.count_nonzero(cov == 0))
    covered = int(np.count_nonzero(cov > 0))
    total = h * w
    passed = holes == 0
    message = "tile grid covers every pixel" if passed else "tile grid has uncovered pixels"
    return CoverageReport(
        passed=passed,
        holes=holes,
        covered=covered,
        total=total,
        max_coverage=int(cov.max()) if cov.size else 0,
        message=message,
    )


def seam_energy(image: Any, tiles: Iterable[TileRect]) -> Optional[float]:
    """Mean absolute jump across tile boundaries; lower is smoother."""
    arr = to_numpy(first_tensor(image))
    if arr.ndim < 2:
        return None
    h, w = arr.shape[-2:]
    values = []
    for tile in tiles:
        y0, y1 = max(0, tile.y0), min(h, tile.y1)
        if tile.x0 > 0 and y1 > y0:
            d = np.abs(arr[..., y0:y1, tile.x0 - 1] - arr[..., y0:y1, tile.x0])
            d = d[np.isfinite(d)]
            if d.size:
                values.append(float(d.mean()))
        if tile.y0 > 0 and tile.x1 > tile.x0:
            d = np.abs(
                arr[..., tile.y0 - 1, tile.x0 : tile.x1] - arr[..., tile.y0, tile.x0 : tile.x1]
            )
            d = d[np.isfinite(d)]
            if d.size:
                values.append(float(d.mean()))
    return float(np.mean(values)) if values else 0.0


def check_tiling(
    full_fn: Callable[[Any], Any],
    tiled_fn: Callable[[Any], Any],
    x: Any,
    tile_size: Tuple[int, int],
    overlap: Tuple[int, int] = (0, 0),
    *,
    observed_tiles: Optional[Iterable[TileRect]] = None,
    rtol: float = 1e-5,
    atol: float = 1e-6,
    output_shape: Optional[Tuple[int, int]] = None,
    max_seam_energy: Optional[float] = None,
) -> TilingReport:
    """Run all available tiling checks on one input.

    ``observed_tiles`` should be the rectangles your real implementation
    actually processed. When omitted, TileGuard audits the expected grid only,
    which verifies the grid math but cannot detect a dropped tile in the model.
    """
    base = to_numpy(first_tensor(x))
    spatial = normalize_pair(output_shape or base.shape[-2:], "output_shape")
    expected_tiles = TileSpec(spatial, tile_size, overlap).tiles()
    tiles = list(observed_tiles) if observed_tiles is not None else expected_tiles

    full = full_fn(x)
    tiled = tiled_fn(x)
    comparison = compare_outputs(full, tiled, rtol=rtol, atol=atol)
    coverage = audit_coverage(tiles, spatial)
    seam = seam_energy(tiled, tiles)

    seam_ok = max_seam_energy is None or seam is None or seam <= max_seam_energy
    passed = comparison.passed and coverage.passed and seam_ok
    if passed:
        message = "PASS: tiled inference looks correct"
    elif not comparison.passed:
        message = "FAIL: tiled output is not equivalent to full output"
    elif not coverage.passed:
        message = "FAIL: implementation skipped part of the image"
    else:
        message = f"FAIL: seam energy {seam:.3g} exceeds {max_seam_energy:.3g}"
    return TilingReport(
        passed=passed,
        comparison=comparison,
        coverage=coverage,
        seam_energy=seam,
        tile_count=len(tiles),
        message=message,
    )
