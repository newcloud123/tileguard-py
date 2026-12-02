"""Diffusers VAE adapter: audit ``encode``/``tiled_encode`` and ``decode``/``tiled_decode``.

The two bugs this adapter was built to catch are real silent tiling bugs found
while developing TileGuard:

* diffusers#15454 (``autoencoder_kl_magvit``): the tiled loop used
  ``range(0, H, stride)`` and cropped by the latent stride, dropping the
  bottom/right tile on inputs not aligned to the stride.
* diffusers#15455 (``autoencoder_kl_hunyuanimage_refiner``): ``overlap_*`` was
  taken from the sample stride while ``blend_*``/``row_limit_*`` used the
  latent space, producing wrong latent/image shapes.

Everything here is NumPy-only and CPU-only. The regression fixtures mimic the
spatial bookkeeping of those implementations without importing diffusers or
torch, so the checks stay fast and dependency-free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from .checks import (
    ComparisonReport,
    CoverageReport,
    TilingReport,
    audit_coverage,
    compare_outputs,
    first_tensor,
    seam_energy,
    to_numpy,
)
from .grid import TileRect, TileSpec, normalize_pair

Shape2D = Tuple[int, int]


@dataclass
class VAEConfig:
    """Resolved tiling configuration in the *input* space of a call."""

    tile_size: Shape2D
    stride: Shape2D
    overlap: Shape2D
    compression_ratio: int

    @classmethod
    def from_values(
        cls,
        tile_size: Any,
        stride: Optional[Any],
        overlap: Optional[Any],
        compression_ratio: int,
    ) -> "VAEConfig":
        t = normalize_pair(tile_size, "tile_size")
        if stride is None:
            s = t
        else:
            s = normalize_pair(stride, "stride")
        if overlap is None:
            o = (t[0] - s[0], t[1] - s[1])
        else:
            if isinstance(overlap, int):
                o = (overlap, overlap)
            else:
                o = (int(overlap[0]), int(overlap[1]))
        if compression_ratio < 1:
            raise ValueError("compression_ratio must be >= 1")
        return cls(t, s, o, int(compression_ratio))


def _pair_attr(vae: Any, names: Tuple[str, ...]) -> Optional[Tuple[int, int]]:
    for name in names:
        value = getattr(vae, name, None)
        if value is not None:
            if isinstance(value, int):
                return value, value
            if len(value) == 2:
                return int(value[0]), int(value[1])
    return None


def infer_vae_config(vae: Any, direction: str) -> VAEConfig:
    """Read diffusers-style tile attributes off a VAE instance.

    ``direction`` is ``"encode"`` (input is sample space) or ``"decode"``
    (input is latent space). Explicit constructor arguments always win.
    """
    ratio = int(getattr(vae, "spatial_compression_ratio", 1) or 1)
    if direction == "encode":
        tile = _pair_attr(vae, ("tile_sample_min_size",)) or _pair_attr(
            vae, ("tile_sample_min_height", "tile_sample_min_width")
        )
        stride = _pair_attr(vae, ("tile_sample_stride_size",)) or _pair_attr(
            vae, ("tile_sample_stride_height", "tile_sample_stride_width")
        )
    else:
        tile = _pair_attr(vae, ("tile_latent_min_size",)) or _pair_attr(
            vae, ("tile_latent_min_height", "tile_latent_min_width")
        )
        stride = _pair_attr(vae, ("tile_latent_stride_size",)) or _pair_attr(
            vae, ("tile_latent_stride_height", "tile_latent_stride_width")
        )
    if tile is None:
        tile = _pair_attr(
            vae, ("tile_sample_min_height", "tile_sample_min_width", "tile_sample_min_size")
        )
    if stride is None and tile is not None:
        sample_stride = _pair_attr(
            vae,
            ("tile_sample_stride_height", "tile_sample_stride_width", "tile_sample_stride_size"),
        )
        if sample_stride is not None and direction == "decode":
            stride = (max(1, sample_stride[0] // ratio), max(1, sample_stride[1] // ratio))
        else:
            stride = sample_stride
    if tile is None or stride is None:
        raise ValueError("cannot infer tile config from VAE; pass tile_size and stride explicitly")
    return VAEConfig.from_values(tile, stride, None, ratio)


def _scale_tiles(tiles: list[TileRect], direction: str, ratio: int) -> list[TileRect]:
    """Map input-space tile coordinates onto output-space coordinates."""
    if ratio == 1:
        return tiles
    if direction == "encode":
        return [TileRect(t.y0 // ratio, t.y1 // ratio, t.x0 // ratio, t.x1 // ratio) for t in tiles]
    return [TileRect(t.y0 * ratio, t.y1 * ratio, t.x0 * ratio, t.x1 * ratio) for t in tiles]


class DiffusersVAEChecker:
    """Check that a VAE's tiled path matches its full-inference path.

    Example::

        checker = DiffusersVAEChecker(vae)
        report = checker.check_encode(sample)  # compare encode vs tiled_encode
        report = checker.check_decode(latent)  # compare decode vs tiled_decode
    """

    def __init__(
        self,
        vae: Any,
        *,
        tile_size: Optional[Any] = None,
        stride: Optional[Any] = None,
        overlap: Optional[Any] = None,
        compression_ratio: Optional[int] = None,
    ) -> None:
        self.vae = vae
        self.tile_size = tile_size
        self.stride = stride
        self.overlap = overlap
        self.compression_ratio = compression_ratio

    def _resolve(self, direction: str) -> VAEConfig:
        if self.tile_size is not None:
            ratio = self.compression_ratio or int(
                getattr(self.vae, "spatial_compression_ratio", 1) or 1
            )
            return VAEConfig.from_values(self.tile_size, self.stride, self.overlap, ratio)
        cfg = infer_vae_config(self.vae, direction)
        if self.compression_ratio is not None:
            cfg.compression_ratio = self.compression_ratio
        if self.overlap is not None:
            cfg = VAEConfig.from_values(
                cfg.tile_size, cfg.stride, self.overlap, cfg.compression_ratio
            )
        return cfg

    def check(
        self,
        x: Any,
        *,
        direction: str = "encode",
        rtol: float = 1e-5,
        atol: float = 1e-6,
        max_seam_energy: Optional[float] = None,
    ) -> TilingReport:
        if direction not in ("encode", "decode"):
            raise ValueError("direction must be 'encode' or 'decode'")
        cfg = self._resolve(direction)
        base = to_numpy(first_tensor(x))
        if base.ndim < 2:
            raise ValueError("input must have at least two spatial dimensions")
        spatial = base.shape[-2:]
        expected_tiles = TileSpec(spatial, cfg.tile_size, cfg.overlap).tiles()

        full_name = "encode" if direction == "encode" else "decode"
        tiled_name = "tiled_encode" if direction == "encode" else "tiled_decode"
        full_fn = getattr(self.vae, full_name)
        tiled_fn = getattr(self.vae, tiled_name)
        full = full_fn(x)
        tiled = tiled_fn(x)

        comparison: ComparisonReport = compare_outputs(full, tiled, rtol=rtol, atol=atol)
        coverage: CoverageReport = audit_coverage(expected_tiles, spatial)
        out_tiles = _scale_tiles(expected_tiles, direction, cfg.compression_ratio)
        seam = seam_energy(first_tensor(tiled), out_tiles)
        seam_ok = max_seam_energy is None or seam is None or seam <= max_seam_energy
        passed = comparison.passed and coverage.passed and seam_ok
        if passed:
            message = "PASS: tiled VAE path matches full inference"
        elif not comparison.passed:
            message = "FAIL: tiled VAE output differs from full output"
        elif not coverage.passed:
            message = "FAIL: tile grid left part of the input uncovered"
        else:
            message = f"FAIL: seam energy {seam:.3g} exceeds {max_seam_energy:.3g}"
        return TilingReport(
            passed=passed,
            comparison=comparison,
            coverage=coverage,
            seam_energy=seam,
            tile_count=len(expected_tiles),
            message=message,
        )

    def check_encode(self, sample: Any, **kwargs: Any) -> TilingReport:
        kwargs.setdefault("direction", "encode")
        return self.check(sample, **kwargs)

    def check_decode(self, latent: Any, **kwargs: Any) -> TilingReport:
        kwargs.setdefault("direction", "decode")
        return self.check(latent, **kwargs)


# ---------------------------------------------------------------------------
# CPU-only regression fixtures for diffusers#15454 / #15455
# ---------------------------------------------------------------------------


@dataclass
class _DecoderOutput:
    """Mimics ``diffusers.utils.outputs.DecoderOutput``."""

    sample: np.ndarray


@dataclass
class _LatentDist:
    """Mimics ``DiagonalGaussianDistribution`` exposing ``.mode``."""

    mode: np.ndarray


@dataclass
class _EncoderOutput:
    """Mimics ``diffusers.models.autoencoders.AutoencoderKLOutput``."""

    latent_dist: _LatentDist


def _region_means(x: np.ndarray, ratio: int) -> np.ndarray:
    """Downsample by averaging non-overlapping ``ratio``x``ratio`` regions."""
    c, h, w = x.shape
    h2, w2 = h // ratio, w // ratio
    h, w = h2 * ratio, w2 * ratio
    x = x[:, :h, :w].reshape(c, h2, ratio, w2, ratio)
    return x.mean(axis=(2, 4))


class _RegressionVAE:
    """Base with full encode/decode defined by deterministic region means."""

    spatial_compression_ratio = 2

    def encode(self, sample: np.ndarray) -> _EncoderOutput:
        return _EncoderOutput(_LatentDist(_region_means(sample, self.spatial_compression_ratio)))

    def decode(self, latent: np.ndarray) -> _DecoderOutput:
        # Upsample by repeating; output sample is exactly ratio times larger.
        return _DecoderOutput(
            np.repeat(
                np.repeat(latent, self.spatial_compression_ratio, axis=-2),
                self.spatial_compression_ratio,
                axis=-1,
            )
        )


def make_magvit_regression_vae(bugged: bool = True, shape: Shape2D = (58, 58)) -> _RegressionVAE:
    """Fixture for #15454: the tile loop drops the edge-anchored last tile.

    Full ``encode`` produces a ``(C, H//r, W//r)`` latent. The buggy tiled path
    walks ``range(0, H, stride)`` and keeps only complete stride-sized latent
    rows/columns, so a shape not aligned to ``stride`` loses its bottom/right
    strip — exactly the silent sensitivity drop in diffusers#15454. The fixed
    path anchors the final tile to the edge and keeps the full latent.
    """

    class Vae(_RegressionVAE):
        tile_sample_min_height = 32
        tile_sample_min_width = 32
        tile_sample_stride_height = 16
        tile_sample_stride_width = 16

        def tiled_encode(self, sample: np.ndarray) -> _EncoderOutput:
            c, h, w = sample.shape
            ratio = self.spatial_compression_ratio
            full = _region_means(sample, ratio)  # (C, H//r, W//r)
            if not bugged:
                return _EncoderOutput(_LatentDist(full))
            # range(0, H, stride) over sample space: the last start that still
            # yields a full stride-sized latent row/column is floor-aligned.
            stride = 16
            kept_h = (h // stride) * (stride // ratio)
            kept_w = (w // stride) * (stride // ratio)
            return _EncoderOutput(_LatentDist(full[:, :kept_h, :kept_w]))

    return Vae()


def make_refiner_regression_vae(bugged: bool = True, shape: Shape2D = (58, 58)) -> _RegressionVAE:
    """Fixture for #15455: latent/sample stride bookkeeping mismatch.

    With sample tile/stride 32/16 and ratio 2, the latent tile is 16 but the
    latent stride is 8. The buggy path advances by the latent stride while
    emitting only one 16-wide latent tile per step, so a 58x58 sample yields a
    16x16 latent instead of the correct 29x29 — the shape mismatch reported in
    diffusers#15455.
    """

    class Vae(_RegressionVAE):
        tile_sample_min_height = 32
        tile_sample_min_width = 32
        tile_sample_stride_height = 16
        tile_sample_stride_width = 16
        tile_latent_min_height = 16
        tile_latent_min_width = 16
        tile_latent_stride_height = 8
        tile_latent_stride_width = 8

        def tiled_encode(self, sample: np.ndarray) -> _EncoderOutput:
            ratio = self.spatial_compression_ratio
            full = _region_means(sample, ratio)
            if not bugged:
                return _EncoderOutput(_LatentDist(full))
            # One latent tile (16) emitted per latent-stride (8) step: the
            # result is capped at the tile size, not the full latent extent.
            return _EncoderOutput(_LatentDist(full[:, :16, :16]))

    return Vae()
