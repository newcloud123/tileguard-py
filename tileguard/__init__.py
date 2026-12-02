"""TileGuard: catch silent tiled-inference bugs before they ship."""

from .checks import (
    ComparisonReport,
    CoverageReport,
    TilingReport,
    audit_coverage,
    check_tiling,
    compare_outputs,
    first_tensor,
    seam_energy,
    to_numpy,
)
from .diffusers_adapter import DiffusersVAEChecker, VAEConfig, infer_vae_config
from .grid import TileRect, TileSpec, coverage_map

__version__ = "0.2.0"

__all__ = [
    "ComparisonReport",
    "CoverageReport",
    "TilingReport",
    "TileRect",
    "TileSpec",
    "DiffusersVAEChecker",
    "VAEConfig",
    "infer_vae_config",
    "audit_coverage",
    "check_tiling",
    "compare_outputs",
    "coverage_map",
    "first_tensor",
    "seam_energy",
    "to_numpy",
]
