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
from .grid import TileRect, TileSpec, coverage_map

__version__ = "0.1.0"

__all__ = [
    "ComparisonReport",
    "CoverageReport",
    "TilingReport",
    "TileRect",
    "TileSpec",
    "audit_coverage",
    "check_tiling",
    "compare_outputs",
    "coverage_map",
    "first_tensor",
    "seam_energy",
    "to_numpy",
]
