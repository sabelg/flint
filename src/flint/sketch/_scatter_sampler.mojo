"""Backward-compatible re-export shim for `flint.procedural._scatter_sampler` (Surface scatter sampler)."""
from flint.procedural._scatter_sampler import (
    _DEG_TO_RAD,
    _MAX_SCATTER_COUNT,
    ScatterPlacement,
    _is_finite_v3,
    _cell_key,
    _shortest_arc_from_up,
    sample_surface_scatter,
)
