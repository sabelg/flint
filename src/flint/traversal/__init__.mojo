"""Parkour Traversal Subsystem (`flint.traversal`).

Re-exports geometry-driven raycast/probe ledge mantle, obstacle vault, and
wall-run trajectory solvers compatible with `CharacterController` and
`NeuralInbetweenComponent`.
"""
from flint.traversal.parkour import (
    PARKOUR_NONE,
    PARKOUR_LEDGE_MANTLE,
    PARKOUR_VAULT,
    PARKOUR_WALL_RUN_LEFT,
    PARKOUR_WALL_RUN_RIGHT,
    ParkourConfig,
    ParkourProbeResult,
    ParkourTrajectorySample,
    ParkourSolver,
)
from flint.traversal.plugin import (
    TraversalIntent,
    TraversalStateResource,
    TraversalPlugin,
    register_traversal_components,
    register_traversal_codecs,
)
