"""Workbench blueprint, shapes and lumber yields from the Biomes content snapshot.

Blueprint 7539420629350159, from ill-inc/biomes-game at 669da235:
src/shared/asset_defs/gen/blueprint_data.json. The group tensor's blocks
and isomorphisms contain the three occupied cells below. Terrain and shape
IDs use the upstream registries. Recipe counts come from the 2026-05-16
snapshot's Bikkie tray. Original content license is in art/LICENSE-Biomes.txt.
"""

comptime WORKBENCH_LENGTH = 3
comptime LUMBER_YIELD = 4


def workbench_block(x: Int, y: Int, z: Int) -> Int:
    """Canonical material for this local blueprint cell; zero means empty."""
    if x == 0 and y == 0 and 0 <= z < WORKBENCH_LENGTH:
        return 3  # Oak log
    return 0


def workbench_shape(x: Int, y: Int, z: Int) -> Int:
    """Biomes isomorphism ID at this local blueprint cell."""
    if workbench_block(x, y, z) == 0:
        return 0
    if z == 0:
        return 235
    if z == 2:
        return 238
    return 64


def lumber_for_log(block: Int) -> Int:
    """Output terrain ID for crafting one log at a Workbench, or zero."""
    if block == 3:
        return 31  # Oak
    if block == 12:
        return 16  # Birch
    if block == 14:
        return 34  # Rubber
    if block == 78:
        return 83  # Sakura
    return 0


def is_log(block: Int) -> Bool:
    """Terrain items with isLog in the snapshot, including palm and stripped logs."""
    return lumber_for_log(block) != 0 or block == 71 or block == 73 or block == 75 or block == 84


def workbench_matches(z: Int, block: Int, shape: Int) -> Bool:
    """Match log family and equivalent geometry for this cell, as in Biomes."""
    if not is_log(block):
        return False
    # gen/isomorphisms.json reduces these orientations to identical geometry.
    if z == 0:
        return shape == 228 or shape == 229 or shape == 234 or shape == 235
    if z == 2:
        return shape == 224 or shape == 225 or shape == 238 or shape == 239
    return z == 1 and 0 <= shape < 128


def workbench_microvoxel(z: Int, x8: Int, y8: Int, z8: Int) -> Bool:
    """Exact occupancy within each cell on the upstream 8×8×8 shape grid."""
    if not (0 <= x8 < 8 and 0 <= y8 < 8 and 0 <= z8 < 8):
        return False
    if z == 0:
        return y8 >= 4 or z8 >= 4
    if z == 2:
        return y8 >= 4 or z8 < 4
    return z == 1
