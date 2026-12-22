"""Opt-in Tearable Cloth & Rope Physics Kit for Guest Sketches (`flint.sketch.kits.physics`).

Provides `add_cloth`, `update_cloth`, `add_rope`, `update_rope`, and `add_xpbd_*`/`update_xpbd_*`
over `flint.sketch.guest.Stage3D` without importing `flint.physics.*` into core guest `.so` builds.
"""
from flint.core.serial import BlobWriter
from flint.physics.plugin import TearableClothComponent, TearableRopeComponent
from flint.render.stage_material import StageMaterial
from flint.sketch.guest import Stage3D as GuestStage3D


def add_cloth(
    mut stage: GuestStage3D,
    cloth: TearableClothComponent,
    mat: StageMaterial,
    parent: Int = -1,
    cast_shadows: Bool = True,
    name: String = "tearable_cloth",
) -> Int:
    if len(cloth.cloth.position) < 3:
        return -1
    var bw = BlobWriter()
    cloth.write_bin(bw)
    if len(bw.data) == 0:
        return -1
    return stage._v6_add_cloth_bytes(bw.data, mat, parent=parent, cast_shadows=cast_shadows, name=name)


def update_cloth(mut stage: GuestStage3D, handle: Int, cloth: TearableClothComponent) -> Bool:
    if len(cloth.cloth.position) < 3:
        return False
    var bw = BlobWriter()
    cloth.write_bin(bw)
    if len(bw.data) == 0:
        return False
    return stage._v6_update_cloth_bytes(handle, bw.data)


def add_rope(
    mut stage: GuestStage3D,
    rope: TearableRopeComponent,
    mat: StageMaterial,
    sides: Int = 6,
    parent: Int = -1,
    cast_shadows: Bool = True,
    name: String = "tearable_rope",
) -> Int:
    if len(rope.rope.position) < 2:
        return -1
    var bw = BlobWriter()
    rope.write_bin(bw)
    if len(bw.data) == 0:
        return -1
    return stage._v6_add_rope_bytes(
        bw.data, mat, sides=sides, parent=parent, cast_shadows=cast_shadows, name=name
    )


def update_rope(mut stage: GuestStage3D, handle: Int, rope: TearableRopeComponent, sides: Int = 6) -> Bool:
    if len(rope.rope.position) < 2:
        return False
    var bw = BlobWriter()
    rope.write_bin(bw)
    if len(bw.data) == 0:
        return False
    return stage._v6_update_rope_bytes(handle, bw.data, sides=sides)


def add_xpbd_cloth(
    mut stage: GuestStage3D,
    cloth: TearableClothComponent,
    mat: StageMaterial,
    parent: Int = -1,
    cast_shadows: Bool = True,
    name: String = "xpbd_cloth",
) -> Int:
    return add_cloth(stage, cloth, mat, parent=parent, cast_shadows=cast_shadows, name=name)


def update_xpbd_cloth(mut stage: GuestStage3D, handle: Int, cloth: TearableClothComponent) -> Bool:
    return update_cloth(stage, handle, cloth)


def add_xpbd_rope(
    mut stage: GuestStage3D,
    rope: TearableRopeComponent,
    mat: StageMaterial,
    sides: Int = 6,
    parent: Int = -1,
    cast_shadows: Bool = True,
    name: String = "xpbd_rope",
) -> Int:
    return add_rope(stage, rope, mat, sides=sides, parent=parent, cast_shadows=cast_shadows, name=name)


def update_xpbd_rope(mut stage: GuestStage3D, handle: Int, rope: TearableRopeComponent, sides: Int = 6) -> Bool:
    return update_rope(stage, handle, rope, sides=sides)
