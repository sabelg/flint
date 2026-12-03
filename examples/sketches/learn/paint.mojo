"""The palette used by miniature_car.mojo. Edit a colour while the sketch is open."""
from flint.core.math import Vec3
from flint.procedural.textures import mat_clearcoat
from flint.sketch import StageMaterial


def paint(blue: Bool) -> StageMaterial:
    var color = Vec3(0.035, 0.33, 0.73) if blue else Vec3(0.92, 0.16, 0.055)
    return mat_clearcoat(color, roughness=0.22)
