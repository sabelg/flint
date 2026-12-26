"""Open the brass housing to inspect a ceramic core."""
from flint.core.math import Vec3
from flint.procedural.shapes import box, cylinder, sphere
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D


def main():
    var stage = Stage3D("Inspection window")
    stage.set_camera(Vec3(-1.1, 0.85, 7.2), Vec3(), 38)
    stage.set_background(Vec3(0.03, 0.04, 0.05))
    var shell = stage.group("Housing")
    var cover = stage.group("Cover", parent=shell)
    var brass = mat_pbr(Vec3(0.76, 0.41, 0.10), roughness=0.38, metallic=0.3)
    _ = stage.add(box(1.9, 1.6, 0.12, bevel=0.04), brass, pos=Vec3(0, 0, 0.64), parent=cover)
    for x in range(2):
        for y in range(2):
            _ = stage.add(cylinder(0.043, 0.043, 0.025, segs=6), brass, parent=cover,
                          pos=Vec3(Float32(x)*1.62-0.81, Float32(y)*1.32-0.66, 0.71), rot_deg=Vec3(90,0,0))
    _ = stage.add(sphere(0.62, segs=48), mat_pbr(Vec3(0.02, 0.54, 0.55)), name="Core")
    stage.run()
