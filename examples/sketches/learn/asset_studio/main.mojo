"""An empty floor for arranging measured assets from the gallery shelf."""
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D

def main() raises:
    var stage = Stage3D("Asset studio", mood="overcast_studio")
    stage.set_background(Vec3(.1, .17, .16))
    stage.sun(28, 42, Vec3(1, .91, .76), 2.4)
    _ = stage.add(box(8, .12, 8), mat_pbr(Vec3(.22, .29, .27), roughness=.8), Vec3(0, -.06, 0), name="Studio floor")
    stage.set_camera(Vec3(2.5, 1.8, -3.2), Vec3(0, .45, 0), 38)
    stage.run()
