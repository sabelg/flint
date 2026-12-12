"""Same-camera material reference using the truck's actual exterior finishes."""
from flint.core.math import Vec3
from flint.procedural.shapes import sphere
from flint.sketch import Stage3D
from body_finishes import enamel, glazing, grille_chrome


def main() raises:
    var stage = Stage3D("Hilux finish reference", width=640, height=360, mood="void_gallery")
    stage.set_camera(Vec3(0, 0, 6), Vec3(), 38)
    stage.set_background(Vec3(.10, .10, .10))
    if not stage.set_environment_map("examples/sketches/learn/work_light/workshop.hdr"):
        raise Error("Missing workshop panorama")
    stage.set_environment_intensity(1)
    stage.set_exposure(1)
    stage.sun(140, 45, Vec3(1, .94, .85), 1.5)
    _ = stage.add(sphere(.72, 48), enamel(stage), Vec3(1.7, 0, 0), name="Hilux enamel")
    _ = stage.add(sphere(.72, 48), glazing(stage, False), Vec3(), name="Windscreen glazing")
    _ = stage.add(sphere(.72, 48), grille_chrome(), Vec3(-1.7, 0, 0), name="Grille chrome")
    stage.run()
