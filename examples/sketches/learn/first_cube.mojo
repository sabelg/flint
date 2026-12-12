"""Orbit with the mouse. Adjust spin in the F6 panel."""
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D


def animate(mut stage: Stage3D, dt: Float32):
    var cube = stage.find("cube")
    var angle = stage.state_get("angle") + dt * stage.tweak_get("spin")
    stage.state_set("angle", angle)
    stage.set_rot(cube, Vec3(0, angle, 0))


def main():
    var stage = Stage3D("First cube", mood="overcast_studio")
    var coral = mat_pbr(Vec3(0.85, 0.19, 0.08), roughness=0.4)
    _ = stage.add(box(1, 1, 1, bevel=0.04), coral, name="cube")
    _ = stage.tweak_number("spin", 45, -180, 180, 1)
    stage.set_camera(Vec3(2, 1.5, 3), Vec3())
    stage.on_frame(animate)
    stage.run()
