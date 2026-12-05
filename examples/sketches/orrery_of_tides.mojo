"""A kinetic sculpture of copper meridians traveling around a blue porcelain knot."""
from flint.core.math import Vec3
from flint.procedural.shapes import sphere, torus, torus_knot
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D


def turn(mut stage: Stage3D, dt: Float32):
    _ = dt
    var angle = stage.time_sec * 90
    stage.set_rot(stage.find("heart"), Vec3(18, angle, -18))
    for i in range(3):
        var sign = Float32(1) if i != 1 else Float32(-1)
        stage.set_rot(stage.find("orbit " + String(i)), Vec3(36 + 23*Float32(i), sign*angle + 60*Float32(i), 17))


def main():
    var stage = Stage3D("Orrery of Tides", width=800, height=640, mood="void_gallery")
    var copper = mat_pbr(Vec3(0.82, 0.35, 0.11), roughness=0.26, metallic=0.70)
    var ivory = mat_pbr(Vec3(0.92, 0.76, 0.53), roughness=0.27)
    var jade = mat_pbr(Vec3(0.04, 0.46, 0.43), roughness=0.23, metallic=0.32)
    var heart = stage.group("heart")
    _ = stage.add(torus_knot(2, 3, 0.73, 0.19, segs=144, sides=18), jade, parent=heart)
    for i in range(3):
        var orbit = stage.group("orbit " + String(i))
        var radius = 1.56 + 0.16*Float32(i)
        _ = stage.add(torus(radius, 0.022, segs=128, sides=8), copper, parent=orbit)
        _ = stage.add(sphere(0.084 + Float32(i)*0.017, segs=20), ivory, pos=Vec3(radius, 0, 0), parent=orbit)
        _ = stage.add(sphere(0.049, segs=16), copper, pos=Vec3(-radius, 0, 0), parent=orbit)
    stage.set_background(Vec3(0.015, 0.037, 0.043))
    stage.set_camera(Vec3(1.2, 0.85, 5.8), Vec3(), fov_deg=44)
    turn(stage, 0)
    stage.on_frame(turn)
    stage.run()
