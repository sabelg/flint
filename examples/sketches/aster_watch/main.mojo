"""Aster Watch. All scenery and animated assemblies are authored in Blender."""
from flint.core.math import Vec3
from flint.sketch import Stage3D

comptime ASSETS = "examples/sketches/aster_watch/assets/"


def place(mut stage: Stage3D, name: String, at: Vec3) raises:
    var root = stage.load_model(ASSETS + name + ".glb")
    if root < 0:
        raise Error("Could not load " + name)
    _ = stage.set_name(root, name)
    stage.set_pos(root, at)


def main() raises:
    var stage = Stage3D("Aster Watch", width=1280, height=720, mood="overcast_studio")
    stage.set_background(Vec3(.043, .068, .16))
    stage.set_environment_intensity(1.5)
    stage.set_exposure(1.45)
    stage.sun(azimuth_deg=-42, elevation_deg=42, color=Vec3(.6, .72, 1), intensity=2.15)
    place(stage, "Watch", Vec3())
    place(stage, "Crown", Vec3(0, 33, -5))
    place(stage, "Orrery", Vec3(0, 9.6, -5))
    place(stage, "Ember", Vec3(0, 9.6, -5))
    _ = stage.point_light(Vec3(0, 9.6, -5), Vec3(1, .41, .09), intensity=125, radius=15)
    for i in range(7):
        _ = stage.point_light(
            Vec3(0, 8.4, 5 + Float32(i)*8), Vec3(1, .48, .17), intensity=28, radius=8
        )
    stage.set_camera(Vec3(24, 14, 65), Vec3(0, 15, 0), fov_deg=47)
    stage.run()
