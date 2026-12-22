"""Render front, side and back views from fixed cameras under two lighting setups."""
from std.sys import argv
from flint.assets.image import write_png
from flint.core.math import Vec3
from flint.sketch import Stage3D


def main() raises:
    var a = argv()
    var center = Vec3(
        Float32(Float64(String(a[3]))),
        Float32(Float64(String(a[4]))),
        Float32(Float64(String(a[5]))),
    )
    var radius = Float32(Float64(String(a[6])))
    var stage = Stage3D(
        "material_review",
        width=384,
        height=384,
        mood="overcast_studio",
        headless=True,
    )
    if stage.load_model(String(a[1])) < 0:
        raise Error("Could not load review GLB")
    stage.set_background(Vec3(0.22, 0.22, 0.22))
    stage.set_environment_intensity(1.45)
    stage.set_exposure(1.65)
    for light in range(2):
        stage.sun(
            Float32(-30 if light == 0 else 80),
            Float32(38 if light == 0 else 15),
            Vec3(1, 0.98, 0.95),
            3,
        )
        for view in range(3):
            var offset = Vec3(0, 0.15, 1) if view == 0 else (
                Vec3(1, 0.15, 0) if view == 1 else Vec3(0, 0.15, -1)
            )
            stage.set_camera(center + offset * radius * 3.1, center, 42)
            var frame = stage.capture_pixels()
            var pixels = frame[1].copy()
            if not frame[0] or not write_png(
                String(a[2])
                + "/"
                + String(light)
                + "-"
                + String(view)
                + ".png",
                pixels,
                frame[2],
                frame[3],
                stamped=False,
            ):
                raise Error("Could not save relighting review")
