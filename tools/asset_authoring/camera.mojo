"""Capture an imported GLB or Gaussian cloud from a supplied Flint camera."""
from std.sys import argv
from flint.assets.image import write_png
from flint.core.math import Vec3
from flint.sketch import Stage3D


def main() raises:
    var a = argv()
    var w = Int(String(a[4]))
    var h = Int(String(a[5]))
    var mesh = String(a[1]) == "mesh"
    var stage = Stage3D("authoring_review", width=w, height=h,
                        mood="overcast_studio" if mesh else "void_gallery", headless=True)
    var path = String(a[2])
    var handle = stage.load_model(path) if mesh else stage.load_splats(path)
    if handle < 0:
        raise Error("Flint could not load the candidate")
    var eye = Vec3(Float32(Float64(String(a[6]))), Float32(Float64(String(a[7]))), Float32(Float64(String(a[8]))))
    var target = Vec3(Float32(Float64(String(a[9]))), Float32(Float64(String(a[10]))), Float32(Float64(String(a[11]))))
    stage.set_camera(eye, target, Float32(Float64(String(a[12]))))
    var frame = stage.capture_pixels()
    if not frame[0] or frame[2] != w or frame[3] != h:
        raise Error("camera capture failed")
    var pixels = frame[1].copy()
    if not write_png(String(a[3]), pixels, w, h, stamped=False):
        raise Error("could not save camera capture")
