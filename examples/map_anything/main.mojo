"""Cameras and a point cloud from a few photos of one place, with the published MapAnything model.

    map_anything model.safetensors out.ply photo.jpg[=focal] photo2.jpg[=focal] ...

`focal` is the focal length in pixels of that photo, if it is known; it makes the cameras better. The model file
(`facebook/map-anything-apache`, Apache-2.0, 4.9 GB) is not part of Flint. Photos should overlap and be taken in one place: from pictures
of different places, even of the same car, it finds wrong cameras without saying so.
"""

from std.collections import List
from std.sys import argv
from std.time import perf_counter_ns

from flint.ml.depth.image import load_rgb
from flint.ml.map_anything import Fit, MapAnything, MapView, best_size, fit_photo
from flint.ml.map_anything_geom import export_pointcloud_ply
from flint.ml.map_anything_net import scene_from_answer


def main() raises:
    if len(argv()) < 4:
        print("map_anything model.safetensors out.ply photo.jpg[=focal] ...")
        return
    var files = List[String]()
    var focal = List[Float64]()
    var ws = List[Int]()
    var hs = List[Int]()
    for i in range(3, len(argv())):
        var q = String(argv()[i]).split("=")
        files.append(String(q[0]))
        focal.append(atof(String(q[1])) if len(q) > 1 else 0.0)
        var p = load_rgb(files[len(files) - 1])
        ws.append(p.w)
        hs.append(p.h)
    var size = best_size(ws, hs)
    var h = size[0]
    var w = size[1]
    var fits = List[Fit]()
    var views = List[MapView]()
    var colors = List[List[Float32]]()
    for i in range(len(files)):
        var f = fit_photo(load_rgb(files[i]), h, w)
        var v = MapView(f.pixels.copy())
        if focal[i] > 0.0:
            v.lens = f.lens_in(focal[i], focal[i], 0.5 * Float64(ws[i]), 0.5 * Float64(hs[i]), h, w)
        views.append(v^)
        var c = List[Float32](capacity=3 * h * w)
        var mean: List[Float32] = [0.485, 0.456, 0.406]
        var std: List[Float32] = [0.229, 0.224, 0.225]
        for k in range(3 * h * w):
            c.append(f.pixels[k] * std[k // (h * w)] + mean[k // (h * w)])
        colors.append(c^)
        fits.append(f^)
    var net = MapAnything(String(argv()[1]))
    var t0 = perf_counter_ns()
    var r = net.run(views, h, w)
    print(len(files), "photos at", w, "x", h, "in", Float64(perf_counter_ns() - t0) / 1.0e9, "s")
    for i in range(len(files)):
        ref p = r.pose[i]
        var l = fits[i].lens_out(r.lens[i])
        print(files[i], " place", p.tx, p.ty, p.tz, " turn", p.qx, p.qy, p.qz, p.qw, " focal", l[0], l[1])
    with open(String(argv()[2]), "w") as f:
        f.write(export_pointcloud_ply(scene_from_answer(r).to_sfm_scene(colors, 3, True)))
    print("points in", argv()[2])
