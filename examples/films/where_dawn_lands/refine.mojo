"""Fit a shared crown, pigment and per-shot camera against measured views."""
from std.sys import argv
from std.math import sqrt, abs, max, min
from flint.assets.glb_native import load_native_glb
from flint.assets.image import decode_png, NativeImage
from flint.assets.model import NativeModel, NativeMesh
from flint.platform.os import read_bytes, write_bytes
from flint.render.qa_score import score_silhouette_masks, QaRoi
from flint.render.unrender_fit import rank_image_residuals, fit_light_basis_nnls
from main import Scene
from performance import actor, pose
from shots import camera_cut, orb_center
from correspondence import adjust_camera, adjust_shape, track_camera, anchor
from capture import measurements
from flint.core.math import Vec3


def view(
    mut model: NativeModel,
    params: List[Float32],
    frame: Int,
    photo: NativeImage,
    track: List[Float32],
    surprise: NativeImage,
    worried: NativeImage,
    report: Bool,
) -> Float32:
    var t = Float32(frame) / 24
    var w = pose(model, t)
    var sc = Scene(480, t)
    _ = camera_cut(sc, t, w, orb_center(t, w))
    track_camera(sc, w, track, frame)
    adjust_camera(sc, params, frame)
    actor(sc, model, w, surprise, worried, True)
    var a = List[UInt8]()
    var b = List[UInt8]()
    var actual = List[UInt8]()
    var target = List[UInt8]()
    var intensities = List[Float32]()
    var reference = List[Float32]()
    var left = Int(165 if frame < 145 else (156 if frame < 231 else 162))
    var h = Int(131 if frame < 145 else (108 if frame < 231 else 125))
    for y in range(h):
        for x in range(left, left + 144):
            var k = y * 480 + x
            var c = sc.color[k]
            var p = photo.pixels[4 * y * photo.width + 4 * x]
            var r = Float32((p >> 16) & 255)
            var g = Float32((p >> 8) & 255)
            var blue = Float32(p & 255)
            var src = r > g * 1.135 and r > 89 and g > blue * 1.12 and g > 31
            var dst = sc.depth[k] > 0
            a.append(UInt8(dst))
            b.append(UInt8(src))
            if src and dst:
                intensities.append(c.y / 255)
                reference.append(g / 255)
            var ref_color = Vec3(r, g, blue) if src else Vec3()
            actual.append(UInt8(min(Float32(255), max(Float32(0), c.x))))
            actual.append(UInt8(min(Float32(255), max(Float32(0), c.y))))
            actual.append(UInt8(min(Float32(255), max(Float32(0), c.z))))
            actual.append(255)
            target.append(UInt8(ref_color.x))
            target.append(UInt8(ref_color.y))
            target.append(UInt8(ref_color.z))
            target.append(255)
    var qa = score_silhouette_masks(a, b, 144, h, List[QaRoi]())
    var residual = rank_image_residuals(actual, target, 144, h)
    var error = Float32(0)
    var k = frame * 12 + 8
    if track[k] > 0:
        var e = sc.project(anchor(w, Vec3(0.148, 0.129, -0.094)))
        var chin = sc.project(anchor(w, Vec3(0.119, -0.061, 0)))
        error = (
            abs(e.x - track[k] / 4)
            + abs(e.y - track[k + 1] / 4)
            + abs(chin.x - track[k + 2] / 4)
            + abs(chin.y - track[k + 3] / 4)
        )
    var cost = 1 - qa.global_silhouette.iou_pct / 100 + residual.global_rmse + 0.003 * error
    if report:
        var bases = List[List[Float32]]()
        bases.append(intensities^)
        var light = fit_light_basis_nnls(bases, reference)
        print(
            frame,
            "IoU%",
            qa.global_silhouette.iou_pct,
            "RMSE",
            residual.global_rmse,
            "landmark L1",
            error,
            "gain",
            light.weights[0],
            "loss",
            cost,
        )
    return cost


def main() raises:
    var args = argv()
    if len(args) != 4 and len(args) != 5:
        raise Error("Usage: refine unfitted.glb source_frames output.txt")
    var model = load_native_glb(String(args[1]))
    var base = model.meshes[5].copy()
    var track = measurements()
    var surprise = decode_png(read_bytes("examples/films/where_dawn_lands/surprise.png"), 2048)
    var worried = decode_png(read_bytes("examples/films/where_dawn_lands/worried.png"), 2048)
    var frames: List[Int] = [136, 212, 900]
    var photos = List[NativeImage]()
    for n in frames:
        var photo = decode_png(read_bytes(String(args[2]) + "/0" + String(n) + ".png"), 2048)
        if photo.width != 1920 or photo.height != 1080:
            raise Error("Reference frame must be 1920 by 1080")
        photos.append(photo^)
    var params = List[Float32](length=12, fill=0)
    var step: List[Float32] = [
        0.012,
        0.046,
        0.049,
        0.032,
        0.032,
        0.054,
        0.032,
        0.032,
        0.054,
        0.032,
        0.032,
        0.054,
    ]
    var costs = List[Float32]()
    for j in range(3):
        costs.append(view(model, params, frames[j], photos[j], track, surprise, worried, True))
    for epoch in range(3):
        for i in range(12):
            var origin = params[i]
            var best = origin
            for s in range(2):
                params[i] = origin + step[i] * Float32(2 * s - 1)
                model.meshes[5] = base.copy()
                adjust_shape(model, params)
                var trial = costs.copy()
                for j in range(3):
                    if i < 3 or j == i // 3 - 1:
                        trial[j] = view(
                            model, params, frames[j], photos[j], track, surprise, worried, False
                        )
                if trial[0] + trial[1] + trial[2] < costs[0] + costs[1] + costs[2]:
                    best = params[i]
                    costs = trial^
            params[i] = best
            step[i] *= 0.5
        print("iteration", epoch + 1, "loss", costs[0] + costs[1] + costs[2])
    model.meshes[5] = base.copy()
    adjust_shape(model, params)
    for j in range(3):
        _ = view(model, params, frames[j], photos[j], track, surprise, worried, True)
    if len(args) == 5 and String(args[4]) == "--check":
        var more: List[Int] = [132, 138, 210, 216, 894, 906]
        var losses = List[Float32](length=2, fill=0)
        for n in more:
            var photo = decode_png(read_bytes(String(args[2]) + "/0" + String(n) + ".png"), 2048)
            if photo.width != 1920 or photo.height != 1080:
                raise Error("Missing validation capture")
            for i in range(2):
                var choice = List[Float32](length=12, fill=0)
                if i == 1:
                    choice = params.copy()
                model.meshes[5] = base.copy()
                adjust_shape(model, choice)
                losses[i] += view(model, choice, n, photo, track, surprise, worried, True)
        print("extra frames mean loss", losses[0] / 6, losses[1] / 6)
        if losses[1] >= losses[0]:
            raise Error("Aggregate fit did not improve on neighboring frames")
    var data = List[UInt8]()
    for p in params:
        var literal = String(p) + "\n"
        for ch in literal.as_bytes():
            data.append(ch)
    if not write_bytes(String(args[3]), data):
        raise Error("Failed to write calibration")
