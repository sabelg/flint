"""The published MapAnything model against numbers from the original code (float32, three made-up 126 x 98 pictures), without known cameras
and with one, two and three of them known.

Needs the model file: FLINT_MAPANYTHING, or ~/flint-models/map-anything-apache/model.safetensors. Without it only the photo fitting
and the refusal of the stand-in are tested, and it says so.
"""

from std.collections import List
from std.math import abs, sqrt
from std.os import getenv
from std.os.path import exists
from std.testing import assert_true

from flint.ml.depth.image import Rgb8
from flint.ml.map_anything import MapAnything, MapView, best_size, fit_photo
from flint.ml.map_anything_geom import MaIntrinsics, MaPose, canonicalize_poses_to_view0, normalize_depth_non_zero, normalize_pose_translations
from flint.ml.map_anything_net import MapAnythingConfig, MapAnythingModel, scene_from_answer

comptime H = 98
comptime W = 126


def picture(s: Int) -> List[Float32]:
    var o = List[Float32](capacity=3 * H * W)
    for c in range(3):
        for y in range(H):
            for x in range(W):
                o.append(Float32((x * 7 + y * 13 + s * 29 + c * 17 + (x * y) // 9) % 64) / 32.0 - 1.0)
    return o^


def near(a: Float32, b: Float32, by: Float32, what: String) raises:
    assert_true(abs(a - b) <= by, what + ": " + String(a) + " instead of " + String(b))


def test_fit() raises:
    var s = best_size([2250, 2250], [3000, 3000])
    assert_true(s[0] == 518 and s[1] == 392, "size for upright phone photos")
    # a photo wider than the frame: a bright dot must land where the lens conversion says
    var p = Rgb8(400, 200)
    for y in range(80, 88):
        for x in range(300, 308):
            for k in range(3):
                p.rgb[(y * 400 + x) * 3 + k] = 255
    var f = fit_photo(p, 140, 140)
    var at = 0
    for i in range(140 * 140):
        # the gray border is brighter than black, so look inside the photo only
        if i // 140 >= 36 and i // 140 < 104 and f.pixels[i] > f.pixels[at if at > 0 else 40 * 140]:
            at = i
    var k = f.lens_in(500.0, 500.0, 304.0, 84.0, 140, 140)
    assert_true(abs(Float64(at % 140) - Float64(k.cx)) < 1.6 and abs(Float64(at // 140) - Float64(k.cy)) < 1.6, "dot at " + String(at % 140) + "," + String(at // 140) + ", lens says " + String(k.cx) + "," + String(k.cy))
    var back = f.lens_out(k)
    assert_true(abs(back[0] - 500.0) < 0.01 and abs(back[2] - 304.0) < 0.01 and abs(back[3] - 84.0) < 0.01, "lens there and back")


def test_stand_in_refuses() raises:
    var m = MapAnythingModel(MapAnythingConfig(14, 64, 4, 1, 2, 2))
    var refused = False
    try:
        _ = m.load_safetensors("model.safetensors")
    except:
        refused = True
    assert_true(refused, "the stand-in must not take the real file")


def test_real(path: String) raises:
    var net = MapAnything(path)
    var views = List[MapView]()
    for s in range(3):
        var v = MapView(picture(s))
        if s != 1:
            v.lens = MaIntrinsics(110.0, 112.0, 62.5, 48.5, W, H)
        views.append(v^)
    var r = net.run(views, H, W)
    var q: List[Float32] = [0.000584, -0.000441, 0.000127, -1.0, 0.001723, 0.024096, -0.012442, -0.999631, -0.008859, -0.002858, -0.033838, -0.999384]
    var t: List[Float32] = [-0.003458, -0.004092, 0.016002, 0.203574, -0.035133, 0.072657, 0.030482, 0.057426, 0.006514]
    var far: List[Float32] = [3.811149, 3.826576, 3.880607, 3.723023, 3.742002, 3.826544, 3.624029, 3.684898, 3.765465,
        3.792988, 3.758456, 3.817362, 3.703571, 3.692826, 3.783031, 3.610009, 3.662676, 3.748927,
        3.85913, 3.862615, 3.919638, 3.769428, 3.763402, 3.831821, 3.658385, 3.704368, 3.784508]
    near(r.scale, 1.991782, 0.001, "scale")
    for i in range(3):
        ref p = r.pose[i]
        var a: List[Float32] = [p.qx, p.qy, p.qz, p.qw]
        for k in range(4):
            near(a[k], q[i * 4 + k], 0.0005, "turn of photo " + String(i))
        var b: List[Float32] = [p.tx, p.ty, p.tz]
        for k in range(3):
            near(b[k], t[i * 3 + k], 0.001, "place of photo " + String(i))
        for y in range(3):
            for x in range(3):
                near(r.far[i][y * 40 * W + x * 50], far[i * 9 + y * 3 + x], 0.004, "distance in photo " + String(i))
    near(r.lens[1].fx, 246.580933, 0.5, "lens found")
    near(r.lens[1].fy, 210.342789, 0.5, "lens found")
    var scene = scene_from_answer(r, False, 0.0)
    assert_true(len(scene.views) == 3 and scene.views[0].mask[0] == 1, "scene")
    var refused = False
    try:
        _ = net.run(views, 100, W)
    except:
        refused = True
    assert_true(refused, "sizes that are not multiples of 14 must be refused")


def known_camera(i: Int) -> MaPose:
    var q: List[Float32] = [0.1, 0.7, 0.1, 0.7, 0.1, 0.5, -0.1, 0.8, 0.05, 0.9, 0.1, 0.4]
    var t: List[Float32] = [3.37, 1.41, -4.93, 5.11, 1.52, 1.27, -0.71, 1.33, -6.03]
    var n = sqrt(q[i * 4] * q[i * 4] + q[i * 4 + 1] * q[i * 4 + 1] + q[i * 4 + 2] * q[i * 4 + 2] + q[i * 4 + 3] * q[i * 4 + 3])
    return MaPose(q[i * 4] / n, q[i * 4 + 1] / n, q[i * 4 + 2] / n, q[i * 4 + 3] / n, t[i * 3], t[i * 3 + 1], t[i * 3 + 2])


def test_scaling() raises:
    """The first camera, and photos that borrow its place, must count as no distance at all, whatever the rounding."""
    var c = canonicalize_poses_to_view0([known_camera(0), known_camera(0), known_camera(2)])
    assert_true(c[0].tx == 0.0 and c[0].ty == 0.0 and c[0].tz == 0.0 and c[1].tx == 0.0 and c[1].tz == 0.0, "first place is not exactly zero")
    near(normalize_pose_translations(c)[1], 4.2263, 0.001, "mean distance of the known cameras")
    assert_true(normalize_pose_translations(canonicalize_poses_to_view0([known_camera(0)]))[1] < 1.0e-6, "one known camera has no scale")
    assert_true(normalize_depth_non_zero([0.0, 0.0])[1] < 1.0e-6, "no known distance has no scale")


def refuses(mut net: MapAnything, views: List[MapView], what: String) raises:
    var refused = False
    try:
        _ = net.run(views, H, W, False)
    except:
        refused = True
    assert_true(refused, "not refused: " + what)


def test_known(path: String) raises:
    var net = MapAnything(path)
    var scale: List[Float32] = [2.028797, 2.3547, 2.817437]
    var q: List[Float32] = [0.00011, -0.000361, -0.0001, -1.0, -0.015837, 0.038865, -0.014461, -0.999014, -0.019449, 0.001821, -0.030006, -0.999359,
        -5.4e-05, 5e-05, 1.2e-05, -1.0, -0.019325, 0.002655, -0.041237, -0.998959, -0.016879, -0.357617, 0.015401, -0.933589,
        -8.1e-05, 3e-05, 2.8e-05, -1.0, -0.117971, 0.239351, 0.133394, -0.954463, -0.017978, -0.358408, 0.019864, -0.933181]
    var t: List[Float32] = [-0.002332, -0.000629, 0.007182, 0.341001, 0.072652, -0.063685, 0.068735, 0.087907, 0.005994,
        0.000254, 0.001004, 0.004808, 0.090213, 0.074255, -0.562068, 1.015577, -0.352456, -3.868567,
        5.4e-05, 0.001258, 0.006945, -5.627484, 1.747922, 1.638643, 0.96148, -0.349363, -3.767609]
    var names: List[String] = ["one known", "two known", "all known"]
    for c in range(3):
        var views = List[MapView]()
        for s in range(3):
            var v = MapView(picture(s))
            v.lens = MaIntrinsics(110.0, 112.0, 62.5, 48.5, W, H)
            if s == 0 or c == 2 or (c == 1 and s == 2):
                v.pose = known_camera(s)
            views.append(v^)
        var r = net.run(views, H, W, False)
        near(r.scale, scale[c], 0.002, names[c] + ", scale")
        for i in range(3):
            ref p = r.pose[i]
            var a: List[Float32] = [p.qx, p.qy, p.qz, p.qw]
            for k in range(4):
                near(a[k], q[c * 12 + i * 4 + k], 0.001, names[c] + ", turn of photo " + String(i))
            var b: List[Float32] = [p.tx, p.ty, p.tz]
            for k in range(3):
                near(b[k], t[c * 9 + i * 3 + k], 0.005, names[c] + ", place of photo " + String(i))
    var bad = List[MapView]()
    bad.append(MapView(picture(0)))
    bad[0].lens = MaIntrinsics(110.0, 112.0, 62.5, 48.5, W + 14, H)
    refuses(net, bad, "a lens for another size")
    bad[0].lens = MaIntrinsics(0.0, 112.0, 62.5, 48.5, W, H)
    refuses(net, bad, "a lens without focal length")
    bad[0].lens = None
    bad[0].pose = known_camera(0)
    bad[0].pose.value().tx = Float32(0.0) / Float32(0.0)
    refuses(net, bad, "a camera whose place is not a number")
    bad[0].pose = None
    bad[0].pixels[5] = Float32(0.0) / Float32(0.0)
    refuses(net, bad, "pixels that are not numbers")
    var late = List[MapView]()
    late.append(MapView(picture(0)))
    late.append(MapView(picture(1)))
    late[1].pose = known_camera(1)
    refuses(net, late, "a known camera without the first photo's")
    late[1].pose = None
    late[1].lens = MaIntrinsics(110.0, 112.0, 62.5, 48.5, W, H)
    var r = net.run(late, H, W, False)
    assert_true(len(r.lens) == 2 and r.lens[0].fx == 0.0 and r.lens[1].fx == 110.0, "lenses must stay with their photos")


def main() raises:
    test_scaling()
    test_fit()
    test_stand_in_refuses()
    print("PASS photo fitting, stand-in refuses the real file")
    var path = getenv("FLINT_MAPANYTHING", getenv("HOME") + "/flint-models/map-anything-apache/model.safetensors")
    if not exists(path):
        print("SKIPPED the comparison with the original: no model file at", path)
        return
    test_real(path)
    test_known(path)
    print("PASS same answers as the original")
