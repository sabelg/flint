"""Bounded recipe adapters for Flint's native profile mesh generators."""
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.procedural.loft_bevel import (
    _has_self_intersection_2d,
    _signed_area_2d_f64,
    extrude_profile_beveled,
    sweep_profile_rmf,
)
from flint.procedural.model_recipe import _number
from flint.procedural.shapes import lathe


def _integer(word: String, low: Int, high: Int) raises -> Int:
    var n = 0
    if word.byte_length() == 0:
        raise Error("expected an integer")
    for b in word.as_bytes():
        if b < 48 or b > 57:
            raise Error("expected an unsigned integer, got '" + word + "'")
        n = 10 * n + Int(b - 48)
        if n > high:
            raise Error("value must be between " + String(low) + " and " + String(high))
    if n < low:
        raise Error("value must be between " + String(low) + " and " + String(high))
    return n


def _point(words: List[String], i: Int) raises -> Vec3:
    return Vec3(_number(words[i]), _number(words[i + 1]), _number(words[i + 2]))


def _profile(words: List[String], first: Int, end: Int, polygon: Bool) raises -> List[Vec2]:
    var minimum = 3 if polygon else 2
    var size = end - first
    if size % 2 or size < minimum * 2 or size > 256:
        raise Error("profile expects " + String(minimum) + "..128 pairs")
    var pts = List[Vec2]()
    for i in range(first, end, 2):
        var p = Vec2(_number(words[i]), _number(words[i + 1]))
        if pts and (p - pts[len(pts) - 1]).length_squared() <= Float32(1e-12):
            raise Error("duplicate consecutive profile point")
        pts.append(p)
    if polygon:
        if (pts[0] - pts[len(pts) - 1]).length_squared() <= Float32(1e-12):
            raise Error("polygon closes automatically; omit the repeated endpoint")
        if abs(_signed_area_2d_f64(pts)) <= 1e-10 or _has_self_intersection_2d(pts):
            raise Error("expected a simple polygon with positive area magnitude")
    return pts^


def build_profile_mesh(words: List[String]) raises -> NativeMesh:
    ref kind = words[0]
    if kind == "lathe":
        if len(words) < 6:
            raise Error("lathe SEGMENTS R Y R Y ...")
        var segs = _integer(words[1], 3, 256)
        var profile = _profile(words, 2, len(words), False)
        for point in profile:
            if point.x < 0:
                raise Error("lathe radii must be nonnegative")
        return lathe(profile, segs)
    if kind == "extrude":
        if len(words) < 10:
            raise Error("extrude HEIGHT FILLET CHAMFER X Z X Z X Z ...")
        var h = _number(words[1])
        var fillet = _number(words[2])
        var chamfer = _number(words[3])
        if h <= 0 or fillet < 0 or chamfer < 0:
            raise Error("extrude requires positive height and nonnegative fillet/chamfer")
        return extrude_profile_beveled(_profile(words, 4, len(words), True), h, fillet, chamfer)
    var sep = 1
    while sep < len(words) and words[sep] != "path" and words[sep] != "loop":
        sep += 1
    if sep == len(words):
        raise Error("sweep requires a profile followed by path or loop and XYZ triples")
    var profile = _profile(words, 1, sep, True)
    var closed = words[sep] == "loop"
    var n = len(words) - sep - 1
    if n % 3 or n < (9 if closed else 6) or n > 3 * 256:
        raise Error("sweep path expects 2..256 XYZ triples (at least 3 for a loop)")
    var path = List[Vec3]()
    for i in range(sep + 1, len(words), 3):
        var point = _point(words, i)
        if path and (point - path[len(path) - 1]).length_squared() <= Float32(1e-12):
            raise Error("duplicate consecutive path point")
        path.append(point)
    if closed and (path[0] - path[len(path) - 1]).length_squared() <= Float32(1e-12):
        raise Error("loop closes automatically; omit the repeated endpoint")
    return sweep_profile_rmf(path, profile, closed_loop=closed, cap_ends=not closed)
