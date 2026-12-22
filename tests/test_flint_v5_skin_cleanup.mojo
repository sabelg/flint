"""Flint v5 skin clean-up suite (`test_flint_v5_skin_cleanup.mojo`), synthetic meshes only.

  1. A box body on a 3-bone vertical chain plus a detached stick with smeared weights: the stick
     becomes rigid to its dominant bone.
  2. The same stick fused to the body by a thin bridge: the stick + bridge become rigid to the
     bone holding most weight where the bridge meets the body; the band around it blends and
     every row stays normalised with at most 4 influences.
  3. Geodesic leaks: an inverted U (two legs and a pelvis); weight of the right-leg bone on the
     lower left leg is removed while the left leg keeps its own bone.
  4. `principal_axes` / `finalize_weights` basics.
"""
from std.math import abs, sqrt
from std.testing import assert_true, assert_equal
from flint.core.math import Vec3
from flint.anim.skin_cleanup import (
    SkinCleanupConfig, cleanup_skin_weights, principal_axes, finalize_weights, weld_mesh, components_of,
)


def add_box(mut v: List[Float32], mut f: List[Int], lo: Vec3, hi: Vec3, step: Float32):
    """A closed box surface from lo to hi, each face a grid with cells about `step` wide
    (outward winding)."""
    var size = hi - lo
    var nx = max(1, Int(size.x / step + 0.5))
    var ny = max(1, Int(size.y / step + 0.5))
    var nz = max(1, Int(size.z / step + 0.5))
    # faces: axis a fixed at lo or hi; u, v the other two axes
    for axis in range(3):
        for side in range(2):
            var ua = (axis + 1) % 3
            var va = (axis + 2) % 3
            var nu = nx if ua == 0 else (ny if ua == 1 else nz)
            var nv = nx if va == 0 else (ny if va == 1 else nz)
            var base = len(v) // 3
            for j in range(nv + 1):
                for i in range(nu + 1):
                    var p = List[Float32](length=3, fill=0)
                    var lo_l: List[Float32] = [lo.x, lo.y, lo.z]
                    var hi_l: List[Float32] = [hi.x, hi.y, hi.z]
                    p[axis] = hi_l[axis] if side == 1 else lo_l[axis]
                    p[ua] = lo_l[ua] + (hi_l[ua] - lo_l[ua]) * Float32(i) / Float32(nu)
                    p[va] = lo_l[va] + (hi_l[va] - lo_l[va]) * Float32(j) / Float32(nv)
                    v.append(p[0])
                    v.append(p[1])
                    v.append(p[2])
            for j in range(nv):
                for i in range(nu):
                    var a = base + j * (nu + 1) + i
                    var b = a + 1
                    var c = a + nu + 1
                    var d = c + 1
                    if side == 1:
                        f.append(a); f.append(b); f.append(d)
                        f.append(a); f.append(d); f.append(c)
                    else:
                        f.append(a); f.append(d); f.append(b)
                        f.append(a); f.append(c); f.append(d)


def chain_weights(v: List[Float32], J: Int) -> List[Float32]:
    """Smooth weights over a vertical 3-bone chain (bones at y 0-0.5, 0.5-1.0, 1.0-1.6)."""
    var nv = len(v) // 3
    var w = List[Float32](length=nv * J, fill=0)
    var centers: List[Float32] = [0.25, 0.75, 1.3]
    for i in range(nv):
        var y = v[i * 3 + 1]
        var tot: Float32 = 0
        for j in range(J):
            var d = (y - centers[j]) / 0.3
            var x = Float32(1) / (Float32(1) + d * d * d * d)
            w[i * J + j] = x
            tot += x
        for j in range(J):
            w[i * J + j] /= tot
    return w^


def chain_bones() -> Tuple[List[Float32], List[Float32]]:
    var heads: List[Float32] = [0, 0.0, 0, 0, 0.5, 0, 0, 1.0, 0]
    var tails: List[Float32] = [0, 0.5, 0, 0, 1.0, 0, 0, 1.6, 0]
    return (heads^, tails^)


def _row_ok(w: List[Float32], J: Int, i: Int) -> Bool:
    var tot: Float32 = 0
    var nz = 0
    for j in range(J):
        tot += w[i * J + j]
        if w[i * J + j] > 0:
            nz += 1
    return abs(tot - 1) < 1e-4 and nz <= 4


def _one_hot(w: List[Float32], J: Int, i: Int) -> Int:
    for j in range(J):
        if abs(w[i * J + j] - 1) < 1e-5:
            return j
    return -1


def test_detached_stick() raises:
    var v = List[Float32]()
    var f = List[Int]()
    add_box(v, f, Vec3(-0.15, 0, -0.15), Vec3(0.15, 1.6, 0.15), 0.05)
    var body_n = len(v) // 3
    add_box(v, f, Vec3(0.45, 0.4, -0.025), Vec3(0.5, 1.2, 0.025), 0.05)
    var J = 3
    var w = chain_weights(v, J)
    var b = chain_bones()
    var cfg = SkinCleanupConfig()
    cfg.geodesic = False
    var rep = cleanup_skin_weights(v, f, w, J, b[0], b[1], cfg)
    assert_equal(rep.components, 2)
    assert_equal(len(rep.regions), 1, "the stick is one rigid region")
    assert_true(rep.regions[0].separate)
    var bone = _one_hot(w, J, body_n)
    assert_true(bone == 1, "stick follows its dominant bone (the middle one), got " + String(bone))
    for i in range(body_n, len(v) // 3):
        assert_equal(_one_hot(w, J, i), bone, "every stick vertex rigid")
    # the body keeps its blend
    var blended = 0
    for i in range(body_n):
        assert_true(_row_ok(w, J, i))
        if _one_hot(w, J, i) < 0:
            blended += 1
    assert_true(blended > body_n // 4, "body still blends")
    print("  detached stick -> rigid to its dominant bone ok (" + rep.summary() + ")")


def test_fused_stick() raises:
    var v = List[Float32]()
    var f = List[Int]()
    add_box(v, f, Vec3(-0.15, 0, -0.15), Vec3(0.15, 1.6, 0.15), 0.05)
    var body_n = len(v) // 3
    # bridge from the body's +x face (x = 0.15) to the stick, sharing grid vertices on the face
    add_box(v, f, Vec3(0.15, 0.8, -0.05), Vec3(0.45, 0.85, 0.05), 0.05)
    var bridge_end = len(v) // 3
    add_box(v, f, Vec3(0.45, 0.4, -0.05), Vec3(0.5, 1.3, 0.05), 0.05)
    var J = 3
    var w = chain_weights(v, J)
    var b = chain_bones()
    var cfg = SkinCleanupConfig()
    cfg.geodesic = False
    var rep = cleanup_skin_weights(v, f, w, J, b[0], b[1], cfg)
    assert_equal(rep.components, 1, "one connected mesh (the bridge welds to the body)")
    assert_equal(len(rep.regions), 1, "one fused rigid region: " + rep.summary())
    assert_true(not rep.regions[0].separate)
    assert_true(rep.regions[0].elongation > 5, "elongated")
    var bone = _one_hot(w, J, bridge_end)
    assert_equal(bone, 1, "rigid to the bone at the contact (y 0.8 -> middle bone)")
    var rigid = 0
    for i in range(bridge_end, len(v) // 3):
        if _one_hot(w, J, i) == bone:
            rigid += 1
    assert_equal(rigid, len(v) // 3 - bridge_end, "the whole stick is rigid")
    for i in range(len(v) // 3):
        assert_true(_row_ok(w, J, i), "row " + String(i) + " normalised, <= 4 influences")
    # body vertices far from the bridge keep their original blend
    var w0 = chain_weights(v, J)
    var same = 0
    for i in range(body_n):
        if v[i * 3 + 1] < 0.5 and abs(w[i * J] - w0[i * J]) < 1e-3:
            same += 1
    assert_true(same > 0, "far body untouched")
    print("  fused stick (thin bridge) -> rigid to the contact bone ok (" + rep.summary() + ")")


def test_geodesic_leak() raises:
    var v = List[Float32]()
    var f = List[Int]()
    add_box(v, f, Vec3(-0.3, 0, -0.1), Vec3(-0.1, 1.6, 0.1), 0.05)    # left leg
    var left_n = len(v) // 3
    add_box(v, f, Vec3(0.1, 0, -0.1), Vec3(0.3, 1.6, 0.1), 0.05)      # right leg
    add_box(v, f, Vec3(-0.3, 1.6, -0.1), Vec3(0.3, 1.9, 0.1), 0.05)   # pelvis
    var nv = len(v) // 3
    var J = 3
    var heads: List[Float32] = [-0.2, 1.6, 0, 0.2, 1.6, 0, 0, 1.75, 0]
    var tails: List[Float32] = [-0.2, 0.0, 0, 0.2, 0.0, 0, 0, 1.9, 0]
    var w = List[Float32](length=nv * J, fill=0)
    for i in range(nv):
        var x = v[i * 3]
        var y = v[i * 3 + 1]
        if y > 1.6:
            w[i * J + 2] = 1
        elif x < 0:
            w[i * J] = 0.7
            w[i * J + 1] = 0.3   # leak: the right leg's bone on the left leg
        else:
            w[i * J + 1] = 1
    var cfg = SkinCleanupConfig()
    cfg.rigidify = False
    cfg.smooth_iterations = 0
    var rep = cleanup_skin_weights(v, f, w, J, heads, tails, cfg)
    assert_true(rep.geodesic_zeroed > 0, "leaks found")
    var cleaned = 0
    var total = 0
    for i in range(left_n):
        assert_true(w[i * J] > 0.5, "the left leg keeps its own bone " + String(v[i * 3]) + " " + String(v[i * 3 + 1]) + " " + String(v[i * 3 + 2]) + " " + String(w[i * J + 1]) + " " + String(w[i * J + 2]))
        if v[i * 3 + 1] < 0.5:
            total += 1
            if w[i * J + 1] == 0 and abs(w[i * J] - 1) < 1e-5:
                cleaned += 1
    assert_true(total > 0 and cleaned == total, "left-leg bottom no longer follows the right leg: " + String(cleaned) + "/" + String(total))
    print("  geodesic leak clean-up ok (" + rep.summary() + ")")


def test_basics() raises:
    var pts = List[Vec3]()
    for i in range(100):
        pts.append(Vec3(Float32(i) * 0.1, Float32(i % 2) * 0.1, 0))
    var ax = principal_axes(pts)
    assert_true(ax[0] / ax[1] > 20, "a line is elongated")
    assert_true(abs(abs(ax[3].x) - 1) < 1e-3, "first axis along x")
    var w: List[Float32] = [0.5, 0.005, 0.2, 0.1, 0.1, 0.095]
    finalize_weights(w, 6, 0.01, 4)
    assert_true(w[1] == 0 and w[5] == 0, "pruned and capped at 4")
    var tot: Float32 = 0
    for x in w:
        tot += x
    assert_true(abs(tot - 1) < 1e-6)
    # weld: two triangles sharing an edge by position only
    var v: List[Float32] = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    var f: List[Int] = [0, 1, 2, 3, 4, 5]
    var wm = weld_mesh(v, f)
    assert_equal(wm.count(), 4)
    var comp = components_of(wm)
    assert_equal(comp[3], comp[0])
    print("  principal axes, finalize, weld ok")


def main() raises:
    print("=== Flint v5 skin clean-up ===")
    test_basics()
    test_detached_stick()
    test_fused_stick()
    test_geodesic_leak()
    print("=== skin clean-up: all passed ===")
