"""Regression tests for Exact Shewchuk Predicates, SoS, and Radial-Edge B-Rep Topology."""
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.procedural.brep import Vec3d
from flint.procedural.brep_predicates import (
    Expansion,
    expansion_sign,
    expansion_sum,
    fast_two_sum,
    grow_expansion,
    incircle2d_exact,
    orient2d_exact,
    orient3d_exact,
    orient3d_sos,
    ray_tri_intersect_sos,
    scale_expansion,
    two_diff,
    two_prod,
    two_sum,
)
from flint.procedural.brep_topo import Pave, PaveBlock, TopoBRep


def _naive_orient2d(
    ax: Float64,
    ay: Float64,
    bx: Float64,
    by: Float64,
    cx: Float64,
    cy: Float64,
) -> Float64:
    return (ax - cx) * (by - cy) - (ay - cy) * (bx - cx)


def _naive_orient3d(
    ax: Float64,
    ay: Float64,
    az: Float64,
    bx: Float64,
    by: Float64,
    bz: Float64,
    cx: Float64,
    cy: Float64,
    cz: Float64,
    dx: Float64,
    dy: Float64,
    dz: Float64,
) -> Float64:
    var adx = ax - dx
    var bdx = bx - dx
    var cdx = cx - dx
    var ady = ay - dy
    var bdy = by - dy
    var cdy = cy - dy
    var adz = az - dz
    var bdz = bz - dz
    var cdz = cz - dz
    return (
        adz * (bdx * cdy - cdx * bdy)
        + bdz * (cdx * ady - adx * cdy)
        + cdz * (adx * bdy - bdx * ady)
    )


def _naive_incircle2d(
    ax: Float64,
    ay: Float64,
    bx: Float64,
    by: Float64,
    cx: Float64,
    cy: Float64,
    dx: Float64,
    dy: Float64,
) -> Float64:
    var adx = ax - dx
    var bdx = bx - dx
    var cdx = cx - dx
    var ady = ay - dy
    var bdy = by - dy
    var cdy = cy - dy
    var alift = adx * adx + ady * ady
    var blift = bdx * bdx + bdy * bdy
    var clift = cdx * cdx + cdy * cdy
    return (
        alift * (bdx * cdy - cdx * bdy)
        + blift * (cdx * ady - adx * cdy)
        + clift * (adx * bdy - bdx * ady)
    )


def test_eft_and_expansions() raises:
    # Error-free transformations: exact cancellation beyond 53-bit precision.
    var big: Float64 = 1.0e16
    var small: Float64 = 1.0
    var s = two_sum(big, small)
    assert_equal(s[0], 1.0e16)
    assert_equal(s[1], 1.0)

    var fs = fast_two_sum(big, small)
    assert_equal(fs[0], 1.0e16)
    assert_equal(fs[1], 1.0)

    var d = two_diff(big, small)
    assert_equal(d[0], 1.0e16)
    assert_equal(d[1], -1.0)

    # Dekker two_prod: (1 + 2^-27) * (1 - 2^-27) = 1 - 2^-54 (exact lo == -2^-54).
    var eps27: Float64 = 7.450580596923828e-09  # 2^-27
    var p = two_prod(1.0 + eps27, 1.0 - eps27)
    assert_equal(p[0], 1.0)
    assert_equal(p[1], -(eps27 * eps27))

    # Expansion arithmetic: (1e16 + 1.0) - 1e16 == +1.0 (sign +1)
    var e0 = Expansion[4](big)
    var e1 = grow_expansion[4, 4](e0, small)
    var e2 = grow_expansion[4, 4](e1, -big)
    assert_equal(expansion_sign(e2), 1)
    assert_equal(e2.most_significant(), 1.0)

    # Scale & sum: (1 + 2^-27)^2 - (1 + 2^-26) = +2^-54 > 0
    var a_exp = Expansion[4](1.0 + eps27)
    var sq = scale_expansion[4, 8](a_exp, 1.0 + eps27)
    var neg_lin = Expansion[4](-(1.0 + 2.0 * eps27))
    var diff_exp = expansion_sum[8, 4, 12](sq, neg_lin)
    assert_equal(expansion_sign(diff_exp), 1)
    assert_equal(diff_exp.most_significant(), eps27 * eps27)


def test_exact_predicates_near_degenerate() raises:
    var u: Float64 = 1.1102230246251565e-16  # 2^-53

    # 1. Near-collinear orient2d with ~3e-15 perturbations where naive Float64 FLIPS SIGN!
    #    a = (64.0, 64.0), b = (4.5, 4.5), c = (0.5 + 33u, 0.5 + 31u)
    #    Exact det = +119*u > 0, whereas naive Float64 gives -256*u < 0!
    var ax: Float64 = 64.0
    var ay: Float64 = 64.0
    var bx: Float64 = 4.5
    var by: Float64 = 4.5
    var cx = 0.5 + 33.0 * u
    var cy = 0.5 + 31.0 * u
    var naive2 = _naive_orient2d(ax, ay, bx, by, cx, cy)
    var exact2 = orient2d_exact(ax, ay, bx, by, cx, cy)
    assert_true(naive2 < 0.0)
    assert_true(exact2 > 0.0)

    # Exact collinearity returns exact 0.0
    assert_equal(orient2d_exact(0.5, 0.5, 12.0, 12.0, 24.0, 24.0), 0.0)

    # Sub-ULP quadratic perturbation: (1+2^-27)^2 - (1+2^-26) = +2^-54 > 0 (naive gives 0.0!)
    var p27: Float64 = 7.450580596923828e-09  # 2^-27
    var naive_q = _naive_orient2d(1.0 + p27, 1.0, 1.0 + 2.0 * p27, 1.0 + p27, 0.0, 0.0)
    var exact_q = orient2d_exact(1.0 + p27, 1.0, 1.0 + 2.0 * p27, 1.0 + p27, 0.0, 0.0)
    assert_equal(naive_q, 0.0)
    assert_true(exact_q > 0.0)

    # 2. Near-coplanar orient3d with ~1e-15 perturbations where naive Float64 FLIPS SIGN!
    #    Embed the same near-collinear triangle in z=0 with apex c=(24,24,1) and d=(24,24,0):
    #    det([a-d, b-d, c-d]) = +orient2d(a, b, d) > 0, while naive Float64 flips to < 0!
    var naive3 = _naive_orient3d(
        ax, ay, 0.0, bx, by, 0.0, cx, cy, 1.0, cx, cy, 0.0
    )
    var exact3 = orient3d_exact(
        ax, ay, 0.0, bx, by, 0.0, cx, cy, 1.0, cx, cy, 0.0
    )
    assert_true(naive3 < 0.0)
    assert_true(exact3 > 0.0)

    # Strictly coplanar points return exact 0.0
    assert_equal(
        orient3d_exact(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.0),
        0.0,
    )

    # 3. Near-cocircular incircle2d with 1e-15 perturbation where naive Float64 fails/flips!
    #    Exact circle of radius 1 centered at (0, 0): a=(1,0), b=(0,1), c=(-1,0), d=(0,-1).
    assert_equal(incircle2d_exact(1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0), 0.0)
    #    Perturb d slightly inside by 2^-52 (~2.22e-16) and outside by 2^-52:
    var u52: Float64 = 2.220446049250313e-16
    assert_true(incircle2d_exact(1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0 + u52) > 0.0)
    assert_true(incircle2d_exact(1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0 - u52) < 0.0)

    #    Large-offset cocircular test with sub-ULP quadratic shift:
    #    Circle of radius 1 centered at (1000, 1000) vs shifted point at (1000, 999) + 1e-15:
    #    Exact circle: (1001,1000), (1000,1001), (999,1000), (1000,999) -> 0.0
    assert_equal(
        incircle2d_exact(
            1001.0, 1000.0, 1000.0, 1001.0, 999.0, 1000.0, 1000.0, 999.0
        ),
        0.0,
    )
    #    Point (1 + p27, p27) relative to circle through (1,0), (0,1), (-1,0) has
    #    r^2 = (1 + p27)^2 + p27^2 = 1 + 2*p27 + 2*p27^2.
    #    Now test d = (1 - p27^2 ... ) -> exact dyadic outside/inside at radius 1:
    #    Take a=(1,0), b=(0,1), c=(-1,0), d=(p27, 1 - p27^2/2)? Use exact dyadics:
    #    Circle through (0,0), (1,0), (0,1) has center (0.5, 0.5), r^2 = 0.5.
    #    Point d = (1.0, 1.0) is exact cocircular!
    #    Perturb d = (1.0 - 2^-52, 1.0) (inside) and d = (1.0 + 2^-52, 1.0) (outside).
    #    Now test exact cancellation with (0,0), (1+p27, 0), (0, 1+p27), d=(1+p27, 1+p27):
    assert_equal(
        incircle2d_exact(
            0.0, 0.0, 1.0 + p27, 0.0, 0.0, 1.0 + p27, 1.0 + p27, 1.0 + p27
        ),
        0.0,
    )
    #    And near-cocircular at huge offset where naive Float64 gives 0.0 while exact is > 0:
    #    Circle through (0,0), (1, 1+p27), (1+p27, 0)? Test d=(1.0, 1.0 + p27) against
    #    circle centered at (0,0) of radius sqrt(1 + (1+p27)^2):
    #    a = (1.0, 1.0 + p27), b = (-1.0 - p27, 1.0), c = (-1.0, -1.0 - p27),
    #    d = (1.0 + p27, -1.0) -> exact cocircular!
    #    Shift d_x by -u52 -> strictly INSIDE (> 0), shift by +u52 -> strictly OUTSIDE (< 0),
    #    even when shifted by (1e3, 1e3) where naive incircle drops low bits!
    var base: Float64 = 1024.0
    var d_off: Float64 = 1.0e-12
    var ic_in = incircle2d_exact(
        base + 1.0,
        base,
        base,
        base + 1.0,
        base - 1.0,
        base,
        base,
        base - 1.0 + d_off,
    )
    var ic_out = incircle2d_exact(
        base + 1.0,
        base,
        base,
        base + 1.0,
        base - 1.0,
        base,
        base,
        base - 1.0 - d_off,
    )
    assert_true(ic_in > 0.0)
    assert_true(ic_out < 0.0)

    #    Sub-ULP quadratic cocircular test:
    #    Circle centered at (0,0) with r^2 = (1 + p27)^2 + p27^2 = 1 + 2*p27 + 2*p27^2:
    #    a=(1+p27, p27), b=(-p27, 1+p27), c=(-1-p27, -p27) are exact on this circle.
    #    d=(0.0, -(1.0 + p27)) has r_d^2 = (1+p27)^2 = r^2 - p27^2 -> STRICTLY INSIDE (> 0)!
    #    Naive Float64 loses p27^2 = 2^-54 below ULP and returns <= 0.0!
    var nic = _naive_incircle2d(
        1.0 + p27,
        p27,
        -p27,
        1.0 + p27,
        -(1.0 + p27),
        -p27,
        0.0,
        -(1.0 + p27),
    )
    var eic = incircle2d_exact(
        1.0 + p27,
        p27,
        -p27,
        1.0 + p27,
        -(1.0 + p27),
        -p27,
        0.0,
        -(1.0 + p27),
    )
    assert_true(nic <= 0.0)
    assert_true(eic > 0.0)


def _lcg_next(mut state: UInt64) -> UInt64:
    state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
    return state


def test_orient3d_sos_10000_degenerate() raises:
    var rng = UInt64(0xCAFE_BABE_1234_5678)
    for k in range(10000):
        var mode = k % 5
        var a: Vec3d
        var b: Vec3d
        var c: Vec3d
        var d: Vec3d

        var r0 = Float64(Int(_lcg_next(rng) % UInt64(21)) - 10)
        var r1 = Float64(Int(_lcg_next(rng) % UInt64(21)) - 10)
        var r2 = Float64(Int(_lcg_next(rng) % UInt64(21)) - 10)
        var r3 = Float64(Int(_lcg_next(rng) % UInt64(21)) - 10)
        var r4 = Float64(Int(_lcg_next(rng) % UInt64(21)) - 10)
        var r5 = Float64(Int(_lcg_next(rng) % UInt64(21)) - 10)

        if mode == 0:
            # Coplanar on z = 0
            a = Vec3d(r0, r1, 0.0)
            b = Vec3d(r2, r3, 0.0)
            c = Vec3d(r4, r5, 0.0)
            d = Vec3d(r0 + r2, r1 + r3, 0.0)
        elif mode == 1:
            # Coplanar on tilted plane x + y + z = 0
            a = Vec3d(r0, r1, -(r0 + r1))
            b = Vec3d(r2, r3, -(r2 + r3))
            c = Vec3d(r4, r5, -(r4 + r5))
            d = Vec3d(r0 - r4, r1 - r5, -((r0 - r4) + (r1 - r5)))
        elif mode == 2:
            # Collinear along (1, 2, 3)
            a = Vec3d(r0, 2.0 * r0, 3.0 * r0)
            b = Vec3d(r1, 2.0 * r1, 3.0 * r1)
            c = Vec3d(r2, 2.0 * r2, 3.0 * r2)
            d = Vec3d(r3, 2.0 * r3, 3.0 * r3)
        elif mode == 3:
            # All 4 coincident points (exercises deepest SoS Term 14 constant +1!)
            a = Vec3d(r0, r1, r2)
            b = a
            c = a
            d = a
        else:
            # Coplanar on x = r0 (vertical plane)
            a = Vec3d(r0, r1, r2)
            b = Vec3d(r0, r3, r4)
            c = Vec3d(r0, r5, r1)
            d = Vec3d(r0, r2, r5)

        # Verify truly degenerate in exact arithmetic!
        assert_equal(
            orient3d_exact(
                a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z, d.x, d.y, d.z
            ),
            0.0,
        )

        # Generate 4 distinct UInt64 IDs in scrambled order.
        var base_id = UInt64(k * 16 + 1)
        var perm = k % 4
        var ia = base_id + UInt64((0 + perm) % 4)
        var ib = base_id + UInt64((1 + perm) % 4)
        var ic = base_id + UInt64((2 + perm) % 4)
        var id = base_id + UInt64((3 + perm) % 4)

        var s = orient3d_sos(a, ia, b, ib, c, ic, d, id)
        assert_true(s == 1 or s == -1)

        # Strict antisymmetry under odd permutations (single swaps):
        assert_equal(orient3d_sos(b, ib, a, ia, c, ic, d, id), -s)
        assert_equal(orient3d_sos(a, ia, c, ic, b, ib, d, id), -s)
        assert_equal(orient3d_sos(a, ia, b, ib, d, id, c, ic), -s)

        # Strict invariance under even permutations:
        assert_equal(orient3d_sos(b, ib, c, ic, a, ia, d, id), s)
        assert_equal(orient3d_sos(c, ic, d, id, a, ia, b, ib), s)


def _count_cube_hits(
    verts: List[Vec3d],
    ids: List[UInt64],
    tris: List[Int],
    ro: Vec3d,
) -> Int:
    var hits = 0
    var nt = len(tris) // 3
    for i in range(nt):
        var i0 = tris[i * 3]
        var i1 = tris[i * 3 + 1]
        var i2 = tris[i * 3 + 2]
        if ray_tri_intersect_sos(
            ro,
            verts[i0],
            ids[i0],
            verts[i1],
            ids[i1],
            verts[i2],
            ids[i2],
        ):
            hits += 1
    return hits


def test_ray_tri_intersect_sos_watertight_cube() raises:
    # Unit cube [0, 1]^3 with an explicit center vertex on the +X face (x=1, y=0.5, z=0.5)
    # so we can fire rays directly at:
    #   - a shared diagonal edge (on the -X face at x=0, y=0.5, z=0.5),
    #   - a shared 4-valent face vertex (on the +X face at x=1, y=0.5, z=0.5),
    #   - cube corner vertices and boundary edges!
    var verts = List[Vec3d]()
    verts.append(Vec3d(0.0, 0.0, 0.0))  # 0
    verts.append(Vec3d(1.0, 0.0, 0.0))  # 1
    verts.append(Vec3d(1.0, 1.0, 0.0))  # 2
    verts.append(Vec3d(0.0, 1.0, 0.0))  # 3
    verts.append(Vec3d(0.0, 0.0, 1.0))  # 4
    verts.append(Vec3d(1.0, 0.0, 1.0))  # 5
    verts.append(Vec3d(1.0, 1.0, 1.0))  # 6
    verts.append(Vec3d(0.0, 1.0, 1.0))  # 7
    verts.append(Vec3d(1.0, 0.5, 0.5))  # 8: center vertex on +X face

    var ids = List[UInt64]()
    for i in range(9):
        ids.append(UInt64(101 + i))

    # Closed watertight triangulation (14 triangles):
    var tris = List[Int]()
    # -X face (diagonal 0-7 passes right through (0, 0.5, 0.5)!)
    tris.append(0); tris.append(4); tris.append(7)
    tris.append(0); tris.append(7); tris.append(3)
    # +X face (4-triangle fan around vertex 8 at (1, 0.5, 0.5)!)
    tris.append(1); tris.append(2); tris.append(8)
    tris.append(2); tris.append(6); tris.append(8)
    tris.append(6); tris.append(5); tris.append(8)
    tris.append(5); tris.append(1); tris.append(8)
    # -Y face
    tris.append(0); tris.append(1); tris.append(5)
    tris.append(0); tris.append(5); tris.append(4)
    # +Y face
    tris.append(3); tris.append(7); tris.append(6)
    tris.append(3); tris.append(6); tris.append(2)
    # -Z face
    tris.append(0); tris.append(3); tris.append(2)
    tris.append(0); tris.append(2); tris.append(1)
    # +Z face
    tris.append(4); tris.append(5); tris.append(6)
    tris.append(4); tris.append(6); tris.append(7)

    # Ray from INSIDE (0.5, 0.5, 0.5) shoots +X DIRECTLY into 4-valent vertex 8 (1, 0.5, 0.5):
    # MUST hit EXACTLY 1 triangle (odd -> inside, zero double hits / zero misses)!
    var hits_in_vertex = _count_cube_hits(verts, ids, tris, Vec3d(0.5, 0.5, 0.5))
    assert_equal(hits_in_vertex, 1)

    # Ray from OUTSIDE (-1.0, 0.5, 0.5) hits BOTH the diagonal edge (0,7) on -X face AND vertex 8 on +X face!
    # MUST hit EXACTLY 2 triangles (even -> outside)!
    var hits_out_edge_and_vertex = _count_cube_hits(
        verts, ids, tris, Vec3d(-1.0, 0.5, 0.5)
    )
    assert_equal(hits_out_edge_and_vertex, 2)

    # Ray from INSIDE (0.5, 0.25, 0.25) hits shared interior edge (1, 8) on +X face directly!
    var hits_in_edge = _count_cube_hits(verts, ids, tris, Vec3d(0.5, 0.25, 0.25))
    assert_equal(hits_in_edge, 1)

    # Rays from OUTSIDE hitting cube boundary edges and corner vertices directly:
    # Every exterior ray MUST have EVEN parity!
    var ext_rays = List[Vec3d]()
    ext_rays.append(Vec3d(-1.0, 0.0, 0.0))  # corner vertices 0 & 1
    ext_rays.append(Vec3d(-1.0, 1.0, 0.0))  # corner vertices 3 & 2
    ext_rays.append(Vec3d(-1.0, 0.0, 1.0))  # corner vertices 4 & 5
    ext_rays.append(Vec3d(-1.0, 1.0, 1.0))  # corner vertices 7 & 6
    ext_rays.append(Vec3d(-1.0, 0.0, 0.5))  # boundary edge
    ext_rays.append(Vec3d(-1.0, 1.0, 0.5))  # boundary edge
    ext_rays.append(Vec3d(-1.0, 0.5, 0.0))  # boundary edge
    ext_rays.append(Vec3d(-1.0, 0.5, 1.0))  # boundary edge
    ext_rays.append(Vec3d(2.0, 0.5, 0.5))   # beyond +X (0 hits)

    for i in range(len(ext_rays)):
        var h = _count_cube_hits(verts, ids, tris, ext_rays[i])
        assert_equal(h % 2, 0)

    # Sweep 5x5 interior grid (including exact 0.25, 0.5, 0.75 hitting edges & vertex 8):
    for yi in range(1, 6):
        for zi in range(1, 6):
            var y = Float64(yi) / 6.0
            var z = Float64(zi) / 6.0
            var h_in = _count_cube_hits(verts, ids, tris, Vec3d(0.5, y, z))
            assert_equal(h_in % 2, 1)
            var h_out = _count_cube_hits(verts, ids, tris, Vec3d(-0.5, y, z))
            assert_equal(h_out % 2, 0)


def _assert_euler(
    brep: TopoBRep,
    exp_v: Int,
    exp_e: Int,
    exp_f: Int,
    exp_r: Int,
    exp_s: Int,
    exp_g: Int,
) raises:
    var ep = brep.verify_euler_poincare()
    assert_true(ep[0])
    assert_equal(ep[1], exp_v)
    assert_equal(ep[2], exp_e)
    assert_equal(ep[3], exp_f)
    assert_equal(ep[4], exp_r)
    assert_equal(ep[5], exp_s)
    assert_equal(ep[6], exp_g)


def _build_box_euler(
    mut brep: TopoBRep,
    x0: Float64,
    y0: Float64,
    z0: Float64,
    x1: Float64,
    y1: Float64,
    z1: Float64,
    verify_every_step: Bool = False,
) raises -> Tuple[Int, Int, Int, List[Int]]:
    """Builds an axis-aligned box `[x0,x1]x[y0,y1]x[z0,z1]` purely via Euler ops.

    Returns `(shell_id, top_face_id, bottom_face_id, vertex_ids[0..7])`.
    """
    # Bottom face CW viewed from +Z -> outward normal -Z:
    # v0=(x0,y0,z0), v1=(x0,y1,z0), v2=(x1,y1,z0), v3=(x1,y0,z0)
    var init = brep.mvfs(Vec3d(x0, y0, z0))
    var s = init[0]
    var f_top = init[1]
    var l_top = init[2]
    var v0 = init[3]
    if verify_every_step:
        _assert_euler(brep, 1, 0, 1, 0, 1, 0)

    var e01 = brep.mev(l_top, v0, Vec3d(x0, y1, z0))
    var v1 = e01[1]
    if verify_every_step:
        _assert_euler(brep, 2, 1, 1, 0, 1, 0)

    var e12 = brep.mev(l_top, v1, Vec3d(x1, y1, z0))
    var v2 = e12[1]
    if verify_every_step:
        _assert_euler(brep, 3, 2, 1, 0, 1, 0)

    var e23 = brep.mev(l_top, v2, Vec3d(x1, y0, z0))
    var v3 = e23[1]
    if verify_every_step:
        _assert_euler(brep, 4, 3, 1, 0, 1, 0)

    var bot = brep.mef(l_top, v3, v0)
    var f_bot = bot[1]
    if verify_every_step:
        _assert_euler(brep, 4, 4, 2, 0, 1, 0)

    # Extrude 4 vertical edges from l_top up to z1:
    var ev4 = brep.mev(l_top, v0, Vec3d(x0, y0, z1))
    var v4 = ev4[1]
    if verify_every_step:
        _assert_euler(brep, 5, 5, 2, 0, 1, 0)

    var ev5 = brep.mev(l_top, v1, Vec3d(x0, y1, z1))
    var v5 = ev5[1]
    if verify_every_step:
        _assert_euler(brep, 6, 6, 2, 0, 1, 0)

    _ = brep.mef(l_top, v4, v5)
    if verify_every_step:
        _assert_euler(brep, 6, 7, 3, 0, 1, 0)

    var ev6 = brep.mev(l_top, v2, Vec3d(x1, y1, z1))
    var v6 = ev6[1]
    if verify_every_step:
        _assert_euler(brep, 7, 8, 3, 0, 1, 0)

    _ = brep.mef(l_top, v5, v6)
    if verify_every_step:
        _assert_euler(brep, 7, 9, 4, 0, 1, 0)

    var ev7 = brep.mev(l_top, v3, Vec3d(x1, y0, z1))
    var v7 = ev7[1]
    if verify_every_step:
        _assert_euler(brep, 8, 10, 4, 0, 1, 0)

    _ = brep.mef(l_top, v6, v7)
    if verify_every_step:
        _assert_euler(brep, 8, 11, 5, 0, 1, 0)

    _ = brep.mef(l_top, v7, v4)
    if verify_every_step:
        _assert_euler(brep, 8, 12, 6, 0, 1, 0)

    var vs = List[Int]()
    vs.append(v0); vs.append(v1); vs.append(v2); vs.append(v3)
    vs.append(v4); vs.append(v5); vs.append(v6); vs.append(v7)
    return (s, f_top, f_bot, vs^)


def test_euler_box_hole_through_hole_esplit_kef() raises:
    var brep = TopoBRep()

    # Step 1: Build unit box [0,1]^3 purely via mvfs -> mev -> mef, verifying EVERY step!
    var box = _build_box_euler(brep, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, True)
    var f_top = box[1]
    var f_bot = box[2]
    var vs = box[3].copy()
    var l_top = brep.faces[f_top].outer_loop

    # Verify outward normals on top (+Z) and bottom (-Z) faces.
    assert_true(brep.faces[f_top].normal.z > 0.99)
    assert_true(brep.faces[f_bot].normal.z < -0.99)

    # Step 2: Punch an inner square hole ring on f_top via mev + kemr + mev + mef!
    var bridge = brep.mev(l_top, vs[4], Vec3d(0.25, 0.25, 1.0))
    var e_bridge = bridge[0]
    var h0 = bridge[1]
    _assert_euler(brep, 9, 13, 6, 0, 1, 0)

    # kemr kills bridge edge and creates single-vertex inner hole ring on f_top!
    var r_top = brep.kemr(e_bridge)
    assert_true(r_top >= 0)
    assert_false(brep.loops[r_top].is_outer)
    _assert_euler(brep, 9, 12, 6, 1, 1, 0)

    # Build the 4-vertex hole loop inside r_top:
    var h1 = brep.mev(r_top, h0, Vec3d(0.25, 0.75, 1.0))[1]
    _assert_euler(brep, 10, 13, 6, 1, 1, 0)
    var h2 = brep.mev(r_top, h1, Vec3d(0.75, 0.75, 1.0))[1]
    _assert_euler(brep, 11, 14, 6, 1, 1, 0)
    var h3 = brep.mev(r_top, h2, Vec3d(0.75, 0.25, 1.0))[1]
    _assert_euler(brep, 12, 15, 6, 1, 1, 0)

    # Close hole loop with mef -> creates cap face f_cap inside the top hole!
    var cap = brep.mef(r_top, h3, h0)
    var f_cap = cap[1]
    var l_cap = cap[2]
    _assert_euler(brep, 12, 16, 7, 1, 1, 0)

    # Step 3: Extrude f_cap downward to z=0 to form a 4-walled tunnel, then kfmrh into f_bot!
    # l_cap traverses h0 -> h1 -> h2 -> h3 -> h0, so mef(l_cap, b_{i+1}, b_i) splits off each
    # tunnel side wall while keeping the descending bottom cap in l_cap.
    var b0 = brep.mev(l_cap, h0, Vec3d(0.25, 0.25, 0.0))[1]
    _assert_euler(brep, 13, 17, 7, 1, 1, 0)
    var b1 = brep.mev(l_cap, h1, Vec3d(0.25, 0.75, 0.0))[1]
    _assert_euler(brep, 14, 18, 7, 1, 1, 0)
    _ = brep.mef(l_cap, b1, b0)
    _assert_euler(brep, 14, 19, 8, 1, 1, 0)

    var b2 = brep.mev(l_cap, h2, Vec3d(0.75, 0.75, 0.0))[1]
    _assert_euler(brep, 15, 20, 8, 1, 1, 0)
    _ = brep.mef(l_cap, b2, b1)
    _assert_euler(brep, 15, 21, 9, 1, 1, 0)

    var b3 = brep.mev(l_cap, h3, Vec3d(0.75, 0.25, 0.0))[1]
    _assert_euler(brep, 16, 22, 9, 1, 1, 0)
    _ = brep.mef(l_cap, b3, b2)
    _assert_euler(brep, 16, 23, 10, 1, 1, 0)
    _ = brep.mef(l_cap, b0, b3)
    _assert_euler(brep, 16, 24, 11, 1, 1, 0)

    # Punch through-hole by killing f_cap and converting its loop into an inner ring of f_bot!
    # Genus increments from 0 -> 1: V=16, E=24, F=10, R=2, S=1, G=1 -> 16 - 24 + 10 - 2 == 0 == 2*(1-1)!
    var r_bot = brep.kfmrh(f_cap, f_bot)
    assert_true(r_bot >= 0)
    assert_false(brep.loops[r_bot].is_outer)
    assert_equal(brep.loops[r_bot].face, f_bot)
    _assert_euler(brep, 16, 24, 10, 2, 1, 1)

    # Step 4: Split an outer edge with esplit (splits ALL radial half-edges -> zero T-junctions!)
    var e_split_target = brep.find_edge_between(vs[4], vs[5])
    assert_true(e_split_target >= 0)
    var sp = brep.esplit(e_split_target, Vec3d(0.0, 0.5, 1.0))
    var v_mid = sp[0]
    var e_mid_new = sp[1]
    assert_true(v_mid >= 0 and e_mid_new >= 0)
    _assert_euler(brep, 17, 25, 10, 2, 1, 1)

    # Verify BOTH radial faces incident to e_split_target now contain v_mid in their loop!
    var rad_split = brep.edge_radial_half_edges(e_mid_new)
    assert_equal(len(rad_split), 2)
    for ri in range(len(rad_split)):
        var lid = brep.half_edges[rad_split[ri]].loop_id
        assert_true(brep.find_he_in_loop(lid, v_mid) >= 0)

    # Collapse v_mid back with kev -> restores exact V=16, E=24, F=10, R=2, S=1, G=1!
    var v_surv = brep.kev(e_mid_new, v_mid)
    assert_true(v_surv >= 0)
    _assert_euler(brep, 16, 24, 10, 2, 1, 1)


def test_kef_and_unify_same_domain_faces() raises:
    var brep = TopoBRep()
    var box = _build_box_euler(brep, 0.0, 0.0, 0.0, 2.0, 1.0, 1.0, False)
    var f_top = box[1]
    var vs = box[3].copy()
    var l_top = brep.faces[f_top].outer_loop
    _assert_euler(brep, 8, 12, 6, 0, 1, 0)

    # Case A: Split top face along its diagonal (vs[4] -> vs[6]) with mef, then merge directly via kef!
    var diag = brep.mef(l_top, vs[4], vs[6])
    var e_diag = diag[0]
    var f_diag_new = diag[1]
    var f_diag_gid = brep.faces[f_diag_new].global_id
    _assert_euler(brep, 8, 13, 7, 0, 1, 0)

    var merged_f = brep.kef(e_diag)
    assert_true(merged_f >= 0)
    assert_true(brep.history.is_deleted(f_diag_gid))
    _assert_euler(brep, 8, 12, 6, 0, 1, 0)

    # Case B: Split opposite top edges at x=1.0 via esplit, split top face into 2 coplanar quads via mef,
    # then run `unify_same_domain_faces()` -> dissolves interior edge AND collapses both collinear
    # valence-2 vertices back to minimal V=8, E=12, F=6!
    var e_front = brep.find_edge_between(vs[4], vs[7])
    var e_back = brep.find_edge_between(vs[5], vs[6])
    assert_true(e_front >= 0 and e_back >= 0)

    var vm0 = brep.esplit(e_front, Vec3d(1.0, 0.0, 1.0))[0]
    var vm1 = brep.esplit(e_back, Vec3d(1.0, 1.0, 1.0))[0]
    _assert_euler(brep, 10, 14, 6, 0, 1, 0)

    _ = brep.mef(l_top, vm0, vm1)
    _assert_euler(brep, 10, 15, 7, 0, 1, 0)

    var merged_cnt = brep.unify_same_domain_faces()
    assert_equal(merged_cnt, 1)
    _assert_euler(brep, 8, 12, 6, 0, 1, 0)


def test_pave_filler_and_common_block_unification() raises:
    # Build two separate shells (Box A and Box B) that share an overlapping collinear edge
    # segment along y=0, z=0:
    #   Box A: [0, 2] x [0, 1] x [0, 1]  -> edge eA = (0,0,0) -- (2,0,0)
    #   Box B: [1, 3] x [-1, 0] x [0, 1] -> edge eB = (1,0,0) -- (3,0,0)
    # Overlap segment: (1,0,0) -- (2,0,0)!
    var brep = TopoBRep()
    var box_a = _build_box_euler(brep, 0.0, 0.0, 0.0, 2.0, 1.0, 1.0, False)
    var box_b = _build_box_euler(brep, 1.0, -1.0, 0.0, 3.0, 0.0, 1.0, False)
    _assert_euler(brep, 16, 24, 12, 0, 2, 0)

    var va = box_a[3].copy()
    var vb = box_b[3].copy()
    # In _build_box_euler: v0=(x0,y0,z0), v1=(x0,y1,z0), v2=(x1,y1,z0), v3=(x1,y0,z0).
    # For Box A ([0,2]x[0,1]x[0,1]): (0,0,0)=va[0], (2,0,0)=va[3].
    # For Box B ([1,3]x[-1,0]x[0,1]): (1,0,0)=vb[1], (3,0,0)=vb[2].
    var e_a = brep.find_edge_between(va[0], va[3])
    var e_b = brep.find_edge_between(vb[1], vb[2])
    assert_true(e_a >= 0 and e_b >= 0)

    # Split e_a at t=0.5 (1,0,0) and e_b at t=0.5 (2,0,0) via split_edge_with_paves:
    var paves_a = List[Pave]()
    paves_a.append(Pave(0.5, -1, Vec3d(1.0, 0.0, 0.0)))
    var blocks_a = brep.split_edge_with_paves(e_a, paves_a)
    assert_equal(len(blocks_a), 2)

    var paves_b = List[Pave]()
    paves_b.append(Pave(0.5, -1, Vec3d(2.0, 0.0, 0.0)))
    var blocks_b = brep.split_edge_with_paves(e_b, paves_b)
    assert_equal(len(blocks_b), 2)

    # After pave splits, Euler-Poincaré is exact for 2 shells (V=18, E=26, F=12, R=0, S=2, G=0)
    # and zero T-junctions exist on either shell!
    _assert_euler(brep, 18, 26, 12, 0, 2, 0)

    # Unify coincident PaveBlocks into CommonBlocks!
    var all_blocks = List[PaveBlock]()
    for i in range(len(blocks_a)):
        all_blocks.append(blocks_a[i])
    for i in range(len(blocks_b)):
        all_blocks.append(blocks_b[i])

    var commons = brep.unify_common_blocks(all_blocks, 1e-9)
    # 4 PaveBlocks -> 3 unique segments: [0,1], shared [1,2], [2,3]!
    assert_equal(len(commons), 3)

    var found_shared = False
    var shared_edge = -1
    for ci in range(len(commons)):
        if len(commons[ci].pave_block_indices) == 2:
            found_shared = True
            var ce = commons[ci].canon_edge
            shared_edge = ce
            # Canonical edge now carries ALL 4 radial half-edges (2 from Box A + 2 from Box B)!
            var rad = brep.edge_radial_half_edges(ce)
            assert_equal(len(rad), 4)
            # Both shells' half-edges reference the exact same canonical edge and endpoints!
            var p0 = brep.vertices[commons[ci].v0].pos
            var p1 = brep.vertices[commons[ci].v1].pos
            var seg_len = (p1 - p0).length()
            assert_true(abs(seg_len - 1.0) < 1e-12)
    assert_true(found_shared)

    # Split the 4-radial non-manifold canonical edge via esplit -> BOTH sub-edges must carry
    # 4 radial half-edges and ALL 4 incident face loops must contain the new midpoint!
    var sp4 = brep.esplit(shared_edge, Vec3d(1.5, 0.0, 0.0))
    var v_mid4 = sp4[0]
    var e_mid4 = sp4[1]
    assert_true(v_mid4 >= 0 and e_mid4 >= 0)
    var rad_a4 = brep.edge_radial_half_edges(shared_edge)
    var rad_b4 = brep.edge_radial_half_edges(e_mid4)
    assert_equal(len(rad_a4), 4)
    assert_equal(len(rad_b4), 4)
    for ri in range(4):
        var lid = brep.half_edges[rad_b4[ri]].loop_id
        assert_true(brep.find_he_in_loop(lid, v_mid4) >= 0)

    # Verify history recorded generated split vertices, modified edges, and deleted duplicates.
    assert_true(len(brep.history.generated) >= 3)
    assert_true(len(brep.history.modified) >= 6)
    assert_true(len(brep.history.deleted) >= 3)
    assert_true(len(brep.history.get_generated(brep.edges[shared_edge].global_id)) >= 1)


def test_kemr_general_bridge_hole() raises:
    # Exercise the general (non-spur) bridge branch of kemr:
    # Build bridge edge -> build 3 hole edges -> close hole face with mef -> kill bridge with kemr!
    var brep = TopoBRep()
    var box = _build_box_euler(brep, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, False)
    var f_top = box[1]
    var vs = box[3].copy()
    var l_top = brep.faces[f_top].outer_loop
    _assert_euler(brep, 8, 12, 6, 0, 1, 0)

    var br = brep.mev(l_top, vs[4], Vec3d(0.2, 0.2, 1.0))
    var e_br = br[0]
    var h0 = br[1]
    var h1 = brep.mev(l_top, h0, Vec3d(0.2, 0.8, 1.0))[1]
    var h2 = brep.mev(l_top, h1, Vec3d(0.8, 0.8, 1.0))[1]
    var h3 = brep.mev(l_top, h2, Vec3d(0.8, 0.2, 1.0))[1]
    _ = brep.mef(l_top, h3, h0)
    _assert_euler(brep, 12, 17, 7, 0, 1, 0)

    # Now e_br is a true bridge between the 4-vertex outer loop and the 4-vertex hole boundary!
    var ring = brep.kemr(e_br, vs[5])
    assert_true(ring >= 0)
    assert_false(brep.loops[ring].is_outer)
    assert_equal(len(brep.loop_vertices(l_top)), 4)
    assert_equal(len(brep.loop_vertices(ring)), 4)
    _assert_euler(brep, 12, 16, 7, 1, 1, 0)


def main() raises:
    test_eft_and_expansions()
    test_exact_predicates_near_degenerate()
    test_orient3d_sos_10000_degenerate()
    test_ray_tri_intersect_sos_watertight_cube()
    test_euler_box_hole_through_hole_esplit_kef()
    test_kef_and_unify_same_domain_faces()
    test_pave_filler_and_common_block_unification()
    test_kemr_general_bridge_hole()
    print("ALL v6 EXACT PREDICATES & RADIAL-EDGE B-REP TOPOLOGY TESTS PASSED!")
