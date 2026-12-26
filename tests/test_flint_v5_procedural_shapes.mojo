"""Flint v5 Milestone 2 Test Suite: `flint.procedural.noise`, `flint.procedural.shapes` & `flint.sketch.scatter`."""
from std.collections import Dict, List
from std.math import abs, exp, isfinite, round, sqrt
from std.testing import assert_equal, assert_true
from flint.assets.image import decode_png
from flint.assets.model import NativeMesh
from flint.core.detmath import infinity, quiet_nan
from flint.core.math import Vec2, Vec3
from flint.platform.os import env_flag, read_bytes, remove_file
from flint.procedural.subd import (
    build_subd_coaster_car_shell as subd_coaster_compat,
    build_subd_supercar_body_and_glass as subd_supercar_compat,
)
from flint.procedural.subd_showcase import (
    build_subd_coaster_car_shell,
    build_subd_spinner_hovercar_body_and_canopy,
    build_subd_supercar_body_and_glass,
    build_subd_traffic_vehicle,
)
from flint.procedural import (
    bend,
    box,
    capsule,
    cone,
    cylinder,
    disc,
    displace,
    extrude,
    fbm,
    fbm2d,
    fbm3d,
    grid,
    heightfield,
    icosahedron,
    lathe,
    merge,
    recompute_normals,
    ridged,
    ridged2d,
    ridged3d,
    simplex2d,
    simplex3d,
    sphere,
    subdivide,
    taper,
    torus,
    torus_knot,
    tube,
    tube_var,
    twist,
    voronoi,
    voronoi2d,
    voronoi3d,
    worley,
    worley2d,
    worley3d,
)
from flint.sketch import (
    Stage3D,
    StageMaterial,
    sample_surface_scatter,
    scatter,
)


def _assert_mesh_ok(
    mesh: NativeMesh,
    min_verts: Int,
    min_tris: Int,
    label: String,
) raises:
    var vc = mesh.vertex_count()
    var tc = mesh.triangle_count()
    assert_true(vc >= min_verts, label + ": expected >= " + String(min_verts) + " verts, got " + String(vc))
    assert_true(tc >= min_tris, label + ": expected >= " + String(min_tris) + " tris, got " + String(tc))
    assert_equal(len(mesh.positions), vc * 3, label + ": positions len")
    assert_equal(len(mesh.normals), vc * 3, label + ": normals len")
    assert_equal(len(mesh.texcoords), vc * 2, label + ": texcoords len")
    assert_true(len(mesh.indices) >= min_tris * 3, label + ": indices len")
    assert_true(isfinite(mesh.bounds_radius) and mesh.bounds_radius > Float32(0.0), label + ": bounds_radius")
    for i in range(len(mesh.positions)):
        assert_true(isfinite(mesh.positions[i]), label + ": non-finite pos")
    for i in range(vc):
        var nx = mesh.normals[i * 3]
        var ny = mesh.normals[i * 3 + 1]
        var nz = mesh.normals[i * 3 + 2]
        assert_true(isfinite(nx) and isfinite(ny) and isfinite(nz), label + ": non-finite normal")
        var nlen = sqrt(nx * nx + ny * ny + nz * nz)
        assert_true(abs(nlen - Float32(1.0)) < Float32(0.05), label + ": unit normal")
    for i in range(len(mesh.texcoords)):
        assert_true(isfinite(mesh.texcoords[i]), label + ": non-finite uv")
    for i in range(len(mesh.indices)):
        assert_true(mesh.indices[i] >= 0 and mesh.indices[i] < vc, label + ": index OOB")


def _assert_empty_ok(mesh: NativeMesh, label: String) raises:
    assert_equal(len(mesh.positions), 0, label + ": expected empty positions")
    assert_equal(len(mesh.indices), 0, label + ": expected empty indices")
    assert_true(isfinite(mesh.bounds_radius) and mesh.bounds_radius >= Float32(0.0), label + ": bounds_radius")


def _normals_differ(a: NativeMesh, b: NativeMesh) -> Bool:
    if a.vertex_count() != b.vertex_count():
        return True
    var n = min(len(a.normals), len(b.normals))
    for i in range(n):
        if abs(a.normals[i] - b.normals[i]) > Float32(0.01):
            return True
    return False


def _signed_volume(mesh: NativeMesh) -> Float64:
    var tc = mesh.triangle_count()
    var vol6 = 0.0
    for ti in range(tc):
        var i0 = mesh.indices[ti * 3]
        var i1 = mesh.indices[ti * 3 + 1]
        var i2 = mesh.indices[ti * 3 + 2]
        var ax = Float64(mesh.positions[i0 * 3])
        var ay = Float64(mesh.positions[i0 * 3 + 1])
        var az = Float64(mesh.positions[i0 * 3 + 2])
        var bx = Float64(mesh.positions[i1 * 3])
        var by = Float64(mesh.positions[i1 * 3 + 1])
        var bz = Float64(mesh.positions[i1 * 3 + 2])
        var cx = Float64(mesh.positions[i2 * 3])
        var cy = Float64(mesh.positions[i2 * 3 + 1])
        var cz = Float64(mesh.positions[i2 * 3 + 2])
        var cpx = by * cz - bz * cy
        var cpy = bz * cx - bx * cz
        var cpz = bx * cy - by * cx
        vol6 += ax * cpx + ay * cpy + az * cpz
    return vol6 / 6.0


def _unpaired_half_edge_count(mesh: NativeMesh) raises -> Int:
    var vc = mesh.vertex_count()
    var tc = mesh.triangle_count()
    var pos_buckets = Dict[UInt64, Int]()
    var pos_lists = List[List[Int]]()
    var uq_x = List[Int]()
    var uq_y = List[Int]()
    var uq_z = List[Int]()
    var vert_pid = List[Int](length=vc, fill=0)

    for vi in range(vc):
        var qx = Int(round(Float64(mesh.positions[vi * 3]) * 100000.0))
        var qy = Int(round(Float64(mesh.positions[vi * 3 + 1]) * 100000.0))
        var qz = Int(round(Float64(mesh.positions[vi * 3 + 2]) * 100000.0))
        var key = (
            UInt64(qx) * UInt64(0x9E3779B97F4A7C15)
            ^ UInt64(qy) * UInt64(0xBF58476D1CE4E5B9)
            ^ UInt64(qz) * UInt64(0x94D049BB133111EB)
        )
        var found = -1
        var b_opt = pos_buckets.get(key)
        if b_opt:
            ref b = pos_lists[b_opt.value()]
            for k in range(len(b)):
                var pid = b[k]
                if uq_x[pid] == qx and uq_y[pid] == qy and uq_z[pid] == qz:
                    found = pid
                    break
        if found < 0:
            found = len(uq_x)
            uq_x.append(qx)
            uq_y.append(qy)
            uq_z.append(qz)
            if b_opt:
                pos_lists[b_opt.value()].append(found)
            else:
                var nl = List[Int]()
                nl.append(found)
                pos_buckets[key] = len(pos_lists)
                pos_lists.append(nl^)
        vert_pid[vi] = found

    # Map directed half-edge `(a, b)` -> count
    var edge_buckets = Dict[UInt64, Int]()
    var edge_lists = List[List[Int]]()
    var ea = List[Int]()
    var eb = List[Int]()
    var ec = List[Int]()

    for ti in range(tc):
        var p0 = vert_pid[mesh.indices[ti * 3]]
        var p1 = vert_pid[mesh.indices[ti * 3 + 1]]
        var p2 = vert_pid[mesh.indices[ti * 3 + 2]]
        var pairs: List[Tuple[Int, Int]] = [(p0, p1), (p1, p2), (p2, p0)]
        for k in range(3):
            var a = pairs[k][0]
            var b = pairs[k][1]
            var ek = UInt64(a) * UInt64(0x9E3779B97F4A7C15) ^ UInt64(b) * UInt64(0xBF58476D1CE4E5B9)
            var found = -1
            var e_opt = edge_buckets.get(ek)
            if e_opt:
                ref el = edge_lists[e_opt.value()]
                for idx in range(len(el)):
                    var eid = el[idx]
                    if ea[eid] == a and eb[eid] == b:
                        found = eid
                        break
            if found >= 0:
                ec[found] += 1
            else:
                var eid = len(ea)
                ea.append(a)
                eb.append(b)
                ec.append(1)
                if e_opt:
                    edge_lists[e_opt.value()].append(eid)
                else:
                    var nl = List[Int]()
                    nl.append(eid)
                    edge_buckets[ek] = len(edge_lists)
                    edge_lists.append(nl^)

    var unpaired = 0
    for eid in range(len(ea)):
        var a = ea[eid]
        var b = eb[eid]
        var fwd = ec[eid]
        var rev = 0
        var rk = UInt64(b) * UInt64(0x9E3779B97F4A7C15) ^ UInt64(a) * UInt64(0xBF58476D1CE4E5B9)
        var r_opt = edge_buckets.get(rk)
        if r_opt:
            ref rl = edge_lists[r_opt.value()]
            for idx in range(len(rl)):
                var reid = rl[idx]
                if ea[reid] == b and eb[reid] == a:
                    rev = ec[reid]
                    break
        if fwd != 1 or rev != 1:
            unpaired += 1
    return unpaired


def _max_pos_delta(a: NativeMesh, b: NativeMesh) -> Float32:
    var n = min(len(a.positions), len(b.positions))
    var best = Float32(0.0)
    for i in range(n):
        best = max(best, abs(a.positions[i] - b.positions[i]))
    return best


def _test_height_fn(x: Float32, z: Float32) -> Float32:
    return fbm(x * Float32(0.22), z * Float32(0.22), octaves=4) * Float32(1.4)


def _zero_height_fn(_x: Float32, _z: Float32) -> Float32:
    return Float32(0.0)


def _taper_radius_fn(t: Float32) -> Float32:
    return Float32(0.25) - Float32(0.14) * t


def _zero_radius_fn(_t: Float32) -> Float32:
    return Float32(0.0)


def _disp_wave_fn(pos: Vec3, nrm: Vec3) -> Vec3:
    var w = simplex3d(pos.x * Float32(2.2), pos.y * Float32(2.2), pos.z * Float32(2.2))
    return pos + nrm * (Float32(0.18) * w)


def _disp_delta_only_fn(_pos: Vec3, nrm: Vec3) -> Vec3:
    return nrm * Float32(0.15)


def _disp_nan_fn(_pos: Vec3, _nrm: Vec3) -> Vec3:
    return Vec3(quiet_nan(), infinity(), -infinity())


def test_noise_determinism_and_ranges() raises:
    var s2_min = Float32(10.0); var s2_max = Float32(-10.0)
    var s3_min = Float32(10.0); var s3_max = Float32(-10.0)
    var f2_min = Float32(10.0); var f2_max = Float32(-10.0)
    var f3_min = Float32(10.0); var f3_max = Float32(-10.0)
    var r2_min = Float32(10.0); var r2_max = Float32(-10.0)
    var r3_min = Float32(10.0); var r3_max = Float32(-10.0)
    var v2_min = Float32(10.0); var v2_max = Float32(-10.0)
    var v3_min = Float32(10.0); var v3_max = Float32(-10.0)
    var w2_min = Float32(10.0); var w2_max = Float32(-10.0)
    var w3_min = Float32(10.0); var w3_max = Float32(-10.0)

    var diff_vor_wor = 0
    for ix in range(-4, 5):
        for iz in range(-4, 5):
            var x = Float32(ix) * Float32(0.67) + Float32(0.13)
            var y = Float32(ix - iz) * Float32(0.43)
            var z = Float32(iz) * Float32(0.79) - Float32(0.29)

            var s2 = simplex2d(x, z, seed=7)
            assert_true(s2 == simplex2d(x, z, seed=7), "simplex2d deterministic")
            assert_true(s2 >= Float32(-1.0) and s2 <= Float32(1.0), "simplex2d range")
            s2_min = min(s2_min, s2); s2_max = max(s2_max, s2)

            var s3 = simplex3d(x, y, z, seed=7)
            assert_true(s3 == simplex3d(x, y, z, seed=7), "simplex3d deterministic")
            assert_true(s3 >= Float32(-1.0) and s3 <= Float32(1.0), "simplex3d range")
            s3_min = min(s3_min, s3); s3_max = max(s3_max, s3)

            var f2 = fbm(x, z, octaves=4, seed=7)
            assert_true(f2 == fbm2d(x, z, octaves=4, seed=7), "fbm == fbm2d")
            assert_true(f2 >= Float32(-1.0) and f2 <= Float32(1.0), "fbm2d range")
            f2_min = min(f2_min, f2); f2_max = max(f2_max, f2)

            var f3 = fbm(x, y, z, octaves=4, seed=7)
            assert_true(f3 == fbm3d(x, y, z, octaves=4, seed=7), "fbm == fbm3d")
            assert_true(f3 >= Float32(-1.0) and f3 <= Float32(1.0), "fbm3d range")
            f3_min = min(f3_min, f3); f3_max = max(f3_max, f3)

            var r2 = ridged(x, z, octaves=3, seed=7)
            assert_true(r2 == ridged2d(x, z, octaves=3, seed=7), "ridged == ridged2d")
            assert_true(r2 >= Float32(0.0) and r2 <= Float32(1.0), "ridged2d range")
            r2_min = min(r2_min, r2); r2_max = max(r2_max, r2)

            var r3 = ridged(x, y, z, octaves=3, seed=7)
            assert_true(r3 == ridged3d(x, y, z, octaves=3, seed=7), "ridged == ridged3d")
            assert_true(r3 >= Float32(0.0) and r3 <= Float32(1.0), "ridged3d range")
            r3_min = min(r3_min, r3); r3_max = max(r3_max, r3)

            var v2 = voronoi(x, z, seed=7)
            assert_true(v2 == voronoi2d(x, z, seed=7), "voronoi == voronoi2d")
            assert_true(v2 >= Float32(0.0) and v2 <= Float32(1.0), "voronoi2d range")
            v2_min = min(v2_min, v2); v2_max = max(v2_max, v2)

            var v3 = voronoi(x, y, z, seed=7)
            assert_true(v3 == voronoi3d(x, y, z, seed=7), "voronoi == voronoi3d")
            assert_true(v3 >= Float32(0.0) and v3 <= Float32(1.0), "voronoi3d range")
            v3_min = min(v3_min, v3); v3_max = max(v3_max, v3)

            var w2 = worley(x, z, seed=7)
            assert_true(w2 == worley2d(x, z, seed=7), "worley == worley2d")
            assert_true(w2 >= Float32(0.0) and w2 <= Float32(1.0), "worley2d range")
            w2_min = min(w2_min, w2); w2_max = max(w2_max, w2)

            var w3 = worley(x, y, z, seed=7)
            assert_true(w3 == worley3d(x, y, z, seed=7), "worley == worley3d")
            assert_true(w3 >= Float32(0.0) and w3 <= Float32(1.0), "worley3d range")
            w3_min = min(w3_min, w3); w3_max = max(w3_max, w3)

            if abs(v2 - w2) > Float32(0.02):
                diff_vor_wor += 1

    assert_true(s2_max - s2_min > Float32(0.5), "simplex2d span")
    assert_true(s3_max - s3_min > Float32(0.5), "simplex3d span")
    assert_true(f2_max - f2_min > Float32(0.3), "fbm2d span")
    assert_true(f3_max - f3_min > Float32(0.3), "fbm3d span")
    assert_true(r2_max - r2_min > Float32(0.25), "ridged2d span")
    assert_true(r3_max - r3_min > Float32(0.25), "ridged3d span")
    assert_true(v2_max - v2_min > Float32(0.3), "voronoi2d span")
    assert_true(v3_max - v3_min > Float32(0.3), "voronoi3d span")
    assert_true(w2_max - w2_min > Float32(0.25), "worley2d span")
    assert_true(w3_max - w3_min > Float32(0.25), "worley3d span")
    assert_true(diff_vor_wor > 10, "voronoi and worley must produce distinct signals")

    # Non-finite and invalid param guards
    var nan_v = quiet_nan()
    var inf_v = infinity()
    assert_equal(simplex2d(nan_v, Float32(1.0)), Float32(0.0))
    assert_equal(simplex3d(Float32(1.0), inf_v, Float32(2.0)), Float32(0.0))
    assert_equal(fbm(nan_v, Float32(0.0)), Float32(0.0))
    assert_equal(ridged(Float32(0.0), inf_v), Float32(0.0))
    assert_equal(voronoi(nan_v, Float32(0.0)), Float32(0.0))
    assert_equal(worley(Float32(0.0), inf_v), Float32(0.0))
    assert_true(isfinite(fbm(Float32(1.2), Float32(3.4), octaves=0, lacunarity=-1.0, gain=-0.5)))
    assert_true(isfinite(ridged(Float32(1.2), Float32(3.4), octaves=99, lacunarity=2.0, gain=2.5)))


def test_primitives_smooth_flat_uvs_and_bounds() raises:
    var b_flat = box(1.2, 0.8, 0.6, bevel=0.0, smooth=False)
    var b_bev = box(1.2, 0.8, 0.6, bevel=0.05, smooth=True)
    _assert_mesh_ok(b_flat, 24, 12, "box flat")
    _assert_mesh_ok(b_bev, 24, 44, "box beveled")
    assert_true(b_bev.triangle_count() > b_flat.triangle_count())

    var s_s = sphere(0.6, segs=24, smooth=True)
    var s_f = sphere(0.6, segs=24, smooth=False)
    _assert_mesh_ok(s_s, 24, 24, "sphere smooth")
    _assert_mesh_ok(s_f, 24, 24, "sphere flat")
    assert_true(_normals_differ(s_s, s_f), "sphere smooth vs flat")

    var ico_s = icosahedron(0.7, detail=2, smooth=True)
    var ico_f = icosahedron(0.7, detail=2, smooth=False)
    _assert_mesh_ok(ico_s, 42, 320, "ico smooth")
    _assert_mesh_ok(ico_f, 42, 320, "ico flat")
    assert_true(_normals_differ(ico_s, ico_f), "ico smooth vs flat")

    var cyl_s = cylinder(0.3, 0.5, 1.4, segs=24, smooth=True)
    var cyl_f = cylinder(0.3, 0.5, 1.4, segs=24, smooth=False)
    _assert_mesh_ok(cyl_s, 24, 24, "cyl smooth")
    _assert_mesh_ok(cyl_f, 24, 24, "cyl flat")
    assert_true(_normals_differ(cyl_s, cyl_f), "cyl smooth vs flat")

    var con_s = cone(0.5, 1.2, segs=20, smooth=True)
    var con_f = cone(0.5, 1.2, segs=20, smooth=False)
    _assert_mesh_ok(con_s, 20, 20, "cone smooth")
    _assert_mesh_ok(con_f, 20, 20, "cone flat")
    assert_true(_normals_differ(con_s, con_f), "cone smooth vs flat")

    var tor_s = torus(1.0, 0.25, segs=24, sides=12, smooth=True)
    var tor_f = torus(1.0, 0.25, segs=24, sides=12, smooth=False)
    _assert_mesh_ok(tor_s, 64, 64, "torus smooth")
    _assert_mesh_ok(tor_f, 64, 64, "torus flat")
    assert_true(_normals_differ(tor_s, tor_f), "torus smooth vs flat")

    var knot = torus_knot(2, 3, 1.0, 0.22, segs=64, sides=10, smooth=True)
    _assert_mesh_ok(knot, 64, 64, "torus_knot")

    var cap = capsule(0.35, 1.0, segs=16, smooth=True)
    _assert_mesh_ok(cap, 24, 24, "capsule")

    var d = disc(0.8, segs=24, smooth=True)
    _assert_mesh_ok(d, 16, 16, "disc")

    var g = grid(4.0, 4.0, nx=8, nz=8, smooth=True)
    _assert_mesh_ok(g, 81, 128, "grid")

    # Degenerate and clamping checks
    _assert_empty_ok(box(0.0, 1.0, 1.0), "box zero")
    _assert_empty_ok(box(-1.0, 1.0, 1.0), "box neg")
    _assert_empty_ok(sphere(0.0), "sphere zero")
    _assert_empty_ok(icosahedron(-0.5), "ico neg")
    _assert_empty_ok(cylinder(0.0, 0.0, 1.0), "cyl zero radii")
    _assert_empty_ok(cone(0.0, 1.0), "cone zero")
    _assert_empty_ok(torus(1.0, 1.5), "torus minor>=major")
    _assert_empty_ok(torus_knot(0, 3, 1.0, 0.2), "torus_knot p=0")
    _assert_empty_ok(capsule(0.4, 0.0), "capsule h=0")
    _assert_empty_ok(disc(-1.0), "disc neg")
    _assert_empty_ok(grid(0.0, 4.0), "grid zero")

    _assert_mesh_ok(sphere(0.5, segs=0), 3, 4, "sphere segs=0 clamp")
    var ico_clamp = icosahedron(0.5, detail=16)
    _assert_mesh_ok(ico_clamp, 100, 100, "ico detail=16 clamp")
    assert_true(ico_clamp.triangle_count() <= 250000, "ico triangle cap")
    _assert_mesh_ok(box(1.0, 1.0, 1.0, bevel=10.0), 24, 12, "box extreme bevel")
    _assert_mesh_ok(box(1.0, 1.0, 1.0, bevel=-5.0), 24, 12, "box neg bevel")


def test_splines_profiles_and_heightfield() raises:
    var prof: List[Vec2] = [Vec2(0.0, 0.0), Vec2(0.4, 0.0), Vec2(0.3, 0.6), Vec2(0.45, 1.1), Vec2(0.0, 1.2)]
    var m_lathe = lathe(prof, segs=24, smooth=True)
    _assert_mesh_ok(m_lathe, 24, 24, "lathe")
    _assert_empty_ok(lathe(prof, segs=0), "lathe segs=0")
    var prof1: List[Vec2] = [Vec2(0.5, 0.0)]
    _assert_empty_ok(lathe(prof1, segs=12), "lathe <2 pts")

    # Concave L-polygon XY -> Z extrude
    var l_poly: List[Vec2] = [
        Vec2(-0.6, -0.4), Vec2(0.6, -0.4), Vec2(0.6, 0.0),
        Vec2(0.0, 0.0), Vec2(0.0, 0.6), Vec2(-0.6, 0.6),
    ]
    var m_ext = extrude(l_poly, depth=0.8, bevel=0.0, smooth=False)
    var m_ext_b = extrude(l_poly, depth=0.8, bevel=0.05, smooth=True)
    _assert_mesh_ok(m_ext, 12, 12, "extrude")
    _assert_mesh_ok(m_ext_b, 24, 24, "extrude beveled")
    assert_true(m_ext_b.triangle_count() > m_ext.triangle_count(), "beveled extrude > unbeveled")

    var col_poly: List[Vec2] = [Vec2(0.0, 0.0), Vec2(1.0, 0.0), Vec2(2.0, 0.0)]
    _assert_empty_ok(extrude(col_poly, depth=1.0), "extrude collinear")
    _assert_empty_ok(extrude(l_poly, depth=0.0), "extrude depth=0")

    var pts: List[Vec3] = [
        Vec3(-2.0, 0.0, 0.0), Vec3(-0.6, 0.6, 0.3), Vec3(0.7, 0.2, -0.4), Vec3(2.0, 0.8, 0.0)
    ]
    var m_tube = tube(pts, radius=0.14, segs=24, sides=10, smooth=True)
    var m_tvar = tube_var(pts, _taper_radius_fn, segs=24, sides=10, smooth=True)
    _assert_mesh_ok(m_tube, 24, 24, "tube")
    _assert_mesh_ok(m_tvar, 24, 24, "tube_var")
    assert_true(_max_pos_delta(m_tube, m_tvar) > Float32(0.02), "tube_var differs from constant")
    _assert_empty_ok(tube(pts, radius=0.0), "tube radius=0")
    _assert_empty_ok(tube_var(pts, _zero_radius_fn), "tube_var zero radius")

    var hf = heightfield(12.0, 12.0, 20, 20, _test_height_fn, smooth=True)
    _assert_mesh_ok(hf, 21 * 21, 20 * 20 * 2, "heightfield")
    var hf0 = heightfield(4.0, 4.0, 0, 0, _zero_height_fn)
    _assert_mesh_ok(hf0, 4, 2, "heightfield nx=0,nz=0 clamp")


def _plus_z_cap_area(mesh: NativeMesh, z_target: Float32) -> Float64:
    var area = 0.0
    var tc = mesh.triangle_count()
    for ti in range(tc):
        var i0 = mesh.indices[ti * 3]
        var i1 = mesh.indices[ti * 3 + 1]
        var i2 = mesh.indices[ti * 3 + 2]
        var z0 = mesh.positions[i0 * 3 + 2]
        var z1 = mesh.positions[i1 * 3 + 2]
        var z2 = mesh.positions[i2 * 3 + 2]
        if abs(z0 - z_target) < Float32(1e-4) and abs(z1 - z_target) < Float32(1e-4) and abs(z2 - z_target) < Float32(1e-4):
            var x0 = Float64(mesh.positions[i0 * 3]); var y0 = Float64(mesh.positions[i0 * 3 + 1])
            var x1 = Float64(mesh.positions[i1 * 3]); var y1 = Float64(mesh.positions[i1 * 3 + 1])
            var x2 = Float64(mesh.positions[i2 * 3]); var y2 = Float64(mesh.positions[i2 * 3 + 1])
            area += 0.5 * abs((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))
    return area


def test_extrude_concave_and_duplicate_regressions() raises:
    # 0. Bevel-effectiveness: 2x2 square at bevel=0.05 vs bevel=0.40 and 1x1 unit square at bevel=0.05
    var sq_2x2: List[Vec2] = [
        Vec2(0.0, 0.0), Vec2(2.0, 0.0), Vec2(2.0, 2.0), Vec2(0.0, 2.0),
    ]
    var m_sq_05 = extrude(sq_2x2, depth=1.0, bevel=0.05, smooth=False)
    var m_sq_40 = extrude(sq_2x2, depth=1.0, bevel=0.40, smooth=False)
    _assert_mesh_ok(m_sq_05, 24, 150, "sq_2x2 bevel=0.05")
    _assert_mesh_ok(m_sq_40, 24, 150, "sq_2x2 bevel=0.40")
    assert_equal(_unpaired_half_edge_count(m_sq_05), 0, "sq_2x2 bevel=0.05 watertight")
    assert_equal(_unpaired_half_edge_count(m_sq_40), 0, "sq_2x2 bevel=0.40 watertight")
    assert_true(_max_pos_delta(m_sq_05, m_sq_40) > Float32(0.05), "sq_2x2 bevel=0.05 vs 0.40 vertex positions must differ")
    var area_sq_05 = _plus_z_cap_area(m_sq_05, Float32(0.5))
    var area_sq_40 = _plus_z_cap_area(m_sq_40, Float32(0.5))
    assert_true(area_sq_05 > 3.50 and area_sq_05 < 3.92, "sq_2x2 bevel=0.05 +Z cap area < 3.92, got " + String(area_sq_05))
    assert_true(area_sq_40 > 2.50 and area_sq_40 < 3.30, "sq_2x2 bevel=0.40 +Z cap area < 3.30, got " + String(area_sq_40))
    assert_true(area_sq_40 < area_sq_05, "sq_2x2 bevel=0.40 cap area < bevel=0.05 cap area")

    var unit_sq: List[Vec2] = [
        Vec2(0.0, 0.0), Vec2(1.0, 0.0), Vec2(1.0, 1.0), Vec2(0.0, 1.0),
    ]
    var m_unit_05 = extrude(unit_sq, depth=1.0, bevel=0.05, smooth=True)
    _assert_mesh_ok(m_unit_05, 24, 150, "unit_sq bevel=0.05")
    assert_equal(_unpaired_half_edge_count(m_unit_05), 0, "unit_sq bevel=0.05 watertight")
    var vol_unit_05 = _signed_volume(m_unit_05)
    assert_true(vol_unit_05 > 0.90 and vol_unit_05 < 0.999, "unit_sq bevel=0.05 chamfered volume < 0.999, got " + String(vol_unit_05))

    # 1. Concave L-shape (`bevel=0.0`, `bevel=0.05` flat/smooth, and `bevel=0.40` smooth)
    var l_shape: List[Vec2] = [
        Vec2(0.0, 0.0), Vec2(4.0, 0.0), Vec2(4.0, 0.5),
        Vec2(0.5, 0.5), Vec2(0.5, 4.0), Vec2(0.0, 4.0),
    ]
    for bev_idx in range(4):
        var bev = Float32(0.0) if bev_idx == 0 else (Float32(0.40) if bev_idx == 3 else Float32(0.05))
        var sm = (bev_idx >= 2)
        var m = extrude(l_shape, depth=1.0, bevel=bev, smooth=sm)
        var min_tris = 201 if bev_idx >= 1 else 12
        _assert_mesh_ok(m, 12, min_tris, "L-shape extrude bev=" + String(bev))
        assert_equal(_unpaired_half_edge_count(m), 0, "L-shape watertight manifold bev=" + String(bev))
        if bev_idx == 2:
            assert_equal(m.triangle_count(), 284, "L-shape bevel=0.05 smooth tri count")

        var plus_z_area = _plus_z_cap_area(m, Float32(0.5))
        var exterior_tris = 0
        var tc = m.triangle_count()
        for ti in range(tc):
            var i0 = m.indices[ti * 3]
            var i1 = m.indices[ti * 3 + 1]
            var i2 = m.indices[ti * 3 + 2]
            var z0 = m.positions[i0 * 3 + 2]
            var z1 = m.positions[i1 * 3 + 2]
            var z2 = m.positions[i2 * 3 + 2]
            if abs(z0 - Float32(0.5)) < Float32(1e-4) and abs(z1 - Float32(0.5)) < Float32(1e-4) and abs(z2 - Float32(0.5)) < Float32(1e-4):
                var x0 = Float64(m.positions[i0 * 3]); var y0 = Float64(m.positions[i0 * 3 + 1])
                var x1 = Float64(m.positions[i1 * 3]); var y1 = Float64(m.positions[i1 * 3 + 1])
                var x2 = Float64(m.positions[i2 * 3]); var y2 = Float64(m.positions[i2 * 3 + 1])
                var cx = (x0 + x1 + x2) / 3.0
                var cy = (y0 + y1 + y2) / 3.0
                if cx > 0.6 and cy > 0.6:
                    exterior_tris += 1
        assert_true(plus_z_area > 1.5 and plus_z_area <= 3.7501, "L-shape +Z cap area <= 3.75, got " + String(plus_z_area))
        if bev_idx == 3:
            assert_true(plus_z_area < 3.65, "L-shape bevel=0.40 +Z cap area < 3.65, got " + String(plus_z_area))
        assert_equal(exterior_tris, 0, "L-shape 0 exterior tris at (x>0.6, y>0.6)")

    # 2. Concave U-shape (`bevel=0.0` and `bevel=0.05` at depth=0.6 and depth=1.0)
    var u_shape: List[Vec2] = [
        Vec2(-1.0, -1.0), Vec2(1.0, -1.0), Vec2(1.0, 1.0), Vec2(0.5, 1.0),
        Vec2(0.5, -0.3), Vec2(-0.5, -0.3), Vec2(-0.5, 1.0), Vec2(-1.0, 1.0),
    ]
    var u_unbev_vol = _signed_volume(extrude(u_shape, depth=1.0, bevel=0.0, smooth=False))
    for bev_idx in range(3):
        var bev = Float32(0.0) if bev_idx == 0 else Float32(0.05)
        var d = Float32(1.0) if bev_idx == 2 else Float32(0.6)
        var m = extrude(u_shape, depth=d, bevel=bev, smooth=False)
        var min_tris = 200 if bev > Float32(0.0) else 16
        _assert_mesh_ok(m, 16, min_tris, "U-shape extrude bev=" + String(bev))
        assert_equal(_unpaired_half_edge_count(m), 0, "U-shape watertight manifold bev=" + String(bev))
        if bev_idx == 2:
            var u_bev_vol = _signed_volume(m)
            assert_true(u_bev_vol > u_unbev_vol * 0.95 and u_bev_vol < u_unbev_vol - 0.001, "U-shape depth=1.0 bevel=0.05 chamfered volume, got " + String(u_bev_vol) + " vs " + String(u_unbev_vol))

        var notch_tris = 0
        var tc = m.triangle_count()
        for ti in range(tc):
            var i0 = m.indices[ti * 3]
            var i1 = m.indices[ti * 3 + 1]
            var i2 = m.indices[ti * 3 + 2]
            var cx = (m.positions[i0 * 3] + m.positions[i1 * 3] + m.positions[i2 * 3]) / Float32(3.0)
            var cy = (m.positions[i0 * 3 + 1] + m.positions[i1 * 3 + 1] + m.positions[i2 * 3 + 1]) / Float32(3.0)
            if abs(cx) < Float32(0.45) and cy > Float32(-0.25) and cy < Float32(1.05):
                notch_tris += 1
        assert_equal(notch_tris, 0, "U-shape 0 notch tris bev=" + String(bev))

    # 3. Duplicate consecutive corner & wrap-around closing duplicate
    var dup_sq: List[Vec2] = [
        Vec2(0.0, 0.0), Vec2(0.5, 0.0), Vec2(1.0, 0.0),
        Vec2(1.0, 1.0), Vec2(1.0, 1.0), Vec2(0.0, 1.0),
    ]
    var m_dup_b = extrude(dup_sq, depth=1.0, bevel=0.05, smooth=False)
    _assert_mesh_ok(m_dup_b, 24, 150, "dup corner beveled")
    assert_equal(_unpaired_half_edge_count(m_dup_b), 0, "dup corner watertight")
    var vol_dup = _signed_volume(m_dup_b)
    assert_true(vol_dup > 0.90 and vol_dup < 0.999, "dup corner chamfered volume in (0.90, 0.999), got " + String(vol_dup))

    var wrap_sq: List[Vec2] = [
        Vec2(0.0, 0.0), Vec2(1.0, 0.0), Vec2(1.0, 1.0), Vec2(0.0, 1.0), Vec2(0.0, 0.0),
    ]
    var m_wrap_b = extrude(wrap_sq, depth=1.0, bevel=0.05, smooth=True)
    _assert_mesh_ok(m_wrap_b, 24, 150, "wrap-around dup beveled")
    assert_equal(_unpaired_half_edge_count(m_wrap_b), 0, "wrap-around dup watertight")
    var vol_wrap = _signed_volume(m_wrap_b)
    assert_true(vol_wrap > 0.90 and vol_wrap < 0.999, "wrap-around dup chamfered volume in (0.90, 0.999), got " + String(vol_wrap))

    var deg_dup: List[Vec2] = [Vec2(0.0, 0.0), Vec2(0.0, 0.0), Vec2(1.0, 0.0), Vec2(1.0, 0.0)]
    _assert_empty_ok(extrude(deg_dup, depth=1.0, bevel=0.05), "all-dup <3 distinct pts")


def test_mesh_sculpting_and_composition_ops() raises:
    var sph = sphere(0.7, segs=18, smooth=True)
    var m_disp = displace(sph, _disp_wave_fn)
    _assert_mesh_ok(m_disp, 20, 20, "displace")
    assert_true(_max_pos_delta(sph, m_disp) > Float32(0.01), "displace moves verts")
    _assert_mesh_ok(displace(sph, _disp_delta_only_fn), 20, 20, "displace safe fallback")

    var tall_box = box(0.6, 2.0, 0.6, bevel=0.0, smooth=False)
    var m_twist = twist(tall_box, Float32(1.2))
    _assert_mesh_ok(m_twist, 8, 12, "twist")
    assert_true(_max_pos_delta(tall_box, m_twist) > Float32(0.01), "twist moves verts")

    var m_bend_y = bend(tall_box, Float32(0.8))
    _assert_mesh_ok(m_bend_y, 8, 12, "bend Y")
    assert_true(_max_pos_delta(tall_box, m_bend_y) > Float32(0.01), "bend Y moves verts")

    # Long X deck should arch cleanly in Y
    var deck_poly: List[Vec2] = [
        Vec2(-5.0, -0.15), Vec2(0.0, -0.15), Vec2(5.0, -0.15),
        Vec2(5.0, 0.15), Vec2(0.0, 0.15), Vec2(-5.0, 0.15),
    ]
    var deck_raw = extrude(deck_poly, depth=2.0, bevel=0.0, smooth=False)
    var deck_bent = bend(deck_raw, Float32(0.5))
    _assert_mesh_ok(deck_bent, 12, 12, "bend X deck")
    var center_y = Float32(-1e9)
    var end_y = Float32(1e9)
    for vi in range(deck_bent.vertex_count()):
        var vx = deck_bent.positions[vi * 3]
        var vy = deck_bent.positions[vi * 3 + 1]
        if abs(vx) < Float32(0.5):
            center_y = max(center_y, vy)
        if abs(vx) > Float32(4.0):
            end_y = min(end_y, vy)
    assert_true(center_y > end_y + Float32(0.3), "X-dominant bend must arch downward at ends")

    var m_taper = taper(cylinder(0.5, 0.5, 2.0, segs=16), Float32(0.5))
    _assert_mesh_ok(m_taper, 16, 16, "taper")

    var empty_list = List[NativeMesh]()
    _assert_empty_ok(merge(empty_list), "merge empty")
    var mixed: List[NativeMesh] = [NativeMesh(), box(0.5, 0.5, 0.5), sphere(0.4, segs=12)]
    var merged = merge(mixed)
    _assert_mesh_ok(merged, 20, 20, "merge mixed")

    var b1 = box(1.0, 1.0, 1.0, bevel=0.0, smooth=False)
    var n0 = recompute_normals(b1, Float32(0.0))
    var n30 = recompute_normals(b1, Float32(30.0))
    var n95 = recompute_normals(b1, Float32(95.0))
    var n180 = recompute_normals(b1, Float32(180.0))
    _assert_mesh_ok(n0, 8, 12, "recompute 0")
    _assert_mesh_ok(n30, 8, 12, "recompute 30")
    _assert_mesh_ok(n95, 8, 12, "recompute 95")
    _assert_mesh_ok(n180, 8, 12, "recompute 180")
    assert_true(_normals_differ(n30, n95), "30 deg vs 95 deg normals must differ")
    assert_true(n0.vertex_count() >= n180.vertex_count(), "0 deg >= 180 deg verts")

    var ico0 = icosahedron(0.8, detail=0, smooth=True)
    var ico_s1 = subdivide(ico0, levels=1)
    _assert_mesh_ok(ico_s1, ico0.vertex_count(), ico0.triangle_count() * 4, "subdivide 1")
    var box_s0 = subdivide(b1, levels=0)
    assert_equal(box_s0.triangle_count(), b1.triangle_count(), "subdivide 0")
    var box_s10 = subdivide(b1, levels=10)
    _assert_mesh_ok(box_s10, 24, 48, "subdivide 10 clamp")
    assert_true(box_s10.triangle_count() <= 250000, "subdivide 10 triangle cap")
    _assert_empty_ok(subdivide(NativeMesh(), levels=2), "subdivide empty")


def test_stage_scatter_determinism_mask_align_and_render() raises:
    var terrain = heightfield(18.0, 18.0, 24, 24, _test_height_fn, smooth=True)
    var p_a = sample_surface_scatter(terrain, count=30, min_dist=1.2, seed=42)
    var p_b = sample_surface_scatter(terrain, count=30, min_dist=1.2, seed=42)
    var p_c = sample_surface_scatter(terrain, count=30, min_dist=1.2, seed=99)
    assert_equal(len(p_a), len(p_b), "scatter deterministic count")
    assert_true(len(p_a) > 0, "scatter non-empty")
    for i in range(len(p_a)):
        assert_true((p_a[i].pos - p_b[i].pos).length_squared() < Float32(1e-10), "scatter deterministic pos")
    # Distinct seed diverges
    assert_true((p_a[0].pos - p_c[0].pos).length_squared() > Float32(1e-5), "distinct seed diverges")
    # Exact min_dist Poisson spacing
    for i in range(len(p_a)):
        for j in range(i + 1, len(p_a)):
            var dist = (p_a[i].pos - p_a[j].pos).length()
            assert_true(dist >= Float32(1.2 - 1e-4), "min_dist violated: " + String(dist))

    # Mask threshold filtering & >1.0 rejection
    var flat = grid(16.0, 16.0, 16, 16)
    var m0 = sample_surface_scatter(flat, count=40, min_dist=0.5, seed=99, noise_mask_threshold=0.0)
    var m75 = sample_surface_scatter(flat, count=40, min_dist=0.5, seed=99, noise_mask_threshold=0.75)
    var m96 = sample_surface_scatter(flat, count=40, min_dist=0.5, seed=99, noise_mask_threshold=0.96)
    var m150 = sample_surface_scatter(flat, count=40, min_dist=0.5, seed=99, noise_mask_threshold=1.5)
    assert_true(len(m75) > 0 and len(m75) <= len(m0), "mask threshold 0.75 remains populated")
    var mask_diffs = 0
    for i in range(min(len(m0), len(m75))):
        if (m0[i].pos - m75[i].pos).length_squared() > Float32(1e-4):
            mask_diffs += 1
    assert_true(mask_diffs > 0 or len(m75) != len(m0), "mask threshold 0.75 alters placements")
    assert_true(len(m96) < len(m0), "high mask threshold 0.96 reduces count")
    assert_equal(len(m150), 0, "mask threshold > 1.0 rejects 100%")

    # Inverted scale_min > scale_max swaps cleanly
    var m_inv = sample_surface_scatter(flat, count=12, min_dist=0.5, seed=5, scale_min=2.0, scale_max=0.5)
    assert_true(len(m_inv) == 12)
    for i in range(len(m_inv)):
        assert_true(m_inv[i].scale >= Float32(0.5) and m_inv[i].scale <= Float32(2.0), "swapped scale bounds")

    # align_normal on curved sphere
    var sph = sphere(3.0, segs=20)
    var m_align = sample_surface_scatter(sph, count=20, min_dist=0.5, seed=17, align_normal=True)
    var non_up_aligned = 0
    for i in range(len(m_align)):
        var up_rot = m_align[i].rot.rotate(Vec3(0.0, 1.0, 0.0))
        if up_rot.dot(m_align[i].normal) > Float32(0.95) and abs(m_align[i].normal.y) < Float32(0.8):
            non_up_aligned += 1
    assert_true(non_up_aligned > 0, "align_normal aligns local +Y with surface normal")

    # Stage3D.scatter + standalone scatter() + PNG capture
    var stage = Stage3D("Test M2 Scatter", width=320, height=180, mood="golden_hour", headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU=1 requires Vulkan")
    var terrain_mat = StageMaterial.pbr(Vec3(0.28, 0.44, 0.22), roughness=0.85)
    var prop_mat = StageMaterial.pbr(Vec3(0.75, 0.42, 0.20), roughness=0.5)
    _ = stage.add(terrain, terrain_mat)
    var proto = cone(0.4, 1.3, segs=12)
    var h1 = stage.scatter(proto, prop_mat, terrain, count=20, min_dist=1.0, seed=42)
    var h2 = scatter(stage, proto, prop_mat, terrain, count=10, min_dist=1.0, seed=77)
    assert_true(len(h1) > 0 and len(h2) > 0, "Stage3D.scatter and scatter() return handles")
    # Edge/empty guards on Stage3D.scatter
    assert_equal(len(stage.scatter(NativeMesh(), prop_mat, terrain, count=5)), 0)
    assert_equal(len(stage.scatter(proto, prop_mat, NativeMesh(), count=5)), 0)
    assert_equal(len(stage.scatter(proto, prop_mat, terrain, count=-3)), 0)

    var out_png = "/tmp/test_flint_v5_m2_scatter.png"
    stage.set_camera(Vec3(8.0, 6.0, 10.0), Vec3(0.0, 0.5, 0.0))
    assert_true(stage.capture_shot(out_png), "capture_shot succeeded")
    stage.app.shutdown()

    var png_bytes = read_bytes(out_png)
    assert_true(len(png_bytes) > 100, "PNG non-empty")
    var decoded = decode_png(png_bytes)
    assert_equal(decoded.width, 320)
    assert_equal(decoded.height, 180)
    _ = remove_file(out_png)


def _assert_all_finite_mesh(mesh: NativeMesh, label: String) raises:
    assert_true(isfinite(mesh.bounds_radius), label + ": non-finite bounds_radius")
    for i in range(len(mesh.positions)):
        assert_true(isfinite(mesh.positions[i]), label + ": non-finite position")
    for i in range(len(mesh.normals)):
        assert_true(isfinite(mesh.normals[i]), label + ": non-finite normal")
    for i in range(len(mesh.texcoords)):
        assert_true(isfinite(mesh.texcoords[i]), label + ": non-finite uv")


def test_shapes_bend_extreme_span_and_nan_sanitization() raises:
    var nan32 = quiet_nan()
    var inf32 = infinity()
    var ninf32 = -infinity()

    # C1-G4a: bend on extreme 1e38 spans along X, Z, Y with small & large angles
    var huge_x = box(Float32(1e38), Float32(1.0), Float32(1.0))
    _assert_all_finite_mesh(bend(huge_x, Float32(1e-4)), "bend huge_x 1e-4")
    _assert_all_finite_mesh(bend(huge_x, Float32(2.0)), "bend huge_x 2.0")

    var huge_z = box(Float32(1.0), Float32(1.0), Float32(1e38))
    _assert_all_finite_mesh(bend(huge_z, Float32(1e-4)), "bend huge_z 1e-4")

    var huge_y = box(Float32(1.0), Float32(1e38), Float32(1.0))
    _assert_all_finite_mesh(bend(huge_y, Float32(1e-4)), "bend huge_y 1e-4")

    # C1-G4b: NaN/Inf sanitization across displace, twist, bend, taper, merge, recompute_normals, subdivide
    var corrupt = box(1.0, 1.0, 1.0)
    corrupt.positions[0] = nan32
    corrupt.positions[1] = inf32
    corrupt.positions[2] = ninf32
    corrupt.texcoords[0] = nan32
    corrupt.texcoords[1] = inf32

    _assert_all_finite_mesh(displace(corrupt, _disp_wave_fn), "displace corrupt wave")
    _assert_all_finite_mesh(displace(corrupt, _disp_nan_fn), "displace corrupt nan fn")
    _assert_all_finite_mesh(twist(corrupt, Float32(1.0)), "twist corrupt 1.0")
    _assert_all_finite_mesh(twist(corrupt, Float32(0.0)), "twist corrupt 0.0")
    _assert_all_finite_mesh(twist(corrupt, nan32), "twist corrupt nan")
    _assert_all_finite_mesh(bend(corrupt, Float32(0.5)), "bend corrupt 0.5")
    _assert_all_finite_mesh(bend(corrupt, Float32(0.0)), "bend corrupt 0.0")
    _assert_all_finite_mesh(bend(corrupt, nan32), "bend corrupt nan")
    _assert_all_finite_mesh(taper(corrupt, Float32(0.5)), "taper corrupt 0.5")
    _assert_all_finite_mesh(taper(corrupt, Float32(0.0)), "taper corrupt 0.0")
    _assert_all_finite_mesh(taper(corrupt, nan32), "taper corrupt nan")
    var m_list: List[NativeMesh] = [corrupt.copy(), box(0.5, 0.5, 0.5)]
    _assert_all_finite_mesh(merge(m_list), "merge corrupt")
    _assert_all_finite_mesh(recompute_normals(corrupt, Float32(60.0)), "recompute_normals corrupt")
    _assert_all_finite_mesh(subdivide(corrupt, levels=1), "subdivide corrupt 1")
    _assert_all_finite_mesh(subdivide(corrupt, levels=0), "subdivide corrupt 0")


def _huge_radius_fn(_t: Float32) -> Float32:
    return Float32(1e38)


def test_shapes_extreme_bounds_uvs_normal_sanitization_and_scatter_guards() raises:
    var nan32 = quiet_nan()
    var inf32 = infinity()
    var ninf32 = -infinity()

    # 1. P13-G2 & P13-G3: 2e38/1e38 primitives and spline/profile generators produce finite bounds_radius & UVs
    var h_sq: List[Vec2] = [
        Vec2(Float32(-1e38), Float32(-1e38)),
        Vec2(Float32(1e38), Float32(-1e38)),
        Vec2(Float32(1e38), Float32(1e38)),
        Vec2(Float32(-1e38), Float32(1e38)),
    ]
    var h_lathe: List[Vec2] = [Vec2(Float32(1e38), Float32(0.0)), Vec2(Float32(1e38), Float32(1e38))]
    var h_pts: List[Vec3] = [Vec3(Float32(-1e38), 0.0, 0.0), Vec3(Float32(1e38), 0.0, 0.0)]

    for m in [
        box(Float32(2e38), Float32(2e38), Float32(2e38), bevel=0.0, smooth=False),
        box(Float32(2e38), Float32(2e38), Float32(2e38), bevel=Float32(1e37), smooth=True),
        sphere(Float32(2e38), segs=12, smooth=True),
        sphere(Float32(2e38), segs=12, smooth=False),
        icosahedron(Float32(2e38), detail=1, smooth=True),
        cylinder(Float32(2e38), Float32(2e38), Float32(2e38), segs=12, smooth=True),
        cone(Float32(2e38), Float32(2e38), segs=12, smooth=True),
        torus(Float32(2e38), Float32(0.5e38), segs=16, sides=8, smooth=True),
        torus_knot(2, 3, Float32(1e38), Float32(1e37), segs=24, sides=6, smooth=True),
        capsule(Float32(2e38), Float32(2e38), segs=12, smooth=True),
        capsule(Float32(2e38), Float32(2e38), segs=12, smooth=False),
        disc(Float32(2e38), segs=12, smooth=True),
        grid(Float32(2e38), Float32(2e38), nx=4, nz=4, smooth=True),
        heightfield(Float32(2e38), Float32(2e38), 4, 4, _zero_height_fn, smooth=True),
        lathe(h_lathe, segs=8, smooth=True),
        lathe(h_lathe, segs=8, smooth=False),
        extrude(h_sq, depth=Float32(2e38), bevel=0.0, smooth=False),
        extrude(h_sq, depth=Float32(2e38), bevel=Float32(1e37), smooth=True),
        tube(h_pts, radius=Float32(1e37), segs=8, sides=6, smooth=True),
        tube_var(h_pts, _huge_radius_fn, segs=8, sides=6, smooth=True),
    ]:
        _assert_all_finite_mesh(m, "extreme 2e38 shape")
        assert_true(m.bounds_radius > Float32(0.0), "extreme shape bounds_radius must be > 0")

    # 2. P13-G4: NaN/Inf normals sanitized on no-op/early-return paths
    var bad_nrm = box(1.0, 1.0, 1.0)
    bad_nrm.normals[0] = nan32
    bad_nrm.normals[1] = inf32
    bad_nrm.normals[2] = ninf32
    bad_nrm.normals[3] = nan32
    for m_nrm in [
        subdivide(bad_nrm, levels=0),
        twist(bad_nrm, Float32(0.0)),
        bend(bad_nrm, Float32(0.0)),
        taper(bad_nrm, Float32(0.0)),
        recompute_normals(bad_nrm, Float32(60.0)),
    ]:
        _assert_all_finite_mesh(m_nrm, "nan normal early-return sanitize")

    # 3. P13-G5: _scatter_sampler extreme min_dist / huge grid / NaN/Inf args
    var g100 = grid(100.0, 100.0, 4, 4)
    var s_tiny = sample_surface_scatter(g100, count=8, min_dist=Float32(1e-35), seed=1)
    assert_equal(len(s_tiny), 8)
    for sp in s_tiny:
        assert_true(isfinite(sp.pos.x) and isfinite(sp.pos.y) and isfinite(sp.pos.z))
        assert_true(isfinite(sp.rot.x) and isfinite(sp.rot.y) and isfinite(sp.rot.z) and isfinite(sp.rot.w))
        assert_true(isfinite(sp.scale))

    var s_sub = sample_surface_scatter(g100, count=8, min_dist=Float32(1e-40), seed=2)
    assert_equal(len(s_sub), 8)

    var g_huge = grid(Float32(1e9), Float32(1e9), 4, 4)
    var s_huge = sample_surface_scatter(g_huge, count=8, min_dist=Float32(1e-12), seed=3)
    assert_equal(len(s_huge), 8)
    for sp in s_huge:
        assert_true(isfinite(sp.pos.x) and isfinite(sp.pos.y) and isfinite(sp.pos.z))

    var s_nan = sample_surface_scatter(
        g100, count=8, min_dist=nan32, seed=4, yaw_jitter=inf32, scale_min=nan32, scale_max=ninf32, tilt_max_deg=inf32, noise_mask_threshold=nan32
    )
    assert_equal(len(s_nan), 8)

    # 4. P13-G6: lathe zero-radius / negative-radius degenerate profiles return empty NativeMesh()
    _assert_empty_ok(lathe([Vec2(0.0, 0.0), Vec2(0.0, 1.0)], segs=8), "lathe zero-radius")
    _assert_empty_ok(lathe([Vec2(-1.0, 0.0), Vec2(-0.5, 1.0)], segs=8), "lathe negative-radius")


def test_tier5_noise_ub_torus_and_tube_var_regressions() raises:
    # 1. T5-G1: noise.mojo huge-coordinate fptosi UB / SIGSEGV / cellular collapse regressions
    var coords: List[Float32] = [
        Float32(1.0e7),
        Float32(-1.0e7),
        Float32(1.0e14),
        Float32(1.0e20),
        Float32(-1.0e20),
        Float32(2.0e20),
        Float32(1.0e38),
        Float32(-3.4e38),
    ]
    var v_set = List[Float32]()
    var w_set = List[Float32]()
    for ci in range(len(coords)):
        var c = coords[ci]
        var c2 = coords[(ci + 1) % len(coords)]
        var s2 = simplex2d(c, c, seed=7)
        var s3 = simplex3d(c, c2, c, seed=7)
        var f2 = fbm2d(c, c2, octaves=6, lacunarity=2.5, seed=7)
        var f3 = fbm3d(c, c2, c, octaves=6, lacunarity=2.5, seed=7)
        var r2 = ridged2d(c, c2, octaves=6, lacunarity=2.5, seed=7)
        var r3 = ridged3d(c, c2, c, octaves=6, lacunarity=2.5, seed=7)
        var v2 = voronoi2d(c, c2, seed=7)
        var v3 = voronoi3d(c, c2, c, seed=7)
        var w2 = worley2d(c, c2, seed=7)
        var w3 = worley3d(c, c2, c, seed=7)
        assert_true(isfinite(s2) and s2 >= Float32(-1.0) and s2 <= Float32(1.0))
        assert_true(isfinite(s3) and s3 >= Float32(-1.0) and s3 <= Float32(1.0))
        assert_true(isfinite(f2) and f2 >= Float32(-1.0) and f2 <= Float32(1.0))
        assert_true(isfinite(f3) and f3 >= Float32(-1.0) and f3 <= Float32(1.0))
        assert_true(isfinite(r2) and r2 >= Float32(0.0) and r2 <= Float32(1.0))
        assert_true(isfinite(r3) and r3 >= Float32(0.0) and r3 <= Float32(1.0))
        assert_true(isfinite(v2) and v2 >= Float32(0.0) and v2 <= Float32(1.0))
        assert_true(isfinite(v3) and v3 >= Float32(0.0) and v3 <= Float32(1.0))
        assert_true(isfinite(w2) and w2 >= Float32(0.0) and w2 <= Float32(1.0))
        assert_true(isfinite(w3) and w3 >= Float32(0.0) and w3 <= Float32(1.0))
        # Determinism check
        assert_equal(s2, simplex2d(c, c, seed=7))
        assert_equal(v2, voronoi2d(c, c2, seed=7))
        v_set.append(v2)
        w_set.append(w2)
    # Cellular noise must not collapse to constant 0.0 / 1.0 at huge coordinates
    var v_distinct = False
    var w_distinct = False
    for i in range(1, len(v_set)):
        if abs(v_set[i] - v_set[0]) > Float32(1e-4):
            v_distinct = True
        if abs(w_set[i] - w_set[0]) > Float32(1e-4):
            w_distinct = True
    assert_true(v_distinct, "voronoi must vary across huge coordinates")
    assert_true(w_distinct, "worley must vary across huge coordinates")
    # Overflowing lacunarity in fbm/ridged stays finite
    assert_true(isfinite(fbm2d(Float32(1.0), Float32(2.0), octaves=4, lacunarity=Float32(1e38))))
    assert_true(isfinite(ridged3d(Float32(0.0), Float32(1.0), Float32(2.0), octaves=4, lacunarity=Float32(1e38))))

    # 2. T5-G2: torus(2e38, 1.9e38) smooth & flat stay finite
    _assert_mesh_ok(torus(Float32(2e38), Float32(1.9e38), segs=16, sides=8, smooth=True), 64, 64, "torus 2e38/1.9e38 smooth")
    _assert_mesh_ok(torus(Float32(2e38), Float32(1.9e38), segs=16, sides=8, smooth=False), 64, 64, "torus 2e38/1.9e38 flat")

    # 3. T5-G3: tube_var multi-span 2e38 zig-zag UVs and 2e38 origin + 2e38 radius end-cap positions
    var zz_pts: List[Vec3] = [
        Vec3(Float32(-2e38), Float32(0.0), Float32(0.0)),
        Vec3(Float32(2e38), Float32(0.0), Float32(0.0)),
        Vec3(Float32(-2e38), Float32(1e37), Float32(0.0)),
        Vec3(Float32(2e38), Float32(1e37), Float32(0.0)),
    ]
    _assert_mesh_ok(tube_var(zz_pts, _huge_radius_fn, segs=3, sides=6, smooth=True), 20, 20, "tube_var zig-zag 2e38 open")
    _assert_mesh_ok(tube_var(zz_pts, _huge_radius_fn, segs=4, sides=6, smooth=True, closed=True), 20, 20, "tube_var zig-zag 2e38 closed")
    var cap_pts: List[Vec3] = [
        Vec3(Float32(2e38), Float32(0.0), Float32(0.0)),
        Vec3(Float32(2e38), Float32(1e38), Float32(0.0)),
    ]
    _assert_mesh_ok(tube_var(cap_pts, _huge_radius_fn, segs=4, sides=6, smooth=True), 20, 20, "tube_var cap 2e38+1e38")


def test_subd_showcase_separation_and_reexports() raises:
    var car_parts = build_subd_supercar_body_and_glass()
    var car_compat = subd_supercar_compat()
    assert_true(car_parts[0].triangle_count() > 0 and car_parts[1].triangle_count() > 0)
    assert_equal(car_parts[0].triangle_count(), car_compat[0].triangle_count())
    assert_equal(car_parts[1].triangle_count(), car_compat[1].triangle_count())
    var coaster = build_subd_coaster_car_shell(0)
    var coaster_compat = subd_coaster_compat(0)
    assert_true(coaster.triangle_count() > 0)
    assert_equal(coaster.triangle_count(), coaster_compat.triangle_count())
    var spinner = build_subd_spinner_hovercar_body_and_canopy()
    assert_true(spinner[0].triangle_count() > 0 and spinner[1].triangle_count() > 0)
    var traffic = build_subd_traffic_vehicle(0)
    assert_true(traffic.triangle_count() > 0)


def main() raises:
    test_noise_determinism_and_ranges()
    test_primitives_smooth_flat_uvs_and_bounds()
    test_splines_profiles_and_heightfield()
    test_extrude_concave_and_duplicate_regressions()
    test_mesh_sculpting_and_composition_ops()
    test_stage_scatter_determinism_mask_align_and_render()
    test_shapes_bend_extreme_span_and_nan_sanitization()
    test_shapes_extreme_bounds_uvs_normal_sanitization_and_scatter_guards()
    test_tier5_noise_ub_torus_and_tube_var_regressions()
    test_subd_showcase_separation_and_reexports()
    print("[PASS] test_flint_v5_procedural_shapes")
