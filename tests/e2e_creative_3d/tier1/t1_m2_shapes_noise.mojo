# PHASES: m2
"""Tier 1 Feature Coverage: Area A2 — Pure-Mojo Noise, Procedural Shapes, Splines & Deform/Composition Ops (F8, F9, F10, F11)."""

from std.math import abs, isfinite, sqrt
from e2e_creative_3d.common.creative_test_utils import (
    CreativeSuiteRunner,
    assert_equal,
    assert_mesh_valid,
    assert_png_valid_and_non_blank,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.platform.os import env_flag
from flint.procedural.noise import fbm, ridged, simplex2d, simplex3d, voronoi, worley
from flint.procedural.shapes import (
    bend,
    box,
    capsule,
    cone,
    cylinder,
    disc,
    displace,
    extrude,
    grid,
    heightfield,
    icosahedron,
    lathe,
    merge,
    recompute_normals,
    sphere,
    subdivide,
    taper,
    torus,
    torus_knot,
    tube,
    tube_var,
    twist,
)
from flint.sketch import Stage3D, StageMaterial


def _check_unit_normals(mesh: NativeMesh, label: String) raises:
    var vc = mesh.vertex_count()
    for i in range(vc):
        var nx = mesh.normals[i * 3 + 0]
        var ny = mesh.normals[i * 3 + 1]
        var nz = mesh.normals[i * 3 + 2]
        var nlen = sqrt(nx * nx + ny * ny + nz * nz)
        assert_true(
            abs(nlen - Float32(1.0)) < Float32(0.05),
            label + ": non-unit normal length=" + String(nlen),
        )


def _max_pos_delta(a: NativeMesh, b: NativeMesh) -> Float32:
    var n = min(len(a.positions), len(b.positions))
    var best = Float32(0.0)
    for i in range(n):
        var d = abs(a.positions[i] - b.positions[i])
        if d > best:
            best = d
    return best


def _normals_differ(a: NativeMesh, b: NativeMesh) -> Bool:
    if a.vertex_count() != b.vertex_count():
        return True
    var n = min(len(a.normals), len(b.normals))
    for i in range(n):
        if abs(a.normals[i] - b.normals[i]) > Float32(0.01):
            return True
    return False


def _radius_fn(t: Float32) -> Float32:
    return Float32(0.22) - Float32(0.12) * t


def _terrain_height(x: Float32, z: Float32) -> Float32:
    return fbm(x * Float32(0.25), z * Float32(0.25)) * Float32(1.5)


def _disp_fn(pos: Vec3, normal: Vec3) -> Vec3:
    var wave = simplex3d(pos.x * Float32(2.0), pos.y * Float32(2.0), pos.z * Float32(2.0))
    return normal * (Float32(0.18) * wave)


def _case_noise_all_six_deterministic() raises:
    var s2_min = Float32(1e9)
    var s2_max = Float32(-1e9)
    var s3_min = Float32(1e9)
    var s3_max = Float32(-1e9)
    var fbm_min = Float32(1e9)
    var fbm_max = Float32(-1e9)
    var rdg_min = Float32(1e9)
    var rdg_max = Float32(-1e9)
    var vor_min = Float32(1e9)
    var vor_max = Float32(-1e9)
    var wor_min = Float32(1e9)
    var wor_max = Float32(-1e9)

    for ix in range(-3, 4):
        for iz in range(-3, 4):
            var x = Float32(ix) * Float32(0.73) + Float32(0.19)
            var y = Float32(ix + iz) * Float32(0.41)
            var z = Float32(iz) * Float32(0.89) - Float32(0.37)

            var v_s2_a = simplex2d(x, z)
            var v_s2_b = simplex2d(x, z)
            assert_true(isfinite(v_s2_a) and v_s2_a == v_s2_b, "simplex2d determinism")
            s2_min = min(s2_min, v_s2_a)
            s2_max = max(s2_max, v_s2_a)

            var v_s3_a = simplex3d(x, y, z)
            var v_s3_b = simplex3d(x, y, z)
            assert_true(isfinite(v_s3_a) and v_s3_a == v_s3_b, "simplex3d determinism")
            s3_min = min(s3_min, v_s3_a)
            s3_max = max(s3_max, v_s3_a)

            var v_fbm_a = fbm(x, z)
            var v_fbm_b = fbm(x, z)
            assert_true(isfinite(v_fbm_a) and v_fbm_a == v_fbm_b, "fbm determinism")
            fbm_min = min(fbm_min, v_fbm_a)
            fbm_max = max(fbm_max, v_fbm_a)

            var v_rdg_a = ridged(x, z)
            var v_rdg_b = ridged(x, z)
            assert_true(isfinite(v_rdg_a) and v_rdg_a == v_rdg_b, "ridged determinism")
            rdg_min = min(rdg_min, v_rdg_a)
            rdg_max = max(rdg_max, v_rdg_a)

            var v_vor_a = voronoi(x, z)
            var v_vor_b = voronoi(x, z)
            assert_true(isfinite(v_vor_a) and v_vor_a == v_vor_b, "voronoi determinism")
            vor_min = min(vor_min, v_vor_a)
            vor_max = max(vor_max, v_vor_a)

            var v_wor_a = worley(x, z)
            var v_wor_b = worley(x, z)
            assert_true(isfinite(v_wor_a) and v_wor_a == v_wor_b, "worley determinism")
            wor_min = min(wor_min, v_wor_a)
            wor_max = max(wor_max, v_wor_a)

    assert_true(s2_max - s2_min > Float32(0.05), "simplex2d range collapsed")
    assert_true(s3_max - s3_min > Float32(0.05), "simplex3d range collapsed")
    assert_true(fbm_max - fbm_min > Float32(0.05), "fbm range collapsed")
    assert_true(rdg_max - rdg_min > Float32(0.05), "ridged range collapsed")
    assert_true(vor_max - vor_min > Float32(0.05), "voronoi range collapsed")
    assert_true(wor_max - wor_min > Float32(0.05), "worley range collapsed")


def _case_primitives_all_ten_smooth_and_flat() raises:
    var m_box_flat = box(1.2, 0.8, 0.6, bevel=0.0, smooth=False)
    var m_box_bev = box(1.2, 0.8, 0.6, bevel=0.05, smooth=True)
    var m_sph_s = sphere(0.6, segs=24, smooth=True)
    var m_sph_f = sphere(0.6, segs=24, smooth=False)
    var m_ico_s = icosahedron(0.7, detail=2, smooth=True)
    var m_ico_f = icosahedron(0.7, detail=2, smooth=False)
    var m_cyl_s = cylinder(0.3, 0.5, 1.4, segs=24, smooth=True)
    var m_cyl_f = cylinder(0.3, 0.5, 1.4, segs=24, smooth=False)
    var m_con_s = cone(0.5, 1.2, segs=24, smooth=True)
    var m_con_f = cone(0.5, 1.2, segs=24, smooth=False)
    var m_tor_s = torus(1.0, 0.25, segs=24, sides=12, smooth=True)
    var m_tor_f = torus(1.0, 0.25, segs=24, sides=12, smooth=False)
    var m_knot_s = torus_knot(p=2, q=3, major_r=1.0, minor_r=0.22, segs=64, sides=10, smooth=True)
    var m_knot_f = torus_knot(p=2, q=3, major_r=1.0, minor_r=0.22, segs=64, sides=10, smooth=False)
    var m_cap_s = capsule(0.35, 1.0, segs=16, smooth=True)
    var m_cap_f = capsule(0.35, 1.0, segs=16, smooth=False)
    var m_disc_s = disc(0.8, segs=24, smooth=True)
    var m_disc_f = disc(0.8, segs=24, smooth=False)
    var m_grid_s = grid(4.0, 4.0, nx=8, nz=8, smooth=True)
    var m_grid_f = grid(4.0, 4.0, nx=8, nz=8, smooth=False)

    assert_mesh_valid(m_box_flat, 8, 12, True, True, "box flat")
    assert_mesh_valid(m_box_bev, 12, 12, True, True, "box bevel")
    assert_true(
        m_box_bev.triangle_count() > m_box_flat.triangle_count(),
        "beveled box must produce more triangles than unbeveled box",
    )
    assert_mesh_valid(m_sph_s, 24, 24, True, True, "sphere smooth")
    assert_mesh_valid(m_sph_f, 24, 24, True, True, "sphere flat")
    assert_true(_normals_differ(m_sph_s, m_sph_f), "sphere smooth=True vs smooth=False must differ")
    assert_mesh_valid(m_ico_s, 12, 20, True, True, "icosahedron smooth")
    assert_mesh_valid(m_ico_f, 12, 20, True, True, "icosahedron flat")
    assert_mesh_valid(m_cyl_s, 24, 24, True, True, "cylinder smooth")
    assert_mesh_valid(m_cyl_f, 24, 24, True, True, "cylinder flat")
    assert_true(_normals_differ(m_cyl_s, m_cyl_f), "cylinder smooth=True vs smooth=False must differ")
    assert_mesh_valid(m_con_s, 16, 16, True, True, "cone smooth")
    assert_mesh_valid(m_con_f, 16, 16, True, True, "cone flat")
    assert_mesh_valid(m_tor_s, 64, 64, True, True, "torus smooth")
    assert_mesh_valid(m_tor_f, 64, 64, True, True, "torus flat")
    assert_true(_normals_differ(m_tor_s, m_tor_f), "torus smooth=True vs smooth=False must differ")
    assert_mesh_valid(m_knot_s, 64, 64, True, True, "torus_knot smooth")
    assert_mesh_valid(m_knot_f, 64, 64, True, True, "torus_knot flat")
    assert_mesh_valid(m_cap_s, 24, 24, True, True, "capsule smooth")
    assert_mesh_valid(m_cap_f, 24, 24, True, True, "capsule flat")
    assert_mesh_valid(m_disc_s, 16, 16, True, True, "disc smooth")
    assert_mesh_valid(m_disc_f, 16, 16, True, True, "disc flat")
    assert_mesh_valid(m_grid_s, 81, 128, True, True, "grid smooth")
    assert_mesh_valid(m_grid_f, 81, 128, True, True, "grid flat")

    _check_unit_normals(m_box_flat, "box flat")
    _check_unit_normals(m_box_bev, "box bevel")
    _check_unit_normals(m_sph_s, "sphere smooth")
    _check_unit_normals(m_ico_s, "icosahedron smooth")
    _check_unit_normals(m_cyl_s, "cylinder smooth")
    _check_unit_normals(m_con_s, "cone smooth")
    _check_unit_normals(m_tor_s, "torus smooth")
    _check_unit_normals(m_knot_s, "torus_knot smooth")
    _check_unit_normals(m_cap_s, "capsule smooth")
    _check_unit_normals(m_disc_s, "disc smooth")
    _check_unit_normals(m_grid_s, "grid smooth")


def _case_lathe_and_extrude_profiles() raises:
    var profile = List[Vec2]()
    profile.append(Vec2(0.0, 0.0))
    profile.append(Vec2(0.45, 0.0))
    profile.append(Vec2(0.32, 0.5))
    profile.append(Vec2(0.42, 1.0))
    profile.append(Vec2(0.18, 1.35))
    profile.append(Vec2(0.0, 1.4))
    var m_lathe = lathe(profile, segs=24, smooth=True)
    assert_mesh_valid(m_lathe, 24, 24, True, True, "lathe")
    _check_unit_normals(m_lathe, "lathe")

    var poly = List[Vec2]()
    poly.append(Vec2(-0.6, -0.4))
    poly.append(Vec2(0.6, -0.4))
    poly.append(Vec2(0.6, 0.0))
    poly.append(Vec2(0.0, 0.0))
    poly.append(Vec2(0.0, 0.6))
    poly.append(Vec2(-0.6, 0.6))
    var m_ext = extrude(poly, depth=0.6, bevel=0.0, smooth=False)
    var m_ext_bev = extrude(poly, depth=0.6, bevel=0.05, smooth=True)
    assert_mesh_valid(m_ext, 12, 12, True, True, "extrude")
    assert_mesh_valid(m_ext_bev, 12, 12, True, True, "extrude beveled")
    assert_true(
        m_ext_bev.triangle_count() > m_ext.triangle_count(),
        "beveled extrude must produce more triangles than unbeveled extrude",
    )


def _case_tube_and_tube_var_splines() raises:
    var pts = List[Vec3]()
    pts.append(Vec3(-2.0, 0.0, 0.0))
    pts.append(Vec3(-0.8, 0.8, 0.6))
    pts.append(Vec3(0.2, 1.2, -0.5))
    pts.append(Vec3(1.2, 0.6, 0.4))
    pts.append(Vec3(2.2, 0.1, 0.0))

    var m_tube = tube(pts, radius=0.16)
    var m_tvar = tube_var(pts, _radius_fn)
    assert_mesh_valid(m_tube, 24, 24, True, True, "tube")
    assert_mesh_valid(m_tvar, 24, 24, True, True, "tube_var")
    assert_true(
        m_tube.vertex_count() != m_tvar.vertex_count() or _max_pos_delta(m_tube, m_tvar) > Float32(0.02),
        "tube_var must measurably differ from constant-radius tube",
    )

    var min_x = Float32(1e9)
    var max_x = Float32(-1e9)
    for i in range(m_tvar.vertex_count()):
        var x = m_tvar.positions[i * 3 + 0]
        min_x = min(min_x, x)
        max_x = max(max_x, x)
    assert_true(max_x - min_x > Float32(3.5), "tube_var should span spline path")

    var straight = List[Vec3]()
    straight.append(Vec3(-2.0, 0.0, 0.0))
    straight.append(Vec3(-0.7, 0.0, 0.0))
    straight.append(Vec3(0.7, 0.0, 0.0))
    straight.append(Vec3(2.0, 0.0, 0.0))
    var s_var = tube_var(straight, _radius_fn)
    assert_mesh_valid(s_var, 24, 24, True, True, "straight tube_var")
    var r_start = Float32(0.0)
    var r_end = Float32(0.0)
    for i in range(s_var.vertex_count()):
        var vx = s_var.positions[i * 3 + 0]
        var vy = s_var.positions[i * 3 + 1]
        var vz = s_var.positions[i * 3 + 2]
        var rad = sqrt(vy * vy + vz * vz)
        if vx < Float32(-1.4):
            r_start = max(r_start, rad)
        elif vx > Float32(1.4):
            r_end = max(r_end, rad)
    assert_true(r_start > r_end + Float32(0.05), "tube_var radius must taper from start to end")


def _case_heightfield_with_fbm() raises:
    var hf = heightfield(12.0, 12.0, 24, 24, _terrain_height, smooth=True)
    assert_mesh_valid(hf, 25 * 25, 24 * 24 * 2, True, True, "heightfield")
    _check_unit_normals(hf, "heightfield")
    var min_y = Float32(1e9)
    var max_y = Float32(-1e9)
    for i in range(hf.vertex_count()):
        var y = hf.positions[i * 3 + 1]
        min_y = min(min_y, y)
        max_y = max(max_y, y)
    assert_true(max_y - min_y > Float32(0.05), "heightfield y relief too flat")


def _case_deform_ops_displace_twist_bend_taper() raises:
    var base_sph = sphere(0.8, segs=20, smooth=True)
    var base_box = box(0.6, 2.0, 0.6, bevel=0.0, smooth=False)
    var base_cyl = cylinder(0.5, 0.5, 2.0, segs=16, smooth=True)

    var m_disp = displace(base_sph, _disp_fn)
    var m_twist = twist(base_box, Float32(1.2))
    var m_bend = bend(base_box, Float32(0.8))
    var m_taper = taper(base_cyl, Float32(0.4))

    assert_mesh_valid(m_disp, 20, 20, True, True, "displace")
    assert_mesh_valid(m_twist, 8, 12, True, True, "twist")
    assert_mesh_valid(m_bend, 8, 12, True, True, "bend")
    assert_mesh_valid(m_taper, 16, 16, True, True, "taper")

    assert_true(_max_pos_delta(base_sph, m_disp) > Float32(0.01), "displace did not move vertices")
    assert_true(_max_pos_delta(base_box, m_twist) > Float32(0.01), "twist did not move vertices")
    assert_true(_max_pos_delta(base_box, m_bend) > Float32(0.01), "bend did not move vertices")
    assert_true(_max_pos_delta(base_cyl, m_taper) > Float32(0.01), "taper did not move vertices")


def _case_composition_merge_normals_subdivide() raises:
    var m1 = box(0.5, 0.5, 0.5, bevel=0.0, smooth=False)
    var m2 = sphere(0.5, segs=16, smooth=True)
    var m3 = cone(0.4, 1.0, segs=16, smooth=True)
    var expected_tris = m1.triangle_count() + m2.triangle_count() + m3.triangle_count()

    var list_m = List[NativeMesh]()
    list_m.append(m1.copy())
    list_m.append(m2.copy())
    list_m.append(m3.copy())
    var merged = merge(list_m)
    assert_mesh_valid(merged, 12, expected_tris, True, True, "merge")
    assert_equal(merged.triangle_count(), expected_tris, "merged triangle_count")

    var n_sharp = recompute_normals(m1, Float32(30.0))
    var n_smooth = recompute_normals(m1, Float32(95.0))
    assert_mesh_valid(n_sharp, 8, 12, True, True, "recompute_normals 30")
    assert_mesh_valid(n_smooth, 8, 12, True, True, "recompute_normals 95")
    _check_unit_normals(n_sharp, "recompute_normals 30")
    _check_unit_normals(n_smooth, "recompute_normals 95")
    assert_true(
        _normals_differ(n_sharp, n_smooth),
        "recompute_normals(30) vs (95) on 90-deg box must differ",
    )

    var cyl12 = cylinder(0.4, 0.4, 1.0, segs=12, smooth=False)
    var c_sharp = recompute_normals(cyl12, Float32(15.0))
    var c_smooth = recompute_normals(cyl12, Float32(85.0))
    assert_mesh_valid(c_sharp, 12, 12, True, True, "recompute_normals cyl 15")
    assert_mesh_valid(c_smooth, 12, 12, True, True, "recompute_normals cyl 85")
    assert_true(
        _normals_differ(c_sharp, c_smooth),
        "recompute_normals(15) vs (85) on 12-seg cylinder must differ",
    )

    var ico0 = icosahedron(0.8, detail=0, smooth=True)
    var ico1 = subdivide(ico0, levels=1)
    assert_mesh_valid(ico1, ico0.vertex_count(), ico0.triangle_count() * 4, True, True, "subdivide")
    assert_true(ico1.triangle_count() >= ico0.triangle_count() * 4, "subdivide expected >= 4x triangles")


def _case_shapes_stage3d_headless_render(tmp_dir: String) raises:
    var stage = Stage3D("Shapes Render", width=320, height=180, mood="overcast_studio", headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU=1 expects Vulkan")

    var terrain = heightfield(12.0, 12.0, 24, 24, _terrain_height, smooth=True)
    var knot = torus_knot(p=2, q=3, major_r=0.9, minor_r=0.22, segs=64, sides=12, smooth=True)
    var pts = List[Vec3]()
    pts.append(Vec3(-1.5, 0.4, 1.0))
    pts.append(Vec3(0.0, 1.4, 1.2))
    pts.append(Vec3(1.5, 0.5, 0.8))
    var arch = tube_var(pts, _radius_fn)
    var poly = List[Vec2]()
    poly.append(Vec2(-0.5, -0.5))
    poly.append(Vec2(0.5, -0.5))
    poly.append(Vec2(0.5, 0.5))
    poly.append(Vec2(-0.5, 0.5))
    var block = extrude(poly, depth=0.7, bevel=0.04, smooth=True)

    _ = stage.add(terrain, StageMaterial.pbr(Vec3(0.32, 0.52, 0.28), roughness=0.85), pos=Vec3(0.0, -0.8, 0.0))
    _ = stage.add(knot, StageMaterial.pbr(Vec3(0.85, 0.62, 0.25), roughness=0.25, metallic=0.88), pos=Vec3(-1.6, 1.2, 0.0))
    _ = stage.add(arch, StageMaterial.pbr(Vec3(0.75, 0.35, 0.28), roughness=0.5), pos=Vec3(0.0, 0.2, 0.0))
    _ = stage.add(block, StageMaterial.pbr(Vec3(0.45, 0.55, 0.72), roughness=0.45), pos=Vec3(1.8, 0.8, -0.5))

    stage.frame_all(padding=1.15)
    var out_png = tmp_dir + "/m2_shapes.png"
    assert_true(stage.capture_shot(out_png), "capture_shot failed")
    stage.app.shutdown()
    _ = assert_png_valid_and_non_blank(out_png, 320, 180, 16)


def main() raises:
    var runner = CreativeSuiteRunner("t1_m2_shapes_noise")
    var tmp_dir = make_tmp_dir("t1_m2_shapes")

    try:
        _case_noise_all_six_deterministic()
        runner.pass_case("m2_noise_all_six_deterministic")
    except e:
        runner.fail_case("m2_noise_all_six_deterministic", String(e))

    try:
        _case_primitives_all_ten_smooth_and_flat()
        runner.pass_case("m2_primitives_all_ten_smooth_and_flat")
    except e:
        runner.fail_case("m2_primitives_all_ten_smooth_and_flat", String(e))

    try:
        _case_lathe_and_extrude_profiles()
        runner.pass_case("m2_lathe_and_extrude_profiles")
    except e:
        runner.fail_case("m2_lathe_and_extrude_profiles", String(e))

    try:
        _case_tube_and_tube_var_splines()
        runner.pass_case("m2_tube_and_tube_var_splines")
    except e:
        runner.fail_case("m2_tube_and_tube_var_splines", String(e))

    try:
        _case_heightfield_with_fbm()
        runner.pass_case("m2_heightfield_with_fbm")
    except e:
        runner.fail_case("m2_heightfield_with_fbm", String(e))

    try:
        _case_deform_ops_displace_twist_bend_taper()
        runner.pass_case("m2_deform_ops_displace_twist_bend_taper")
    except e:
        runner.fail_case("m2_deform_ops_displace_twist_bend_taper", String(e))

    try:
        _case_composition_merge_normals_subdivide()
        runner.pass_case("m2_composition_merge_normals_subdivide")
    except e:
        runner.fail_case("m2_composition_merge_normals_subdivide", String(e))

    try:
        _case_shapes_stage3d_headless_render(tmp_dir)
        runner.pass_case("m2_shapes_stage3d_headless_render")
    except e:
        runner.fail_case("m2_shapes_stage3d_headless_render", String(e))

    rm_rf_tmp(tmp_dir)
    runner.finish()
