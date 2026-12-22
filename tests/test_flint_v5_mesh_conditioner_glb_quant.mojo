"""Tests for KHR_mesh_quantization GLB & Mesh Conditioner (`flint.assets.mesh_conditioner`)."""
from std.math import abs, cos, sin, sqrt
from std.testing import assert_true
from flint.assets.glb_native import parse_native_glb
from flint.assets.glb_writer import encode_native_glb, encode_native_glb_quantized
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.mesh_conditioner import (
    REGION_KEEP,
    REGION_SMOOTH,
    STABILIZE_COUNTERWEIGHT,
    STABILIZE_SHEAR_BASE,
    compute_polyhedral_mass_properties,
    eval_zebra_vertex_colors,
    render_zebra_diagnostic_rgba,
    stabilize_mesh_to_stand,
    taubin_smooth_mesh,
)
from flint.assets.model import NativeMesh, NativeModel
from flint.core.math import Vec3
from flint.procedural.brush_level import BrushLevel


def _make_closed_box(lo: Vec3, hi: Vec3) -> NativeMesh:
    var lvl = BrushLevel()
    _ = lvl.add_box(lo, hi)
    return lvl.build_mesh()


def test_polyhedral_inertia_exact() raises:
    # Closed 2m x 4m x 6m box shifted away from origin to test precision
    var mesh = _make_closed_box(Vec3(10.0, 20.0, 30.0), Vec3(12.0, 24.0, 36.0))
    var density = 500.0
    var props = compute_polyhedral_mass_properties(mesh, density)

    # Exact volume = 2 * 4 * 6 = 48.0, mass = 24000.0
    assert_true(abs(props.volume - 48.0) < 1.0e-3, "Exact box volume == 48")
    assert_true(abs(props.mass - 24000.0) < 1.0, "Exact box mass == 24000")
    assert_true(abs(props.center_of_mass.x - Float32(11.0)) < Float32(1.0e-3))
    assert_true(abs(props.center_of_mass.y - Float32(22.0)) < Float32(1.0e-3))
    assert_true(abs(props.center_of_mass.z - Float32(33.0)) < Float32(1.0e-3))

    # Exact inertia: Ixx = m*(dy^2 + dz^2)/12 = 24000*(16+36)/12 = 104000
    #                Iyy = m*(dx^2 + dz^2)/12 = 24000*(4+36)/12  = 80000
    #                Izz = m*(dx^2 + dy^2)/12 = 24000*(4+16)/12  = 40000
    assert_true(abs(props.ixx - 104000.0) < 10.0, "Exact Ixx")
    assert_true(abs(props.iyy - 80000.0) < 10.0, "Exact Iyy")
    assert_true(abs(props.izz - 40000.0) < 10.0, "Exact Izz")
    assert_true(abs(props.ixy) < 1.0 and abs(props.ixz) < 1.0 and abs(props.iyz) < 1.0)
    # Principal moments sorted ascending: (40000, 80000, 104000)
    assert_true(abs(Float64(props.principal_moments.x) - 40000.0) < 10.0)
    assert_true(abs(Float64(props.principal_moments.z) - 104000.0) < 10.0)


def test_make_it_stand_stabilizer() raises:
    # Build a leaning tower: base in [-0.5, 0.5]^2 at Y=0, leaning +1.2m in X at Y=3.0 (unstable!)
    var mb = MeshBuilder()
    var rings = 10
    var segs = 12
    for r in range(rings + 1):
        var t = Float32(r) / Float32(rings)
        var y = t * Float32(3.0)
        var lean_x = t * t * Float32(2.2)
        var rad = Float32(0.5)
        for s in range(segs):
            var a = Float32(2.0 * 3.14159265) * Float32(s) / Float32(segs)
            var p = Vec3(lean_x + cos(a) * rad, y, sin(a) * rad)
            var n = Vec3(cos(a), Float32(0.0), sin(a))
            _ = mb.add_vertex(p, n, Float32(s) / Float32(segs), t)
    for r in range(rings):
        for s in range(segs):
            var s1 = (s + 1) % segs
            var a = r * segs + s
            var b = r * segs + s1
            var c = (r + 1) * segs + s1
            var d = (r + 1) * segs + s
            mb.add_quad(a, b, c, d)
    # Cap bottom and top for closed polyhedron
    var bot_c = mb.add_vertex(Vec3(0, 0, 0), Vec3(0, -1, 0), Float32(0.5), Float32(0.5))
    var top_c = mb.add_vertex(Vec3(2.2, 3.0, 0), Vec3(0, 1, 0), Float32(0.5), Float32(0.5))
    for s in range(segs):
        var s1 = (s + 1) % segs
        mb.add_tri(bot_c, s1, s)
        mb.add_tri(top_c, rings * segs + s, rings * segs + s1)
    var leaning = mb^.finish()

    var fixed = stabilize_mesh_to_stand(leaning, STABILIZE_SHEAR_BASE, Float32(0.05))
    assert_true(fixed.initial_margin_m < Float32(0.05), "Leaning tower starts unstable or marginal")
    assert_true(fixed.is_stable, "Make-It-Stand shear mode must stabilize mesh")
    assert_true(fixed.final_margin_m >= Float32(0.045), "Final CoM margin inside support hull")
    assert_true(fixed.applied_shear_xz.x < Float32(-0.1), "Applied corrective negative-X shear")

    var cw = stabilize_mesh_to_stand(leaning, STABILIZE_COUNTERWEIGHT, Float32(0.05))
    assert_true(cw.counterweight_mass_ratio > Float32(0.0), "Counterweight mass ratio computed")
    assert_true(cw.final_margin_m > cw.initial_margin_m, "Counterweight improves stability margin")


def test_taubin_fairing_and_zebra_lens() raises:
    # Build a high-res sphere, inject deterministic radial ripple noise, smooth with Taubin
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(0, 0, 0), Vec3(1.0, 1.0, 1.0), 14, 20)
    var clean = mb^.finish()
    var v_clean = compute_polyhedral_mass_properties(clean).volume

    var noisy = clean.copy()
    var vc = noisy.vertex_count()
    var flags = List[Int](length=vc, fill=REGION_SMOOTH)
    flags[0] = REGION_KEEP
    var pinned_orig = Vec3(noisy.positions[0], noisy.positions[1], noisy.positions[2])
    for i in range(1, vc):
        var jitter = Float32(0.04) if (i % 2 == 0) else Float32(-0.04)
        noisy.positions[i * 3] *= (Float32(1.0) + jitter)
        noisy.positions[i * 3 + 1] *= (Float32(1.0) + jitter)
        noisy.positions[i * 3 + 2] *= (Float32(1.0) + jitter)

    var smoothed = taubin_smooth_mesh(noisy, 8, Float32(0.5), Float32(-0.53), Float32(80.0), False, flags)
    var v_smooth = compute_polyhedral_mass_properties(smoothed).volume
    # Pinned vertex stays exact
    assert_true(abs(smoothed.positions[0] - pinned_orig.x) < Float32(1.0e-6))
    # Shrinkage compensation keeps volume close to original (< 6% drift)
    assert_true(abs(v_smooth - v_clean) / max(1.0e-5, v_clean) < 0.06, "Taubin preserves volume")

    # Zebra curvature lens (vertex colors + software diagnostic render)
    var zebra_mesh = eval_zebra_vertex_colors(clean)
    assert_true(len(zebra_mesh.colors) == clean.vertex_count() * 4)
    var zebra_img = render_zebra_diagnostic_rgba(clean, 96, 96, Float32(10.0))
    assert_true(zebra_img.coverage_pixels > 1500, "Zebra lens rasterized sphere")
    assert_true(zebra_img.mean_stripe_gradient > Float32(0.01), "Zebra bands show reflection contrast")


def test_khr_mesh_quantization_glb_roundtrip() raises:
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(3.0, 1.5, -2.0), Vec3(1.2, 0.8, 1.0), 20, 32)
    var mesh = mb^.finish()

    var model = NativeModel()
    model.meshes.append(mesh.copy())

    var raw_glb = encode_native_glb(model)
    var quant_glb = encode_native_glb_quantized(model)
    assert_true(len(raw_glb) > 0 and len(quant_glb) > 0)
    # Quantized GLB should be substantially smaller (~1.7x-2.1x smaller on geometry!)
    assert_true(
        len(quant_glb) * 100 < len(raw_glb) * 65,
        "KHR_mesh_quantization must shrink GLB by >35%",
    )

    # Round-trip load quantized GLB through Flint's own Native GLB reader!
    var loaded = parse_native_glb(quant_glb)
    assert_true(len(loaded.meshes) == 1, "Quantized GLB loads cleanly in Flint")
    assert_true(len(loaded.nodes) == 1, "Synthetic root node carries dequant TRS")
    assert_true(loaded.meshes[0].vertex_count() == mesh.vertex_count())

    # Apply root node dequantization TRS and verify world positions match within 2e-3
    var t = loaded.nodes[0].translation
    var s = loaded.nodes[0].scale
    var max_pos_err = Float32(0.0)
    var min_norm_dot = Float32(1.0)
    for i in range(mesh.vertex_count()):
        var ox = mesh.positions[i * 3]
        var oy = mesh.positions[i * 3 + 1]
        var oz = mesh.positions[i * 3 + 2]
        var rx = loaded.meshes[0].positions[i * 3] * s.x + t.x
        var ry = loaded.meshes[0].positions[i * 3 + 1] * s.y + t.y
        var rz = loaded.meshes[0].positions[i * 3 + 2] * s.z + t.z
        var err = sqrt((ox - rx) * (ox - rx) + (oy - ry) * (oy - ry) + (oz - rz) * (oz - rz))
        if err > max_pos_err:
            max_pos_err = err
        var on = Vec3(mesh.normals[i * 3], mesh.normals[i * 3 + 1], mesh.normals[i * 3 + 2]).normalized()
        var rn = Vec3(loaded.meshes[0].normals[i * 3], loaded.meshes[0].normals[i * 3 + 1], loaded.meshes[0].normals[i * 3 + 2]).normalized()
        var nd = on.dot(rn)
        if nd < min_norm_dot:
            min_norm_dot = nd
    assert_true(max_pos_err < Float32(2.0e-3), "Quantized INT16 position error < 2mm")
    assert_true(min_norm_dot > Float32(0.995), "Quantized INT8 normal cosine > 0.995")


def main() raises:
    test_polyhedral_inertia_exact()
    test_make_it_stand_stabilizer()
    test_taubin_fairing_and_zebra_lens()
    test_khr_mesh_quantization_glb_roundtrip()
    print("[PASS] test_flint_v5_mesh_conditioner_glb_quant")
