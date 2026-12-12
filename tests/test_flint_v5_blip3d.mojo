"""Flint v5 BLIP-3D Capabilities Regression Suite (`tests/test_flint_v5_blip3d.mojo`).

Verifies:
1. Unified 3-in-1 Text / Single-Image / Unposed Multi-View conditioning connector (`Blip3DCondConnector`)
   + token-budget pooling + CFG null tokens & rectified-flow velocity blending + license metadata.
2. Reference 3D shape benchmark scorer (`score_mesh_pair`): Chamfer Distance (L1/L2), F@0.01, F@0.05,
   Normal Consistency, AABB IoU, Z-up <-> Y-up conversion, and 4-way 90-deg yaw alignment.
3. AssetSemanticCard + SHA-256 + 0.95 sparse-latent cosine benchmark leak guard (`check_dataset_leak`).
4. Paired appearance RGB PSNR helper (`compute_appearance_psnr_db`).
"""
from std.collections import List
from std.math import abs, isfinite
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.asset_card import (
    AssetSemanticCard,
    PartMaterialTag,
    asset_card_to_json,
    build_asset_card,
    check_dataset_leak,
)
from flint.assets.model import NativeMesh
from flint.ml.blip3d_cond import (
    BLIP3D_CHECKPOINT_LICENSE,
    BLIP3D_COMMERCIAL_SAFE,
    Blip3DCondConnector,
    Blip3DConnectorConfig,
    blend_cfg_velocity,
)
from flint.ml.tensor import Tensor
from flint.procedural.brep import brep_box, brep_cylinder, brep_to_mesh, cad_preset_by_name
from flint.procedural.mesh_benchmark import (
    FRAME_YUP,
    FRAME_ZUP,
    compute_appearance_psnr_db,
    score_mesh_pair,
)


def _make_tokens(rows: Int, cols: Int, offset: Float32) -> Tensor:
    var d = List[Float32](capacity=rows * cols)
    for r in range(rows):
        for c in range(cols):
            d.append(offset + Float32(((r * 17 + c * 11) % 23) - 11) * Float32(0.04))
    return Tensor.floats([rows, cols], d^)


def _rotate_mesh_yup_90(src: NativeMesh) -> NativeMesh:
    var out = src.copy()
    var nv = len(out.positions) // 3
    for i in range(nv):
        var b = i * 3
        var x = out.positions[b]
        var y = out.positions[b + 1]
        var z = out.positions[b + 2]
        out.positions[b] = z
        out.positions[b + 1] = y
        out.positions[b + 2] = -x
    return out^


def _convert_mesh_yup_to_zup(src: NativeMesh) -> NativeMesh:
    # Inverse of (x, z, -y): (x, y, z)_yup -> (x, -z, y)_zup
    var out = src.copy()
    var nv = len(out.positions) // 3
    for i in range(nv):
        var b = i * 3
        var x = out.positions[b]
        var y = out.positions[b + 1]
        var z = out.positions[b + 2]
        out.positions[b] = x
        out.positions[b + 1] = -z
        out.positions[b + 2] = y
    return out^


def test_blip3d_unified_3in1_conditioning_and_cfg() raises:
    assert_equal(BLIP3D_CHECKPOINT_LICENSE, "CC-BY-NC-4.0")
    assert_false(BLIP3D_COMMERCIAL_SAFE)

    var cfg = Blip3DConnectorConfig.compact()
    var conn = Blip3DCondConnector.init_deterministic(cfg, 2026)

    var txt = _make_tokens(6, cfg.d_vlm, Float32(0.1))
    var v0 = _make_tokens(48, cfg.d_dino, Float32(0.2))  # > 32 -> pooled down to 32!
    var v1 = _make_tokens(48, cfg.d_dino, Float32(0.3))
    var v2 = _make_tokens(48, cfg.d_dino, Float32(0.4))
    var v3 = _make_tokens(48, cfg.d_dino, Float32(0.5))

    var c_txt = conn.encode_text(txt)
    assert_equal(c_txt.shape[0], 6)
    assert_equal(c_txt.shape[1], cfg.d_model)

    var c_img = conn.encode_single_image(v0, txt)
    assert_equal(c_img.shape[0], 32 + 6)
    assert_equal(c_img.shape[1], cfg.d_model)

    var views = List[Tensor]()
    views.append(v0.copy())
    views.append(v1.copy())
    views.append(v2.copy())
    views.append(v3.copy())
    var c_mv = conn.encode_multiview(views, txt)
    assert_equal(c_mv.shape[0], 4 * 32 + 6)
    assert_equal(c_mv.shape[1], cfg.d_model)

    # All outputs must be finite and distinct between view 0 and view 1 (view-slot embedding)
    var diff_views = Float32(0.0)
    for j in range(cfg.d_model):
        assert_true(isfinite(c_mv.f[j]))
        diff_views += abs(c_mv.f[j] - c_mv.f[32 * cfg.d_model + j])
    assert_true(diff_views > Float32(0.1))

    # Rectified-flow CFG blend check
    var uncond = conn.unconditional_tokens(c_txt.shape[0])
    assert_equal(uncond.shape[0], c_txt.shape[0])
    var guided = blend_cfg_velocity(c_txt, uncond, Float32(5.0))
    var expected0 = uncond.f[0] + Float32(5.0) * (c_txt.f[0] - uncond.f[0])
    assert_true(abs(guided.f[0] - expected0) < Float32(1e-4))


def test_mesh_benchmark_cd_fscore_yaw_and_zup() raises:
    var plate = brep_to_mesh(cad_preset_by_name("mounting_plate"))
    var cyl = brep_to_mesh(brep_cylinder(0.4, 2.0, 24, name="tall_cyl"))

    # 1. Self-score must achieve low Chamfer, very high F@0.05 and strong Normal Consistency
    var r_self = score_mesh_pair(plate, plate, 1024, FRAME_YUP, FRAME_YUP, False)
    assert_true(r_self.passed)
    assert_true(r_self.chamfer_l1 < Float32(0.03))
    assert_true(r_self.f_score_05 > Float32(0.95))
    assert_true(r_self.normal_consistency > Float32(0.88))
    assert_true(r_self.aabb_iou > Float32(0.95))

    # 2. Z-up predicted mesh converted via FRAME_ZUP matches Y-up ground truth cleanly
    var plate_zup = _convert_mesh_yup_to_zup(plate)
    var r_zup = score_mesh_pair(plate_zup, plate, 1024, FRAME_ZUP, FRAME_YUP, False)
    assert_true(r_zup.passed)
    assert_true(r_zup.f_score_05 > Float32(0.95))

    # 3. 90-deg yaw-rotated elongated box fails unaligned, passes with align_yaw=True
    var bar = brep_to_mesh(brep_box(2.0, 0.4, 0.4, name="bar"))
    var bar_rot = _rotate_mesh_yup_90(bar)
    var r_unaligned = score_mesh_pair(bar_rot, bar, 512, FRAME_YUP, FRAME_YUP, False)
    var r_aligned = score_mesh_pair(bar_rot, bar, 512, FRAME_YUP, FRAME_YUP, True)
    assert_true(r_aligned.chamfer_l1 < r_unaligned.chamfer_l1 * Float32(0.35))
    assert_true(r_aligned.passed)

    # 4. Completely different geometry (plate vs tall cylinder) must score much worse
    var r_diff = score_mesh_pair(plate, cyl, 512, FRAME_YUP, FRAME_YUP, False)
    assert_true(r_diff.chamfer_l1 > r_self.chamfer_l1 * Float32(3.0))
    assert_false(r_diff.passed)


def test_asset_card_and_dataset_leak_guard() raises:
    var box_m = brep_to_mesh(brep_box(1.0, 1.0, 1.0, name="crate"))
    var cyl_m = brep_to_mesh(brep_cylinder(0.3, 2.5, 24, name="pillar"))

    var parts = List[PartMaterialTag]()
    parts.append(PartMaterialTag("outer_shell", "oak_planks_weathered", Float32(0.85)))
    parts.append(PartMaterialTag("corners", "hammered_iron", Float32(0.15)))
    var train_card = build_asset_card("skf-001", box_m, "A wooden crate", "Weathered oak cargo crate with iron brackets", "prop", parts^)
    assert_equal(train_card.sha256_hex.byte_length(), 64)
    assert_true(asset_card_to_json(train_card).byte_length() > 100)

    var bank = List[AssetSemanticCard]()
    bank.append(train_card.copy())

    # Exact duplicate fails SHA-256 and latent cosine check
    var empty_parts1 = List[PartMaterialTag]()
    var dup_card = build_asset_card("cand-dup", box_m, "Copy", "Copy", "prop", empty_parts1^)
    var leak_dup = check_dataset_leak(dup_card, bank)
    assert_false(leak_dup.clean)
    assert_true(leak_dup.sha256_collision)
    assert_true(leak_dup.latent_leak)

    # Distinct geometry passes clean
    var empty_parts2 = List[PartMaterialTag]()
    var novel_card = build_asset_card("cand-novel", cyl_m, "A stone pillar", "Tall cylindrical pillar", "architecture", empty_parts2^)
    var leak_nov = check_dataset_leak(novel_card, bank)
    assert_true(leak_nov.clean)
    assert_false(leak_nov.sha256_collision)
    assert_false(leak_nov.latent_leak)


def test_appearance_psnr() raises:
    var img_a = List[UInt32](length=64, fill=0xFF80A0C0)
    var img_b = List[UInt32](length=64, fill=0xFF82A0BE)
    var psnr_same = compute_appearance_psnr_db(img_a, img_a)
    var psnr_close = compute_appearance_psnr_db(img_a, img_b)
    assert_true(psnr_same > Float32(60.0))
    assert_true(psnr_close > Float32(40.0) and psnr_close < psnr_same)


def main() raises:
    test_blip3d_unified_3in1_conditioning_and_cfg()
    print("[PASS] test_blip3d_unified_3in1_conditioning_and_cfg")
    test_mesh_benchmark_cd_fscore_yaw_and_zup()
    print("[PASS] test_mesh_benchmark_cd_fscore_yaw_and_zup")
    test_asset_card_and_dataset_leak_guard()
    print("[PASS] test_asset_card_and_dataset_leak_guard")
    test_appearance_psnr()
    print("[PASS] test_appearance_psnr")
    print("ALL BLIP3D TESTS PASSED (4/4)")
