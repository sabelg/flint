"""Flint v5 Pure-Mojo 3D Benchmark Scorer, Unified Conditioning & Leak Guard CLI (`tools/bench3d_tool.mojo`).

Subcommands:
  score <pred> <gt> [--points N] [--frame yup|zup] [--align]   Score 3D mesh pair on CD, F@0.01, F@0.05 & NC
  cond-demo [--modality text|image|multiview] [--views 4]      Run BLIP-3D unified 3-in-1 conditioning & CFG demo
  dedup-check                                                  Run SHA-256 & 0.95 latent-cosine benchmark leak check
"""
from std.collections import List
from std.math import isfinite
from std.sys import argv

from flint.assets.asset_card import (
    AssetSemanticCard,
    PartMaterialTag,
    asset_card_to_json,
    build_asset_card,
    check_dataset_leak,
)
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import merge_native_model_meshes
from flint.assets.json_write import json_quote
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
    MeshBenchmarkReport,
    score_mesh_pair,
)


def _parse_int(s: String, fallback: Int) -> Int:
    try:
        return Int(s)
    except:
        return fallback


def _ends_with_ci(s: String, suffix: String) -> Bool:
    var sb = s.as_bytes()
    var tb = suffix.as_bytes()
    if len(sb) < len(tb):
        return False
    var off = len(sb) - len(tb)
    for i in range(len(tb)):
        var c = sb[off + i]
        if c >= 65 and c <= 90:
            c += 32
        if c != tb[i]:
            return False
    return True


def _load_mesh(target: String) -> Tuple[Bool, String, NativeMesh]:
    if _ends_with_ci(target, ".glb") or _ends_with_ci(target, ".gltf"):
        var mdl = load_native_glb(target)
        if len(mdl.meshes) == 0:
            return (False, "failed to load meshes from " + target, NativeMesh())
        return (True, target, merge_native_model_meshes(mdl))
    if target == "box" or target == "cube":
        return (True, "preset:box", brep_to_mesh(brep_box(1.0, 1.0, 1.0, name="unit_box")))
    if target == "cylinder":
        return (True, "preset:cylinder", brep_to_mesh(brep_cylinder(0.5, 1.0, 24, name="unit_cylinder")))
    var solid = cad_preset_by_name(target)
    return (True, "preset:" + solid.name, brep_to_mesh(solid))


def _bench_json(rep: MeshBenchmarkReport) -> String:
    return (
        '{"n_points":' + String(rep.n_points)
        + ',"chamfer_l1":' + String(Float64(rep.chamfer_l1))
        + ',"chamfer_l2":' + String(Float64(rep.chamfer_l2))
        + ',"f_score_01":' + String(Float64(rep.f_score_01))
        + ',"f_score_05":' + String(Float64(rep.f_score_05))
        + ',"normal_consistency":' + String(Float64(rep.normal_consistency))
        + ',"aabb_iou":' + String(Float64(rep.aabb_iou))
        + ',"best_yaw_deg":' + String(rep.best_yaw_deg)
        + ',"passed":' + ("true" if rep.passed else "false") + "}"
    )


def _dummy_tokens(rows: Int, cols: Int, bias: Float32) -> Tensor:
    var data = List[Float32](capacity=rows * cols)
    for r in range(rows):
        for c in range(cols):
            data.append(bias + Float32(((r * 13 + c * 7) % 19) - 9) * Float32(0.05))
    return Tensor.floats([rows, cols], data^)


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-bench3d <score|cond-demo|dedup-check> [args]"}')
        return
    var cmd = String(args[1])

    if cmd == "score":
        var pred_t = String(args[2]) if len(args) >= 3 else String("mounting_plate")
        var gt_t = String(args[3]) if len(args) >= 4 else pred_t
        var n_pts = 512
        var frame = FRAME_YUP
        var align = False
        var i = 4
        while i < len(args):
            var k = String(args[i])
            if k == "--points" and i + 1 < len(args):
                n_pts = _parse_int(String(args[i + 1]), 512)
                i += 2
            elif k == "--frame" and i + 1 < len(args):
                frame = FRAME_ZUP if String(args[i + 1]) == "zup" else FRAME_YUP
                i += 2
            elif k == "--align":
                align = True
                i += 1
            else:
                i += 1
        var lp = _load_mesh(pred_t)
        if not lp[0]:
            print('{"ok":false,"error":' + json_quote(lp[1]) + "}")
            return
        var lg = _load_mesh(gt_t)
        if not lg[0]:
            print('{"ok":false,"error":' + json_quote(lg[1]) + "}")
            return
        var rep = score_mesh_pair(lp[2], lg[2], n_pts, frame, FRAME_YUP, align)
        print(
            '{"ok":true,"pred":' + json_quote(lp[1])
            + ',"gt":' + json_quote(lg[1])
            + ',"metrics":' + _bench_json(rep) + "}"
        )
        return

    if cmd == "cond-demo":
        var modality = String("multiview")
        var n_views = 4
        var i = 2
        while i + 1 < len(args):
            var k = String(args[i])
            if k == "--modality":
                modality = String(args[i + 1])
                i += 2
            elif k == "--views":
                n_views = max(1, min(4, _parse_int(String(args[i + 1]), 4)))
                i += 2
            else:
                i += 1

        var cfg = Blip3DConnectorConfig.compact()
        var conn = Blip3DCondConnector.init_deterministic(cfg)
        var txt = _dummy_tokens(8, cfg.d_vlm, Float32(0.1))
        var cond: Tensor
        if modality == "text":
            cond = conn.encode_text(txt)
        elif modality == "image":
            var img = _dummy_tokens(48, cfg.d_dino, Float32(0.2))
            cond = conn.encode_single_image(img, txt)
        else:
            var views = List[Tensor]()
            for vi in range(n_views):
                views.append(_dummy_tokens(48, cfg.d_dino, Float32(0.15 + Float32(vi) * 0.05)))
            cond = conn.encode_multiview(views, txt)

        var uncond = conn.unconditional_tokens(cond.shape[0])
        var cfg_out = blend_cfg_velocity(cond, uncond, Float32(5.0))
        var all_finite = len(cfg_out.f) > 0
        for fi in range(len(cfg_out.f)):
            if not isfinite(cfg_out.f[fi]):
                all_finite = False
                break
        var is_comm = BLIP3D_COMMERCIAL_SAFE
        print(
            '{"ok":' + ("true" if all_finite else "false")
            + ',"modality":' + json_quote(modality)
            + ',"views":' + String(n_views)
            + ',"cond_shape":[' + String(cond.shape[0]) + "," + String(cond.shape[1]) + "]"
            + ',"checkpoint_license":' + json_quote(BLIP3D_CHECKPOINT_LICENSE)
            + ',"commercial_safe":' + ("true" if is_comm else "false") + "}"
        )
        return

    if cmd == "dedup-check":
        var box_m = brep_to_mesh(brep_box(1.0, 1.0, 1.0, name="train_box"))
        var cyl_m = brep_to_mesh(brep_cylinder(0.4, 2.2, 24, name="novel_cyl"))
        var parts_a = List[PartMaterialTag]()
        parts_a.append(PartMaterialTag("body", "brushed_titanium", Float32(1.0)))
        var card_train = build_asset_card("train_001", box_m, "A metal cube", "A brushed titanium cube", "prop", parts_a^)
        var bank = List[AssetSemanticCard]()
        bank.append(card_train.copy())

        var parts_dup = List[PartMaterialTag]()
        var card_dup = build_asset_card("cand_dup", box_m, "Duplicate cube", "Exact copy", "prop", parts_dup^)
        var parts_nov = List[PartMaterialTag]()
        parts_nov.append(PartMaterialTag("shaft", "patinated_verdigris_bronze", Float32(1.0)))
        var card_nov = build_asset_card("cand_novel", cyl_m, "A tall bronze cylinder", "Tall slender bronze column", "architecture", parts_nov^)

        var r_dup = check_dataset_leak(card_dup, bank)
        var r_nov = check_dataset_leak(card_nov, bank)
        print(
            '{"ok":' + ("true" if ((not r_dup.clean) and r_dup.sha256_collision and r_nov.clean) else "false")
            + ',"dup_detected":' + ("true" if (not r_dup.clean and r_dup.sha256_collision) else "false")
            + ',"novel_clean":' + ("true" if r_nov.clean else "false")
            + ',"novel_max_cosine":' + String(Float64(r_nov.max_cosine))
            + ',"sample_card":' + asset_card_to_json(card_nov) + "}"
        )
        return

    print('{"ok":false,"error":"unknown subcommand","subcommand":' + json_quote(cmd) + "}")
