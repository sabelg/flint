"""Flint Pure-Mojo Character Groom, Wardrobe & Conformance CLI (`tools/char_tool.mojo`).

Subcommands:
  groom-presets                                                 List built-in canonical `.cbhair` presets
  groom-bind [--preset NAME] [--guides N] [--sim-steps N] [--out-cbhair FILE] [--out-cbbind FILE] [--out-glb FILE]
  wardrobe-demo [--offset M] [--out-garment FILE] [--out-body FILE]
  fit-capsules [GLB_FILE]                                       Auto-fit bone collision capsules
  audit-glb <GLB_FILE> [--role hero|npc|crowd]                  Independent binary GLB conformance & role-budget guard
"""
from std.collections import List
from std.sys import argv

from flint.anim.groom_v5 import (
    GroomSimState,
    HairCollisionCapsule,
    bind_groom_to_head_mesh,
    build_canonical_groom_preset,
    build_canonical_head_mesh,
    encode_cbbind_v1,
    encode_cbhair_v3,
    evaluate_bound_world_curves,
    groom_curves_to_ribbon_mesh,
    groom_preset_names,
    step_groom_cosserat_xpbd,
)
from flint.anim.wardrobe_fit import (
    build_demo_dressed_character,
    conform_garment_to_body,
    cull_occluded_body_faces,
    fit_bone_collision_capsules,
    glb_conformance_json,
    validate_glb_character_conformance,
)
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import write_native_glb
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh, NativeModel, NativeNode
from flint.core.math import Vec3
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_file_durable


def _write_bytes_file(path: String, var data: List[UInt8]) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    return write_file_durable(path, data)


def _write_mesh_glb_cli(path: String, mesh: NativeMesh) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    var model = NativeModel()
    model.meshes.append(mesh.copy())
    var node = NativeNode()
    node.name = mesh.name
    node.mesh = 0
    model.nodes.append(node^)
    model.roots.append(0)
    return write_native_glb(path, model)


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-char <groom-presets|groom-bind|wardrobe-demo|fit-capsules|audit-glb> [args]"}')
        return
    var cmd = String(args[1])

    if cmd == "groom-presets":
        var names = groom_preset_names()
        var arr = String("[")
        for i in range(len(names)):
            if i > 0:
                arr += ","
            var g = build_canonical_groom_preset(names[i], 48, 8)
            arr += (
                '{"name":' + json_quote(g.style_name)
                + ',"archetype":' + json_quote(g.archetype)
                + ',"asset_hash":' + json_quote(g.asset_hash()) + "}"
            )
        arr += "]"
        print('{"ok":true,"command":"groom-presets","count":' + String(len(names)) + ',"presets":' + arr + "}")
        return

    if cmd == "groom-bind":
        var preset = String("platinum_bob")
        var guides = 72
        var sim_steps = 8
        var out_cbh = String("")
        var out_cbb = String("")
        var out_glb = String("")
        var i = 2
        while i < len(args):
            var a = String(args[i])
            if a == "--preset" and i + 1 < len(args):
                preset = String(args[i + 1]); i += 2
            elif a == "--guides" and i + 1 < len(args):
                try:
                    guides = Int(String(args[i + 1]))
                except:
                    pass
                i += 2
            elif a == "--sim-steps" and i + 1 < len(args):
                try:
                    sim_steps = Int(String(args[i + 1]))
                except:
                    pass
                i += 2
            elif a == "--out-cbhair" and i + 1 < len(args):
                out_cbh = String(args[i + 1]); i += 2
            elif a == "--out-cbbind" and i + 1 < len(args):
                out_cbb = String(args[i + 1]); i += 2
            elif a == "--out-glb" and i + 1 < len(args):
                out_glb = String(args[i + 1]); i += 2
            else:
                i += 1
        var g = build_canonical_groom_preset(preset, guides, 8)
        var head = build_canonical_head_mesh()
        var bind = bind_groom_to_head_mesh(g, head, "demo_hero")
        var curves = evaluate_bound_world_curves(g, bind, head)
        var sim = GroomSimState.from_bound_curves(g.num_guides, g.points_per_guide, curves)
        var caps = List[HairCollisionCapsule]()
        caps.append(HairCollisionCapsule(bind.head_center - Vec3(0.0, 0.04, 0.0), bind.head_center + Vec3(0.0, 0.04, 0.0), bind.head_radius_m * Float32(0.95)))
        for _ in range(sim_steps):
            step_groom_cosserat_xpbd(sim, g, caps, Float32(1.0 / 60.0), Vec3(0.0, -9.81, 0.0), Vec3(1.2, 0.0, 0.3))
        var ribbon = groom_curves_to_ribbon_mesh(g, sim.positions, bind.head_center, 2, False)
        var w_cbh = _write_bytes_file(out_cbh, encode_cbhair_v3(g)) if out_cbh.byte_length() > 0 else False
        var w_cbb = _write_bytes_file(out_cbb, encode_cbbind_v1(bind)) if out_cbb.byte_length() > 0 else False
        var w_glb = _write_mesh_glb_cli(out_glb, ribbon) if out_glb.byte_length() > 0 else False
        print(
            '{"ok":true,"command":"groom-bind","style":' + json_quote(g.style_name)
            + ',"asset_hash":' + json_quote(bind.asset_hash)
            + ',"topology_hash":' + json_quote(bind.target_topology_hash)
            + ',"max_root_error_mm":' + String(Float64(bind.max_root_error_mm))
            + ',"sim_max_disp_m":' + String(Float64(sim.max_displacement_m))
            + ',"ribbon_triangles":' + String(ribbon.triangle_count())
            + ',"wrote_cbhair":' + ("true" if w_cbh else "false")
            + ',"wrote_cbbind":' + ("true" if w_cbb else "false")
            + ',"wrote_glb":' + ("true" if w_glb else "false") + "}"
        )
        return

    if cmd == "wardrobe-demo":
        var offset = Float32(0.005)
        var out_g = String("")
        var out_b = String("")
        var i = 2
        while i < len(args):
            var a = String(args[i])
            if a == "--offset" and i + 1 < len(args):
                try:
                    offset = Float32(Float64(String(args[i + 1])))
                except:
                    pass
                i += 2
            elif a == "--out-garment" and i + 1 < len(args):
                out_g = String(args[i + 1]); i += 2
            elif a == "--out-body" and i + 1 < len(args):
                out_b = String(args[i + 1]); i += 2
            else:
                i += 1
        var demo = build_demo_dressed_character()
        var cres = conform_garment_to_body(demo[0], demo[1], offset, 2)
        var cull = cull_occluded_body_faces(demo[0], cres[0])
        var wg = _write_mesh_glb_cli(out_g, cres[0]) if out_g.byte_length() > 0 else False
        var wb = _write_mesh_glb_cli(out_b, cull[0]) if out_b.byte_length() > 0 else False
        print(
            '{"ok":' + ("true" if cres[1].ok else "false")
            + ',"command":"wardrobe-demo","initial_penetrations":' + String(cres[1].initial_penetrations)
            + ',"remaining_penetrations":' + String(cres[1].remaining_penetrations)
            + ',"culled_body_triangles":' + String(cull[1].culled_triangles)
            + ',"body_reduction_pct":' + String(Float64(cull[1].reduction_pct))
            + ',"wrote_garment":' + ("true" if wg else "false")
            + ',"wrote_body":' + ("true" if wb else "false") + "}"
        )
        return

    if cmd == "fit-capsules":
        var model = NativeModel()
        if len(args) >= 3:
            model = load_native_glb(String(args[2]))
        else:
            var demo = build_demo_dressed_character()
            model.meshes.append(demo[0].copy())
        var caps = fit_bone_collision_capsules(model)
        print('{"ok":true,"command":"fit-capsules","capsule_count":' + String(len(caps)) + "}")
        return

    if cmd == "audit-glb":
        if len(args) < 3:
            print('{"ok":false,"error":"audit-glb requires a GLB file path"}')
            return
        var path = String(args[2])
        var role = String("hero")
        var i = 3
        while i < len(args):
            if String(args[i]) == "--role" and i + 1 < len(args):
                role = String(args[i + 1]); i += 2
            else:
                i += 1
        var rep = validate_glb_character_conformance(read_bytes(path), role)
        print(glb_conformance_json(rep))
        return

    print('{"ok":false,"error":"Unknown char subcommand","cmd":' + json_quote(cmd) + "}")
