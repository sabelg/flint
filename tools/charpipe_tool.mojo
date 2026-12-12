"""Flint v5 Zero-Blender Pure-Mojo Character Pipeline CLI (`tools/charpipe_tool.mojo`).

Subcommands:
  check <model.glb> [--max-tris N] [--allow-animations]
  align <variant.glb> --base <base.glb> [--tol DEG] [--feet]
  weights <model.glb>
  socket <model.glb> [--side R|L]
  handle-check <weapon.glb>
  repair <anim.glb> [--in-place] [--mirror] [--reverse] [--strip-fingers] [--twist-clamp DEG] [--ground]
"""
from std.collections import List
from std.sys import argv

from flint.anim.char_refine import (
    align_feet_flat,
    align_skeleton_bind_pose,
    check_weapon_handle_geometry,
    clean_dressed_character_weights,
    solve_fist_grip_socket,
    validate_character_model,
)
from flint.anim.clip_repair import (
    clip_foot_and_body_ground,
    clip_in_place,
    clip_mirror,
    clip_reverse,
    clip_strip_fingers,
    clip_twist_clamp,
)
from flint.assets.glb_native import load_native_glb
from flint.assets.json_write import json_quote


def _parse_int(s: String, fallback: Int) -> Int:
    try:
        return Int(s)
    except:
        return fallback


def _parse_f32(s: String, fallback: Float32) -> Float32:
    try:
        return Float32(Float64(s))
    except:
        return fallback


def main() raises:
    var args = argv()
    if len(args) < 3:
        print('{"ok":false,"usage":"flint-charpipe <check|align|weights|socket|handle-check|repair> <path> [flags]"}')
        return
    var cmd = String(args[1])
    var path = String(args[2])

    if cmd == "check":
        var max_tris = 22000
        var allow_anims = False
        var i = 3
        while i < len(args):
            var a = String(args[i])
            if a == "--max-tris" and i + 1 < len(args):
                max_tris = _parse_int(String(args[i + 1]), 22000)
                i += 2
            elif a == "--allow-animations":
                allow_anims = True
                i += 1
            else:
                i += 1
        var mdl = load_native_glb(path)
        var rep = validate_character_model(mdl, max_tris=max_tris, allow_animations=allow_anims)
        var iss = String("[")
        for k in range(len(rep.issues)):
            if k > 0:
                iss += ","
            iss += json_quote(rep.issues[k])
        iss += "]"
        print(
            '{"ok":' + ("true" if rep.passed else "false")
            + ',"command":"check","path":' + json_quote(path)
            + ',"triangles":' + String(rep.triangle_count)
            + ',"core_bones_found":' + String(rep.core_bones_found)
            + ',"core_bones_expected":' + String(rep.core_bones_expected)
            + ',"has_base_color_texture":' + ("true" if rep.has_base_color_texture else "false")
            + ',"embedded_animations":' + String(rep.embedded_animations)
            + ',"seam_weight_mismatches":' + String(rep.seam_weight_mismatches)
            + ',"issues":' + iss + "}"
        )
    elif cmd == "align":
        var base_path = String("")
        var tol = Float32(0.5)
        var do_feet = False
        var i = 3
        while i < len(args):
            var a = String(args[i])
            if a == "--base" and i + 1 < len(args):
                base_path = String(args[i + 1])
                i += 2
            elif a == "--tol" and i + 1 < len(args):
                tol = _parse_f32(String(args[i + 1]), Float32(0.5))
                i += 2
            elif a == "--feet":
                do_feet = True
                i += 1
            else:
                i += 1
        var variant = load_native_glb(path)
        var bones_aligned = 0
        var max_before = Float32(0.0)
        var max_after = Float32(0.0)
        if base_path.byte_length() > 0:
            var base = load_native_glb(base_path)
            var r = align_skeleton_bind_pose(variant, base, tol)
            bones_aligned += r.bones_aligned
            max_before = r.max_error_before_deg
            max_after = r.max_error_after_deg
        var feet_aligned = 0
        if do_feet:
            var rf = align_feet_flat(variant)
            feet_aligned = rf.bones_aligned
        print(
            '{"ok":true,"command":"align","path":' + json_quote(path)
            + ',"bones_aligned":' + String(bones_aligned)
            + ',"feet_aligned":' + String(feet_aligned)
            + ',"max_error_before_deg":' + String(Float64(max_before))
            + ',"max_error_after_deg":' + String(Float64(max_after)) + "}"
        )
    elif cmd == "weights":
        var mdl = load_native_glb(path)
        var r = clean_dressed_character_weights(mdl)
        print(
            '{"ok":true,"command":"weights","path":' + json_quote(path)
            + ',"torso_verts_cleaned":' + String(r.torso_verts_cleaned)
            + ',"pauldron_islands_locked":' + String(r.pauldron_islands_locked)
            + ',"pauldron_verts_locked":' + String(r.pauldron_verts_locked)
            + ',"torso_island_verts_cleaned":' + String(r.torso_island_verts_cleaned)
            + ',"seam_groups_welded":' + String(r.seam_groups_welded) + "}"
        )
    elif cmd == "socket":
        var side = String("R")
        if len(args) >= 5 and String(args[3]) == "--side":
            side = String(args[4])
        var mdl = load_native_glb(path)
        var r = solve_fist_grip_socket(mdl, side=side, install_sockets=True)
        print(
            '{"ok":' + ("true" if r.found else "false")
            + ',"command":"socket","path":' + json_quote(path)
            + ',"side":' + json_quote(side)
            + ',"bore_radius":' + String(Float64(r.bore_radius))
            + ',"enclosure_ratio":' + String(Float64(r.enclosure_ratio)) + "}"
        )
    elif cmd == "handle-check":
        var mdl = load_native_glb(path)
        if len(mdl.meshes) == 0:
            print('{"ok":false,"command":"handle-check","error":"no meshes"}')
            return
        var r = check_weapon_handle_geometry(mdl.meshes[0])
        print(
            '{"ok":' + ("true" if r.valid else "false")
            + ',"command":"handle-check","path":' + json_quote(path)
            + ',"roundness":' + String(Float64(r.roundness))
            + ',"handle_length":' + String(Float64(r.handle_length)) + "}"
        )
    elif cmd == "repair":
        var mdl = load_native_glb(path)
        var in_place = False
        var mirror = False
        var rev = False
        var strip_f = False
        var ground = False
        var twist_deg = Float32(-1.0)
        var i = 3
        while i < len(args):
            var a = String(args[i])
            if a == "--in-place":
                in_place = True
                i += 1
            elif a == "--mirror":
                mirror = True
                i += 1
            elif a == "--reverse":
                rev = True
                i += 1
            elif a == "--strip-fingers":
                strip_f = True
                i += 1
            elif a == "--ground":
                ground = True
                i += 1
            elif a == "--twist-clamp" and i + 1 < len(args):
                twist_deg = _parse_f32(String(args[i + 1]), Float32(60.0))
                i += 2
            else:
                i += 1
        var ops_applied = 0
        for ai in range(len(mdl.animations)):
            var cur = mdl.animations[ai].copy()
            if in_place:
                ops_applied += clip_in_place(cur)
            if strip_f:
                ops_applied += clip_strip_fingers(cur, mdl)
            if twist_deg > Float32(0.0):
                ops_applied += clip_twist_clamp(cur, mdl, "Hand", twist_deg)
            if ground:
                ops_applied += clip_foot_and_body_ground(cur, mdl)
            if rev:
                cur = clip_reverse(cur)
                ops_applied += 1
            if mirror:
                cur = clip_mirror(cur, mdl)
                ops_applied += 1
            mdl.animations[ai] = cur^
        print(
            '{"ok":true,"command":"repair","path":' + json_quote(path)
            + ',"clips":' + String(len(mdl.animations))
            + ',"ops_applied":' + String(ops_applied) + "}"
        )
    else:
        print('{"ok":false,"error":' + json_quote("unknown charpipe subcommand: " + cmd) + "}")
