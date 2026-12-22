"""Flint v5 Pure-Mojo Executable VFX Effect-Tree CLI (`tools/vfx_tool.mojo`).

Subcommands:
  presets                                                        List 10 built-in `.flvfx` seed presets
  export <preset> --out <file.flvfx>                             Export a seed preset to `.flvfx` JSON
  validate <file.flvfx>                                          Validate `.flvfx` against closed vocabulary
  recombine <base> <donor> [--seed N] [--out <file.flvfx>]       Recombine two presets/files & emit `rho`
  eval <preset_or_file> [--t SEC]                                Compile at time `t` into Flint GPU primitives & `rho`
  bench <preset_or_file> [--require-light] [--require-decal] [--require-screen]
                                                                 Run VFX-Bench atomic checklist verifier
"""
from std.collections import List
from std.sys import argv

from flint.assets.json_write import json_quote
from flint.core.math import Quat, Vec3
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_file_durable
from flint.vfx.asset_bank import VfxAssetBank
from flint.vfx.effect_tree import EffectTree, validate_effect_tree
from flint.vfx.executor import evaluate_vfx_checklist, execute_effect_tree
from flint.vfx.recombine import recombine_effect_trees, vfx_preset_by_name, vfx_preset_names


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


def _is_preset_name(name: String) -> Bool:
    var names = vfx_preset_names()
    for i in range(len(names)):
        if names[i] == name:
            return True
    return False


def _load_tree_or_preset(arg: String) raises -> EffectTree:
    if _is_preset_name(arg):
        return vfx_preset_by_name(arg)
    var raw = read_bytes(arg)
    if len(raw) == 0:
        raise Error("empty or unreadable .flvfx file: " + arg)
    var text = String(unsafe_from_utf8=raw)
    return EffectTree.from_json(text)


def _write_text_file(path: String, text: String) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    var out = List[UInt8]()
    var b = text.as_bytes()
    for i in range(len(b)):
        out.append(b[i])
    return write_file_durable(path, out)


def _degradations_json(report_degs: List[String]) -> String:
    var s = String("[")
    for i in range(len(report_degs)):
        if i > 0:
            s += ","
        s += json_quote(report_degs[i])
    return s + "]"


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-vfx <presets|export|validate|recombine|eval|bench> [args]"}')
        return

    var cmd = String(args[1])
    var bank = VfxAssetBank()

    if cmd == "presets":
        var names = vfx_preset_names()
        var arr = String("[")
        for i in range(len(names)):
            if i > 0:
                arr += ","
            var t = vfx_preset_by_name(names[i])
            arr += (
                '{"name":' + json_quote(t.name)
                + ',"category":' + json_quote(t.category)
                + ',"duration_sec":' + String(Float64(t.duration_sec))
                + ',"loop":' + ("true" if t.loop else "false")
                + ',"elements":' + String(len(t.elements))
                + ',"relations":' + String(len(t.relations)) + "}"
            )
        arr += "]"
        print('{"ok":true,"command":"presets","count":' + String(len(names)) + ',"presets":' + arr + "}")
        return

    if cmd == "export":
        if len(args) < 3:
            print('{"ok":false,"error":"export requires <preset> [--out <file.flvfx>]"}')
            return
        var preset = String(args[2])
        var out_path = String("")
        var i = 3
        while i < len(args):
            if String(args[i]) == "--out" and i + 1 < len(args):
                out_path = String(args[i + 1])
                i += 2
            else:
                i += 1
        var tree = vfx_preset_by_name(preset)
        var text = tree.to_json()
        if out_path.byte_length() > 0:
            var wrote = _write_text_file(out_path, text)
            print(
                '{"ok":' + ("true" if wrote else "false")
                + ',"command":"export","preset":' + json_quote(tree.name)
                + ',"out":' + json_quote(out_path)
                + ',"bytes":' + String(text.byte_length()) + "}"
            )
        else:
            print(text)
        return

    if cmd == "validate":
        if len(args) < 3:
            print('{"ok":false,"error":"validate requires <preset_or_file.flvfx>"}')
            return
        var target = String(args[2])
        try:
            var tree = _load_tree_or_preset(target)
            var val = validate_effect_tree(tree)
            var errs = _degradations_json(val.errors)
            print(
                '{"ok":' + ("true" if val.valid else "false")
                + ',"command":"validate","target":' + json_quote(target)
                + ',"name":' + json_quote(tree.name)
                + ',"elements":' + String(len(tree.elements))
                + ',"relations":' + String(len(tree.relations))
                + ',"errors":' + errs + "}"
            )
        except e:
            print('{"ok":false,"command":"validate","target":' + json_quote(target) + ',"error":' + json_quote(String(e)) + "}")
        return

    if cmd == "recombine":
        if len(args) < 4:
            print('{"ok":false,"error":"recombine requires <base> <donor> [--seed N] [--out <file.flvfx>]"}')
            return
        var base_arg = String(args[2])
        var donor_arg = String(args[3])
        var seed_val = UInt64(1)
        var out_path = String("")
        var i = 4
        while i < len(args):
            var a = String(args[i])
            if a == "--seed" and i + 1 < len(args):
                seed_val = UInt64(_parse_int(String(args[i + 1]), 1))
                i += 2
            elif a == "--out" and i + 1 < len(args):
                out_path = String(args[i + 1])
                i += 2
            else:
                i += 1
        try:
            var base_t = _load_tree_or_preset(base_arg)
            var donor_t = _load_tree_or_preset(donor_arg)
            var res = recombine_effect_trees(base_t, donor_t, seed_val, bank)
            ref composite = res[0]
            ref rep = res[1]
            var wrote = False
            if out_path.byte_length() > 0:
                wrote = _write_text_file(out_path, composite.to_json())
            print(
                '{"ok":' + ("true" if rep.executable else "false")
                + ',"command":"recombine","name":' + json_quote(composite.name)
                + ',"elements":' + String(len(composite.elements))
                + ',"relations":' + String(len(composite.relations))
                + ',"emitters":' + String(rep.emitters_emitted)
                + ',"lights":' + String(rep.lights_emitted)
                + ',"decals":' + String(rep.decals_emitted)
                + ',"screen_effects":' + String(rep.screen_effects_applied)
                + ',"degradations":' + String(len(rep.degradations))
                + ',"wrote_out":' + ("true" if wrote else "false") + "}"
            )
        except e:
            print('{"ok":false,"command":"recombine","error":' + json_quote(String(e)) + "}")
        return

    if cmd == "eval":
        if len(args) < 3:
            print('{"ok":false,"error":"eval requires <preset_or_file> [--t SEC]"}')
            return
        var target = String(args[2])
        var has_t = False
        var eval_t = Float32(0.0)
        var i = 3
        while i < len(args):
            if String(args[i]) == "--t" and i + 1 < len(args):
                eval_t = _parse_f32(String(args[i + 1]), Float32(0.0))
                has_t = True
                i += 2
            else:
                i += 1
        try:
            var tree = _load_tree_or_preset(target)
            var t_sec = eval_t if has_t else tree.duration_sec * Float32(0.35)
            var fr = execute_effect_tree(tree, t_sec, Vec3(), Quat.identity(), bank)
            var deg_msgs = List[String]()
            for k in range(len(fr.report.degradations)):
                ref d = fr.report.degradations[k]
                deg_msgs.append(d.element_id + "." + d.field + ": " + d.reason)
            print(
                '{"ok":' + ("true" if fr.report.executable else "false")
                + ',"command":"eval","name":' + json_quote(tree.name)
                + ',"t_sec":' + String(Float64(t_sec))
                + ',"active_elements":' + String(fr.report.active_elements)
                + ',"emitters":' + String(fr.report.emitters_emitted)
                + ',"lights":' + String(fr.report.lights_emitted)
                + ',"decals":' + String(fr.report.decals_emitted)
                + ',"screen_effects":' + String(fr.report.screen_effects_applied)
                + ',"camera_shake":' + String(Float64(fr.screen.camera_shake))
                + ',"hit_stop_sec":' + String(Float64(fr.screen.hit_stop_sec))
                + ',"flash":' + String(Float64(fr.screen.flash))
                + ',"shockwave":' + String(Float64(fr.screen.shockwave))
                + ',"degradations":' + _degradations_json(deg_msgs) + "}"
            )
        except e:
            print('{"ok":false,"command":"eval","target":' + json_quote(target) + ',"error":' + json_quote(String(e)) + "}")
        return

    if cmd == "bench":
        if len(args) < 3:
            print('{"ok":false,"error":"bench requires <preset_or_file> [--require-light] [--require-decal] [--require-screen]"}')
            return
        var target = String(args[2])
        var req_light = False
        var req_decal = False
        var req_screen = False
        var i = 3
        while i < len(args):
            var a = String(args[i])
            if a == "--require-light":
                req_light = True
            elif a == "--require-decal":
                req_decal = True
            elif a == "--require-screen":
                req_screen = True
            i += 1
        try:
            var tree = _load_tree_or_preset(target)
            var res = evaluate_vfx_checklist(
                tree,
                bank=bank,
                require_light=req_light,
                require_decal=req_decal,
                require_screen_impulse=req_screen,
            )
            var passed = res.executable and len(res.failed_items) == 0
            print(
                '{"ok":' + ("true" if passed else "false")
                + ',"command":"bench","name":' + json_quote(tree.name)
                + ',"executable":' + ("true" if res.executable else "false")
                + ',"checklist_passed":' + String(res.checklist_passed)
                + ',"checklist_total":' + String(res.checklist_total)
                + ',"score":' + String(Float64(res.score))
                + ',"total_degradations":' + String(res.total_degradations)
                + ',"peak_emitters":' + String(res.peak_emitters)
                + ',"peak_lights":' + String(res.peak_lights)
                + ',"peak_decals":' + String(res.peak_decals)
                + ',"has_screen_impulse":' + ("true" if res.has_screen_impulse else "false")
                + ',"failed_items":' + _degradations_json(res.failed_items) + "}"
            )
        except e:
            print('{"ok":false,"command":"bench","target":' + json_quote(target) + ',"error":' + json_quote(String(e)) + "}")
        return

    print('{"ok":false,"error":"unknown subcommand: ' + cmd + '"}')
