"""Flint v5 Pure-Mojo Interactive Explainer & CAD Cutaway CLI (`tools/visualize_tool.mojo`).

Subcommands:
  presets                                       List built-in verified explainer decks
  route <topic>                                 Route a topic to Engine A (3D CAD) or Engine C (2D Tactile)
  qa [<preset>] [--glb FILE | --cad PRESET | --scene FILE]
                                                Run automated Visualize QA gate (color lock, focus IDs, SimModel, challenge)
  export-html [<preset>] [--glb FILE | --cad PRESET | --scene FILE] [--out <file.html>]
                                                Emit standalone offline WebGL2/Canvas2D interactive HTML5 explainer
"""
from std.collections import List
from std.sys import argv

from flint.assets.json_write import json_quote
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.procedural.brep import BRepSolid, cad_preset_by_name
from flint.studio.exploded_view import (
    brep_to_exploded_assembly,
    exploded_assembly_to_deck,
    flscn_scene_to_explainer_deck,
    scene_or_glb_to_explainer_deck,
)
from flint.studio.explainer import (
    EXPLAINER_ENGINE_CAD_3D,
    ExplainerDeck,
    explainer_preset_by_name,
    explainer_preset_names,
    route_explainer_topic,
)
from flint.studio.explainer_html import export_explainer_html
from flint.studio.explainer_qa import run_explainer_qa


def _parse_deck_from_args(args: List[String], start_idx: Int) -> Tuple[ExplainerDeck, String, String]:
    """Resolves `(deck, out_path, source_tag)` from `[preset] [--glb PATH] [--cad PRESET] [--scene PATH] [--out PATH]`."""
    var preset = String("turbofan")
    var glb_path = String("")
    var cad_preset = String("")
    var scene_path = String("")
    var out_path = String("")
    var title_opt = String("")
    var i = start_idx
    while i < len(args):
        var a = args[i]
        if a == "--out" and i + 1 < len(args):
            out_path = args[i + 1]
            i += 2
        elif a == "--glb" and i + 1 < len(args):
            glb_path = args[i + 1]
            i += 2
        elif a == "--cad" and i + 1 < len(args):
            cad_preset = args[i + 1]
            i += 2
        elif a == "--scene" and i + 1 < len(args):
            scene_path = args[i + 1]
            i += 2
        elif a == "--title" and i + 1 < len(args):
            title_opt = args[i + 1]
            i += 2
        elif not a.startswith("--"):
            if a.endswith(".glb") or a.endswith(".GLB"):
                glb_path = a
            elif a.endswith(".flscn"):
                scene_path = a
            else:
                preset = a
            i += 1
        else:
            i += 1

    if glb_path.byte_length() > 0:
        var deck = scene_or_glb_to_explainer_deck(glb_path, title=title_opt)
        return (deck^, out_path^, "glb:" + glb_path)
    if cad_preset.byte_length() > 0:
        var solid = cad_preset_by_name(cad_preset)
        var solids = List[BRepSolid]()
        solids.append(solid^)
        var nm = title_opt if title_opt.byte_length() > 0 else cad_preset
        var asm = brep_to_exploded_assembly(nm, solids)
        var deck = exploded_assembly_to_deck(asm)
        return (deck^, out_path^, "cad:" + cad_preset)
    if scene_path.byte_length() > 0:
        var deck = flscn_scene_to_explainer_deck(scene_path, title=title_opt)
        return (deck^, out_path^, "scene:" + scene_path)
    var deck = explainer_preset_by_name(preset)
    return (deck^, out_path^, "preset:" + deck.slug)


def _str_list_json(xs: List[String]) -> String:
    var out = String("[")
    for i in range(len(xs)):
        if i > 0:
            out += ","
        out += json_quote(xs[i])
    return out + "]"


def _write_text_file(path: String, text: String) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    var buf = List[UInt8]()
    var b = text.as_bytes()
    for i in range(len(b)):
        buf.append(b[i])
    return write_file_durable(path, buf)


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-visualize <presets|route|qa|export-html> [args]"}')
        return

    var cmd = String(args[1])

    if cmd == "presets":
        var names = explainer_preset_names()
        var arr = String("[")
        for i in range(len(names)):
            if i > 0:
                arr += ","
            var d = explainer_preset_by_name(names[i])
            arr += (
                '{"slug":' + json_quote(d.slug)
                + ',"title":' + json_quote(d.title)
                + ',"engine":' + json_quote("A_CAD_3D" if d.engine_kind == EXPLAINER_ENGINE_CAD_3D else "C_TACTILE_2D")
                + ',"parts":' + String(len(d.parts) if d.engine_kind == EXPLAINER_ENGINE_CAD_3D else len(d.tactile_nodes))
                + ',"steps":' + String(len(d.steps))
                + ',"variants":' + String(len(d.variants)) + "}"
            )
        arr += "]"
        print('{"ok":true,"command":"presets","count":' + String(len(names)) + ',"presets":' + arr + "}")
        return

    if cmd == "route":
        if len(args) < 3:
            print('{"ok":false,"error":"route requires <topic>"}')
            return
        var topic = String(args[2])
        for i in range(3, len(args)):
            topic += " " + String(args[i])
        var r = route_explainer_topic(topic)
        print(
            '{"ok":true,"command":"route","topic":' + json_quote(topic)
            + ',"engine":' + json_quote("A_CAD_3D" if r[0] == EXPLAINER_ENGINE_CAD_3D else "C_TACTILE_2D")
            + ',"confidence":' + String(Float64(r[1])) + "}"
        )
        return

    var arg_list = List[String](capacity=len(args))
    for ai in range(len(args)):
        arg_list.append(String(args[ai]))

    if cmd == "qa":
        var parsed = _parse_deck_from_args(arg_list, 2)
        ref deck = parsed[0]
        var rep = run_explainer_qa(deck)
        print(
            '{"ok":' + ("true" if rep.passed else "false")
            + ',"command":"qa","preset":' + json_quote(deck.slug)
            + ',"source":' + json_quote(parsed[2])
            + ',"parts_checked":' + String(rep.parts_checked)
            + ',"steps_checked":' + String(rep.steps_checked)
            + ',"color_lock_ok":' + ("true" if rep.color_lock_ok else "false")
            + ',"focus_ids_ok":' + ("true" if rep.focus_ids_ok else "false")
            + ',"sim_finite_ok":' + ("true" if rep.sim_finite_ok else "false")
            + ',"variant_separation_ok":' + ("true" if rep.variant_separation_ok else "false")
            + ',"max_variant_rel_diff":' + String(Float64(rep.max_variant_rel_diff))
            + ',"challenge_solvable":' + ("true" if rep.challenge_solvable else "false")
            + ',"layout_non_overlap_ok":' + ("true" if rep.layout_non_overlap_ok else "false")
            + ',"issues":' + _str_list_json(rep.issues) + "}"
        )
        return

    if cmd == "export-html":
        var parsed = _parse_deck_from_args(arg_list, 2)
        ref deck = parsed[0]
        var out_path = parsed[1]
        var html = export_explainer_html(deck)
        if out_path.byte_length() > 0:
            var ok = _write_text_file(out_path, html)
            print(
                '{"ok":' + ("true" if ok else "false")
                + ',"command":"export-html","preset":' + json_quote(deck.slug)
                + ',"source":' + json_quote(parsed[2])
                + ',"out":' + json_quote(out_path)
                + ',"bytes":' + String(html.byte_length()) + "}"
            )
        else:
            print(html)
        return

    print('{"ok":false,"error":"unknown subcommand: ' + cmd + '"}')
