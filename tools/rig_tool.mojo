"""Flint v5 Pure-Mojo Headless Rigging, Kinematics & Contact-Sheet CLI (`tools/rig_tool.mojo`).

Subcommands:
  spec                                                          Print Rig-Pipe DSL grammar spec
  eval <pipe_script>                                            Evaluate a Rig-Pipe DSL expression to JSON
  inertia <box|cyl> [--w W] [--h H] [--d D] [--density RHO]     Compute Blow & Binstock exact mass & inertia
  contact-sheet [quadruped_gallop|quadruped_trot|ik_sweep] [--out FILE.png]
                                                                Render zero-GPU 8-frame contact-sheet PNG
"""
from std.collections import List
from std.sys import argv

from flint.anim.rig_pipe import eval_rig_pipe, render_rig_contact_sheet_png, rig_pipe_spec
from flint.assets.json_write import json_quote
from flint.platform.os import make_dirs, parent_directory, write_file_durable


def _str_list_json(xs: List[String]) -> String:
    var out = String("[")
    for i in range(len(xs)):
        if i > 0:
            out += ","
        out += json_quote(xs[i])
    return out + "]"


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-rig <spec|eval|inertia|contact-sheet> [args]"}')
        return

    var cmd = String(args[1])

    if cmd == "spec":
        print(rig_pipe_spec())
        return

    if cmd == "eval":
        if len(args) < 3:
            print('{"ok":false,"error":"eval requires <pipe_script>"}')
            return
        var script = String(args[2])
        for i in range(3, len(args)):
            script += " " + String(args[i])
        var r = eval_rig_pipe(script)
        print(
            '{"ok":' + ("true" if r.ok else "false")
            + ',"command":"eval","ops_executed":' + String(r.ops_executed)
            + ',"joints":' + String(len(r.joints))
            + ',"bones":' + String(len(r.edges_a))
            + ',"residual":' + String(Float64(r.residual))
            + ',"scalar_out":' + String(Float64(r.scalar_out))
            + ',"mass_kg":' + String(r.mass_kg)
            + ',"principal_inertia":[' + String(Float64(r.principal_inertia.x)) + "," + String(Float64(r.principal_inertia.y)) + "," + String(Float64(r.principal_inertia.z)) + "]"
            + ',"summary":' + json_quote(r.summary)
            + ',"errors":' + _str_list_json(r.errors) + "}"
        )
        return

    if cmd == "inertia":
        var shape = String(args[2]) if len(args) >= 3 else String("box")
        var w = String("1.0"); var h = String("1.0"); var d = String("1.0"); var rho = String("1000.0")
        var i = 3
        while i < len(args):
            var a = String(args[i])
            if a == "--w" and i + 1 < len(args):
                w = String(args[i + 1]); i += 2
            elif a == "--h" and i + 1 < len(args):
                h = String(args[i + 1]); i += 2
            elif a == "--d" and i + 1 < len(args):
                d = String(args[i + 1]); i += 2
            elif a == "--density" and i + 1 < len(args):
                rho = String(args[i + 1]); i += 2
            else:
                i += 1
        var r = eval_rig_pipe("inertia " + shape + " " + w + " " + h + " " + d + " " + rho)
        print(
            '{"ok":' + ("true" if r.ok else "false")
            + ',"command":"inertia","shape":' + json_quote(shape)
            + ',"mass_kg":' + String(r.mass_kg)
            + ',"principal_inertia":[' + String(Float64(r.principal_inertia.x)) + "," + String(Float64(r.principal_inertia.y)) + "," + String(Float64(r.principal_inertia.z)) + "]}"
        )
        return

    if cmd == "contact-sheet":
        var mode = String("quadruped_gallop")
        var out_path = String("")
        var i = 2
        if i < len(args) and not String(args[i]).startswith("--"):
            mode = String(args[i])
            i += 1
        while i < len(args):
            if String(args[i]) == "--out" and i + 1 < len(args):
                out_path = String(args[i + 1])
                i += 2
            else:
                i += 1
        var png = render_rig_contact_sheet_png(mode, 640, 320)
        var wrote = False
        if out_path.byte_length() > 0:
            var parent = parent_directory(out_path)
            if parent.byte_length() > 0 and parent != ".":
                _ = make_dirs(parent)
            wrote = write_file_durable(out_path, png)
        print(
            '{"ok":' + ("true" if len(png) > 100 else "false")
            + ',"command":"contact-sheet","mode":' + json_quote(mode)
            + ',"width":640,"height":320,"frames":8'
            + ',"png_bytes":' + String(len(png))
            + ',"wrote_out":' + ("true" if wrote else "false") + "}"
        )
        return

    print('{"ok":false,"error":"unknown subcommand: ' + cmd + '"}')
