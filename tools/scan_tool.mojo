"""Flint Pure-Mojo Scan-to-CAD Drone Harness CLI (`tools/scan_tool.mojo`).

Subcommands:
  demos                                                     List built-in deterministic scan demos
  inspect <ply|pcd|glb|demo:NAME> [--ortho top|front|side] [--out-png FILE]
  reconstruct <ply|pcd|glb|demo:NAME> [--mode obb|plane|cylinder|auto] [--tol 0.05]
              [--out-step FILE] [--out-glb FILE] [--out-dxf FILE] [--out-png FILE] [--out-json FILE]
"""
from std.collections import List
from std.sys import argv

from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import merge_native_model_meshes
from flint.assets.json_write import json_quote
from flint.assets.point_cloud import (
    PointCloud,
    demo_scan_by_name,
    demo_scan_names,
    parse_pcd_bytes,
    parse_ply_bytes,
    point_cloud_from_mesh,
)
from flint.core.math import Vec3
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_file_durable
from flint.procedural.scan_cad import ScanCadSession


def _load_target_scan(mut sess: ScanCadSession, target: String) -> Tuple[Bool, String]:
    if target.startswith("demo:"):
        var name = String(target[byte=5:])
        sess.load_demo(name)
        return (True, "")
    var low = target.lower()
    if low == "gabled_building" or low == "room_scan" or low == "mechanical_bracket":
        sess.load_demo(low)
        return (True, "")
    if low.endswith(".glb") or low.endswith(".gltf"):
        var model = load_native_glb(target)
        if len(model.meshes) == 0:
            return (False, "Failed to load GLB: " + target)
        var merged = merge_native_model_meshes(model)
        var cloud = point_cloud_from_mesh(merged, 4096)
        if not cloud.ok:
            return (False, cloud.error)
        sess.load_cloud(cloud^, target)
        return (True, "")
    var data = read_bytes(target)
    if len(data) == 0:
        return (False, "Unable to read scan file: " + target)
    var cloud = parse_pcd_bytes(data, target) if low.endswith(".pcd") else parse_ply_bytes(data, target)
    if not cloud.ok:
        return (False, cloud.error)
    sess.load_cloud(cloud^, target)
    return (True, "")


def _write_text_file(path: String, text: String) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    var buf = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        buf.append(b)
    return write_file_durable(path, buf)


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-scan <demos|inspect|reconstruct> [args]"}')
        return

    var cmd = String(args[1])

    if cmd == "demos":
        var names = demo_scan_names()
        var arr = String("[")
        for i in range(len(names)):
            if i > 0:
                arr += ","
            var c = demo_scan_by_name(names[i])
            arr += (
                '{"name":' + json_quote(names[i])
                + ',"points":' + String(c.count())
                + ',"diagonal_m":' + String(Float64(c.diagonal_length())) + "}"
            )
        arr += "]"
        print('{"ok":true,"command":"demos","count":' + String(len(names)) + ',"demos":' + arr + "}")
        return

    if cmd == "inspect":
        var target = String(args[2]) if len(args) >= 3 else String("demo:gabled_building")
        var ortho_view = String("")
        var out_png = String("")
        var i = 3
        while i < len(args):
            var a = String(args[i])
            if a == "--ortho" and i + 1 < len(args):
                ortho_view = String(args[i + 1])
                i += 2
            elif a == "--out-png" and i + 1 < len(args):
                out_png = String(args[i + 1])
                i += 2
            else:
                i += 1
        var sess = ScanCadSession()
        var lr = _load_target_scan(sess, target)
        if not lr[0]:
            print('{"ok":false,"error":' + json_quote(lr[1]) + "}")
            return
        var is_ortho = ortho_view.byte_length() > 0
        if is_ortho:
            sess.set_ortho_preset(ortho_view)
        var wrote_png = False
        if out_png.byte_length() > 0:
            wrote_png = sess.capture_view_png(out_png, 480, 320, "cloud", is_ortho)
        print(
            '{"ok":true,"command":"inspect","wrote_png":' + ("true" if wrote_png else "false")
            + ',"state":' + sess.state_summary_json() + "}"
        )
        return

    if cmd == "reconstruct":
        var target = String(args[2]) if len(args) >= 3 else String("demo:gabled_building")
        var mode = String("auto")
        var tol = Float32(0.05)
        var out_step = String("")
        var out_glb = String("")
        var out_dxf = String("")
        var out_png = String("")
        var out_json = String("")
        var i = 3
        while i < len(args):
            var a = String(args[i])
            if a == "--mode" and i + 1 < len(args):
                mode = String(args[i + 1])
                i += 2
            elif a == "--tol" and i + 1 < len(args):
                try:
                    tol = Float32(Float64(String(args[i + 1])))
                except:
                    pass
                i += 2
            elif a == "--out-step" and i + 1 < len(args):
                out_step = String(args[i + 1])
                i += 2
            elif a == "--out-glb" and i + 1 < len(args):
                out_glb = String(args[i + 1])
                i += 2
            elif a == "--out-dxf" and i + 1 < len(args):
                out_dxf = String(args[i + 1])
                i += 2
            elif a == "--out-png" and i + 1 < len(args):
                out_png = String(args[i + 1])
                i += 2
            elif a == "--out-json" and i + 1 < len(args):
                out_json = String(args[i + 1])
                i += 2
            else:
                i += 1

        var sess = ScanCadSession()
        var lr = _load_target_scan(sess, target)
        if not lr[0]:
            print('{"ok":false,"error":' + json_quote(lr[1]) + "}")
            return

        if mode == "plane":
            _ = sess.fit_plane_region("", Float32(0.025), 96, Float32(0.04), True, "DominantPlane")
        elif mode == "cylinder":
            _ = sess.fit_cylinder_region("", Float32(0.015), Vec3(), True, "FittedCylinder")
        elif mode == "obb":
            _ = sess.fit_obb_region("", True, "FittedOBB")
        else:
            # Auto: fit dominant plane + enclosing OBB of remaining geometry
            var pl = sess.fit_plane_region("", Float32(0.025), 96, Float32(0.04), True, "BasePlane")
            var ob = sess.fit_obb_region("", True, "MainBodyOBB")
            _ = pl
            _ = ob

        var fit = sess.evaluate_fit(tol)
        var qa = sess.evaluate_registration_qa(240, 160, False)

        var wrote_step = False
        var wrote_glb = False
        var wrote_dxf = False
        var wrote_png = False
        var wrote_json = False
        if out_step.byte_length() > 0:
            wrote_step = sess.export_step_file(out_step)[0]
        if out_glb.byte_length() > 0:
            wrote_glb = sess.export_glb_file(out_glb)[0]
        if out_dxf.byte_length() > 0:
            wrote_dxf = sess.export_ortho_dxf_file(out_dxf, "top")[0]
        if out_png.byte_length() > 0:
            wrote_png = sess.capture_view_png(out_png, 480, 320, "overlay", False)
        if out_json.byte_length() > 0:
            wrote_json = _write_text_file(out_json, sess.state_summary_json())

        print(
            '{"ok":true,"command":"reconstruct","mode":' + json_quote(mode)
            + ',"solids":' + String(len(sess.solids))
            + ',"fit_rms_m":' + String(Float64(fit.rms_error_m))
            + ',"fit_p95_m":' + String(Float64(fit.p95_error_m))
            + ',"fit_inlier_fraction":' + String(Float64(fit.inlier_fraction))
            + ',"silhouette_iou":' + String(Float64(qa.silhouette_iou))
            + ',"wrote_step":' + ("true" if wrote_step else "false")
            + ',"wrote_glb":' + ("true" if wrote_glb else "false")
            + ',"wrote_dxf":' + ("true" if wrote_dxf else "false")
            + ',"wrote_png":' + ("true" if wrote_png else "false")
            + ',"wrote_json":' + ("true" if wrote_json else "false") + "}"
        )
        return

    print('{"ok":false,"error":"Unknown scan subcommand","cmd":' + json_quote(cmd) + "}")
