"""Flint v5 Pure-Mojo COLMAP / TUM SfM Trajectory I/O, Keyframe SLERP & Adaptive Loop Refiner CLI (`tools/sfm_tool.mojo`).

Subcommands:
  inspect-tum <file.txt>                                          Inspect TUM camera-to-world trajectory
  inspect-colmap <dir>                                            Inspect COLMAP text model (cameras/images/points3D.txt)
  interp <tum_file> [--fps 30] [--out FILE.txt]                   Interpolate keyframe trajectory via SLERP + linear translation
  refine-demo [--views 8] [--points 36] [--max-iters 16]          Run coarse pose-graph averaging + adaptive-stopping bundle refinement
              [--colmap-out DIR] [--tum-out FILE.txt]
"""
from std.collections import List
from std.ffi import external_call
from std.math import max
from std.sys import argv

from flint.assets.json_write import json_quote
from flint.assets.sfm_io import (
    SfmPoint3D,
    SfmTrackedPoint3D,
    export_colmap_cameras_txt,
    export_colmap_images_txt,
    export_colmap_points3d_txt,
    export_tum_trajectory,
    interpolate_keyframe_trajectory,
    opencv_to_flint_pose,
    parse_colmap_cameras_bin,
    parse_colmap_cameras_txt,
    parse_colmap_images_bin,
    parse_colmap_images_txt,
    parse_colmap_points3d_bin,
    parse_colmap_points3d_txt,
    parse_tum_trajectory,
)
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_file_durable
from flint.procedural.loop_bundle import (
    LoopRefineConfig,
    build_synthetic_orbit_sfm_bench,
    coarse_pose_graph_average,
    compute_reprojection_rmse,
    refine_sfm_adaptive,
)


def _fail(msg: String):
    print('{"ok":false,"error":' + json_quote(msg) + "}")
    external_call["exit", NoneType](Int32(1))


def _parse_int_opt(args: List[String], flag: String, default_val: Int) -> Int:
    for i in range(len(args) - 1):
        if args[i] == flag:
            try:
                return Int(args[i + 1])
            except:
                return default_val
    return default_val


def _parse_str_opt(args: List[String], flag: String, default_val: String) -> String:
    for i in range(len(args) - 1):
        if args[i] == flag:
            return args[i + 1]
    return default_val


def _write_text(path: String, text: String) -> Bool:
    var pdir = parent_directory(path)
    if pdir.byte_length() > 0:
        _ = make_dirs(pdir)
    var b = text.as_bytes()
    var buf = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        buf.append(b[i])
    return write_file_durable(path, buf)


def _read_text(path: String) -> Tuple[Bool, String]:
    var data = read_bytes(path)
    if len(data) == 0:
        return (False, "")
    return (True, String(unsafe_from_utf8=data))


def _cmd_inspect_tum(args: List[String]):
    if len(args) < 3:
        _fail("usage: sfm inspect-tum <file.txt>")
    var path = args[2]
    var rd = _read_text(path)
    if not rd[0]:
        _fail("failed to read TUM file: " + path)
    var poses = parse_tum_trajectory(rd[1])
    if len(poses) == 0:
        _fail("no valid TUM poses found in: " + path)
    var first_flint = opencv_to_flint_pose(poses[0].pos_c2w, poses[0].rot_c2w)
    var dur = poses[len(poses) - 1].timestamp - poses[0].timestamp
    print(
        '{"ok":true,"file":' + json_quote(path)
        + ',"poses":' + String(len(poses))
        + ',"duration_sec":' + String(dur)
        + ',"first_flint_pos":[' + String(Float64(first_flint[0].x)) + "," + String(Float64(first_flint[0].y)) + "," + String(Float64(first_flint[0].z)) + "]}"
    )


def _cmd_inspect_colmap(args: List[String]):
    if len(args) < 3:
        _fail("usage: sfm inspect-colmap <dir>")
    var dir = args[2]
    # Auto-detect binary COLMAP (`cameras.bin`/`images.bin`/`points3D.bin`) first, then fallback to text.
    var cams_bin = read_bytes(dir + "/cameras.bin")
    var imgs_bin = read_bytes(dir + "/images.bin")
    if len(cams_bin) > 0 and len(imgs_bin) > 0:
        var pts_bin = read_bytes(dir + "/points3D.bin")
        var cams = parse_colmap_cameras_bin(cams_bin)
        var imgs = parse_colmap_images_bin(imgs_bin)
        var pts = parse_colmap_points3d_bin(pts_bin) if len(pts_bin) > 0 else List[SfmTrackedPoint3D]()
        print(
            '{"ok":true,"format":"binary","dir":' + json_quote(dir)
            + ',"cameras":' + String(len(cams))
            + ',"images":' + String(len(imgs))
            + ',"points3d":' + String(len(pts)) + "}"
        )
        return
    var cams_r = _read_text(dir + "/cameras.txt")
    var imgs_r = _read_text(dir + "/images.txt")
    var pts_r = _read_text(dir + "/points3D.txt")
    if not cams_r[0] or not imgs_r[0]:
        _fail("missing cameras.bin/images.bin or cameras.txt/images.txt in: " + dir)
    var cams = parse_colmap_cameras_txt(cams_r[1])
    var imgs = parse_colmap_images_txt(imgs_r[1])
    var pts = parse_colmap_points3d_txt(pts_r[1]) if pts_r[0] else List[SfmPoint3D]()
    print(
        '{"ok":true,"format":"text","dir":' + json_quote(dir)
        + ',"cameras":' + String(len(cams))
        + ',"images":' + String(len(imgs))
        + ',"points3d":' + String(len(pts)) + "}"
    )


def _cmd_interp(args: List[String]):
    if len(args) < 3:
        _fail("usage: sfm interp <tum_file> [--fps 30] [--out FILE.txt]")
    var path = args[2]
    var fps = max(1, _parse_int_opt(args, "--fps", 30))
    var out_path = _parse_str_opt(args, "--out", "")
    var rd = _read_text(path)
    if not rd[0]:
        _fail("failed to read TUM file: " + path)
    var kfs = parse_tum_trajectory(rd[1])
    if len(kfs) < 2:
        _fail("need at least 2 keyframes in TUM file")
    var t0 = kfs[0].timestamp
    var t1 = kfs[len(kfs) - 1].timestamp
    var steps = max(2, Int((t1 - t0) * Float64(fps)) + 1)
    var ts = List[Float64](capacity=steps)
    for i in range(steps):
        ts.append(t0 + (t1 - t0) * Float64(i) / Float64(max(1, steps - 1)))
    var dense = interpolate_keyframe_trajectory(kfs, ts)
    var wrote = False
    if out_path.byte_length() > 0:
        wrote = _write_text(out_path, export_tum_trajectory(dense))
    print(
        '{"ok":true,"keyframes":' + String(len(kfs))
        + ',"interpolated_frames":' + String(len(dense))
        + ',"fps":' + String(fps)
        + ',"wrote_out":' + ("true" if wrote else "false") + "}"
    )


def _cmd_refine_demo(args: List[String]):
    var nv = max(4, _parse_int_opt(args, "--views", 8))
    var npt = max(12, _parse_int_opt(args, "--points", 36))
    var max_it = max(2, _parse_int_opt(args, "--max-iters", 16))
    var colmap_out = _parse_str_opt(args, "--colmap-out", "")
    var tum_out = _parse_str_opt(args, "--tum-out", "")

    var bench = build_synthetic_orbit_sfm_bench(nv, npt, Float32(0.08), Float32(0.06))
    var scene = bench[0].copy()
    ref obs = bench[1]
    ref edges = bench[2]

    var rmse_noisy = compute_reprojection_rmse(scene, obs)
    coarse_pose_graph_average(scene.poses, edges, 10)
    var rmse_coarse = compute_reprojection_rmse(scene, obs)

    var cfg = LoopRefineConfig(max_it, Float32(0.25), Float32(1e-3), Float32(1e-2), True, True)
    var rep = refine_sfm_adaptive(scene, obs, cfg)

    var wrote_colmap = False
    if colmap_out.byte_length() > 0:
        _ = make_dirs(colmap_out)
        var w1 = _write_text(colmap_out + "/cameras.txt", export_colmap_cameras_txt(scene.cameras))
        var w2 = _write_text(colmap_out + "/images.txt", export_colmap_images_txt(scene.poses))
        var w3 = _write_text(colmap_out + "/points3D.txt", export_colmap_points3d_txt(scene.points))
        wrote_colmap = w1 and w2 and w3

    var wrote_tum = False
    if tum_out.byte_length() > 0:
        wrote_tum = _write_text(tum_out, export_tum_trajectory(scene.poses))

    print(
        '{"ok":true,"views":' + String(len(scene.poses))
        + ',"points":' + String(len(scene.points))
        + ',"observations":' + String(len(obs))
        + ',"rmse_noisy_px":' + String(Float64(rmse_noisy))
        + ',"rmse_after_coarse_px":' + String(Float64(rmse_coarse))
        + ',"rmse_final_px":' + String(Float64(rep.final_rmse_px))
        + ',"stop_iter":' + String(rep.stop_iter)
        + ',"converged":' + ("true" if rep.converged else "false")
        + ',"wrote_colmap":' + ("true" if wrote_colmap else "false")
        + ',"wrote_tum":' + ("true" if wrote_tum else "false") + "}"
    )


def main():
    var raw = argv()
    var args = List[String](capacity=len(raw))
    for i in range(len(raw)):
        args.append(String(raw[i]))
    if len(args) < 2:
        _fail("usage: sfm <inspect-tum|inspect-colmap|interp|refine-demo> ...")
    var cmd = args[1]
    if cmd == "inspect-tum":
        _cmd_inspect_tum(args)
    elif cmd == "inspect-colmap":
        _cmd_inspect_colmap(args)
    elif cmd == "interp":
        _cmd_interp(args)
    elif cmd == "refine-demo":
        _cmd_refine_demo(args)
    else:
        _fail("unknown subcommand: " + cmd)
