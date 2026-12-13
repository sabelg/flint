"""Pure-Mojo `flint unrender` CLI tool (`tools/unrender_tool.mojo`).

Implements real `--Werror`-verified inverse-rendering subcommands backed by
`flint.render.unrender_fit`, `flint.render.nbv_planner`, `flint.assets.jpeg`,
and `flint.assets.glb_native`:
  - `camera`          : Sobel+LSD + RANSAC vanishing-point camera estimation (`--image`)
  - `residuals`       : Spatial patch RMSE & color/luma residual ranker (`--image`, `--ref-image`)
  - `walk-clearance`  : First-person human-cylinder corridor/headroom audit (`--glb`)
  - `fit`             : Closed-loop SPSA + 4-basis NNLS PBR/pose optimizer (`--image`, `--glb`)
  - `certify`         : Topology, polyhedral mass, resting stability & NBV asset certification (`--glb`)
"""
from std.collections import List
from std.ffi import external_call
from std.math import abs, max, min
from std.sys import argv
from flint.assets.glb_native import load_native_model_file
from flint.assets.image import NativeImage, srgb_u8_to_linear
from flint.assets.jpeg import decode_image_auto
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh, NativeModel
from flint.core.math import Vec2, Vec3
from flint.platform.os import read_bytes
from flint.render.nbv_planner import certify_asset
from flint.render.unrender_fit import (
    ClosedLoopSceneParams,
    WalkClearanceConfig,
    audit_walk_clearance,
    estimate_camera_from_image_lines,
    optimize_unrender_closed_loop,
    rank_image_residuals,
    render_closed_loop_hdr,
    seed_closed_loop_params_from_image,
    solve_camera_from_vanishing_points,
)


def _exit_code(rc: Int):
    external_call["exit", NoneType](Int32(rc))


def _print_help():
    print("Usage: flint-unrender <camera|residuals|walk-clearance|fit|certify> [options]")
    print("")
    print("Subcommands:")
    print("  camera          Estimate pinhole camera FOV/pitch/roll via Sobel+LSD + RANSAC VPs")
    print("  residuals       Rank spatial RGB RMSE patches and color/luma residual diagnoses")
    print("  walk-clearance  Audit first-person corridor & headroom clearance along floor path")
    print("  fit             Run closed-loop SPSA + NNLS Cook-Torrance PBR & pose optimization")
    print("  certify         Certify mesh topology, resting stability & NBV surface coverage")
    print("")
    print("Options:")
    print("  --image <path>        Input image (PNG/JPEG/WebP/KTX2) for camera/residuals/fit")
    print("  --ref-image <path>    Reference image for residuals comparison")
    print("  --glb <path>          Input GLB/glTF 3D model for walk-clearance/fit/certify")
    print("  --iters <N>           Optimization iterations for fit (default: 12)")
    print("  --width <N>           Raster width (default: 48)")
    print("  --height <N>          Raster height (default: 48)")
    print("  --grid-x <N>          Residual patch grid columns (default: 4)")
    print("  --grid-y <N>          Residual patch grid rows (default: 4)")
    print("  --nbv-budget <N>      NBV view budget for certify (default: 6)")
    print("  --min-coverage <F>    Minimum NBV coverage for certify (default: 0.85)")
    print("  --no-auto-seed        Disable image-line camera auto-seeding in fit")
    print("  --help, -h            Show this help message")


def _arg_val(args: List[String], flag: String, default: String) -> String:
    for i in range(len(args) - 1):
        if args[i] == flag:
            return args[i + 1]
    return default


def _has_flag(args: List[String], flag: String) -> Bool:
    for i in range(len(args)):
        if args[i] == flag:
            return True
    return False


def _parse_int(s: String, fallback: Int) -> Int:
    var b = s.as_bytes()
    var n = len(b)
    if n == 0:
        return fallback
    var i = 0
    var sign = 1
    if b[0] == UInt8(45):
        sign = -1
        i = 1
    if i >= n:
        return fallback
    var v = 0
    while i < n:
        if b[i] < UInt8(48) or b[i] > UInt8(57):
            return fallback
        v = v * 10 + Int(b[i] - UInt8(48))
        i += 1
    return sign * v


def _parse_f32(s: String, fallback: Float32) -> Float32:
    try:
        return Float32(Float64(s))
    except:
        return fallback


def _native_image_to_rgba(img: NativeImage) -> List[UInt8]:
    """Unpacks `NativeImage.pixels` (`0xAARRGGBB`) into interleaved RGBA bytes."""
    var n = img.width * img.height
    var rgba = List[UInt8](capacity=n * 4)
    var lim = min(n, len(img.pixels))
    for i in range(lim):
        var px = img.pixels[i]
        rgba.append(UInt8((px >> UInt32(16)) & UInt32(0xFF)))
        rgba.append(UInt8((px >> UInt32(8)) & UInt32(0xFF)))
        rgba.append(UInt8(px & UInt32(0xFF)))
        rgba.append(UInt8((px >> UInt32(24)) & UInt32(0xFF)))
    while len(rgba) < n * 4:
        rgba.append(UInt8(0))
    return rgba^


def _load_image_rgba(path: String, max_size: Int = 1024) -> Tuple[Bool, Int, Int, List[UInt8]]:
    var raw = read_bytes(path)
    if len(raw) == 0:
        return (False, 0, 0, List[UInt8]())
    var img = decode_image_auto(raw, maximum_size=max_size)
    if not img.valid or img.width <= 0 or img.height <= 0 or len(img.pixels) < img.width * img.height:
        return (False, 0, 0, List[UInt8]())
    var rgba = _native_image_to_rgba(img)
    return (True, img.width, img.height, rgba^)


def _resample_rgba_nn(src: List[UInt8], sw: Int, sh: Int, dw: Int, dh: Int) -> List[UInt8]:
    var out = List[UInt8](length=dw * dh * 4, fill=UInt8(255))
    if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
        return out^
    for y in range(dh):
        var sy = min(sh - 1, (y * sh) // dh)
        for x in range(dw):
            var sx = min(sw - 1, (x * sw) // dw)
            var sb = (sy * sw + sx) * 4
            var db = (y * dw + x) * 4
            out[db] = src[sb]
            out[db + 1] = src[sb + 1]
            out[db + 2] = src[sb + 2]
            out[db + 3] = src[sb + 3]
    return out^


def _rgba_to_hdr_and_mask(rgba: List[UInt8], w: Int, h: Int) -> Tuple[List[Float32], List[UInt8]]:
    var n = w * h
    var hdr = List[Float32](capacity=n * 3)
    var mask = List[UInt8](capacity=n)
    # Estimate background color from the four image corners
    var bg_r = Int(rgba[0])
    var bg_g = Int(rgba[1])
    var bg_b = Int(rgba[2])
    if n >= 4:
        var c1 = (w - 1) * 4
        var c2 = ((h - 1) * w) * 4
        var c3 = (n - 1) * 4
        bg_r = (Int(rgba[0]) + Int(rgba[c1]) + Int(rgba[c2]) + Int(rgba[c3])) // 4
        bg_g = (Int(rgba[1]) + Int(rgba[c1 + 1]) + Int(rgba[c2 + 1]) + Int(rgba[c3 + 1])) // 4
        bg_b = (Int(rgba[2]) + Int(rgba[c1 + 2]) + Int(rgba[c2 + 2]) + Int(rgba[c3 + 2])) // 4
    var fg_cnt = 0
    for i in range(n):
        var b = i * 4
        var r8 = Int(rgba[b])
        var g8 = Int(rgba[b + 1])
        var b8 = Int(rgba[b + 2])
        var a8 = Int(rgba[b + 3])
        hdr.append(srgb_u8_to_linear(r8))
        hdr.append(srgb_u8_to_linear(g8))
        hdr.append(srgb_u8_to_linear(b8))
        var diff = abs(r8 - bg_r) + abs(g8 - bg_g) + abs(b8 - bg_b)
        var is_fg = (a8 > 127) and (diff >= 18)
        if is_fg:
            mask.append(UInt8(255))
            fg_cnt += 1
        else:
            mask.append(UInt8(0))
    # If image is uniform/full-frame, treat non-transparent pixels as foreground
    if fg_cnt == 0:
        for i in range(n):
            mask[i] = UInt8(255) if rgba[i * 4 + 3] > UInt8(127) else UInt8(0)
    return (hdr^, mask^)


def _merge_model_meshes(model: NativeModel) -> NativeMesh:
    var merged = NativeMesh()
    merged.name = "merged_glb"
    var vert_base = 0
    for mi in range(len(model.meshes)):
        ref m = model.meshes[mi]
        var vc = m.vertex_count()
        if vc <= 0 or len(m.indices) < 3:
            continue
        var has_nrm = len(m.normals) >= vc * 3
        for v in range(vc):
            merged.positions.append(m.positions[v * 3])
            merged.positions.append(m.positions[v * 3 + 1])
            merged.positions.append(m.positions[v * 3 + 2])
            if has_nrm:
                merged.normals.append(m.normals[v * 3])
                merged.normals.append(m.normals[v * 3 + 1])
                merged.normals.append(m.normals[v * 3 + 2])
            else:
                merged.normals.append(Float32(0.0))
                merged.normals.append(Float32(1.0))
                merged.normals.append(Float32(0.0))
        for ii in range(len(m.indices)):
            merged.indices.append(vert_base + m.indices[ii])
        vert_base += vc
    merged.ensure_bounds()
    return merged^


def _build_unit_cube_mesh() -> NativeMesh:
    """Watertight, resting-stable unit cube on y=[0, 1] for default `certify` / `walk-clearance`."""
    var m = NativeMesh()
    m.name = "unit_cube"
    var pts = List[Vec3]()
    pts.append(Vec3(-0.5, 0.0, -0.5))
    pts.append(Vec3(0.5, 0.0, -0.5))
    pts.append(Vec3(0.5, 1.0, -0.5))
    pts.append(Vec3(-0.5, 1.0, -0.5))
    pts.append(Vec3(-0.5, 0.0, 0.5))
    pts.append(Vec3(0.5, 0.0, 0.5))
    pts.append(Vec3(0.5, 1.0, 0.5))
    pts.append(Vec3(-0.5, 1.0, 0.5))
    for i in range(len(pts)):
        m.positions.append(pts[i].x)
        m.positions.append(pts[i].y)
        m.positions.append(pts[i].z)
        var n = Vec3(pts[i].x, pts[i].y - Float32(0.5), pts[i].z).normalized()
        m.normals.append(n.x)
        m.normals.append(n.y)
        m.normals.append(n.z)
    var tris = [
        0, 2, 1, 0, 3, 2,  # -Z
        4, 5, 6, 4, 6, 7,  # +Z
        0, 1, 5, 0, 5, 4,  # -Y (bottom)
        3, 6, 2, 3, 7, 6,  # +Y (top)
        0, 4, 7, 0, 7, 3,  # -X
        1, 2, 6, 1, 6, 5,  # +X
    ]
    for i in range(len(tris)):
        m.indices.append(tris[i])
    m.ensure_bounds()
    return m^


def _build_default_corridor_obstacle() -> NativeMesh:
    """Side wall positioned at x=[1.2, 1.6] leaving clear walk path along x=0."""
    var m = NativeMesh()
    m.name = "corridor_side_wall"
    var pts = [
        Vec3(1.2, 0.0, -2.0), Vec3(1.6, 0.0, -2.0), Vec3(1.6, 2.6, -2.0), Vec3(1.2, 2.6, -2.0),
        Vec3(1.2, 0.0, 4.0),  Vec3(1.6, 0.0, 4.0),  Vec3(1.6, 2.6, 4.0),  Vec3(1.2, 2.6, 4.0),
    ]
    for i in range(len(pts)):
        m.positions.append(pts[i].x)
        m.positions.append(pts[i].y)
        m.positions.append(pts[i].z)
        m.normals.append(Float32(-1.0))
        m.normals.append(Float32(0.0))
        m.normals.append(Float32(0.0))
    var tris = [
        0, 2, 1, 0, 3, 2,
        4, 5, 6, 4, 6, 7,
        0, 4, 7, 0, 7, 3,
        1, 2, 6, 1, 6, 5,
    ]
    for i in range(len(tris)):
        m.indices.append(tris[i])
    m.ensure_bounds()
    return m^


def _run_camera(args: List[String], w: Int, h: Int):
    var img_path = _arg_val(args, "--image", "")
    if img_path.byte_length() > 0:
        var loaded = _load_image_rgba(img_path, max_size=512)
        if not loaded[0]:
            print('{"action":"camera","ok":false,"error":' + json_quote("failed to load image: " + img_path) + "}")
            _exit_code(1)
            return
        var est = estimate_camera_from_image_lines(loaded[3], loaded[1], loaded[2])
        print(
            '{"action":"camera","ok":'
            + ("true" if est[0] else "false")
            + ',"image":' + json_quote(img_path)
            + ',"lines":' + String(len(est[2]))
            + ',"fov_y_deg":' + String(est[1].fov_y_deg)
            + ',"focal_px":' + String(est[1].focal_px)
            + ',"pitch_deg":' + String(est[1].pitch_deg)
            + ',"roll_deg":' + String(est[1].roll_deg)
            + ',"width":' + String(loaded[1])
            + ',"height":' + String(loaded[2]) + "}"
        )
        return
    var vp_res = solve_camera_from_vanishing_points(
        Vec2(Float32(-180.0), Float32(h) * Float32(0.5)),
        Vec2(Float32(w) + Float32(220.0), Float32(h) * Float32(0.5)),
        w,
        h,
    )
    print(
        '{"action":"camera","ok":'
        + ("true" if vp_res[0] else "false")
        + ',"fov_y_deg":' + String(vp_res[1].fov_y_deg)
        + ',"focal_px":' + String(vp_res[1].focal_px)
        + ',"pitch_deg":' + String(vp_res[1].pitch_deg)
        + ',"roll_deg":' + String(vp_res[1].roll_deg)
        + ',"width":' + String(w)
        + ',"height":' + String(h) + "}"
    )


def _run_residuals(args: List[String], w: Int, h: Int):
    var img_path = _arg_val(args, "--image", "")
    var ref_path = _arg_val(args, "--ref-image", "")
    var gx = max(1, _parse_int(_arg_val(args, "--grid-x", "4"), 4))
    var gy = max(1, _parse_int(_arg_val(args, "--grid-y", "4"), 4))

    var cw = w
    var ch = h
    var cand_rgba: List[UInt8]
    var ref_rgba: List[UInt8]

    if img_path.byte_length() > 0:
        var c_load = _load_image_rgba(img_path, max_size=1024)
        if not c_load[0]:
            print('{"action":"residuals","ok":false,"error":' + json_quote("failed to load image: " + img_path) + "}")
            _exit_code(1)
            return
        cw = c_load[1]
        ch = c_load[2]
        cand_rgba = c_load[3].copy()
        if ref_path.byte_length() > 0:
            var r_load = _load_image_rgba(ref_path, max_size=1024)
            if not r_load[0]:
                print('{"action":"residuals","ok":false,"error":' + json_quote("failed to load ref image: " + ref_path) + "}")
                _exit_code(1)
                return
            if r_load[1] != cw or r_load[2] != ch:
                ref_rgba = _resample_rgba_nn(r_load[3], r_load[1], r_load[2], cw, ch)
            else:
                ref_rgba = r_load[3].copy()
        else:
            ref_rgba = List[UInt8](length=cw * ch * 4, fill=UInt8(128))
            for i in range(cw * ch):
                ref_rgba[i * 4 + 3] = UInt8(255)
    else:
        cand_rgba = List[UInt8](length=cw * ch * 4, fill=UInt8(120))
        ref_rgba = List[UInt8](length=cw * ch * 4, fill=UInt8(128))
        for y in range(ch):
            for x in range(cw):
                var b = (y * cw + x) * 4
                cand_rgba[b] = UInt8(140 if x < cw // 2 else 112)
                cand_rgba[b + 1] = UInt8(124)
                cand_rgba[b + 2] = UInt8(116)
                cand_rgba[b + 3] = UInt8(255)
                ref_rgba[b] = UInt8(128)
                ref_rgba[b + 1] = UInt8(128)
                ref_rgba[b + 2] = UInt8(128)
                ref_rgba[b + 3] = UInt8(255)

    var rep = rank_image_residuals(cand_rgba, ref_rgba, cw, ch, gx, gy)
    print(
        '{"action":"residuals","ok":true,"width":' + String(cw)
        + ',"height":' + String(ch)
        + ',"global_rmse":' + String(rep.global_rmse)
        + ',"patches":' + String(len(rep.ranked_patches))
        + ',"report":' + rep.to_json(top_k=5) + "}"
    )


def _run_walk_clearance(args: List[String]):
    var glb_path = _arg_val(args, "--glb", "")
    var obstacles = List[NativeMesh]()
    var obstacle_names = List[String]()
    var waypoints = List[Vec3]()

    if glb_path.byte_length() > 0:
        var model = load_native_model_file(glb_path)
        if not model.loaded() or len(model.meshes) == 0:
            print('{"action":"walk-clearance","ok":false,"error":' + json_quote("failed to load glb: " + glb_path) + "}")
            _exit_code(1)
            return
        var min_x = Float32(1.0e9); var max_x = Float32(-1.0e9)
        var min_y = Float32(1.0e9)
        var min_z = Float32(1.0e9); var max_z = Float32(-1.0e9)
        for mi in range(len(model.meshes)):
            var m = model.meshes[mi].copy()
            m.ensure_bounds()
            var vc = m.vertex_count()
            for v in range(vc):
                var px = m.positions[v * 3]
                var py = m.positions[v * 3 + 1]
                var pz = m.positions[v * 3 + 2]
                min_x = min(min_x, px); max_x = max(max_x, px)
                min_y = min(min_y, py)
                min_z = min(min_z, pz); max_z = max(max_z, pz)
            var nm = m.name if m.name.byte_length() > 0 else ("mesh_" + String(mi))
            obstacles.append(m^)
            obstacle_names.append(nm)
        if min_y > Float32(1.0e8):
            min_y = Float32(0.0); min_x = Float32(-1.0); max_x = Float32(1.0)
            min_z = Float32(-1.0); max_z = Float32(1.0)
        var cx = (min_x + max_x) * Float32(0.5)
        waypoints.append(Vec3(cx, min_y, min_z - Float32(1.0)))
        waypoints.append(Vec3(cx, min_y, max_z + Float32(1.0)))
    else:
        obstacles.append(_build_default_corridor_obstacle())
        obstacle_names.append(String("corridor_side_wall"))
        waypoints.append(Vec3(Float32(0.0), Float32(0.0), Float32(-1.5)))
        waypoints.append(Vec3(Float32(0.0), Float32(0.0), Float32(3.5)))

    var cfg = WalkClearanceConfig()
    var audit = audit_walk_clearance(waypoints, obstacles, obstacle_names, cfg)
    print(
        '{"action":"walk-clearance","ok":true,"passed":'
        + ("true" if audit.passed else "false")
        + ',"samples":' + String(audit.samples_checked)
        + ',"snags":' + String(len(audit.snags))
        + ',"report":' + audit.to_json(compact=False) + "}"
    )


def _run_fit(args: List[String], w: Int, h: Int, iters: Int):
    var img_path = _arg_val(args, "--image", "")
    var glb_path = _arg_val(args, "--glb", "")
    var auto_seed = not _has_flag(args, "--no-auto-seed")

    var mesh = NativeMesh()
    if glb_path.byte_length() > 0:
        var model = load_native_model_file(glb_path)
        if not model.loaded() or len(model.meshes) == 0:
            print('{"action":"fit","ok":false,"error":' + json_quote("failed to load glb: " + glb_path) + "}")
            _exit_code(1)
            return
        mesh = _merge_model_meshes(model)

    var fw = max(8, min(128, w))
    var fh = max(8, min(128, h))
    var init_p = ClosedLoopSceneParams(
        center_x=Float32(fw) * Float32(0.5),
        center_y=Float32(fh) * Float32(0.5),
        radius_px=Float32(min(fw, fh)) * Float32(0.32),
        albedo_r=Float32(0.45),
        albedo_g=Float32(0.45),
        albedo_b=Float32(0.45),
        roughness=Float32(0.55),
    )
    var camera_seeded = False
    var detected_lines = 0
    var ref_hdr: List[Float32]
    var ref_mask: List[UInt8]

    if img_path.byte_length() > 0:
        var loaded = _load_image_rgba(img_path, max_size=256)
        if not loaded[0]:
            print('{"action":"fit","ok":false,"error":' + json_quote("failed to load image: " + img_path) + "}")
            _exit_code(1)
            return
        if auto_seed:
            var seeded = seed_closed_loop_params_from_image(loaded[3], loaded[1], loaded[2], init_p)
            camera_seeded = seeded[0]
            detected_lines = seeded[3]
            if seeded[0]:
                init_p = seeded[1]
        var fit_rgba = loaded[3].copy()
        fw = loaded[1]
        fh = loaded[2]
        if fw > 64 or fh > 64:
            fw = min(64, max(16, w))
            fh = min(64, max(16, h))
            fit_rgba = _resample_rgba_nn(loaded[3], loaded[1], loaded[2], fw, fh)
            init_p.center_x = Float32(fw) * Float32(0.5)
            init_p.center_y = Float32(fh) * Float32(0.5)
            init_p.radius_px = Float32(min(fw, fh)) * Float32(0.32)
        var hm = _rgba_to_hdr_and_mask(fit_rgba, fw, fh)
        ref_hdr = hm[0].copy()
        ref_mask = hm[1].copy()
    else:
        var gt = ClosedLoopSceneParams(
            center_x=Float32(fw) * Float32(0.52),
            center_y=Float32(fh) * Float32(0.48),
            radius_px=Float32(min(fw, fh)) * Float32(0.34),
            albedo_r=Float32(0.72),
            albedo_g=Float32(0.32),
            albedo_b=Float32(0.20),
            roughness=Float32(0.35),
        )
        var target_mesh = mesh.copy() if len(mesh.indices) >= 3 else _build_unit_cube_mesh()
        if len(mesh.indices) < 3:
            mesh = target_mesh.copy()
        var ref_render = render_closed_loop_hdr(target_mesh, gt, fw, fh)
        ref_hdr = ref_render[0].copy()
        ref_mask = ref_render[1].copy()

    var fit = optimize_unrender_closed_loop(
        ref_hdr,
        ref_mask,
        fw,
        fh,
        init_p,
        iters=max(1, iters),
        mesh=mesh,
        auto_seed_camera=auto_seed and not camera_seeded,
    )
    print(
        '{"action":"fit","ok":true,"width":' + String(fw)
        + ',"height":' + String(fh)
        + ',"camera_seeded":' + ("true" if camera_seeded else "false")
        + ',"lines":' + String(detected_lines)
        + ',"iterations":' + String(fit.iterations)
        + ',"initial_loss":' + String(fit.initial_loss)
        + ',"final_loss":' + String(fit.final_loss)
        + ',"initial_hdr_flip":' + String(fit.initial_hdr_flip)
        + ',"final_hdr_flip":' + String(fit.final_hdr_flip)
        + ',"final_chamfer_px":' + String(fit.final_chamfer_px)
        + ',"fov_y_deg":' + String(fit.fitted_camera.fov_y_deg)
        + ',"albedo":[' + String(fit.params.albedo_r) + ',' + String(fit.params.albedo_g) + ',' + String(fit.params.albedo_b) + ']'
        + ',"roughness":' + String(fit.params.roughness)
        + ',"metallic":' + String(fit.params.metallic) + "}"
    )


def _run_certify(args: List[String]):
    var glb_path = _arg_val(args, "--glb", "")
    var nbv_budget = max(1, _parse_int(_arg_val(args, "--nbv-budget", "6"), 6))
    var min_cov = _parse_f32(_arg_val(args, "--min-coverage", "0.85"), Float32(0.85))

    var mesh: NativeMesh
    var asset_name = String("unit_cube")
    if glb_path.byte_length() > 0:
        var model = load_native_model_file(glb_path)
        if not model.loaded() or len(model.meshes) == 0:
            print('{"action":"certify","ok":false,"error":' + json_quote("failed to load glb: " + glb_path) + "}")
            _exit_code(1)
            return
        mesh = _merge_model_meshes(model)
        asset_name = glb_path
    else:
        mesh = _build_unit_cube_mesh()

    var cert = certify_asset(mesh, asset_name=asset_name, nbv_budget=nbv_budget, min_coverage=min_cov)
    print(
        '{"action":"certify","ok":true,"qa_passed":'
        + ("true" if cert.qa_passed else "false")
        + ',"certificate":' + cert.to_json() + "}"
    )


def main():
    var raw_args = argv()
    var args = List[String]()
    for i in range(len(raw_args)):
        args.append(String(raw_args[i]))
    if len(args) <= 1 or _has_flag(args, "--help") or _has_flag(args, "-h"):
        _print_help()
        return

    var action = args[1]
    var iters = max(1, _parse_int(_arg_val(args, "--iters", "12"), 12))
    var w = max(8, _parse_int(_arg_val(args, "--width", "48"), 48))
    var h = max(8, _parse_int(_arg_val(args, "--height", "48"), 48))

    if action == "camera":
        _run_camera(args, w, h)
    elif action == "residuals":
        _run_residuals(args, w, h)
    elif action == "walk-clearance":
        _run_walk_clearance(args)
    elif action == "fit":
        _run_fit(args, w, h, iters)
    elif action == "certify":
        _run_certify(args)
    else:
        print('{"ok":false,"error":' + json_quote("unknown unrender action: " + action) + "}")
        _exit_code(2)
