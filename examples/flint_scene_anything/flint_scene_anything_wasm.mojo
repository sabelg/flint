"""Flint Scene-Anything — 100% Pure Mojo 1.3 Freestanding WASM32 True-Scale Editable Room Engine.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 engine inspired by `TiElixir/blender-anything`:
  - 3 True-Scale Reconstructed Architectural Rooms (Sunlit Cafe, Tiled Kitchen, Studio Loft)
    with 12 individually selectable & editable objects per scene.
  - Explicit Provenance Tagging (`MEASURED` emerald vs `ESTIMATED` amber) + exact cm dimensions.
  - 24-Frame Solved Phone-Video Camera Trajectory ribbon + 3D gold metric tape-measure guides.
  - Live Object Transform Editing (Move X/Z, Scale) + Matched Footage Relighting & Provenance Audit.
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime MAX_OBJS: Int = 16
comptime MAX_GPU_V: Int = 8192
comptime MAX_GLINES: Int = 128


struct SceneAnythingWasmState:
    var scene_id: Int32         # 0=Sunlit Cafe, 1=Tiled Kitchen, 2=Studio Loft
    var viz_mode: Int32         # 0=Matched Lighting, 1=Provenance Audit, 2=Clay Metric
    var selected_idx: Int32     # 0..n_objs-1
    var cam_frame: Int32        # 0..24 solved phone video frame
    var room_w: Float32
    var room_h: Float32
    var room_d: Float32

    # Editable Scene Objects (true metric meters)
    var n_objs: Int32
    var o_px: Array[Float32, MAX_OBJS]
    var o_py: Array[Float32, MAX_OBJS]
    var o_pz: Array[Float32, MAX_OBJS]
    var o_sx: Array[Float32, MAX_OBJS]
    var o_sy: Array[Float32, MAX_OBJS]
    var o_sz: Array[Float32, MAX_OBJS]
    var o_r:  Array[Float32, MAX_OBJS]
    var o_g:  Array[Float32, MAX_OBJS]
    var o_b:  Array[Float32, MAX_OBJS]
    var o_prov: Array[Int32, MAX_OBJS]  # 1=MEASURED, 0=ESTIMATED
    var o_mat: Array[Float32, MAX_OBJS] # 0=matte plaster, 0.4=wood/tile, 0.85=metal/glass

    # Solved active camera pose [eye_x, eye_y, eye_z, tgt_x, tgt_y, tgt_z]
    var cam_pose: Array[Float32, 6]
    var measured_cnt: Int32
    var estimated_cnt: Int32

    # Packed GPU buffers
    # gpu_verts [MAX_GPU_V * 10]: px,py,pz, nx,ny,nz, r,g,b, mat
    var gpu_vcount: Int32
    var gpu_verts: Array[Float32, MAX_GPU_V * 10]
    # gpu_glines [MAX_GLINES * 9]: ax,ay,az, bx,by,bz, r,g,b
    var gline_count: Int32
    var gpu_glines: Array[Float32, MAX_GLINES * 9]


@always_inline
def _st(ptr: Int) -> Pointer[SceneAnythingWasmState, MutAnyOrigin]:
    return Pointer[SceneAnythingWasmState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _push_v(
    s: Pointer[SceneAnythingWasmState, MutAnyOrigin],
    px: Float32, py: Float32, pz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32, mat: Float32,
):
    var vi = Int(s[].gpu_vcount)
    if vi >= MAX_GPU_V: return
    var o = vi * 10
    s[].gpu_verts[o + 0] = px; s[].gpu_verts[o + 1] = py; s[].gpu_verts[o + 2] = pz
    s[].gpu_verts[o + 3] = nx; s[].gpu_verts[o + 4] = ny; s[].gpu_verts[o + 5] = nz
    s[].gpu_verts[o + 6] = r; s[].gpu_verts[o + 7] = g; s[].gpu_verts[o + 8] = b
    s[].gpu_verts[o + 9] = mat
    s[].gpu_vcount = Int32(vi + 1)


@always_inline
def _push_tri(
    s: Pointer[SceneAnythingWasmState, MutAnyOrigin],
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    cx: Float32, cy: Float32, cz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32, mat: Float32,
):
    _push_v(s, ax, ay, az, nx, ny, nz, r, g, b, mat)
    _push_v(s, bx, by, bz, nx, ny, nz, r, g, b, mat)
    _push_v(s, cx, cy, cz, nx, ny, nz, r, g, b, mat)


@always_inline
def _add_line(
    s: Pointer[SceneAnythingWasmState, MutAnyOrigin],
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    r: Float32, g: Float32, b: Float32,
):
    var gi = Int(s[].gline_count)
    if gi >= MAX_GLINES: return
    var o = gi * 9
    s[].gpu_glines[o + 0] = ax; s[].gpu_glines[o + 1] = ay; s[].gpu_glines[o + 2] = az
    s[].gpu_glines[o + 3] = bx; s[].gpu_glines[o + 4] = by; s[].gpu_glines[o + 5] = bz
    s[].gpu_glines[o + 6] = r;  s[].gpu_glines[o + 7] = g;  s[].gpu_glines[o + 8] = b
    s[].gline_count = Int32(gi + 1)


def _add_wire_box(
    s: Pointer[SceneAnythingWasmState, MutAnyOrigin],
    cx: Float32, cy: Float32, cz: Float32,
    hx: Float32, hy: Float32, hz: Float32,
    r: Float32, g: Float32, b: Float32,
):
    var x0 = cx - hx; var x1 = cx + hx; var y0 = cy - hy; var y1 = cy + hy; var z0 = cz - hz; var z1 = cz + hz
    _add_line(s, x0,y0,z0, x1,y0,z0, r,g,b); _add_line(s, x1,y0,z0, x1,y0,z1, r,g,b)
    _add_line(s, x1,y0,z1, x0,y0,z1, r,g,b); _add_line(s, x0,y0,z1, x0,y0,z0, r,g,b)
    _add_line(s, x0,y1,z0, x1,y1,z0, r,g,b); _add_line(s, x1,y1,z0, x1,y1,z1, r,g,b)
    _add_line(s, x1,y1,z1, x0,y1,z1, r,g,b); _add_line(s, x0,y1,z1, x0,y1,z0, r,g,b)
    _add_line(s, x0,y0,z0, x0,y1,z0, r,g,b); _add_line(s, x1,y0,z0, x1,y1,z0, r,g,b)
    _add_line(s, x1,y0,z1, x1,y1,z1, r,g,b); _add_line(s, x0,y0,z1, x0,y1,z1, r,g,b)


def _emit_box(
    s: Pointer[SceneAnythingWasmState, MutAnyOrigin],
    cx: Float32, cy: Float32, cz: Float32,
    hx: Float32, hy: Float32, hz: Float32,
    r: Float32, g: Float32, b: Float32, mat: Float32,
):
    var x0 = cx - hx; var x1 = cx + hx; var y0 = cy - hy; var y1 = cy + hy; var z0 = cz - hz; var z1 = cz + hz
    _push_tri(s, x0,y1,z0, x1,y1,z0, x1,y1,z1, 0,1,0, r,g,b,mat)
    _push_tri(s, x0,y1,z0, x1,y1,z1, x0,y1,z1, 0,1,0, r,g,b,mat)
    _push_tri(s, x0,y0,z0, x1,y0,z1, x1,y0,z0, 0,-1,0, r*0.78,g*0.78,b*0.78,mat)
    _push_tri(s, x0,y0,z0, x0,y0,z1, x1,y0,z1, 0,-1,0, r*0.78,g*0.78,b*0.78,mat)
    _push_tri(s, x0,y0,z1, x1,y0,z1, x1,y1,z1, 0,0,1, r,g,b,mat)
    _push_tri(s, x0,y0,z1, x1,y1,z1, x0,y1,z1, 0,0,1, r,g,b,mat)
    _push_tri(s, x1,y0,z0, x0,y0,z0, x0,y1,z0, 0,0,-1, r,g,b,mat)
    _push_tri(s, x1,y0,z0, x0,y1,z0, x1,y1,z0, 0,0,-1, r,g,b,mat)
    _push_tri(s, x1,y0,z1, x1,y0,z0, x1,y1,z0, 1,0,0, r*0.92,g*0.92,b*0.92,mat)
    _push_tri(s, x1,y0,z1, x1,y1,z0, x1,y1,z1, 1,0,0, r*0.92,g*0.92,b*0.92,mat)
    _push_tri(s, x0,y0,z0, x0,y0,z1, x0,y1,z1, -1,0,0, r*0.92,g*0.92,b*0.92,mat)
    _push_tri(s, x0,y0,z0, x0,y1,z1, x0,y1,z0, -1,0,0, r*0.92,g*0.92,b*0.92,mat)


@always_inline
def _add_obj(
    s: Pointer[SceneAnythingWasmState, MutAnyOrigin],
    px: Float32, py: Float32, pz: Float32,
    sx: Float32, sy: Float32, sz: Float32,
    r: Float32, g: Float32, b: Float32,
    prov: Int32, mat: Float32,
):
    var i = Int(s[].n_objs)
    if i >= MAX_OBJS: return
    s[].o_px[i] = px; s[].o_py[i] = py; s[].o_pz[i] = pz
    s[].o_sx[i] = sx; s[].o_sy[i] = sy; s[].o_sz[i] = sz
    s[].o_r[i] = r; s[].o_g[i] = g; s[].o_b[i] = b
    s[].o_prov[i] = prov; s[].o_mat[i] = mat
    s[].n_objs = Int32(i + 1)


def _eval_cam_at(scene_id: Int32, frame: Int) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32]:
    """Smooth handheld phone-video walkthrough camera trajectory across frames 0..24."""
    var f = Float32(frame) / Float32(24.0)
    var ang = Float32(-0.85) + f * Float32(1.55)
    var rad = Float32(2.35) - Float32(0.35) * sin(f * Float32(3.14159265))
    var ex = sin(ang) * rad
    var ey = Float32(1.52) + sin(f * Float32(6.2831853)) * Float32(0.06)
    var ez = cos(ang) * rad + Float32(0.45)
    var tx = Float32(-0.15) + f * Float32(0.35)
    var ty = Float32(0.82)
    var tz = Float32(-0.55)
    return (ex, ey, ez, tx, ty, tz)


def _load_scene_objs(s: Pointer[SceneAnythingWasmState, MutAnyOrigin], id: Int32):
    s[].scene_id = id
    s[].n_objs = 0
    s[].selected_idx = 3  # Highlight hero Espresso Bar / Kitchen Island / Architect Desk!

    if id == 0:
        # 0: Sunlit Cafe Interior (4.80m x 2.85m x 3.60m)
        s[].room_w = 4.80; s[].room_h = 2.85; s[].room_d = 3.60
        _add_obj(s,  0.00, 0.03,  0.00, 4.80, 0.06, 3.60, 0.78, 0.74, 0.68, 1, 0.35)  # 0: 30cm Tile Floor (M)
        _add_obj(s,  0.00, 1.45, -1.76, 4.80, 2.85, 0.12, 0.90, 0.87, 0.81, 1, 0.10)  # 1: Back Plaster Wall (M)
        _add_obj(s, -2.34, 1.45,  0.00, 0.12, 2.85, 3.60, 0.85, 0.88, 0.91, 1, 0.40)  # 2: Sunlit Window Wall (M)
        _add_obj(s,  0.55, 0.49, -1.05, 2.15, 0.92, 0.76, 0.86, 0.84, 0.80, 1, 0.60)  # 3: Marble Espresso Bar 92cm (M)
        _add_obj(s, -0.95, 0.40,  0.35, 1.24, 0.75, 0.82, 0.64, 0.44, 0.28, 1, 0.35)  # 4: Oak Cafe Table 75cm (M)
        _add_obj(s, -1.52, 0.28,  0.35, 0.44, 0.50, 0.44, 0.24, 0.46, 0.42, 1, 0.25)  # 5: Dining Chair West (M)
        _add_obj(s, -0.38, 0.28,  0.35, 0.44, 0.50, 0.44, 0.24, 0.46, 0.42, 1, 0.25)  # 6: Dining Chair East (M)
        _add_obj(s,  0.95, 1.16, -1.05, 0.68, 0.44, 0.48, 0.82, 0.20, 0.22, 1, 0.90)  # 7: Espresso Machine (M)
        _add_obj(s, -0.95, 1.75, -1.66, 1.10, 0.78, 0.06, 0.20, 0.34, 0.56, 1, 0.30)  # 8: Framed Wall Art (M)
        _add_obj(s,  0.55, 2.24, -1.05, 0.34, 0.24, 0.34, 0.92, 0.74, 0.28, 0, 0.95)  # 9: Brass Pendant Lamp (E)
        _add_obj(s,  1.95, 0.95, -1.42, 0.74, 1.84, 0.42, 0.48, 0.34, 0.22, 0, 0.25)  # 10: Rear Pantry Shelf (E)
        _add_obj(s, -1.88, 0.48, -1.25, 0.42, 0.90, 0.42, 0.24, 0.54, 0.32, 0, 0.20)  # 11: Corner Potted Ficus (E)

    elif id == 1:
        # 1: Tiled Kitchen & Quartz Island (5.20m x 2.75m x 4.00m)
        s[].room_w = 5.20; s[].room_h = 2.75; s[].room_d = 4.00
        _add_obj(s,  0.00, 0.03,  0.00, 5.20, 0.06, 4.00, 0.82, 0.84, 0.86, 1, 0.45)  # 0: Porcelain Tile Floor (M)
        _add_obj(s,  0.00, 1.40, -1.94, 5.20, 2.75, 0.12, 0.92, 0.92, 0.90, 1, 0.10)  # 1: Backsplash Wall (M)
        _add_obj(s, -2.54, 1.40,  0.00, 0.12, 2.75, 4.00, 0.86, 0.90, 0.94, 1, 0.40)  # 2: Garden Window Wall (M)
        _add_obj(s,  0.10, 0.48,  0.15, 2.20, 0.90, 0.94, 0.90, 0.90, 0.88, 1, 0.65)  # 3: Quartz Kitchen Island 90cm (M)
        _add_obj(s, -0.35, 0.48, -1.55, 2.80, 0.90, 0.65, 0.30, 0.40, 0.48, 1, 0.45)  # 4: Rear Counter Run (M)
        _add_obj(s, -0.35, 2.02, -1.70, 2.60, 0.72, 0.36, 0.86, 0.84, 0.78, 1, 0.25)  # 5: Upper Wall Cabinets (M)
        _add_obj(s,  1.65, 1.04, -1.52, 0.88, 2.02, 0.74, 0.76, 0.80, 0.85, 1, 0.90)  # 6: Stainless Fridge (M)
        _add_obj(s, -0.45, 0.36,  0.96, 0.42, 0.66, 0.42, 0.66, 0.46, 0.28, 1, 0.30)  # 7: Bar Stool Left (M)
        _add_obj(s,  0.55, 0.36,  0.96, 0.42, 0.66, 0.42, 0.66, 0.46, 0.28, 1, 0.30)  # 8: Bar Stool Right (M)
        _add_obj(s,  0.10, 2.18,  0.15, 0.92, 0.34, 0.48, 0.78, 0.82, 0.86, 0, 0.92)  # 9: Range Hood Canopy (E)
        _add_obj(s, -0.50, 2.15,  0.15, 0.24, 0.22, 0.24, 0.94, 0.76, 0.30, 0, 0.95)  # 10: Island Pendant (E)
        _add_obj(s,  1.80, 0.46,  0.95, 0.56, 0.86, 0.46, 0.28, 0.56, 0.34, 0, 0.20)  # 11: Herb Planter Cart (E)

    else:
        # 2: Minimalist Studio Loft (6.00m x 3.20m x 4.40m)
        s[].room_w = 6.00; s[].room_h = 3.20; s[].room_d = 4.40
        _add_obj(s,  0.00, 0.03,  0.00, 6.00, 0.06, 4.40, 0.66, 0.68, 0.70, 1, 0.45)  # 0: Polished Concrete Floor (M)
        _add_obj(s,  0.00, 1.62, -2.14, 6.00, 3.20, 0.12, 0.88, 0.88, 0.86, 1, 0.10)  # 1: Gallery Wall (M)
        _add_obj(s, -2.94, 1.62,  0.00, 0.12, 3.20, 4.40, 0.80, 0.86, 0.92, 1, 0.55)  # 2: Steel Loft Window Wall (M)
        _add_obj(s, -1.25, 0.41, -0.95, 1.80, 0.76, 0.86, 0.72, 0.54, 0.36, 1, 0.35)  # 3: Architect Desk 76cm (M)
        _add_obj(s,  1.05, 0.38,  0.45, 2.10, 0.70, 0.92, 0.26, 0.34, 0.46, 1, 0.20)  # 4: Studio Lounge Sofa (M)
        _add_obj(s,  1.05, 0.24, -0.58, 1.15, 0.42, 0.64, 0.84, 0.82, 0.78, 1, 0.50)  # 5: Travertine Coffee Table (M)
        _add_obj(s,  1.85, 1.18, -1.85, 1.50, 2.30, 0.42, 0.42, 0.32, 0.24, 1, 0.30)  # 6: Tall Library Shelving (M)
        _add_obj(s, -1.25, 1.78, -2.04, 1.65, 1.05, 0.08, 0.18, 0.48, 0.58, 1, 0.25)  # 7: Acoustic Felt Panel (M)
        _add_obj(s,  1.05, 0.07, -0.05, 2.50, 0.02, 2.10, 0.78, 0.72, 0.64, 1, 0.10)  # 8: Woven Wool Area Rug (M)
        _add_obj(s, -1.25, 1.02, -1.15, 0.82, 0.46, 0.08, 0.14, 0.18, 0.24, 0, 0.92)  # 9: Ultrawide Display (E)
        _add_obj(s,  2.32, 0.92,  0.55, 0.28, 1.78, 0.28, 0.92, 0.74, 0.28, 0, 0.95)  # 10: Brass Arc Floor Lamp (E)
        _add_obj(s,  0.00, 2.95, -0.40, 2.60, 0.10, 0.18, 0.24, 0.26, 0.30, 0, 0.85)  # 11: Ceiling Track Rail (E)


def _rebuild_scene(s: Pointer[SceneAnythingWasmState, MutAnyOrigin]):
    s[].gpu_vcount = 0
    s[].gline_count = 0
    var n = Int(s[].n_objs)
    var meas: Int32 = 0
    var est: Int32 = 0

    for i in range(n):
        var prov = s[].o_prov[i]
        if prov != 0: meas += 1
        else: est += 1

        var r = s[].o_r[i]; var g = s[].o_g[i]; var b = s[].o_b[i]; var mat = s[].o_mat[i]
        if s[].viz_mode == 1:
            # Provenance Audit Mode: Crisp Emerald = MEASURED, Warm Amber = ESTIMATED!
            if prov != 0:
                r = 0.14; g = 0.78; b = 0.54; mat = 0.25
                if i == 0: r = 0.08; g = 0.38; b = 0.28  # darker floor contrast
                elif i == 1 or i == 2: r = 0.12; g = 0.56; b = 0.40
            else:
                r = 0.96; g = 0.64; b = 0.14; mat = 0.30
        elif s[].viz_mode == 2:
            # Architectural Clay Metric Mode
            r = 0.82 if prov != 0 else 0.72
            g = 0.84 if prov != 0 else 0.70
            b = 0.88 if prov != 0 else 0.68
            mat = 0.15

        _emit_box(
            s,
            s[].o_px[i], s[].o_py[i], s[].o_pz[i],
            s[].o_sx[i] * Float32(0.5), s[].o_sy[i] * Float32(0.5), s[].o_sz[i] * Float32(0.5),
            r, g, b, mat,
        )

    s[].measured_cnt = meas
    s[].estimated_cnt = est

    # 1. Gold Selection Wireframe around currently selected editable object!
    var sel = Int(s[].selected_idx)
    if sel >= 0 and sel < n:
        _add_wire_box(
            s,
            s[].o_px[sel], s[].o_py[sel], s[].o_pz[sel],
            s[].o_sx[sel] * Float32(0.5) + Float32(0.025),
            s[].o_sy[sel] * Float32(0.5) + Float32(0.025),
            s[].o_sz[sel] * Float32(0.5) + Float32(0.025),
            0.98, 0.78, 0.24,
        )

    # 2. Room Metric Dimension Tape Guides (Width, Depth, Ceiling Height in Gold!)
    var hw = s[].room_w * Float32(0.5); var hd = s[].room_d * Float32(0.5); var rh = s[].room_h
    _add_line(s, -hw, 0.09, hd + 0.18, hw, 0.09, hd + 0.18, 0.98, 0.78, 0.24)
    _add_line(s, hw + 0.18, 0.09, -hd, hw + 0.18, 0.09, hd, 0.98, 0.78, 0.24)
    _add_line(s, hw + 0.18, 0.06, -hd, hw + 0.18, rh, -hd, 0.98, 0.78, 0.24)

    # 3. Solved 24-Frame Phone-Video Camera Trajectory Ribbon + Active Frustum (Glowing Cyan!)
    for f in range(24):
        var p0 = _eval_cam_at(s[].scene_id, f)
        var p1 = _eval_cam_at(s[].scene_id, f + 1)
        _add_line(s, p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], 0.22, 0.86, 1.0)

    var cp = _eval_cam_at(s[].scene_id, Int(s[].cam_frame))
    s[].cam_pose[0] = cp[0]; s[].cam_pose[1] = cp[1]; s[].cam_pose[2] = cp[2]
    s[].cam_pose[3] = cp[3]; s[].cam_pose[4] = cp[4]; s[].cam_pose[5] = cp[5]

    # Active solved camera frustum pyramid + sightline
    var fx = cp[3] - cp[0]; var fy = cp[4] - cp[1]; var fz = cp[5] - cp[2]
    var fl = max(sqrt(fx * fx + fy * fy + fz * fz), Float32(1e-5))
    fx /= fl; fy /= fl; fz /= fl
    var rx = -fz; var rz = fx
    var rl = max(sqrt(rx * rx + rz * rz), Float32(1e-5))
    rx /= rl; rz /= rl
    var flen = Float32(0.45); var fhw = Float32(0.22); var fhh = Float32(0.14)
    var cx = cp[0] + fx * flen; var cy = cp[1] + fy * flen; var cz = cp[2] + fz * flen
    var c0x = cx - rx * fhw; var c0y = cy + fhh; var c0z = cz - rz * fhw
    var c1x = cx + rx * fhw; var c1y = cy + fhh; var c1z = cz + rz * fhw
    var c2x = cx + rx * fhw; var c2y = cy - fhh; var c2z = cz + rz * fhw
    var c3x = cx - rx * fhw; var c3y = cy - fhh; var c3z = cz - rz * fhw
    _add_line(s, cp[0], cp[1], cp[2], c0x, c0y, c0z, 0.30, 0.94, 1.0)
    _add_line(s, cp[0], cp[1], cp[2], c1x, c1y, c1z, 0.30, 0.94, 1.0)
    _add_line(s, cp[0], cp[1], cp[2], c2x, c2y, c2z, 0.30, 0.94, 1.0)
    _add_line(s, cp[0], cp[1], cp[2], c3x, c3y, c3z, 0.30, 0.94, 1.0)
    _add_line(s, c0x, c0y, c0z, c1x, c1y, c1z, 0.30, 0.94, 1.0)
    _add_line(s, c1x, c1y, c1z, c2x, c2y, c2z, 0.30, 0.94, 1.0)
    _add_line(s, c2x, c2y, c2z, c3x, c3y, c3z, 0.30, 0.94, 1.0)
    _add_line(s, c3x, c3y, c3z, c0x, c0y, c0z, 0.30, 0.94, 1.0)


# ============================================================================
# Public C-ABI Exports
# ============================================================================

@export("sa_state_size")
def sa_state_size() abi("C") -> Int32: return Int32(size_of[SceneAnythingWasmState]())

@export("sa_init")
def sa_init(ptr: Int) abi("C"):
    var s = _st(ptr)
    s[].viz_mode = 0
    s[].cam_frame = 8
    _load_scene_objs(s, 0)
    _rebuild_scene(s)

@export("sa_load_scene")
def sa_load_scene(ptr: Int, id: Int32) abi("C"):
    var s = _st(ptr)
    _load_scene_objs(s, max(Int32(0), min(Int32(2), id)))
    _rebuild_scene(s)

@export("sa_set_view")
def sa_set_view(ptr: Int, viz_mode: Int32, selected_idx: Int32, cam_frame: Int32) abi("C"):
    var s = _st(ptr)
    s[].viz_mode = max(Int32(0), min(Int32(2), viz_mode))
    s[].selected_idx = max(Int32(0), min(s[].n_objs - 1, selected_idx))
    s[].cam_frame = max(Int32(0), min(Int32(24), cam_frame))
    _rebuild_scene(s)

@export("sa_edit_obj")
def sa_edit_obj(ptr: Int, idx: Int32, px: Float32, pz: Float32, scale_mult: Float32) abi("C"):
    var s = _st(ptr)
    var i = Int(idx)
    if i < 0 or i >= Int(s[].n_objs): return
    s[].o_px[i] = max(-Float32(3.0), min(Float32(3.0), px))
    s[].o_pz[i] = max(-Float32(2.5), min(Float32(2.5), pz))
    var sc = max(Float32(0.5), min(Float32(1.8), scale_mult))
    s[].o_sx[i] *= sc; s[].o_sz[i] *= sc
    _rebuild_scene(s)

@export("sa_gpu_verts_ptr")
def sa_gpu_verts_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_verts[0]))

@export("sa_gpu_vcount")
def sa_gpu_vcount(ptr: Int) abi("C") -> Int32: return _st(ptr)[].gpu_vcount

@export("sa_glines_ptr")
def sa_glines_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_glines[0]))

@export("sa_gline_count")
def sa_gline_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].gline_count

@export("sa_cam_pose_ptr")
def sa_cam_pose_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].cam_pose[0]))

@export("sa_get_n_objs")
def sa_get_n_objs(ptr: Int) abi("C") -> Int32: return _st(ptr)[].n_objs

@export("sa_get_measured_cnt")
def sa_get_measured_cnt(ptr: Int) abi("C") -> Int32: return _st(ptr)[].measured_cnt

@export("sa_get_estimated_cnt")
def sa_get_estimated_cnt(ptr: Int) abi("C") -> Int32: return _st(ptr)[].estimated_cnt

@export("sa_get_obj_px")
def sa_get_obj_px(ptr: Int, i: Int32) abi("C") -> Float32: return _st(ptr)[].o_px[Int(i)]

@export("sa_get_obj_pz")
def sa_get_obj_pz(ptr: Int, i: Int32) abi("C") -> Float32: return _st(ptr)[].o_pz[Int(i)]

@export("sa_get_obj_sx")
def sa_get_obj_sx(ptr: Int, i: Int32) abi("C") -> Float32: return _st(ptr)[].o_sx[Int(i)]

@export("sa_get_obj_sy")
def sa_get_obj_sy(ptr: Int, i: Int32) abi("C") -> Float32: return _st(ptr)[].o_sy[Int(i)]

@export("sa_get_obj_sz")
def sa_get_obj_sz(ptr: Int, i: Int32) abi("C") -> Float32: return _st(ptr)[].o_sz[Int(i)]

@export("sa_get_obj_prov")
def sa_get_obj_prov(ptr: Int, i: Int32) abi("C") -> Int32: return _st(ptr)[].o_prov[Int(i)]
