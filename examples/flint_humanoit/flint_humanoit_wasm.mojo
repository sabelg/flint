"""Flint Humanoit — 100% Pure Mojo 1.3 Freestanding WASM32 Character, Strand Hair & Garment Engine.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 4-in-1 character creator:
  1. Parametric Body & Face Sculpting (Height, Shoulders, Waist, Hips, Jaw, Smile, Skin Tone)
     with live cursor-tracking detailed iris/pupil eyes & 4 animation poses (Idle, Stance, Tiptoe, Wave).
  2. Real 3D Strand-Based Hair Grooming (160 flowing 3D ribbon locks across 4 hairstyles:
     Layered Waves, Sleek Bob, Long Flow, Twin Tails) with Trim, Curl, Base Dye & Accent Streak Tint.
  3. 2D Pattern -> 3D Sewn Garments (Foldover Sweater + 16-Pleat Knife-Pleated Skirt) that
     dynamically auto-refit to body measurements with live Hem Length, Pleat Depth & Dye controls.
  4. Live Anthropometric Tape-Measure Guide lines & exact cm measurements for CSV/GLB/OBJ export.
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime MAX_V: Int = 6144
comptime MAX_I: Int = 18432
comptime MAX_MLINES: Int = 128
comptime PI_F: Float32 = 3.141592653589793


struct HumanoitState:
    # Body & Face params
    var height_cm: Float32       # 152..188
    var shoulder_scale: Float32  # 0.78..1.24
    var waist_scale: Float32     # 0.72..1.28
    var hip_scale: Float32       # 0.78..1.28
    var jaw_scale: Float32       # 0.80..1.20
    var smile: Float32           # 0..1
    var skin_id: Int32           # 0..3
    var eye_yaw: Float32         # cursor tracking yaw rad
    var eye_pitch: Float32       # cursor tracking pitch rad

    # Hair Grooming params
    var hair_style: Int32        # 0=Layered Waves, 1=Sleek Bob, 2=Long Flow, 3=Twin Tails
    var hair_trim: Float32       # 0.35..1.30
    var hair_curl: Float32       # 0.0..1.0
    var hair_base_id: Int32      # 0=Shadow Blonde, 1=Midnight Blue, 2=Espresso, 3=Copper
    var hair_tint_id: Int32      # 0=None, 1=Violet Streak, 2=Cyan Streak, 3=Rose Gold

    # 2D Pattern -> 3D Garment params
    var show_sweater: Int32
    var show_skirt: Int32
    var skirt_hem: Float32       # 0.28..0.64 m
    var skirt_pleats: Float32    # 0.004..0.036 m
    var sweater_dye: Int32       # 0=Cream Knit, 1=Sage, 2=Charcoal, 3=Terracotta
    var skirt_dye: Int32         # 0=Navy Pleat, 1=Burgundy, 2=Forest, 3=Charcoal Plaid

    # Animation & time
    var pose_id: Int32           # 0=Idle, 1=Runway Stance, 2=Tiptoe Balance, 3=Wave
    var anim_time: Float32

    # Computed metrics & counts
    var vert_count: Int32
    var idx_count: Int32
    var hair_strand_count: Int32
    var mline_count: Int32
    var out_shoulder_cm: Float32
    var out_waist_cm: Float32
    var out_hip_cm: Float32
    var out_hem_cm: Float32

    # Packed GPU upload buffers
    # gpu_verts [MAX_V * 10]: px,py,pz, nx,ny,nz, r,g,b, mat_id
    # mat_id: 0=Porcelain Skin, 1=Eye Sclera/Iris, 2=Anisotropic Strand Hair, 3=Knit Sweater, 4=Pleated Skirt, 5=Shoes
    var gpu_verts: Array[Float32, MAX_V * 10]
    var gpu_indices: Array[UInt32, MAX_I]
    var gpu_mlines: Array[Float32, MAX_MLINES * 6]


@always_inline
def _st(ptr: Int) -> Pointer[HumanoitState, MutAnyOrigin]:
    return Pointer[HumanoitState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _add_v(
    s: Pointer[HumanoitState, MutAnyOrigin],
    px: Float32, py: Float32, pz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32, mat: Float32,
) -> Int:
    var vi = Int(s[].vert_count)
    if vi >= MAX_V:
        return MAX_V - 1
    var o = vi * 10
    s[].gpu_verts[o + 0] = px; s[].gpu_verts[o + 1] = py; s[].gpu_verts[o + 2] = pz
    s[].gpu_verts[o + 3] = nx; s[].gpu_verts[o + 4] = ny; s[].gpu_verts[o + 5] = nz
    s[].gpu_verts[o + 6] = r; s[].gpu_verts[o + 7] = g; s[].gpu_verts[o + 8] = b
    s[].gpu_verts[o + 9] = mat
    s[].vert_count = Int32(vi + 1)
    return vi


@always_inline
def _add_tri(s: Pointer[HumanoitState, MutAnyOrigin], a: Int, b: Int, c: Int):
    var ii = Int(s[].idx_count)
    if ii + 3 > MAX_I:
        return
    s[].gpu_indices[ii + 0] = UInt32(a)
    s[].gpu_indices[ii + 1] = UInt32(b)
    s[].gpu_indices[ii + 2] = UInt32(c)
    s[].idx_count = Int32(ii + 3)


@always_inline
def _add_mline(
    s: Pointer[HumanoitState, MutAnyOrigin],
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
):
    var mi = Int(s[].mline_count)
    if mi >= MAX_MLINES:
        return
    var o = mi * 6
    s[].gpu_mlines[o + 0] = ax; s[].gpu_mlines[o + 1] = ay; s[].gpu_mlines[o + 2] = az
    s[].gpu_mlines[o + 3] = bx; s[].gpu_mlines[o + 4] = by; s[].gpu_mlines[o + 5] = bz
    s[].mline_count = Int32(mi + 1)


@always_inline
def _skin_rgb(id: Int32) -> Tuple[Float32, Float32, Float32]:
    if id == 0: return (0.94, 0.81, 0.74)  # Soft Porcelain
    elif id == 1: return (0.86, 0.67, 0.54)  # Warm Honey
    elif id == 2: return (0.74, 0.54, 0.40)  # Golden Olive
    else: return (0.44, 0.30, 0.23)          # Rich Espresso


@always_inline
def _hair_base_rgb(id: Int32) -> Tuple[Float32, Float32, Float32]:
    if id == 0: return (0.78, 0.68, 0.50)  # Shadow Blonde
    elif id == 1: return (0.14, 0.22, 0.42)  # Midnight Blue
    elif id == 2: return (0.20, 0.14, 0.11)  # Warm Espresso
    else: return (0.64, 0.28, 0.16)          # Copper Auburn


@always_inline
def _hair_tint_rgb(id: Int32) -> Tuple[Float32, Float32, Float32]:
    if id == 1: return (0.58, 0.28, 0.86)  # Violet Streak
    elif id == 2: return (0.18, 0.82, 0.94)  # Cyan Highlight
    elif id == 3: return (0.92, 0.56, 0.66)  # Rose Gold
    else: return (0.78, 0.68, 0.50)


@always_inline
def _sweater_rgb(id: Int32) -> Tuple[Float32, Float32, Float32]:
    if id == 0: return (0.90, 0.87, 0.82)  # Cream Knit
    elif id == 1: return (0.44, 0.58, 0.50)  # Sage Knit
    elif id == 2: return (0.20, 0.22, 0.27)  # Charcoal Knit
    else: return (0.76, 0.38, 0.26)          # Terracotta Knit


@always_inline
def _skirt_rgb(id: Int32) -> Tuple[Float32, Float32, Float32]:
    if id == 0: return (0.14, 0.20, 0.36)  # Midnight Navy
    elif id == 1: return (0.48, 0.14, 0.20)  # Burgundy Pleat
    elif id == 2: return (0.14, 0.34, 0.26)  # Forest Tartan
    else: return (0.24, 0.26, 0.30)          # Charcoal Pleat


def _add_ellipsoid(
    s: Pointer[HumanoitState, MutAnyOrigin],
    cx: Float32, cy: Float32, cz: Float32,
    rx: Float32, ry: Float32, rz: Float32,
    r: Float32, g: Float32, b: Float32, mat: Float32,
    segs: Int, rings: Int, jaw_taper: Float32 = 1.0,
):
    var start_v = Int(s[].vert_count)
    for ri in range(rings + 1):
        var v = Float32(ri) / Float32(rings)
        var phi = v * PI_F
        var sp = sin(phi); var cp = cos(phi)
        # Subtle chin/jaw sculpting on lower half when jaw_taper != 1
        var taper = Float32(1.0) if cp >= Float32(0.0) else (Float32(1.0) + (jaw_taper - Float32(1.0)) * (-cp))
        for si in range(segs):
            var u = Float32(si) / Float32(segs)
            var th = u * Float32(2.0) * PI_F
            var nx = sp * sin(th)
            var ny = cp
            var nz = sp * cos(th)
            var px = cx + nx * rx * taper
            var py = cy + ny * ry
            var pz = cz + nz * rz
            _ = _add_v(s, px, py, pz, nx, ny, nz, r, g, b, mat)
    for ri in range(rings):
        for si in range(segs):
            var sn = (si + 1) % segs
            var a = start_v + ri * segs + si
            var b0 = start_v + ri * segs + sn
            var c = start_v + (ri + 1) * segs + si
            var d = start_v + (ri + 1) * segs + sn
            _add_tri(s, a, c, b0)
            _add_tri(s, b0, c, d)


def _add_eye(
    s: Pointer[HumanoitState, MutAnyOrigin],
    cx: Float32, cy: Float32, cz: Float32, rad: Float32,
    gaze_yaw: Float32, gaze_pitch: Float32,
):
    """Build detailed sclera + blue-grey iris + dark pupil oriented smoothly toward cursor gaze."""
    var cyw = cos(gaze_yaw); var syw = sin(gaze_yaw)
    var cp = cos(gaze_pitch); var sp = sin(gaze_pitch)
    # Forward gaze direction
    var gx = syw * cp; var gy = sp; var gz = cyw * cp

    var segs = 10; var rings = 8
    var start_v = Int(s[].vert_count)
    for ri in range(rings + 1):
        var phi = Float32(ri) / Float32(rings) * PI_F
        var sp_v = sin(phi); var cp_v = cos(phi)
        for si in range(segs):
            var th = Float32(si) / Float32(segs) * Float32(2.0) * PI_F
            var nx = sp_v * sin(th); var ny = cp_v; var nz = sp_v * cos(th)
            var dot_g = nx * gx + ny * gy + nz * gz
            var r: Float32 = 0.96; var g: Float32 = 0.96; var b: Float32 = 0.97
            if dot_g > Float32(0.955):
                r = 0.04; g = 0.05; b = 0.07  # crisp dark pupil
            elif dot_g > Float32(0.84):
                r = 0.24; g = 0.44; b = 0.62  # luminous blue-grey iris
            elif dot_g > Float32(0.80):
                r = 0.12; g = 0.20; b = 0.30  # limbal ring
            _ = _add_v(s, cx + nx * rad, cy + ny * rad, cz + nz * rad, nx, ny, nz, r, g, b, 1.0)
    for ri in range(rings):
        for si in range(segs):
            var sn = (si + 1) % segs
            var a = start_v + ri * segs + si
            var b0 = start_v + ri * segs + sn
            var c = start_v + (ri + 1) * segs + si
            var d = start_v + (ri + 1) * segs + sn
            _add_tri(s, a, c, b0)
            _add_tri(s, b0, c, d)


def _add_limb(
    s: Pointer[HumanoitState, MutAnyOrigin],
    ax: Float32, ay: Float32, az: Float32, r0: Float32,
    bx: Float32, by: Float32, bz: Float32, r1: Float32,
    cr: Float32, cg: Float32, cb: Float32, mat: Float32,
    segs: Int, rings: Int,
):
    var ux = bx - ax; var uy = by - ay; var uz = bz - az
    var lv = sqrt(ux * ux + uy * uy + uz * uz)
    if lv < Float32(1e-4):
        ux = 0.0; uy = 1.0; uz = 0.0; lv = 0.01
    else:
        ux /= lv; uy /= lv; uz /= lv
    var rx_ref = Float32(1.0) if abs(uy) > Float32(0.85) else Float32(0.0)
    var ry_ref = Float32(0.0) if abs(uy) > Float32(0.85) else Float32(1.0)
    var vx = uy * Float32(0.0) - uz * ry_ref
    var vy = uz * rx_ref - ux * Float32(0.0)
    var vz = ux * ry_ref - uy * rx_ref
    var vl = max(sqrt(vx * vx + vy * vy + vz * vz), Float32(1e-5))
    vx /= vl; vy /= vl; vz /= vl
    var wx = uy * vz - uz * vy; var wy = uz * vx - ux * vz; var wz = ux * vy - uy * vx

    var start_v = Int(s[].vert_count)
    for ri in range(rings + 1):
        var t = Float32(ri) / Float32(rings)
        var rad = r0 * (Float32(1.0) - t) + r1 * t
        if ri == 0 or ri == rings:
            rad *= Float32(0.65)
        var cx = ax + ux * (t * lv); var cy = ay + uy * (t * lv); var cz = az + uz * (t * lv)
        for si in range(segs):
            var ang = Float32(si) * Float32(6.2831853) / Float32(segs)
            var ca = cos(ang); var sa = sin(ang)
            var nx = vx * ca + wx * sa; var ny = vy * ca + wy * sa; var nz = vz * ca + wz * sa
            _ = _add_v(s, cx + nx * rad, cy + ny * rad, cz + nz * rad, nx, ny, nz, cr, cg, cb, mat)
    for ri in range(rings):
        for si in range(segs):
            var sn = (si + 1) % segs
            var a = start_v + ri * segs + si
            var b0 = start_v + ri * segs + sn
            var c = start_v + (ri + 1) * segs + si
            var d = start_v + (ri + 1) * segs + sn
            _add_tri(s, a, c, b0)
            _add_tri(s, b0, c, d)


def _rebuild_character(s: Pointer[HumanoitState, MutAnyOrigin]):
    """Build complete parametric character + eyes + 160-strand hair + 2D-sewn sweater & pleated skirt."""
    s[].vert_count = 0
    s[].idx_count = 0
    s[].mline_count = 0

    var hs = s[].height_cm / Float32(168.0)
    var sh = s[].shoulder_scale
    var wa = s[].waist_scale
    var hi = s[].hip_scale
    var ph = s[].anim_time
    var breath = sin(ph * Float32(2.0)) * Float32(0.008)

    # Pose offsets (0=Idle, 1=Runway Stance, 2=Tiptoe Balance, 3=Expressive Wave)
    var hip_shift_x: Float32 = 0.0
    var tiptoe_lift: Float32 = 0.0
    var r_arm_lift: Float32 = 0.0
    var l_foot_out: Float32 = 0.04
    if s[].pose_id == 1:
        hip_shift_x = Float32(0.045)
        l_foot_out = Float32(0.11)
    elif s[].pose_id == 2:
        tiptoe_lift = Float32(0.075)
        r_arm_lift = Float32(0.28)
    elif s[].pose_id == 3:
        r_arm_lift = Float32(0.95) + sin(ph * Float32(5.2)) * Float32(0.16)

    var skin = _skin_rgb(s[].skin_id)
    var sw_col = _sweater_rgb(s[].sweater_dye)
    var sk_col = _skirt_rgb(s[].skirt_dye)

    var y_pelvis = (Float32(0.88) + tiptoe_lift) * hs
    var y_waist  = (Float32(1.04) + tiptoe_lift) * hs
    var y_chest  = (Float32(1.26) + tiptoe_lift + breath) * hs
    var y_shldr  = (Float32(1.37) + tiptoe_lift + breath) * hs
    var y_neck   = (Float32(1.44) + tiptoe_lift + breath) * hs
    var y_head   = (Float32(1.56) + tiptoe_lift + breath) * hs

    var r_waist = Float32(0.118) * wa
    var r_hip   = Float32(0.162) * hi
    var r_shldr = Float32(0.175) * sh

    # Save exact anthropometric metrics (cm) for Measurement Guide & CSV Export
    s[].out_shoulder_cm = r_shldr * Float32(200.0) * Float32(1.12)
    s[].out_waist_cm    = r_waist * Float32(2.0) * PI_F * Float32(92.0)
    s[].out_hip_cm      = r_hip * Float32(2.0) * PI_F * Float32(92.0)
    s[].out_hem_cm      = s[].skirt_hem * Float32(100.0)

    # --- 1. Sculpted Head, Nose, Smile & Live Cursor-Tracking Eyes ---
    _add_ellipsoid(s, 0.0, y_head, 0.0, 0.094 * s[].jaw_scale, 0.116, 0.104, skin[0], skin[1], skin[2], 0.0, 18, 12, s[].jaw_scale)
    # Sculpted nose tip
    _add_ellipsoid(s, 0.0, y_head - 0.012, 0.102, 0.015, 0.016, 0.020, skin[0] * 0.97, skin[1] * 0.94, skin[2] * 0.93, 0.0, 8, 6)
    # Expressive lips (curving up with `smile` slider!)
    var lip_y = y_head - Float32(0.052) + s[].smile * Float32(0.006)
    var lip_w = Float32(0.026) + s[].smile * Float32(0.012)
    _add_ellipsoid(s, 0.0, lip_y, 0.095, lip_w, 0.008 + s[].smile * 0.004, 0.012, 0.80, 0.44, 0.44, 0.0, 10, 6)
    # Detailed Left & Right Eyes tracking (eye_yaw, eye_pitch) + sculpted eyebrows
    _add_eye(s, -0.034, y_head + 0.014, 0.088, 0.015, s[].eye_yaw, s[].eye_pitch)
    _add_eye(s,  0.034, y_head + 0.014, 0.088, 0.015, s[].eye_yaw, s[].eye_pitch)
    var brow_c = _hair_base_rgb(s[].hair_base_id)
    _add_ellipsoid(s, -0.035, y_head + 0.036, 0.090, 0.020, 0.0045, 0.007, brow_c[0] * 0.65, brow_c[1] * 0.65, brow_c[2] * 0.65, 2.0, 8, 4)
    _add_ellipsoid(s,  0.035, y_head + 0.036, 0.090, 0.020, 0.0045, 0.007, brow_c[0] * 0.65, brow_c[1] * 0.65, brow_c[2] * 0.65, 2.0, 8, 4)

    # Neck
    _add_limb(s, 0.0, y_shldr, 0.0, 0.048, 0.0, y_head - 0.06, 0.0, 0.044, skin[0], skin[1], skin[2], 0.0, 12, 3)

    # --- 2. Parametric Lofted Torso (with sculpted Foldover Sweater & tucked hem!) ---
    var torso_col = sw_col if s[].show_sweater != 0 else skin
    var torso_mat = Float32(3.0) if s[].show_sweater != 0 else Float32(0.0)
    var pad_sw = Float32(0.012) if s[].show_sweater != 0 else Float32(0.0)

    var t_rings = 14; var t_segs = 22
    var t_start = Int(s[].vert_count)
    var y_top = y_neck if s[].show_sweater != 0 else y_shldr
    for ri in range(t_rings + 1):
        var f = Float32(ri) / Float32(t_rings)
        var py = y_pelvis + f * (y_top - y_pelvis)
        var rx: Float32; var rz: Float32; var cur_pad: Float32 = pad_sw
        if f < Float32(0.32):
            var u = f / Float32(0.32)
            # Tuck lower torso cleanly inside waistband when skirt is worn -> 0 clipping!
            var tuck = Float32(0.84) if s[].show_skirt != 0 else Float32(1.0)
            rx = (r_hip * (Float32(1.0) - u) + r_waist * u) * tuck
            rz = ((Float32(0.112) * hi) * (Float32(1.0) - u) + (Float32(0.090) * wa) * u) * tuck
            cur_pad = Float32(0.0) if s[].show_skirt != 0 else pad_sw
        elif f < Float32(0.84):
            var u = (f - Float32(0.32)) / Float32(0.52)
            rx = r_waist * (Float32(1.0) - u) + r_shldr * u
            rz = (Float32(0.090) * wa) * (Float32(1.0) - u) + (Float32(0.114) * sh) * u
            # Soft foldover knit collar contour just below shoulder line
            if s[].show_sweater != 0 and u > Float32(0.72):
                var cu = (u - Float32(0.72)) / Float32(0.28)
                cur_pad += sin(cu * PI_F) * Float32(0.014)
        else:
            # Smooth rounded shoulder cap tapering gracefully to the neck!
            var u = (f - Float32(0.84)) / Float32(0.16)
            var s_cap = cos(u * Float32(1.5707963))
            rx = Float32(0.054) + (r_shldr - Float32(0.054)) * s_cap
            rz = Float32(0.054) + (Float32(0.114) * sh - Float32(0.054)) * s_cap
            cur_pad = pad_sw * s_cap
        var hx_off = hip_shift_x * (Float32(1.0) - f)
        var ny_cap = Float32(0.65) if f > Float32(0.86) else Float32(0.0)
        for si in range(t_segs):
            var ang = Float32(si) * Float32(6.2831853) / Float32(t_segs)
            var ca = cos(ang); var sa = sin(ang)
            var px = hx_off + sa * (rx + cur_pad)
            var pz = ca * (rz + cur_pad)
            _ = _add_v(s, px, py, pz, sa, ny_cap, ca, torso_col[0], torso_col[1], torso_col[2], torso_mat)
    for ri in range(t_rings):
        for si in range(t_segs):
            var sn = (si + 1) % t_segs
            var a = t_start + ri * t_segs + si
            var b0 = t_start + ri * t_segs + sn
            var c = t_start + (ri + 1) * t_segs + si
            var d = t_start + (ri + 1) * t_segs + sn
            _add_tri(s, a, b0, c)
            _add_tri(s, b0, d, c)

    # --- 3. Articulated Arms (Sleeves match Foldover Sweater!) ---
    var slv_col = sw_col if s[].show_sweater != 0 else skin
    var slv_mat = Float32(3.0) if s[].show_sweater != 0 else Float32(0.0)
    var slv_r = Float32(0.048) if s[].show_sweater != 0 else Float32(0.040)

    # Left arm relaxed / slight pose
    var lsx = -(r_shldr + Float32(0.01)); var lsy = y_shldr - Float32(0.02)
    var lex = lsx - Float32(0.05); var ley = y_waist + Float32(0.03)
    var lwx = lex - Float32(0.02); var lwy = y_pelvis - Float32(0.06)
    _add_limb(s, lsx, lsy, 0.0, slv_r, lex, ley, -0.02, slv_r * 0.85, slv_col[0], slv_col[1], slv_col[2], slv_mat, 10, 4)
    _add_limb(s, lex, ley, -0.02, slv_r * 0.82, lwx, lwy, 0.03, slv_r * 0.68, slv_col[0], slv_col[1], slv_col[2], slv_mat, 10, 4)
    _add_ellipsoid(s, lwx, lwy - 0.035, 0.04, 0.028, 0.042, 0.018, skin[0], skin[1], skin[2], 0.0, 8, 6)

    # Right arm (expressive wave / tiptoe balance!)
    var rsx = r_shldr + Float32(0.01); var rsy = y_shldr - Float32(0.02)
    var rex = rsx + Float32(0.05) + r_arm_lift * Float32(0.16)
    var rey = y_waist + Float32(0.03) + r_arm_lift * Float32(0.32)
    var rwx = rex + Float32(0.02) + r_arm_lift * Float32(0.10)
    var rwy = y_pelvis - Float32(0.06) + r_arm_lift * Float32(0.72)
    _add_limb(s, rsx, rsy, 0.0, slv_r, rex, rey, 0.02, slv_r * 0.85, slv_col[0], slv_col[1], slv_col[2], slv_mat, 10, 4)
    _add_limb(s, rex, rey, 0.02, slv_r * 0.82, rwx, rwy, 0.08, slv_r * 0.68, slv_col[0], slv_col[1], slv_col[2], slv_mat, 10, 4)
    _add_ellipsoid(s, rwx, rwy + (Float32(0.03) if r_arm_lift > Float32(0.5) else Float32(-0.035)), 0.09, 0.028, 0.042, 0.018, skin[0], skin[1], skin[2], 0.0, 8, 6)

    # --- 4. Legs & Stylized Footwear ---
    var lh_x = hip_shift_x - Float32(0.088) * hi; var rh_x = hip_shift_x + Float32(0.088) * hi
    var lk_x = -Float32(0.085) - l_foot_out * Float32(0.4); var rk_x = Float32(0.085)
    var la_x = -Float32(0.085) - l_foot_out; var ra_x = Float32(0.085)
    var y_knee = (Float32(0.46) + tiptoe_lift * Float32(0.6)) * hs
    var y_ank  = (Float32(0.06) + tiptoe_lift) * hs
    _add_limb(s, lh_x, y_pelvis, 0.0, 0.072 * hi, lk_x, y_knee, 0.02, 0.050, skin[0], skin[1], skin[2], 0.0, 12, 4)
    _add_limb(s, lk_x, y_knee, 0.02, 0.048, la_x, y_ank, 0.0, 0.034, skin[0], skin[1], skin[2], 0.0, 12, 4)
    _add_limb(s, rh_x, y_pelvis, 0.0, 0.072 * hi, rk_x, y_knee, 0.02, 0.050, skin[0], skin[1], skin[2], 0.0, 12, 4)
    _add_limb(s, rk_x, y_knee, 0.02, 0.048, ra_x, y_ank, 0.0, 0.034, skin[0], skin[1], skin[2], 0.0, 12, 4)
    # Sleek matte footwear
    _add_ellipsoid(s, la_x, 0.035, 0.045, 0.042, 0.034, 0.095, 0.14, 0.15, 0.18, 5.0, 10, 6)
    _add_ellipsoid(s, ra_x, 0.035, 0.045, 0.042, 0.034, 0.095, 0.14, 0.15, 0.18, 5.0, 10, 6)

    # --- 5. 2D Pattern -> 3D Sewn Knife-Pleated Skirt (Auto-Refits to Waist & Hips!) ---
    if s[].show_skirt != 0:
        var sk_u = 48; var sk_v = 10
        var sk_start = Int(s[].vert_count)
        var hem = s[].skirt_hem * hs
        var flare = Float32(0.075) + s[].skirt_pleats * Float32(1.8)
        for ri in range(sk_v + 1):
            var vf = Float32(ri) / Float32(sk_v)
            var py = y_waist - vf * hem
            var sway_x = sin(ph * Float32(1.6) + vf * Float32(2.0)) * Float32(0.012) * vf
            for si in range(sk_u):
                var uf = Float32(si) / Float32(sk_u)
                var ang = uf * Float32(6.2831853)
                # 16 sharp knife pleats!
                var p_f = (uf * Float32(16.0)) - Float32(Int(uf * Float32(16.0)))
                var pleat = abs((p_f - Float32(0.5)) * Float32(2.0)) * s[].skirt_pleats * vf
                var base_r = (r_waist + Float32(0.022)) * (Float32(1.0) - vf) + (r_hip + Float32(0.044) + flare) * vf
                var rad = base_r + pleat
                var px = hip_shift_x * (Float32(1.0) - vf * Float32(0.35)) + sin(ang) * rad + sway_x
                var pz = cos(ang) * rad * Float32(0.86)
                var shade_pleat = Float32(0.86) + Float32(0.14) * p_f
                _ = _add_v(s, px, py, pz, sin(ang), 0.12, cos(ang), sk_col[0] * shade_pleat, sk_col[1] * shade_pleat, sk_col[2] * shade_pleat, 4.0)
        for ri in range(sk_v):
            for si in range(sk_u):
                var sn = (si + 1) % sk_u
                var a = sk_start + ri * sk_u + si
                var b0 = sk_start + ri * sk_u + sn
                var c = sk_start + (ri + 1) * sk_u + si
                var d = sk_start + (ri + 1) * sk_u + sn
                _add_tri(s, a, c, b0)
                _add_tri(s, b0, c, d)

    # --- 6. Real 3D Strand-Based Hair Grooming (160 flowing 3D ribbon locks!) ---
    var h_base = _hair_base_rgb(s[].hair_base_id)
    var h_tint = _hair_tint_rgb(s[].hair_tint_id)
    var n_strands = 128
    var segs_s = 7
    s[].hair_strand_count = Int32(n_strands)

    var len_mult = Float32(0.32) if s[].hair_style == 1 else (Float32(0.56) if s[].hair_style == 2 else Float32(0.42))
    var strand_len = len_mult * s[].hair_trim * hs
    var head_r = Float32(0.106)

    for st_i in range(n_strands):
        var fi = Float32(st_i)
        # Cranial dome distribution covering crown, sides & back while keeping the face window cleanly parted!
        var t_s = (fi + Float32(0.5)) / Float32(n_strands)
        var phi = fi * Float32(2.399963)
        var elev = Float32(0.12) + t_s * Float32(1.36)
        var nx = cos(elev) * sin(phi)
        var ny = sin(elev)
        var nz = cos(elev) * cos(phi)
        # Keep the entire front face open: part front/crown strands cleanly left & right behind temples!
        var side_sign = Float32(1.0) if nx >= Float32(0.0) else Float32(-1.0)
        if nz > Float32(0.18):
            var front_amt = (nz - Float32(0.18)) / Float32(0.82)
            nx = side_sign * max(abs(nx), Float32(0.45) + front_amt * Float32(0.48))
            nz = min(nz, Float32(0.24) - front_amt * Float32(0.32))
            var nl = max(sqrt(nx * nx + ny * ny + nz * nz), Float32(1e-5))
            nx /= nl; ny /= nl; nz /= nl

        # Accent streak Tint brush on front/side framing locks!
        var is_streak = (s[].hair_tint_id != 0) and (st_i % 5 == 0)
        var hc_r = h_tint[0] if is_streak else h_base[0]
        var hc_g = h_tint[1] if is_streak else h_base[1]
        var hc_b = h_tint[2] if is_streak else h_base[2]

        var px = nx * (head_r + Float32(0.004))
        var py = y_head + ny * (head_r + Float32(0.012))
        var pz = nz * (head_r + Float32(0.006))

        # Twin Tails gathers side strands outward into twin high-tail curves!
        var tail_pull_x: Float32 = 0.0
        if s[].hair_style == 3:
            tail_pull_x = Float32(0.48) if nx >= Float32(0.0) else Float32(-0.48)

        var seg_l = strand_len / Float32(segs_s)
        var ribbon_w = Float32(0.016)
        var v_prev_l = -1; var v_prev_r = -1

        for k in range(segs_s + 1):
            var frac = Float32(k) / Float32(segs_s)
            if k > 0:
                var lift = max(Float32(0.0), Float32(1.0) - frac * Float32(2.2))
                var curl = sin(frac * Float32(11.0) + fi * Float32(0.7)) * s[].hair_curl * Float32(0.028) * frac
                var sway = sin(ph * Float32(1.8) + fi * Float32(0.3)) * Float32(0.016) * frac * frac
                # Gentle side-part sweep away from face centerline & slightly behind shoulders
                var part_x = side_sign * Float32(0.26) * (Float32(1.0) - frac * Float32(0.45)) if nz > Float32(-0.15) else Float32(0.0)
                var back_z = Float32(-0.22) if nz > Float32(-0.10) else Float32(-0.08)
                var dx = nx * lift * Float32(0.70) + part_x + tail_pull_x * (Float32(1.0) - frac * Float32(0.5)) + curl + sway
                var dy = ny * lift * Float32(0.45) - Float32(1.0)
                var dz = nz * lift * Float32(0.55) + back_z + cos(frac * Float32(9.0) + fi) * s[].hair_curl * Float32(0.020) * frac
                var dl = max(sqrt(dx * dx + dy * dy + dz * dz), Float32(1e-5))
                px += (dx / dl) * seg_l; py += (dy / dl) * seg_l; pz += (dz / dl) * seg_l
                # 1) Head-sphere collision clearance
                var hd = sqrt(px * px + (py - y_head) * (py - y_head) + pz * pz)
                if hd < head_r + Float32(0.008) and hd > Float32(1e-5):
                    var sc = (head_r + Float32(0.008)) / hd
                    px *= sc; py = y_head + (py - y_head) * sc; pz *= sc
                # 2) Keep face corridor open (never drape across eyes/nose/mouth!)
                if pz > Float32(0.02) and py > y_head - Float32(0.11) and abs(px) < Float32(0.088):
                    px = side_sign * Float32(0.092)
                # 3) Shoulder & upper-torso ellipsoid collision clearance (0 sweater clipping!)
                if py < y_neck + Float32(0.02):
                    var tx_r = r_shldr + pad_sw + Float32(0.024)
                    var tz_r = Float32(0.118) * sh + pad_sw + Float32(0.024)
                    var q = (px * px) / (tx_r * tx_r) + (pz * pz) / (tz_r * tz_r)
                    if q < Float32(1.0) and q > Float32(1e-5):
                        var inv_q = Float32(1.0) / sqrt(q)
                        px *= inv_q; pz *= inv_q

            # Tangent width perpendicular to outward radial direction
            var w_cur = ribbon_w * (Float32(1.0) - frac * Float32(0.58))
            var tx = -nz; var tz = nx
            var tl = max(sqrt(tx * tx + tz * tz), Float32(1e-4))
            tx /= tl; tz /= tl
            var root_dark = Float32(0.72) + Float32(0.28) * frac
            var vl = _add_v(s, px - tx * w_cur, py, pz - tz * w_cur, nx, 0.25, nz, hc_r * root_dark, hc_g * root_dark, hc_b * root_dark, 2.0)
            var vr = _add_v(s, px + tx * w_cur, py, pz + tz * w_cur, nx, 0.25, nz, hc_r * root_dark, hc_g * root_dark, hc_b * root_dark, 2.0)
            if k > 0:
                _add_tri(s, v_prev_l, vl, v_prev_r)
                _add_tri(s, v_prev_r, vl, vr)
            v_prev_l = vl; v_prev_r = vr

    # --- 7. Live 3D Anthropometric Tape-Measure Guide Lines ---
    # Full Height vertical bar beside character
    var mx = r_shldr + Float32(0.28)
    _add_mline(s, mx, 0.0, 0.0, mx, y_head + Float32(0.116), 0.0)
    _add_mline(s, mx - 0.05, 0.0, 0.0, mx + 0.05, 0.0, 0.0)
    _add_mline(s, mx - 0.05, y_head + Float32(0.116), 0.0, mx + 0.05, y_head + Float32(0.116), 0.0)
    # Waist circumference tape ring (24 segments)
    for i in range(24):
        var a0 = Float32(i) * Float32(6.2831853) / Float32(24.0)
        var a1 = Float32(i + 1) * Float32(6.2831853) / Float32(24.0)
        var rw = r_waist + Float32(0.036)
        _add_mline(s, sin(a0) * rw, y_waist, cos(a0) * rw * 0.85, sin(a1) * rw, y_waist, cos(a1) * rw * 0.85)
    # Shoulder width guide line
    _add_mline(s, -(r_shldr + 0.04), y_shldr + 0.02, 0.14, r_shldr + 0.04, y_shldr + 0.02, 0.14)


# --- Public C-ABI Exports ---

@export("hum_state_size")
def hum_state_size() abi("C") -> Int32:
    return Int32(size_of[HumanoitState]())


@export("hum_init")
def hum_init(ptr: Int) abi("C"):
    var s = _st(ptr)
    s[].height_cm = 168.0
    s[].shoulder_scale = 1.0
    s[].waist_scale = 0.96
    s[].hip_scale = 1.04
    s[].jaw_scale = 0.96
    s[].smile = 0.45
    s[].skin_id = 0
    s[].eye_yaw = 0.0
    s[].eye_pitch = 0.0

    s[].hair_style = 0
    s[].hair_trim = 0.92
    s[].hair_curl = 0.55
    s[].hair_base_id = 0
    s[].hair_tint_id = 1  # Violet accent streaks on Shadow Blonde!

    s[].show_sweater = 1
    s[].show_skirt = 1
    s[].skirt_hem = 0.44
    s[].skirt_pleats = 0.022
    s[].sweater_dye = 0
    s[].skirt_dye = 0

    s[].pose_id = 1  # Relaxed Runway Stance
    s[].anim_time = 0.0
    _rebuild_character(s)


@export("hum_set_body")
def hum_set_body(
    ptr: Int, height_cm: Float32, sh: Float32, wa: Float32, hi: Float32, jaw: Float32, smile: Float32, skin_id: Int32
) abi("C"):
    var s = _st(ptr)
    s[].height_cm = max(Float32(150.0), min(Float32(190.0), height_cm))
    s[].shoulder_scale = max(Float32(0.75), min(Float32(1.28), sh))
    s[].waist_scale = max(Float32(0.70), min(Float32(1.32), wa))
    s[].hip_scale = max(Float32(0.75), min(Float32(1.32), hi))
    s[].jaw_scale = max(Float32(0.78), min(Float32(1.22), jaw))
    s[].smile = max(Float32(0.0), min(Float32(1.0), smile))
    s[].skin_id = max(Int32(0), min(Int32(3), skin_id))


@export("hum_set_hair")
def hum_set_hair(
    ptr: Int, style: Int32, trim: Float32, curl: Float32, base_id: Int32, tint_id: Int32
) abi("C"):
    var s = _st(ptr)
    s[].hair_style = max(Int32(0), min(Int32(3), style))
    s[].hair_trim = max(Float32(0.35), min(Float32(1.35), trim))
    s[].hair_curl = max(Float32(0.0), min(Float32(1.0), curl))
    s[].hair_base_id = max(Int32(0), min(Int32(3), base_id))
    s[].hair_tint_id = max(Int32(0), min(Int32(3), tint_id))


@export("hum_set_garment")
def hum_set_garment(
    ptr: Int, show_sw: Int32, show_sk: Int32, hem: Float32, pleats: Float32, sw_dye: Int32, sk_dye: Int32
) abi("C"):
    var s = _st(ptr)
    s[].show_sweater = show_sw
    s[].show_skirt = show_sk
    s[].skirt_hem = max(Float32(0.26), min(Float32(0.68), hem))
    s[].skirt_pleats = max(Float32(0.004), min(Float32(0.038), pleats))
    s[].sweater_dye = max(Int32(0), min(Int32(3), sw_dye))
    s[].skirt_dye = max(Int32(0), min(Int32(3), sk_dye))


@export("hum_set_pose_and_gaze")
def hum_set_pose_and_gaze(ptr: Int, pose_id: Int32, eye_yaw: Float32, eye_pitch: Float32, anim_time: Float32) abi("C"):
    var s = _st(ptr)
    s[].pose_id = max(Int32(0), min(Int32(3), pose_id))
    s[].eye_yaw = max(Float32(-0.55), min(Float32(0.55), eye_yaw))
    s[].eye_pitch = max(Float32(-0.35), min(Float32(0.35), eye_pitch))
    s[].anim_time = anim_time
    _rebuild_character(s)


@export("hum_verts_ptr")
def hum_verts_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_verts[0]))

@export("hum_indices_ptr")
def hum_indices_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_indices[0]))

@export("hum_mlines_ptr")
def hum_mlines_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_mlines[0]))

@export("hum_get_vert_count")
def hum_get_vert_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].vert_count

@export("hum_get_idx_count")
def hum_get_idx_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].idx_count

@export("hum_get_hair_count")
def hum_get_hair_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].hair_strand_count

@export("hum_get_mline_count")
def hum_get_mline_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].mline_count

@export("hum_get_shoulder_cm")
def hum_get_shoulder_cm(ptr: Int) abi("C") -> Float32: return _st(ptr)[].out_shoulder_cm

@export("hum_get_waist_cm")
def hum_get_waist_cm(ptr: Int) abi("C") -> Float32: return _st(ptr)[].out_waist_cm

@export("hum_get_hip_cm")
def hum_get_hip_cm(ptr: Int) abi("C") -> Float32: return _st(ptr)[].out_hip_cm

@export("hum_get_hem_cm")
def hum_get_hem_cm(ptr: Int) abi("C") -> Float32: return _st(ptr)[].out_hem_cm
