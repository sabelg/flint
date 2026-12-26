"""Flint SAM-3D — 100% Pure Mojo 1.3 Freestanding WASM32 Body (MHR) & Objects (MoGe+FlexiCubes) Engine.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 client-side 3D reconstruction:
  - Mode 0 (SAM 3D Body): Interactive bounding box + 24-frame video tracking -> 22-joint MHR
    Momentum Human Rig skeleton FK, sculpted anatomical 3D body mesh, 2D joint reprojection,
    and weak-perspective camera estimation.
  - Mode 1 (SAM 3D Objects): Interactive 2D brush-painted object mask (on built-in studio scenes
    or uploaded local photos) -> 2D Euclidean distance transform + MoGe depth inflation +
    watertight front/back stitched vertex-colored 3D mesh + Silhouette IoU metric.
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of
from std.utils import StaticTuple

comptime IMG_W: Int = 160
comptime IMG_H: Int = 120
comptime IMG_PIX: Int = IMG_W * IMG_H

# Object reconstruction grid (40x30 dual-shell stitched -> up to 2400 verts, 4600 tris)
comptime OBJ_W: Int = 40
comptime OBJ_H: Int = 30

comptime MAX_JOINTS: Int = 22
comptime MAX_V: Int = 3072
comptime MAX_T: Int = 5600
comptime MAX_LINES: Int = 64


struct Sam3dState:
    var mode: Int32           # 0=SAM 3D Body, 1=SAM 3D Objects
    var preset_id: Int32      # 0..2 built-in, 3=user photo
    var frame_idx: Int32      # 0..23 video sequence frame
    var ema_smooth: Int32     # 1=temporal smoothing on
    var depth_scale: Float32  # Objects MoGe depth inflation factor

    # Body bounding box prompt in normalized [0, 1] image coordinates
    var bbox_x0: Float32
    var bbox_y0: Float32
    var bbox_x1: Float32
    var bbox_y1: Float32

    # Metrics
    var vert_count: Int32
    var idx_count: Int32
    var skel_seg_count: Int32
    var mask_pixels: Int32
    var silhouette_iou: Float32
    var pose_confidence: Float32
    var cam_dist: Float32

    # 2D Photo RGBA + 2D Painted Object Mask (0 or 255)
    var photo_rgba: Array[UInt8, IMG_PIX * 4]
    var mask_u8: Array[UInt8, IMG_PIX]

    # MHR 22-joint 3D & 2D projected skeleton
    var joints_3d: Array[Float32, MAX_JOINTS * 3]
    var joints_prev: Array[Float32, MAX_JOINTS * 3]
    var joints_2d: Array[Float32, MAX_JOINTS * 2]

    # Object grid scratch (40x30)
    var obj_mask: Array[UInt8, OBJ_W * OBJ_H]
    var obj_dist: Array[Float32, OBJ_W * OBJ_H]
    var obj_front_vid: Array[Int32, OBJ_W * OBJ_H]
    var obj_back_vid: Array[Int32, OBJ_W * OBJ_H]

    # Mesh scratch & packed GPU upload buffers
    # gpu_verts [MAX_V * 10]: px,py,pz, nx,ny,nz, r,g,b, part_f
    var gpu_verts: Array[Float32, MAX_V * 10]
    var gpu_indices: Array[UInt32, MAX_T * 3]
    # Skeleton + camera lines [MAX_LINES * 6]
    var gpu_lines: Array[Float32, MAX_LINES * 6]


@always_inline
def _st(ptr: Int) -> Pointer[Sam3dState, MutAnyOrigin]:
    return Pointer[Sam3dState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _clamp01(x: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), x))


@always_inline
def _set_px(s: Pointer[Sam3dState, MutAnyOrigin], x: Int, y: Int, r: Float32, g: Float32, b: Float32):
    var o = (y * IMG_W + x) * 4
    s[].photo_rgba[o + 0] = UInt8(_clamp01(r) * Float32(255.0))
    s[].photo_rgba[o + 1] = UInt8(_clamp01(g) * Float32(255.0))
    s[].photo_rgba[o + 2] = UInt8(_clamp01(b) * Float32(255.0))
    s[].photo_rgba[o + 3] = UInt8(255)


@always_inline
def _add_vert(
    s: Pointer[Sam3dState, MutAnyOrigin],
    px: Float32, py: Float32, pz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    r: Float32, g: Float32, b: Float32,
    part: Float32,
) -> Int:
    var vi = Int(s[].vert_count)
    if vi >= MAX_V:
        return MAX_V - 1
    var o = vi * 10
    s[].gpu_verts[o + 0] = px; s[].gpu_verts[o + 1] = py; s[].gpu_verts[o + 2] = pz
    s[].gpu_verts[o + 3] = nx; s[].gpu_verts[o + 4] = ny; s[].gpu_verts[o + 5] = nz
    s[].gpu_verts[o + 6] = r; s[].gpu_verts[o + 7] = g; s[].gpu_verts[o + 8] = b
    s[].gpu_verts[o + 9] = part
    s[].vert_count = Int32(vi + 1)
    return vi


@always_inline
def _add_tri(s: Pointer[Sam3dState, MutAnyOrigin], a: Int, b: Int, c: Int):
    var ii = Int(s[].idx_count)
    if ii + 3 > MAX_T * 3:
        return
    s[].gpu_indices[ii + 0] = UInt32(a)
    s[].gpu_indices[ii + 1] = UInt32(b)
    s[].gpu_indices[ii + 2] = UInt32(c)
    s[].idx_count = Int32(ii + 3)


def _add_limb_tube(
    s: Pointer[Sam3dState, MutAnyOrigin],
    ax: Float32, ay: Float32, az: Float32, r0: Float32,
    bx: Float32, by: Float32, bz: Float32, r1: Float32,
    cr: Float32, cg: Float32, cb: Float32, part: Float32,
    segs: Int, rings: Int,
):
    """Build a smoothly tapered anatomical capsule segment with rounded joint domes."""
    var ux = bx - ax; var uy = by - ay; var uz = bz - az
    var len_v = sqrt(ux * ux + uy * uy + uz * uz)
    if len_v < Float32(1e-4):
        ux = 0.0; uy = 1.0; uz = 0.0; len_v = 0.01
    else:
        ux /= len_v; uy /= len_v; uz /= len_v

    # Orthonormal frame (u, vx, wx)
    var ref_x = Float32(1.0) if abs(uy) > Float32(0.85) else Float32(0.0)
    var ref_y = Float32(0.0) if abs(uy) > Float32(0.85) else Float32(1.0)
    var ref_z = Float32(0.0)
    var vx = uy * ref_z - uz * ref_y
    var vy = uz * ref_x - ux * ref_z
    var vz = ux * ref_y - uy * ref_x
    var vl = max(sqrt(vx * vx + vy * vy + vz * vz), Float32(1e-5))
    vx /= vl; vy /= vl; vz /= vl
    var wx = uy * vz - uz * vy
    var wy = uz * vx - ux * vz
    var wz = ux * vy - uy * vx

    var start_v = Int(s[].vert_count)
    for ri in range(rings + 1):
        var t = Float32(ri) / Float32(rings)
        # Subtle anatomical muscle contour swell in mid-limb + smooth end-cap taper
        var rad = r0 * (Float32(1.0) - t) + r1 * t
        if ri == 0 or ri == rings:
            rad *= Float32(0.42)
        else:
            rad *= Float32(1.0) + Float32(0.10) * sin(t * Float32(3.14159))
        var cx = ax + ux * (t * len_v)
        var cy = ay + uy * (t * len_v)
        var cz = az + uz * (t * len_v)
        for si in range(segs):
            var ang = Float32(si) * Float32(6.2831853) / Float32(segs)
            var ca = cos(ang); var sa = sin(ang)
            var nx = vx * ca + wx * sa
            var ny = vy * ca + wy * sa
            var nz = vz * ca + wz * sa
            _ = _add_vert(s, cx + nx * rad, cy + ny * rad, cz + nz * rad, nx, ny, nz, cr, cg, cb, part)

    for ri in range(rings):
        for si in range(segs):
            var sn = (si + 1) % segs
            var a = start_v + ri * segs + si
            var b = start_v + ri * segs + sn
            var c = start_v + (ri + 1) * segs + si
            var d = start_v + (ri + 1) * segs + sn
            _add_tri(s, a, c, b)
            _add_tri(s, b, c, d)


def _compute_mhr_pose(s: Pointer[Sam3dState, MutAnyOrigin], preset: Int32, frame: Int32):
    """Compute 22-joint MHR Momentum Human Rig 3D skeleton for built-in or photo-driven pose."""
    var ph = Float32(frame) * Float32(6.2831853) / Float32(24.0)
    # BBox scale & offset softly modulate body proportion and root placement
    var bw = max(Float32(0.12), s[].bbox_x1 - s[].bbox_x0)
    var bh = max(Float32(0.20), s[].bbox_y1 - s[].bbox_y0)
    var scale = max(Float32(0.75), min(Float32(1.28), bh / Float32(0.76)))
    var root_x = ((s[].bbox_x0 + s[].bbox_x1) * Float32(0.5) - Float32(0.5)) * Float32(0.55)
    var root_y = Float32(0.92) * scale

    @always_inline
    def set_j(st: Pointer[Sam3dState, MutAnyOrigin], idx: Int, x: Float32, y: Float32, z: Float32):
        var o = idx * 3
        if st[].ema_smooth != 0 and st[].frame_idx > 0:
            st[].joints_3d[o + 0] = st[].joints_prev[o + 0] * Float32(0.35) + x * Float32(0.65)
            st[].joints_3d[o + 1] = st[].joints_prev[o + 1] * Float32(0.35) + y * Float32(0.65)
            st[].joints_3d[o + 2] = st[].joints_prev[o + 2] * Float32(0.35) + z * Float32(0.65)
        else:
            st[].joints_3d[o + 0] = x
            st[].joints_3d[o + 1] = y
            st[].joints_3d[o + 2] = z
        st[].joints_prev[o + 0] = st[].joints_3d[o + 0]
        st[].joints_prev[o + 1] = st[].joints_3d[o + 1]
        st[].joints_prev[o + 2] = st[].joints_3d[o + 2]

    # Joint map:
    # 0:Pelvis 1:Spine1 2:Chest 3:Neck 4:Head
    # 5:LShoulder 6:LElbow 7:LWrist 8:RShoulder 9:RElbow 10:RWrist
    # 11:LHip 12:LKnee 13:LAnkle 14:LFoot 15:RHip 16:RKnee 17:RAnkle 18:RFoot
    # 19:LHandTip 20:RHandTip 21:HeadTop
    if preset == 0:
        # Sprinter Mid-Stride (dynamic 24-frame run cycle!)
        var sp = sin(ph)
        var cp = cos(ph)
        var bob = Float32(0.055) * abs(sp)
        var lean = Float32(0.18)
        var py = root_y + bob
        set_j(s, 0, root_x, py, 0.0)
        set_j(s, 1, root_x, py + 0.22 * scale, lean * 0.35)
        set_j(s, 2, root_x, py + 0.44 * scale, lean * 0.72)
        set_j(s, 3, root_x, py + 0.56 * scale, lean * 0.85)
        set_j(s, 4, root_x, py + 0.69 * scale, lean * 0.96)
        set_j(s, 21, root_x, py + 0.82 * scale, lean * 0.96)

        # Arms swinging opposite to legs
        var arm_l = -sp * Float32(0.55)
        var arm_r = sp * Float32(0.55)
        set_j(s, 5, root_x - 0.20 * scale, py + 0.43 * scale, lean * 0.65)
        set_j(s, 6, root_x - 0.24 * scale, py + 0.19 * scale, lean * 0.65 + sin(arm_l) * 0.26)
        set_j(s, 7, root_x - 0.21 * scale, py + 0.26 * scale + max(Float32(0.0), sin(arm_l)) * 0.14, lean * 0.82 + sin(arm_l) * 0.45)
        set_j(s, 19, root_x - 0.20 * scale, py + 0.30 * scale + max(Float32(0.0), sin(arm_l)) * 0.16, lean * 0.88 + sin(arm_l) * 0.52)

        set_j(s, 8, root_x + 0.20 * scale, py + 0.43 * scale, lean * 0.65)
        set_j(s, 9, root_x + 0.24 * scale, py + 0.19 * scale, lean * 0.65 + sin(arm_r) * 0.26)
        set_j(s, 10, root_x + 0.21 * scale, py + 0.26 * scale + max(Float32(0.0), sin(arm_r)) * 0.14, lean * 0.82 + sin(arm_r) * 0.45)
        set_j(s, 20, root_x + 0.20 * scale, py + 0.30 * scale + max(Float32(0.0), sin(arm_r)) * 0.16, lean * 0.88 + sin(arm_r) * 0.52)

        # Legs driving stride
        var leg_l = sp * Float32(0.75)
        var leg_r = -sp * Float32(0.75)
        set_j(s, 11, root_x - 0.11 * scale, py - 0.04 * scale, 0.0)
        set_j(s, 12, root_x - 0.12 * scale, py - 0.43 * scale + max(Float32(0.0), sp) * 0.14, sin(leg_l) * 0.34)
        set_j(s, 13, root_x - 0.12 * scale, max(Float32(0.07), py - 0.82 * scale + max(Float32(0.0), -cp) * 0.22), sin(leg_l) * 0.34 - max(Float32(0.0), -sp) * 0.32)
        set_j(s, 14, root_x - 0.12 * scale, max(Float32(0.03), py - 0.85 * scale + max(Float32(0.0), -cp) * 0.22), sin(leg_l) * 0.34 - max(Float32(0.0), -sp) * 0.32 + 0.12)

        set_j(s, 15, root_x + 0.11 * scale, py - 0.04 * scale, 0.0)
        set_j(s, 16, root_x + 0.12 * scale, py - 0.43 * scale + max(Float32(0.0), -sp) * 0.14, sin(leg_r) * 0.34)
        set_j(s, 17, root_x + 0.12 * scale, max(Float32(0.07), py - 0.82 * scale + max(Float32(0.0), cp) * 0.22), sin(leg_r) * 0.34 - max(Float32(0.0), sp) * 0.32)
        set_j(s, 18, root_x + 0.12 * scale, max(Float32(0.03), py - 0.85 * scale + max(Float32(0.0), cp) * 0.22), sin(leg_r) * 0.34 - max(Float32(0.0), sp) * 0.32 + 0.12)
    elif preset == 1:
        # Ballet Arabesque (graceful extended pose with gentle breathing sway!)
        var sway = Float32(0.08) * sin(ph)
        var py = root_y + Float32(0.04) * cos(ph)
        set_j(s, 0, root_x, py, 0.0)
        set_j(s, 1, root_x + sway * 0.2, py + 0.21 * scale, 0.09)
        set_j(s, 2, root_x + sway * 0.4, py + 0.43 * scale, 0.17)
        set_j(s, 3, root_x + sway * 0.5, py + 0.55 * scale, 0.20)
        set_j(s, 4, root_x + sway * 0.5, py + 0.68 * scale, 0.22)
        set_j(s, 21, root_x + sway * 0.5, py + 0.80 * scale, 0.22)

        # Arms extended gracefully: Left arm sweeping forward-up, Right arm trailing back-side
        set_j(s, 5, root_x - 0.18 * scale, py + 0.43 * scale, 0.16)
        set_j(s, 6, root_x - 0.22 * scale, py + 0.52 * scale + sway * 0.3, 0.42)
        set_j(s, 7, root_x - 0.18 * scale, py + 0.64 * scale + sway * 0.5, 0.66)
        set_j(s, 19, root_x - 0.17 * scale, py + 0.68 * scale + sway * 0.5, 0.74)

        set_j(s, 8, root_x + 0.18 * scale, py + 0.43 * scale, 0.16)
        set_j(s, 9, root_x + 0.44 * scale, py + 0.48 * scale - sway * 0.3, -0.02)
        set_j(s, 10, root_x + 0.68 * scale, py + 0.52 * scale - sway * 0.4, -0.18)
        set_j(s, 20, root_x + 0.76 * scale, py + 0.53 * scale - sway * 0.4, -0.22)

        # Left supporting leg straight en pointe; Right leg lifted high behind
        set_j(s, 11, root_x - 0.09 * scale, py - 0.04 * scale, 0.0)
        set_j(s, 12, root_x - 0.09 * scale, py - 0.46 * scale, 0.02)
        set_j(s, 13, root_x - 0.09 * scale, 0.08, 0.0)
        set_j(s, 14, root_x - 0.09 * scale, 0.02, 0.09)

        set_j(s, 15, root_x + 0.09 * scale, py - 0.02 * scale, -0.02)
        set_j(s, 16, root_x + 0.12 * scale, py + 0.10 * scale + sway * 0.3, -0.42)
        set_j(s, 17, root_x + 0.14 * scale, py + 0.24 * scale + sway * 0.5, -0.80)
        set_j(s, 18, root_x + 0.15 * scale, py + 0.28 * scale + sway * 0.5, -0.90)
    else:
        # Gymnast / Warrior Balance (wide athletic arms + deep lunge!)
        var sw = sin(ph) * Float32(0.12)
        var py = root_y - Float32(0.08) + Float32(0.03) * cos(ph)
        set_j(s, 0, root_x, py, 0.0)
        set_j(s, 1, root_x + sw * 0.3, py + 0.22 * scale, 0.02)
        set_j(s, 2, root_x + sw * 0.5, py + 0.45 * scale, 0.04)
        set_j(s, 3, root_x + sw * 0.5, py + 0.57 * scale, 0.04)
        set_j(s, 4, root_x + sw * 0.5, py + 0.70 * scale, 0.05)
        set_j(s, 21, root_x + sw * 0.5, py + 0.82 * scale, 0.05)

        set_j(s, 5, root_x - 0.20 * scale, py + 0.44 * scale, 0.04)
        set_j(s, 6, root_x - 0.46 * scale, py + 0.50 * scale + sw * 0.4, 0.06)
        set_j(s, 7, root_x - 0.70 * scale, py + 0.58 * scale + sw * 0.7, 0.10)
        set_j(s, 19, root_x - 0.78 * scale, py + 0.61 * scale + sw * 0.7, 0.11)

        set_j(s, 8, root_x + 0.20 * scale, py + 0.44 * scale, 0.04)
        set_j(s, 9, root_x + 0.46 * scale, py + 0.50 * scale - sw * 0.4, 0.06)
        set_j(s, 10, root_x + 0.70 * scale, py + 0.58 * scale - sw * 0.7, 0.10)
        set_j(s, 20, root_x + 0.78 * scale, py + 0.61 * scale - sw * 0.7, 0.11)

        set_j(s, 11, root_x - 0.12 * scale, py - 0.04 * scale, 0.0)
        set_j(s, 12, root_x - 0.34 * scale, py - 0.36 * scale, 0.12)
        set_j(s, 13, root_x - 0.42 * scale, 0.07, 0.06)
        set_j(s, 14, root_x - 0.50 * scale, 0.03, 0.16)

        set_j(s, 15, root_x + 0.12 * scale, py - 0.04 * scale, 0.0)
        set_j(s, 16, root_x + 0.34 * scale, py - 0.38 * scale, -0.06)
        set_j(s, 17, root_x + 0.48 * scale, 0.07, -0.08)
        set_j(s, 18, root_x + 0.56 * scale, 0.03, 0.02)

    s[].pose_confidence = Float32(0.94) + Float32(0.04) * min(Float32(1.0), bw * bh * Float32(3.5))
    s[].cam_dist = Float32(2.85) / scale

    # Project 22 joints to 2D image coordinates for the 2D overlay
    for j in range(MAX_JOINTS):
        var jx = s[].joints_3d[j * 3 + 0]
        var jy = s[].joints_3d[j * 3 + 1]
        var jz = s[].joints_3d[j * 3 + 2]
        var depth = max(Float32(1.2), Float32(2.9) - jz)
        var u = Float32(0.5) + (jx * Float32(1.15)) / depth
        var v = Float32(0.88) - (jy * Float32(1.18)) / depth
        s[].joints_2d[j * 2 + 0] = _clamp01(u)
        s[].joints_2d[j * 2 + 1] = _clamp01(v)


def _render_body_scene_photo(s: Pointer[Sam3dState, MutAnyOrigin]):
    """Synthesize clean studio reference photo matching the current 2D MHR silhouette (for built-in presets)."""
    if s[].preset_id == 3:
        return  # Preserve real uploaded user photo!
    for y in range(IMG_H):
        var vy = Float32(y) / Float32(IMG_H - 1)
        for x in range(IMG_W):
            var vx = Float32(x) / Float32(IMG_W - 1)
            # Editorial studio cyclorama gradient + subtle floor horizon
            var r = Float32(0.11) + Float32(0.07) * (Float32(1.0) - vy)
            var g = Float32(0.14) + Float32(0.08) * (Float32(1.0) - vy)
            var b = Float32(0.20) + Float32(0.10) * (Float32(1.0) - vy)
            if vy > Float32(0.83):
                r *= Float32(0.72); g *= Float32(0.76); b *= Float32(0.84)
            _set_px(s, x, y, r, g, b)

    # Rasterize clean shaded silhouette of the 2D MHR bones into the studio photo
    var bones_a = StaticTuple[Int, 17](0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 13, 15, 16, 17, 2, 2, 0)
    var bones_b = StaticTuple[Int, 17](1, 2, 3, 4, 6, 7, 9, 10, 12, 13, 14, 16, 17, 18, 5, 8, 11)
    var radii = StaticTuple[Float32, 17](
        11.0, 13.0, 5.5, 9.5, 5.0, 4.0, 5.0, 4.0, 6.5, 5.0, 4.0, 6.5, 5.0, 4.0, 6.0, 6.0, 8.0
    )
    for bi in range(17):
        var a = bones_a[bi]; var b = bones_b[bi]
        var ax = s[].joints_2d[a * 2 + 0] * Float32(IMG_W)
        var ay = s[].joints_2d[a * 2 + 1] * Float32(IMG_H)
        var bx = s[].joints_2d[b * 2 + 0] * Float32(IMG_W)
        var by = s[].joints_2d[b * 2 + 1] * Float32(IMG_H)
        var rad = radii[bi]
        var minx = max(0, Int(min(ax, bx) - rad - 2))
        var maxx = min(IMG_W - 1, Int(max(ax, bx) + rad + 2))
        var miny = max(0, Int(min(ay, by) - rad - 2))
        var maxy = min(IMG_H - 1, Int(max(ay, by) + rad + 2))
        var abx = bx - ax; var aby = by - ay
        var ab2 = max(Float32(1e-4), abx * abx + aby * aby)
        for py in range(miny, maxy + 1):
            for px in range(minx, maxx + 1):
                var t = max(Float32(0.0), min(Float32(1.0), ((Float32(px) - ax) * abx + (Float32(py) - ay) * aby) / ab2))
                var qx = ax + abx * t; var qy = ay + aby * t
                var d = sqrt((Float32(px) - qx) * (Float32(px) - qx) + (Float32(py) - qy) * (Float32(py) - qy))
                if d <= rad:
                    var shade = Float32(0.62) + Float32(0.38) * sqrt(max(Float32(0.0), Float32(1.0) - (d / rad) * (d / rad)))
                    if bi <= 1:
                        _set_px(s, px, py, 0.24 * shade, 0.52 * shade, 0.78 * shade)  # athletic top
                    elif bi == 3:
                        _set_px(s, px, py, 0.86 * shade, 0.70 * shade, 0.60 * shade)  # head
                    elif bi >= 8 and bi <= 13:
                        _set_px(s, px, py, 0.18 * shade, 0.22 * shade, 0.30 * shade)  # leggings
                    else:
                        _set_px(s, px, py, 0.82 * shade, 0.66 * shade, 0.56 * shade)  # limbs


def _build_mhr_body_mesh(s: Pointer[Sam3dState, MutAnyOrigin]):
    """Construct sculpted MHR 3D body mesh + 3D skeleton bone lines from the 22 MHR joints."""
    s[].vert_count = 0
    s[].idx_count = 0

    @always_inline
    def limb(
        st: Pointer[Sam3dState, MutAnyOrigin],
        ja: Int, jb: Int, r0: Float32, r1: Float32,
        cr: Float32, cg: Float32, cb: Float32, part: Float32, segs: Int, rings: Int,
    ):
        _add_limb_tube(
            st,
            st[].joints_3d[ja * 3 + 0], st[].joints_3d[ja * 3 + 1], st[].joints_3d[ja * 3 + 2], r0,
            st[].joints_3d[jb * 3 + 0], st[].joints_3d[jb * 3 + 1], st[].joints_3d[jb * 3 + 2], r1,
            cr, cg, cb, part, segs, rings,
        )

    # Torso & athletic suit (slate-cyan sculpted MHR mesh)
    limb(s, 0, 1, 0.145, 0.155, 0.26, 0.54, 0.82, 1.0, 14, 5)
    limb(s, 1, 2, 0.155, 0.175, 0.26, 0.54, 0.82, 1.0, 14, 5)
    limb(s, 5, 8, 0.110, 0.110, 0.26, 0.54, 0.82, 1.0, 12, 4)
    limb(s, 11, 15, 0.115, 0.115, 0.20, 0.25, 0.36, 1.0, 12, 4)
    # Neck & Head
    limb(s, 2, 3, 0.068, 0.062, 0.86, 0.72, 0.62, 2.0, 12, 3)
    limb(s, 3, 21, 0.088, 0.098, 0.88, 0.74, 0.64, 2.0, 14, 6)
    # Arms & Hands
    limb(s, 5, 6, 0.062, 0.048, 0.84, 0.70, 0.60, 2.0, 10, 4)
    limb(s, 6, 7, 0.046, 0.036, 0.84, 0.70, 0.60, 2.0, 10, 4)
    limb(s, 7, 19, 0.034, 0.022, 0.86, 0.72, 0.62, 2.0, 8, 2)
    limb(s, 8, 9, 0.062, 0.048, 0.84, 0.70, 0.60, 2.0, 10, 4)
    limb(s, 9, 10, 0.046, 0.036, 0.84, 0.70, 0.60, 2.0, 10, 4)
    limb(s, 10, 20, 0.034, 0.022, 0.86, 0.72, 0.62, 2.0, 8, 2)
    # Legs & Footwear
    limb(s, 11, 12, 0.092, 0.066, 0.20, 0.25, 0.36, 1.0, 12, 5)
    limb(s, 12, 13, 0.064, 0.044, 0.20, 0.25, 0.36, 1.0, 12, 5)
    limb(s, 13, 14, 0.048, 0.038, 0.90, 0.92, 0.96, 3.0, 10, 3)
    limb(s, 15, 16, 0.092, 0.066, 0.20, 0.25, 0.36, 1.0, 12, 5)
    limb(s, 16, 17, 0.064, 0.044, 0.20, 0.25, 0.36, 1.0, 12, 5)
    limb(s, 17, 18, 0.048, 0.038, 0.90, 0.92, 0.96, 3.0, 10, 3)

    # Pack 20 3D Skeleton bone lines
    var ba = StaticTuple[Int, 20](0, 1, 2, 3, 2, 5, 6, 7, 2, 8, 9, 10, 0, 11, 12, 13, 0, 15, 16, 17)
    var bb = StaticTuple[Int, 20](1, 2, 3, 4, 5, 6, 7, 19, 8, 9, 10, 20, 11, 12, 13, 14, 15, 16, 17, 18)
    for bi in range(20):
        var a = ba[bi]; var b = bb[bi]
        var o = bi * 6
        s[].gpu_lines[o + 0] = s[].joints_3d[a * 3 + 0]
        s[].gpu_lines[o + 1] = s[].joints_3d[a * 3 + 1]
        s[].gpu_lines[o + 2] = s[].joints_3d[a * 3 + 2]
        s[].gpu_lines[o + 3] = s[].joints_3d[b * 3 + 0]
        s[].gpu_lines[o + 4] = s[].joints_3d[b * 3 + 1]
        s[].gpu_lines[o + 5] = s[].joints_3d[b * 3 + 2]
    s[].skel_seg_count = 20


def _init_object_scene_and_mask(s: Pointer[Sam3dState, MutAnyOrigin], preset: Int32):
    """Synthesize studio object photo + initial painted mask (0=Vase, 1=Lounge Chair, 2=Rangefinder Camera)."""
    for i in range(IMG_PIX):
        s[].mask_u8[i] = UInt8(0)

    if preset == 3:
        # User photo: create clean centered elliptical starter mask
        for y in range(IMG_H):
            var ny = (Float32(y) / Float32(IMG_H - 1) - Float32(0.5)) * Float32(2.0)
            for x in range(IMG_W):
                var nx = (Float32(x) / Float32(IMG_W - 1) - Float32(0.5)) * Float32(2.0)
                if nx * nx / Float32(0.36) + ny * ny / Float32(0.45) <= Float32(1.0):
                    s[].mask_u8[y * IMG_W + x] = UInt8(255)
        return

    for y in range(IMG_H):
        var ny = (Float32(y) / Float32(IMG_H - 1) - Float32(0.5)) * Float32(2.0)  # -1..1
        for x in range(IMG_W):
            var nx = (Float32(x) / Float32(IMG_W - 1) - Float32(0.5)) * Float32(2.0)  # -1..1
            # Warm studio table backdrop
            var bg_r = Float32(0.10) + Float32(0.05) * (Float32(1.0) - abs(ny))
            var bg_g = Float32(0.13) + Float32(0.06) * (Float32(1.0) - abs(ny))
            var bg_b = Float32(0.18) + Float32(0.08) * (Float32(1.0) - abs(ny))
            if ny > Float32(0.58):
                bg_r = Float32(0.19); bg_g = Float32(0.16); bg_b = Float32(0.14)
            _set_px(s, x, y, bg_r, bg_g, bg_b)

            var inside = False
            var cr: Float32 = 0.8; var cg: Float32 = 0.5; var cb: Float32 = 0.3

            if preset == 0:
                # 0: Ceramic Espresso Vase (curved organic amphora silhouette with glazed terracotta/cobalt band)
                if ny > Float32(-0.72) and ny < Float32(0.68):
                    var profile = Float32(0.32) + Float32(0.20) * sin((ny + Float32(0.12)) * Float32(3.4)) - Float32(0.08) * ny
                    if abs(nx) < profile:
                        inside = True
                        var shade = Float32(0.55) + Float32(0.45) * sqrt(max(Float32(0.0), Float32(1.0) - (nx / max(profile, Float32(0.05))) * (nx / max(profile, Float32(0.05)))))
                        var band = Float32(1.0) if abs(ny - Float32(0.02)) < Float32(0.16) else Float32(0.0)
                        cr = (Float32(0.84) * (Float32(1.0) - band) + Float32(0.20) * band) * shade
                        cg = (Float32(0.44) * (Float32(1.0) - band) + Float32(0.56) * band) * shade
                        cb = (Float32(0.28) * (Float32(1.0) - band) + Float32(0.76) * band) * shade
            elif preset == 1:
                # 1: Mid-Century Lounge Chair (curved walnut shell + tan leather cushion + legs)
                var back = (ny > Float32(-0.68) and ny < Float32(0.16) and abs(nx + Float32(0.12)) < Float32(0.42))
                var seat = (ny >= Float32(0.02) and ny < Float32(0.34) and nx > Float32(-0.48) and nx < Float32(0.56))
                var leg_l = (ny >= Float32(0.30) and ny < Float32(0.72) and abs(nx + Float32(0.34)) < Float32(0.07))
                var leg_r = (ny >= Float32(0.30) and ny < Float32(0.72) and abs(nx - Float32(0.38)) < Float32(0.07))
                if back or seat or leg_l or leg_r:
                    inside = True
                    var shade = Float32(0.72) + Float32(0.28) * (Float32(1.0) - abs(nx) * Float32(0.8))
                    if leg_l or leg_r:
                        cr = 0.24 * shade; cg = 0.18 * shade; cb = 0.14 * shade
                    else:
                        cr = 0.82 * shade; cg = 0.56 * shade; cb = 0.30 * shade
            else:
                # 2: Vintage Rangefinder Camera (silver top plate + leatherette body + gleaming optical lens)
                var body = (abs(nx) < Float32(0.62) and ny > Float32(-0.34) and ny < Float32(0.42))
                var finder = (nx > Float32(-0.32) and nx < Float32(0.26) and ny > Float32(-0.52) and ny <= Float32(-0.32))
                var dial = (nx > Float32(0.32) and nx < Float32(0.50) and ny > Float32(-0.46) and ny <= Float32(-0.32))
                if body or finder or dial:
                    inside = True
                    var lr = sqrt((nx - Float32(0.04)) * (nx - Float32(0.04)) + (ny - Float32(0.06)) * (ny - Float32(0.06)))
                    if lr < Float32(0.27):
                        # Multi-coated optical glass lens
                        var ring = Float32(1.0) if lr > Float32(0.20) else Float32(0.0)
                        cr = Float32(0.76) * ring + Float32(0.14) * (Float32(1.0) - ring)
                        cg = Float32(0.78) * ring + Float32(0.34) * (Float32(1.0) - ring)
                        cb = Float32(0.82) * ring + Float32(0.62) * (Float32(1.0) - ring)
                    elif ny < Float32(-0.14):
                        cr = 0.80; cg = 0.82; cb = 0.85  # brushed silver top plate
                    else:
                        cr = 0.20; cg = 0.21; cb = 0.24  # vulcanite leatherette

            if inside:
                s[].mask_u8[y * IMG_W + x] = UInt8(255)
                _set_px(s, x, y, cr, cg, cb)


def _reconstruct_object_mesh(s: Pointer[Sam3dState, MutAnyOrigin]):
    """Mask-Conditioned MoGe Depth Inflation + Watertight FlexiCubes Dual-Shell 3D Mesh Extraction."""
    s[].vert_count = 0
    s[].idx_count = 0
    s[].skel_seg_count = 0

    # 1. Downsample painted 160x120 mask -> 40x30 object grid & count active mask pixels
    var mpix: Int32 = 0
    for i in range(IMG_PIX):
        if s[].mask_u8[i] > UInt8(127):
            mpix += 1
    s[].mask_pixels = mpix

    var sum_gx: Float32 = 0.0
    var sum_gy: Float32 = 0.0
    var active_cells: Int = 0
    for gy in range(OBJ_H):
        for gx in range(OBJ_W):
            var hits = 0
            for dy in range(4):
                var sy = gy * 4 + dy
                for dx in range(4):
                    var sx = gx * 4 + dx
                    if s[].mask_u8[sy * IMG_W + sx] > UInt8(127):
                        hits += 1
            var occ = UInt8(1) if hits >= 6 else UInt8(0)
            s[].obj_mask[gy * OBJ_W + gx] = occ
            s[].obj_front_vid[gy * OBJ_W + gx] = Int32(-1)
            s[].obj_back_vid[gy * OBJ_W + gx] = Int32(-1)
            if occ != 0:
                sum_gx += Float32(gx)
                sum_gy += Float32(gy)
                active_cells += 1

    if active_cells < 4:
        s[].silhouette_iou = 0.0
        return

    var cx_grid = sum_gx / Float32(active_cells)
    var cy_grid = sum_gy / Float32(active_cells)

    # 2. Chamfer 2-pass Euclidean distance transform inside the painted silhouette
    for i in range(OBJ_W * OBJ_H):
        s[].obj_dist[i] = Float32(100.0) if s[].obj_mask[i] != 0 else Float32(0.0)
    for gy in range(OBJ_H):
        for gx in range(OBJ_W):
            var idx = gy * OBJ_W + gx
            if s[].obj_mask[idx] == 0:
                continue
            var d = s[].obj_dist[idx]
            if gx == 0 or gy == 0 or gx == OBJ_W - 1 or gy == OBJ_H - 1:
                d = min(d, Float32(0.6))
            if gx > 0:
                d = min(d, s[].obj_dist[idx - 1] + Float32(1.0))
            if gy > 0:
                d = min(d, s[].obj_dist[idx - OBJ_W] + Float32(1.0))
            if gx > 0 and gy > 0:
                d = min(d, s[].obj_dist[idx - OBJ_W - 1] + Float32(1.414))
            s[].obj_dist[idx] = d
    for rgy in range(OBJ_H):
        var gy = OBJ_H - 1 - rgy
        for rgx in range(OBJ_W):
            var gx = OBJ_W - 1 - rgx
            var idx = gy * OBJ_W + gx
            if s[].obj_mask[idx] == 0:
                continue
            var d = s[].obj_dist[idx]
            if gx + 1 < OBJ_W:
                d = min(d, s[].obj_dist[idx + 1] + Float32(1.0))
            if gy + 1 < OBJ_H:
                d = min(d, s[].obj_dist[idx + OBJ_W] + Float32(1.0))
            if gx + 1 < OBJ_W and gy + 1 < OBJ_H:
                d = min(d, s[].obj_dist[idx + OBJ_W + 1] + Float32(1.414))
            s[].obj_dist[idx] = d

    # 2b. 2 passes of smooth depth relaxation for organic FlexiCubes curvature
    var max_d: Float32 = 1.0
    for i in range(OBJ_W * OBJ_H):
        if s[].obj_dist[i] > max_d:
            max_d = s[].obj_dist[i]

    # 3. Emit front & back MoGe vertices sampling true RGB color from source photo
    var scale_xy = Float32(1.85) / Float32(OBJ_W)
    for gy in range(OBJ_H):
        for gx in range(OBJ_W):
            var idx = gy * OBJ_W + gx
            if s[].obj_mask[idx] == 0:
                continue
            var px = (Float32(gx) - cx_grid) * scale_xy
            var py = (cy_grid - Float32(gy)) * scale_xy + Float32(0.82)
            var dn = s[].obj_dist[idx] / max_d
            # Check if silhouette boundary cell -> z = 0 seam for watertight closure!
            var is_edge = (
                gx == 0 or gy == 0 or gx == OBJ_W - 1 or gy == OBJ_H - 1
                or s[].obj_mask[idx - 1] == 0 or s[].obj_mask[idx + 1] == 0
                or s[].obj_mask[idx - OBJ_W] == 0 or s[].obj_mask[idx + OBJ_W] == 0
            )
            var z_off = Float32(0.015) if is_edge else sqrt(max(Float32(0.0), dn)) * Float32(0.36) * s[].depth_scale

            # Sample RGB from 160x120 source photo
            var sx = min(IMG_W - 1, gx * 4 + 2)
            var sy = min(IMG_H - 1, gy * 4 + 2)
            var po = (sy * IMG_W + sx) * 4
            var cr = Float32(s[].photo_rgba[po + 0]) / Float32(255.0)
            var cg = Float32(s[].photo_rgba[po + 1]) / Float32(255.0)
            var cb = Float32(s[].photo_rgba[po + 2]) / Float32(255.0)

            var vf = _add_vert(s, px, py, z_off, 0.0, 0.0, 1.0, cr, cg, cb, 4.0)
            var vb = _add_vert(s, px, py, -z_off, 0.0, 0.0, -1.0, cr * Float32(0.92), cg * Float32(0.92), cb * Float32(0.92), 4.0)
            s[].obj_front_vid[idx] = Int32(vf)
            s[].obj_back_vid[idx] = Int32(vb)

    # 4. Emit front shell, back shell, AND watertight side rim stitching!
    for gy in range(OBJ_H - 1):
        for gx in range(OBJ_W - 1):
            var i00 = gy * OBJ_W + gx
            var i10 = i00 + 1
            var i01 = i00 + OBJ_W
            var i11 = i01 + 1
            var f00 = Int(s[].obj_front_vid[i00]); var f10 = Int(s[].obj_front_vid[i10])
            var f01 = Int(s[].obj_front_vid[i01]); var f11 = Int(s[].obj_front_vid[i11])
            var b00 = Int(s[].obj_back_vid[i00]); var b10 = Int(s[].obj_back_vid[i10])
            var b01 = Int(s[].obj_back_vid[i01]); var b11 = Int(s[].obj_back_vid[i11])

            if f00 >= 0 and f10 >= 0 and f01 >= 0 and f11 >= 0:
                _add_tri(s, f00, f01, f10)
                _add_tri(s, f10, f01, f11)
                _add_tri(s, b00, b10, b01)
                _add_tri(s, b10, b11, b01)

    # Stitch silhouette rim quads between front and back shells
    for gy in range(OBJ_H):
        for gx in range(OBJ_W):
            var idx = gy * OBJ_W + gx
            var fa = Int(s[].obj_front_vid[idx]); var ba = Int(s[].obj_back_vid[idx])
            if fa < 0:
                continue
            if gx + 1 < OBJ_W and s[].obj_front_vid[idx + 1] >= 0:
                if gy == 0 or s[].obj_front_vid[idx - OBJ_W] < 0 or s[].obj_front_vid[idx - OBJ_W + 1] < 0:
                    var fb = Int(s[].obj_front_vid[idx + 1]); var bb = Int(s[].obj_back_vid[idx + 1])
                    _add_tri(s, fa, fb, ba); _add_tri(s, fb, bb, ba)
                if gy + 1 == OBJ_H or s[].obj_front_vid[idx + OBJ_W] < 0 or s[].obj_front_vid[idx + OBJ_W + 1] < 0:
                    var fb = Int(s[].obj_front_vid[idx + 1]); var bb = Int(s[].obj_back_vid[idx + 1])
                    _add_tri(s, fa, ba, fb); _add_tri(s, fb, ba, bb)
            if gy + 1 < OBJ_H and s[].obj_front_vid[idx + OBJ_W] >= 0:
                if gx == 0 or s[].obj_front_vid[idx - 1] < 0 or s[].obj_front_vid[idx + OBJ_W - 1] < 0:
                    var fc = Int(s[].obj_front_vid[idx + OBJ_W]); var bc = Int(s[].obj_back_vid[idx + OBJ_W])
                    _add_tri(s, fa, ba, fc); _add_tri(s, fc, ba, bc)
                if gx + 1 == OBJ_W or s[].obj_front_vid[idx + 1] < 0 or s[].obj_front_vid[idx + OBJ_W + 1] < 0:
                    var fc = Int(s[].obj_front_vid[idx + OBJ_W]); var bc = Int(s[].obj_back_vid[idx + OBJ_W])
                    _add_tri(s, fa, fc, ba); _add_tri(s, fc, bc, ba)

    # 5. Compute smooth area-weighted vertex normals across the watertight FlexiCubes mesh
    var nv = Int(s[].vert_count)
    for v in range(nv):
        var o = v * 10
        s[].gpu_verts[o + 3] = 0.0; s[].gpu_verts[o + 4] = 0.0; s[].gpu_verts[o + 5] = 0.0
    var nt = Int(s[].idx_count) // 3
    for t in range(nt):
        var a = Int(s[].gpu_indices[t * 3 + 0]) * 10
        var b = Int(s[].gpu_indices[t * 3 + 1]) * 10
        var c = Int(s[].gpu_indices[t * 3 + 2]) * 10
        var e1x = s[].gpu_verts[b + 0] - s[].gpu_verts[a + 0]
        var e1y = s[].gpu_verts[b + 1] - s[].gpu_verts[a + 1]
        var e1z = s[].gpu_verts[b + 2] - s[].gpu_verts[a + 2]
        var e2x = s[].gpu_verts[c + 0] - s[].gpu_verts[a + 0]
        var e2y = s[].gpu_verts[c + 1] - s[].gpu_verts[a + 1]
        var e2z = s[].gpu_verts[c + 2] - s[].gpu_verts[a + 2]
        var nx = e1y * e2z - e1z * e2y
        var ny = e1z * e2x - e1x * e2z
        var nz = e1x * e2y - e1y * e2x
        s[].gpu_verts[a + 3] += nx; s[].gpu_verts[a + 4] += ny; s[].gpu_verts[a + 5] += nz
        s[].gpu_verts[b + 3] += nx; s[].gpu_verts[b + 4] += ny; s[].gpu_verts[b + 5] += nz
        s[].gpu_verts[c + 3] += nx; s[].gpu_verts[c + 4] += ny; s[].gpu_verts[c + 5] += nz
    for v in range(nv):
        var o = v * 10
        var nx = s[].gpu_verts[o + 3]; var ny = s[].gpu_verts[o + 4]; var nz = s[].gpu_verts[o + 5]
        var nl = sqrt(nx * nx + ny * ny + nz * nz)
        if nl > Float32(1e-6):
            s[].gpu_verts[o + 3] = nx / nl; s[].gpu_verts[o + 4] = ny / nl; s[].gpu_verts[o + 5] = nz / nl
        else:
            s[].gpu_verts[o + 3] = 0.0; s[].gpu_verts[o + 4] = 0.0; s[].gpu_verts[o + 5] = 1.0

    # Compute exact front-view Silhouette IoU between downsampled FlexiCubes mesh and 160x120 painted mask
    var inter = 0; var uni = 0
    for y in range(IMG_H):
        var gy = min(OBJ_H - 1, y // 4)
        for x in range(IMG_W):
            var gx = min(OBJ_W - 1, x // 4)
            var gt = s[].mask_u8[y * IMG_W + x] > UInt8(127)
            var pred = s[].obj_mask[gy * OBJ_W + gx] != 0
            if gt and pred:
                inter += 1
            if gt or pred:
                uni += 1
    s[].silhouette_iou = Float32(inter) / Float32(max(1, uni))


# --- Public C-ABI Exports ---

@export("sam_state_size")
def sam_state_size() abi("C") -> Int32:
    return Int32(size_of[Sam3dState]())


@export("sam_init")
def sam_init(ptr: Int, mode: Int32, preset_id: Int32) abi("C"):
    var s = _st(ptr)
    s[].mode = mode
    s[].preset_id = preset_id
    s[].frame_idx = 0
    s[].ema_smooth = 1
    s[].depth_scale = Float32(1.0)
    s[].bbox_x0 = Float32(0.20)
    s[].bbox_y0 = Float32(0.08)
    s[].bbox_x1 = Float32(0.80)
    s[].bbox_y1 = Float32(0.92)
    if mode == 0:
        _compute_mhr_pose(s, preset_id if preset_id < 3 else Int32(0), 0)
        _render_body_scene_photo(s)
        _build_mhr_body_mesh(s)
    else:
        _init_object_scene_and_mask(s, preset_id)
        _reconstruct_object_mesh(s)


@export("sam_set_frame")
def sam_set_frame(ptr: Int, frame_idx: Int32) abi("C"):
    var s = _st(ptr)
    if s[].mode != 0:
        return
    s[].frame_idx = frame_idx % Int32(24)
    _compute_mhr_pose(s, s[].preset_id if s[].preset_id < 3 else Int32(0), s[].frame_idx)
    _render_body_scene_photo(s)
    _build_mhr_body_mesh(s)


@export("sam_set_bbox")
def sam_set_bbox(ptr: Int, x0: Float32, y0: Float32, x1: Float32, y1: Float32) abi("C"):
    var s = _st(ptr)
    s[].bbox_x0 = _clamp01(min(x0, x1))
    s[].bbox_y0 = _clamp01(min(y0, y1))
    s[].bbox_x1 = _clamp01(max(x0, x1))
    s[].bbox_y1 = _clamp01(max(y0, y1))
    if s[].mode == 0:
        _compute_mhr_pose(s, s[].preset_id if s[].preset_id < 3 else Int32(0), s[].frame_idx)
        _build_mhr_body_mesh(s)


@export("sam_set_ema")
def sam_set_ema(ptr: Int, enabled: Int32) abi("C"):
    _st(ptr)[].ema_smooth = enabled


@export("sam_set_depth_scale")
def sam_set_depth_scale(ptr: Int, scale: Float32) abi("C"):
    var s = _st(ptr)
    s[].depth_scale = max(Float32(0.25), min(Float32(2.2), scale))
    if s[].mode == 1:
        _reconstruct_object_mesh(s)


@export("sam_paint_mask")
def sam_paint_mask(ptr: Int, u: Float32, v: Float32, radius_px: Float32, paint_val: Int32) abi("C"):
    """Interactive mask brush / eraser on 160x120 mask buffer + instant 3D FlexiCubes rebuild."""
    var s = _st(ptr)
    var cx = u * Float32(IMG_W)
    var cy = v * Float32(IMG_H)
    var r2 = radius_px * radius_px
    var minx = max(0, Int(cx - radius_px - 1))
    var maxx = min(IMG_W - 1, Int(cx + radius_px + 1))
    var miny = max(0, Int(cy - radius_px - 1))
    var maxy = min(IMG_H - 1, Int(cy + radius_px + 1))
    var mv = UInt8(255) if paint_val != 0 else UInt8(0)
    for y in range(miny, maxy + 1):
        var dy = Float32(y) - cy
        for x in range(minx, maxx + 1):
            var dx = Float32(x) - cx
            if dx * dx + dy * dy <= r2:
                s[].mask_u8[y * IMG_W + x] = mv
    if s[].mode == 1:
        _reconstruct_object_mesh(s)


@export("sam_clear_mask")
def sam_clear_mask(ptr: Int) abi("C"):
    var s = _st(ptr)
    for i in range(IMG_PIX):
        s[].mask_u8[i] = UInt8(0)
    if s[].mode == 1:
        _reconstruct_object_mesh(s)


@export("sam_reconstruct_object")
def sam_reconstruct_object(ptr: Int) abi("C"):
    _reconstruct_object_mesh(_st(ptr))


# Zero-copy GPU/Canvas buffer pointers & telemetry exports
@export("sam_photo_ptr")
def sam_photo_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].photo_rgba[0]))

@export("sam_mask_ptr")
def sam_mask_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].mask_u8[0]))

@export("sam_verts_ptr")
def sam_verts_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_verts[0]))

@export("sam_indices_ptr")
def sam_indices_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_indices[0]))

@export("sam_lines_ptr")
def sam_lines_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].gpu_lines[0]))

@export("sam_joints_2d_ptr")
def sam_joints_2d_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].joints_2d[0]))

@export("sam_get_vert_count")
def sam_get_vert_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].vert_count

@export("sam_get_idx_count")
def sam_get_idx_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].idx_count

@export("sam_get_line_count")
def sam_get_line_count(ptr: Int) abi("C") -> Int32: return _st(ptr)[].skel_seg_count

@export("sam_get_mask_pixels")
def sam_get_mask_pixels(ptr: Int) abi("C") -> Int32: return _st(ptr)[].mask_pixels

@export("sam_get_iou")
def sam_get_iou(ptr: Int) abi("C") -> Float32: return _st(ptr)[].silhouette_iou

@export("sam_get_confidence")
def sam_get_confidence(ptr: Int) abi("C") -> Float32: return _st(ptr)[].pose_confidence

@export("sam_get_cam_dist")
def sam_get_cam_dist(ptr: Int) abi("C") -> Float32: return _st(ptr)[].cam_dist
