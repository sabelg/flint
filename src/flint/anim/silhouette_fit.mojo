"""Skeleton-Free Silhouette Fitting, Visual Hull Seeding & Auto Foot-Lock (`flint.anim.silhouette_fit`).

100% Pure Mojo 1.2 (zero neural weights, works on humanoids, quadrupeds & arbitrary rigs):
  - `extract_silhouette_mask`: Bilinear 4-corner background modeling + chroma-aware cast
    shadow suppression (`shadow_suppress`, `shadow_chroma`).
  - `calibrate_panel_camera`: Coarse-to-fine coordinate descent aligning `(cx, cy, scale, yaw_deg)`
    against a reference frame silhouette by maximizing IoU.
  - `build_visual_hull`: Multi-view 3D voxel visual-hull carving returning occupied voxel count
    and per-Y-slice 3D centroids for skeleton-free limb IK seeding.
  - `fit_chain_to_silhouette`: Projects an articulated 3D joint chain as 2D capsules and
    optimizes joint angles to match target silhouette masks.
  - `detect_and_lock_feet`: Automatic stance-interval detection & world-space foot pinning.
"""
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from flint.core.math import Vec2, Vec3


struct OrthoPanelCamera(Copyable, ImplicitlyCopyable, Movable):
    """Orthographic panel camera for multi-view silhouette calibration & visual hull carving."""

    var yaw_deg: Float32
    var pitch_deg: Float32
    var cx: Float32
    var cy: Float32
    var scale: Float32
    var width: Int
    var height: Int

    def __init__(
        out self,
        yaw_deg: Float32 = 0.0,
        pitch_deg: Float32 = 0.0,
        cx: Float32 = 32.0,
        cy: Float32 = 32.0,
        scale: Float32 = 24.0,
        width: Int = 64,
        height: Int = 64,
    ):
        self.yaw_deg = yaw_deg
        self.pitch_deg = pitch_deg
        self.cx = cx
        self.cy = cy
        self.scale = scale
        self.width = width
        self.height = height

    def project(self, p: Vec3) -> Vec2:
        comptime DEG = Float32(0.0174532925)
        var ry = self.yaw_deg * DEG
        var rp = self.pitch_deg * DEG
        var cy_r = cos(ry)
        var sy_r = sin(ry)
        var cp_r = cos(rp)
        var sp_r = sin(rp)
        # Rotate around Y then X
        var x1 = p.x * cy_r + p.z * sy_r
        var z1 = -p.x * sy_r + p.z * cy_r
        var y2 = p.y * cp_r - z1 * sp_r
        return Vec2(self.cx + x1 * self.scale, self.cy - y2 * self.scale)


def extract_silhouette_mask(
    rgba: List[UInt8],
    w: Int,
    h: Int,
    bg_threshold: Float32 = 28.0,
    shadow_suppress: Bool = True,
    shadow_chroma: Float32 = 16.0,
) -> List[UInt8]:
    """Bilinear 4-corner background subtraction with chroma-aware shadow suppression."""
    var mask = List[UInt8](length=w * h, fill=UInt8(0))
    if w < 2 or h < 2 or len(rgba) < w * h * 4:
        return mask^

    # Sample 4 corners as bilinear background model
    var c00_r = Float32(rgba[0]); var c00_g = Float32(rgba[1]); var c00_b = Float32(rgba[2])
    var i10 = (w - 1) * 4
    var c10_r = Float32(rgba[i10]); var c10_g = Float32(rgba[i10 + 1]); var c10_b = Float32(rgba[i10 + 2])
    var i01 = (h - 1) * w * 4
    var c01_r = Float32(rgba[i01]); var c01_g = Float32(rgba[i01 + 1]); var c01_b = Float32(rgba[i01 + 2])
    var i11 = ((h - 1) * w + (w - 1)) * 4
    var c11_r = Float32(rgba[i11]); var c11_g = Float32(rgba[i11 + 1]); var c11_b = Float32(rgba[i11 + 2])

    var inv_w = Float32(1.0) / Float32(w - 1)
    var inv_h = Float32(1.0) / Float32(h - 1)

    for y in range(h):
        var v = Float32(y) * inv_h
        for x in range(w):
            var u = Float32(x) * inv_w
            var br = (c00_r * (1.0 - u) + c10_r * u) * (1.0 - v) + (c01_r * (1.0 - u) + c11_r * u) * v
            var bg = (c00_g * (1.0 - u) + c10_g * u) * (1.0 - v) + (c01_g * (1.0 - u) + c11_g * u) * v
            var bb = (c00_b * (1.0 - u) + c10_b * u) * (1.0 - v) + (c01_b * (1.0 - u) + c11_b * u) * v

            var p = (y * w + x) * 4
            var pr = Float32(rgba[p])
            var pg = Float32(rgba[p + 1])
            var pb = Float32(rgba[p + 2])

            var dr = pr - br
            var dg = pg - bg
            var db = pb - bb
            var dist = sqrt(dr * dr + dg * dg + db * db)
            if dist <= bg_threshold:
                continue

            if shadow_suppress:
                # Cast shadows darken background proportionally while preserving chromaticity
                var bg_lum = max(Float32(1.0), br + bg + bb)
                var p_lum = pr + pg + pb
                var lum_ratio = p_lum / bg_lum
                if lum_ratio > Float32(0.28) and lum_ratio < Float32(0.96):
                    var sr = br * lum_ratio
                    var sg = bg * lum_ratio
                    var sb = bb * lum_ratio
                    var c_err = sqrt((pr - sr) * (pr - sr) + (pg - sg) * (pg - sg) + (pb - sb) * (pb - sb))
                    if c_err < shadow_chroma:
                        continue

            mask[y * w + x] = UInt8(255)
    return mask^


def rasterize_capsule_chain(
    joints: List[Vec3], radii: List[Float32], cam: OrthoPanelCamera
) -> List[UInt8]:
    """Rasterizes a 3D bone chain as 2D projected capsules into a binary silhouette mask."""
    var w = cam.width
    var h = cam.height
    var mask = List[UInt8](length=w * h, fill=UInt8(0))
    var n = len(joints)
    if n < 2 or len(radii) < n - 1:
        return mask^

    for s in range(n - 1):
        var a = cam.project(joints[s])
        var b = cam.project(joints[s + 1])
        var rad = max(Float32(1.0), radii[s] * cam.scale)
        var rad2 = rad * rad
        var min_x = max(0, Int(min(a.x, b.x) - rad - Float32(1.0)))
        var max_x = min(w - 1, Int(max(a.x, b.x) + rad + Float32(1.0)))
        var min_y = max(0, Int(min(a.y, b.y) - rad - Float32(1.0)))
        var max_y = min(h - 1, Int(max(a.y, b.y) + rad + Float32(1.0)))
        var abx = b.x - a.x
        var aby = b.y - a.y
        var ab2 = max(Float32(1.0e-6), abx * abx + aby * aby)
        for y in range(min_y, max_y + 1):
            var py = Float32(y) + Float32(0.5)
            for x in range(min_x, max_x + 1):
                var px = Float32(x) + Float32(0.5)
                var t = max(Float32(0.0), min(Float32(1.0), ((px - a.x) * abx + (py - a.y) * aby) / ab2))
                var cx = a.x + abx * t
                var cy = a.y + aby * t
                var dx = px - cx
                var dy = py - cy
                if dx * dx + dy * dy <= rad2:
                    mask[y * w + x] = UInt8(255)
    return mask^


def mask_iou(a: List[UInt8], b: List[UInt8]) -> Float32:
    var n = min(len(a), len(b))
    var inter = 0
    var union_count = 0
    for i in range(n):
        var va = a[i] != UInt8(0)
        var vb = b[i] != UInt8(0)
        if va and vb:
            inter += 1
            union_count += 1
        elif va or vb:
            union_count += 1
    if union_count == 0:
        return Float32(1.0)
    return Float32(inter) / Float32(union_count)


def calibrate_panel_camera(
    rest_joints: List[Vec3],
    radii: List[Float32],
    target_mask: List[UInt8],
    init_cam: OrthoPanelCamera,
    iters: Int = 4,
) -> Tuple[OrthoPanelCamera, Float32]:
    """Coarse-to-fine coordinate descent calibrating `(cx, cy, scale, yaw_deg)` on frame f0."""
    var best_cam = init_cam
    var best_iou = mask_iou(rasterize_capsule_chain(rest_joints, radii, best_cam), target_mask)
    var step_xy = Float32(6.0)
    var step_s = max(Float32(2.0), init_cam.scale * Float32(0.25))
    var step_yaw = Float32(12.0)

    for _ in range(max(1, iters)):
        var improved = True
        var pass_cap = 0
        while improved and pass_cap < 6:
            improved = False
            pass_cap += 1
            for param in range(4):
                for sgn in range(2):
                    var dir = Float32(-1.0) if sgn == 0 else Float32(1.0)
                    var cand = best_cam
                    if param == 0:
                        cand.cx += dir * step_xy
                    elif param == 1:
                        cand.cy += dir * step_xy
                    elif param == 2:
                        cand.scale = max(Float32(4.0), cand.scale + dir * step_s)
                    else:
                        cand.yaw_deg += dir * step_yaw
                    var sc = mask_iou(rasterize_capsule_chain(rest_joints, radii, cand), target_mask)
                    if sc > best_iou + Float32(1.0e-4):
                        best_iou = sc
                        best_cam = cand
                        improved = True
        step_xy *= Float32(0.5)
        step_s *= Float32(0.5)
        step_yaw *= Float32(0.5)
    return (best_cam, best_iou)


struct VisualHullResult(Copyable, Movable):
    var resolution: Int
    var occupied_voxels: Int
    var slice_centroids: List[Vec3]
    var bbox_min: Vec3
    var bbox_max: Vec3

    def __init__(out self):
        self.resolution = 0
        self.occupied_voxels = 0
        self.slice_centroids = List[Vec3]()
        self.bbox_min = Vec3()
        self.bbox_max = Vec3()


def build_visual_hull(
    cams: List[OrthoPanelCamera],
    masks: List[List[UInt8]],
    bounds_min: Vec3,
    bounds_max: Vec3,
    res: Int = 24,
) -> VisualHullResult:
    """Multi-view 3D Visual Hull voxel carving producing per-height-slice 3D IK seed centroids."""
    var out = VisualHullResult()
    var r = max(4, res)
    out.resolution = r
    var n_views = min(len(cams), len(masks))
    if n_views == 0:
        return out^

    var bmin = Vec3(Float32(1.0e9), Float32(1.0e9), Float32(1.0e9))
    var bmax = Vec3(Float32(-1.0e9), Float32(-1.0e9), Float32(-1.0e9))
    var size = bounds_max - bounds_min
    var inv_r = Float32(1.0) / Float32(r)

    for iy in range(r):
        var wy = bounds_min.y + (Float32(iy) + Float32(0.5)) * inv_r * size.y
        var sx = Float32(0.0)
        var sy = Float32(0.0)
        var sz = Float32(0.0)
        var scnt = 0
        for iz in range(r):
            var wz = bounds_min.z + (Float32(iz) + Float32(0.5)) * inv_r * size.z
            for ix in range(r):
                var wx = bounds_min.x + (Float32(ix) + Float32(0.5)) * inv_r * size.x
                var wp = Vec3(wx, wy, wz)
                var inside_all = True
                for vi in range(n_views):
                    var uv = cams[vi].project(wp)
                    var px = Int(uv.x)
                    var py = Int(uv.y)
                    if px < 0 or py < 0 or px >= cams[vi].width or py >= cams[vi].height:
                        inside_all = False
                        break
                    if masks[vi][py * cams[vi].width + px] == UInt8(0):
                        inside_all = False
                        break
                if inside_all:
                    out.occupied_voxels += 1
                    sx += wx; sy += wy; sz += wz; scnt += 1
                    bmin = Vec3(min(bmin.x, wx), min(bmin.y, wy), min(bmin.z, wz))
                    bmax = Vec3(max(bmax.x, wx), max(bmax.y, wy), max(bmax.z, wz))
        if scnt > 0:
            var inv_c = Float32(1.0) / Float32(scnt)
            out.slice_centroids.append(Vec3(sx * inv_c, sy * inv_c, sz * inv_c))

    if out.occupied_voxels > 0:
        out.bbox_min = bmin
        out.bbox_max = bmax
    return out^


def _eval_chain_fk(root: Vec3, lengths: List[Float32], angles_z_deg: List[Float32]) -> List[Vec3]:
    comptime DEG = Float32(0.0174532925)
    var pts = List[Vec3](capacity=len(lengths) + 1)
    pts.append(root)
    var cur = root
    var acc_ang = Float32(0.0)
    for i in range(len(lengths)):
        acc_ang += angles_z_deg[i] * DEG
        var dx = sin(acc_ang) * lengths[i]
        var dy = cos(acc_ang) * lengths[i]
        cur = Vec3(cur.x + dx, cur.y + dy, cur.z)
        pts.append(cur)
    return pts^


def fit_chain_to_silhouette(
    root: Vec3,
    lengths: List[Float32],
    radii: List[Float32],
    init_angles_deg: List[Float32],
    cam: OrthoPanelCamera,
    target_mask: List[UInt8],
    iters: Int = 5,
) -> Tuple[List[Float32], Float32]:
    """Skeleton-free silhouette-guided pose optimization on an articulated limb/tail chain."""
    var angles = init_angles_deg.copy()
    var best_iou = mask_iou(rasterize_capsule_chain(_eval_chain_fk(root, lengths, angles), radii, cam), target_mask)
    var step = Float32(20.0)
    for _ in range(max(1, iters)):
        var improved = True
        var iteration_guard = 0
        while improved and iteration_guard < 8:
            improved = False
            iteration_guard += 1
            for j in range(len(angles)):
                for sgn in range(2):
                    var d = -step if sgn == 0 else step
                    var old_a = angles[j]
                    angles[j] = old_a + d
                    var iou = mask_iou(
                        rasterize_capsule_chain(_eval_chain_fk(root, lengths, angles), radii, cam),
                        target_mask,
                    )
                    if iou > best_iou + Float32(1.0e-4):
                        best_iou = iou
                        improved = True
                    else:
                        angles[j] = old_a
        step *= Float32(0.5)
    return (angles^, best_iou)


def detect_and_lock_feet(
    positions: List[Vec3],
    fps: Float32,
    floor_y: Float32 = 0.0,
    height_thresh_m: Float32 = 0.05,
    speed_thresh_mps: Float32 = 0.25,
) -> Tuple[List[Vec3], Int]:
    """Detects planted stance intervals and pins horizontal X/Z drift + floor contact."""
    var n = len(positions)
    var out = positions.copy()
    if n < 2 or fps <= Float32(0.0):
        return (out^, 0)

    var dt = Float32(1.0) / fps
    var planted = List[Bool](length=n, fill=False)
    for i in range(n):
        var h_ok = (positions[i].y - floor_y) <= height_thresh_m
        var spd = Float32(0.0)
        if i > 0:
            var d = positions[i] - positions[i - 1]
            spd = sqrt(d.x * d.x + d.z * d.z) / dt
        planted[i] = h_ok and spd <= speed_thresh_mps

    var locked_frames = 0
    var i = 0
    while i < n:
        if not planted[i]:
            i += 1
            continue
        var start = i
        while i < n and planted[i]:
            i += 1
        var end = i
        # Pin entire planted interval to its mean X/Z and clamp Y >= floor_y
        var mx = Float32(0.0)
        var mz = Float32(0.0)
        for k in range(start, end):
            mx += positions[k].x
            mz += positions[k].z
        var inv = Float32(1.0) / Float32(end - start)
        mx *= inv
        mz *= inv
        for k in range(start, end):
            out[k] = Vec3(mx, max(floor_y, positions[k].y), mz)
            locked_frames += 1
    return (out^, locked_frames)
