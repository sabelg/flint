"""Photo-to-Code Inverse Rendering & First-Person Walk-Clearance Toolkit (`flint.render.unrender_fit`).

100% Pure Mojo 1.2 (MIT-adapted pure-math inverse-rendering tools inspired by `chingswy/unrender`,
zero Blender/Python/external deps):
  1. Vanishing-Point Camera & Projection Solver (`solve_camera_from_vanishing_points`,
     `project_world_to_pixel`, `unproject_pixel_at_depth`)
  2. Spatial Residual Ranker & Patch Diagnostics (`rank_image_residuals`)
  3. Non-Negative Linear Light-Basis Solver (`fit_light_basis_nnls`)
  4. Beer-Lambert Atmospheric Aerial-Perspective Extinction Fitter (`fit_aerial_extinction`)
  5. First-Person Walk-Clearance Auditor (`audit_walk_clearance`)
"""
from std.collections import List
from std.math import abs, atan, atan2, cos, exp, log, max, min, sin, sqrt, tan
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.render.qa_score import score_hdr_flip_and_chamfer


# ---------------------------------------------------------------------------
# 1. Vanishing-Point Camera & Perspective Project / Unproject Solver
# ---------------------------------------------------------------------------


struct Line2D(Copyable, ImplicitlyCopyable, Movable):
    var a: Vec2
    var b: Vec2

    def __init__(out self, a: Vec2 = Vec2(), b: Vec2 = Vec2()):
        self.a = a
        self.b = b


struct UnrenderCamera(Copyable, ImplicitlyCopyable, Movable):
    var width: Int
    var height: Int
    var focal_px: Float32
    var fov_y_deg: Float32
    var eye: Vec3
    var yaw_deg: Float32
    var pitch_deg: Float32
    var roll_deg: Float32

    def __init__(
        out self,
        width: Int = 1280,
        height: Int = 720,
        fov_y_deg: Float32 = 50.0,
        eye: Vec3 = Vec3(0.0, 1.7, 0.0),
        yaw_deg: Float32 = 0.0,
        pitch_deg: Float32 = 0.0,
        roll_deg: Float32 = 0.0,
    ):
        self.width = width
        self.height = height
        self.fov_y_deg = fov_y_deg
        comptime DEG = Float32(0.0174532925)
        self.focal_px = (Float32(height) * Float32(0.5)) / max(Float32(1.0e-5), tan(fov_y_deg * Float32(0.5) * DEG))
        self.eye = eye
        self.yaw_deg = yaw_deg
        self.pitch_deg = pitch_deg
        self.roll_deg = roll_deg

    def basis(self) -> Tuple[Vec3, Vec3, Vec3]:
        """Returns orthonormal `(right, up, forward)` world basis (right-handed, -Z forward at yaw=0)."""
        comptime DEG = Float32(0.0174532925)
        var y = self.yaw_deg * DEG
        var p = self.pitch_deg * DEG
        var r = self.roll_deg * DEG
        var cy = cos(y); var sy = sin(y)
        var cp = cos(p); var sp = sin(p)
        var fwd = Vec3(sy * cp, sp, -cy * cp).normalized()
        var world_up = Vec3(0.0, 1.0, 0.0)
        var right0 = fwd.cross(world_up).normalized()
        if right0.length_squared() < Float32(1.0e-5):
            right0 = Vec3(1.0, 0.0, 0.0)
        var up0 = right0.cross(fwd).normalized()
        var cr = cos(r); var sr = sin(r)
        var right = (right0 * cr + up0 * sr).normalized()
        var up = (up0 * cr - right0 * sr).normalized()
        return (right, up, fwd)


def intersect_lines_2d(l1: Line2D, l2: Line2D) -> Tuple[Bool, Vec2]:
    """Exact 2D line intersection returning `(valid, point)`."""
    var d1 = l1.b - l1.a
    var d2 = l2.b - l2.a
    var den = d1.x * d2.y - d1.y * d2.x
    if abs(den) < Float32(1.0e-6):
        return (False, Vec2())
    var diff = l2.a - l1.a
    var t = (diff.x * d2.y - diff.y * d2.x) / den
    return (True, l1.a + d1 * t)


def solve_camera_from_vanishing_points(
    vp1: Vec2, vp2: Vec2, width: Int, height: Int
) -> Tuple[Bool, UnrenderCamera]:
    """Solves exact pinhole focal length, vertical FOV, pitch & roll from two orthogonal
    horizontal vanishing points `(vp1, vp2)` in pixel coordinates."""
    var cam = UnrenderCamera(width=width, height=height)
    var cx = Float32(width) * Float32(0.5)
    var cy = Float32(height) * Float32(0.5)
    var u1 = Vec2(vp1.x - cx, vp1.y - cy)
    var u2 = Vec2(vp2.x - cx, vp2.y - cy)
    var f2 = -(u1.x * u2.x + u1.y * u2.y)
    if f2 <= Float32(1.0):
        return (False, cam)

    comptime RAD2DEG = Float32(57.2957795)
    var f = sqrt(f2)
    cam.focal_px = f
    cam.fov_y_deg = Float32(2.0) * atan(Float32(height) * Float32(0.5) / f) * RAD2DEG

    # Horizon line connects vp1 -> vp2; roll = slope of horizon, pitch = signed offset of horizon from center
    var hdir = vp2 - vp1
    if hdir.x < Float32(0.0):
        hdir = Vec2(-hdir.x, -hdir.y)
    var hlen = max(Float32(1.0e-5), hdir.length())
    cam.roll_deg = atan2(hdir.y, hdir.x) * RAD2DEG

    # Signed perpendicular distance from image center to horizon line (positive -> horizon above center -> pitched down)
    var nx = -hdir.y / hlen
    var ny = hdir.x / hlen
    var signed_h_off = (vp1.x - cx) * nx + (vp1.y - cy) * ny
    # Pixel y increases downward; if horizon is below center (vp.y > cy), camera pitches UP (+pitch)
    cam.pitch_deg = atan(signed_h_off / f) * RAD2DEG
    return (True, cam)


def project_world_to_pixel(cam: UnrenderCamera, world_p: Vec3) -> Tuple[Bool, Vec2, Float32]:
    """Projects a 3D world point to `(in_front, pixel_xy, depth_m)`."""
    var basis = cam.basis()
    var d = world_p - cam.eye
    var z = d.dot(basis[2])
    if z <= Float32(1.0e-5):
        return (False, Vec2(), z)
    var x = d.dot(basis[0])
    var y = d.dot(basis[1])
    var px = Float32(cam.width) * Float32(0.5) + (x / z) * cam.focal_px
    var py = Float32(cam.height) * Float32(0.5) - (y / z) * cam.focal_px
    return (True, Vec2(px, py), z)


def unproject_pixel_at_depth(cam: UnrenderCamera, pixel: Vec2, depth_m: Float32) -> Vec3:
    """Exact inverse of `project_world_to_pixel` at metric forward depth `depth_m`."""
    var basis = cam.basis()
    var nx = (pixel.x - Float32(cam.width) * Float32(0.5)) / max(Float32(1.0e-5), cam.focal_px)
    var ny = (Float32(cam.height) * Float32(0.5) - pixel.y) / max(Float32(1.0e-5), cam.focal_px)
    return cam.eye + basis[0] * (nx * depth_m) + basis[1] * (ny * depth_m) + basis[2] * depth_m


# ---------------------------------------------------------------------------
# 2. Spatial Residual Ranker & Patch Diagnostics
# ---------------------------------------------------------------------------


struct PatchResidual(Copyable, Movable):
    var row: Int
    var col: Int
    var rmse: Float32
    var delta_luma: Float32  # actual - reference (>0 too bright, <0 too dark)
    var delta_r: Float32
    var delta_g: Float32
    var delta_b: Float32
    var diagnosis: String

    def __init__(out self):
        self.row = 0
        self.col = 0
        self.rmse = 0.0
        self.delta_luma = 0.0
        self.delta_r = 0.0
        self.delta_g = 0.0
        self.delta_b = 0.0
        self.diagnosis = "match"

    def to_json(self) -> String:
        return (
            "{\"cell\":["
            + String(self.row)
            + ","
            + String(self.col)
            + "],\"rmse\":"
            + String(self.rmse)
            + ",\"d_luma\":"
            + String(self.delta_luma)
            + ",\"d_rgb\":["
            + String(self.delta_r)
            + ","
            + String(self.delta_g)
            + ","
            + String(self.delta_b)
            + "],\"diagnosis\":"
            + json_quote(self.diagnosis)
            + "}"
        )


struct ResidualReport(Copyable, Movable):
    var global_rmse: Float32
    var global_delta_luma: Float32
    var ranked_patches: List[PatchResidual]

    def __init__(out self):
        self.global_rmse = 0.0
        self.global_delta_luma = 0.0
        self.ranked_patches = List[PatchResidual]()

    def to_json(self, top_k: Int = 5) -> String:
        var k = min(max(1, top_k), len(self.ranked_patches))
        var s = (
            "{\"global_rmse\":"
            + String(self.global_rmse)
            + ",\"global_d_luma\":"
            + String(self.global_delta_luma)
            + ",\"worst_patches\":["
        )
        for i in range(k):
            if i > 0:
                s += ","
            s += self.ranked_patches[i].to_json()
        s += "]}"
        return s^


def rank_image_residuals(
    actual_rgba: List[UInt8],
    ref_rgba: List[UInt8],
    width: Int,
    height: Int,
    grid_x: Int = 4,
    grid_y: Int = 4,
) -> ResidualReport:
    """Ranks `grid_x x grid_y` spatial patches by worst RGB RMSE and emits actionable color/luma diagnoses."""
    var rep = ResidualReport()
    if width <= 0 or height <= 0 or len(actual_rgba) < width * height * 4 or len(ref_rgba) < width * height * 4:
        return rep^

    var gx = max(1, grid_x)
    var gy = max(1, grid_y)
    var g_sq = Float64(0.0)
    var g_dl = Float64(0.0)
    var g_cnt = 0

    for row in range(gy):
        var y0 = (row * height) // gy
        var y1 = ((row + 1) * height) // gy
        for col in range(gx):
            var x0 = (col * width) // gx
            var x1 = ((col + 1) * width) // gx
            var sq = Float64(0.0)
            var dr = Float64(0.0); var dg = Float64(0.0); var db = Float64(0.0)
            var dl = Float64(0.0)
            var cnt = 0
            for y in range(y0, y1):
                for x in range(x0, x1):
                    var b = (y * width + x) * 4
                    var ar = Float64(actual_rgba[b]) / 255.0
                    var ag = Float64(actual_rgba[b + 1]) / 255.0
                    var ab = Float64(actual_rgba[b + 2]) / 255.0
                    var rr = Float64(ref_rgba[b]) / 255.0
                    var rg = Float64(ref_rgba[b + 1]) / 255.0
                    var rb = Float64(ref_rgba[b + 2]) / 255.0
                    var er = ar - rr; var eg = ag - rg; var eb = ab - rb
                    sq += (er * er + eg * eg + eb * eb) / 3.0
                    dr += er; dg += eg; db += eb
                    var al = 0.2126 * ar + 0.7152 * ag + 0.0722 * ab
                    var rl = 0.2126 * rr + 0.7152 * rg + 0.0722 * rb
                    dl += al - rl
                    cnt += 1
            if cnt == 0:
                continue
            g_sq += sq
            g_dl += dl
            g_cnt += cnt
            var pr = PatchResidual()
            pr.row = row
            pr.col = col
            pr.rmse = Float32(sqrt(sq / Float64(cnt)))
            pr.delta_luma = Float32(dl / Float64(cnt))
            pr.delta_r = Float32(dr / Float64(cnt))
            pr.delta_g = Float32(dg / Float64(cnt))
            pr.delta_b = Float32(db / Float64(cnt))
            if pr.rmse < Float32(0.02):
                pr.diagnosis = "match"
            elif pr.delta_luma < Float32(-0.08):
                pr.diagnosis = "too_dark"
            elif pr.delta_luma > Float32(0.08):
                pr.diagnosis = "too_bright"
            elif (pr.delta_r - pr.delta_b) > Float32(0.08):
                pr.diagnosis = "too_warm"
            elif (pr.delta_b - pr.delta_r) > Float32(0.08):
                pr.diagnosis = "too_cool"
            else:
                pr.diagnosis = "edge_or_detail_mismatch"
            rep.ranked_patches.append(pr^)

    if g_cnt > 0:
        rep.global_rmse = Float32(sqrt(g_sq / Float64(g_cnt)))
        rep.global_delta_luma = Float32(g_dl / Float64(g_cnt))

    # Insertion-sort patches descending by RMSE
    var n = len(rep.ranked_patches)
    for i in range(1, n):
        var key = rep.ranked_patches[i].copy()
        var j = i - 1
        while j >= 0 and rep.ranked_patches[j].rmse < key.rmse:
            rep.ranked_patches[j + 1] = rep.ranked_patches[j].copy()
            j -= 1
        rep.ranked_patches[j + 1] = key^
    return rep^


# ---------------------------------------------------------------------------
# 3. Non-Negative Linear Light-Basis Solver (NNLS)
# ---------------------------------------------------------------------------


struct LightBasisFit(Copyable, Movable):
    var weights: List[Float32]
    var residual_rmse: Float32

    def __init__(out self):
        self.weights = List[Float32]()
        self.residual_rmse = 0.0


def fit_light_basis_nnls(
    basis_renders: List[List[Float32]],
    target_linear: List[Float32],
    iters: Int = 64,
) -> LightBasisFit:
    """Fits non-negative light intensities `w_k >= 0` minimizing `|| sum_k w_k * B_k - target ||^2`
    via coordinate descent on the `K x K` normal equations `G * w = rhs`."""
    var out = LightBasisFit()
    var k = len(basis_renders)
    var m = len(target_linear)
    if k == 0 or m == 0:
        return out^

    # Build Gram matrix G[i, j] = B_i . B_j and rhs[i] = B_i . target
    var gram = List[Float64](length=k * k, fill=0.0)
    var rhs = List[Float64](length=k, fill=0.0)
    for i in range(k):
        var ri = Float64(0.0)
        for p in range(m):
            ri += Float64(basis_renders[i][p]) * Float64(target_linear[p])
        rhs[i] = ri
        for j in range(i, k):
            var g = Float64(0.0)
            for p in range(m):
                g += Float64(basis_renders[i][p]) * Float64(basis_renders[j][p])
            gram[i * k + j] = g
            gram[j * k + i] = g

    var w = List[Float64](length=k, fill=0.0)
    for _ in range(max(8, iters)):
        for i in range(k):
            var diag = gram[i * k + i]
            if diag <= 1.0e-12:
                w[i] = 0.0
                continue
            var num = rhs[i]
            for j in range(k):
                if j != i:
                    num -= gram[i * k + j] * w[j]
            var wi = num / diag
            w[i] = wi if wi > 0.0 else 0.0

    for i in range(k):
        out.weights.append(Float32(w[i]))

    var sq = Float64(0.0)
    for p in range(m):
        var pred = Float64(0.0)
        for i in range(k):
            pred += w[i] * Float64(basis_renders[i][p])
        var diff = pred - Float64(target_linear[p])
        sq += diff * diff
    out.residual_rmse = Float32(sqrt(sq / Float64(m)))
    return out^


# ---------------------------------------------------------------------------
# 4. Beer-Lambert Atmospheric Aerial-Perspective Extinction Fitter
# ---------------------------------------------------------------------------


struct AtmosphereFit(Copyable, ImplicitlyCopyable, Movable):
    var extinction_beta: Float32  # inverse meters (m^-1)
    var airlight_rgb: Vec3

    def __init__(out self, extinction_beta: Float32 = 0.0, airlight_rgb: Vec3 = Vec3(0.8, 0.85, 0.92)):
        self.extinction_beta = extinction_beta
        self.airlight_rgb = airlight_rgb


def fit_aerial_extinction(
    dist_near_m: Float32,
    contrast_near: Float32,
    dist_far_m: Float32,
    contrast_far: Float32,
    airlight_rgb: Vec3 = Vec3(0.82, 0.88, 0.94),
) -> AtmosphereFit:
    """Fits Beer-Lambert atmospheric extinction `beta` (m^-1) from near/far contrast decay."""
    var dd = dist_far_m - dist_near_m
    if dd <= Float32(1.0e-4) or contrast_near <= Float32(1.0e-5) or contrast_far <= Float32(1.0e-5):
        return AtmosphereFit(Float32(0.0), airlight_rgb)
    var ratio = min(Float32(0.9999), max(Float32(1.0e-5), contrast_far / contrast_near))
    var beta = max(Float32(0.0), -log(ratio) / dd)
    return AtmosphereFit(beta, airlight_rgb)


def apply_aerial_perspective(surface_rgb: Vec3, fit: AtmosphereFit, distance_m: Float32) -> Vec3:
    var trans = exp(-fit.extinction_beta * max(Float32(0.0), distance_m))
    return surface_rgb * trans + fit.airlight_rgb * (Float32(1.0) - trans)


# ---------------------------------------------------------------------------
# 5. First-Person Walk-Clearance Auditor (Corridor & Headroom Cylinder Sweep)
# ---------------------------------------------------------------------------


struct WalkClearanceConfig(Copyable, ImplicitlyCopyable, Movable):
    var body_radius_m: Float32
    var foot_clearance_m: Float32
    var headroom_m: Float32
    var sample_step_m: Float32

    def __init__(
        out self,
        body_radius_m: Float32 = 0.35,
        foot_clearance_m: Float32 = 0.20,
        headroom_m: Float32 = 1.85,
        sample_step_m: Float32 = 0.35,
    ):
        self.body_radius_m = body_radius_m
        self.foot_clearance_m = foot_clearance_m
        self.headroom_m = headroom_m
        self.sample_step_m = sample_step_m


struct WalkSnag(Copyable, Movable):
    var waypoint_index: Int
    var position: Vec3
    var obstacle_name: String
    var reason: String  # "low_headroom" | "corridor_pinch"
    var clearance_m: Float32

    def __init__(
        out self,
        waypoint_index: Int = 0,
        position: Vec3 = Vec3(),
        obstacle_name: String = "",
        reason: String = "",
        clearance_m: Float32 = 0.0,
    ):
        self.waypoint_index = waypoint_index
        self.position = position
        self.obstacle_name = obstacle_name
        self.reason = reason
        self.clearance_m = clearance_m

    def to_json(self) -> String:
        return (
            "{\"wp\":"
            + String(self.waypoint_index)
            + ",\"pos\":["
            + String(self.position.x)
            + ","
            + String(self.position.y)
            + ","
            + String(self.position.z)
            + "],\"obstacle\":"
            + json_quote(self.obstacle_name)
            + ",\"reason\":"
            + json_quote(self.reason)
            + ",\"clearance_m\":"
            + String(self.clearance_m)
            + "}"
        )


struct WalkClearanceReport(Copyable, Movable):
    var passed: Bool
    var samples_checked: Int
    var min_horizontal_clearance_m: Float32
    var min_headroom_m: Float32
    var snags: List[WalkSnag]

    def __init__(out self):
        self.passed = True
        self.samples_checked = 0
        self.min_horizontal_clearance_m = 100.0
        self.min_headroom_m = 100.0
        self.snags = List[WalkSnag]()

    def to_json(self, compact: Bool = True) -> String:
        if compact and self.passed:
            return (
                "{\"pass\":true,\"samples\":"
                + String(self.samples_checked)
                + ",\"min_horiz_m\":"
                + String(self.min_horizontal_clearance_m)
                + ",\"min_headroom_m\":"
                + String(self.min_headroom_m)
                + "}"
            )
        var s = (
            "{\"pass\":"
            + ("true" if self.passed else "false")
            + ",\"samples\":"
            + String(self.samples_checked)
            + ",\"min_horiz_m\":"
            + String(self.min_horizontal_clearance_m)
            + ",\"min_headroom_m\":"
            + String(self.min_headroom_m)
            + ",\"snags\":["
        )
        for i in range(len(self.snags)):
            if i > 0:
                s += ","
            s += self.snags[i].to_json()
        s += "]}"
        return s^


def _tri_aabb_intersects_cyl(
    a: Vec3, b: Vec3, c: Vec3, cx: Float32, cz: Float32, y_lo: Float32, y_hi: Float32, rad: Float32
) -> Tuple[Bool, Float32, Float32]:
    """Conservative + exact vertical/radial overlap check between triangle `(a, b, c)` and
    walk cylinder centered at `(cx, [y_lo..y_hi], cz)` of radius `rad`.
    Returns `(hit, horiz_dist, lowest_y_above_foot)`."""
    var t_min_y = min(a.y, min(b.y, c.y))
    var t_max_y = max(a.y, max(b.y, c.y))
    if t_max_y < y_lo or t_min_y > y_hi:
        return (False, Float32(100.0), Float32(100.0))

    var t_min_x = min(a.x, min(b.x, c.x))
    var t_max_x = max(a.x, max(b.x, c.x))
    var t_min_z = min(a.z, min(b.z, c.z))
    var t_max_z = max(a.z, max(b.z, c.z))
    var dx = Float32(0.0)
    if cx < t_min_x:
        dx = t_min_x - cx
    elif cx > t_max_x:
        dx = cx - t_max_x
    var dz = Float32(0.0)
    if cz < t_min_z:
        dz = t_min_z - cz
    elif cz > t_max_z:
        dz = cz - t_max_z
    var hdist = sqrt(dx * dx + dz * dz)
    if hdist >= rad:
        return (False, hdist, Float32(100.0))
    return (True, hdist, t_min_y)


def audit_walk_clearance(
    waypoints_floor: List[Vec3],
    obstacles: List[NativeMesh],
    obstacle_names: List[String],
    cfg: WalkClearanceConfig = WalkClearanceConfig(),
) -> WalkClearanceReport:
    """Sweeps a first-person human cylinder along `waypoints_floor` (`y` = floor height) and
    flags any overhead `low_headroom` lintels or horizontal `corridor_pinch` obstructions."""
    var rep = WalkClearanceReport()
    var n_wp = len(waypoints_floor)
    var n_obs = min(len(obstacles), len(obstacle_names))
    if n_wp == 0:
        return rep^

    var seg_count = max(1, n_wp - 1)
    for si in range(seg_count):
        var p0 = waypoints_floor[si]
        var p1 = waypoints_floor[si + 1] if (si + 1) < n_wp else p0
        var span = (p1 - p0).length()
        var steps = max(1, Int(span / max(Float32(0.05), cfg.sample_step_m)) + 1)
        for k in range(steps + 1):
            if si > 0 and k == 0:
                continue
            var t = Float32(k) / Float32(steps)
            var p = p0 + (p1 - p0) * t
            rep.samples_checked += 1

            var y_lo = p.y + cfg.foot_clearance_m
            var y_hi = p.y + cfg.headroom_m

            for oi in range(n_obs):
                ref m = obstacles[oi]
                var fc = len(m.indices) // 3
                var hit_obs = False
                var worst_h = Float32(100.0)
                var worst_head = Float32(100.0)
                for f in range(fc):
                    var i0 = m.indices[f * 3]; var i1 = m.indices[f * 3 + 1]; var i2 = m.indices[f * 3 + 2]
                    var a = Vec3(m.positions[i0 * 3], m.positions[i0 * 3 + 1], m.positions[i0 * 3 + 2])
                    var b = Vec3(m.positions[i1 * 3], m.positions[i1 * 3 + 1], m.positions[i1 * 3 + 2])
                    var c = Vec3(m.positions[i2 * 3], m.positions[i2 * 3 + 1], m.positions[i2 * 3 + 2])
                    var chk = _tri_aabb_intersects_cyl(a, b, c, p.x, p.z, y_lo, y_hi, cfg.body_radius_m)
                    if chk[0]:
                        hit_obs = True
                        if chk[1] < worst_h:
                            worst_h = chk[1]
                        var head_h = chk[2] - p.y
                        if head_h < worst_head:
                            worst_head = head_h
                if hit_obs:
                    rep.passed = False
                    if worst_h < rep.min_horizontal_clearance_m:
                        rep.min_horizontal_clearance_m = worst_h
                    if worst_head < rep.min_headroom_m:
                        rep.min_headroom_m = worst_head
                    var is_headroom = worst_head > cfg.foot_clearance_m + Float32(0.85)
                    var reason = String("low_headroom") if is_headroom else String("corridor_pinch")
                    var clr = worst_head if is_headroom else worst_h
                    rep.snags.append(WalkSnag(si, p, obstacle_names[oi], reason, clr))
                    break

    return rep^


# ---------------------------------------------------------------------------
# 6. Automated RANSAC Vanishing-Point Extraction & 6-DoF PnP Camera Pose Solver
# ---------------------------------------------------------------------------


def _line_point_dist(l: Line2D, p: Vec2) -> Float32:
    var d = l.b - l.a
    var ln = d.length()
    if ln < Float32(1.0e-5):
        return (p - l.a).length()
    return abs(d.x * (l.a.y - p.y) - (l.a.x - p.x) * d.y) / ln


def extract_vanishing_points_ransac(
    lines: List[Line2D],
    inlier_thresh_px: Float32 = Float32(3.5),
) -> Tuple[Bool, Vec2, Vec2]:
    """Automatically clusters 2D line segments into two dominant vanishing points via consensus voting."""
    var n = len(lines)
    if n < 4:
        return (False, Vec2(), Vec2())

    var best_vp1 = Vec2()
    var best_score1 = -1
    var best_inliers1 = List[Bool](length=n, fill=False)

    for i in range(n):
        for j in range(i + 1, n):
            var inter = intersect_lines_2d(lines[i], lines[j])
            if not inter[0]:
                continue
            var cand = inter[1]
            var cnt = 0
            for k in range(n):
                if _line_point_dist(lines[k], cand) <= inlier_thresh_px:
                    cnt += 1
            if cnt > best_score1:
                best_score1 = cnt
                best_vp1 = cand
                for k in range(n):
                    best_inliers1[k] = _line_point_dist(lines[k], cand) <= inlier_thresh_px

    if best_score1 < 2:
        return (False, Vec2(), Vec2())

    var best_vp2 = Vec2()
    var best_score2 = -1
    for i in range(n):
        if best_inliers1[i]:
            continue
        for j in range(i + 1, n):
            if best_inliers1[j]:
                continue
            var inter = intersect_lines_2d(lines[i], lines[j])
            if not inter[0]:
                continue
            var cand = inter[1]
            var cnt = 0
            for k in range(n):
                if not best_inliers1[k] and _line_point_dist(lines[k], cand) <= inlier_thresh_px:
                    cnt += 1
            if cnt > best_score2:
                best_score2 = cnt
                best_vp2 = cand

    if best_score2 < 2:
        return (False, best_vp1, Vec2())
    return (True, best_vp1, best_vp2)


struct PnpPoseResult(Copyable, ImplicitlyCopyable, Movable):
    """6-DoF Perspective-n-Point camera pose estimation result."""

    var camera: UnrenderCamera
    var reproj_rmse_px: Float32
    var iterations: Int
    var converged: Bool

    def __init__(out self):
        self.camera = UnrenderCamera()
        self.reproj_rmse_px = Float32(1.0e9)
        self.iterations = 0
        self.converged = False


def _solve_linear_6x6(mut a: List[Float64], mut b: List[Float64]) -> Tuple[Bool, List[Float64]]:
    """Gaussian elimination with partial pivoting for 6x6 Levenberg-Marquardt normal equations."""
    var n = 6
    var x = List[Float64](length=n, fill=0.0)
    for col in range(n):
        var piv = col
        var best = abs(a[col * n + col])
        for row in range(col + 1, n):
            var v = abs(a[row * n + col])
            if v > best:
                best = v
                piv = row
        if best < 1.0e-12:
            return (False, x^)
        if piv != col:
            for j in range(col, n):
                var tmp = a[col * n + j]
                a[col * n + j] = a[piv * n + j]
                a[piv * n + j] = tmp
            var tb = b[col]
            b[col] = b[piv]
            b[piv] = tb
        var diag = a[col * n + col]
        for row in range(col + 1, n):
            var fac = a[row * n + col] / diag
            for j in range(col, n):
                a[row * n + j] -= fac * a[col * n + j]
            b[row] -= fac * b[col]
    var r = n - 1
    while r >= 0:
        var s = b[r]
        for j in range(r + 1, n):
            s -= a[r * n + j] * x[j]
        x[r] = s / a[r * n + r]
        r -= 1
    return (True, x^)


def _pnp_reproj_rmse(cam: UnrenderCamera, pts3d: List[Vec3], pts2d: List[Vec2]) -> Float32:
    var n = len(pts3d)
    if n == 0:
        return Float32(0.0)
    var sq = Float64(0.0)
    for i in range(n):
        var proj = project_world_to_pixel(cam, pts3d[i])
        if not proj[0]:
            sq += 1.0e6
        else:
            var dx = Float64(proj[1].x - pts2d[i].x)
            var dy = Float64(proj[1].y - pts2d[i].y)
            sq += dx * dx + dy * dy
    return Float32(sqrt(sq / Float64(n)))


def _apply_pnp_delta(base: UnrenderCamera, p: List[Float64]) -> UnrenderCamera:
    var c = base
    c.eye = Vec3(Float32(p[0]), Float32(p[1]), Float32(p[2]))
    c.yaw_deg = Float32(p[3])
    c.pitch_deg = Float32(p[4])
    c.roll_deg = Float32(p[5])
    return c


def solve_pnp_6dof(
    pts3d: List[Vec3],
    pts2d: List[Vec2],
    init_cam: UnrenderCamera,
    max_iters: Int = 40,
) -> PnpPoseResult:
    """Refines 6-DoF camera pose `[eye.xyz, yaw, pitch, roll]` via Levenberg-Marquardt PnP."""
    var res = PnpPoseResult()
    res.camera = init_cam
    var n = min(len(pts3d), len(pts2d))
    if n < 4:
        return res^

    var p = List[Float64](length=6, fill=0.0)
    p[0] = Float64(init_cam.eye.x)
    p[1] = Float64(init_cam.eye.y)
    p[2] = Float64(init_cam.eye.z)
    p[3] = Float64(init_cam.yaw_deg)
    p[4] = Float64(init_cam.pitch_deg)
    p[5] = Float64(init_cam.roll_deg)

    var eps = List[Float64](length=6, fill=1.0e-3)
    eps[3] = 1.0e-2; eps[4] = 1.0e-2; eps[5] = 1.0e-2
    var lam = Float64(1.0e-2)
    var cur_cam = _apply_pnp_delta(init_cam, p)
    var cur_rmse = _pnp_reproj_rmse(cur_cam, pts3d, pts2d)

    for it in range(max(1, max_iters)):
        res.iterations = it + 1
        if cur_rmse < Float32(1.0e-3):
            res.converged = True
            break
        var jtj = List[Float64](length=36, fill=0.0)
        var jtr = List[Float64](length=6, fill=0.0)

        for i in range(n):
            var p0 = project_world_to_pixel(cur_cam, pts3d[i])
            if not p0[0]:
                continue
            var rx = Float64(p0[1].x - pts2d[i].x)
            var ry = Float64(p0[1].y - pts2d[i].y)
            var jx = List[Float64](length=6, fill=0.0)
            var jy = List[Float64](length=6, fill=0.0)
            for d in range(6):
                var pp = p.copy()
                pp[d] += eps[d]
                var p1 = project_world_to_pixel(_apply_pnp_delta(init_cam, pp), pts3d[i])
                if p1[0]:
                    jx[d] = Float64(p1[1].x - p0[1].x) / eps[d]
                    jy[d] = Float64(p1[1].y - p0[1].y) / eps[d]
            for r in range(6):
                jtr[r] -= jx[r] * rx + jy[r] * ry
                for c in range(6):
                    jtj[r * 6 + c] += jx[r] * jx[c] + jy[r] * jy[c]

        for d in range(6):
            jtj[d * 6 + d] += lam * max(1.0, jtj[d * 6 + d])

        var solved = _solve_linear_6x6(jtj, jtr)
        if not solved[0]:
            lam *= 10.0
            continue
        var step = solved[1].copy()
        var cand_p = p.copy()
        for d in range(6):
            var clamp_lim = 2.0 if d < 3 else 15.0
            var dv = max(-clamp_lim, min(clamp_lim, step[d]))
            cand_p[d] += dv
        var cand_cam = _apply_pnp_delta(init_cam, cand_p)
        var cand_rmse = _pnp_reproj_rmse(cand_cam, pts3d, pts2d)
        if cand_rmse < cur_rmse:
            p = cand_p^
            cur_cam = cand_cam
            cur_rmse = cand_rmse
            lam = max(1.0e-5, lam * 0.3)
            if cur_rmse < Float32(0.25):
                res.converged = True
        else:
            lam = min(1.0e6, lam * 5.0)

    res.camera = cur_cam
    res.reproj_rmse_px = cur_rmse
    if cur_rmse < Float32(1.0):
        res.converged = True
    return res^


# ---------------------------------------------------------------------------
# 7. Closed-Loop SPSA / Gauss-Newton Inverse-Rendering Optimizer
# ---------------------------------------------------------------------------


struct ClosedLoopSceneParams(Copyable, ImplicitlyCopyable, Movable):
    """Differentiable parametric inverse-rendering state: pose, scale, albedo, roughness & light."""

    var center_x: Float32
    var center_y: Float32
    var radius_px: Float32
    var albedo_r: Float32
    var albedo_g: Float32
    var albedo_b: Float32
    var light_intensity: Float32
    var roughness: Float32

    def __init__(
        out self,
        center_x: Float32 = 16.0,
        center_y: Float32 = 16.0,
        radius_px: Float32 = 8.0,
        albedo_r: Float32 = 0.6,
        albedo_g: Float32 = 0.5,
        albedo_b: Float32 = 0.4,
        light_intensity: Float32 = 2.0,
        roughness: Float32 = 0.35,
    ):
        self.center_x = center_x
        self.center_y = center_y
        self.radius_px = radius_px
        self.albedo_r = albedo_r
        self.albedo_g = albedo_g
        self.albedo_b = albedo_b
        self.light_intensity = light_intensity
        self.roughness = roughness


def render_parametric_sphere_hdr(
    params: ClosedLoopSceneParams, width: Int, height: Int
) -> Tuple[List[Float32], List[UInt8]]:
    """Fast analytical linear HDR PBR sphere renderer returning `(hdr_rgb, silhouette_mask)`."""
    var n = width * height
    var hdr = List[Float32](length=n * 3, fill=Float32(0.05))
    var mask = List[UInt8](length=n, fill=UInt8(0))
    var r_safe = max(Float32(1.5), params.radius_px)
    var r2 = r_safe * r_safe
    var ldir = Vec3(Float32(0.45), Float32(0.65), Float32(0.61)).normalized()
    var vdir = Vec3(Float32(0.0), Float32(0.0), Float32(1.0))
    var hdir = (ldir + vdir).normalized()
    var rough = max(Float32(0.08), min(Float32(0.95), params.roughness))
    var shininess = Float32(2.0) / (rough * rough) - Float32(2.0)
    var li = max(Float32(0.05), params.light_intensity)

    for y in range(height):
        for x in range(width):
            var dx = Float32(x) + Float32(0.5) - params.center_x
            var dy = Float32(y) + Float32(0.5) - params.center_y
            var d2 = dx * dx + dy * dy
            if d2 <= r2:
                var idx = y * width + x
                mask[idx] = UInt8(255)
                var nz = sqrt(max(Float32(0.0), r2 - d2)) / r_safe
                var nrm = Vec3(dx / r_safe, -dy / r_safe, nz).normalized()
                var ndl = max(Float32(0.0), nrm.dot(ldir))
                var ndh = max(Float32(0.0), nrm.dot(hdir))
                var spec = (ndh ** shininess) * Float32(0.4) * (Float32(1.0) - rough) * li
                var amb = Float32(0.12)
                var b = idx * 3
                hdr[b] = max(Float32(0.0), params.albedo_r * (amb + ndl * li) + spec)
                hdr[b + 1] = max(Float32(0.0), params.albedo_g * (amb + ndl * li) + spec)
                hdr[b + 2] = max(Float32(0.0), params.albedo_b * (amb + ndl * li) + spec)
    return (hdr^, mask^)


struct ClosedLoopFitResult(Copyable, ImplicitlyCopyable, Movable):
    var params: ClosedLoopSceneParams
    var initial_loss: Float32
    var final_loss: Float32
    var initial_hdr_flip: Float32
    var final_hdr_flip: Float32
    var final_chamfer_px: Float32
    var iterations: Int

    def __init__(out self):
        self.params = ClosedLoopSceneParams()
        self.initial_loss = Float32(1.0)
        self.final_loss = Float32(1.0)
        self.initial_hdr_flip = Float32(1.0)
        self.final_hdr_flip = Float32(1.0)
        self.final_chamfer_px = Float32(0.0)
        self.iterations = 0


def _params_to_vec(p: ClosedLoopSceneParams) -> List[Float32]:
    var v = List[Float32](capacity=8)
    v.append(p.center_x); v.append(p.center_y); v.append(p.radius_px)
    v.append(p.albedo_r); v.append(p.albedo_g); v.append(p.albedo_b)
    v.append(p.light_intensity); v.append(p.roughness)
    return v^


def _vec_to_params(v: List[Float32], width: Int, height: Int) -> ClosedLoopSceneParams:
    return ClosedLoopSceneParams(
        max(Float32(2.0), min(Float32(width - 2), v[0])),
        max(Float32(2.0), min(Float32(height - 2), v[1])),
        max(Float32(2.0), min(Float32(min(width, height)) * Float32(0.48), v[2])),
        max(Float32(0.02), min(Float32(1.0), v[3])),
        max(Float32(0.02), min(Float32(1.0), v[4])),
        max(Float32(0.02), min(Float32(1.0), v[5])),
        max(Float32(0.1), min(Float32(12.0), v[6])),
        max(Float32(0.08), min(Float32(0.95), v[7])),
    )


def optimize_unrender_closed_loop(
    ref_hdr_rgb: List[Float32],
    ref_mask: List[UInt8],
    width: Int,
    height: Int,
    init_params: ClosedLoopSceneParams,
    iters: Int = 24,
) -> ClosedLoopFitResult:
    """Closed-loop SPSA + coordinate refinement minimizing linear HDR-FLIP + 2D Chamfer error."""
    var res = ClosedLoopFitResult()
    var v = _params_to_vec(init_params)
    var init_render = render_parametric_sphere_hdr(init_params, width, height)
    var init_sc = score_hdr_flip_and_chamfer(init_render[0], ref_hdr_rgb, init_render[1], ref_mask, width, height)
    res.initial_loss = init_sc.total_loss
    res.initial_hdr_flip = init_sc.hdr_flip

    var best_v = v.copy()
    var best_loss = init_sc.total_loss
    var best_flip = init_sc.hdr_flip
    var best_chamfer = init_sc.chamfer_px

    var step_scale = List[Float32](capacity=8)
    step_scale.append(Float32(1.2)); step_scale.append(Float32(1.2)); step_scale.append(Float32(1.0))
    step_scale.append(Float32(0.15)); step_scale.append(Float32(0.15)); step_scale.append(Float32(0.15))
    step_scale.append(Float32(0.5)); step_scale.append(Float32(0.12))

    var rng: UInt32 = UInt32(0x9E3779B9)
    for it in range(max(1, iters)):
        res.iterations = it + 1
        var decay = Float32(1.0) / (Float32(1.0) + Float32(it) * Float32(0.08))
        # Deterministic Rademacher perturbation vector for SPSA gradient estimate
        var delta = List[Float32](length=8, fill=Float32(1.0))
        var vp = best_v.copy()
        var vm = best_v.copy()
        for d in range(8):
            rng = rng * UInt32(1664525) + UInt32(1013904223)
            var sgn = Float32(1.0) if ((rng >> 31) == UInt32(0)) else Float32(-1.0)
            var ck = step_scale[d] * Float32(0.45) * decay
            delta[d] = sgn * ck
            vp[d] += delta[d]
            vm[d] -= delta[d]
        var rp = render_parametric_sphere_hdr(_vec_to_params(vp, width, height), width, height)
        var rm = render_parametric_sphere_hdr(_vec_to_params(vm, width, height), width, height)
        var sp = score_hdr_flip_and_chamfer(rp[0], ref_hdr_rgb, rp[1], ref_mask, width, height)
        var sm = score_hdr_flip_and_chamfer(rm[0], ref_hdr_rgb, rm[1], ref_mask, width, height)

        # Keep whichever probe improved directly, plus take an SPSA gradient step
        if sp.total_loss < best_loss:
            best_loss = sp.total_loss
            best_flip = sp.hdr_flip
            best_chamfer = sp.chamfer_px
            best_v = _params_to_vec(_vec_to_params(vp, width, height))
        if sm.total_loss < best_loss:
            best_loss = sm.total_loss
            best_flip = sm.hdr_flip
            best_chamfer = sm.chamfer_px
            best_v = _params_to_vec(_vec_to_params(vm, width, height))

        var diff = sp.total_loss - sm.total_loss
        var cand = best_v.copy()
        for d in range(8):
            if abs(delta[d]) > Float32(1.0e-6):
                var g_est = diff / (Float32(2.0) * delta[d])
                var lr = step_scale[d] * step_scale[d] * Float32(0.35) * decay
                var upd = max(-step_scale[d] * decay, min(step_scale[d] * decay, -lr * g_est))
                cand[d] += upd
        var cand_p = _vec_to_params(cand, width, height)
        var rc = render_parametric_sphere_hdr(cand_p, width, height)
        var sc = score_hdr_flip_and_chamfer(rc[0], ref_hdr_rgb, rc[1], ref_mask, width, height)
        if sc.total_loss < best_loss:
            best_loss = sc.total_loss
            best_flip = sc.hdr_flip
            best_chamfer = sc.chamfer_px
            best_v = _params_to_vec(cand_p)

    res.params = _vec_to_params(best_v, width, height)
    res.final_loss = best_loss
    res.final_hdr_flip = best_flip
    res.final_chamfer_px = best_chamfer
    return res^
