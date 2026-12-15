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
from std.math import abs, atan, atan2, cos, exp, floor, log, max, min, sin, sqrt, tan
from flint.assets.image import srgb_u8_to_linear
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh, NativeModel
from flint.core.math import Vec2, Vec3
from flint.render.nbv_planner import NbvPlanResult, plan_next_best_views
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
# 6. Sobel + LSD Line Detector, RANSAC Vanishing-Point & RANSAC 6-DoF PnP Solver
# ---------------------------------------------------------------------------


def _line_point_dist(l: Line2D, p: Vec2) -> Float32:
    var d = l.b - l.a
    var ln = d.length()
    if ln < Float32(1.0e-5):
        return (p - l.a).length()
    return abs(d.x * (l.a.y - p.y) - (l.a.x - p.x) * d.y) / ln


def detect_lines_sobel_lsd(
    rgba: List[UInt8],
    width: Int,
    height: Int,
    grad_thresh: Float32 = Float32(28.0),
    min_length_px: Float32 = Float32(8.0),
    angle_tol_deg: Float32 = Float32(22.5),
) -> List[Line2D]:
    """Pure-Mojo Sobel gradient + LSD level-line region-growing `Line2D` detector.

    Computes 3x3 Sobel gradients, extracts level-line orientations perpendicular to
    gradients, grows 8-connected orientation-consistent support regions, and fits
    gradient-weighted principal line segments suitable for `extract_vanishing_points_ransac`.
    """
    var out = List[Line2D]()
    if width < 4 or height < 4 or len(rgba) < width * height * 4:
        return out^

    var n = width * height
    var lum = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):
        var b = i * 4
        lum[i] = (
            Float32(0.2126) * Float32(rgba[b])
            + Float32(0.7152) * Float32(rgba[b + 1])
            + Float32(0.0722) * Float32(rgba[b + 2])
        )

    var gmag = List[Float32](length=n, fill=Float32(0.0))
    var gcos = List[Float32](length=n, fill=Float32(0.0))
    var gsin = List[Float32](length=n, fill=Float32(0.0))
    var seeds = List[Int]()

    for y in range(1, height - 1):
        for x in range(1, width - 1):
            var idx = y * width + x
            var tl = lum[(y - 1) * width + (x - 1)]
            var tc = lum[(y - 1) * width + x]
            var tr = lum[(y - 1) * width + (x + 1)]
            var ml = lum[y * width + (x - 1)]
            var mr = lum[y * width + (x + 1)]
            var bl = lum[(y + 1) * width + (x - 1)]
            var bc = lum[(y + 1) * width + x]
            var br = lum[(y + 1) * width + (x + 1)]
            var gx = (tr + Float32(2.0) * mr + br) - (tl + Float32(2.0) * ml + bl)
            var gy = (bl + Float32(2.0) * bc + br) - (tl + Float32(2.0) * tc + tr)
            var mag = sqrt(gx * gx + gy * gy) * Float32(0.25)
            if mag >= grad_thresh:
                gmag[idx] = mag
                # Level-line unit direction perpendicular to gradient: (-gy, gx)
                var inv_m = Float32(1.0) / max(Float32(1.0e-5), sqrt(gx * gx + gy * gy))
                gcos[idx] = -gy * inv_m
                gsin[idx] = gx * inv_m
                seeds.append(idx)

    # Sort seeds descending by gradient magnitude (256-bin bucket sort + intra-bin insertion sort)
    var n_seeds = len(seeds)
    if n_seeds > 1:
        var max_mag = Float32(0.0)
        for si in range(n_seeds):
            var m = gmag[seeds[si]]
            if m > max_mag:
                max_mag = m
        var inv_span = Float32(255.0) / max(Float32(1.0e-5), max_mag - grad_thresh)
        var bins = List[List[Int]](capacity=256)
        for _ in range(256):
            bins.append(List[Int]())
        for si in range(n_seeds):
            var idx = seeds[si]
            var b = Int((gmag[idx] - grad_thresh) * inv_span)
            if b < 0:
                b = 0
            elif b > 255:
                b = 255
            bins[b].append(idx)
        var sorted_seeds = List[Int](capacity=n_seeds)
        var bi = 255
        while bi >= 0:
            var blen = len(bins[bi])
            if blen > 1 and blen <= 128:
                for i in range(1, blen):
                    var key_idx = bins[bi][i]
                    var key_mag = gmag[key_idx]
                    var j = i - 1
                    while j >= 0 and gmag[bins[bi][j]] < key_mag:
                        bins[bi][j + 1] = bins[bi][j]
                        j -= 1
                    bins[bi][j + 1] = key_idx
            for i in range(blen):
                sorted_seeds.append(bins[bi][i])
            bi -= 1
        seeds = sorted_seeds^

    var used = List[Bool](length=n, fill=False)
    comptime DEG2RAD = Float32(0.0174532925)
    var cos_tol = cos(max(Float32(2.0), min(Float32(60.0), angle_tol_deg)) * DEG2RAD)

    for si in range(len(seeds)):
        var sidx = seeds[si]
        if used[sidx]:
            continue
        var reg = List[Int]()
        reg.append(sidx)
        used[sidx] = True
        var sum_c = gcos[sidx] * gmag[sidx]
        var sum_s = gsin[sidx] * gmag[sidx]
        var qh = 0
        while qh < len(reg) and len(reg) < 2048:
            var cur = reg[qh]
            qh += 1
            var cx = cur % width
            var cy = cur // width
            var rlen = max(Float32(1.0e-5), sqrt(sum_c * sum_c + sum_s * sum_s))
            var rc = sum_c / rlen
            var rs = sum_s / rlen
            for dy in range(-1, 2):
                var ny = cy + dy
                if ny <= 0 or ny >= height - 1:
                    continue
                for dx in range(-1, 2):
                    if dx == 0 and dy == 0:
                        continue
                    var nx = cx + dx
                    if nx <= 0 or nx >= width - 1:
                        continue
                    var nidx = ny * width + nx
                    if used[nidx] or gmag[nidx] < grad_thresh:
                        continue
                    # Undirected alignment (|dot| >= cos_tol handles +/- level-line polarity)
                    var dot_dir = gcos[nidx] * rc + gsin[nidx] * rs
                    if abs(dot_dir) >= cos_tol:
                        used[nidx] = True
                        reg.append(nidx)
                        var sgn = Float32(1.0) if dot_dir >= Float32(0.0) else Float32(-1.0)
                        sum_c += sgn * gcos[nidx] * gmag[nidx]
                        sum_s += sgn * gsin[nidx] * gmag[nidx]

        if len(reg) < 4:
            continue
        # Gradient-weighted centroid & principal axis covariance fit
        var wsum = Float64(0.0)
        var mx = Float64(0.0); var my = Float64(0.0)
        for ri in range(len(reg)):
            var p = reg[ri]
            var w = Float64(gmag[p])
            mx += Float64(p % width) * w
            my += Float64(p // width) * w
            wsum += w
        if wsum < 1.0e-6:
            continue
        mx /= wsum; my /= wsum

        var sxx = Float64(0.0); var syy = Float64(0.0); var sxy = Float64(0.0)
        for ri in range(len(reg)):
            var p = reg[ri]
            var w = Float64(gmag[p])
            var dx = Float64(p % width) - mx
            var dy = Float64(p // width) - my
            sxx += w * dx * dx
            syy += w * dy * dy
            sxy += w * dx * dy
        var theta = Float64(0.5) * Float64(atan2(Float32(2.0 * sxy), Float32(sxx - syy)))
        var dir_x = Float32(cos(Float32(theta)))
        var dir_y = Float32(sin(Float32(theta)))
        var t_min = Float32(1.0e9)
        var t_max = Float32(-1.0e9)
        var perp_max = Float32(0.0)
        for ri in range(len(reg)):
            var p = reg[ri]
            var dx = Float32(Float64(p % width) - mx)
            var dy = Float32(Float64(p // width) - my)
            var t = dx * dir_x + dy * dir_y
            var perp = abs(-dx * dir_y + dy * dir_x)
            if t < t_min:
                t_min = t
            if t > t_max:
                t_max = t
            if perp > perp_max:
                perp_max = perp
        var seg_len = t_max - t_min
        if seg_len >= min_length_px and perp_max <= max(Float32(3.0), seg_len * Float32(0.25)):
            var pa = Vec2(Float32(mx) + dir_x * t_min, Float32(my) + dir_y * t_min)
            var pb = Vec2(Float32(mx) + dir_x * t_max, Float32(my) + dir_y * t_max)
            out.append(Line2D(pa, pb))
    return out^


def estimate_camera_from_image_lines(
    rgba: List[UInt8],
    width: Int,
    height: Int,
    grad_thresh: Float32 = Float32(28.0),
    min_length_px: Float32 = Float32(8.0),
    inlier_thresh_px: Float32 = Float32(4.0),
) -> Tuple[Bool, UnrenderCamera, List[Line2D]]:
    """End-to-end Sobel+LSD line detection -> RANSAC vanishing points -> pinhole camera intrinsics/orientation."""
    var lines = detect_lines_sobel_lsd(rgba, width, height, grad_thresh, min_length_px)
    var vps = extract_vanishing_points_ransac(lines, inlier_thresh_px)
    if not vps[0]:
        return (False, UnrenderCamera(width=width, height=height), lines^)
    var solved = solve_camera_from_vanishing_points(vps[1], vps[2], width, height)
    return (solved[0], solved[1], lines^)


def extract_vanishing_points_ransac(
    lines: List[Line2D],
    inlier_thresh_px: Float32 = Float32(3.5),
    max_trials: Int = 512,
) -> Tuple[Bool, Vec2, Vec2]:
    """Automatically clusters 2D line segments into two dominant vanishing points via
    deterministically bounded RANSAC consensus voting."""
    var n = len(lines)
    if n < 4:
        return (False, Vec2(), Vec2())

    var trial_cap = max(16, max_trials)
    var best_vp1 = Vec2()
    var best_score1 = -1
    var best_inliers1 = List[Bool](length=n, fill=False)

    var total_pairs1 = (n * (n - 1)) // 2
    if total_pairs1 <= trial_cap:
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
    else:
        var rng1: UInt32 = UInt32(0x51F15EED)
        for _ in range(trial_cap):
            rng1 = rng1 * UInt32(1664525) + UInt32(1013904223)
            var i = Int((rng1 >> UInt32(16)) % UInt32(n))
            rng1 = rng1 * UInt32(1664525) + UInt32(1013904223)
            var j = Int((rng1 >> UInt32(16)) % UInt32(n))
            if i == j:
                j = (j + 1) % n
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

    var rem = List[Int](capacity=n)
    for k in range(n):
        if not best_inliers1[k]:
            rem.append(k)
    var m = len(rem)
    if m < 2:
        return (False, best_vp1, Vec2())

    var best_vp2 = Vec2()
    var best_score2 = -1
    var total_pairs2 = (m * (m - 1)) // 2
    if total_pairs2 <= trial_cap:
        for ri in range(m):
            var i = rem[ri]
            for rj in range(ri + 1, m):
                var j = rem[rj]
                var inter = intersect_lines_2d(lines[i], lines[j])
                if not inter[0]:
                    continue
                var cand = inter[1]
                var cnt = 0
                for rk in range(m):
                    if _line_point_dist(lines[rem[rk]], cand) <= inlier_thresh_px:
                        cnt += 1
                if cnt > best_score2:
                    best_score2 = cnt
                    best_vp2 = cand
    else:
        var rng2: UInt32 = UInt32(0xC0FFEE19)
        for _ in range(trial_cap):
            rng2 = rng2 * UInt32(1664525) + UInt32(1013904223)
            var ri = Int((rng2 >> UInt32(16)) % UInt32(m))
            rng2 = rng2 * UInt32(1664525) + UInt32(1013904223)
            var rj = Int((rng2 >> UInt32(16)) % UInt32(m))
            if ri == rj:
                rj = (rj + 1) % m
            var inter = intersect_lines_2d(lines[rem[ri]], lines[rem[rj]])
            if not inter[0]:
                continue
            var cand = inter[1]
            var cnt = 0
            for rk in range(m):
                if _line_point_dist(lines[rem[rk]], cand) <= inlier_thresh_px:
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
    var inlier_count: Int

    def __init__(out self):
        self.camera = UnrenderCamera()
        self.reproj_rmse_px = Float32(1.0e9)
        self.iterations = 0
        self.converged = False
        self.inlier_count = 0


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


def _solve_pnp_6dof_lm(
    pts3d: List[Vec3],
    pts2d: List[Vec2],
    init_cam: UnrenderCamera,
    max_iters: Int = 40,
) -> PnpPoseResult:
    """Core Levenberg-Marquardt 6-DoF Perspective-n-Point solver."""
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
    res.inlier_count = n
    if cur_rmse < Float32(1.0):
        res.converged = True
    return res^


def solve_pnp_6dof_ransac(
    pts3d: List[Vec3],
    pts2d: List[Vec2],
    init_cam: UnrenderCamera,
    inlier_thresh_px: Float32 = Float32(3.5),
    ransac_trials: Int = 24,
    max_iters: Int = 32,
) -> PnpPoseResult:
    """Outlier-robust RANSAC-wrapped 6-DoF PnP pose estimator with final all-inlier LM refit."""
    var n = min(len(pts3d), len(pts2d))
    if n <= 4:
        return _solve_pnp_6dof_lm(pts3d, pts2d, init_cam, max_iters)

    var thresh2 = inlier_thresh_px * inlier_thresh_px
    var best_inliers = List[Int]()
    var best_err = Float32(1.0e9)
    var best_cam = init_cam
    var total_iters = 0

    var rng: UInt32 = UInt32(0xA5A55A5A)
    var trials = max(4, ransac_trials)
    for _ in range(trials):
        # Sample 4 distinct correspondences deterministically
        var pick = List[Int](capacity=4)
        var attempts = 0
        while len(pick) < 4 and attempts < 64:
            attempts += 1
            rng = rng * UInt32(1664525) + UInt32(1013904223)
            var idx = Int((rng >> UInt32(16)) % UInt32(n))
            var dup = False
            for k in range(len(pick)):
                if pick[k] == idx:
                    dup = True
                    break
            if not dup:
                pick.append(idx)
        if len(pick) < 4:
            continue
        var sub3 = List[Vec3](capacity=4)
        var sub2 = List[Vec2](capacity=4)
        for k in range(4):
            sub3.append(pts3d[pick[k]])
            sub2.append(pts2d[pick[k]])
        var hyp = _solve_pnp_6dof_lm(sub3, sub2, init_cam, max(8, max_iters // 2))
        total_iters += hyp.iterations
        var inl = List[Int]()
        var inl_sq = Float64(0.0)
        for i in range(n):
            var pr = project_world_to_pixel(hyp.camera, pts3d[i])
            if pr[0]:
                var dx = pr[1].x - pts2d[i].x
                var dy = pr[1].y - pts2d[i].y
                var d2 = dx * dx + dy * dy
                if d2 <= thresh2:
                    inl.append(i)
                    inl_sq += Float64(d2)
        var mean_e = Float32(sqrt(inl_sq / Float64(max(1, len(inl))))) if len(inl) > 0 else Float32(1.0e9)
        if len(inl) > len(best_inliers) or (len(inl) == len(best_inliers) and mean_e < best_err):
            best_inliers = inl^
            best_err = mean_e
            best_cam = hyp.camera

    if len(best_inliers) >= 4:
        var in3 = List[Vec3](capacity=len(best_inliers))
        var in2 = List[Vec2](capacity=len(best_inliers))
        for k in range(len(best_inliers)):
            in3.append(pts3d[best_inliers[k]])
            in2.append(pts2d[best_inliers[k]])
        var refined = _solve_pnp_6dof_lm(in3, in2, best_cam, max_iters)
        refined.inlier_count = len(best_inliers)
        refined.iterations += total_iters
        return refined^
    var fallback = _solve_pnp_6dof_lm(pts3d, pts2d, init_cam, max_iters)
    fallback.iterations += total_iters
    return fallback^


def solve_pnp_6dof(
    pts3d: List[Vec3],
    pts2d: List[Vec2],
    init_cam: UnrenderCamera,
    max_iters: Int = 40,
    ransac_inlier_thresh_px: Float32 = Float32(0.0),
) -> PnpPoseResult:
    """Refines 6-DoF camera pose `[eye.xyz, yaw, pitch, roll]` via LM PnP (or RANSAC-wrapped PnP when `ransac_inlier_thresh_px > 0`)."""
    if ransac_inlier_thresh_px > Float32(0.0) and min(len(pts3d), len(pts2d)) > 4:
        return solve_pnp_6dof_ransac(pts3d, pts2d, init_cam, ransac_inlier_thresh_px, 24, max_iters)
    return _solve_pnp_6dof_lm(pts3d, pts2d, init_cam, max_iters)


# ---------------------------------------------------------------------------
# 7. Pure-Mojo Rasterized NativeMesh Cook-Torrance PBR/IBL Forward Pass & SPSA
# ---------------------------------------------------------------------------


struct ClosedLoopSceneParams(Copyable, ImplicitlyCopyable, Movable):
    """Differentiable parametric inverse-rendering state: 2D or 6-DoF perspective `UnrenderCamera` pose,
    PBR albedo/roughness/metallic, and 4-basis NNLS light weights (#017)."""

    var center_x: Float32
    var center_y: Float32
    var radius_px: Float32
    var albedo_r: Float32
    var albedo_g: Float32
    var albedo_b: Float32
    var light_intensity: Float32
    var roughness: Float32
    var metallic: Float32
    var use_perspective_6dof: Bool
    var cam_pos_x: Float32
    var cam_pos_y: Float32
    var cam_pos_z: Float32
    var cam_yaw_deg: Float32
    var cam_pitch_deg: Float32
    var cam_roll_deg: Float32
    var cam_fov_y_deg: Float32
    var light_w0: Float32
    var light_w1: Float32
    var light_w2: Float32
    var light_w3: Float32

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
        metallic: Float32 = 0.0,
        use_perspective_6dof: Bool = False,
        cam_pos_x: Float32 = 0.0,
        cam_pos_y: Float32 = 0.0,
        cam_pos_z: Float32 = 3.2,
        cam_yaw_deg: Float32 = 0.0,
        cam_pitch_deg: Float32 = 0.0,
        cam_roll_deg: Float32 = 0.0,
        cam_fov_y_deg: Float32 = 45.0,
        light_w0: Float32 = 2.0,
        light_w1: Float32 = 0.0,
        light_w2: Float32 = 0.0,
        light_w3: Float32 = 0.0,
    ):
        self.center_x = center_x
        self.center_y = center_y
        self.radius_px = radius_px
        self.albedo_r = albedo_r
        self.albedo_g = albedo_g
        self.albedo_b = albedo_b
        self.light_intensity = light_intensity
        self.roughness = roughness
        self.metallic = metallic
        self.use_perspective_6dof = use_perspective_6dof
        self.cam_pos_x = cam_pos_x
        self.cam_pos_y = cam_pos_y
        self.cam_pos_z = cam_pos_z
        self.cam_yaw_deg = cam_yaw_deg
        self.cam_pitch_deg = cam_pitch_deg
        self.cam_roll_deg = cam_roll_deg
        self.cam_fov_y_deg = cam_fov_y_deg
        self.light_w0 = light_w0
        self.light_w1 = light_w1
        self.light_w2 = light_w2
        self.light_w3 = light_w3

    def to_camera(self, width: Int, height: Int) -> UnrenderCamera:
        return UnrenderCamera(
            width=width,
            height=height,
            fov_y_deg=self.cam_fov_y_deg,
            eye=Vec3(self.cam_pos_x, self.cam_pos_y, self.cam_pos_z),
            yaw_deg=self.cam_yaw_deg,
            pitch_deg=self.cam_pitch_deg,
            roll_deg=self.cam_roll_deg,
        )

    def seed_from_camera(mut self, cam: UnrenderCamera):
        """Seeds 6-DoF perspective camera intrinsics & orientation from a solved `UnrenderCamera`."""
        self.use_perspective_6dof = True
        self.cam_fov_y_deg = max(Float32(15.0), min(Float32(120.0), cam.fov_y_deg))
        self.cam_yaw_deg = max(Float32(-60.0), min(Float32(60.0), cam.yaw_deg))
        self.cam_pitch_deg = max(Float32(-60.0), min(Float32(60.0), cam.pitch_deg))
        self.cam_roll_deg = max(Float32(-45.0), min(Float32(45.0), cam.roll_deg))

    @staticmethod
    def from_image_lines(
        rgba: List[UInt8],
        width: Int,
        height: Int,
        base: ClosedLoopSceneParams = ClosedLoopSceneParams(),
        grad_thresh: Float32 = Float32(28.0),
        min_length_px: Float32 = Float32(8.0),
        inlier_thresh_px: Float32 = Float32(4.0),
    ) -> Tuple[Bool, ClosedLoopSceneParams]:
        """Auto-seeds `ClosedLoopSceneParams` camera intrinsics/pose from `estimate_camera_from_image_lines`."""
        var out = base
        var est = estimate_camera_from_image_lines(rgba, width, height, grad_thresh, min_length_px, inlier_thresh_px)
        if not est[0]:
            return (False, out)
        out.seed_from_camera(est[1])
        return (True, out)


def seed_closed_loop_params_from_image(
    rgba: List[UInt8],
    width: Int,
    height: Int,
    base: ClosedLoopSceneParams = ClosedLoopSceneParams(),
    grad_thresh: Float32 = Float32(28.0),
    min_length_px: Float32 = Float32(8.0),
    inlier_thresh_px: Float32 = Float32(4.0),
) -> Tuple[Bool, ClosedLoopSceneParams, UnrenderCamera, Int]:
    """Estimates camera intrinsics/pose from image lines and seeds `ClosedLoopSceneParams`."""
    var params = base
    var est = estimate_camera_from_image_lines(rgba, width, height, grad_thresh, min_length_px, inlier_thresh_px)
    if est[0]:
        params.seed_from_camera(est[1])
        return (True, params, est[1], len(est[2]))
    return (False, params, est[1], len(est[2]))


def _hdr_rgb_to_srgb_rgba(hdr_rgb: List[Float32], width: Int, height: Int) -> List[UInt8]:
    var n = width * height
    var rgba = List[UInt8](length=n * 4, fill=UInt8(255))
    var lim = min(n, len(hdr_rgb) // 3)
    for i in range(lim):
        var b3 = i * 3
        var b4 = i * 4
        for c in range(3):
            var lin = max(Float32(0.0), hdr_rgb[b3 + c])
            var mapped = lin / (Float32(1.0) + lin)
            var s = sqrt(mapped)
            rgba[b4 + c] = UInt8(max(0, min(255, Int(s * Float32(255.0) + Float32(0.5)))))
        rgba[b4 + 3] = UInt8(255)
    return rgba^


def prepare_unrender_reference_hdr_mask(
    src_rgba: List[UInt8],
    src_w: Int,
    src_h: Int,
    dst_w: Int,
    dst_h: Int,
    bg_l1_threshold: Int = 18,
    alpha_threshold: Int = 127,
) -> Tuple[List[Float32], List[UInt8]]:
    """Shared reference-image preparation for `optimize_unrender_closed_loop` (#017).

    Resamples `src_rgba` (`src_w x src_h x 4` sRGB RGBA8) to `dst_w x dst_h` using exact box/area
    averaging when downsampling (avoiding nearest-neighbor aliasing) or bilinear interpolation when
    upsampling, converts RGB to linear HDR via exact `srgb_u8_to_linear`, and produces a foreground
    silhouette mask using 4-corner background color matting (`L1 >= bg_l1_threshold` and
    `alpha > alpha_threshold`, with full-frame non-transparent fallback for uniform images)."""
    var dw = max(1, dst_w)
    var dh = max(1, dst_h)
    var n_dst = dw * dh
    var hdr = List[Float32](length=n_dst * 3, fill=Float32(0.0))
    var mask = List[UInt8](length=n_dst, fill=UInt8(0))
    if src_w <= 0 or src_h <= 0 or len(src_rgba) < src_w * src_h * 4:
        return (hdr^, mask^)

    var res_r8 = List[Int](length=n_dst, fill=0)
    var res_g8 = List[Int](length=n_dst, fill=0)
    var res_b8 = List[Int](length=n_dst, fill=0)
    var res_a8 = List[Int](length=n_dst, fill=255)

    var use_area = (dw < src_w) or (dh < src_h)
    if dw == src_w and dh == src_h:
        for i in range(n_dst):
            var sb = i * 4
            var r8 = Int(src_rgba[sb])
            var g8 = Int(src_rgba[sb + 1])
            var b8 = Int(src_rgba[sb + 2])
            var a8 = Int(src_rgba[sb + 3])
            hdr[i * 3 + 0] = srgb_u8_to_linear(r8)
            hdr[i * 3 + 1] = srgb_u8_to_linear(g8)
            hdr[i * 3 + 2] = srgb_u8_to_linear(b8)
            res_r8[i] = r8
            res_g8[i] = g8
            res_b8[i] = b8
            res_a8[i] = a8
    elif use_area:
        var sx_scale = Float32(src_w) / Float32(dw)
        var sy_scale = Float32(src_h) / Float32(dh)
        for y in range(dh):
            var fy0 = Float32(y) * sy_scale
            var fy1 = Float32(y + 1) * sy_scale
            var iy0 = max(0, min(src_h - 1, Int(floor(fy0))))
            var iy1 = max(iy0 + 1, min(src_h, Int(floor(fy1 - Float32(1e-5))) + 1))
            for x in range(dw):
                var fx0 = Float32(x) * sx_scale
                var fx1 = Float32(x + 1) * sx_scale
                var ix0 = max(0, min(src_w - 1, Int(floor(fx0))))
                var ix1 = max(ix0 + 1, min(src_w, Int(floor(fx1 - Float32(1e-5))) + 1))
                var acc_lr = Float32(0.0)
                var acc_lg = Float32(0.0)
                var acc_lb = Float32(0.0)
                var acc_r8 = Float32(0.0)
                var acc_g8 = Float32(0.0)
                var acc_b8 = Float32(0.0)
                var acc_a8 = Float32(0.0)
                var w_sum = Float32(0.0)
                for sy in range(iy0, iy1):
                    var oy = min(fy1, Float32(sy + 1)) - max(fy0, Float32(sy))
                    if oy <= Float32(0.0):
                        continue
                    for sx in range(ix0, ix1):
                        var ox = min(fx1, Float32(sx + 1)) - max(fx0, Float32(sx))
                        if ox <= Float32(0.0):
                            continue
                        var w = ox * oy
                        var sb = (sy * src_w + sx) * 4
                        var r8 = Int(src_rgba[sb])
                        var g8 = Int(src_rgba[sb + 1])
                        var b8 = Int(src_rgba[sb + 2])
                        var a8 = Int(src_rgba[sb + 3])
                        acc_lr += srgb_u8_to_linear(r8) * w
                        acc_lg += srgb_u8_to_linear(g8) * w
                        acc_lb += srgb_u8_to_linear(b8) * w
                        acc_r8 += Float32(r8) * w
                        acc_g8 += Float32(g8) * w
                        acc_b8 += Float32(b8) * w
                        acc_a8 += Float32(a8) * w
                        w_sum += w
                var inv_w = Float32(1.0) / max(Float32(1e-6), w_sum)
                var di = y * dw + x
                hdr[di * 3 + 0] = acc_lr * inv_w
                hdr[di * 3 + 1] = acc_lg * inv_w
                hdr[di * 3 + 2] = acc_lb * inv_w
                res_r8[di] = max(0, min(255, Int(acc_r8 * inv_w + Float32(0.5))))
                res_g8[di] = max(0, min(255, Int(acc_g8 * inv_w + Float32(0.5))))
                res_b8[di] = max(0, min(255, Int(acc_b8 * inv_w + Float32(0.5))))
                res_a8[di] = max(0, min(255, Int(acc_a8 * inv_w + Float32(0.5))))
    else:
        for y in range(dh):
            var fy = max(Float32(0.0), min(Float32(src_h - 1), (Float32(y) + Float32(0.5)) * Float32(src_h) / Float32(dh) - Float32(0.5)))
            var y0 = min(src_h - 1, Int(floor(fy)))
            var y1 = min(src_h - 1, y0 + 1)
            var ty = fy - Float32(y0)
            for x in range(dw):
                var fx = max(Float32(0.0), min(Float32(src_w - 1), (Float32(x) + Float32(0.5)) * Float32(src_w) / Float32(dw) - Float32(0.5)))
                var x0 = min(src_w - 1, Int(floor(fx)))
                var x1 = min(src_w - 1, x0 + 1)
                var tx = fx - Float32(x0)
                var ws = [
                    (Float32(1.0) - tx) * (Float32(1.0) - ty),
                    tx * (Float32(1.0) - ty),
                    (Float32(1.0) - tx) * ty,
                    tx * ty,
                ]
                var sbs = [
                    (y0 * src_w + x0) * 4,
                    (y0 * src_w + x1) * 4,
                    (y1 * src_w + x0) * 4,
                    (y1 * src_w + x1) * 4,
                ]
                var lr = Float32(0.0); var lg = Float32(0.0); var lb = Float32(0.0)
                var r8f = Float32(0.0); var g8f = Float32(0.0); var b8f = Float32(0.0); var a8f = Float32(0.0)
                for k in range(4):
                    var r8 = Int(src_rgba[sbs[k]])
                    var g8 = Int(src_rgba[sbs[k] + 1])
                    var b8 = Int(src_rgba[sbs[k] + 2])
                    var a8 = Int(src_rgba[sbs[k] + 3])
                    lr += srgb_u8_to_linear(r8) * ws[k]
                    lg += srgb_u8_to_linear(g8) * ws[k]
                    lb += srgb_u8_to_linear(b8) * ws[k]
                    r8f += Float32(r8) * ws[k]
                    g8f += Float32(g8) * ws[k]
                    b8f += Float32(b8) * ws[k]
                    a8f += Float32(a8) * ws[k]
                var di = y * dw + x
                hdr[di * 3 + 0] = lr
                hdr[di * 3 + 1] = lg
                hdr[di * 3 + 2] = lb
                res_r8[di] = max(0, min(255, Int(r8f + Float32(0.5))))
                res_g8[di] = max(0, min(255, Int(g8f + Float32(0.5))))
                res_b8[di] = max(0, min(255, Int(b8f + Float32(0.5))))
                res_a8[di] = max(0, min(255, Int(a8f + Float32(0.5))))

    var c0 = 0
    var c1 = dw - 1
    var c2 = (dh - 1) * dw
    var c3 = n_dst - 1
    var bg_r = (res_r8[c0] + res_r8[c1] + res_r8[c2] + res_r8[c3]) // 4
    var bg_g = (res_g8[c0] + res_g8[c1] + res_g8[c2] + res_g8[c3]) // 4
    var bg_b = (res_b8[c0] + res_b8[c1] + res_b8[c2] + res_b8[c3]) // 4
    var fg_cnt = 0
    for i in range(n_dst):
        var l1_diff = abs(res_r8[i] - bg_r) + abs(res_g8[i] - bg_g) + abs(res_b8[i] - bg_b)
        if res_a8[i] > alpha_threshold and l1_diff >= bg_l1_threshold:
            mask[i] = UInt8(255)
            fg_cnt += 1
        else:
            mask[i] = UInt8(0)
    if fg_cnt == 0:
        for i in range(n_dst):
            mask[i] = UInt8(255) if res_a8[i] > alpha_threshold else UInt8(0)
    return (hdr^, mask^)


def prepare_unrender_reference_hdr_mask_from_argb(
    argb_pixels: List[UInt32],
    src_w: Int,
    src_h: Int,
    dst_w: Int,
    dst_h: Int,
    bg_l1_threshold: Int = 18,
    alpha_threshold: Int = 127,
) -> Tuple[List[Float32], List[UInt8]]:
    """Unpacks `0xAARRGGBB` `NativeImage.pixels` and delegates to `prepare_unrender_reference_hdr_mask` (#017)."""
    var n = max(0, src_w * src_h)
    var rgba = List[UInt8](capacity=n * 4)
    var lim = min(n, len(argb_pixels))
    for i in range(lim):
        var px = argb_pixels[i]
        rgba.append(UInt8((px >> UInt32(16)) & UInt32(0xFF)))
        rgba.append(UInt8((px >> UInt32(8)) & UInt32(0xFF)))
        rgba.append(UInt8(px & UInt32(0xFF)))
        rgba.append(UInt8((px >> UInt32(24)) & UInt32(0xFF)))
    while len(rgba) < n * 4:
        rgba.append(UInt8(0))
    return prepare_unrender_reference_hdr_mask(
        rgba, src_w, src_h, dst_w, dst_h, bg_l1_threshold=bg_l1_threshold, alpha_threshold=alpha_threshold
    )


def merge_native_model_meshes(model: NativeModel, name: String = "merged_model") -> NativeMesh:
    """Shared multi-submesh merger concatenating all valid `NativeModel.meshes` into one `NativeMesh`
    with aligned positions, normals, UVs, and re-indexed triangles (#017)."""
    var merged = NativeMesh()
    merged.name = name
    var vert_base = 0
    for mi in range(len(model.meshes)):
        ref m = model.meshes[mi]
        var vc = m.vertex_count()
        if vc <= 0 or len(m.indices) < 3:
            continue
        var has_nrm = len(m.normals) >= vc * 3
        var has_uv = len(m.texcoords) >= vc * 2
        for v in range(vc):
            merged.positions.append(m.positions[v * 3 + 0])
            merged.positions.append(m.positions[v * 3 + 1])
            merged.positions.append(m.positions[v * 3 + 2])
            if has_nrm:
                merged.normals.append(m.normals[v * 3 + 0])
                merged.normals.append(m.normals[v * 3 + 1])
                merged.normals.append(m.normals[v * 3 + 2])
            else:
                merged.normals.append(Float32(0.0))
                merged.normals.append(Float32(1.0))
                merged.normals.append(Float32(0.0))
            if has_uv:
                merged.texcoords.append(m.texcoords[v * 2 + 0])
                merged.texcoords.append(m.texcoords[v * 2 + 1])
            else:
                merged.texcoords.append(Float32(0.0))
                merged.texcoords.append(Float32(0.0))
        for ii in range(len(m.indices)):
            merged.indices.append(vert_base + m.indices[ii])
        vert_base += vc
    return merged^


def _build_default_pbr_sphere_mesh(segs: Int = 16, rings: Int = 10) -> NativeMesh:
    """Builds a smooth unit-radius `NativeMesh` UV-sphere for the canonical Cook-Torrance PBR forward pass."""
    var m = NativeMesh()
    m.name = "unrender_unit_sphere"
    comptime PI = Float32(3.14159265358979323846)
    for r in range(rings + 1):
        var phi = PI * Float32(r) / Float32(rings)
        var sp = sin(phi); var cp = cos(phi)
        for s in range(segs + 1):
            var theta = Float32(2.0) * PI * Float32(s) / Float32(segs)
            var x = sp * cos(theta)
            var y = cp
            var z = sp * sin(theta)
            m.positions.append(x); m.positions.append(y); m.positions.append(z)
            m.normals.append(x); m.normals.append(y); m.normals.append(z)
    var stride = segs + 1
    for r in range(rings):
        for s in range(segs):
            var i0 = r * stride + s
            var i1 = i0 + 1
            var i2 = (r + 1) * stride + s
            var i3 = i2 + 1
            m.indices.append(i0); m.indices.append(i1); m.indices.append(i2)
            m.indices.append(i1); m.indices.append(i3); m.indices.append(i2)
    return m^


@always_inline
def _shade_cook_torrance_ibl(
    nrm: Vec3,
    vdir: Vec3,
    ldir: Vec3,
    albedo: Vec3,
    roughness: Float32,
    metallic: Float32,
    light_intensity: Float32,
) -> Vec3:
    """Physically-based Cook-Torrance GGX specular + Lambertian diffuse + hemisphere sky/ground IBL."""
    comptime PI = Float32(3.14159265358979323846)
    var n = nrm.normalized()
    var v = vdir.normalized()
    var l = ldir.normalized()
    var h = (l + v).normalized()
    var rough = max(Float32(0.06), min(Float32(0.98), roughness))
    var metal = max(Float32(0.0), min(Float32(1.0), metallic))
    var ndl = max(Float32(0.0), n.dot(l))
    var ndv = max(Float32(1.0e-4), n.dot(v))
    var ndh = max(Float32(0.0), n.dot(h))
    var vdh = max(Float32(0.0), v.dot(h))

    # GGX normal distribution (Trowbridge-Reitz)
    var a = rough * rough
    var a2 = a * a
    var denom_d = ndh * ndh * (a2 - Float32(1.0)) + Float32(1.0)
    var d_ggx = a2 / max(Float32(1.0e-5), PI * denom_d * denom_d)

    # Smith Schlick-GGX geometry visibility
    var k = (rough + Float32(1.0)) * (rough + Float32(1.0)) * Float32(0.125)
    var gv = ndv / (ndv * (Float32(1.0) - k) + k)
    var gl = ndl / (ndl * (Float32(1.0) - k) + k)
    var g_smith = gv * gl

    # Schlick Fresnel reflectance
    var f0 = Vec3(
        Float32(0.04) * (Float32(1.0) - metal) + albedo.x * metal,
        Float32(0.04) * (Float32(1.0) - metal) + albedo.y * metal,
        Float32(0.04) * (Float32(1.0) - metal) + albedo.z * metal,
    )
    var omt = Float32(1.0) - vdh
    var omt5 = omt * omt * omt * omt * omt
    var fres = Vec3(
        f0.x + (Float32(1.0) - f0.x) * omt5,
        f0.y + (Float32(1.0) - f0.y) * omt5,
        f0.z + (Float32(1.0) - f0.z) * omt5,
    )

    var spec_scale = (d_ggx * g_smith) / max(Float32(1.0e-4), Float32(4.0) * ndv * ndl)
    var spec = Vec3(fres.x * spec_scale, fres.y * spec_scale, fres.z * spec_scale)
    var kd = Vec3(
        (Float32(1.0) - fres.x) * (Float32(1.0) - metal),
        (Float32(1.0) - fres.y) * (Float32(1.0) - metal),
        (Float32(1.0) - fres.z) * (Float32(1.0) - metal),
    )
    var diff = Vec3(kd.x * albedo.x / PI, kd.y * albedo.y / PI, kd.z * albedo.z / PI)
    var direct = Vec3(
        (diff.x + spec.x) * ndl * light_intensity,
        (diff.y + spec.y) * ndl * light_intensity,
        (diff.z + spec.z) * ndl * light_intensity,
    )

    # Analytic hemisphere IBL (diffuse sky/ground irradiance + prefiltered reflection)
    var sky = Vec3(Float32(0.32), Float32(0.38), Float32(0.46))
    var gnd = Vec3(Float32(0.12), Float32(0.11), Float32(0.10))
    var ht = max(Float32(0.0), min(Float32(1.0), n.y * Float32(0.5) + Float32(0.5)))
    var env_d = gnd * (Float32(1.0) - ht) + sky * ht
    var rvec = (n * (Float32(2.0) * n.dot(v)) - v).normalized()
    var rt = max(Float32(0.0), min(Float32(1.0), rvec.y * Float32(0.5) + Float32(0.5)))
    var env_s = (gnd * (Float32(1.0) - rt) + sky * rt) * (Float32(1.0) - rough * Float32(0.65))
    var ibl = Vec3(
        env_d.x * kd.x * albedo.x + env_s.x * fres.x,
        env_d.y * kd.y * albedo.y + env_s.y * fres.y,
        env_d.z * kd.z * albedo.z + env_s.z * fres.z,
    )
    return Vec3(
        max(Float32(0.0), direct.x + ibl.x),
        max(Float32(0.0), direct.y + ibl.y),
        max(Float32(0.0), direct.z + ibl.z),
    )


def render_mesh_pbr_hdr(
    mesh: NativeMesh,
    params: ClosedLoopSceneParams,
    width: Int,
    height: Int,
    metallic: Float32 = Float32(0.0),
) -> Tuple[List[Float32], List[UInt8]]:
    """Pure-Mojo Z-buffered rasterized `NativeMesh` Cook-Torrance GGX PBR + hemisphere IBL renderer.

    Normalizes `mesh` to its bounding sphere, places it at `(params.center_x, params.center_y)` with
    screen radius `params.radius_px`, and returns `(linear_hdr_rgb, silhouette_mask)`.
    """
    var n = width * height
    var hdr = List[Float32](length=n * 3, fill=Float32(0.05))
    var mask = List[UInt8](length=n, fill=UInt8(0))
    var zbuf = List[Float32](length=n, fill=Float32(-1.0e9))
    var vc = mesh.vertex_count()
    var nt = len(mesh.indices) // 3
    if vc < 3 or nt == 0 or width <= 0 or height <= 0:
        return (hdr^, mask^)

    # Compute mesh bounding sphere for normalized screen-space placement
    var lo = Vec3(mesh.positions[0], mesh.positions[1], mesh.positions[2])
    var hi = lo
    for v in range(1, vc):
        var p = Vec3(mesh.positions[v * 3], mesh.positions[v * 3 + 1], mesh.positions[v * 3 + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var mcen = (lo + hi) * Float32(0.5)
    var mrad = max(Float32(1.0e-5), max(hi.x - lo.x, max(hi.y - lo.y, hi.z - lo.z)) * Float32(0.5))
    var scale = max(Float32(1.5), params.radius_px) / mrad

    var has_nrm = len(mesh.normals) >= vc * 3
    var sx = List[Float32](capacity=vc)
    var sy = List[Float32](capacity=vc)
    var sz = List[Float32](capacity=vc)
    var vn = List[Vec3](capacity=vc)
    for v in range(vc):
        var px = mesh.positions[v * 3] - mcen.x
        var py = mesh.positions[v * 3 + 1] - mcen.y
        var pz = mesh.positions[v * 3 + 2] - mcen.z
        sx.append(params.center_x + px * scale)
        sy.append(params.center_y - py * scale)
        sz.append(pz * scale)
        if has_nrm:
            vn.append(Vec3(mesh.normals[v * 3], mesh.normals[v * 3 + 1], mesh.normals[v * 3 + 2]).normalized())
        else:
            vn.append(Vec3(px, py, pz).normalized())

    var ldir = Vec3(Float32(0.45), Float32(0.65), Float32(0.61)).normalized()
    var vdir = Vec3(Float32(0.0), Float32(0.0), Float32(1.0))
    var albedo = Vec3(params.albedo_r, params.albedo_g, params.albedo_b)
    var li = max(Float32(0.05), params.light_intensity)

    for t in range(nt):
        var i0 = mesh.indices[t * 3]
        var i1 = mesh.indices[t * 3 + 1]
        var i2 = mesh.indices[t * 3 + 2]
        if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
            continue
        var x0 = sx[i0]; var y0 = sy[i0]; var z0 = sz[i0]
        var x1 = sx[i1]; var y1 = sy[i1]; var z1 = sz[i1]
        var x2 = sx[i2]; var y2 = sy[i2]; var z2 = sz[i2]
        var area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < Float32(1.0e-5):
            continue
        var inv_a = Float32(1.0) / area
        var min_x = max(0, Int(floor(min(x0, min(x1, x2)))))
        var max_x = min(width - 1, Int(floor(max(x0, max(x1, x2)))) + 1)
        var min_y = max(0, Int(floor(min(y0, min(y1, y2)))))
        var max_y = min(height - 1, Int(floor(max(y0, max(y1, y2)))) + 1)
        var n0 = vn[i0]; var n1 = vn[i1]; var n2 = vn[i2]
        for py_i in range(min_y, max_y + 1):
            var py = Float32(py_i) + Float32(0.5)
            for px_i in range(min_x, max_x + 1):
                var px = Float32(px_i) + Float32(0.5)
                var w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * inv_a
                var w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * inv_a
                var w2 = Float32(1.0) - w0 - w1
                if w0 < Float32(-1.0e-4) or w1 < Float32(-1.0e-4) or w2 < Float32(-1.0e-4):
                    continue
                var pz = w0 * z0 + w1 * z1 + w2 * z2
                var idx = py_i * width + px_i
                if pz > zbuf[idx]:
                    zbuf[idx] = pz
                    mask[idx] = UInt8(255)
                    var nrm = (n0 * w0 + n1 * w1 + n2 * w2).normalized()
                    if nrm.z < Float32(0.0):
                        nrm = Vec3(-nrm.x, -nrm.y, -nrm.z)
                    var rgb = _shade_cook_torrance_ibl(nrm, vdir, ldir, albedo, params.roughness, metallic, li)
                    var b = idx * 3
                    hdr[b] = rgb.x; hdr[b + 1] = rgb.y; hdr[b + 2] = rgb.z
    return (hdr^, mask^)


@always_inline
def _closed_loop_light_dir(idx: Int) -> Vec3:
    """4 canonical hemisphere directional light basis vectors (key, fill, rim, bounce)."""
    if idx == 0:
        return Vec3(Float32(0.45), Float32(0.65), Float32(0.61)).normalized()
    if idx == 1:
        return Vec3(Float32(-0.62), Float32(0.48), Float32(0.62)).normalized()
    if idx == 2:
        return Vec3(Float32(0.10), Float32(0.75), Float32(-0.65)).normalized()
    return Vec3(Float32(0.25), Float32(-0.45), Float32(0.85)).normalized()


@always_inline
def _shade_cook_torrance_direct_only(
    nrm: Vec3,
    vdir: Vec3,
    ldir: Vec3,
    albedo: Vec3,
    roughness: Float32,
    metallic: Float32,
    light_intensity: Float32,
) -> Vec3:
    """Direct Cook-Torrance GGX specular + Lambertian diffuse contribution (no IBL) for linear light basis."""
    comptime PI = Float32(3.14159265358979323846)
    var n = nrm.normalized()
    var v = vdir.normalized()
    var l = ldir.normalized()
    var h = (l + v).normalized()
    var rough = max(Float32(0.06), min(Float32(0.98), roughness))
    var metal = max(Float32(0.0), min(Float32(1.0), metallic))
    var ndl = max(Float32(0.0), n.dot(l))
    if ndl <= Float32(0.0) or light_intensity <= Float32(0.0):
        return Vec3(Float32(0.0), Float32(0.0), Float32(0.0))
    var ndv = max(Float32(1.0e-4), n.dot(v))
    var ndh = max(Float32(0.0), n.dot(h))
    var vdh = max(Float32(0.0), v.dot(h))
    var a = rough * rough
    var a2 = a * a
    var denom_d = ndh * ndh * (a2 - Float32(1.0)) + Float32(1.0)
    var d_ggx = a2 / max(Float32(1.0e-5), PI * denom_d * denom_d)
    var k = (rough + Float32(1.0)) * (rough + Float32(1.0)) * Float32(0.125)
    var g_smith = (ndv / (ndv * (Float32(1.0) - k) + k)) * (ndl / (ndl * (Float32(1.0) - k) + k))
    var f0 = Vec3(
        Float32(0.04) * (Float32(1.0) - metal) + albedo.x * metal,
        Float32(0.04) * (Float32(1.0) - metal) + albedo.y * metal,
        Float32(0.04) * (Float32(1.0) - metal) + albedo.z * metal,
    )
    var omt = Float32(1.0) - vdh
    var omt5 = omt * omt * omt * omt * omt
    var fres = Vec3(
        f0.x + (Float32(1.0) - f0.x) * omt5,
        f0.y + (Float32(1.0) - f0.y) * omt5,
        f0.z + (Float32(1.0) - f0.z) * omt5,
    )
    var spec_scale = (d_ggx * g_smith) / max(Float32(1.0e-4), Float32(4.0) * ndv * ndl)
    var kd_x = (Float32(1.0) - fres.x) * (Float32(1.0) - metal)
    var kd_y = (Float32(1.0) - fres.y) * (Float32(1.0) - metal)
    var kd_z = (Float32(1.0) - fres.z) * (Float32(1.0) - metal)
    var s = ndl * light_intensity
    return Vec3(
        (kd_x * albedo.x / PI + fres.x * spec_scale) * s,
        (kd_y * albedo.y / PI + fres.y * spec_scale) * s,
        (kd_z * albedo.z / PI + fres.z * spec_scale) * s,
    )


@always_inline
def _shade_cook_torrance_ibl_only(
    nrm: Vec3,
    vdir: Vec3,
    albedo: Vec3,
    roughness: Float32,
    metallic: Float32,
) -> Vec3:
    var n = nrm.normalized()
    var v = vdir.normalized()
    var rough = max(Float32(0.06), min(Float32(0.98), roughness))
    var metal = max(Float32(0.0), min(Float32(1.0), metallic))
    var f0 = Vec3(
        Float32(0.04) * (Float32(1.0) - metal) + albedo.x * metal,
        Float32(0.04) * (Float32(1.0) - metal) + albedo.y * metal,
        Float32(0.04) * (Float32(1.0) - metal) + albedo.z * metal,
    )
    var ndv = max(Float32(0.0), min(Float32(1.0), n.dot(v)))
    var omt = Float32(1.0) - ndv
    var omt5 = omt * omt * omt * omt * omt
    var fres = Vec3(
        f0.x + (Float32(1.0) - f0.x) * omt5,
        f0.y + (Float32(1.0) - f0.y) * omt5,
        f0.z + (Float32(1.0) - f0.z) * omt5,
    )
    var kd = Vec3(
        (Float32(1.0) - fres.x) * (Float32(1.0) - metal),
        (Float32(1.0) - fres.y) * (Float32(1.0) - metal),
        (Float32(1.0) - fres.z) * (Float32(1.0) - metal),
    )
    var sky = Vec3(Float32(0.32), Float32(0.38), Float32(0.46))
    var gnd = Vec3(Float32(0.12), Float32(0.11), Float32(0.10))
    var ht = max(Float32(0.0), min(Float32(1.0), n.y * Float32(0.5) + Float32(0.5)))
    var env_d = gnd * (Float32(1.0) - ht) + sky * ht
    var rvec = (n * (Float32(2.0) * n.dot(v)) - v).normalized()
    var rt = max(Float32(0.0), min(Float32(1.0), rvec.y * Float32(0.5) + Float32(0.5)))
    var env_s = (gnd * (Float32(1.0) - rt) + sky * rt) * (Float32(1.0) - rough * Float32(0.65))
    return Vec3(
        env_d.x * kd.x * albedo.x + env_s.x * fres.x,
        env_d.y * kd.y * albedo.y + env_s.y * fres.y,
        env_d.z * kd.z * albedo.z + env_s.z * fres.z,
    )


def render_mesh_pbr_camera_hdr(
    mesh: NativeMesh,
    cam: UnrenderCamera,
    albedo: Vec3 = Vec3(0.6, 0.55, 0.5),
    roughness: Float32 = Float32(0.35),
    metallic: Float32 = Float32(0.0),
    light_intensity: Float32 = Float32(2.2),
    light_w0: Float32 = Float32(-1.0),
    light_w1: Float32 = Float32(0.0),
    light_w2: Float32 = Float32(0.0),
    light_w3: Float32 = Float32(0.0),
) -> Tuple[List[Float32], List[UInt8], List[Int]]:
    """Perspective `UnrenderCamera` Z-buffered Cook-Torrance PBR/IBL rasterizer supporting either
    single key light (`light_w0 < 0`) or 4-basis NNLS light weights, returning `(hdr_rgb, mask, tri_ids)`."""
    var w = cam.width
    var h = cam.height
    var n = w * h
    var hdr = List[Float32](length=n * 3, fill=Float32(0.05))
    var mask = List[UInt8](length=n, fill=UInt8(0))
    var tri_ids = List[Int](length=n, fill=-1)
    var zbuf = List[Float32](length=n, fill=Float32(1.0e9))
    var vc = mesh.vertex_count()
    var nt = len(mesh.indices) // 3
    if vc < 3 or nt == 0 or w <= 0 or h <= 0:
        return (hdr^, mask^, tri_ids^)

    var has_nrm = len(mesh.normals) >= vc * 3
    var proj_ok = List[Bool](capacity=vc)
    var proj_x = List[Float32](capacity=vc)
    var proj_y = List[Float32](capacity=vc)
    var proj_z = List[Float32](capacity=vc)
    for v in range(vc):
        var wp = Vec3(mesh.positions[v * 3], mesh.positions[v * 3 + 1], mesh.positions[v * 3 + 2])
        var pr = project_world_to_pixel(cam, wp)
        proj_ok.append(pr[0])
        proj_x.append(pr[1].x)
        proj_y.append(pr[1].y)
        proj_z.append(pr[2])

    var use_basis = light_w0 >= Float32(0.0)
    var l0 = _closed_loop_light_dir(0)
    var l1 = _closed_loop_light_dir(1)
    var l2 = _closed_loop_light_dir(2)
    var l3 = _closed_loop_light_dir(3)
    for t in range(nt):
        var i0 = mesh.indices[t * 3]
        var i1 = mesh.indices[t * 3 + 1]
        var i2 = mesh.indices[t * 3 + 2]
        if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
            continue
        if not (proj_ok[i0] and proj_ok[i1] and proj_ok[i2]):
            continue
        var x0 = proj_x[i0]; var y0 = proj_y[i0]; var z0 = proj_z[i0]
        var x1 = proj_x[i1]; var y1 = proj_y[i1]; var z1 = proj_z[i1]
        var x2 = proj_x[i2]; var y2 = proj_y[i2]; var z2 = proj_z[i2]
        var area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < Float32(1.0e-5):
            continue
        var inv_a = Float32(1.0) / area
        var min_x = max(0, Int(floor(min(x0, min(x1, x2)))))
        var max_x = min(w - 1, Int(floor(max(x0, max(x1, x2)))) + 1)
        var min_y = max(0, Int(floor(min(y0, min(y1, y2)))))
        var max_y = min(h - 1, Int(floor(max(y0, max(y1, y2)))) + 1)

        var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var f_nrm = (p1 - p0).cross(p2 - p0).normalized()
        var n0 = Vec3(mesh.normals[i0 * 3], mesh.normals[i0 * 3 + 1], mesh.normals[i0 * 3 + 2]).normalized() if has_nrm else f_nrm
        var n1 = Vec3(mesh.normals[i1 * 3], mesh.normals[i1 * 3 + 1], mesh.normals[i1 * 3 + 2]).normalized() if has_nrm else f_nrm
        var n2 = Vec3(mesh.normals[i2 * 3], mesh.normals[i2 * 3 + 1], mesh.normals[i2 * 3 + 2]).normalized() if has_nrm else f_nrm

        for py_i in range(min_y, max_y + 1):
            var py = Float32(py_i) + Float32(0.5)
            for px_i in range(min_x, max_x + 1):
                var px = Float32(px_i) + Float32(0.5)
                var w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * inv_a
                var w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * inv_a
                var w2 = Float32(1.0) - w0 - w1
                if w0 < Float32(-1.0e-4) or w1 < Float32(-1.0e-4) or w2 < Float32(-1.0e-4):
                    continue
                var pz = w0 * z0 + w1 * z1 + w2 * z2
                var idx = py_i * w + px_i
                if pz > Float32(1.0e-4) and pz < zbuf[idx]:
                    zbuf[idx] = pz
                    mask[idx] = UInt8(255)
                    tri_ids[idx] = t
                    var wp = p0 * w0 + p1 * w1 + p2 * w2
                    var vdir = (cam.eye - wp).normalized()
                    var nrm = (n0 * w0 + n1 * w1 + n2 * w2).normalized()
                    if nrm.dot(vdir) < Float32(0.0):
                        nrm = Vec3(-nrm.x, -nrm.y, -nrm.z)
                    var rgb: Vec3
                    if use_basis:
                        rgb = _shade_cook_torrance_ibl_only(nrm, vdir, albedo, roughness, metallic)
                        if light_w0 > Float32(0.0):
                            rgb = rgb + _shade_cook_torrance_direct_only(nrm, vdir, l0, albedo, roughness, metallic, light_w0)
                        if light_w1 > Float32(0.0):
                            rgb = rgb + _shade_cook_torrance_direct_only(nrm, vdir, l1, albedo, roughness, metallic, light_w1)
                        if light_w2 > Float32(0.0):
                            rgb = rgb + _shade_cook_torrance_direct_only(nrm, vdir, l2, albedo, roughness, metallic, light_w2)
                        if light_w3 > Float32(0.0):
                            rgb = rgb + _shade_cook_torrance_direct_only(nrm, vdir, l3, albedo, roughness, metallic, light_w3)
                    else:
                        rgb = _shade_cook_torrance_ibl(nrm, vdir, l0, albedo, roughness, metallic, light_intensity)
                    var b = idx * 3
                    hdr[b] = rgb.x; hdr[b + 1] = rgb.y; hdr[b + 2] = rgb.z
    return (hdr^, mask^, tri_ids^)


def render_closed_loop_hdr(
    mesh: NativeMesh,
    params: ClosedLoopSceneParams,
    width: Int,
    height: Int,
) -> Tuple[List[Float32], List[UInt8]]:
    """Dispatches either perspective 6-DoF `UnrenderCamera` + 4-basis NNLS lighting or legacy 2D sphere pass."""
    if params.use_perspective_6dof:
        var cam = params.to_camera(width, height)
        var r = render_mesh_pbr_camera_hdr(
            mesh,
            cam,
            Vec3(params.albedo_r, params.albedo_g, params.albedo_b),
            params.roughness,
            params.metallic,
            params.light_intensity,
            params.light_w0,
            params.light_w1,
            params.light_w2,
            params.light_w3,
        )
        return (r[0].copy(), r[1].copy())
    return render_mesh_pbr_hdr(mesh, params, width, height, params.metallic)


def _fit_light_basis_weights_for_params(
    mesh: NativeMesh,
    params: ClosedLoopSceneParams,
    ref_hdr_rgb: List[Float32],
    ref_mask: List[UInt8],
    width: Int,
    height: Int,
) -> LightBasisFit:
    """Renders 4 directional unit-intensity light basis images (minus IBL) over foreground pixels
    and solves optimal non-negative light weights via `fit_light_basis_nnls` (#017)."""
    var cam = params.to_camera(width, height)
    var albedo = Vec3(params.albedo_r, params.albedo_g, params.albedo_b)
    var ibl_only = render_mesh_pbr_camera_hdr(
        mesh, cam, albedo, params.roughness, params.metallic, Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0),
    )
    var fg_indices = List[Int]()
    var n = width * height
    for idx in range(n):
        if ibl_only[1][idx] > 0 and idx < len(ref_mask) and ref_mask[idx] > 0:
            fg_indices.append(idx)
    if len(fg_indices) == 0:
        return LightBasisFit()

    var target = List[Float32](capacity=len(fg_indices) * 3)
    for fi in range(len(fg_indices)):
        var b = fg_indices[fi] * 3
        for ch in range(3):
            var v = ref_hdr_rgb[b + ch] - ibl_only[0][b + ch]
            target.append(v if v > Float32(0.0) else Float32(0.0))

    var basis = List[List[Float32]](capacity=4)
    for k in range(4):
        var w0 = Float32(1.0) if k == 0 else Float32(0.0)
        var w1 = Float32(1.0) if k == 1 else Float32(0.0)
        var w2 = Float32(1.0) if k == 2 else Float32(0.0)
        var w3 = Float32(1.0) if k == 3 else Float32(0.0)
        var rk = render_mesh_pbr_camera_hdr(
            mesh, cam, albedo, params.roughness, params.metallic, Float32(1.0), w0, w1, w2, w3
        )
        var col = List[Float32](capacity=len(fg_indices) * 3)
        for fi in range(len(fg_indices)):
            var b = fg_indices[fi] * 3
            for ch in range(3):
                var d = rk[0][b + ch] - ibl_only[0][b + ch]
                col.append(d if d > Float32(0.0) else Float32(0.0))
        basis.append(col^)
    return fit_light_basis_nnls(basis, target, iters=48)


def render_parametric_sphere_hdr(
    params: ClosedLoopSceneParams, width: Int, height: Int
) -> Tuple[List[Float32], List[UInt8]]:
    """Canonical Cook-Torrance PBR/IBL `NativeMesh` forward pass for default unit sphere."""
    var sphere = _build_default_pbr_sphere_mesh(16, 10)
    return render_mesh_pbr_hdr(sphere, params, width, height)


struct ClosedLoopFitResult(Copyable, ImplicitlyCopyable, Movable):
    var params: ClosedLoopSceneParams
    var fitted_camera: UnrenderCamera
    var light_basis_rmse: Float32
    var initial_loss: Float32
    var final_loss: Float32
    var initial_hdr_flip: Float32
    var final_hdr_flip: Float32
    var final_chamfer_px: Float32
    var iterations: Int

    def __init__(out self):
        self.params = ClosedLoopSceneParams()
        self.fitted_camera = UnrenderCamera()
        self.light_basis_rmse = Float32(0.0)
        self.initial_loss = Float32(1.0)
        self.final_loss = Float32(1.0)
        self.initial_hdr_flip = Float32(1.0)
        self.final_hdr_flip = Float32(1.0)
        self.final_chamfer_px = Float32(0.0)
        self.iterations = 0


def _params_to_vec(p: ClosedLoopSceneParams) -> List[Float32]:
    if p.use_perspective_6dof:
        var v = List[Float32](capacity=11)
        v.append(p.cam_pos_x); v.append(p.cam_pos_y); v.append(p.cam_pos_z)
        v.append(p.cam_yaw_deg); v.append(p.cam_pitch_deg); v.append(p.cam_roll_deg)
        v.append(p.albedo_r); v.append(p.albedo_g); v.append(p.albedo_b)
        v.append(p.roughness); v.append(p.metallic)
        return v^
    var v = List[Float32](capacity=9)
    v.append(p.center_x); v.append(p.center_y); v.append(p.radius_px)
    v.append(p.albedo_r); v.append(p.albedo_g); v.append(p.albedo_b)
    v.append(p.light_intensity); v.append(p.roughness); v.append(p.metallic)
    return v^


def _vec_to_params(v: List[Float32], width: Int, height: Int, template: ClosedLoopSceneParams) -> ClosedLoopSceneParams:
    var out = template
    if template.use_perspective_6dof:
        out.cam_pos_x = max(Float32(-12.0), min(Float32(12.0), v[0]))
        out.cam_pos_y = max(Float32(-12.0), min(Float32(12.0), v[1]))
        out.cam_pos_z = max(Float32(1.2), min(Float32(20.0), v[2]))
        out.cam_yaw_deg = max(Float32(-60.0), min(Float32(60.0), v[3]))
        out.cam_pitch_deg = max(Float32(-60.0), min(Float32(60.0), v[4]))
        out.cam_roll_deg = max(Float32(-45.0), min(Float32(45.0), v[5]))
        out.albedo_r = max(Float32(0.02), min(Float32(1.0), v[6]))
        out.albedo_g = max(Float32(0.02), min(Float32(1.0), v[7]))
        out.albedo_b = max(Float32(0.02), min(Float32(1.0), v[8]))
        out.roughness = max(Float32(0.06), min(Float32(0.95), v[9]))
        out.metallic = max(Float32(0.0), min(Float32(1.0), v[10]))
        return out
    out.center_x = max(Float32(2.0), min(Float32(width - 2), v[0]))
    out.center_y = max(Float32(2.0), min(Float32(height - 2), v[1]))
    out.radius_px = max(Float32(2.0), min(Float32(min(width, height)) * Float32(0.48), v[2]))
    out.albedo_r = max(Float32(0.02), min(Float32(1.0), v[3]))
    out.albedo_g = max(Float32(0.02), min(Float32(1.0), v[4]))
    out.albedo_b = max(Float32(0.02), min(Float32(1.0), v[5]))
    out.light_intensity = max(Float32(0.1), min(Float32(12.0), v[6]))
    out.roughness = max(Float32(0.08), min(Float32(0.95), v[7]))
    out.metallic = max(Float32(0.0), min(Float32(1.0), v[8]))
    return out


def optimize_unrender_closed_loop(
    ref_hdr_rgb: List[Float32],
    ref_mask: List[UInt8],
    width: Int,
    height: Int,
    init_params: ClosedLoopSceneParams,
    iters: Int = 24,
    mesh: NativeMesh = NativeMesh(),
    auto_seed_camera: Bool = False,
) -> ClosedLoopFitResult:
    """Closed-loop SPSA + NNLS light-basis refinement jointly optimizing 6-DoF perspective `UnrenderCamera`
    pose (or 2D sphere pose), albedo, roughness, `metallic`, and `fit_light_basis_nnls` light weights (#017)."""
    var active_mesh = mesh.copy() if len(mesh.indices) >= 3 else _build_default_pbr_sphere_mesh(16, 10)
    var res = ClosedLoopFitResult()
    var cur_template = init_params
    if auto_seed_camera and width >= 8 and height >= 8 and len(ref_hdr_rgb) >= width * height * 3:
        var ref_rgba = _hdr_rgb_to_srgb_rgba(ref_hdr_rgb, width, height)
        var seeded = ClosedLoopSceneParams.from_image_lines(ref_rgba, width, height, cur_template)
        if seeded[0]:
            cur_template = seeded[1]
    var v = _params_to_vec(cur_template)
    var dim = len(v)
    var init_render = render_closed_loop_hdr(active_mesh, cur_template, width, height)
    var init_sc = score_hdr_flip_and_chamfer(init_render[0], ref_hdr_rgb, init_render[1], ref_mask, width, height)
    res.initial_loss = init_sc.total_loss
    res.initial_hdr_flip = init_sc.hdr_flip

    var best_v = v.copy()
    var best_loss = init_sc.total_loss
    var best_flip = init_sc.hdr_flip
    var best_chamfer = init_sc.chamfer_px

    var step_scale = List[Float32](capacity=dim)
    if cur_template.use_perspective_6dof:
        # [cam_x, cam_y, cam_z, yaw_deg, pitch_deg, roll_deg, alb_r, alb_g, alb_b, roughness, metallic]
        step_scale.append(Float32(0.25)); step_scale.append(Float32(0.25)); step_scale.append(Float32(0.35))
        step_scale.append(Float32(4.0)); step_scale.append(Float32(4.0)); step_scale.append(Float32(4.0))
        step_scale.append(Float32(0.15)); step_scale.append(Float32(0.15)); step_scale.append(Float32(0.15))
        step_scale.append(Float32(0.12)); step_scale.append(Float32(0.15))
    else:
        step_scale.append(Float32(1.2)); step_scale.append(Float32(1.2)); step_scale.append(Float32(1.0))
        step_scale.append(Float32(0.15)); step_scale.append(Float32(0.15)); step_scale.append(Float32(0.15))
        step_scale.append(Float32(0.5)); step_scale.append(Float32(0.12)); step_scale.append(Float32(0.15))

    var rng: UInt32 = UInt32(0x9E3779B9)
    for it in range(max(1, iters)):
        res.iterations = it + 1
        var decay = Float32(1.0) / (Float32(1.0) + Float32(it) * Float32(0.08))
        var delta = List[Float32](length=dim, fill=Float32(1.0))
        var vp = best_v.copy()
        var vm = best_v.copy()
        for d in range(dim):
            rng = rng * UInt32(1664525) + UInt32(1013904223)
            var sgn = Float32(1.0) if ((rng >> 31) == UInt32(0)) else Float32(-1.0)
            var ck = step_scale[d] * Float32(0.45) * decay
            delta[d] = sgn * ck
            vp[d] += delta[d]
            vm[d] -= delta[d]
        var pp = _vec_to_params(vp, width, height, cur_template)
        var pm = _vec_to_params(vm, width, height, cur_template)
        var rp = render_closed_loop_hdr(active_mesh, pp, width, height)
        var rm = render_closed_loop_hdr(active_mesh, pm, width, height)
        var sp = score_hdr_flip_and_chamfer(rp[0], ref_hdr_rgb, rp[1], ref_mask, width, height)
        var sm = score_hdr_flip_and_chamfer(rm[0], ref_hdr_rgb, rm[1], ref_mask, width, height)

        if sp.total_loss < best_loss:
            best_loss = sp.total_loss
            best_flip = sp.hdr_flip
            best_chamfer = sp.chamfer_px
            best_v = _params_to_vec(pp)
        if sm.total_loss < best_loss:
            best_loss = sm.total_loss
            best_flip = sm.hdr_flip
            best_chamfer = sm.chamfer_px
            best_v = _params_to_vec(pm)

        var diff = sp.total_loss - sm.total_loss
        var cand = best_v.copy()
        for d in range(dim):
            if abs(delta[d]) > Float32(1.0e-6):
                var g_est = diff / (Float32(2.0) * delta[d])
                var lr = step_scale[d] * step_scale[d] * Float32(0.35) * decay
                var upd = max(-step_scale[d] * decay, min(step_scale[d] * decay, -lr * g_est))
                cand[d] += upd
        var cand_p = _vec_to_params(cand, width, height, cur_template)
        var rc = render_closed_loop_hdr(active_mesh, cand_p, width, height)
        var sc = score_hdr_flip_and_chamfer(rc[0], ref_hdr_rgb, rc[1], ref_mask, width, height)
        if sc.total_loss < best_loss:
            best_loss = sc.total_loss
            best_flip = sc.hdr_flip
            best_chamfer = sc.chamfer_px
            best_v = _params_to_vec(cand_p)

        # Periodically refit 4-basis NNLS lighting weights in 6-DoF perspective mode
        if cur_template.use_perspective_6dof and ((it + 1) % 6 == 0 or it + 1 == max(1, iters)):
            var cur_best_p = _vec_to_params(best_v, width, height, cur_template)
            var lf = _fit_light_basis_weights_for_params(
                active_mesh, cur_best_p, ref_hdr_rgb, ref_mask, width, height
            )
            if len(lf.weights) == 4:
                var with_l = cur_best_p
                with_l.light_w0 = max(Float32(0.0), min(Float32(12.0), lf.weights[0]))
                with_l.light_w1 = max(Float32(0.0), min(Float32(12.0), lf.weights[1]))
                with_l.light_w2 = max(Float32(0.0), min(Float32(12.0), lf.weights[2]))
                with_l.light_w3 = max(Float32(0.0), min(Float32(12.0), lf.weights[3]))
                with_l.light_intensity = max(Float32(0.1), with_l.light_w0 + with_l.light_w1 + with_l.light_w2 + with_l.light_w3)
                var rl = render_closed_loop_hdr(active_mesh, with_l, width, height)
                var sl = score_hdr_flip_and_chamfer(rl[0], ref_hdr_rgb, rl[1], ref_mask, width, height)
                if sl.total_loss <= best_loss + Float32(1.0e-4):
                    best_loss = sl.total_loss
                    best_flip = sl.hdr_flip
                    best_chamfer = sl.chamfer_px
                    cur_template.light_w0 = with_l.light_w0
                    cur_template.light_w1 = with_l.light_w1
                    cur_template.light_w2 = with_l.light_w2
                    cur_template.light_w3 = with_l.light_w3
                    cur_template.light_intensity = with_l.light_intensity
                    res.light_basis_rmse = lf.residual_rmse

    var final_p = _vec_to_params(best_v, width, height, cur_template)
    res.params = final_p
    res.fitted_camera = final_p.to_camera(width, height)
    res.final_loss = best_loss
    res.final_hdr_flip = best_flip
    res.final_chamfer_px = best_chamfer
    return res^


# ---------------------------------------------------------------------------
# 8. Residual Back-Projection onto Triangle `face_weights` -> Next-Best-View
# ---------------------------------------------------------------------------


def backproject_residuals_to_face_weights(
    mesh: NativeMesh,
    cam: UnrenderCamera,
    residual_report: ResidualReport,
    grid_x: Int = 4,
    grid_y: Int = 4,
    base_weight: Float32 = Float32(0.25),
    residual_gain: Float32 = Float32(8.0),
) -> List[Float32]:
    """Back-projects `rank_image_residuals` patch RMSEs onto visible `NativeMesh` triangle `face_weights`."""
    var nt = len(mesh.indices) // 3
    var weights = List[Float32](length=nt, fill=base_weight)
    if nt == 0 or cam.width <= 0 or cam.height <= 0:
        return weights^

    var gx = max(1, grid_x)
    var gy = max(1, grid_y)
    var patch_rmse = List[Float32](length=gx * gy, fill=Float32(0.0))
    for pi in range(len(residual_report.ranked_patches)):
        ref pr = residual_report.ranked_patches[pi]
        if pr.row >= 0 and pr.row < gy and pr.col >= 0 and pr.col < gx:
            patch_rmse[pr.row * gx + pr.col] = pr.rmse

    var rast = render_mesh_pbr_camera_hdr(mesh, cam)
    ref tri_ids = rast[2]
    var err_sum = List[Float64](length=nt, fill=0.0)
    var pix_cnt = List[Int](length=nt, fill=0)

    for y in range(cam.height):
        var row = min(gy - 1, (y * gy) // cam.height)
        for x in range(cam.width):
            var tid = tri_ids[y * cam.width + x]
            if tid >= 0 and tid < nt:
                var col = min(gx - 1, (x * gx) // cam.width)
                err_sum[tid] += Float64(patch_rmse[row * gx + col])
                pix_cnt[tid] += 1

    for t in range(nt):
        if pix_cnt[t] > 0:
            var mean_rmse = Float32(err_sum[t] / Float64(pix_cnt[t]))
            weights[t] = base_weight + residual_gain * mean_rmse
    return weights^


def plan_residual_guided_next_best_views(
    mesh: NativeMesh,
    cam: UnrenderCamera,
    actual_rgba: List[UInt8],
    ref_rgba: List[UInt8],
    width: Int,
    height: Int,
    budget: Int = 4,
    grid_x: Int = 4,
    grid_y: Int = 4,
) -> Tuple[NbvPlanResult, List[Float32], ResidualReport]:
    """Full residual-guided capture loop: `rank_image_residuals` -> triangle `face_weights` -> `plan_next_best_views`."""
    var rep = rank_image_residuals(actual_rgba, ref_rgba, width, height, grid_x, grid_y)
    var fweights = backproject_residuals_to_face_weights(mesh, cam, rep, grid_x, grid_y)
    var plan = plan_next_best_views(mesh, budget=budget, face_weights=fweights)
    return (plan^, fweights^, rep^)
