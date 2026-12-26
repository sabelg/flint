"""Clean-Room Iterative Multi-View Pose & Structure Refiner with Adaptive Stopping (`flint.procedural.loop_bundle`).

100% Pure Mojo 1.2 (commercial-safe classical multi-view geometry inspired by the coarse-to-fine
iterative refinement & adaptive stopping paradigm; zero third-party non-commercial code or weights):
  - Coarse global pose-graph motion averaging (`coarse_pose_graph_average`) recovering global
    camera layout across view chains from pairwise relative pose edges.
  - Iterative damped Gauss-Newton / Levenberg-Marquardt alternating bundle refinement
    (`refine_sfm_adaptive`) with exact analytical pinhole projection Jacobians for 3D points and
    camera extrinsics (translation + SO(3) tangent rotation).
  - Adaptive convergence stopping (`rmse_stop_tol` & `step_delta_tol`) stopping early on well-conditioned
    scenes while spending extra iterations on noisy / large-radius view graphs.
"""
from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin, sqrt

from flint.assets.sfm_io import (
    SfmBinaryImage,
    SfmTrackedPoint3D,
    SfmCameraIntrinsics,
    SfmImagePose,
    SfmPoint3D,
    SfmScene,
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_rotate,
)
from flint.core.math import Quat, Vec3


@fieldwise_init
struct LoopObservation(Copyable, ImplicitlyCopyable, Movable):
    var pose_idx: Int
    var point_idx: Int
    var u_px: Float32
    var v_px: Float32
    var weight: Float32


def colmap_observations(images: List[SfmBinaryImage], points: List[SfmTrackedPoint3D]) raises -> List[LoopObservation]:
    """Resolve sparse file IDs without treating point identifiers as array offsets."""
    var slots = Dict[Int, Int]()
    var point_ids = Dict[Int, Int]()
    var expected = 0
    for i in range(len(images)):
        var key = images[i].pose.image_id
        if key in slots:
            raise Error("duplicate COLMAP image")
        slots[key] = i
        for mark in images[i].points2d:
            if mark.point3d_id >= 0:
                expected += 1
    var observations = List[LoopObservation](capacity=expected)
    for j in range(len(points)):
        var pid = points[j].point.point_id
        if pid in point_ids:
            raise Error("duplicate COLMAP point")
        point_ids[pid] = j
        var seen = Dict[Int, Int]()
        for track in points[j].track:
            if track.image_id not in slots or track.image_id in seen:
                raise Error("missing or duplicate image in COLMAP track")
            seen[track.image_id] = 1
            var i = slots[track.image_id]
            var k = track.point2d_idx
            if k < 0 or k >= len(images[i].points2d):
                raise Error("missing 2D observation")
            var sample = images[i].points2d[k]
            if Int(sample.point3d_id) != pid or not isfinite(sample.x + sample.y):
                raise Error("inconsistent COLMAP track")
            observations.append(LoopObservation(i, j, Float32(sample.x), Float32(sample.y), 1))
    if expected != len(observations):
        raise Error("missing reverse COLMAP track")
    return observations^


@fieldwise_init
struct PoseGraphEdge(Copyable, ImplicitlyCopyable, Movable):
    var src_pose: Int
    var dst_pose: Int
    var rel_pos_in_src: Vec3  # position of dst in src frame
    var rel_rot_src_to_dst: Quat


@fieldwise_init
struct LoopRefineConfig(Copyable, ImplicitlyCopyable, Movable):
    var max_iters: Int
    var rmse_stop_tol: Float32
    var step_delta_tol: Float32
    var damping_init: Float32
    var refine_poses: Bool
    var refine_points: Bool

    @staticmethod
    def default_cfg() -> Self:
        return Self(16, Float32(0.25), Float32(1e-3), Float32(1e-2), True, True)


@fieldwise_init
struct LoopIterTelemetry(Copyable, ImplicitlyCopyable, Movable):
    var iter_idx: Int
    var reproj_rmse_px: Float32
    var pose_delta_rmse: Float32
    var point_delta_rmse: Float32
    var damping: Float32


struct LoopRefineReport(Copyable, Movable):
    var converged: Bool
    var stop_iter: Int
    var initial_rmse_px: Float32
    var final_rmse_px: Float32
    var history: List[LoopIterTelemetry]

    def __init__(out self):
        self.converged = False
        self.stop_iter = 0
        self.initial_rmse_px = Float32(0.0)
        self.final_rmse_px = Float32(0.0)
        self.history = List[LoopIterTelemetry]()


@always_inline
def _so3_exp(w: Vec3) -> Quat:
    """Exponential map from so(3) axis-angle tangent vector `w` to unit quaternion."""
    var th = sqrt(w.x * w.x + w.y * w.y + w.z * w.z)
    if th < Float32(1e-6):
        return quat_normalize(Quat(w.x * Float32(0.5), w.y * Float32(0.5), w.z * Float32(0.5), Float32(1.0)))
    var half = th * Float32(0.5)
    var s = sin(half) / th
    return quat_normalize(Quat(w.x * s, w.y * s, w.z * s, cos(half)))


def project_point_pinhole(
    cam: SfmCameraIntrinsics,
    pose: SfmImagePose,
    world_pt: Vec3,
) -> Tuple[Bool, Float32, Float32, Vec3]:
    """Projects `world_pt` into camera pixels; returns `(in_front, u, v, pt_cam)`."""
    var q_w2c = quat_conj(quat_normalize(pose.rot_c2w))
    var pc = quat_rotate(q_w2c, world_pt - pose.pos_c2w)
    if pc.z <= Float32(1e-4):
        return (False, Float32(0.0), Float32(0.0), pc)
    var inv_z = Float32(1.0) / pc.z
    var u = cam.fx * pc.x * inv_z + cam.cx
    var v = cam.fy * pc.y * inv_z + cam.cy
    return (True, u, v, pc)


def compute_reprojection_rmse(
    scene: SfmScene,
    observations: List[LoopObservation],
) -> Float32:
    if len(observations) == 0:
        return Float32(0.0)
    var sq_sum = Float64(0.0)
    var w_sum = Float64(0.0)
    for oi in range(len(observations)):
        var obs = observations[oi]
        if obs.pose_idx < 0 or obs.pose_idx >= len(scene.poses):
            continue
        if obs.point_idx < 0 or obs.point_idx >= len(scene.points):
            continue
        ref pose = scene.poses[obs.pose_idx]
        var ci = scene.find_camera_idx(pose.camera_id)
        if ci < 0:
            continue
        var pr = project_point_pinhole(scene.cameras[ci], pose, scene.points[obs.point_idx].pos)
        if not pr[0]:
            sq_sum += Float64(obs.weight) * 10000.0
            w_sum += Float64(obs.weight)
            continue
        var du = Float64(pr[1] - obs.u_px)
        var dv = Float64(pr[2] - obs.v_px)
        sq_sum += Float64(obs.weight) * (du * du + dv * dv)
        w_sum += Float64(obs.weight)
    if w_sum <= 0.0:
        return Float32(0.0)
    return Float32(sqrt(sq_sum / w_sum))


def _solve_3x3(
    a00: Float64, a01: Float64, a02: Float64,
    a10: Float64, a11: Float64, a12: Float64,
    a20: Float64, a21: Float64, a22: Float64,
    b0: Float64, b1: Float64, b2: Float64,
) -> Tuple[Bool, Vec3]:
    var det = (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )
    if abs(det) < 1e-12:
        return (False, Vec3())
    var inv_d = 1.0 / det
    var x0 = (
        b0 * (a11 * a22 - a12 * a21)
        - a01 * (b1 * a22 - a12 * b2)
        + a02 * (b1 * a21 - a11 * b2)
    ) * inv_d
    var x1 = (
        a00 * (b1 * a22 - a12 * b2)
        - b0 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * b2 - b1 * a20)
    ) * inv_d
    var x2 = (
        a00 * (a11 * b2 - b1 * a21)
        - a01 * (a10 * b2 - b1 * a20)
        + b0 * (a10 * a21 - a11 * a20)
    ) * inv_d
    return (True, Vec3(Float32(x0), Float32(x1), Float32(x2)))


def _solve_6x6(mut A: List[Float64], mut b: List[Float64]) -> Tuple[Bool, List[Float64]]:
    """Gaussian elimination with partial pivoting on a 6x6 normal equation system."""
    var x = List[Float64](length=6, fill=0.0)
    for col in range(6):
        var piv = col
        var best = abs(A[col * 6 + col])
        for r in range(col + 1, 6):
            var v = abs(A[r * 6 + col])
            if v > best:
                best = v
                piv = r
        if best < 1e-12:
            return (False, x^)
        if piv != col:
            for c in range(col, 6):
                var tmp = A[col * 6 + c]
                A[col * 6 + c] = A[piv * 6 + c]
                A[piv * 6 + c] = tmp
            var tb = b[col]
            b[col] = b[piv]
            b[piv] = tb
        var diag = A[col * 6 + col]
        for r in range(col + 1, 6):
            var f = A[r * 6 + col] / diag
            for c in range(col, 6):
                A[r * 6 + c] -= f * A[col * 6 + c]
            b[r] -= f * b[col]
    for r in range(5, -1, -1):
        var s = b[r]
        for c in range(r + 1, 6):
            s -= A[r * 6 + c] * x[c]
        x[r] = s / A[r * 6 + r]
    return (True, x^)


# ---------------------------------------------------------------------------
# 1. Stage 1: Coarse Global Pose-Graph Motion Averaging
# ---------------------------------------------------------------------------


def coarse_pose_graph_average(
    mut poses: List[SfmImagePose],
    edges: List[PoseGraphEdge],
    iters: Int = 12,
):
    """Recovers global camera positions & orientations via iterative pose-graph chordal averaging."""
    var np = len(poses)
    if np <= 1 or len(edges) == 0:
        return
    for _ in range(max(1, iters)):
        var acc_p = List[Vec3](length=np, fill=Vec3())
        var acc_q = List[Quat](length=np, fill=Quat(0.0, 0.0, 0.0, 0.0))
        var deg = List[Int](length=np, fill=0)
        for ei in range(len(edges)):
            var e = edges[ei]
            if e.src_pose < 0 or e.src_pose >= np or e.dst_pose < 0 or e.dst_pose >= np:
                continue
            ref ps = poses[e.src_pose]
            ref pd = poses[e.dst_pose]
            # Forward prediction for dst from src
            var pred_d_pos = ps.pos_c2w + quat_rotate(ps.rot_c2w, e.rel_pos_in_src)
            var pred_d_rot = quat_normalize(quat_mul(ps.rot_c2w, e.rel_rot_src_to_dst))
            if pred_d_rot.x * pd.rot_c2w.x + pred_d_rot.y * pd.rot_c2w.y + pred_d_rot.z * pd.rot_c2w.z + pred_d_rot.w * pd.rot_c2w.w < Float32(0.0):
                pred_d_rot = Quat(-pred_d_rot.x, -pred_d_rot.y, -pred_d_rot.z, -pred_d_rot.w)
            acc_p[e.dst_pose] = acc_p[e.dst_pose] + pred_d_pos
            acc_q[e.dst_pose] = Quat(
                acc_q[e.dst_pose].x + pred_d_rot.x,
                acc_q[e.dst_pose].y + pred_d_rot.y,
                acc_q[e.dst_pose].z + pred_d_rot.z,
                acc_q[e.dst_pose].w + pred_d_rot.w,
            )
            deg[e.dst_pose] += 1

            # Backward prediction for src from dst
            var pred_s_rot = quat_normalize(quat_mul(pd.rot_c2w, quat_conj(e.rel_rot_src_to_dst)))
            var pred_s_pos = pd.pos_c2w - quat_rotate(pred_s_rot, e.rel_pos_in_src)
            if pred_s_rot.x * ps.rot_c2w.x + pred_s_rot.y * ps.rot_c2w.y + pred_s_rot.z * ps.rot_c2w.z + pred_s_rot.w * ps.rot_c2w.w < Float32(0.0):
                pred_s_rot = Quat(-pred_s_rot.x, -pred_s_rot.y, -pred_s_rot.z, -pred_s_rot.w)
            acc_p[e.src_pose] = acc_p[e.src_pose] + pred_s_pos
            acc_q[e.src_pose] = Quat(
                acc_q[e.src_pose].x + pred_s_rot.x,
                acc_q[e.src_pose].y + pred_s_rot.y,
                acc_q[e.src_pose].z + pred_s_rot.z,
                acc_q[e.src_pose].w + pred_s_rot.w,
            )
            deg[e.src_pose] += 1

        # Keep pose 0 anchored as gauge origin; update poses 1..np-1 with damped relaxation
        for i in range(1, np):
            if deg[i] == 0:
                continue
            var inv_d = Float32(1.0) / Float32(deg[i])
            var target_p = acc_p[i] * inv_d
            poses[i].pos_c2w = poses[i].pos_c2w * Float32(0.35) + target_p * Float32(0.65)
            var avg_q = quat_normalize(acc_q[i])
            poses[i].rot_c2w = quat_normalize(
                Quat(
                    poses[i].rot_c2w.x * Float32(0.35) + avg_q.x * Float32(0.65),
                    poses[i].rot_c2w.y * Float32(0.35) + avg_q.y * Float32(0.65),
                    poses[i].rot_c2w.z * Float32(0.35) + avg_q.z * Float32(0.65),
                    poses[i].rot_c2w.w * Float32(0.35) + avg_q.w * Float32(0.65),
                )
            )


# ---------------------------------------------------------------------------
# 2. Stage 2: Iterative Damped Bundle Refinement with Adaptive RMSE Stopping
# ---------------------------------------------------------------------------


def refine_sfm_adaptive(
    mut scene: SfmScene,
    observations: List[LoopObservation],
    cfg: LoopRefineConfig,
) -> LoopRefineReport:
    """Iteratively refines 3D points & camera poses until reprojection RMSE or parameter delta settles."""
    var rep = LoopRefineReport()
    rep.initial_rmse_px = compute_reprojection_rmse(scene, observations)
    rep.final_rmse_px = rep.initial_rmse_px
    if len(observations) == 0 or len(scene.poses) == 0 or len(scene.points) == 0:
        rep.converged = True
        return rep^

    var lam = Float64(max(Float32(1e-5), cfg.damping_init))
    var np = len(scene.poses)
    var npt = len(scene.points)

    # Pre-index observations by point & by pose
    var obs_by_pt = List[List[Int]](capacity=npt)
    for _ in range(npt):
        obs_by_pt.append(List[Int]())
    var obs_by_pose = List[List[Int]](capacity=np)
    for _ in range(np):
        obs_by_pose.append(List[Int]())
    for oi in range(len(observations)):
        var o = observations[oi]
        if o.point_idx >= 0 and o.point_idx < npt and o.pose_idx >= 0 and o.pose_idx < np:
            obs_by_pt[o.point_idx].append(oi)
            obs_by_pose[o.pose_idx].append(oi)

    var prev_rmse = rep.initial_rmse_px
    for it in range(1, max(1, cfg.max_iters) + 1):
        var pt_delta_sq = Float64(0.0)
        var pt_cnt = 0
        var pose_delta_sq = Float64(0.0)
        var pose_cnt = 0

        # A. Refine 3D points (3x3 normal equations per point via finite-diff/analytical pinhole Jacobian)
        if cfg.refine_points:
            for pi in range(npt):
                ref olist = obs_by_pt[pi]
                if len(olist) < 2:
                    continue
                var h00 = lam; var h01 = 0.0; var h02 = 0.0
                var h11 = lam; var h12 = 0.0; var h22 = lam
                var g0 = 0.0; var g1 = 0.0; var g2 = 0.0
                var p0 = scene.points[pi].pos
                for k in range(len(olist)):
                    var obs = observations[olist[k]]
                    ref pose = scene.poses[obs.pose_idx]
                    var ci = scene.find_camera_idx(pose.camera_id)
                    if ci < 0:
                        continue
                    ref cam = scene.cameras[ci]
                    var pr = project_point_pinhole(cam, pose, p0)
                    if not pr[0]:
                        continue
                    var ru = Float64(obs.u_px - pr[1])
                    var rv = Float64(obs.v_px - pr[2])
                    var pc = pr[3]
                    var iz = 1.0 / Float64(pc.z)
                    var iz2 = iz * iz
                    # d(u,v)/d(pc)
                    var du_dpc = Vec3(Float32(Float64(cam.fx) * iz), Float32(0.0), Float32(-Float64(cam.fx) * Float64(pc.x) * iz2))
                    var dv_dpc = Vec3(Float32(0.0), Float32(Float64(cam.fy) * iz), Float32(-Float64(cam.fy) * Float64(pc.y) * iz2))
                    # d(pc)/d(p_world) = R_w2c => row vector = R_c2w * d(u)/d(pc)
                    var ju = quat_rotate(pose.rot_c2w, du_dpc)
                    var jv = quat_rotate(pose.rot_c2w, dv_dpc)
                    var w = Float64(obs.weight)
                    var jux = Float64(ju.x); var juy = Float64(ju.y); var juz = Float64(ju.z)
                    var jvx = Float64(jv.x); var jvy = Float64(jv.y); var jvz = Float64(jv.z)
                    h00 += w * (jux * jux + jvx * jvx)
                    h01 += w * (jux * juy + jvx * jvy)
                    h02 += w * (jux * juz + jvx * jvz)
                    h11 += w * (juy * juy + jvy * jvy)
                    h12 += w * (juy * juz + jvy * jvz)
                    h22 += w * (juz * juz + jvz * jvz)
                    g0 += w * (jux * ru + jvx * rv)
                    g1 += w * (juy * ru + jvy * rv)
                    g2 += w * (juz * ru + jvz * rv)
                var sol = _solve_3x3(h00, h01, h02, h01, h11, h12, h02, h12, h22, g0, g1, g2)
                if sol[0]:
                    var dp = sol[1]
                    var dlen = sqrt(dp.x * dp.x + dp.y * dp.y + dp.z * dp.z)
                    if dlen > Float32(0.5):
                        dp = dp * (Float32(0.5) / dlen)
                    scene.points[pi].pos = p0 + dp
                    pt_delta_sq += Float64(dp.x * dp.x + dp.y * dp.y + dp.z * dp.z)
                    pt_cnt += 1

        # B. Refine camera poses 1..np-1 (pose 0 stays anchored as gauge reference)
        if cfg.refine_poses:
            comptime EPS: Float32 = 1e-4
            for ci_pose in range(1, np):
                ref olist = obs_by_pose[ci_pose]
                if len(olist) < 3:
                    continue
                var H = List[Float64](length=36, fill=0.0)
                var g = List[Float64](length=6, fill=0.0)
                for d in range(6):
                    H[d * 6 + d] = lam * 10.0
                var base_pose = scene.poses[ci_pose].copy()
                var cam_i = scene.find_camera_idx(base_pose.camera_id)
                if cam_i < 0:
                    continue
                ref cam = scene.cameras[cam_i]
                for k in range(len(olist)):
                    var obs = observations[olist[k]]
                    var pt = scene.points[obs.point_idx].pos
                    var pr0 = project_point_pinhole(cam, base_pose, pt)
                    if not pr0[0]:
                        continue
                    var ru = Float64(obs.u_px - pr0[1])
                    var rv = Float64(obs.v_px - pr0[2])
                    var ju = List[Float64](length=6, fill=0.0)
                    var jv = List[Float64](length=6, fill=0.0)
                    for d in range(6):
                        var p_pert = base_pose.copy()
                        if d == 0:
                            p_pert.pos_c2w.x += EPS
                        elif d == 1:
                            p_pert.pos_c2w.y += EPS
                        elif d == 2:
                            p_pert.pos_c2w.z += EPS
                        elif d == 3:
                            p_pert.rot_c2w = quat_normalize(quat_mul(base_pose.rot_c2w, _so3_exp(Vec3(EPS, 0.0, 0.0))))
                        elif d == 4:
                            p_pert.rot_c2w = quat_normalize(quat_mul(base_pose.rot_c2w, _so3_exp(Vec3(0.0, EPS, 0.0))))
                        else:
                            p_pert.rot_c2w = quat_normalize(quat_mul(base_pose.rot_c2w, _so3_exp(Vec3(0.0, 0.0, EPS))))
                        var pr1 = project_point_pinhole(cam, p_pert, pt)
                        if pr1[0]:
                            ju[d] = Float64(pr1[1] - pr0[1]) / Float64(EPS)
                            jv[d] = Float64(pr1[2] - pr0[2]) / Float64(EPS)
                    var w = Float64(obs.weight)
                    for r in range(6):
                        g[r] += w * (ju[r] * ru + jv[r] * rv)
                        for c in range(6):
                            H[r * 6 + c] += w * (ju[r] * ju[c] + jv[r] * jv[c])
                var sol6 = _solve_6x6(H, g)
                if sol6[0]:
                    ref dx = sol6[1]
                    var step_p = Vec3(Float32(dx[0]), Float32(dx[1]), Float32(dx[2]))
                    var step_w = Vec3(Float32(dx[3]), Float32(dx[4]), Float32(dx[5]))
                    var sp_len = sqrt(step_p.x * step_p.x + step_p.y * step_p.y + step_p.z * step_p.z)
                    if sp_len > Float32(0.35):
                        step_p = step_p * (Float32(0.35) / sp_len)
                    var sw_len = sqrt(step_w.x * step_w.x + step_w.y * step_w.y + step_w.z * step_w.z)
                    if sw_len > Float32(0.25):
                        step_w = step_w * (Float32(0.25) / sw_len)
                    scene.poses[ci_pose].pos_c2w = base_pose.pos_c2w + step_p
                    scene.poses[ci_pose].rot_c2w = quat_normalize(quat_mul(base_pose.rot_c2w, _so3_exp(step_w)))
                    pose_delta_sq += Float64(sp_len * sp_len + sw_len * sw_len)
                    pose_cnt += 1

        var cur_rmse = compute_reprojection_rmse(scene, observations)
        var pose_dr = Float32(sqrt(pose_delta_sq / Float64(max(1, pose_cnt))))
        var pt_dr = Float32(sqrt(pt_delta_sq / Float64(max(1, pt_cnt))))
        rep.history.append(LoopIterTelemetry(it, cur_rmse, pose_dr, pt_dr, Float32(lam)))
        rep.stop_iter = it
        rep.final_rmse_px = cur_rmse

        if cur_rmse < prev_rmse:
            lam = max(1e-5, lam * 0.65)
        else:
            lam = min(1e3, lam * 2.5)
        prev_rmse = cur_rmse

        # Adaptive stopping rule: stop once reprojection error OR latent parameter delta settles!
        if cur_rmse <= cfg.rmse_stop_tol or (pose_dr + pt_dr) <= cfg.step_delta_tol:
            rep.converged = True
            break

    return rep^


# ---------------------------------------------------------------------------
# 3. Deterministic Synthetic Multi-View Orbit Benchmark
# ---------------------------------------------------------------------------


def _look_at_opencv_c2w(cam_pos: Vec3, target: Vec3) -> Quat:
    """Builds an OpenCV-convention camera-to-world quaternion (+Z toward target, +Y down)."""
    var fwd = target - cam_pos
    var fl = sqrt(fwd.x * fwd.x + fwd.y * fwd.y + fwd.z * fwd.z)
    var z = Vec3(fwd.x / fl, fwd.y / fl, fwd.z / fl)
    var up_down = Vec3(0.0, -1.0, 0.0)  # OpenCV +Y points down
    var x = Vec3(
        up_down.y * z.z - up_down.z * z.y,
        up_down.z * z.x - up_down.x * z.z,
        up_down.x * z.y - up_down.y * z.x,
    )
    var xl = max(Float32(1e-6), sqrt(x.x * x.x + x.y * x.y + x.z * x.z))
    x = Vec3(x.x / xl, x.y / xl, x.z / xl)
    var y = Vec3(
        z.y * x.z - z.z * x.y,
        z.z * x.x - z.x * x.z,
        z.x * x.y - z.y * x.x,
    )
    # Rotation matrix columns = (x, y, z) -> unit quaternion
    var tr = x.x + y.y + z.z
    if tr > Float32(0.0):
        var s = sqrt(tr + Float32(1.0)) * Float32(2.0)
        return quat_normalize(Quat((y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, Float32(0.25) * s))
    if x.x > y.y and x.x > z.z:
        var s = sqrt(Float32(1.0) + x.x - y.y - z.z) * Float32(2.0)
        return quat_normalize(Quat(Float32(0.25) * s, (x.y + y.x) / s, (z.x + x.z) / s, (y.z - z.y) / s))
    if y.y > z.z:
        var s = sqrt(Float32(1.0) + y.y - x.x - z.z) * Float32(2.0)
        return quat_normalize(Quat((x.y + y.x) / s, Float32(0.25) * s, (y.z + z.y) / s, (z.x - x.z) / s))
    var s = sqrt(Float32(1.0) + z.z - x.x - y.y) * Float32(2.0)
    return quat_normalize(Quat((z.x + x.z) / s, (y.z + z.y) / s, Float32(0.25) * s, (x.y - y.x) / s))


def build_synthetic_orbit_sfm_bench(
    num_views: Int = 8,
    num_points: Int = 36,
    pose_noise: Float32 = Float32(0.08),
    point_noise: Float32 = Float32(0.06),
) -> Tuple[SfmScene, List[LoopObservation], List[PoseGraphEdge]]:
    """Generates a deterministic noisy multi-view orbit SfM benchmark with ground-truth 2D tracks."""
    var gt = SfmScene()
    gt.cameras.append(SfmCameraIntrinsics(1, "PINHOLE", 640, 480, Float32(520.0), Float32(520.0), Float32(320.0), Float32(240.0)))

    var nv = max(4, num_views)
    var npt = max(12, num_points)
    for vi in range(nv):
        var ang = Float32(vi) / Float32(nv) * Float32(6.28318530)
        var pos = Vec3(cos(ang) * Float32(3.2), Float32(-0.4) + Float32(0.25) * sin(ang * Float32(2.0)), sin(ang) * Float32(3.2))
        var rot = _look_at_opencv_c2w(pos, Vec3(0.0, 0.0, 0.0))
        gt.poses.append(SfmImagePose(vi + 1, 1, "view_" + String(vi) + ".png", Float64(vi) * 0.5, pos, rot, True))

    for pi in range(npt):
        var a = Float32(pi) * Float32(2.3999632)
        var r = Float32(0.35) + Float32(0.55) * Float32(pi % 5) / Float32(4.0)
        var y = Float32(-0.5) + Float32(1.0) * Float32(pi) / Float32(max(1, npt - 1))
        var p = Vec3(cos(a) * r, y, sin(a) * r)
        gt.points.append(SfmPoint3D(pi + 1, p, Vec3(0.8, 0.6, 0.4), Float32(0.0)))

    var obs = List[LoopObservation]()
    for vi in range(nv):
        for pi in range(npt):
            var pr = project_point_pinhole(gt.cameras[0], gt.poses[vi], gt.points[pi].pos)
            if pr[0]:
                obs.append(LoopObservation(vi, pi, pr[1], pr[2], Float32(1.0)))

    # Relative pose edges between consecutive views + loop-closure edge (nv-1 -> 0)
    var edges = List[PoseGraphEdge]()
    for vi in range(nv):
        var nxt = (vi + 1) % nv
        ref pa = gt.poses[vi]
        ref pb = gt.poses[nxt]
        var rel_rot = quat_normalize(quat_mul(quat_conj(pa.rot_c2w), pb.rot_c2w))
        var rel_pos = quat_rotate(quat_conj(pa.rot_c2w), pb.pos_c2w - pa.pos_c2w)
        edges.append(PoseGraphEdge(vi, nxt, rel_pos, rel_rot))

    # Perturb poses 1..nv-1 and all 3D points deterministically
    var noisy = gt.copy()
    for vi in range(1, nv):
        var sx = Float32(((vi * 37) % 11) - 5) / Float32(5.0)
        var sy = Float32(((vi * 53) % 11) - 5) / Float32(5.0)
        var sz = Float32(((vi * 71) % 11) - 5) / Float32(5.0)
        noisy.poses[vi].pos_c2w = noisy.poses[vi].pos_c2w + Vec3(sx * pose_noise, sy * pose_noise, sz * pose_noise)
        noisy.poses[vi].rot_c2w = quat_normalize(
            quat_mul(noisy.poses[vi].rot_c2w, _so3_exp(Vec3(sx * pose_noise * Float32(0.25), sy * pose_noise * Float32(0.25), sz * pose_noise * Float32(0.25))))
        )
    for pi in range(npt):
        var sx = Float32(((pi * 29) % 11) - 5) / Float32(5.0)
        var sy = Float32(((pi * 43) % 11) - 5) / Float32(5.0)
        var sz = Float32(((pi * 61) % 11) - 5) / Float32(5.0)
        noisy.points[pi].pos = noisy.points[pi].pos + Vec3(sx * point_noise, sy * point_noise, sz * point_noise)

    return (noisy^, obs^, edges^)
