"""Factored 3D geometry, ray maps, intrinsics recovery & COLMAP/sfm_io export (`flint.ml.map_anything_geom`).

Clean-room 100% Pure Mojo 1.2 port of `facebookresearch/map-anything` geometry utilities
(Apache-2.0; commercial-safe checkpoint: `facebook/map-anything-apache`):
  - Unit quaternion `(x, y, z, w)` <-> 3x3 rotation matrix & view-0 pose canonicalization.
  - Log-norm encoding (`apply_log_to_norm` / `apply_exp_to_norm`), non-zero depth
    normalization (`normalize_depth_non_zero`), and multi-view translation normalization
    (`normalize_pose_translations`).
  - Pinhole ray map synthesis (`get_rays_in_camera_frame` / `get_rays_in_world_frame`).
  - Factored metric 3D reconstruction:
      pts3d_cam   = ray_dirs * depth_along_ray
      pts3d_world = metric_scale * (R_c2w @ pts3d_cam + t_c2w)
  - Closed-form least-squares pinhole intrinsics recovery from predicted unit rays
    (`recover_pinhole_intrinsics_from_rays`).
  - Surface normal estimation, depth/grazing-angle edge masking (`compute_edge_mask`),
    and cross-view depth consistency confidence (`compute_multiview_consistency_confidence`).
  - Direct export to Flint `flint.assets.sfm_io.SfmScene`, COLMAP text files, and PLY.
"""

from std.collections import List
from std.math import abs, acos, cos, exp, log, max, min, sin, sqrt
from flint.assets.sfm_io import (
    SfmCameraIntrinsics,
    SfmImagePose,
    SfmPoint3D,
    SfmScene,
    export_colmap_cameras_txt,
    export_colmap_images_txt,
    export_colmap_points3d_txt,
    opencv_to_flint_pose,
)
from flint.core.math import Quat, Vec3

comptime MAP_ANYTHING_LICENSE: String = "Apache-2.0"
comptime MAP_ANYTHING_APACHE_CHECKPOINT: String = "facebook/map-anything-apache"
comptime MAP_ANYTHING_COMMERCIAL_SAFE: Bool = True
comptime MA_EPS: Float32 = 1e-8


struct MaIntrinsics(Copyable, Movable):
    """Pinhole camera intrinsics `(fx, fy, cx, cy)` for image size `(width, height)`."""

    var fx: Float32
    var fy: Float32
    var cx: Float32
    var cy: Float32
    var width: Int
    var height: Int

    def __init__(
        out self,
        fx: Float32 = 500.0,
        fy: Float32 = 500.0,
        cx: Float32 = 256.0,
        cy: Float32 = 192.0,
        width: Int = 512,
        height: Int = 384,
    ):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height


struct MaPose(Copyable, Movable):
    """Camera-to-world rigid pose with unit quaternion `(qx, qy, qz, qw)` & translation `(tx, ty, tz)`."""

    var qx: Float32
    var qy: Float32
    var qz: Float32
    var qw: Float32
    var tx: Float32
    var ty: Float32
    var tz: Float32

    def __init__(
        out self,
        qx: Float32 = 0.0,
        qy: Float32 = 0.0,
        qz: Float32 = 0.0,
        qw: Float32 = 1.0,
        tx: Float32 = 0.0,
        ty: Float32 = 0.0,
        tz: Float32 = 0.0,
    ):
        var n = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if n > 1e-12:
            var inv = Float32(1.0) / n
            self.qx = qx * inv
            self.qy = qy * inv
            self.qz = qz * inv
            self.qw = qw * inv
        else:
            self.qx = 0.0
            self.qy = 0.0
            self.qz = 0.0
            self.qw = 1.0
        self.tx = tx
        self.ty = ty
        self.tz = tz

    @staticmethod
    def identity() -> MaPose:
        return MaPose(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)

    def to_rotmat9(self) -> List[Float32]:
        """Convert unit `(qx, qy, qz, qw)` -> row-major 3x3 rotation matrix `[9]`."""
        var x = self.qx
        var y = self.qy
        var z = self.qz
        var w = self.qw
        var xx = x * x; var yy = y * y; var zz = z * z
        var xy = x * y; var xz = x * z; var yz = y * z
        var wx = w * x; var wy = w * y; var wz = w * z
        var m = List[Float32](capacity=9)
        m.append(1.0 - 2.0 * (yy + zz))
        m.append(2.0 * (xy - wz))
        m.append(2.0 * (xz + wy))
        m.append(2.0 * (xy + wz))
        m.append(1.0 - 2.0 * (xx + zz))
        m.append(2.0 * (yz - wx))
        m.append(2.0 * (xz - wy))
        m.append(2.0 * (yz + wx))
        m.append(1.0 - 2.0 * (xx + yy))
        return m^

    def inverse(self) -> MaPose:
        """Return world-to-camera pose `T^{-1} = (R^T, -R^T t)`."""
        var iq = MaPose(-self.qx, -self.qy, -self.qz, self.qw, 0.0, 0.0, 0.0)
        var r = iq.to_rotmat9()
        var ntx = -(r[0] * self.tx + r[1] * self.ty + r[2] * self.tz)
        var nty = -(r[3] * self.tx + r[4] * self.ty + r[5] * self.tz)
        var ntz = -(r[6] * self.tx + r[7] * self.ty + r[8] * self.tz)
        return MaPose(iq.qx, iq.qy, iq.qz, iq.qw, ntx, nty, ntz)

    def compose(self, rhs: MaPose) -> MaPose:
        """Return `self @ rhs` in SE(3)."""
        var r = self.to_rotmat9()
        var ntx = r[0] * rhs.tx + r[1] * rhs.ty + r[2] * rhs.tz + self.tx
        var nty = r[3] * rhs.tx + r[4] * rhs.ty + r[5] * rhs.tz + self.ty
        var ntz = r[6] * rhs.tx + r[7] * rhs.ty + r[8] * rhs.tz + self.tz
        var qx = self.qw * rhs.qx + self.qx * rhs.qw + self.qy * rhs.qz - self.qz * rhs.qy
        var qy = self.qw * rhs.qy - self.qx * rhs.qz + self.qy * rhs.qw + self.qz * rhs.qx
        var qz = self.qw * rhs.qz + self.qx * rhs.qy - self.qy * rhs.qx + self.qz * rhs.qw
        var qw = self.qw * rhs.qw - self.qx * rhs.qx - self.qy * rhs.qy - self.qz * rhs.qz
        return MaPose(qx, qy, qz, qw, ntx, nty, ntz)

    def scaled_translation(self, scale: Float32) -> MaPose:
        return MaPose(
            self.qx, self.qy, self.qz, self.qw,
            self.tx * scale, self.ty * scale, self.tz * scale,
        )


def rotmat9_to_quat_xyzw(m: List[Float32]) -> Tuple[Float32, Float32, Float32, Float32]:
    """Convert row-major 3x3 rotation matrix `[9]` -> unit quaternion `(qx, qy, qz, qw)`."""
    var m00 = m[0]; var m01 = m[1]; var m02 = m[2]
    var m10 = m[3]; var m11 = m[4]; var m12 = m[5]
    var m20 = m[6]; var m21 = m[7]; var m22 = m[8]
    var tr = m00 + m11 + m22
    var qx: Float32; var qy: Float32; var qz: Float32; var qw: Float32
    if tr > 0.0:
        var s = sqrt(max(tr + Float32(1.0), MA_EPS)) * Float32(2.0)
        qw = Float32(0.25) * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        var s = sqrt(max(Float32(1.0) + m00 - m11 - m22, MA_EPS)) * Float32(2.0)
        qw = (m21 - m12) / s
        qx = Float32(0.25) * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        var s = sqrt(max(Float32(1.0) + m11 - m00 - m22, MA_EPS)) * Float32(2.0)
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = Float32(0.25) * s
        qz = (m12 + m21) / s
    else:
        var s = sqrt(max(Float32(1.0) + m22 - m00 - m11, MA_EPS)) * Float32(2.0)
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = Float32(0.25) * s
    var n = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    var inv = Float32(1.0) / max(n, MA_EPS)
    if qw < 0.0:
        inv = -inv
    return (qx * inv, qy * inv, qz * inv, qw * inv)


def canonicalize_poses_to_view0(poses: List[MaPose]) -> List[MaPose]:
    """Express all camera-to-world poses in View 0's coordinate frame (`T_0^{-1} @ T_i`)."""
    var n = len(poses)
    var out = List[MaPose](capacity=n)
    if n == 0:
        return out^
    var inv0 = poses[0].inverse()
    for i in range(n):
        var p = inv0.compose(poses[i])
        if poses[i].tx == poses[0].tx and poses[i].ty == poses[0].ty and poses[i].tz == poses[0].tz:
            # rounding would leave a millionth of a metre here, which `normalize_pose_translations` would count as a real distance
            p.tx = 0.0
            p.ty = 0.0
            p.tz = 0.0
        out.append(p^)
    return out^


def apply_log_to_norm_vec3(
    x: Float32, y: Float32, z: Float32
) -> Tuple[Float32, Float32, Float32]:
    """Exact MapAnything `apply_log_to_norm`: `v / max(||v||, 1e-8) * ln(1 + ||v||)`."""
    var d = sqrt(x * x + y * y + z * z)
    var scale = log(Float32(1.0) + d) / max(d, MA_EPS)
    return (x * scale, y * scale, z * scale)


def apply_exp_to_norm_vec3(
    x: Float32, y: Float32, z: Float32
) -> Tuple[Float32, Float32, Float32]:
    """Inverse of `apply_log_to_norm`: `v / max(||v||, 1e-8) * (exp(||v||) - 1)`."""
    var d = sqrt(x * x + y * y + z * z)
    var scale = (exp(min(d, Float32(12.0))) - Float32(1.0)) / max(d, MA_EPS)
    return (x * scale, y * scale, z * scale)


def normalize_depth_non_zero(depth: List[Float32]) -> Tuple[List[Float32], Float32]:
    """Normalize valid `depth > 0` pixels by their mean depth -> `(norm_depth, norm_factor)`."""
    var n = len(depth)
    var valid_sum: Float64 = 0.0
    var valid_cnt = 0
    for i in range(n):
        if depth[i] > 0.0:
            valid_sum += Float64(depth[i])
            valid_cnt += 1
    # with nothing known the factor is tiny, not 1: the model was trained that way
    var norm_factor = max(Float32(valid_sum / (Float64(valid_cnt) + 1e-8)), MA_EPS)
    var inv = Float32(1.0) / norm_factor
    var out = List[Float32](capacity=n)
    for i in range(n):
        out.append(depth[i] * inv if depth[i] > 0.0 else Float32(0.0))
    return (out^, norm_factor)


def normalize_pose_translations(
    poses: List[MaPose],
) -> Tuple[List[MaPose], Float32]:
    """Normalize multi-view pose translations by average L2 norm of non-zero translations."""
    var v_cnt = len(poses)
    var sum_d: Float64 = 0.0
    var nz_cnt = 0
    for i in range(v_cnt):
        var d = sqrt(
            poses[i].tx * poses[i].tx
            + poses[i].ty * poses[i].ty
            + poses[i].tz * poses[i].tz
        )
        if d > 1e-8:
            sum_d += Float64(d)
            nz_cnt += 1
    var norm_factor = Float32(sum_d / (Float64(nz_cnt) + 1e-8))
    # one known camera alone has no distance to scale by; the factor is then tiny, not 1, as the model was trained
    norm_factor = max(norm_factor, MA_EPS)
    var inv = Float32(1.0) / norm_factor
    var out = List[MaPose](capacity=v_cnt)
    for i in range(v_cnt):
        out.append(poses[i].scaled_translation(inv))
    return (out^, norm_factor)


def get_rays_in_camera_frame(
    intr: MaIntrinsics, normalize_unit_sphere: Bool = True
) -> List[Float32]:
    """Compute `[H * W * 3]` pinhole ray directions in camera coordinates."""
    var h = intr.height
    var w = intr.width
    var out = List[Float32](capacity=h * w * 3)
    var inv_fx = Float32(1.0) / max(intr.fx, MA_EPS)
    var inv_fy = Float32(1.0) / max(intr.fy, MA_EPS)
    for y in range(h):
        var ry_base = (Float32(y) - intr.cy) * inv_fy
        for x in range(w):
            var rx = (Float32(x) - intr.cx) * inv_fx
            var ry = ry_base
            var rz = Float32(1.0)
            if normalize_unit_sphere:
                var inv_n = Float32(1.0) / sqrt(rx * rx + ry * ry + rz * rz)
                rx *= inv_n
                ry *= inv_n
                rz *= inv_n
            out.append(rx)
            out.append(ry)
            out.append(rz)
    return out^


def convert_factored_to_pointmap_cpu(
    ray_dirs: List[Float32],
    depth_along_ray: List[Float32],
    pose_c2w: MaPose,
    metric_scale: Float32,
) -> Tuple[List[Float32], List[Float32], List[Float32]]:
    """Reconstruct `(pts3d_cam [N*3], pts3d_world [N*3], depth_z [N])` from MapAnything factored outputs."""
    var n = len(depth_along_ray)
    var r = pose_c2w.to_rotmat9()
    var pts_cam = List[Float32](capacity=n * 3)
    var pts_world = List[Float32](capacity=n * 3)
    var depth_z = List[Float32](capacity=n)
    var tx = pose_c2w.tx * metric_scale
    var ty = pose_c2w.ty * metric_scale
    var tz = pose_c2w.tz * metric_scale
    for i in range(n):
        var d = depth_along_ray[i] * metric_scale
        var cx = ray_dirs[i * 3 + 0] * d
        var cy = ray_dirs[i * 3 + 1] * d
        var cz = ray_dirs[i * 3 + 2] * d
        pts_cam.append(cx)
        pts_cam.append(cy)
        pts_cam.append(cz)
        depth_z.append(cz)
        pts_world.append(r[0] * cx + r[1] * cy + r[2] * cz + tx)
        pts_world.append(r[3] * cx + r[4] * cy + r[5] * cz + ty)
        pts_world.append(r[6] * cx + r[7] * cy + r[8] * cz + tz)
    return (pts_cam^, pts_world^, depth_z^)


def recover_pinhole_intrinsics_from_rays(
    ray_dirs: List[Float32], width: Int, height: Int
) -> MaIntrinsics:
    """Closed-form OLS recovery of `(fx, fy, cx, cy)` from predicted unit ray map `[H*W*3]`.

    Fits `u = fx * (rx/rz) + cx` and `v = fy * (ry/rz) + cy` across all pixels with `rz > 1e-4`.
    """
    var n: Float64 = 0.0
    var sum_ax: Float64 = 0.0; var sum_ax2: Float64 = 0.0
    var sum_u: Float64 = 0.0; var sum_ax_u: Float64 = 0.0
    var sum_ay: Float64 = 0.0; var sum_ay2: Float64 = 0.0
    var sum_v: Float64 = 0.0; var sum_ay_v: Float64 = 0.0

    for y in range(height):
        var fy_p = Float64(y)
        for x in range(width):
            var idx = (y * width + x) * 3
            var rz = Float64(ray_dirs[idx + 2])
            if rz <= 1e-4:
                continue
            var ax = Float64(ray_dirs[idx + 0]) / rz
            var ay = Float64(ray_dirs[idx + 1]) / rz
            var fx_p = Float64(x)
            n += 1.0
            sum_ax += ax; sum_ax2 += ax * ax
            sum_u += fx_p; sum_ax_u += ax * fx_p
            sum_ay += ay; sum_ay2 += ay * ay
            sum_v += fy_p; sum_ay_v += ay * fy_p

    if n < 4.0:
        return MaIntrinsics(Float32(width), Float32(width), Float32(width) * 0.5, Float32(height) * 0.5, width, height)

    var denom_x = n * sum_ax2 - sum_ax * sum_ax
    var denom_y = n * sum_ay2 - sum_ay * sum_ay
    var fx = Float32((n * sum_ax_u - sum_ax * sum_u) / denom_x) if abs(denom_x) > 1e-12 else Float32(width)
    var cx = Float32((sum_u - Float64(fx) * sum_ax) / n)
    var fy = Float32((n * sum_ay_v - sum_ay * sum_v) / denom_y) if abs(denom_y) > 1e-12 else Float32(width)
    var cy = Float32((sum_v - Float64(fy) * sum_ay) / n)
    return MaIntrinsics(max(fx, Float32(1.0)), max(fy, Float32(1.0)), cx, cy, width, height)


def compute_edge_mask_cpu(
    pts3d_cam: List[Float32],
    width: Int,
    height: Int,
    edge_depth_threshold: Float32 = 0.03,
    edge_normal_threshold_deg: Float32 = 5.0,
) -> List[UInt8]:
    """Compute validity mask (1 = keep, 0 = flying-pixel edge) using depth jumps & grazing normals."""
    var n = width * height
    var mask = List[UInt8](length=n, fill=UInt8(1))
    var min_cos = sin(edge_normal_threshold_deg * Float32(3.1415926535 / 180.0))

    for y in range(height):
        for x in range(width):
            var idx = y * width + x
            var z = pts3d_cam[idx * 3 + 2]
            if z <= 1e-4:
                mask[idx] = UInt8(0)
                continue
            if x == 0 or x == width - 1 or y == 0 or y == height - 1:
                continue
            var zl = pts3d_cam[(idx - 1) * 3 + 2]
            var zr = pts3d_cam[(idx + 1) * 3 + 2]
            var zu = pts3d_cam[(idx - width) * 3 + 2]
            var zd = pts3d_cam[(idx + width) * 3 + 2]
            var rel_jump = max(
                max(abs(zr - z), abs(z - zl)),
                max(abs(zd - z), abs(z - zu)),
            ) / max(z, Float32(1e-4))
            if rel_jump > edge_depth_threshold:
                mask[idx] = UInt8(0)
                continue
            # Central-difference surface normal vs view ray
            var dx_x = pts3d_cam[(idx + 1) * 3 + 0] - pts3d_cam[(idx - 1) * 3 + 0]
            var dx_y = pts3d_cam[(idx + 1) * 3 + 1] - pts3d_cam[(idx - 1) * 3 + 1]
            var dx_z = pts3d_cam[(idx + 1) * 3 + 2] - pts3d_cam[(idx - 1) * 3 + 2]
            var dy_x = pts3d_cam[(idx + width) * 3 + 0] - pts3d_cam[(idx - width) * 3 + 0]
            var dy_y = pts3d_cam[(idx + width) * 3 + 1] - pts3d_cam[(idx - width) * 3 + 1]
            var dy_z = pts3d_cam[(idx + width) * 3 + 2] - pts3d_cam[(idx - width) * 3 + 2]
            var nx = dy_y * dx_z - dy_z * dx_y
            var ny = dy_z * dx_x - dy_x * dx_z
            var nz = dy_x * dx_y - dy_y * dx_x
            var nn = sqrt(nx * nx + ny * ny + nz * nz)
            var px = pts3d_cam[idx * 3 + 0]
            var py = pts3d_cam[idx * 3 + 1]
            var pn = sqrt(px * px + py * py + z * z)
            if nn > 1e-10 and pn > 1e-10:
                var cos_ang = abs(nx * px + ny * py + nz * z) / (nn * pn)
                if cos_ang < min_cos:
                    mask[idx] = UInt8(0)
    return mask^


def compute_multiview_consistency_confidence_cpu(
    pts_world_views: List[List[Float32]],
    depth_z_views: List[List[Float32]],
    poses_c2w: List[MaPose],
    intrinsics: List[MaIntrinsics],
    abs_thresh: Float32 = 0.02,
    rel_thresh: Float32 = 0.02,
) -> List[List[Float32]]:
    """Cross-view reprojection depth-consistency confidence in `[0, 1]` across all views."""
    var num_v = len(pts_world_views)
    var inv_poses = List[MaPose](capacity=num_v)
    var inv_rots = List[List[Float32]](capacity=num_v)
    for j in range(num_v):
        var ip = poses_c2w[j].inverse()
        inv_rots.append(ip.to_rotmat9())
        inv_poses.append(ip^)

    var out = List[List[Float32]](capacity=num_v)
    for i in range(num_v):
        var n_px = len(depth_z_views[i])
        var conf = List[Float32](capacity=n_px)
        if num_v <= 1:
            for _ in range(n_px):
                conf.append(1.0)
            out.append(conf^)
            continue
        var denom = Float32(num_v - 1)
        for p in range(n_px):
            var wx = pts_world_views[i][p * 3 + 0]
            var wy = pts_world_views[i][p * 3 + 1]
            var wz = pts_world_views[i][p * 3 + 2]
            var inliers: Float32 = 0.0
            for j in range(num_v):
                if j == i:
                    continue
                var r = inv_rots[j].copy()
                var ip = inv_poses[j].copy()
                var cx = r[0] * wx + r[1] * wy + r[2] * wz + ip.tx
                var cy = r[3] * wx + r[4] * wy + r[5] * wz + ip.ty
                var cz = r[6] * wx + r[7] * wy + r[8] * wz + ip.tz
                if cz <= 1e-4:
                    continue
                var kj = intrinsics[j].copy()
                var u = Int(kj.fx * (cx / cz) + kj.cx + Float32(0.5))
                var v = Int(kj.fy * (cy / cz) + kj.cy + Float32(0.5))
                if u >= 0 and u < kj.width and v >= 0 and v < kj.height:
                    var z_ref = depth_z_views[j][v * kj.width + u]
                    var diff = abs(cz - z_ref)
                    if diff <= abs_thresh or diff <= rel_thresh * max(z_ref, Float32(1e-4)):
                        inliers += 1.0
            conf.append(inliers / denom)
        out.append(conf^)
    return out^


def build_sfm_scene(
    pts_world_views: List[List[Float32]],
    rgb_views: List[List[Float32]],
    masks: List[List[UInt8]],
    poses_c2w: List[MaPose],
    intrinsics: List[MaIntrinsics],
    point_stride: Int = 4,
    convert_to_flint_yup: Bool = False,
) -> SfmScene:
    """Export reconstructed MapAnything views directly into Flint's `flint.assets.sfm_io.SfmScene`."""
    var scene = SfmScene()
    var num_v = len(poses_c2w)
    var next_pt_id = 1
    for v in range(num_v):
        var k = intrinsics[v].copy()
        scene.cameras.append(
            SfmCameraIntrinsics(
                camera_id=v + 1,
                model="PINHOLE",
                width=k.width,
                height=k.height,
                fx=k.fx,
                fy=k.fy,
                cx=k.cx,
                cy=k.cy,
            )
        )
        var p = poses_c2w[v].copy()
        var pos = Vec3(p.tx, p.ty, p.tz)
        var rot = Quat(p.qx, p.qy, p.qz, p.qw)
        if convert_to_flint_yup:
            var fl = opencv_to_flint_pose(pos, rot)
            pos = fl[0]
            rot = fl[1]
        scene.poses.append(
            SfmImagePose(
                image_id=v + 1,
                camera_id=v + 1,
                name="view_" + String(v) + ".png",
                timestamp=Float64(v),
                pos_c2w=pos,
                rot_c2w=rot,
            )
        )
        var n_px = k.width * k.height
        var step = point_stride if point_stride > 0 else 1
        var idx = 0
        while idx < n_px:
            if idx < len(masks[v]) and masks[v][idx] != 0:
                var px = pts_world_views[v][idx * 3 + 0]
                var py = pts_world_views[v][idx * 3 + 1]
                var pz = pts_world_views[v][idx * 3 + 2]
                if convert_to_flint_yup:
                    py = -py
                    pz = -pz
                var cr = Float32(0.8)
                var cg = Float32(0.8)
                var cb = Float32(0.8)
                if len(rgb_views[v]) >= 3 * n_px:
                    cr = min(max(rgb_views[v][0 * n_px + idx], Float32(0.0)), Float32(1.0))
                    cg = min(max(rgb_views[v][1 * n_px + idx], Float32(0.0)), Float32(1.0))
                    cb = min(max(rgb_views[v][2 * n_px + idx], Float32(0.0)), Float32(1.0))
                scene.points.append(
                    SfmPoint3D(
                        point_id=next_pt_id,
                        pos=Vec3(px, py, pz),
                        rgb=Vec3(cr, cg, cb),
                        error=Float32(0.0),
                    )
                )
                next_pt_id += 1
            idx += step
    return scene^


def export_colmap_bundle(scene: SfmScene) -> Tuple[String, String, String]:
    """Emit COLMAP `(cameras.txt, images.txt, points3D.txt)` strings via `flint.assets.sfm_io`."""
    return (
        export_colmap_cameras_txt(scene.cameras),
        export_colmap_images_txt(scene.poses),
        export_colmap_points3d_txt(scene.points),
    )


def export_pointcloud_ply(scene: SfmScene) -> String:
    """Export reconstructed metric 3D point cloud as ASCII PLY (3DGS / MeshLab / Studio ready)."""
    var n = len(scene.points)
    var out = String(
        "ply\nformat ascii 1.0\nelement vertex "
        + String(n)
        + "\nproperty float x\nproperty float y\nproperty float z\n"
        + "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    for i in range(n):
        var pt = scene.points[i]
        var r_i = Int(min(max(pt.rgb.x * Float32(255.0), Float32(0.0)), Float32(255.0)))
        var g_i = Int(min(max(pt.rgb.y * Float32(255.0), Float32(0.0)), Float32(255.0)))
        var b_i = Int(min(max(pt.rgb.z * Float32(255.0), Float32(0.0)), Float32(255.0)))
        out += (
            String(pt.pos.x) + " "
            + String(pt.pos.y) + " "
            + String(pt.pos.z) + " "
            + String(r_i) + " "
            + String(g_i) + " "
            + String(b_i) + "\n"
        )
    return out
