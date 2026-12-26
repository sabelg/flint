"""Core kinematics, deformation rig, UDIM, landmarks & RLS math for Google GNM (`flint.ml.gnm_math`).

Clean-room 100% Pure Mojo 1.3 port of `google/GNM` (Apache-2.0):
  - Singularity-free Rodrigues `axis_angle_to_rotmat` and 4-branch Shepperd quaternion
    `rotmat_to_axis_angle` (matching `gnm/shape/gnm_common.py`).
  - Extrinsic XYZ Euler extraction for `EyeLookConverter`.
  - `JointRotationFrame` (`WORLD_ALIGNED` <-> `BONE_ALIGNED`) conversion.
  - Hierarchical Forward Kinematics (`joint_transforms_world`) and Linear Blend Skinning.
  - `DeformationRig` with helper twist joints, exact swing-twist decomposition around the
    bone X-axis (degree-2 Taylor below `1e-5`), and `collapsed_skinning_weights`.
  - UDIM tile layout (`UdimTile` 1001..1007) and face UV tile offsetting (`gnm_udim.py`).
  - Barycentric 3D landmark extraction (`LandmarkConfig`) and area-weighted unit vertex normals.
  - Tikhonov-regularized least squares (`RegularizedLeastSquares`) via Cholesky factorization.
"""

from std.collections import Dict, List
from std.math import abs, atan2, cos, isfinite, max, min, sin, sqrt

comptime GNM_EPSILON: Float32 = 1e-8
comptime NO_TWIST_DRIVER: Int = -1
comptime SMALL_HALF_ANGLE_SQ: Float32 = 1e-5

# Joint rotation coordinate frames (matches gnm_data_schema.JointRotationFrame)
comptime ROT_FRAME_WORLD_ALIGNED: Int = 0
comptime ROT_FRAME_BONE_ALIGNED: Int = 1

# Mari / OpenUSD UDIM tile numbering (matches gnm_udim.UdimTile)
comptime UDIM_FIRST_TILE: Int = 1001
comptime UDIM_TILES_PER_ROW: Int = 10
comptime UDIM_SKIN: Int = 1001
comptime UDIM_LEFT_EYE_INTERIOR: Int = 1002
comptime UDIM_LEFT_EYE_EXTERIOR: Int = 1003
comptime UDIM_RIGHT_EYE_INTERIOR: Int = 1004
comptime UDIM_RIGHT_EYE_EXTERIOR: Int = 1005
comptime UDIM_TEETH_AND_GUMS: Int = 1006
comptime UDIM_TONGUE: Int = 1007


struct Mat3(Copyable, Movable):
    """Row-major 3x3 matrix."""

    var m00: Float32
    var m01: Float32
    var m02: Float32
    var m10: Float32
    var m11: Float32
    var m12: Float32
    var m20: Float32
    var m21: Float32
    var m22: Float32

    def __init__(
        out self,
        m00: Float32 = 1.0,
        m01: Float32 = 0.0,
        m02: Float32 = 0.0,
        m10: Float32 = 0.0,
        m11: Float32 = 1.0,
        m12: Float32 = 0.0,
        m20: Float32 = 0.0,
        m21: Float32 = 0.0,
        m22: Float32 = 1.0,
    ):
        self.m00 = m00
        self.m01 = m01
        self.m02 = m02
        self.m10 = m10
        self.m11 = m11
        self.m12 = m12
        self.m20 = m20
        self.m21 = m21
        self.m22 = m22

    @staticmethod
    def identity() -> Mat3:
        return Mat3()

    def transpose(self) -> Mat3:
        return Mat3(
            self.m00, self.m10, self.m20,
            self.m01, self.m11, self.m21,
            self.m02, self.m12, self.m22,
        )

    def mul_mat(self, b: Mat3) -> Mat3:
        return Mat3(
            self.m00 * b.m00 + self.m01 * b.m10 + self.m02 * b.m20,
            self.m00 * b.m01 + self.m01 * b.m11 + self.m02 * b.m21,
            self.m00 * b.m02 + self.m01 * b.m12 + self.m02 * b.m22,
            self.m10 * b.m00 + self.m11 * b.m10 + self.m12 * b.m20,
            self.m10 * b.m01 + self.m11 * b.m11 + self.m12 * b.m21,
            self.m10 * b.m02 + self.m11 * b.m12 + self.m12 * b.m22,
            self.m20 * b.m00 + self.m21 * b.m10 + self.m22 * b.m20,
            self.m20 * b.m01 + self.m21 * b.m11 + self.m22 * b.m21,
            self.m20 * b.m02 + self.m21 * b.m12 + self.m22 * b.m22,
        )

    def mul_vec(self, x: Float32, y: Float32, z: Float32) -> Tuple[Float32, Float32, Float32]:
        return (
            self.m00 * x + self.m01 * y + self.m02 * z,
            self.m10 * x + self.m11 * y + self.m12 * z,
            self.m20 * x + self.m21 * y + self.m22 * z,
        )


struct Mat4(Copyable, Movable):
    """Row-major rigid/affine 4x4 transform (bottom row implicitly [0, 0, 0, 1])."""

    var r: Mat3
    var tx: Float32
    var ty: Float32
    var tz: Float32

    def __init__(
        out self,
        var r: Mat3 = Mat3(),
        tx: Float32 = 0.0,
        ty: Float32 = 0.0,
        tz: Float32 = 0.0,
    ):
        self.r = r^
        self.tx = tx
        self.ty = ty
        self.tz = tz

    @staticmethod
    def identity() -> Mat4:
        return Mat4(Mat3.identity(), 0.0, 0.0, 0.0)

    def mul_mat4(self, b: Mat4) -> Mat4:
        var nr = self.r.mul_mat(b.r)
        var t = self.r.mul_vec(b.tx, b.ty, b.tz)
        return Mat4(nr^, t[0] + self.tx, t[1] + self.ty, t[2] + self.tz)

    def transform_point(
        self, x: Float32, y: Float32, z: Float32
    ) -> Tuple[Float32, Float32, Float32]:
        var p = self.r.mul_vec(x, y, z)
        return (p[0] + self.tx, p[1] + self.ty, p[2] + self.tz)

    def write_flat_16(self, mut dst: List[Float32], offset: Int):
        """Write full row-major 4x4 matrix (16 floats) into `dst[offset : offset+16]`."""
        dst[offset + 0] = self.r.m00
        dst[offset + 1] = self.r.m01
        dst[offset + 2] = self.r.m02
        dst[offset + 3] = self.tx
        dst[offset + 4] = self.r.m10
        dst[offset + 5] = self.r.m11
        dst[offset + 6] = self.r.m12
        dst[offset + 7] = self.ty
        dst[offset + 8] = self.r.m20
        dst[offset + 9] = self.r.m21
        dst[offset + 10] = self.r.m22
        dst[offset + 11] = self.tz
        dst[offset + 12] = 0.0
        dst[offset + 13] = 0.0
        dst[offset + 14] = 0.0
        dst[offset + 15] = 1.0


def axis_angle_to_rotmat(
    rx: Float32, ry: Float32, rz: Float32, eps: Float32 = GNM_EPSILON
) -> Mat3:
    """Rodrigues formula: R = I + sin(theta)*K + (1 - cos(theta))*K^2."""
    var norm_sq = rx * rx + ry * ry + rz * rz
    if norm_sq < 1e-12:
        # First-order small-angle expansion avoids division noise and matches R(0) = I.
        return Mat3(
            1.0, -rz, ry,
            rz, 1.0, -rx,
            -ry, rx, 1.0,
        )
    var angle = sqrt(max(norm_sq, eps))
    var inv_a = Float32(1.0) / angle
    var ax = rx * inv_a
    var ay = ry * inv_a
    var az = rz * inv_a
    var s = sin(angle)
    var c = cos(angle)
    var omc = Float32(1.0) - c
    # K = [[0, -az, ay], [az, 0, -ax], [-ay, ax, 0]]
    # K^2 = [[-(ay^2+az^2), ax*ay, ax*az], ...]
    var xx = ax * ax
    var yy = ay * ay
    var zz = az * az
    var xy = ax * ay
    var xz = ax * az
    var yz = ay * az
    return Mat3(
        1.0 + omc * (-(yy + zz)),
        -s * az + omc * xy,
        s * ay + omc * xz,
        s * az + omc * xy,
        1.0 + omc * (-(xx + zz)),
        -s * ax + omc * yz,
        -s * ay + omc * xz,
        s * ax + omc * yz,
        1.0 + omc * (-(xx + yy)),
    )


def rotmat_to_axis_angle(
    m: Mat3, eps: Float32 = GNM_EPSILON
) -> Tuple[Float32, Float32, Float32]:
    """Singularity-free 3x3 rotation matrix -> axis-angle via 4-branch Shepperd quaternion."""
    var t1 = m.m00 + m.m11 + m.m22
    var w: Float32
    var x: Float32
    var y: Float32
    var z: Float32
    if t1 > 0.0:
        var s = sqrt(max(t1 + Float32(1.0), eps)) * Float32(2.0)
        w = Float32(0.25) * s
        x = (m.m21 - m.m12) / s
        y = (m.m02 - m.m20) / s
        z = (m.m10 - m.m01) / s
    elif m.m00 > m.m11 and m.m00 > m.m22:
        var s = sqrt(max(Float32(1.0) + m.m00 - m.m11 - m.m22, eps)) * Float32(2.0)
        w = (m.m21 - m.m12) / s
        x = Float32(0.25) * s
        y = (m.m01 + m.m10) / s
        z = (m.m02 + m.m20) / s
    elif m.m11 > m.m22:
        var s = sqrt(max(Float32(1.0) + m.m11 - m.m00 - m.m22, eps)) * Float32(2.0)
        w = (m.m02 - m.m20) / s
        x = (m.m01 + m.m10) / s
        y = Float32(0.25) * s
        z = (m.m12 + m.m21) / s
    else:
        var s = sqrt(max(Float32(1.0) + m.m22 - m.m00 - m.m11, eps)) * Float32(2.0)
        w = (m.m10 - m.m01) / s
        x = (m.m02 + m.m20) / s
        y = (m.m12 + m.m21) / s
        z = Float32(0.25) * s

    if w < 0.0:
        w = -w
        x = -x
        y = -y
        z = -z
    var d = sqrt(max(x * x + y * y + z * z, Float32(0.0)))
    var alpha = atan2(d, w)
    var scale = (alpha / d) if d > 1e-12 else Float32(1.0)
    var two_s = Float32(2.0) * scale
    return (two_s * x, two_s * y, two_s * z)


def rotmat_to_extrinsic_xyz_euler(m: Mat3) -> Tuple[Float32, Float32, Float32]:
    """Extract extrinsic XYZ Euler angles (rx, ry, rz) matching `EyeLookConverter`.

    Extrinsic XYZ equals intrinsic ZYX: R = R_z(rz) @ R_y(ry) @ R_x(rx).
    """
    var sy = -m.m20
    if sy > 1.0:
        sy = 1.0
    elif sy < -1.0:
        sy = -1.0
    var cy_sq = max(Float32(1.0) - sy * sy, Float32(0.0))
    var ry = atan2(sy, sqrt(cy_sq))
    var rx: Float32
    var rz: Float32
    if cy_sq > 1e-10:
        rx = atan2(m.m21, m.m22)
        rz = atan2(m.m10, m.m00)
    else:
        rx = atan2(-m.m12, m.m11)
        rz = 0.0
    return (rx, ry, rz)


def axis_angle_to_quat(
    rx: Float32, ry: Float32, rz: Float32
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Convert axis-angle to unit quaternion (w, x, y, z) using Taylor below 1e-5."""
    var h2 = Float32(0.25) * (rx * rx + ry * ry + rz * rz)
    var w: Float32
    var s: Float32
    if h2 < SMALL_HALF_ANGLE_SQ:
        w = Float32(1.0) - Float32(0.5) * h2 + (h2 * h2) / Float32(24.0)
        s = Float32(0.5) * (Float32(1.0) - h2 / Float32(6.0) + (h2 * h2) / Float32(120.0))
    else:
        var h = sqrt(h2)
        w = cos(h)
        s = Float32(0.5) * sin(h) / h
    return (w, s * rx, s * ry, s * rz)


def extract_bone_x_twist_angle(rx: Float32, ry: Float32, rz: Float32) -> Float32:
    """Swing-twist decomposition around local bone X-axis, returning signed twist angle (rad)."""
    var q = axis_angle_to_quat(rx, ry, rz)
    var w = q[0]
    var qx = q[1]
    var n = sqrt(w * w + qx * qx)
    if n < 1e-12:
        return 0.0
    var tw = w / n
    var tx = qx / n
    if tw < 0.0:
        tw = -tw
        tx = -tx
    return Float32(2.0) * atan2(tx, tw)


def convert_rotations_frame(
    rotations: List[Float32],
    bone_orientations: List[Float32],
    num_joints: Int,
    bone_to_world: Bool,
) -> List[Float32]:
    """Convert joint axis-angle rotations `[J * 3]` between bone-aligned and world-aligned frames.

    `bone_orientations` is `[J * 9]` row-major 3x3 orthogonal matrices Q_j.
    Bone -> World: R_world = Q_j @ R_bone @ Q_j^T
    World -> Bone: R_bone  = Q_j^T @ R_world @ Q_j
    """
    var out = List[Float32](capacity=num_joints * 3)
    for j in range(num_joints):
        var r_in = axis_angle_to_rotmat(
            rotations[j * 3 + 0], rotations[j * 3 + 1], rotations[j * 3 + 2]
        )
        var base = j * 9
        var q = Mat3(
            bone_orientations[base + 0], bone_orientations[base + 1], bone_orientations[base + 2],
            bone_orientations[base + 3], bone_orientations[base + 4], bone_orientations[base + 5],
            bone_orientations[base + 6], bone_orientations[base + 7], bone_orientations[base + 8],
        )
        var qt = q.transpose()
        var r_out = q.mul_mat(r_in).mul_mat(qt) if bone_to_world else qt.mul_mat(r_in).mul_mat(q)
        var aa = rotmat_to_axis_angle(r_out)
        out.append(aa[0])
        out.append(aa[1])
        out.append(aa[2])
    return out^


def joint_transforms_world(
    joints: List[Float32],
    rotations: List[Float32],
    tx: Float32,
    ty: Float32,
    tz: Float32,
    joint_parent_indices: List[Int],
) -> List[Mat4]:
    """Compute world-space 4x4 joint transforms via hierarchical forward kinematics.

    Matches `gnm_common.joint_transforms_world`:
      local_t[0] = joints[0] + translation
      local_t[j] = joints[j] - joints[parent[j]]
      T_world[j] = T_world[parent[j]] @ T_local[j]
    """
    var num_joints = len(joint_parent_indices)
    var world = List[Mat4](capacity=num_joints)
    for j in range(num_joints):
        var rot = axis_angle_to_rotmat(
            rotations[j * 3 + 0], rotations[j * 3 + 1], rotations[j * 3 + 2]
        )
        if j == 0:
            var ltx = joints[0] + tx
            var lty = joints[1] + ty
            var ltz = joints[2] + tz
            world.append(Mat4(rot^, ltx, lty, ltz))
        else:
            var p = joint_parent_indices[j]
            var ltx = joints[j * 3 + 0] - joints[p * 3 + 0]
            var lty = joints[j * 3 + 1] - joints[p * 3 + 1]
            var ltz = joints[j * 3 + 2] - joints[p * 3 + 2]
            var local_tf = Mat4(rot^, ltx, lty, ltz)
            world.append(world[p].mul_mat4(local_tf))
    return world^


struct DeformationRig(Copyable, Movable):
    """GNM DeformationRig supporting helper twist joints (`D >= J`).

    Rows `0..J-1` correspond to control joints; rows `J..D-1` are helper joints following
    `control_joint_indices[d]` with an optional fractional twist driven by `twist_driver_indices[d]`.
    """

    var joint_names: List[String]
    var skinning_weights: List[Float32]  # [D * V] row-major
    var num_control_joints: Int
    var num_deformation_joints: Int
    var num_vertices: Int
    var control_joint_indices: List[Int]  # [D]
    var twist_driver_indices: List[Int]   # [D] (-1 = NO_TWIST_DRIVER)
    var twist_fractions: List[Float32]    # [D]

    def __init__(
        out self,
        var joint_names: List[String],
        var skinning_weights: List[Float32],
        num_control_joints: Int,
        num_vertices: Int,
        var control_joint_indices: List[Int],
        var twist_driver_indices: List[Int],
        var twist_fractions: List[Float32],
    ):
        self.num_deformation_joints = len(joint_names)
        self.joint_names = joint_names^
        self.skinning_weights = skinning_weights^
        self.num_control_joints = num_control_joints
        self.num_vertices = num_vertices
        self.control_joint_indices = control_joint_indices^
        self.twist_driver_indices = twist_driver_indices^
        self.twist_fractions = twist_fractions^

    @staticmethod
    def identity(
        joint_names: List[String],
        skinning_weights: List[Float32],
        num_vertices: Int,
    ) -> DeformationRig:
        var j_cnt = len(joint_names)
        var names = List[String](capacity=j_cnt)
        var ctrl = List[Int](capacity=j_cnt)
        var drv = List[Int](capacity=j_cnt)
        var frac = List[Float32](capacity=j_cnt)
        for j in range(j_cnt):
            names.append(joint_names[j])
            ctrl.append(j)
            drv.append(NO_TWIST_DRIVER)
            frac.append(0.0)
        var w = List[Float32](capacity=len(skinning_weights))
        for i in range(len(skinning_weights)):
            w.append(skinning_weights[i])
        return DeformationRig(names^, w^, j_cnt, num_vertices, ctrl^, drv^, frac^)

    def has_helper_joints(self) -> Bool:
        return self.num_deformation_joints > self.num_control_joints

    def collapsed_skinning_weights(self) -> List[Float32]:
        """Sum helper joint weights onto their parent control joints -> `[J * V]`."""
        var out = List[Float32](capacity=self.num_control_joints * self.num_vertices)
        for _ in range(self.num_control_joints * self.num_vertices):
            out.append(0.0)
        for d in range(self.num_deformation_joints):
            var c = self.control_joint_indices[d]
            var src_off = d * self.num_vertices
            var dst_off = c * self.num_vertices
            for v in range(self.num_vertices):
                out[dst_off + v] += self.skinning_weights[src_off + v]
        return out^

    def compute_deformation_transforms(
        self,
        control_transforms: List[Mat4],
        world_rotations: List[Float32],
        bone_orientations: List[Float32],
    ) -> List[Mat4]:
        """Compute `[D]` world transforms applying fractional bone-X twist to driven helper joints."""
        var has_orient = len(bone_orientations) >= self.num_control_joints * 9
        var out = List[Mat4](capacity=self.num_deformation_joints)
        for d in range(self.num_deformation_joints):
            var c = self.control_joint_indices[d]
            var base_tf = control_transforms[c].copy()
            var drv = self.twist_driver_indices[d]
            var frac = self.twist_fractions[d]
            if drv != NO_TWIST_DRIVER and abs(frac) > 1e-7:
                # Extract driver rotation in bone-aligned frame, take X twist * fraction, rotate back.
                var r_drv = axis_angle_to_rotmat(
                    world_rotations[drv * 3 + 0],
                    world_rotations[drv * 3 + 1],
                    world_rotations[drv * 3 + 2],
                )
                var q = Mat3.identity()
                if has_orient:
                    var ob = drv * 9
                    q = Mat3(
                        bone_orientations[ob + 0], bone_orientations[ob + 1], bone_orientations[ob + 2],
                        bone_orientations[ob + 3], bone_orientations[ob + 4], bone_orientations[ob + 5],
                        bone_orientations[ob + 6], bone_orientations[ob + 7], bone_orientations[ob + 8],
                    )
                var qt = q.transpose()
                var r_bone = qt.mul_mat(r_drv).mul_mat(q)
                var aa_bone = rotmat_to_axis_angle(r_bone)
                var twist_angle = extract_bone_x_twist_angle(aa_bone[0], aa_bone[1], aa_bone[2])
                var r_twist_bone = axis_angle_to_rotmat(twist_angle * frac, 0.0, 0.0)
                var r_twist_world = q.mul_mat(r_twist_bone).mul_mat(qt)
                var new_r = base_tf.r.mul_mat(r_twist_world)
                out.append(Mat4(new_r^, base_tf.tx, base_tf.ty, base_tf.tz))
            else:
                out.append(base_tf^)
        return out^


def apply_lbs_cpu(
    local_vertices: List[Float32],
    joint_positions: List[Float32],
    joint_transforms: List[Mat4],
    skinning_weights: List[Float32],
    num_vertices: Int,
    num_joints: Int,
) -> List[Float32]:
    """CPU Linear Blend Skinning: v_world = sum_j W[j, v] * (T_j * (v_bind - J_j))."""
    var out = List[Float32](capacity=num_vertices * 3)
    for _ in range(num_vertices * 3):
        out.append(0.0)
    # Precompute skinning matrix per joint: M_j = T_j @ Translate(-J_j)
    # M_j * v = R_j * v + (t_j - R_j * J_j)
    var sx = List[Float32](capacity=num_joints)
    var sy = List[Float32](capacity=num_joints)
    var sz = List[Float32](capacity=num_joints)
    for j in range(num_joints):
        var rj = joint_transforms[j].r.mul_vec(
            joint_positions[j * 3 + 0],
            joint_positions[j * 3 + 1],
            joint_positions[j * 3 + 2],
        )
        sx.append(joint_transforms[j].tx - rj[0])
        sy.append(joint_transforms[j].ty - rj[1])
        sz.append(joint_transforms[j].tz - rj[2])

    for v in range(num_vertices):
        var vx = local_vertices[v * 3 + 0]
        var vy = local_vertices[v * 3 + 1]
        var vz = local_vertices[v * 3 + 2]
        var ox: Float32 = 0.0
        var oy: Float32 = 0.0
        var oz: Float32 = 0.0
        for j in range(num_joints):
            var w = skinning_weights[j * num_vertices + v]
            if w != 0.0:
                var p = joint_transforms[j].r.mul_vec(vx, vy, vz)
                ox += w * (p[0] + sx[j])
                oy += w * (p[1] + sy[j])
                oz += w * (p[2] + sz[j])
        out[v * 3 + 0] = ox
        out[v * 3 + 1] = oy
        out[v * 3 + 2] = oz
    return out^


def compute_vertex_normals_cpu(
    vertices: List[Float32], triangles: List[Int32], num_vertices: Int
) -> List[Float32]:
    """Compute area-weighted unit vertex normals matching `gnm_numpy.compute_vertex_normals`."""
    var normals = List[Float32](capacity=num_vertices * 3)
    for _ in range(num_vertices * 3):
        normals.append(0.0)
    var num_tris = len(triangles) // 3
    for t in range(num_tris):
        var i0 = Int(triangles[t * 3 + 0])
        var i1 = Int(triangles[t * 3 + 1])
        var i2 = Int(triangles[t * 3 + 2])
        var x0 = vertices[i0 * 3 + 0]
        var y0 = vertices[i0 * 3 + 1]
        var z0 = vertices[i0 * 3 + 2]
        var e1x = vertices[i1 * 3 + 0] - x0
        var e1y = vertices[i1 * 3 + 1] - y0
        var e1z = vertices[i1 * 3 + 2] - z0
        var e2x = vertices[i2 * 3 + 0] - x0
        var e2y = vertices[i2 * 3 + 1] - y0
        var e2z = vertices[i2 * 3 + 2] - z0
        var nx = e1y * e2z - e1z * e2y
        var ny = e1z * e2x - e1x * e2z
        var nz = e1x * e2y - e1y * e2x
        normals[i0 * 3 + 0] += nx
        normals[i0 * 3 + 1] += ny
        normals[i0 * 3 + 2] += nz
        normals[i1 * 3 + 0] += nx
        normals[i1 * 3 + 1] += ny
        normals[i1 * 3 + 2] += nz
        normals[i2 * 3 + 0] += nx
        normals[i2 * 3 + 1] += ny
        normals[i2 * 3 + 2] += nz

    for v in range(num_vertices):
        var nx = normals[v * 3 + 0]
        var ny = normals[v * 3 + 1]
        var nz = normals[v * 3 + 2]
        var ln = sqrt(nx * nx + ny * ny + nz * nz)
        if ln > 1e-12:
            var inv_l = Float32(1.0) / ln
            normals[v * 3 + 0] = nx * inv_l
            normals[v * 3 + 1] = ny * inv_l
            normals[v * 3 + 2] = nz * inv_l
    return normals^


struct LandmarkConfig(Copyable, Movable):
    """Barycentric landmark definitions over mesh vertices (`indices [L, 3]`, `weights [L, 3]`)."""

    var num_landmarks: Int
    var indices: List[Int32]    # [L * 3]
    var weights: List[Float32]  # [L * 3]

    def __init__(
        out self,
        num_landmarks: Int,
        var indices: List[Int32],
        var weights: List[Float32],
    ):
        self.num_landmarks = num_landmarks
        self.indices = indices^
        self.weights = weights^

    def extract_3d(self, vertices: List[Float32]) -> List[Float32]:
        """Compute `[L * 3]` 3D landmark positions from `[V * 3]` mesh vertices."""
        var out = List[Float32](capacity=self.num_landmarks * 3)
        for l in range(self.num_landmarks):
            var i0 = Int(self.indices[l * 3 + 0])
            var i1 = Int(self.indices[l * 3 + 1])
            var i2 = Int(self.indices[l * 3 + 2])
            var w0 = self.weights[l * 3 + 0]
            var w1 = self.weights[l * 3 + 1]
            var w2 = self.weights[l * 3 + 2]
            out.append(
                w0 * vertices[i0 * 3 + 0] + w1 * vertices[i1 * 3 + 0] + w2 * vertices[i2 * 3 + 0]
            )
            out.append(
                w0 * vertices[i0 * 3 + 1] + w1 * vertices[i1 * 3 + 1] + w2 * vertices[i2 * 3 + 1]
            )
            out.append(
                w0 * vertices[i0 * 3 + 2] + w1 * vertices[i1 * 3 + 2] + w2 * vertices[i2 * 3 + 2]
            )
        return out^


def udim_tile_offset(tile: Int) -> Tuple[Float32, Float32]:
    """Return `(du, dv)` integer tile origin for Mari/OpenUSD UDIM tile number (`>= 1001`)."""
    var idx = tile - UDIM_FIRST_TILE
    var u_off = Float32(idx % UDIM_TILES_PER_ROW)
    var v_off = Float32(idx // UDIM_TILES_PER_ROW)
    return (u_off, v_off)


def offset_face_uvs_into_udim(
    face_uvs: List[Float32], face_tiles: List[Int32], corners_per_face: Int
) -> List[Float32]:
    """Translate per-face UVs `[F * C * 2]` into their assigned UDIM tiles."""
    var num_faces = len(face_tiles)
    var out = List[Float32](capacity=len(face_uvs))
    for f in range(num_faces):
        var off = udim_tile_offset(Int(face_tiles[f]))
        var base = f * corners_per_face * 2
        for c in range(corners_per_face):
            out.append(face_uvs[base + c * 2 + 0] + off[0])
            out.append(face_uvs[base + c * 2 + 1] + off[1])
    return out^


def solve_cholesky_spd(
    a_flat: List[Float32], b: List[Float32], n: Int
) -> List[Float32]:
    """Solve symmetric positive-definite `A x = b` (`A` is `n x n` row-major) via Cholesky."""
    var l = List[Float32](capacity=n * n)
    for _ in range(n * n):
        l.append(0.0)
    for i in range(n):
        for j in range(i + 1):
            var s: Float64 = Float64(a_flat[i * n + j])
            for k in range(j):
                s -= Float64(l[i * n + k]) * Float64(l[j * n + k])
            if i == j:
                l[i * n + j] = Float32(sqrt(max(s, Float64(1e-12))))
            else:
                var diag = Float64(l[j * n + j])
                l[i * n + j] = Float32(s / max(diag, Float64(1e-12)))

    # Forward substitution: L y = b
    var y = List[Float64](capacity=n)
    for i in range(n):
        var s = Float64(b[i])
        for k in range(i):
            s -= Float64(l[i * n + k]) * y[k]
        y.append(s / max(Float64(l[i * n + i]), Float64(1e-12)))

    # Back substitution: L^T x = y
    var x = List[Float32](capacity=n)
    for _ in range(n):
        x.append(0.0)
    for ri in range(n):
        var i = n - 1 - ri
        var s = y[i]
        for k in range(i + 1, n):
            s -= Float64(l[k * n + i]) * Float64(x[k])
        x[i] = Float32(s / max(Float64(l[i * n + i]), Float64(1e-12)))
    return x^


def solve_regularized_least_squares(
    a_mat: List[Float32],
    b_mat: List[Float32],
    rows: Int,
    cols: Int,
    rhs_cols: Int,
    gamma: Float32 = 1e-4,
) -> List[Float32]:
    """Solve `min_X ||A X - B||_F^2 + gamma * ||X||_F^2` via `(A^T A + gamma I) X = A^T B`.

    `a_mat`: `[rows, cols]`, `b_mat`: `[rows, rhs_cols]` -> returns `X`: `[cols, rhs_cols]`.
    """
    var ata = List[Float32](capacity=cols * cols)
    for i in range(cols):
        for j in range(cols):
            var s: Float64 = 0.0
            for r in range(rows):
                s += Float64(a_mat[r * cols + i]) * Float64(a_mat[r * cols + j])
            if i == j:
                s += Float64(gamma) + 1e-12
            ata.append(Float32(s))

    var out = List[Float32](capacity=cols * rhs_cols)
    for _ in range(cols * rhs_cols):
        out.append(0.0)
    for c in range(rhs_cols):
        var atb = List[Float32](capacity=cols)
        for i in range(cols):
            var s: Float64 = 0.0
            for r in range(rows):
                s += Float64(a_mat[r * cols + i]) * Float64(b_mat[r * rhs_cols + c])
            atb.append(Float32(s))
        var col_x = solve_cholesky_spd(ata, atb, cols)
        for i in range(cols):
            out[i * rhs_cols + c] = col_x[i]
    return out^
