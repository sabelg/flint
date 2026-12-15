"""Skinning (package 3.4): how a vertex follows its joints.

Three methods, one definition, used by the CPU path (the reference, the CPU
backend, and whatever the GPU pass has not skinned yet) and mirrored step by
step by the GPU compute kernel in render/aaa_skinning_rt.mojo:

    SKIN_LBS   linear blend: the weighted sum of the joints' matrices. Cheap,
               and what the engine did before 3.4; a twisted joint collapses
               (the candy wrapper) and a bent one loses volume.
    SKIN_DQS   dual quaternions (Kavan et al. 2008): the joints' rigid
               transforms are blended as unit dual quaternions, so the result
               is always a rotation and a translation. No collapse; a bent
               joint bulges instead.
    SKIN_COR   optimized centers of rotation (Le and Hodgins 2016): each
               vertex has a center, computed once from the weights of the
               whole mesh; the center is skinned linearly, and the vertex is
               turned about it by the blended rotation. No collapse and no
               bulge.

Which one a model gets is the asset's choice (the registry's "skinning", in
its manifest, `NativeModel.skin_method`): weights painted for linear blend
look worse under the other two, so a model that does not say is skinned
linearly. The `skin.method` console variable forces one on everything.

A draw's joints are a palette: per joint PALETTE_FLOATS floats, the 3x4 skin
matrix by rows (global transform x inverse bind), its rotation as a unit
quaternion, and the dual part (half the translation times the rotation).
Quaternion methods need rigid joints; a palette with a scaled or sheared
joint is skinned with SKIN_LBS (`effective_method`), which is exact for any
matrix.

The blended rotation is the average that does not care about quaternion
signs: the unit quaternion b that maximizes sum w (q . b)^2 (the dominant
eigenvector of sum w q q^T), found by SKIN_AVERAGE_STEPS power iterations
from the heaviest influence's quaternion. The usual shortcut, flipping each
quaternion to the side of a pivot and adding, jumps where neighbouring
vertices pick different pivots or a joint passes a half turn from the pivot;
on wide-range rigs, whose arms go from all fours to straight overhead, that tore the
shoulders (edges stretched 28 times in the roll, against 6 for linear
blend). The average only becomes arbitrary where two rotations are equally
good, and there no blended rotation means anything, so the result fades to
linear blend: `agreement` = sum w (q . b)^2 / sum w is 1 when every joint
turned alike and at most 1/2 where the average is a toss-up; from
SKIN_AGREE_FULL down to SKIN_AGREE_NONE the vertex goes from the blended
rotation to linear blend. Two equal joints stay fully blended up to 143
degrees apart and are linear from 175. Dual quaternions are added on the
average's side, with a joint nearly a half turn from it counting for little
either way (SKIN_SIDE_SHARPNESS), so that sum has no jump either.

Weights are used as the file has them: a sum is divided by the vertex's total
once.

Morph targets move the bind position and normal before skinning.

Centers of rotation (`compute_cor`) are computed where a model is read
(assets/glb_native.mojo) and kept in cooked models: for vertex i,

    center_i = sum_t s(w_i, w_t) c_t a_t / sum_t s(w_i, w_t) a_t
    s(p, v)  = sum_{j<k} p_j p_k v_j v_k exp(-(p_j v_k - p_k v_j)^2 / sigma^2)

over triangles t (averaged weights w_t, centroid c_t, area a_t), sigma 0.1.
A vertex with one influence, or with no triangle like it, keeps its own
position as its center, which makes the method linear blend for it. Only
triangles that share a pair of joints with the vertex can contribute, so
they are listed per pair once and each vertex walks the lists of its pairs;
on broad-weight rigs that is still 200 million terms for the 19,875
vertices of LOD0 (1.2 s on one core), so a big mesh's vertices are spread
over up to eight threads (0.14 s). Cutting small terms off was tried and
bought nothing: with weights this smooth almost every term matters.

Presentation only: nothing here is read by the simulation.
"""
from std.math import sqrt, exp
from flint.core.math import Vec3
from flint.core.transform import Quat, Mat4
from flint.core.jobs import JobPool, default_worker_count
from flint.core.ecs import run_parallel_ctx
from flint.assets.manifest import ManifestRbfDriver
from flint.assets.model import NativeMesh, NativeModel, NativeSkin
from flint.anim.correctives import (
    RbfPoseDriver,
    bind_manifest_rbf_driver as _bind_manifest_rbf_driver,
    bind_manifest_rbf_drivers as _bind_manifest_rbf_drivers,
)
from flint.anim.pose import Pose

comptime SKIN_LBS: Int = 0
comptime SKIN_DQS: Int = 1
comptime SKIN_COR: Int = 2
comptime PALETTE_FLOATS: Int = 20
comptime PALETTE_QUAT: Int = 12
comptime PALETTE_DUAL: Int = 16
comptime COR_SIGMA: Float64 = 0.1
comptime COR_MAX_JOINTS: Int = 512
comptime COR_THREAD_WORK: Int = 4000000   # (vertex, triangle) terms before threads pay
comptime COR_MAX_THREADS: Int = 8
comptime RIGID_TOLERANCE: Float32 = 0.002
comptime SKIN_AVERAGE_STEPS: Int = 4
comptime SKIN_SIDE_SHARPNESS: Float32 = 4.0  # a quaternion within 1/4 of a right angle to the average counts in part
comptime SKIN_AGREE_FULL: Float32 = 0.66     # at least this share of the weight agrees: the blended rotation is used
comptime SKIN_AGREE_NONE: Float32 = 0.52     # this little: linear blend
comptime SKIN_MAX_MORPHS: Int = 8   # targets moving one vertex (assets/asset_check.mojo)
comptime SKIN_MAX_INFLUENCES: Int = 8  # up to 8 bone influences per vertex (CPU + Vulkan compute)
comptime SKIN_PARALLEL_MIN_VERTS: Int = 256
comptime SKIN_PARALLEL_CHUNK_VERTS: Int = 64


def skin_method_name(method: Int) -> String:
    if method == SKIN_LBS:
        return "lbs"
    if method == SKIN_DQS:
        return "dqs"
    return "cor"


def skin_method_from(value: Int) -> Int:
    """A method from a number someone typed or a manifest left out (linear blend)."""
    return max(SKIN_LBS, min(SKIN_COR, value))


def quat_from_matrix(m: Mat4) -> Quat:
    """The rotation of a matrix whose upper 3x3 is orthonormal."""
    var m00 = m.at(0, 0)
    var m11 = m.at(1, 1)
    var m22 = m.at(2, 2)
    var trace = m00 + m11 + m22
    if trace > 0:
        var s = sqrt(trace + 1.0) * 2.0
        return Quat((m.at(2, 1) - m.at(1, 2)) / s, (m.at(0, 2) - m.at(2, 0)) / s, (m.at(1, 0) - m.at(0, 1)) / s, 0.25 * s).normalized()
    if m00 > m11 and m00 > m22:
        var s = sqrt(max(Float32(0.000001), 1.0 + m00 - m11 - m22)) * 2.0
        return Quat(0.25 * s, (m.at(0, 1) + m.at(1, 0)) / s, (m.at(0, 2) + m.at(2, 0)) / s, (m.at(2, 1) - m.at(1, 2)) / s).normalized()
    if m11 > m22:
        var s = sqrt(max(Float32(0.000001), 1.0 + m11 - m00 - m22)) * 2.0
        return Quat((m.at(0, 1) + m.at(1, 0)) / s, 0.25 * s, (m.at(1, 2) + m.at(2, 1)) / s, (m.at(0, 2) - m.at(2, 0)) / s).normalized()
    var s = sqrt(max(Float32(0.000001), 1.0 + m22 - m00 - m11)) * 2.0
    return Quat((m.at(0, 2) + m.at(2, 0)) / s, (m.at(1, 2) + m.at(2, 1)) / s, 0.25 * s, (m.at(1, 0) - m.at(0, 1)) / s).normalized()


def matrix_rigid(m: Mat4) -> Bool:
    """A rotation and a translation, nothing else (within RIGID_TOLERANCE)."""
    var ax = Vec3(m.at(0, 0), m.at(1, 0), m.at(2, 0))
    var ay = Vec3(m.at(0, 1), m.at(1, 1), m.at(2, 1))
    var az = Vec3(m.at(0, 2), m.at(1, 2), m.at(2, 2))
    if abs(ax.length_squared() - 1.0) > RIGID_TOLERANCE or abs(ay.length_squared() - 1.0) > RIGID_TOLERANCE or abs(az.length_squared() - 1.0) > RIGID_TOLERANCE:
        return False
    var xy = ax.x * ay.x + ax.y * ay.y + ax.z * ay.z
    var xz = ax.x * az.x + ax.y * az.y + ax.z * az.z
    var yz = ay.x * az.x + ay.y * az.y + ay.z * az.z
    if abs(xy) > RIGID_TOLERANCE or abs(xz) > RIGID_TOLERANCE or abs(yz) > RIGID_TOLERANCE:
        return False
    # A mirrored joint is orthonormal too, and no rotation.
    var cx = ay.y * az.z - ay.z * az.y
    var cy = ay.z * az.x - ay.x * az.z
    var cz = ay.x * az.y - ay.y * az.x
    return ax.x * cx + ax.y * cy + ax.z * cz > 0


def write_palette_entry(address: Int, joint: Int, m: Mat4) -> Bool:
    """Joint `joint` of the palette at `address`. True if the matrix is rigid."""
    var out = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=address + joint * PALETTE_FLOATS * 4)
    for row in range(3):
        for column in range(4):
            out[unsafe_offset=row * 4 + column] = m.at(row, column)
    var q = quat_from_matrix(m)
    var tx = m.at(0, 3)
    var ty = m.at(1, 3)
    var tz = m.at(2, 3)
    out[unsafe_offset=PALETTE_QUAT] = q.x
    out[unsafe_offset=PALETTE_QUAT + 1] = q.y
    out[unsafe_offset=PALETTE_QUAT + 2] = q.z
    out[unsafe_offset=PALETTE_QUAT + 3] = q.w
    # The dual part: half of (translation, 0) x rotation.
    out[unsafe_offset=PALETTE_DUAL] = 0.5 * (tx * q.w + ty * q.z - tz * q.y)
    out[unsafe_offset=PALETTE_DUAL + 1] = 0.5 * (ty * q.w + tz * q.x - tx * q.z)
    out[unsafe_offset=PALETTE_DUAL + 2] = 0.5 * (tz * q.w + tx * q.y - ty * q.x)
    out[unsafe_offset=PALETTE_DUAL + 3] = -0.5 * (tx * q.x + ty * q.y + tz * q.z)
    return matrix_rigid(m)


def fill_palette(
    address: Int,
    skin: NativeSkin,
    transforms: List[Mat4],
    mesh_inverse: Optional[Mat4] = None,
) -> Bool:
    """The palette of a skin in the pose of `transforms` (the model's global
    node transforms), at `address`: PALETTE_FLOATS floats a joint. Applies glTF 2.0
    `inverse(globalTransformOfMeshNode)` when `mesh_inverse` is provided.
    Returns True if every joint is rigid."""
    var rigid = True
    for joint_index in range(len(skin.joints)):
        var joint = skin.joints[joint_index]
        var matrix = Mat4()
        if joint >= 0 and joint < len(transforms):
            var inverse = Mat4()
            for component in range(16):
                var offset = joint_index * 16 + component
                if offset < len(skin.inverse_bind):
                    inverse.values[component] = skin.inverse_bind[offset]
            matrix = transforms[joint].multiply(inverse)
            if mesh_inverse:
                matrix = mesh_inverse.value().multiply(matrix)
        rigid = write_palette_entry(address, joint_index, matrix) and rigid
    return rigid


def joint_pose(address: Int, skin: NativeSkin, transforms: List[Mat4]) -> List[Float32]:
    """Seven floats a joint: where it is in model space, and the rotation the
    palette at `address` holds for it. What a pose is compared by."""
    var pose = List[Float32](capacity=len(skin.joints) * 7)
    var palette = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=address)
    for joint_index in range(len(skin.joints)):
        var joint = skin.joints[joint_index]
        if joint >= 0 and joint < len(transforms):
            pose.append(transforms[joint].at(0, 3))
            pose.append(transforms[joint].at(1, 3))
            pose.append(transforms[joint].at(2, 3))
        else:
            pose.append(0)
            pose.append(0)
            pose.append(0)
        for component in range(4):
            pose.append(palette[unsafe_offset=joint_index * PALETTE_FLOATS + PALETTE_QUAT + component])
    return pose^


def effective_method(method: Int, rigid: Bool, has_centers: Bool) -> Int:
    """What a draw is skinned with: quaternions need rigid joints, and centers
    of rotation need the centers."""
    if not rigid:
        return SKIN_LBS
    if method == SKIN_COR and not has_centers:
        return SKIN_DQS
    return skin_method_from(method)


struct SkinDraw(Copyable, ImplicitlyCopyable, Movable):
    """One skinned draw, as the vertex jobs see it. Addresses, because the
    jobs read it from other threads while the draw waits."""
    var palette: Int        # joint_count x PALETTE_FLOATS floats
    var joint_count: Int
    var method: Int         # after `effective_method`
    var centers: Int        # three floats per vertex, or 0
    var morph_weights: Int  # morph_count floats, or 0
    var morph_count: Int
    var adopted: Int        # eight floats per vertex the GPU skinned (position, pad, normal, pad), or 0

    def __init__(out self):
        self.palette = 0
        self.joint_count = 0
        self.method = SKIN_LBS
        self.centers = 0
        self.morph_weights = 0
        self.morph_count = 0
        self.adopted = 0


@always_inline
def _cofactor_transform_normal(palette: Pointer[Float32, origin=MutAnyOrigin], m: Int, normal: Vec3) -> Vec3:
    """Transforms `normal` by the 3x3 cofactor matrix `cof(M_j) = det(M_j) * M_j^-T`
    whose rows are cross products of the 3x3 rows `(r1 x r2, r2 x r0, r0 x r1)`."""
    var r0 = Vec3(palette[unsafe_offset=m], palette[unsafe_offset=m + 1], palette[unsafe_offset=m + 2])
    var r1 = Vec3(palette[unsafe_offset=m + 4], palette[unsafe_offset=m + 5], palette[unsafe_offset=m + 6])
    var r2 = Vec3(palette[unsafe_offset=m + 8], palette[unsafe_offset=m + 9], palette[unsafe_offset=m + 10])
    var c0 = r1.cross(r2)
    var c1 = r2.cross(r0)
    var c2 = r0.cross(r1)
    return Vec3(c0.dot(normal), c1.dot(normal), c2.dot(normal))


def skin_vertex(draw: SkinDraw, position: Vec3, normal: Vec3, center: Vec3, joints_at: Int, weights_at: Int) -> Tuple[Vec3, Vec3]:
    """A bind-space position and normal in model space, in the draw's pose (4 influences)."""
    return skin_vertex_n(draw, position, normal, center, joints_at, weights_at, 4)


def skin_vertex_8(
    draw: SkinDraw, position: Vec3, normal: Vec3, center: Vec3, joints_at: Int, weights_at: Int
) -> Tuple[Vec3, Vec3]:
    """Up to 8-influence skeletal skinning (`SKIN_LBS`, `SKIN_DQS`, `SKIN_COR`) matching Vulkan compute."""
    return skin_vertex_n(draw, position, normal, center, joints_at, weights_at, SKIN_MAX_INFLUENCES)


def skin_vertex_n(
    draw: SkinDraw,
    position: Vec3,
    normal: Vec3,
    center: Vec3,
    joints_at: Int,
    weights_at: Int,
    influence_count: Int,
) -> Tuple[Vec3, Vec3]:
    """A bind-space position and normal in model space for `1..8` bone influences.
    Transforms normals via the 3x3 cofactor matrix `cof(M_j)` and normalizes."""
    var n_inf = max(1, min(SKIN_MAX_INFLUENCES, influence_count))
    var joints = Pointer[UInt16, origin=MutAnyOrigin](unsafe_from_address=joints_at)
    var weights = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=weights_at)
    var palette = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=draw.palette)
    var w = Array[Float32, SKIN_MAX_INFLUENCES](fill=0)
    var j = Array[Int, SKIN_MAX_INFLUENCES](fill=0)
    var total = Float32(0)
    for i in range(n_inf):
        var weight = weights[unsafe_offset=i]
        var joint = Int(joints[unsafe_offset=i])
        if weight > 0 and joint < draw.joint_count:
            w[i] = weight
            j[i] = joint
            total += weight
    if total <= 0.00001:
        return (position, normal)
    var inverse = 1.0 / total
    if draw.method == SKIN_LBS:
        var sp = Vec3()
        var sn = Vec3()
        for i in range(n_inf):
            if w[i] <= 0:
                continue
            var m = j[i] * PALETTE_FLOATS
            var p = Vec3(
                palette[unsafe_offset=m] * position.x + palette[unsafe_offset=m + 1] * position.y + palette[unsafe_offset=m + 2] * position.z + palette[unsafe_offset=m + 3],
                palette[unsafe_offset=m + 4] * position.x + palette[unsafe_offset=m + 5] * position.y + palette[unsafe_offset=m + 6] * position.z + palette[unsafe_offset=m + 7],
                palette[unsafe_offset=m + 8] * position.x + palette[unsafe_offset=m + 9] * position.y + palette[unsafe_offset=m + 10] * position.z + palette[unsafe_offset=m + 11],
            )
            var n = _cofactor_transform_normal(palette, m, normal)
            sp = sp + p * w[i]
            sn = sn + n * w[i]
        var sn_len = sn.length()
        var out_n = sn * (Float32(1.0) / sn_len) if sn_len > Float32(1.0e-6) else normal
        return (sp * inverse, out_n)
    # Linear blend of the vertex too: what the result fades to where the
    # joints' rotations have no sensible average.
    var linear = Vec3()
    var linear_normal = Vec3()
    var moved = Vec3()
    for i in range(n_inf):
        if w[i] <= 0:
            continue
        var m = j[i] * PALETTE_FLOATS
        var p = Vec3(
            palette[unsafe_offset=m] * position.x + palette[unsafe_offset=m + 1] * position.y + palette[unsafe_offset=m + 2] * position.z + palette[unsafe_offset=m + 3],
            palette[unsafe_offset=m + 4] * position.x + palette[unsafe_offset=m + 5] * position.y + palette[unsafe_offset=m + 6] * position.z + palette[unsafe_offset=m + 7],
            palette[unsafe_offset=m + 8] * position.x + palette[unsafe_offset=m + 9] * position.y + palette[unsafe_offset=m + 10] * position.z + palette[unsafe_offset=m + 11],
        )
        var n = _cofactor_transform_normal(palette, m, normal)
        var c = Vec3(
            palette[unsafe_offset=m] * center.x + palette[unsafe_offset=m + 1] * center.y + palette[unsafe_offset=m + 2] * center.z + palette[unsafe_offset=m + 3],
            palette[unsafe_offset=m + 4] * center.x + palette[unsafe_offset=m + 5] * center.y + palette[unsafe_offset=m + 6] * center.z + palette[unsafe_offset=m + 7],
            palette[unsafe_offset=m + 8] * center.x + palette[unsafe_offset=m + 9] * center.y + palette[unsafe_offset=m + 10] * center.z + palette[unsafe_offset=m + 11],
        )
        linear = linear + p * w[i]
        linear_normal = linear_normal + n * w[i]
        moved = moved + c * w[i]
    linear = linear * inverse
    var ln_len = linear_normal.length()
    linear_normal = linear_normal * (Float32(1.0) / ln_len) if ln_len > Float32(1.0e-6) else normal
    moved = moved * inverse
    # The average rotation: the unit quaternion b that maximizes
    # sum w (q . b)^2, by power iteration from the heaviest influence's
    # quaternion. It does not depend on any quaternion's sign.
    var pivot = 0
    for i in range(1, n_inf):
        if w[i] > w[pivot]:
            pivot = i
    var pq = j[pivot] * PALETTE_FLOATS + PALETTE_QUAT
    var bx = palette[unsafe_offset=pq]
    var by = palette[unsafe_offset=pq + 1]
    var bz = palette[unsafe_offset=pq + 2]
    var bw = palette[unsafe_offset=pq + 3]
    var agreement = Float32(0)
    for _ in range(SKIN_AVERAGE_STEPS):
        var nx = Float32(0)
        var ny = Float32(0)
        var nz = Float32(0)
        var nw = Float32(0)
        for i in range(n_inf):
            if w[i] <= 0:
                continue
            var q = j[i] * PALETTE_FLOATS + PALETTE_QUAT
            var qx = palette[unsafe_offset=q]
            var qy = palette[unsafe_offset=q + 1]
            var qz = palette[unsafe_offset=q + 2]
            var qw = palette[unsafe_offset=q + 3]
            var s = (bx * qx + by * qy + bz * qz + bw * qw) * w[i]
            nx = nx + qx * s
            ny = ny + qy * s
            nz = nz + qz * s
            nw = nw + qw * s
        var size = nx * nx + ny * ny + nz * nz + nw * nw
        if size < 1.0e-20:
            break
        var scale = 1.0 / sqrt(size)
        bx = nx * scale
        by = ny * scale
        bz = nz * scale
        bw = nw * scale
    # How much of the weight agrees with it: 1 when every joint turned alike,
    # one half or less when two rotations are as good as each other.
    var ex = Float32(0)
    var ey = Float32(0)
    var ez = Float32(0)
    var ew = Float32(0)
    var rx = Float32(0)
    var ry = Float32(0)
    var rz = Float32(0)
    var rw = Float32(0)
    for i in range(n_inf):
        if w[i] <= 0:
            continue
        var q = j[i] * PALETTE_FLOATS + PALETTE_QUAT
        var qx = palette[unsafe_offset=q]
        var qy = palette[unsafe_offset=q + 1]
        var qz = palette[unsafe_offset=q + 2]
        var qw = palette[unsafe_offset=q + 3]
        var side = bx * qx + by * qy + bz * qz + bw * qw
        agreement = agreement + side * side * w[i]
        # Dual quaternions are added on the average's side; one nearly at right
        # angles to it (a half turn away) counts for little either way.
        var s = max(Float32(-1), min(Float32(1), side * SKIN_SIDE_SHARPNESS)) * w[i]
        rx = rx + qx * s
        ry = ry + qy * s
        rz = rz + qz * s
        rw = rw + qw * s
        ex = ex + palette[unsafe_offset=q + 4] * s
        ey = ey + palette[unsafe_offset=q + 5] * s
        ez = ez + palette[unsafe_offset=q + 6] * s
        ew = ew + palette[unsafe_offset=q + 7] * s
    agreement = agreement * inverse
    var fade = max(Float32(0), min(Float32(1), (SKIN_AGREE_FULL - agreement) * (1.0 / (SKIN_AGREE_FULL - SKIN_AGREE_NONE))))
    fade = fade * fade * (3.0 - 2.0 * fade)
    if draw.method == SKIN_DQS:
        var size = rx * rx + ry * ry + rz * rz + rw * rw
        if size < 0.00000001:
            return (linear, linear_normal)
        var scale = 1.0 / sqrt(size)
        bx = rx * scale
        by = ry * scale
        bz = rz * scale
        bw = rw * scale
        ex = ex * scale
        ey = ey * scale
        ez = ez * scale
        ew = ew * scale
    var xx = bx * bx
    var yy = by * by
    var zz = bz * bz
    var xy = bx * by
    var xz = bx * bz
    var yz = by * bz
    var wx = bw * bx
    var wy = bw * by
    var wz = bw * bz
    var r00 = 1.0 - 2.0 * (yy + zz)
    var r01 = 2.0 * (xy - wz)
    var r02 = 2.0 * (xz + wy)
    var r10 = 2.0 * (xy + wz)
    var r11 = 1.0 - 2.0 * (xx + zz)
    var r12 = 2.0 * (yz - wx)
    var r20 = 2.0 * (xz - wy)
    var r21 = 2.0 * (yz + wx)
    var r22 = 1.0 - 2.0 * (xx + yy)
    var turned_normal = Vec3(
        r00 * normal.x + r01 * normal.y + r02 * normal.z,
        r10 * normal.x + r11 * normal.y + r12 * normal.z,
        r20 * normal.x + r21 * normal.y + r22 * normal.z,
    )
    var out: Vec3
    if draw.method == SKIN_COR:
        var ox = position.x - center.x
        var oy = position.y - center.y
        var oz = position.z - center.z
        out = Vec3(
            r00 * ox + r01 * oy + r02 * oz + moved.x,
            r10 * ox + r11 * oy + r12 * oz + moved.y,
            r20 * ox + r21 * oy + r22 * oz + moved.z,
        )
    else:
        # The translation of a unit dual quaternion: twice dual x conjugate(real).
        var tx = 2.0 * (ex * bw - ew * bx - ey * bz + ez * by)
        var ty = 2.0 * (ey * bw - ew * by - ez * bx + ex * bz)
        var tz = 2.0 * (ez * bw - ew * bz - ex * by + ey * bx)
        out = Vec3(
            r00 * position.x + r01 * position.y + r02 * position.z + tx,
            r10 * position.x + r11 * position.y + r12 * position.z + ty,
            r20 * position.x + r21 * position.y + r22 * position.z + tz,
        )
    var blended_normal = turned_normal + (linear_normal - turned_normal) * fade
    var bn_len = blended_normal.length()
    if bn_len > Float32(1.0e-6):
        blended_normal = blended_normal * (Float32(1.0) / bn_len)
    return (out + (linear - out) * fade, blended_normal)


def morphed(position: Vec3, normal: Vec3, vertex: Int, vertex_count: Int, morph_positions: List[Float32], morph_normals: List[Float32], draw: SkinDraw) -> Tuple[Vec3, Vec3]:
    """The bind position and normal with the draw's morph weights applied."""
    var p = position
    var n = normal
    if draw.morph_count <= 0 or draw.morph_weights == 0 or vertex_count <= 0:
        return (p, n)
    var needed = draw.morph_count * vertex_count * 3
    var has_pos = len(morph_positions) >= needed
    var has_nrm = len(morph_normals) >= needed
    var weights = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=draw.morph_weights)
    for morph in range(draw.morph_count):
        var weight = weights[unsafe_offset=morph]
        if weight == 0:
            continue
        var at = (morph * vertex_count + vertex) * 3
        if has_pos:
            p = p + Vec3(morph_positions[at], morph_positions[at + 1], morph_positions[at + 2]) * weight
        if has_nrm:
            n = n + Vec3(morph_normals[at], morph_normals[at + 1], morph_normals[at + 2]) * weight
    return (p, n)


def morphed_with_tangent(
    position: Vec3,
    normal: Vec3,
    tangent: Vec3,
    vertex: Int,
    vertex_count: Int,
    morph_positions: List[Float32],
    morph_normals: List[Float32],
    morph_tangents: List[Float32],
    draw: SkinDraw,
) -> Tuple[Vec3, Vec3, Vec3]:
    """Applies bind-space position, normal, and tangent (`morph_tangents`) morph deltas."""
    var p = position
    var n = normal
    var t = tangent
    var needed = draw.morph_count * vertex_count * 3
    if draw.morph_count <= 0 or draw.morph_weights == 0 or vertex_count <= 0:
        return (p, n, t)
    var has_pos = len(morph_positions) >= needed
    var has_nrm = len(morph_normals) >= needed
    var has_tang = len(morph_tangents) >= needed
    var weights = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=draw.morph_weights)
    var applied_nrm = False
    for morph in range(draw.morph_count):
        var weight = weights[unsafe_offset=morph]
        if weight == 0:
            continue
        var at = (morph * vertex_count + vertex) * 3
        if has_pos:
            p = p + Vec3(morph_positions[at], morph_positions[at + 1], morph_positions[at + 2]) * weight
        if has_nrm:
            n = n + Vec3(morph_normals[at], morph_normals[at + 1], morph_normals[at + 2]) * weight
            applied_nrm = True
        if has_tang:
            t = t + Vec3(morph_tangents[at], morph_tangents[at + 1], morph_tangents[at + 2]) * weight
    if applied_nrm:
        var nl = n.length()
        if nl > Float32(1.0e-6):
            n = n * (Float32(1.0) / nl)
    return (p, n, t)


def skin_tangent_n(
    draw: SkinDraw,
    tangent: Vec3,
    skinned_normal: Vec3,
    joints_address: Int,
    weights_address: Int,
    influences_per_vertex: Int,
) -> Vec3:
    """Transforms a morphed vertex tangent matching `draw.method` (`SKIN_LBS`, `SKIN_DQS`, `SKIN_COR`)
    across `1..8` influences and Gram-Schmidt orthonormalizes it against `skinned_normal`."""
    var n_inf = max(1, min(SKIN_MAX_INFLUENCES, influences_per_vertex))
    var out_t: Vec3
    if draw.method != SKIN_LBS:
        # `effective_method` guarantees rigid orthonormal joint matrices for DQS/COR,
        # so the cofactor transform equals the rotation R_j and `skin_vertex_n` produces
        # the exact quaternion-averaged + agreement-faded rotated tangent direction.
        out_t = skin_vertex_n(draw, Vec3(), tangent, Vec3(), joints_address, weights_address, n_inf)[1]
    else:
        var palette = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=draw.palette)
        var joints = Pointer[UInt16, origin=MutAnyOrigin](unsafe_from_address=joints_address)
        var weights = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=weights_address)
        var st = Vec3()
        var total = Float32(0.0)
        for i in range(n_inf):
            var wi = weights[unsafe_offset=i]
            if wi <= Float32(0.0):
                continue
            var ji = Int(joints[unsafe_offset=i])
            if ji < 0 or ji >= draw.joint_count:
                continue
            var m = ji * PALETTE_FLOATS
            var ti = Vec3(
                palette[unsafe_offset=m] * tangent.x + palette[unsafe_offset=m + 1] * tangent.y + palette[unsafe_offset=m + 2] * tangent.z,
                palette[unsafe_offset=m + 4] * tangent.x + palette[unsafe_offset=m + 5] * tangent.y + palette[unsafe_offset=m + 6] * tangent.z,
                palette[unsafe_offset=m + 8] * tangent.x + palette[unsafe_offset=m + 9] * tangent.y + palette[unsafe_offset=m + 10] * tangent.z,
            )
            st = st + ti * wi
            total += wi
        out_t = st * (Float32(1.0) / total) if total > Float32(1.0e-5) else tangent
    # Gram-Schmidt orthogonalize against skinned_normal
    out_t = out_t - skinned_normal * out_t.dot(skinned_normal)
    var tl = out_t.length()
    if tl > Float32(1.0e-6):
        return out_t * (Float32(1.0) / tl)
    return tangent


def skin_mesh_vertex_exact(
    bind_mesh: NativeMesh,
    vi: Int,
    vc: Int,
    draw: SkinDraw,
    morph_weights: List[Float32],
    has_extra: Bool,
    has_centers: Bool,
    mut j8_scratch: List[UInt16],
    mut w8_scratch: List[Float32],
) -> Tuple[Vec3, Vec3, Vec3]:
    """Unified 4/8-influence exact vertex skinning (`SKIN_LBS`, `SKIN_DQS`, `SKIN_COR`) with
    `morph_positions`, `morph_normals`, and `morph_tangents` plus `skin_tangent_n`
    Gram-Schmidt orthonormalization. Zero per-vertex allocation via `j8_scratch`/`w8_scratch`."""
    var p = Vec3(bind_mesh.positions[vi * 3], bind_mesh.positions[vi * 3 + 1], bind_mesh.positions[vi * 3 + 2])
    var has_nrm = len(bind_mesh.normals) >= vc * 3
    var n = (
        Vec3(bind_mesh.normals[vi * 3], bind_mesh.normals[vi * 3 + 1], bind_mesh.normals[vi * 3 + 2])
        if has_nrm
        else Vec3(0.0, 1.0, 0.0)
    )
    var has_tan = len(bind_mesh.tangents) >= vc * 4
    var t: Vec3
    if has_tan:
        t = Vec3(bind_mesh.tangents[vi * 4], bind_mesh.tangents[vi * 4 + 1], bind_mesh.tangents[vi * 4 + 2])
    else:
        var ref_v = Vec3(0.0, 0.0, 1.0) if abs(n.y) > Float32(0.9) else Vec3(0.0, 1.0, 0.0)
        t = ref_v.cross(n).normalized()

    var targets = min(len(morph_weights), bind_mesh.morph_count)
    if targets > 0 and vc > 0:
        var stride_m = vc * 3
        var pos_targets = min(targets, len(bind_mesh.morph_positions) // stride_m)
        var nrm_targets = min(targets, len(bind_mesh.morph_normals) // stride_m)
        var tan_targets = min(targets, len(bind_mesh.morph_tangents) // stride_m)
        var applied_nrm = False
        for mi in range(targets):
            var mw = morph_weights[mi]
            if mw == Float32(0.0):
                continue
            var off = (mi * vc + vi) * 3
            if mi < pos_targets:
                p = p + Vec3(
                    bind_mesh.morph_positions[off],
                    bind_mesh.morph_positions[off + 1],
                    bind_mesh.morph_positions[off + 2],
                ) * mw
            if mi < nrm_targets:
                n = n + Vec3(
                    bind_mesh.morph_normals[off],
                    bind_mesh.morph_normals[off + 1],
                    bind_mesh.morph_normals[off + 2],
                ) * mw
                applied_nrm = True
            if mi < tan_targets:
                t = t + Vec3(
                    bind_mesh.morph_tangents[off],
                    bind_mesh.morph_tangents[off + 1],
                    bind_mesh.morph_tangents[off + 2],
                ) * mw
        if applied_nrm:
            var nl = n.length()
            if nl > Float32(1.0e-6):
                n = n * (Float32(1.0) / nl)

    var rigged = len(bind_mesh.joints) >= vc * 4 and len(bind_mesh.weights) >= vc * 4 and draw.palette != 0
    if not rigged:
        # Still Gram-Schmidt orthogonalize morphed tangent against morphed normal
        var ot = t - n * t.dot(n)
        var otl = ot.length()
        if otl > Float32(1.0e-6):
            t = ot * (Float32(1.0) / otl)
        return (p, n, t)

    var center = (
        Vec3(bind_mesh.centers[vi * 3], bind_mesh.centers[vi * 3 + 1], bind_mesh.centers[vi * 3 + 2])
        if has_centers
        else p
    )
    var j_addr: Int
    var w_addr: Int
    var n_inf: Int
    if has_extra:
        for k in range(4):
            j8_scratch[k] = bind_mesh.joints[vi * 4 + k]
            w8_scratch[k] = bind_mesh.weights[vi * 4 + k]
            j8_scratch[4 + k] = bind_mesh.joints_extra[vi * 4 + k]
            w8_scratch[4 + k] = bind_mesh.weights_extra[vi * 4 + k]
        j_addr = Int(j8_scratch.unsafe_ptr())
        w_addr = Int(w8_scratch.unsafe_ptr())
        n_inf = SKIN_MAX_INFLUENCES
    else:
        j_addr = Int(bind_mesh.joints.unsafe_ptr()) + vi * 8
        w_addr = Int(bind_mesh.weights.unsafe_ptr()) + vi * 16
        n_inf = 4
    var res = skin_vertex_n(draw, p, n, center, j_addr, w_addr, n_inf)
    var out_t = skin_tangent_n(draw, t, res[1], j_addr, w_addr, n_inf)
    return (res[0], res[1], out_t)


def skin_mesh_position_exact(
    bind_mesh: NativeMesh,
    vi: Int,
    vc: Int,
    draw: SkinDraw,
    morph_weights: List[Float32],
    has_extra: Bool,
    has_centers: Bool,
    mut j8_scratch: List[UInt16],
    mut w8_scratch: List[Float32],
) -> Vec3:
    """Unified 4/8-influence exact vertex position skinning with `morph_positions` (for prev-frame
    motion vectors in `_skin_and_upload_vulkan_exact`)."""
    var p = Vec3(bind_mesh.positions[vi * 3], bind_mesh.positions[vi * 3 + 1], bind_mesh.positions[vi * 3 + 2])
    var targets = min(
        len(morph_weights),
        min(bind_mesh.morph_count, len(bind_mesh.morph_positions) // max(1, vc * 3)),
    )
    for mi in range(targets):
        var mw = morph_weights[mi]
        if mw == Float32(0.0):
            continue
        var off = (mi * vc + vi) * 3
        p = p + Vec3(
            bind_mesh.morph_positions[off],
            bind_mesh.morph_positions[off + 1],
            bind_mesh.morph_positions[off + 2],
        ) * mw
    var rigged = len(bind_mesh.joints) >= vc * 4 and len(bind_mesh.weights) >= vc * 4 and draw.palette != 0
    if not rigged:
        return p
    var center = (
        Vec3(bind_mesh.centers[vi * 3], bind_mesh.centers[vi * 3 + 1], bind_mesh.centers[vi * 3 + 2])
        if has_centers
        else p
    )
    var n_dummy = Vec3(0.0, 1.0, 0.0)
    if has_extra:
        for k in range(4):
            j8_scratch[k] = bind_mesh.joints[vi * 4 + k]
            w8_scratch[k] = bind_mesh.weights[vi * 4 + k]
            j8_scratch[4 + k] = bind_mesh.joints_extra[vi * 4 + k]
            w8_scratch[4 + k] = bind_mesh.weights_extra[vi * 4 + k]
        return skin_vertex_n(draw, p, n_dummy, center, Int(j8_scratch.unsafe_ptr()), Int(w8_scratch.unsafe_ptr()), SKIN_MAX_INFLUENCES)[0]
    return skin_vertex_n(
        draw, p, n_dummy, center, Int(bind_mesh.joints.unsafe_ptr()) + vi * 8, Int(bind_mesh.weights.unsafe_ptr()) + vi * 16, 4
    )[0]


@fieldwise_init
struct _SkinExactChunkCtx(Copyable, Movable):
    var bind_mesh_addr: Int
    var morph_weights_addr: Int
    var out_positions_addr: Int
    var out_normals_addr: Int
    var out_tangents_addr: Int
    var draw: SkinDraw
    var vc: Int
    var chunk_size: Int
    var has_extra: Bool
    var has_centers: Bool
    var has_dst_nrm: Bool
    var has_dst_tan4: Bool
    var has_bind_tan4: Bool


def _skin_exact_chunk_worker(ctx_addr: Int, chunk_idx: Int):
    """Parallel CPU skinning chunk worker for `skin_mesh_to_buffers_exact` (#046).
    Calls the exact `skin_mesh_vertex_exact` kernel on a disjoint vertex range so
    positions, normals, and Gram-Schmidt tangents are bit-identical to serial."""
    ref ctx = Pointer[_SkinExactChunkCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var v_start = chunk_idx * ctx.chunk_size
    if v_start >= ctx.vc:
        return
    var v_end = min(ctx.vc, v_start + ctx.chunk_size)
    ref bind_mesh = Pointer[NativeMesh, ImmutAnyOrigin](unsafe_from_address=ctx.bind_mesh_addr)[unsafe_offset=0]
    ref morph_weights = Pointer[List[Float32], ImmutAnyOrigin](unsafe_from_address=ctx.morph_weights_addr)[unsafe_offset=0]
    var out_pos = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.out_positions_addr)
    var out_nrm = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.out_normals_addr)
    var out_tan = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.out_tangents_addr)
    var j8_tmp = List[UInt16](length=SKIN_MAX_INFLUENCES, fill=UInt16(0))
    var w8_tmp = List[Float32](length=SKIN_MAX_INFLUENCES, fill=Float32(0.0))
    for vi in range(v_start, v_end):
        var res = skin_mesh_vertex_exact(
            bind_mesh, vi, ctx.vc, ctx.draw, morph_weights, ctx.has_extra, ctx.has_centers, j8_tmp, w8_tmp
        )
        out_pos[unsafe_offset=vi * 3 + 0] = res[0].x
        out_pos[unsafe_offset=vi * 3 + 1] = res[0].y
        out_pos[unsafe_offset=vi * 3 + 2] = res[0].z
        if ctx.has_dst_nrm:
            out_nrm[unsafe_offset=vi * 3 + 0] = res[1].x
            out_nrm[unsafe_offset=vi * 3 + 1] = res[1].y
            out_nrm[unsafe_offset=vi * 3 + 2] = res[1].z
        if ctx.has_dst_tan4:
            out_tan[unsafe_offset=vi * 4 + 0] = res[2].x
            out_tan[unsafe_offset=vi * 4 + 1] = res[2].y
            out_tan[unsafe_offset=vi * 4 + 2] = res[2].z
            out_tan[unsafe_offset=vi * 4 + 3] = bind_mesh.tangents[vi * 4 + 3] if ctx.has_bind_tan4 else Float32(1.0)
    _ = len(j8_tmp) + len(w8_tmp)


def skin_mesh_to_buffers_exact(
    bind_mesh: NativeMesh,
    skin: NativeSkin,
    matrices: List[Mat4],
    mesh_inverse: Optional[Mat4],
    method: Int,
    morph_weights: List[Float32],
    mut out_positions: List[Float32],
    mut out_normals: List[Float32],
    mut out_tangents: List[Float32],
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
):
    """Unified 4/8-influence exact skinning (`SKIN_LBS`, `SKIN_DQS`, `SKIN_COR`) into caller-owned
    `out_positions`, `out_normals`, and optional `out_tangents` (`vc * 4`, preserving handedness `w`),
    applying `morph_positions`, `morph_normals`, `morph_tangents`, and `skin_tangent_n`.
    When `vc >= SKIN_PARALLEL_MIN_VERTS` (256) and a ready `JobPool` is provided via `pool_opt`,
    dispatches vertex chunks across `JobPool` via `run_parallel_ctx` with bit-identical output (#046)."""
    var vc = bind_mesh.vertex_count()
    if vc <= 0 or len(skin.joints) == 0 or len(out_positions) < vc * 3:
        return
    var palette = List[Float32](length=len(skin.joints) * PALETTE_FLOATS, fill=Float32(0.0))
    var draw = SkinDraw()
    draw.palette = Int(palette.unsafe_ptr())
    draw.joint_count = len(skin.joints)
    var rigid = fill_palette(draw.palette, skin, matrices, mesh_inverse)
    var has_centers = len(bind_mesh.centers) == vc * 3
    draw.method = effective_method(method, rigid, has_centers)
    var has_extra = bind_mesh.has_extra_influences()
    var has_dst_nrm = len(out_normals) >= vc * 3
    var has_dst_tan4 = len(out_tangents) >= vc * 4
    var has_bind_tan4 = len(bind_mesh.tangents) >= vc * 4
    var use_parallel = False
    if vc >= SKIN_PARALLEL_MIN_VERTS and pool_opt:
        if pool_opt.value()[].ready():
            use_parallel = True
    if use_parallel:
        var chunk_size = max(SKIN_PARALLEL_CHUNK_VERTS, (vc + 63) // 64)
        var n_chunks = (vc + chunk_size - 1) // chunk_size
        var ctx = _SkinExactChunkCtx(
            Int(Pointer(to=bind_mesh)),
            Int(Pointer(to=morph_weights)),
            Int(out_positions.unsafe_ptr()),
            Int(out_normals.unsafe_ptr()) if has_dst_nrm else 0,
            Int(out_tangents.unsafe_ptr()) if has_dst_tan4 else 0,
            draw,
            vc,
            chunk_size,
            has_extra,
            has_centers,
            has_dst_nrm,
            has_dst_tan4,
            has_bind_tan4,
        )
        run_parallel_ctx(pool_opt.value()[], n_chunks, ctx, _skin_exact_chunk_worker)
        _ = (
            len(palette)
            + len(morph_weights)
            + len(out_positions)
            + len(out_normals)
            + len(out_tangents)
            + bind_mesh.vertex_count()
        )
        return
    var j8_tmp = List[UInt16](length=SKIN_MAX_INFLUENCES, fill=UInt16(0))
    var w8_tmp = List[Float32](length=SKIN_MAX_INFLUENCES, fill=Float32(0.0))
    for vi in range(vc):
        var res = skin_mesh_vertex_exact(
            bind_mesh, vi, vc, draw, morph_weights, has_extra, has_centers, j8_tmp, w8_tmp
        )
        out_positions[vi * 3 + 0] = res[0].x
        out_positions[vi * 3 + 1] = res[0].y
        out_positions[vi * 3 + 2] = res[0].z
        if has_dst_nrm:
            out_normals[vi * 3 + 0] = res[1].x
            out_normals[vi * 3 + 1] = res[1].y
            out_normals[vi * 3 + 2] = res[1].z
        if has_dst_tan4:
            out_tangents[vi * 4 + 0] = res[2].x
            out_tangents[vi * 4 + 1] = res[2].y
            out_tangents[vi * 4 + 2] = res[2].z
            out_tangents[vi * 4 + 3] = bind_mesh.tangents[vi * 4 + 3] if has_bind_tan4 else Float32(1.0)
    _ = len(palette) + len(j8_tmp) + len(w8_tmp)


def skin_mesh_to_buffers_exact_parallel(
    mut pool: JobPool,
    bind_mesh: NativeMesh,
    skin: NativeSkin,
    matrices: List[Mat4],
    mesh_inverse: Optional[Mat4],
    method: Int,
    morph_weights: List[Float32],
    mut out_positions: List[Float32],
    mut out_normals: List[Float32],
    mut out_tangents: List[Float32],
):
    """Convenience parallel CPU skinning wrapper dispatching `skin_mesh_to_buffers_exact`
    across `pool` via `run_parallel_ctx` (#046)."""
    skin_mesh_to_buffers_exact(
        bind_mesh,
        skin,
        matrices,
        mesh_inverse,
        method,
        morph_weights,
        out_positions,
        out_normals,
        out_tangents,
        pool_opt=Pointer[JobPool, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=pool))),
    )
    _ = pool.workers


def bind_manifest_rbf_driver(model: NativeModel, spec: ManifestRbfDriver) -> RbfPoseDriver:
    """Binds a `ManifestRbfDriver` specification onto `model`'s node and morph-target indices
    and precomputes `Phi^-1` / `W = Phi^-1 * Y` for zero-allocation corrective evaluation."""
    return _bind_manifest_rbf_driver(model, spec)


def bind_manifest_rbf_drivers(model: NativeModel, specs: List[ManifestRbfDriver]) -> List[RbfPoseDriver]:
    """Binds every `ManifestRbfDriver` from a manifest onto `model`."""
    return _bind_manifest_rbf_drivers(model, specs)


def evaluate_manifest_rbf_drivers(mut drivers: List[RbfPoseDriver], mut model: NativeModel):
    """Evaluates bound `ManifestRbfDriver` correctives directly into `model.morph_weights`."""
    for i in range(len(drivers)):
        drivers[i].apply(model)


def evaluate_manifest_rbf_drivers_to_pose(
    mut drivers: List[RbfPoseDriver],
    pose: Pose,
    model: NativeModel,
    mut out_morph_weights: List[Float32],
):
    """Evaluates bound `ManifestRbfDriver` correctives non-mutatingly into `out_morph_weights`."""
    for i in range(len(drivers)):
        drivers[i].apply_to_pose(pose, model, out_morph_weights)


struct CorWork(Copyable, Movable):
    """What the threads of `compute_cor` / `compute_cor_n` share: addresses of its lists."""
    var count: Int
    var joint_count: Int
    var max_inf: Int
    var step: Int
    var vj: Int
    var vw: Int
    var vn: Int
    var pair_start: Int
    var entry_triangle: Int
    var entry_low: Int
    var entry_high: Int
    var area: Int
    var centroid: Int
    var centers: Int

    def __init__(out self):
        self.count = 0
        self.joint_count = 0
        self.max_inf = 4
        self.step = 1
        self.vj = 0
        self.vw = 0
        self.vn = 0
        self.pair_start = 0
        self.entry_triangle = 0
        self.entry_low = 0
        self.entry_high = 0
        self.area = 0
        self.centroid = 0
        self.centers = 0


@fieldwise_init
struct CorSlice(Copyable, ImplicitlyCopyable, Movable):
    var work: Int
    var first: Int


# Never inlined: this calls libm's exp, which must stay out of whatever
# simulation function reads a model (the machine-code audit, docs/DETERMINISM.md).
@no_inline
def cor_vertices(work: CorWork, first: Int):
    """The centers of vertices first, first + step, ..."""
    var vj = Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=work.vj)
    var vw = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=work.vw)
    var vn = Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=work.vn)
    var pair_start = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=work.pair_start)
    var entry_triangle = Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=work.entry_triangle)
    var entry_low = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=work.entry_low)
    var entry_high = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=work.entry_high)
    var area = Pointer[Float64, origin=MutAnyOrigin](unsafe_from_address=work.area)
    var centroid = Pointer[Float64, origin=MutAnyOrigin](unsafe_from_address=work.centroid)
    var centers = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=work.centers)
    var joint_count = work.joint_count
    var stride = max(1, work.max_inf)
    var inverse_sigma = 1.0 / (COR_SIGMA * COR_SIGMA)
    for v in range(first, work.count, work.step):
        var n = Int(vn[unsafe_offset=v])
        if n < 2:
            continue
        var sum = Float64(0)
        var sx = Float64(0)
        var sy = Float64(0)
        var sz = Float64(0)
        var v_base = v * stride
        for e in range(n):
            for f in range(e + 1, n):
                var je = Int(vj[unsafe_offset=v_base + e])
                var jf = Int(vj[unsafe_offset=v_base + f])
                var low = min(je, jf)
                var high = max(je, jf)
                var p_low = Float64(vw[unsafe_offset=v_base + e] if je < jf else vw[unsafe_offset=v_base + f])
                var p_high = Float64(vw[unsafe_offset=v_base + f] if je < jf else vw[unsafe_offset=v_base + e])
                var product = p_low * p_high
                var key = low * joint_count + high
                for at in range(pair_start[unsafe_offset=key], pair_start[unsafe_offset=key + 1]):
                    var v_low = Float64(entry_low[unsafe_offset=at])
                    var v_high = Float64(entry_high[unsafe_offset=at])
                    var difference = p_low * v_high - p_high * v_low
                    var x = difference * difference * inverse_sigma
                    if x > 30.0:
                        continue
                    var t = Int(entry_triangle[unsafe_offset=at])
                    var s = product * v_low * v_high * exp(-x) * area[unsafe_offset=t]
                    sum += s
                    sx += s * centroid[unsafe_offset=t * 3]
                    sy += s * centroid[unsafe_offset=t * 3 + 1]
                    sz += s * centroid[unsafe_offset=t * 3 + 2]
        if sum > 1.0e-30:
            centers[unsafe_offset=v * 3] = Float32(sx / sum)
            centers[unsafe_offset=v * 3 + 1] = Float32(sy / sum)
            centers[unsafe_offset=v * 3 + 2] = Float32(sz / sum)


def _cor_job_entry(context: Int, job_idx: Int):
    ref work = Pointer[CorWork, origin=MutAnyOrigin](unsafe_from_address=context)[unsafe_offset=0]
    cor_vertices(work, job_idx)


@no_inline
def _compute_cor_core(
    positions: List[Float32],
    indices: List[Int],
    joints: List[UInt16],
    weights: List[Float32],
    influences_per_vertex: Int,
    pool_address: Int = 0,
) -> List[Float32]:
    """Unified N-influence (up to `SKIN_MAX_INFLUENCES` = 8) Center-of-Rotation (Le & Hodgins 2016)
    precomputation in bind space across all vertex joint pairs without top-4 truncation."""
    var count = len(positions) // 3
    var stride = max(1, min(SKIN_MAX_INFLUENCES, influences_per_vertex))
    var centers = positions.copy()
    if count == 0 or len(weights) < count * stride or len(joints) < count * stride:
        return centers^
    var vj = List[Int32](length=count * stride, fill=-1)
    var vw = List[Float32](length=count * stride, fill=0)
    var vn = List[UInt8](length=count, fill=0)
    var joint_count = 0
    for v in range(count):
        var total = Float32(0)
        var n = 0
        var v_base = v * stride
        for i in range(stride):
            var weight = weights[v_base + i]
            if weight <= 0:
                continue
            var joint = Int32(joints[v_base + i])
            total += weight
            var found = -1
            for k in range(n):
                if vj[v_base + k] == joint:
                    found = k
                    break
            if found < 0:
                found = n
                vj[v_base + n] = joint
                n += 1
            vw[v_base + found] += weight
            joint_count = max(joint_count, Int(joint) + 1)
        if total > 0.00001:
            for k in range(n):
                vw[v_base + k] = vw[v_base + k] / total
            vn[v] = UInt8(n)
    if joint_count < 2 or joint_count > COR_MAX_JOINTS:
        return centers^
    var tri_stride = 3 * stride
    var triangles = len(indices) // 3
    var tj = List[Int32](length=triangles * tri_stride, fill=-1)
    var tw = List[Float32](length=triangles * tri_stride, fill=0)
    var tn = List[UInt8](length=triangles, fill=0)
    var area = List[Float64](length=triangles, fill=0)
    var centroid = List[Float64](length=triangles * 3, fill=0)
    var pair_start = List[Int](length=joint_count * joint_count + 1, fill=0)
    for t in range(triangles):
        var a = indices[t * 3]
        var b = indices[t * 3 + 1]
        var c = indices[t * 3 + 2]
        if a < 0 or b < 0 or c < 0 or a >= count or b >= count or c >= count:
            continue
        var ax = Float64(positions[a * 3])
        var ay = Float64(positions[a * 3 + 1])
        var az = Float64(positions[a * 3 + 2])
        var ux = Float64(positions[b * 3]) - ax
        var uy = Float64(positions[b * 3 + 1]) - ay
        var uz = Float64(positions[b * 3 + 2]) - az
        var wx = Float64(positions[c * 3]) - ax
        var wy = Float64(positions[c * 3 + 1]) - ay
        var wz = Float64(positions[c * 3 + 2]) - az
        var nx = uy * wz - uz * wy
        var ny = uz * wx - ux * wz
        var nz = ux * wy - uy * wx
        var size = 0.5 * sqrt(nx * nx + ny * ny + nz * nz)
        if size <= 0:
            continue
        area[t] = size
        centroid[t * 3] = ax + (ux + wx) / 3.0
        centroid[t * 3 + 1] = ay + (uy + wy) / 3.0
        centroid[t * 3 + 2] = az + (uz + wz) / 3.0
        var n = 0
        var t_base = t * tri_stride
        for corner in range(3):
            var v = indices[t * 3 + corner]
            var v_base = v * stride
            for k in range(Int(vn[v])):
                var joint = vj[v_base + k]
                var found = -1
                for e in range(n):
                    if tj[t_base + e] == joint:
                        found = e
                        break
                if found < 0:
                    found = n
                    tj[t_base + n] = joint
                    n += 1
                tw[t_base + found] += vw[v_base + k] / 3.0
        tn[t] = UInt8(n)
        for e in range(n):
            for f in range(e + 1, n):
                var low = min(Int(tj[t_base + e]), Int(tj[t_base + f]))
                var high = max(Int(tj[t_base + e]), Int(tj[t_base + f]))
                pair_start[low * joint_count + high + 1] += 1
    for key in range(joint_count * joint_count):
        pair_start[key + 1] += pair_start[key]
    var entries = pair_start[joint_count * joint_count]
    var entry_triangle = List[Int32](length=entries, fill=0)
    var entry_low = List[Float32](length=entries, fill=0)
    var entry_high = List[Float32](length=entries, fill=0)
    var cursor = List[Int](length=joint_count * joint_count, fill=0)
    for t in range(triangles):
        var n = Int(tn[t])
        var t_base = t * tri_stride
        for e in range(n):
            for f in range(e + 1, n):
                var je = Int(tj[t_base + e])
                var jf = Int(tj[t_base + f])
                var key = min(je, jf) * joint_count + max(je, jf)
                var at = pair_start[key] + cursor[key]
                cursor[key] += 1
                entry_triangle[at] = Int32(t)
                entry_low[at] = tw[t_base + e] if je < jf else tw[t_base + f]
                entry_high[at] = tw[t_base + f] if je < jf else tw[t_base + e]
    var work = CorWork()
    work.count = count
    work.joint_count = joint_count
    work.max_inf = stride
    work.vj = Int(vj.unsafe_ptr())
    work.vw = Int(vw.unsafe_ptr())
    work.vn = Int(vn.unsafe_ptr())
    work.pair_start = Int(pair_start.unsafe_ptr())
    work.entry_triangle = Int(entry_triangle.unsafe_ptr())
    work.entry_low = Int(entry_low.unsafe_ptr())
    work.entry_high = Int(entry_high.unsafe_ptr())
    work.area = Int(area.unsafe_ptr())
    work.centroid = Int(centroid.unsafe_ptr())
    work.centers = Int(centers.unsafe_ptr())
    var threads = 1
    if count * (entries // max(joint_count, 1) + 1) > COR_THREAD_WORK:
        if pool_address != 0:
            ref ext_pool = Pointer[JobPool, origin=MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
            threads = max(1, min(COR_MAX_THREADS, ext_pool.workers + 1))
        else:
            threads = max(1, min(COR_MAX_THREADS, default_worker_count()))
    work.step = threads
    if threads <= 1:
        cor_vertices(work, 0)
    elif pool_address != 0:
        ref ext_pool = Pointer[JobPool, origin=MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
        run_parallel_ctx(ext_pool, threads, work, _cor_job_entry)
    else:
        var pool = JobPool()
        if pool.allocate() and pool.start(threads - 1):
            run_parallel_ctx(pool, threads, work, _cor_job_entry)
            pool.stop()
        else:
            for idx in range(threads):
                cor_vertices(work, idx)
    _ = len(vj) + len(vw) + len(vn) + len(pair_start) + len(entry_triangle) + len(entry_low) + len(entry_high) + len(area) + len(centroid)
    return centers^


@no_inline
def compute_cor(
    positions: List[Float32],
    indices: List[Int],
    joints: List[UInt16],
    weights: List[Float32],
    pool_address: Int = 0,
    influences_per_vertex: Int = 0,
) -> List[Float32]:
    """Every vertex's center of rotation, three floats each, in bind space.
    Automatically supports both 4-influence and 8-influence (`SKIN_MAX_INFLUENCES`) weight arrays."""
    var count = len(positions) // 3
    if count == 0 or len(weights) != len(joints) or len(weights) == 0:
        return positions.copy()
    var stride = influences_per_vertex
    if stride <= 0:
        if len(weights) % count != 0:
            return positions.copy()
        stride = len(weights) // count
    if stride < 1 or stride > SKIN_MAX_INFLUENCES:
        return positions.copy()
    return _compute_cor_core(positions, indices, joints, weights, stride, pool_address)


@no_inline
def compute_cor_n(
    positions: List[Float32],
    indices: List[Int],
    joints: List[UInt16],
    weights: List[Float32],
    influences_per_vertex: Int = 8,
    pool_address: Int = 0,
) -> List[Float32]:
    """Full N-influence (up to `SKIN_MAX_INFLUENCES` = 8) Center-of-Rotation (Le & Hodgins 2016)
    precomputation in bind space across all vertex joint pairs without top-4 truncation."""
    return _compute_cor_core(positions, indices, joints, weights, influences_per_vertex, pool_address)


def skin_mesh_n(
    mut model: NativeModel,
    mesh_index: Int,
    method: Int,
    joints_n: List[UInt16],
    weights_n: List[Float32],
    influences_per_vertex: Int = 8,
) -> List[Float32]:
    """Skins a mesh with up to `SKIN_MAX_INFLUENCES` (8) bone influences per vertex across
    `SKIN_LBS`, `SKIN_DUAL_QUAT`, and `SKIN_COR` (exact 4-step power-iteration + LBS fade parity)."""
    var count = model.meshes[mesh_index].vertex_count()
    var out = List[Float32](length=count * 8, fill=Float32(0.0))
    var stride = max(1, min(SKIN_MAX_INFLUENCES, influences_per_vertex))
    var skin_index = model.meshes[mesh_index].skin
    if skin_index < 0 or skin_index >= len(model.skins) or len(weights_n) < count * stride or len(joints_n) < count * stride:
        return out^
    var transforms = model.global_transforms()
    var palette = List[Float32](length=max(1, len(model.skins[skin_index].joints)) * PALETTE_FLOATS, fill=Float32(0.0))
    var draw = SkinDraw()
    draw.palette = Int(palette.unsafe_ptr())
    draw.joint_count = len(model.skins[skin_index].joints)
    var rigid = fill_palette(draw.palette, model.skins[skin_index], transforms)
    var has_centers = len(model.meshes[mesh_index].centers) == count * 3
    draw.method = effective_method(method, rigid, has_centers)
    var weights = model.morph_weights.copy()
    var morphs = min(model.meshes[mesh_index].morph_count, len(weights))
    var has_any_morph = (
        len(model.meshes[mesh_index].morph_positions) >= morphs * count * 3
        or len(model.meshes[mesh_index].morph_normals) >= morphs * count * 3
        or len(model.meshes[mesh_index].morph_tangents) >= morphs * count * 3
    )
    if morphs > 0 and has_any_morph:
        draw.morph_count = morphs
        draw.morph_weights = Int(weights.unsafe_ptr())
    ref mesh = model.meshes[mesh_index]
    for vertex in range(count):
        var position = Vec3(mesh.positions[vertex * 3], mesh.positions[vertex * 3 + 1], mesh.positions[vertex * 3 + 2])
        var normal = Vec3(mesh.normals[vertex * 3], mesh.normals[vertex * 3 + 1], mesh.normals[vertex * 3 + 2])
        if draw.morph_count > 0:
            var moved = morphed(position, normal, vertex, count, mesh.morph_positions, mesh.morph_normals, draw)
            position = moved[0]
            normal = moved[1]
        var center = position
        if has_centers:
            center = Vec3(mesh.centers[vertex * 3], mesh.centers[vertex * 3 + 1], mesh.centers[vertex * 3 + 2])
        var result = skin_vertex_n(
            draw,
            position,
            normal,
            center,
            Int(joints_n.unsafe_ptr()) + vertex * stride * 2,
            Int(weights_n.unsafe_ptr()) + vertex * stride * 4,
            stride,
        )
        out[vertex * 8] = result[0].x
        out[vertex * 8 + 1] = result[0].y
        out[vertex * 8 + 2] = result[0].z
        out[vertex * 8 + 4] = result[1].x
        out[vertex * 8 + 5] = result[1].y
        out[vertex * 8 + 6] = result[1].z
    _ = len(palette) + len(weights)
    return out^


def skin_mesh(mut model: NativeModel, mesh_index: Int, method: Int) -> List[Float32]:
    """Every vertex of a skinned mesh in the model's pose now, on this thread:
    eight floats each (position, 0, normal, 0), the layout the GPU pass writes.
    For tests, tools and the benchmark; the game skins in vertex jobs."""
    var count = model.meshes[mesh_index].vertex_count()
    var out = List[Float32](length=count * 8, fill=0)
    var skin_index = model.meshes[mesh_index].skin
    if skin_index < 0 or skin_index >= len(model.skins) or len(model.meshes[mesh_index].weights) != count * 4:
        return out^
    var transforms = model.global_transforms()
    var palette = List[Float32](length=max(1, len(model.skins[skin_index].joints)) * PALETTE_FLOATS, fill=0)
    var draw = SkinDraw()
    draw.palette = Int(palette.unsafe_ptr())
    draw.joint_count = len(model.skins[skin_index].joints)
    var rigid = fill_palette(draw.palette, model.skins[skin_index], transforms)
    var has_centers = len(model.meshes[mesh_index].centers) == count * 3
    draw.method = effective_method(method, rigid, has_centers)
    var weights = model.morph_weights.copy()
    var morphs = min(model.meshes[mesh_index].morph_count, len(weights))
    var has_any_morph = (
        len(model.meshes[mesh_index].morph_positions) >= morphs * count * 3
        or len(model.meshes[mesh_index].morph_normals) >= morphs * count * 3
        or len(model.meshes[mesh_index].morph_tangents) >= morphs * count * 3
    )
    if morphs > 0 and has_any_morph:
        draw.morph_count = morphs
        draw.morph_weights = Int(weights.unsafe_ptr())
    ref mesh = model.meshes[mesh_index]
    var has_extra = mesh.has_extra_influences()
    if has_extra:
        var j8 = List[UInt16](length=count * 8, fill=UInt16(0))
        var w8 = List[Float32](length=count * 8, fill=Float32(0.0))
        for v in range(count):
            for k in range(4):
                j8[v * 8 + k] = mesh.joints[v * 4 + k]
                w8[v * 8 + k] = mesh.weights[v * 4 + k]
                j8[v * 8 + 4 + k] = mesh.joints_extra[v * 4 + k]
                w8[v * 8 + 4 + k] = mesh.weights_extra[v * 4 + k]
        return skin_mesh_n(model, mesh_index, method, j8, w8, 8)
    for vertex in range(count):
        var position = Vec3(mesh.positions[vertex * 3], mesh.positions[vertex * 3 + 1], mesh.positions[vertex * 3 + 2])
        var normal = Vec3(mesh.normals[vertex * 3], mesh.normals[vertex * 3 + 1], mesh.normals[vertex * 3 + 2])
        if draw.morph_count > 0:
            var moved = morphed(position, normal, vertex, count, mesh.morph_positions, mesh.morph_normals, draw)
            position = moved[0]
            normal = moved[1]
        var center = position
        if has_centers:
            center = Vec3(mesh.centers[vertex * 3], mesh.centers[vertex * 3 + 1], mesh.centers[vertex * 3 + 2])
        var result = skin_vertex(draw, position, normal, center, Int(mesh.joints.unsafe_ptr()) + vertex * 8, Int(mesh.weights.unsafe_ptr()) + vertex * 16)
        out[vertex * 8] = result[0].x
        out[vertex * 8 + 1] = result[0].y
        out[vertex * 8 + 2] = result[0].z
        out[vertex * 8 + 4] = result[1].x
        out[vertex * 8 + 5] = result[1].y
        out[vertex * 8 + 6] = result[1].z
    _ = len(palette) + len(weights)
    return out^


def skin_mesh_with_tangents(
    mut model: NativeModel,
    mesh_index: Int,
    method: Int,
) -> List[Float32]:
    """Skins a mesh (supporting 4 or 8 bone influences + position/normal/tangent morph deltas)
    into 12 floats per vertex: `(px, py, pz, 0, nx, ny, nz, 0, tx, ty, tz, tw)`."""
    var count = model.meshes[mesh_index].vertex_count()
    var out = List[Float32](length=count * 12, fill=Float32(0.0))
    var skin_index = model.meshes[mesh_index].skin
    if skin_index < 0 or skin_index >= len(model.skins) or len(model.meshes[mesh_index].weights) != count * 4:
        return out^
    var transforms = model.global_transforms()
    var palette = List[Float32](length=max(1, len(model.skins[skin_index].joints)) * PALETTE_FLOATS, fill=Float32(0.0))
    var draw = SkinDraw()
    draw.palette = Int(palette.unsafe_ptr())
    draw.joint_count = len(model.skins[skin_index].joints)
    var rigid = fill_palette(draw.palette, model.skins[skin_index], transforms)
    var has_centers = len(model.meshes[mesh_index].centers) == count * 3
    draw.method = effective_method(method, rigid, has_centers)
    var weights = model.morph_weights.copy()
    var morphs = min(model.meshes[mesh_index].morph_count, len(weights))
    var has_any_morph = (
        len(model.meshes[mesh_index].morph_positions) >= morphs * count * 3
        or len(model.meshes[mesh_index].morph_normals) >= morphs * count * 3
        or len(model.meshes[mesh_index].morph_tangents) >= morphs * count * 3
    )
    if morphs > 0 and has_any_morph:
        draw.morph_count = morphs
        draw.morph_weights = Int(weights.unsafe_ptr())
    ref mesh = model.meshes[mesh_index]
    var has_tang = len(mesh.tangents) == count * 4
    var has_extra = mesh.has_extra_influences()
    var j8 = List[UInt16]()
    var w8 = List[Float32]()
    if has_extra:
        j8 = List[UInt16](length=count * 8, fill=UInt16(0))
        w8 = List[Float32](length=count * 8, fill=Float32(0.0))
        for v in range(count):
            for k in range(4):
                j8[v * 8 + k] = mesh.joints[v * 4 + k]
                w8[v * 8 + k] = mesh.weights[v * 4 + k]
                j8[v * 8 + 4 + k] = mesh.joints_extra[v * 4 + k]
                w8[v * 8 + 4 + k] = mesh.weights_extra[v * 4 + k]
    var stride = 8 if has_extra else 4
    var j_base_addr = Int(j8.unsafe_ptr()) if has_extra else Int(mesh.joints.unsafe_ptr())
    var w_base_addr = Int(w8.unsafe_ptr()) if has_extra else Int(mesh.weights.unsafe_ptr())
    for vertex in range(count):
        var position = Vec3(mesh.positions[vertex * 3], mesh.positions[vertex * 3 + 1], mesh.positions[vertex * 3 + 2])
        var normal = Vec3(mesh.normals[vertex * 3], mesh.normals[vertex * 3 + 1], mesh.normals[vertex * 3 + 2])
        var tangent = Vec3(
            mesh.tangents[vertex * 4], mesh.tangents[vertex * 4 + 1], mesh.tangents[vertex * 4 + 2]
        ) if has_tang else Vec3(Float32(1.0), Float32(0.0), Float32(0.0))
        var t_sign = mesh.tangents[vertex * 4 + 3] if has_tang else Float32(1.0)
        if draw.morph_count > 0:
            var moved = morphed_with_tangent(
                position, normal, tangent, vertex, count,
                mesh.morph_positions, mesh.morph_normals, mesh.morph_tangents, draw,
            )
            position = moved[0]
            normal = moved[1]
            tangent = moved[2]
        var center = position
        if has_centers:
            center = Vec3(mesh.centers[vertex * 3], mesh.centers[vertex * 3 + 1], mesh.centers[vertex * 3 + 2])
        var j_addr = j_base_addr + vertex * stride * 2
        var w_addr = w_base_addr + vertex * stride * 4
        var result = skin_vertex_n(draw, position, normal, center, j_addr, w_addr, stride)
        var out_t = skin_tangent_n(draw, tangent, result[1], j_addr, w_addr, stride)
        out[vertex * 12] = result[0].x
        out[vertex * 12 + 1] = result[0].y
        out[vertex * 12 + 2] = result[0].z
        out[vertex * 12 + 4] = result[1].x
        out[vertex * 12 + 5] = result[1].y
        out[vertex * 12 + 6] = result[1].z
        out[vertex * 12 + 8] = out_t.x
        out[vertex * 12 + 9] = out_t.y
        out[vertex * 12 + 10] = out_t.z
        out[vertex * 12 + 11] = t_sign
    _ = len(palette) + len(weights) + len(j8) + len(w8)
    return out^


def skin_mesh_with_rbf(
    mut model: NativeModel,
    mesh_index: Int,
    method: Int,
    mut rbf_drivers: List[RbfPoseDriver],
) -> List[Float32]:
    """Evaluates bound `ManifestRbfDriver` correctives into `model.morph_weights` and skins the mesh."""
    evaluate_manifest_rbf_drivers(rbf_drivers, model)
    return skin_mesh(model, mesh_index, method)


struct SkinStretch(Copyable, ImplicitlyCopyable, Movable):
    """How a skinned mesh's triangle edges compare with their bind lengths."""
    var worst: Float32      # the longest edge, in bind lengths
    var stretched: Int      # edges over twice their bind length
    var squashed: Int       # edges under half
    var edges: Int

    def __init__(out self):
        self.worst = 0
        self.stretched = 0
        self.squashed = 0
        self.edges = 0


def edge_stretch(model: NativeModel, mesh_index: Int, skinned: List[Float32]) -> SkinStretch:
    """Measures `skinned` (the layout `skin_mesh` gives) against the bind pose:
    what tools/blender/ds_stretch_check.py measures in Blender, here for any
    method. Edges under 2 mm at bind are left out."""
    var out = SkinStretch()
    var count = len(model.meshes[mesh_index].indices) // 3
    for triangle in range(count):
        for corner in range(3):
            var a = model.meshes[mesh_index].indices[triangle * 3 + corner]
            var b = model.meshes[mesh_index].indices[triangle * 3 + (corner + 1) % 3]
            var rx = model.meshes[mesh_index].positions[a * 3] - model.meshes[mesh_index].positions[b * 3]
            var ry = model.meshes[mesh_index].positions[a * 3 + 1] - model.meshes[mesh_index].positions[b * 3 + 1]
            var rz = model.meshes[mesh_index].positions[a * 3 + 2] - model.meshes[mesh_index].positions[b * 3 + 2]
            var rest = sqrt(rx * rx + ry * ry + rz * rz)
            if rest < 0.002:
                continue
            var dx = skinned[a * 8] - skinned[b * 8]
            var dy = skinned[a * 8 + 1] - skinned[b * 8 + 1]
            var dz = skinned[a * 8 + 2] - skinned[b * 8 + 2]
            var ratio = sqrt(dx * dx + dy * dy + dz * dz) / rest
            out.edges += 1
            out.worst = max(out.worst, ratio)
            if ratio > 2.0:
                out.stretched += 1
            if ratio < 0.5:
                out.squashed += 1
    return out
