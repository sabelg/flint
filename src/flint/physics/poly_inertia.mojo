"""Blow & Binstock (2004) Exact Polyhedral Mass & Principal Inertia (`flint.physics.poly_inertia`).

100% Pure Mojo 1.2 closed-form watertight polyhedral integration over arbitrary `NativeMesh`
or `BRepSolid` geometry:
  - Exact volume, mass, and center of mass via signed tetrahedron integration in `Float64`.
  - Exact 3x3 symmetric covariance & inertia tensor via Blow & Binstock canonical tetrahedron
    covariance + Parallel Axis Theorem shift to center of mass.
  - Exact 3x3 symmetric Jacobi eigendecomposition diagonalizing `I` into
    `(principal_moments, principal_axes_quat)` with guaranteed right-handed `det(R) = +1`.
"""
from std.math import abs, sqrt

from flint.assets.model import NativeMesh
from flint.core.detmath import det_atan2, det_cos, det_sin
from flint.core.math import Quat, Vec3
from flint.procedural.brep import BRepSolid, brep_to_mesh


struct PolyInertiaResult(Copyable, Movable):
    var valid: Bool
    var volume: Float64
    var mass: Float64
    var density: Float64
    var center_of_mass: Vec3
    # Symmetric 3x3 inertia tensor about center of mass (row-major 9 floats)
    var tensor_xx: Float64
    var tensor_yy: Float64
    var tensor_zz: Float64
    var tensor_xy: Float64
    var tensor_xz: Float64
    var tensor_yz: Float64
    # Principal inertia moments (sorted ascending) & orientation quaternion
    var principal_moments: Vec3
    var principal_axes: Quat

    def __init__(out self):
        self.valid = False
        self.volume = 0.0
        self.mass = 0.0
        self.density = 1000.0
        self.center_of_mass = Vec3()
        self.tensor_xx = 0.0
        self.tensor_yy = 0.0
        self.tensor_zz = 0.0
        self.tensor_xy = 0.0
        self.tensor_xz = 0.0
        self.tensor_yz = 0.0
        self.principal_moments = Vec3()
        self.principal_axes = Quat.identity()

    def __init__(out self, *, copy: Self):
        self.valid = copy.valid
        self.volume = copy.volume
        self.mass = copy.mass
        self.density = copy.density
        self.center_of_mass = copy.center_of_mass
        self.tensor_xx = copy.tensor_xx
        self.tensor_yy = copy.tensor_yy
        self.tensor_zz = copy.tensor_zz
        self.tensor_xy = copy.tensor_xy
        self.tensor_xz = copy.tensor_xz
        self.tensor_yz = copy.tensor_yz
        self.principal_moments = copy.principal_moments
        self.principal_axes = copy.principal_axes


def _mat3_to_quat(r: Array[Float64, 9]) -> Quat:
    """Converts a right-handed 3x3 rotation matrix (row-major, columns are principal axes) to `Quat`."""
    var m00 = r[0]; var m01 = r[1]; var m02 = r[2]
    var m10 = r[3]; var m11 = r[4]; var m12 = r[5]
    var m20 = r[6]; var m21 = r[7]; var m22 = r[8]
    var tr = m00 + m11 + m22
    var qx: Float64
    var qy: Float64
    var qz: Float64
    var qw: Float64
    if tr > 0.0:
        var s = sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        var s = sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        var s = sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        var s = sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    return Quat(Float32(qx), Float32(qy), Float32(qz), Float32(qw)).normalized()


def jacobi_eig3x3(
    a00: Float64,
    a11: Float64,
    a22: Float64,
    a01: Float64,
    a02: Float64,
    a12: Float64,
) -> Tuple[Vec3, Quat]:
    """Exact 3x3 symmetric Jacobi eigendecomposition returning `(eigenvalues_asc, rotation_quat)`."""
    var a = Array[Float64, 9](fill=0.0)
    a[0] = a00; a[1] = a01; a[2] = a02
    a[3] = a01; a[4] = a11; a[5] = a12
    a[6] = a02; a[7] = a12; a[8] = a22

    var v = Array[Float64, 9](fill=0.0)
    v[0] = 1.0; v[4] = 1.0; v[8] = 1.0

    for _ in range(32):
        # Find largest off-diagonal element
        var p = 0; var q = 1
        var max_off = abs(a[1])
        if abs(a[2]) > max_off:
            max_off = abs(a[2]); p = 0; q = 2
        if abs(a[5]) > max_off:
            max_off = abs(a[5]); p = 1; q = 2
        if max_off < 1e-13:
            break
        var app = a[p * 3 + p]
        var aqq = a[q * 3 + q]
        var apq = a[p * 3 + q]
        var phi = 0.5 * det_atan2(2.0 * apq, aqq - app)
        var c = det_cos(phi)
        var s = det_sin(phi)

        # Rotate A = G^T A G
        var r = 3 - p - q
        var arp = a[r * 3 + p]
        var arq = a[r * 3 + q]
        a[p * 3 + p] = c * c * app - 2.0 * c * s * apq + s * s * aqq
        a[q * 3 + q] = s * s * app + 2.0 * c * s * apq + c * c * aqq
        a[p * 3 + q] = 0.0
        a[q * 3 + p] = 0.0
        a[r * 3 + p] = c * arp - s * arq
        a[p * 3 + r] = a[r * 3 + p]
        a[r * 3 + q] = s * arp + c * arq
        a[q * 3 + r] = a[r * 3 + q]

        # Accumulate eigenvectors V = V * G
        for row in range(3):
            var vrp = v[row * 3 + p]
            var vrq = v[row * 3 + q]
            v[row * 3 + p] = c * vrp - s * vrq
            v[row * 3 + q] = s * vrp + c * vrq

    # Sort eigenvalues ascending and reorder eigenvector columns accordingly
    var ev: Array[Float64, 3] = [a[0], a[4], a[8]]
    var order: Array[Int, 3] = [0, 1, 2]
    if ev[order[0]] > ev[order[1]]:
        var t = order[0]; order[0] = order[1]; order[1] = t
    if ev[order[1]] > ev[order[2]]:
        var t = order[1]; order[1] = order[2]; order[2] = t
    if ev[order[0]] > ev[order[1]]:
        var t = order[0]; order[0] = order[1]; order[1] = t

    var sorted_v = Array[Float64, 9](fill=0.0)
    for col in range(3):
        var src = order[col]
        sorted_v[0 * 3 + col] = v[0 * 3 + src]
        sorted_v[1 * 3 + col] = v[1 * 3 + src]
        sorted_v[2 * 3 + col] = v[2 * 3 + src]

    # Ensure det(sorted_v) = +1 (proper rotation)
    var det = (
        sorted_v[0] * (sorted_v[4] * sorted_v[8] - sorted_v[5] * sorted_v[7])
        - sorted_v[1] * (sorted_v[3] * sorted_v[8] - sorted_v[5] * sorted_v[6])
        + sorted_v[2] * (sorted_v[3] * sorted_v[7] - sorted_v[4] * sorted_v[6])
    )
    if det < 0.0:
        sorted_v[2] = -sorted_v[2]
        sorted_v[5] = -sorted_v[5]
        sorted_v[8] = -sorted_v[8]

    return (
        Vec3(Float32(ev[order[0]]), Float32(ev[order[1]]), Float32(ev[order[2]])),
        _mat3_to_quat(sorted_v),
    )


def compute_mesh_inertia(mesh: NativeMesh, density: Float64 = 1000.0) -> PolyInertiaResult:
    """Computes exact Blow & Binstock mass, COM, inertia tensor, and principal axes for `mesh`."""
    var res = PolyInertiaResult()
    res.density = density
    var n_tris = len(mesh.indices) // 3
    if n_tris == 0 or len(mesh.positions) < 9:
        return res^

    var vol6 = 0.0
    var cx_sum = 0.0
    var cy_sum = 0.0
    var cz_sum = 0.0
    # Canonical covariance accumulator about origin (6 unique symmetric entries)
    var c_xx = 0.0; var c_yy = 0.0; var c_zz = 0.0
    var c_xy = 0.0; var c_xz = 0.0; var c_yz = 0.0

    for ti in range(n_tris):
        var i0 = mesh.indices[ti * 3] * 3
        var i1 = mesh.indices[ti * 3 + 1] * 3
        var i2 = mesh.indices[ti * 3 + 2] * 3
        var x0 = Float64(mesh.positions[i0]); var y0 = Float64(mesh.positions[i0 + 1]); var z0 = Float64(mesh.positions[i0 + 2])
        var x1 = Float64(mesh.positions[i1]); var y1 = Float64(mesh.positions[i1 + 1]); var z1 = Float64(mesh.positions[i1 + 2])
        var x2 = Float64(mesh.positions[i2]); var y2 = Float64(mesh.positions[i2 + 1]); var z2 = Float64(mesh.positions[i2 + 2])

        var det_a = (
            x0 * (y1 * z2 - z1 * y2)
            - y0 * (x1 * z2 - z1 * x2)
            + z0 * (x1 * y2 - y1 * x2)
        )
        vol6 += det_a
        cx_sum += det_a * (x0 + x1 + x2)
        cy_sum += det_a * (y0 + y1 + y2)
        cz_sum += det_a * (z0 + z1 + z2)

        # Blow & Binstock: integral_{tet} p_i p_j dV = (det_a / 120) * (2*(a_i a_j + b_i b_j + c_i c_j) + a_i b_j + b_i a_j + ...)
        var sx = x0 + x1 + x2
        var sy = y0 + y1 + y2
        var sz = z0 + z1 + z2
        var w = det_a / 120.0
        c_xx += w * (x0 * x0 + x1 * x1 + x2 * x2 + sx * sx)
        c_yy += w * (y0 * y0 + y1 * y1 + y2 * y2 + sy * sy)
        c_zz += w * (z0 * z0 + z1 * z1 + z2 * z2 + sz * sz)
        c_xy += w * (x0 * y0 + x1 * y1 + x2 * y2 + sx * sy)
        c_xz += w * (x0 * z0 + x1 * z1 + x2 * z2 + sx * sz)
        c_yz += w * (y0 * z0 + y1 * z1 + y2 * z2 + sy * sz)

    var vol = vol6 / 6.0
    if abs(vol) < 1e-12:
        return res^

    var inv4v6 = 1.0 / (4.0 * vol6)
    var com_x = cx_sum * inv4v6
    var com_y = cy_sum * inv4v6
    var com_z = cz_sum * inv4v6

    # Shift covariance to COM: C_com = density * (C_origin - vol * com * com^T)
    var k_xx = density * (c_xx - vol * com_x * com_x)
    var k_yy = density * (c_yy - vol * com_y * com_y)
    var k_zz = density * (c_zz - vol * com_z * com_z)
    var k_xy = density * (c_xy - vol * com_x * com_y)
    var k_xz = density * (c_xz - vol * com_x * com_z)
    var k_yz = density * (c_yz - vol * com_y * com_z)

    # Inertia tensor I = tr(C_com) * I_3 - C_com
    res.volume = vol
    res.mass = density * vol
    res.center_of_mass = Vec3(Float32(com_x), Float32(com_y), Float32(com_z))
    res.tensor_xx = k_yy + k_zz
    res.tensor_yy = k_xx + k_zz
    res.tensor_zz = k_xx + k_yy
    res.tensor_xy = -k_xy
    res.tensor_xz = -k_xz
    res.tensor_yz = -k_yz

    var eig = jacobi_eig3x3(
        res.tensor_xx, res.tensor_yy, res.tensor_zz,
        res.tensor_xy, res.tensor_xz, res.tensor_yz,
    )
    res.principal_moments = eig[0]
    res.principal_axes = eig[1]
    res.valid = res.mass > 0.0
    return res^


def compute_brep_inertia(solid: BRepSolid, density: Float64 = 1000.0) -> PolyInertiaResult:
    """Computes exact Blow & Binstock inertia for a `BRepSolid`."""
    var mesh = brep_to_mesh(solid)
    return compute_mesh_inertia(mesh, density)
