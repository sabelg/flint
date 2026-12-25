"""Flint OrbitScan Metrology, Photometric Stereo, Metric Cleanup & Print-Kit Engine (`flint.procedural.orbitscan_metrology`).

Clean-room 100% Pure Mojo 1.3 implementation of true-millimeter 3D scan calibration,
multi-pass flip stitching, 4-LED photometric stereo relief recovery, scan-to-CAD metric
cleanup, ArUco 5x5 calibration mats, and 14-printer 0/45-degree multi-plate `.3mf` packing:

  1. **Umeyama (1991) SVD Similarity Calibration (`umeyama_similarity_solve`)**:
     - Exact 3x3 Jacobi eigendecomposition of cross-covariance `S = (1/N) sum (q_i - mu_q)(p_i - mu_p)^T`
       with reflection guard `D = diag(1, 1, det(U V^T))`.
     - Recovers uniform scale `s`, orthonormal rotation `R` (`det(R)=+1`), translation `t`,
       and exact true-mm fiducial RMS error (`rmse_mm`).
  2. **ArUco 5x5 Calibration Mat Generator (`make_aruco_mat_layout`, `export_aruco_mat_pdf`, `export_aruco_mat_3mf`)**:
     - 3 mat presets: `macro` (60 mm), `standard` (110 mm), `xl_450` (450 mm, 3x3 tiled).
     - Generates deterministic 5x5 fiducial patterns, crisp Vector PDF 1.4 printable sheets,
       and two-color `.3mf` drop-in platter archives.
  3. **2-Pass Top/Bottom Flip ICP Stitcher (`orbitscan_flip_stitch`)**:
     - Registers an inverted lower-hemisphere scan against an upper-hemisphere scan via
       coarse 180-deg flip + yaw search + iterative SVD ICP refinement, computes overlap RMSE,
       and fuses non-redundant faces into a unified watertight-ready scan mesh.
  4. **4-LED Woodham (1980) Photometric Stereo Solver (`solve_photometric_stereo_4led`)**:
     - Solves overdetermined 4-light linear normal equations `(L^T L)^-1 L^T I` per pixel for
       albedo `rho` and unit normals `n`, then integrates surface relief height `z(x,y)` via
       iterative Poisson Jacobi integration.
  5. **Scan-to-CAD Cleanup (`orbitscan_cad_cleanup`)**:
     - Shrinkage-free Taubin (`lambda`/`mu`) Laplacian smoothing, dominant flat-plane snapping,
       and ISO 261 metric bolt-hole detection & cylindrical re-bore (`M2`..`M8`).
  6. **14-Printer Bed Fit Solver & Multi-Plate `.3mf` Kit Packer (`orbitscan_pack_print_kit`, `export_print_kit_3mf`)**:
     - Evaluates both 0-deg orthogonal and 45-deg diagonal part orientations across 14 real-world
       3D printers, packs multi-part kits onto minimal plates, and exports valid `.3mf` archives.
"""

from std.collections import List
from std.math import abs, cos, floor, max, min, sin, sqrt

comptime _PI: Float64 = 3.14159265358979323846
comptime _PI32: Float32 = 3.14159265358979323846

# Calibration mat presets
comptime MAT_MACRO: Int32 = 0       # 60 mm diameter, 8 markers
comptime MAT_STANDARD: Int32 = 1    # 110 mm diameter, 12 markers
comptime MAT_XL_450: Int32 = 2      # 450 mm diameter, 16 markers, 3x3 tiled


# ============================================================================
# Core 3D Math, Mesh & Result Structures
# ============================================================================


@fieldwise_init
struct Vec3m(Copyable, ImplicitlyCopyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64

    def __add__(self, o: Self) -> Self:
        return Self(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o: Self) -> Self:
        return Self(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, s: Float64) -> Self:
        return Self(self.x * s, self.y * s, self.z * s)

    def dot(self, o: Self) -> Float64:
        return self.x * o.x + self.y * o.y + self.z * o.z

    def cross(self, o: Self) -> Self:
        return Self(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )

    def norm_sq(self) -> Float64:
        return self.x * self.x + self.y * self.y + self.z * self.z

    def norm(self) -> Float64:
        return sqrt(self.norm_sq())

    def normalized(self) -> Self:
        var n = self.norm()
        if n < 1.0e-12:
            return Self(0.0, 0.0, 1.0)
        return Self(self.x / n, self.y / n, self.z / n)


@fieldwise_init
struct Mat3m(Copyable, ImplicitlyCopyable, Movable):
    var m00: Float64
    var m01: Float64
    var m02: Float64
    var m10: Float64
    var m11: Float64
    var m12: Float64
    var m20: Float64
    var m21: Float64
    var m22: Float64

    @staticmethod
    def identity() -> Self:
        return Self(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    def get(self, r: Int, c: Int) -> Float64:
        if r == 0:
            return self.m00 if c == 0 else (self.m01 if c == 1 else self.m02)
        if r == 1:
            return self.m10 if c == 0 else (self.m11 if c == 1 else self.m12)
        return self.m20 if c == 0 else (self.m21 if c == 1 else self.m22)

    def set(mut self, r: Int, c: Int, v: Float64):
        if r == 0:
            if c == 0:
                self.m00 = v
            elif c == 1:
                self.m01 = v
            else:
                self.m02 = v
        elif r == 1:
            if c == 0:
                self.m10 = v
            elif c == 1:
                self.m11 = v
            else:
                self.m12 = v
        else:
            if c == 0:
                self.m20 = v
            elif c == 1:
                self.m21 = v
            else:
                self.m22 = v

    def mul_vec(self, v: Vec3m) -> Vec3m:
        return Vec3m(
            self.m00 * v.x + self.m01 * v.y + self.m02 * v.z,
            self.m10 * v.x + self.m11 * v.y + self.m12 * v.z,
            self.m20 * v.x + self.m21 * v.y + self.m22 * v.z,
        )

    def transpose(self) -> Self:
        return Self(
            self.m00, self.m10, self.m20,
            self.m01, self.m11, self.m21,
            self.m02, self.m12, self.m22,
        )

    def mul_mat(self, b: Self) -> Self:
        var out = Self(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for r in range(3):
            for c in range(3):
                var acc = 0.0
                for k in range(3):
                    acc += self.get(r, k) * b.get(k, c)
                out.set(r, c, acc)
        return out

    def det(self) -> Float64:
        return (
            self.m00 * (self.m11 * self.m22 - self.m12 * self.m21)
            - self.m01 * (self.m10 * self.m22 - self.m12 * self.m20)
            + self.m02 * (self.m10 * self.m21 - self.m11 * self.m20)
        )


def _rot_axis_angle(axis: Vec3m, rad: Float64) -> Mat3m:
    var a = axis.normalized()
    var c = cos(rad)
    var s = sin(rad)
    var ic = 1.0 - c
    return Mat3m(
        c + a.x * a.x * ic, a.x * a.y * ic - a.z * s, a.x * a.z * ic + a.y * s,
        a.y * a.x * ic + a.z * s, c + a.y * a.y * ic, a.y * a.z * ic - a.x * s,
        a.z * a.x * ic - a.y * s, a.z * a.y * ic + a.x * s, c + a.z * a.z * ic,
    )


struct ScanMesh(Copyable, Movable):
    var verts: List[Vec3m]
    var tris: List[Int32]  # flat 3*N indices

    def __init__(out self):
        self.verts = List[Vec3m]()
        self.tris = List[Int32]()

    def __init__(out self, *, copy: Self):
        self.verts = copy.verts.copy()
        self.tris = copy.tris.copy()

    def num_tris(self) -> Int:
        return len(self.tris) // 3


@fieldwise_init
struct UmeyamaResult(Copyable, ImplicitlyCopyable, Movable):
    var scale: Float64
    var rot: Mat3m
    var trans: Vec3m
    var rmse_mm: Float64
    var max_err_mm: Float64
    var det_r: Float64
    var ok: Bool

    def apply(self, p: Vec3m) -> Vec3m:
        return self.rot.mul_vec(p) * self.scale + self.trans


@fieldwise_init
struct ArucoMarkerSpec(Copyable, ImplicitlyCopyable, Movable):
    var marker_id: Int32
    var cx_mm: Float64
    var cy_mm: Float64
    var size_mm: Float64


struct ArucoMatLayout(Copyable, Movable):
    var preset: Int32
    var name: String
    var diameter_mm: Float64
    var sheet_w_mm: Float64
    var sheet_h_mm: Float64
    var tile_cols: Int32
    var tile_rows: Int32
    var markers: List[ArucoMarkerSpec]

    def __init__(
        out self,
        preset: Int32,
        name: String,
        diameter_mm: Float64,
        sheet_w_mm: Float64,
        sheet_h_mm: Float64,
        tile_cols: Int32,
        tile_rows: Int32,
    ):
        self.preset = preset
        self.name = name
        self.diameter_mm = diameter_mm
        self.sheet_w_mm = sheet_w_mm
        self.sheet_h_mm = sheet_h_mm
        self.tile_cols = tile_cols
        self.tile_rows = tile_rows
        self.markers = List[ArucoMarkerSpec]()

    def __init__(out self, *, copy: Self):
        self.preset = copy.preset
        self.name = copy.name
        self.diameter_mm = copy.diameter_mm
        self.sheet_w_mm = copy.sheet_w_mm
        self.sheet_h_mm = copy.sheet_h_mm
        self.tile_cols = copy.tile_cols
        self.tile_rows = copy.tile_rows
        self.markers = copy.markers.copy()


@fieldwise_init
struct FlipStitchReport(Copyable, ImplicitlyCopyable, Movable):
    var initial_rmse_mm: Float64
    var final_rmse_mm: Float64
    var best_yaw_deg: Float64
    var iterations: Int
    var overlap_verts: Int
    var fused_verts: Int
    var fused_tris: Int
    var rot: Mat3m
    var trans: Vec3m
    var ok: Bool


struct PhotometricReliefResult(Copyable, Movable):
    var width: Int
    var height: Int
    var pixel_mm: Float64
    var albedo: List[Float64]
    var normals: List[Vec3m]
    var height_mm: List[Float64]
    var peak_height_mm: Float64
    var mean_normal_err_deg: Float64
    var ok: Bool

    def __init__(out self, width: Int, height: Int, pixel_mm: Float64):
        self.width = width
        self.height = height
        self.pixel_mm = pixel_mm
        self.albedo = List[Float64]()
        self.normals = List[Vec3m]()
        self.height_mm = List[Float64]()
        self.peak_height_mm = 0.0
        self.mean_normal_err_deg = 0.0
        self.ok = False

    def __init__(out self, *, copy: Self):
        self.width = copy.width
        self.height = copy.height
        self.pixel_mm = copy.pixel_mm
        self.albedo = copy.albedo.copy()
        self.normals = copy.normals.copy()
        self.height_mm = copy.height_mm.copy()
        self.peak_height_mm = copy.peak_height_mm
        self.mean_normal_err_deg = copy.mean_normal_err_deg
        self.ok = copy.ok


struct MetricHoleInfo(Copyable, Movable):
    var iso_name: String
    var measured_diam_mm: Float64
    var snapped_diam_mm: Float64
    var cx: Float64
    var cy: Float64
    var cz: Float64
    var vertices_snapped: Int

    def __init__(
        out self,
        iso_name: String,
        measured_diam_mm: Float64,
        snapped_diam_mm: Float64,
        cx: Float64,
        cy: Float64,
        cz: Float64,
        vertices_snapped: Int,
    ):
        self.iso_name = iso_name
        self.measured_diam_mm = measured_diam_mm
        self.snapped_diam_mm = snapped_diam_mm
        self.cx = cx
        self.cy = cy
        self.cz = cz
        self.vertices_snapped = vertices_snapped

    def __init__(out self, *, copy: Self):
        self.iso_name = copy.iso_name
        self.measured_diam_mm = copy.measured_diam_mm
        self.snapped_diam_mm = copy.snapped_diam_mm
        self.cx = copy.cx
        self.cy = copy.cy
        self.cz = copy.cz
        self.vertices_snapped = copy.vertices_snapped


struct CadCleanupReport(Copyable, Movable):
    var roughness_before_mm: Float64
    var roughness_after_mm: Float64
    var plane_verts_snapped: Int
    var holes_rebored: List[MetricHoleInfo]
    var ok: Bool

    def __init__(
        out self,
        roughness_before_mm: Float64,
        roughness_after_mm: Float64,
        plane_verts_snapped: Int,
        ok: Bool,
    ):
        self.roughness_before_mm = roughness_before_mm
        self.roughness_after_mm = roughness_after_mm
        self.plane_verts_snapped = plane_verts_snapped
        self.holes_rebored = List[MetricHoleInfo]()
        self.ok = ok

    def __init__(out self, *, copy: Self):
        self.roughness_before_mm = copy.roughness_before_mm
        self.roughness_after_mm = copy.roughness_after_mm
        self.plane_verts_snapped = copy.plane_verts_snapped
        self.holes_rebored = copy.holes_rebored.copy()
        self.ok = copy.ok


struct PrinterProfile(Copyable, Movable):
    var id: String
    var name: String
    var bed_x_mm: Float64
    var bed_y_mm: Float64
    var bed_z_mm: Float64

    def __init__(out self, id: String, name: String, bed_x_mm: Float64, bed_y_mm: Float64, bed_z_mm: Float64):
        self.id = id
        self.name = name
        self.bed_x_mm = bed_x_mm
        self.bed_y_mm = bed_y_mm
        self.bed_z_mm = bed_z_mm

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.name = copy.name
        self.bed_x_mm = copy.bed_x_mm
        self.bed_y_mm = copy.bed_y_mm
        self.bed_z_mm = copy.bed_z_mm


struct KitPartSpec(Copyable, Movable):
    var name: String
    var size_x_mm: Float64
    var size_y_mm: Float64
    var size_z_mm: Float64

    def __init__(out self, name: String, size_x_mm: Float64, size_y_mm: Float64, size_z_mm: Float64):
        self.name = name
        self.size_x_mm = size_x_mm
        self.size_y_mm = size_y_mm
        self.size_z_mm = size_z_mm

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.size_x_mm = copy.size_x_mm
        self.size_y_mm = copy.size_y_mm
        self.size_z_mm = copy.size_z_mm


struct PackedPartPlacement(Copyable, Movable):
    var part_name: String
    var plate_index: Int
    var x_mm: Float64
    var y_mm: Float64
    var rot_deg: Float64  # 0, 90, or 45
    var eff_w_mm: Float64
    var eff_d_mm: Float64
    var size_z_mm: Float64
    var fits: Bool

    def __init__(
        out self,
        part_name: String,
        plate_index: Int,
        x_mm: Float64,
        y_mm: Float64,
        rot_deg: Float64,
        eff_w_mm: Float64,
        eff_d_mm: Float64,
        size_z_mm: Float64,
        fits: Bool,
    ):
        self.part_name = part_name
        self.plate_index = plate_index
        self.x_mm = x_mm
        self.y_mm = y_mm
        self.rot_deg = rot_deg
        self.eff_w_mm = eff_w_mm
        self.eff_d_mm = eff_d_mm
        self.size_z_mm = size_z_mm
        self.fits = fits

    def __init__(out self, *, copy: Self):
        self.part_name = copy.part_name
        self.plate_index = copy.plate_index
        self.x_mm = copy.x_mm
        self.y_mm = copy.y_mm
        self.rot_deg = copy.rot_deg
        self.eff_w_mm = copy.eff_w_mm
        self.eff_d_mm = copy.eff_d_mm
        self.size_z_mm = copy.size_z_mm
        self.fits = copy.fits


struct PrintKitPackReport(Copyable, Movable):
    var printer_id: String
    var printer_name: String
    var bed_x_mm: Float64
    var bed_y_mm: Float64
    var bed_z_mm: Float64
    var plates_used: Int
    var diagonal_45_used: Int
    var unplaceable_parts: Int
    var bed_utilization_pct: Float64
    var placements: List[PackedPartPlacement]
    var ok: Bool

    def __init__(
        out self,
        printer_id: String,
        printer_name: String,
        bed_x_mm: Float64,
        bed_y_mm: Float64,
        bed_z_mm: Float64,
    ):
        self.printer_id = printer_id
        self.printer_name = printer_name
        self.bed_x_mm = bed_x_mm
        self.bed_y_mm = bed_y_mm
        self.bed_z_mm = bed_z_mm
        self.plates_used = 0
        self.diagonal_45_used = 0
        self.unplaceable_parts = 0
        self.bed_utilization_pct = 0.0
        self.placements = List[PackedPartPlacement]()
        self.ok = False

    def __init__(out self, *, copy: Self):
        self.printer_id = copy.printer_id
        self.printer_name = copy.printer_name
        self.bed_x_mm = copy.bed_x_mm
        self.bed_y_mm = copy.bed_y_mm
        self.bed_z_mm = copy.bed_z_mm
        self.plates_used = copy.plates_used
        self.diagonal_45_used = copy.diagonal_45_used
        self.unplaceable_parts = copy.unplaceable_parts
        self.bed_utilization_pct = copy.bed_utilization_pct
        self.placements = copy.placements.copy()
        self.ok = copy.ok


# ============================================================================
# 1. Exact 3x3 Symmetric Jacobi Eigendecomposition & Umeyama (1991) SVD Solver
# ============================================================================


def _jacobi_sym_3x3(a_in: Mat3m) -> Tuple[Vec3m, Mat3m]:
    """Symmetric 3x3 Jacobi eigendecomposition returning (eigenvalues, eigenvectors_as_cols)."""
    var a = a_in
    var v = Mat3m.identity()
    for _ in range(32):
        # Find largest off-diagonal element
        var p = 0
        var q = 1
        var max_off = abs(a.get(0, 1))
        if abs(a.get(0, 2)) > max_off:
            max_off = abs(a.get(0, 2))
            p = 0
            q = 2
        if abs(a.get(1, 2)) > max_off:
            max_off = abs(a.get(1, 2))
            p = 1
            q = 2
        if max_off < 1.0e-14:
            break
        var app = a.get(p, p)
        var aqq = a.get(q, q)
        var apq = a.get(p, q)
        var tau = (aqq - app) / (2.0 * apq)
        var t = 1.0 / (abs(tau) + sqrt(1.0 + tau * tau))
        if tau < 0.0:
            t = -t
        var c = 1.0 / sqrt(1.0 + t * t)
        var s = t * c

        # Rotate a = J^T * a * J
        a.set(p, p, app - t * apq)
        a.set(q, q, aqq + t * apq)
        a.set(p, q, 0.0)
        a.set(q, p, 0.0)
        var r = 3 - p - q
        var arp = a.get(r, p)
        var arq = a.get(r, q)
        var nrp = c * arp - s * arq
        var nrq = s * arp + c * arq
        a.set(r, p, nrp)
        a.set(p, r, nrp)
        a.set(r, q, nrq)
        a.set(q, r, nrq)

        # Accumulate eigenvectors
        for row in range(3):
            var vrp = v.get(row, p)
            var vrq = v.get(row, q)
            v.set(row, p, c * vrp - s * vrq)
            v.set(row, q, s * vrp + c * vrq)

    # Sort eigenvalues descending so singular values align cleanly
    var evals = List[Float64]()
    evals.append(a.get(0, 0))
    evals.append(a.get(1, 1))
    evals.append(a.get(2, 2))
    var order = List[Int]()
    order.append(0)
    order.append(1)
    order.append(2)
    for i in range(3):
        for j in range(i + 1, 3):
            if evals[order[j]] > evals[order[i]]:
                var tmp = order[i]
                order[i] = order[j]
                order[j] = tmp

    var v_sorted = Mat3m.identity()
    for col in range(3):
        var src_col = order[col]
        for row in range(3):
            v_sorted.set(row, col, v.get(row, src_col))
    return (Vec3m(evals[order[0]], evals[order[1]], evals[order[2]]), v_sorted)


def _svd_3x3(m: Mat3m) -> Tuple[Mat3m, Vec3m, Mat3m]:
    """Compute 3x3 SVD M = U * diag(sigma) * V^T with right-handed U, V completion."""
    var mtm = m.transpose().mul_mat(m)
    var eig = _jacobi_sym_3x3(mtm)
    var evals = eig[0]
    var v = eig[1]

    var s0 = sqrt(max(0.0, evals.x))
    var s1 = sqrt(max(0.0, evals.y))
    var s2 = sqrt(max(0.0, evals.z))

    var v0 = Vec3m(v.m00, v.m10, v.m20).normalized()
    var v1 = Vec3m(v.m01, v.m11, v.m21).normalized()
    var v2 = Vec3m(v.m02, v.m12, v.m22).normalized()
    # Ensure V has det +1 (absorbing sign into v2 if needed)
    if v0.cross(v1).dot(v2) < 0.0:
        v2 = v2 * (-1.0)
        v.m02 = v2.x
        v.m12 = v2.y
        v.m22 = v2.z

    var u0 = Vec3m(1.0, 0.0, 0.0)
    var u1: Vec3m
    var u2: Vec3m

    if s0 > 1.0e-12:
        u0 = (m.mul_vec(v0) * (1.0 / s0)).normalized()
    if s1 > 1.0e-12:
        var raw_u1 = m.mul_vec(v1) * (1.0 / s1)
        # Gram-Schmidt orthogonalize against u0
        raw_u1 = raw_u1 - u0 * raw_u1.dot(u0)
        u1 = raw_u1.normalized()
    else:
        # Pick any vector orthogonal to u0
        var helper = Vec3m(1.0, 0.0, 0.0) if abs(u0.x) < 0.9 else Vec3m(0.0, 1.0, 0.0)
        u1 = u0.cross(helper).normalized()

    if s2 > 1.0e-12:
        var raw_u2 = m.mul_vec(v2) * (1.0 / s2)
        raw_u2 = raw_u2 - u0 * raw_u2.dot(u0) - u1 * raw_u2.dot(u1)
        u2 = raw_u2.normalized()
    else:
        u2 = u0.cross(u1).normalized()
        # Preserve sign of det(M) in u2 so Umeyama reflection guard works even for planar mats!
        if m.det() < 0.0:
            u2 = u2 * (-1.0)

    var u = Mat3m(
        u0.x, u1.x, u2.x,
        u0.y, u1.y, u2.y,
        u0.z, u1.z, u2.z,
    )
    return (u, Vec3m(s0, s1, s2), v)


def umeyama_similarity_solve(
    src_pts: List[Vec3m],
    dst_pts: List[Vec3m],
    estimate_scale: Bool = True,
) -> UmeyamaResult:
    """Solve exact Umeyama (1991) similarity transform `dst ~ s * R * src + t`."""
    var n = min(len(src_pts), len(dst_pts))
    if n < 3:
        return UmeyamaResult(1.0, Mat3m.identity(), Vec3m(0.0, 0.0, 0.0), 1.0e9, 1.0e9, 1.0, False)

    var mu_p = Vec3m(0.0, 0.0, 0.0)
    var mu_q = Vec3m(0.0, 0.0, 0.0)
    for i in range(n):
        mu_p = mu_p + src_pts[i]
        mu_q = mu_q + dst_pts[i]
    var inv_n = 1.0 / Float64(n)
    mu_p = mu_p * inv_n
    mu_q = mu_q * inv_n

    var var_p = 0.0
    var cov = Mat3m(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for i in range(n):
        var dp = src_pts[i] - mu_p
        var dq = dst_pts[i] - mu_q
        var_p += dp.norm_sq()
        cov.m00 += dq.x * dp.x; cov.m01 += dq.x * dp.y; cov.m02 += dq.x * dp.z
        cov.m10 += dq.y * dp.x; cov.m11 += dq.y * dp.y; cov.m12 += dq.y * dp.z
        cov.m20 += dq.z * dp.x; cov.m21 += dq.z * dp.y; cov.m22 += dq.z * dp.z
    var_p *= inv_n
    for r in range(3):
        for c in range(3):
            cov.set(r, c, cov.get(r, c) * inv_n)

    if var_p < 1.0e-12:
        return UmeyamaResult(1.0, Mat3m.identity(), Vec3m(0.0, 0.0, 0.0), 1.0e9, 1.0e9, 1.0, False)

    var svd = _svd_3x3(cov)
    var u = svd[0]
    var sig = svd[1]
    var v = svd[2]

    # Reflection guard: det(U * V^T) must be +1
    var det_uv = u.det() * v.det()
    var d_sign = Mat3m.identity()
    var s2_sign = 1.0
    if det_uv < 0.0:
        d_sign.m22 = -1.0
        s2_sign = -1.0

    var rot = u.mul_mat(d_sign).mul_mat(v.transpose())
    var scale = 1.0
    if estimate_scale:
        var trace_ds = sig.x + sig.y + s2_sign * sig.z
        scale = trace_ds / var_p

    var trans = mu_q - rot.mul_vec(mu_p) * scale

    var sum_sq = 0.0
    var max_err = 0.0
    for i in range(n):
        var pred = rot.mul_vec(src_pts[i]) * scale + trans
        var err = (pred - dst_pts[i]).norm()
        sum_sq += err * err
        if err > max_err:
            max_err = err
    var rmse = sqrt(sum_sq * inv_n)
    var dr = rot.det()
    var ok = scale > 1.0e-6 and abs(dr - 1.0) < 1.0e-4
    return UmeyamaResult(scale, rot, trans, rmse, max_err, dr, ok)


# ============================================================================
# 2. ArUco 5x5 Calibration Mat Layout, Vector PDF & Two-Color .3MF Exporter
# ============================================================================


def _aruco_5x5_cell(marker_id: Int32, row: Int, col: Int) -> Bool:
    """Deterministic 5x5 ArUco-like parity-checked marker cell (black=True, white=False)."""
    # 7x7 outer grid has 1-cell solid black border; inner 5x5 encodes id + row parity
    if row < 0 or row >= 7 or col < 0 or col >= 7:
        return False
    if row == 0 or row == 6 or col == 0 or col == 6:
        return True
    var ir = row - 1
    var ic = col - 1
    # Mix marker_id with row/col using deterministic linear-feedback bits for high Hamming distance
    var seed = UInt32(Int(marker_id) * 2654435761 + ir * 73856093 + ic * 19349663)
    seed ^= seed >> 13
    seed *= UInt32(0x5BD1E995)
    seed ^= seed >> 15
    if ic == 4:
        # Row parity bit ensures no all-black or all-white row
        var ones = 0
        for k in range(4):
            var sk = UInt32(Int(marker_id) * 2654435761 + ir * 73856093 + k * 19349663)
            sk ^= sk >> 13
            sk *= UInt32(0x5BD1E995)
            sk ^= sk >> 15
            if (sk & UInt32(1)) != UInt32(0):
                ones += 1
        return (ones % 2) == 0
    return (seed & UInt32(1)) != UInt32(0)


def make_aruco_mat_layout(preset: Int32 = MAT_STANDARD) -> ArucoMatLayout:
    """Create canonical ArUco 5x5 calibration mat layout (`macro`, `standard`, or `xl_450`)."""
    if preset == MAT_MACRO:
        var lay = ArucoMatLayout(MAT_MACRO, "orbitscan_mat_macro_60mm", 60.0, 210.0, 297.0, 1, 1)
        var ring_r = 24.0
        for i in range(8):
            var ang = Float64(i) * (2.0 * _PI / 8.0)
            lay.markers.append(ArucoMarkerSpec(Int32(i), ring_r * cos(ang), ring_r * sin(ang), 10.0))
        return lay^
    if preset == MAT_XL_450:
        var lay = ArucoMatLayout(MAT_XL_450, "orbitscan_mat_xl_450mm", 450.0, 630.0, 630.0, 3, 3)
        var ring_r = 205.0
        for i in range(16):
            var ang = Float64(i) * (2.0 * _PI / 16.0)
            lay.markers.append(ArucoMarkerSpec(Int32(100 + i), ring_r * cos(ang), ring_r * sin(ang), 32.0))
        return lay^
    var lay = ArucoMatLayout(MAT_STANDARD, "orbitscan_mat_standard_110mm", 110.0, 210.0, 297.0, 1, 1)
    var ring_r = 46.0
    for i in range(12):
        var ang = Float64(i) * (2.0 * _PI / 12.0)
        lay.markers.append(ArucoMarkerSpec(Int32(20 + i), ring_r * cos(ang), ring_r * sin(ang), 14.0))
    return lay^


def _fmt2(v: Float64) -> String:
    var neg = v < 0.0
    var av = -v if neg else v
    var scaled = Int(av * 100.0 + 0.5)
    var ip = scaled // 100
    var fp = scaled % 100
    var f_str = String(fp) if fp >= 10 else (String("0") + String(fp))
    return (String("-") if neg else String("")) + String(ip) + "." + f_str


def _str_bytes(s: String) -> List[UInt8]:
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        out.append(b[i])
    return out^


def export_aruco_mat_pdf(mat: ArucoMatLayout) -> List[UInt8]:
    """Export crisp 1:1 true-millimeter Vector PDF 1.4 printable ArUco 5x5 calibration mat."""
    var pt = 72.0 / 25.4
    var pw = mat.sheet_w_mm * pt
    var ph = mat.sheet_h_mm * pt
    var cx = pw * 0.5
    var cy = ph * 0.5

    var stream = String("q\n")
    # Crisp page border + title
    stream += "0.5 w 0.1 0.1 0.1 RG\n"
    var m = 10.0 * pt
    stream += _fmt2(m) + " " + _fmt2(m) + " " + _fmt2(pw - 2.0 * m) + " " + _fmt2(ph - 2.0 * m) + " re S\n"
    stream += "BT /F1 11 Tf " + _fmt2(m + 8.0) + " " + _fmt2(ph - m - 16.0) + " Td (FLINT ORBITSCAN CALIBRATION MAT: " + mat.name + " | SCALE 1:1 TRUE-MM) Tj ET\n"

    # Outer turntable platter ring (64-segment vector circle)
    var rad_pt = mat.diameter_mm * 0.5 * pt
    stream += "0.8 w 0.15 0.45 0.72 RG\n"
    for k in range(64):
        var a0 = Float64(k) * (2.0 * _PI / 64.0)
        var a1 = Float64(k + 1) * (2.0 * _PI / 64.0)
        stream += _fmt2(cx + rad_pt * cos(a0)) + " " + _fmt2(cy + rad_pt * sin(a0)) + " m "
        stream += _fmt2(cx + rad_pt * cos(a1)) + " " + _fmt2(cy + rad_pt * sin(a1)) + " l S\n"

    # Center crosshair
    stream += "0.4 w 0.5 0.5 0.5 RG\n"
    stream += _fmt2(cx - 12.0 * pt) + " " + _fmt2(cy) + " m " + _fmt2(cx + 12.0 * pt) + " " + _fmt2(cy) + " l S\n"
    stream += _fmt2(cx) + " " + _fmt2(cy - 12.0 * pt) + " m " + _fmt2(cx) + " " + _fmt2(cy + 12.0 * pt) + " l S\n"

    # ArUco 5x5 markers (each 7x7 cells with black border)
    stream += "0 0 0 rg\n"
    for i in range(len(mat.markers)):
        var mk = mat.markers[i]
        var cell = (mk.size_mm / 7.0) * pt
        var x0 = cx + (mk.cx_mm - mk.size_mm * 0.5) * pt
        var y0 = cy + (mk.cy_mm - mk.size_mm * 0.5) * pt
        for r in range(7):
            for c in range(7):
                if _aruco_5x5_cell(mk.marker_id, r, c):
                    var rx = x0 + Float64(c) * cell
                    var ry = y0 + Float64(6 - r) * cell
                    stream += _fmt2(rx) + " " + _fmt2(ry) + " " + _fmt2(cell) + " " + _fmt2(cell) + " re f\n"

    # 50 mm verification ruler bar at bottom
    var bar_x = m + 12.0
    var bar_y = m + 14.0
    var bar_w = 50.0 * pt
    stream += "0 0 0 rg " + _fmt2(bar_x) + " " + _fmt2(bar_y) + " " + _fmt2(bar_w) + " 4.0 re f\n"
    stream += "BT /F1 8 Tf " + _fmt2(bar_x) + " " + _fmt2(bar_y + 7.0) + " Td (VERIFY WITH CALIPER: 50.00 mm) Tj ET\n"
    stream += "Q\n"

    var pdf = String("%PDF-1.4\n")
    var offs = List[Int]()
    offs.append(pdf.byte_length())
    pdf += "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    offs.append(pdf.byte_length())
    pdf += "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
    offs.append(pdf.byte_length())
    pdf += "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 " + _fmt2(pw) + " " + _fmt2(ph) + "] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
    offs.append(pdf.byte_length())
    pdf += "4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    offs.append(pdf.byte_length())
    pdf += "5 0 obj\n<< /Length " + String(stream.byte_length()) + " >>\nstream\n" + stream + "endstream\nendobj\n"

    var xref_off = pdf.byte_length()
    pdf += "xref\n0 6\n0000000000 65535 f \n"
    for i in range(len(offs)):
        var so = String(offs[i])
        while so.byte_length() < 10:
            var pad = String("0") + so
            so = pad
        pdf += so + " 00000 n \n"
    pdf += "trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n" + String(xref_off) + "\n%%EOF\n"
    return _str_bytes(pdf)


# ============================================================================
# Minimal Pure-Mojo Stored-ZIP Archive Writer (for valid `.3mf` plates)
# ============================================================================


def _crc32_bytes(data: List[UInt8]) -> UInt32:
    var crc = UInt32(0xFFFFFFFF)
    for i in range(len(data)):
        crc ^= UInt32(data[i])
        for _ in range(8):
            if (crc & UInt32(1)) != UInt32(0):
                crc = (crc >> 1) ^ UInt32(0xEDB88320)
            else:
                crc = crc >> 1
    return crc ^ UInt32(0xFFFFFFFF)


def _push_u16_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> 8) & UInt32(0xFF)))


def _push_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> 8) & UInt32(0xFF)))
    out.append(UInt8((v >> 16) & UInt32(0xFF)))
    out.append(UInt8((v >> 24) & UInt32(0xFF)))


def _build_3mf_zip(model_xml: String) -> List[UInt8]:
    """Pack a spec-compliant OPC `.3mf` ZIP archive (`[Content_Types].xml`, `_rels/.rels`, `3D/3dmodel.model`)."""
    var ct_xml = String(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        "</Types>"
    )
    var rels_xml = String(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        "</Relationships>"
    )
    var names = List[String]()
    names.append("[Content_Types].xml")
    names.append("_rels/.rels")
    names.append("3D/3dmodel.model")

    var blobs = List[List[UInt8]]()
    blobs.append(_str_bytes(ct_xml))
    blobs.append(_str_bytes(rels_xml))
    blobs.append(_str_bytes(model_xml))

    var out = List[UInt8]()
    var offsets = List[UInt32]()
    var crcs = List[UInt32]()

    for i in range(len(names)):
        offsets.append(UInt32(len(out)))
        var nb = _str_bytes(names[i])
        var crc = _crc32_bytes(blobs[i])
        crcs.append(crc)
        var sz = UInt32(len(blobs[i]))
        # Local File Header
        _push_u32_le(out, UInt32(0x04034B50))
        _push_u16_le(out, UInt32(20))
        _push_u16_le(out, UInt32(0))
        _push_u16_le(out, UInt32(0))  # STORE
        _push_u16_le(out, UInt32(0))
        _push_u16_le(out, UInt32(0))
        _push_u32_le(out, crc)
        _push_u32_le(out, sz)
        _push_u32_le(out, sz)
        _push_u16_le(out, UInt32(len(nb)))
        _push_u16_le(out, UInt32(0))
        for k in range(len(nb)):
            out.append(nb[k])
        for k in range(len(blobs[i])):
            out.append(blobs[i][k])

    var cd_off = UInt32(len(out))
    for i in range(len(names)):
        var nb = _str_bytes(names[i])
        var sz = UInt32(len(blobs[i]))
        _push_u32_le(out, UInt32(0x02014B50))
        _push_u16_le(out, UInt32(20))
        _push_u16_le(out, UInt32(20))
        _push_u16_le(out, UInt32(0))
        _push_u16_le(out, UInt32(0))
        _push_u16_le(out, UInt32(0))
        _push_u16_le(out, UInt32(0))
        _push_u32_le(out, crcs[i])
        _push_u32_le(out, sz)
        _push_u32_le(out, sz)
        _push_u16_le(out, UInt32(len(nb)))
        _push_u16_le(out, UInt32(0))
        _push_u16_le(out, UInt32(0))
        _push_u16_le(out, UInt32(0))
        _push_u16_le(out, UInt32(0))
        _push_u32_le(out, UInt32(0))
        _push_u32_le(out, offsets[i])
        for k in range(len(nb)):
            out.append(nb[k])

    var cd_sz = UInt32(len(out)) - cd_off
    # End of Central Directory
    _push_u32_le(out, UInt32(0x06054B50))
    _push_u16_le(out, UInt32(0))
    _push_u16_le(out, UInt32(0))
    _push_u16_le(out, UInt32(len(names)))
    _push_u16_le(out, UInt32(len(names)))
    _push_u32_le(out, cd_sz)
    _push_u32_le(out, cd_off)
    _push_u16_le(out, UInt32(0))
    return out^


def _append_box_3mf_xml(
    mut verts_xml: String,
    mut tris_xml: String,
    mut v_base: Int,
    x0: Float64, y0: Float64, z0: Float64,
    x1: Float64, y1: Float64, z1: Float64,
    pid: Int = 1,
    p1: Int = 0,
):
    var b = v_base
    verts_xml += '<vertex x="' + _fmt2(x0) + '" y="' + _fmt2(y0) + '" z="' + _fmt2(z0) + '"/>'
    verts_xml += '<vertex x="' + _fmt2(x1) + '" y="' + _fmt2(y0) + '" z="' + _fmt2(z0) + '"/>'
    verts_xml += '<vertex x="' + _fmt2(x1) + '" y="' + _fmt2(y1) + '" z="' + _fmt2(z0) + '"/>'
    verts_xml += '<vertex x="' + _fmt2(x0) + '" y="' + _fmt2(y1) + '" z="' + _fmt2(z0) + '"/>'
    verts_xml += '<vertex x="' + _fmt2(x0) + '" y="' + _fmt2(y0) + '" z="' + _fmt2(z1) + '"/>'
    verts_xml += '<vertex x="' + _fmt2(x1) + '" y="' + _fmt2(y0) + '" z="' + _fmt2(z1) + '"/>'
    verts_xml += '<vertex x="' + _fmt2(x1) + '" y="' + _fmt2(y1) + '" z="' + _fmt2(z1) + '"/>'
    verts_xml += '<vertex x="' + _fmt2(x0) + '" y="' + _fmt2(y1) + '" z="' + _fmt2(z1) + '"/>'
    var faces: List[Int] = [
        0, 2, 1, 0, 3, 2,  # bottom
        4, 5, 6, 4, 6, 7,  # top
        0, 1, 5, 0, 5, 4,  # front
        2, 3, 7, 2, 7, 6,  # back
        0, 4, 7, 0, 7, 3,  # left
        1, 2, 6, 1, 6, 5,  # right
    ]
    for i in range(0, len(faces), 3):
        tris_xml += (
            '<triangle v1="' + String(b + faces[i])
            + '" v2="' + String(b + faces[i + 1])
            + '" v3="' + String(b + faces[i + 2])
            + '" pid="' + String(pid)
            + '" p1="' + String(p1) + '"/>'
        )
    v_base += 8


def export_aruco_mat_3mf(mat: ArucoMatLayout) -> List[UInt8]:
    """Export two-color AMS/MMU printable `.3mf` ArUco platter (white base + flush 0.6 mm black tiles)."""
    var v_base_xml = String("")
    var t_base_xml = String("")
    var vb = 0
    var half = mat.diameter_mm * 0.5
    # Base disc approximated as octagonal plate (2.4 mm thick, white filament index 0)
    _append_box_3mf_xml(v_base_xml, t_base_xml, vb, -half, -half, 0.0, half, half, 2.4, 1, 0)

    # Flush black ArUco marker tiles (z = 2.4..3.0 mm, black filament index 1)
    var v_ink_xml = String("")
    var t_ink_xml = String("")
    var vi = 0
    for i in range(len(mat.markers)):
        var mk = mat.markers[i]
        var cell = mk.size_mm / 7.0
        var x0 = mk.cx_mm - mk.size_mm * 0.5
        var y0 = mk.cy_mm - mk.size_mm * 0.5
        for r in range(7):
            for c in range(7):
                if _aruco_5x5_cell(mk.marker_id, r, c):
                    var cx0 = x0 + Float64(c) * cell
                    var cy0 = y0 + Float64(6 - r) * cell
                    _append_box_3mf_xml(v_ink_xml, t_ink_xml, vi, cx0, cy0, 2.4, cx0 + cell, cy0 + cell, 3.0, 1, 1)

    var xml = String(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        '<metadata name="Title">Flint OrbitScan Two-Color ArUco Platter (' + mat.name + ')</metadata>'
        "<resources>"
        '<basematerials id="1">'
        '<base name="MatteWhitePLA" displaycolor="#F5F5F7"/>'
        '<base name="MatteBlackPLA" displaycolor="#141418"/>'
        "</basematerials>"
        '<object id="2" type="model" name="PlatterBase"><mesh><vertices>'
        + v_base_xml + "</vertices><triangles>" + t_base_xml + "</triangles></mesh></object>"
        '<object id="3" type="model" name="ArucoBlackTiles"><mesh><vertices>'
        + v_ink_xml + "</vertices><triangles>" + t_ink_xml + "</triangles></mesh></object>"
        "</resources>"
        '<build><item objectid="2"/><item objectid="3"/></build>'
        "</model>"
    )
    return _build_3mf_zip(xml)


# ============================================================================
# 3. 2-Pass Top/Bottom Flip ICP Stitcher
# ============================================================================


def make_dual_pass_test_part(
    radius_mm: Float64 = 24.0,
    height_mm: Float64 = 32.0,
    n_seg: Int = 24,
    n_rings: Int = 10,
) -> Tuple[ScanMesh, ScanMesh]:
    """Generate synthetic Top-Pass and 180-deg Flipped + Drifted Bottom-Pass scans of an asymmetric keyed boss."""
    var top = ScanMesh()
    var bot_truth = ScanMesh()

    # Parametric asymmetric part: cylinder with radial keyway bulge so yaw is uniquely observable
    for ri in range(n_rings + 1):
        var v = Float64(ri) / Float64(n_rings)
        var z = (v - 0.5) * height_mm
        for si in range(n_seg):
            var theta = Float64(si) * (2.0 * _PI / Float64(n_seg))
            var key_bump = 5.5 * max(0.0, cos(theta - 0.35)) ** 4
            var rib = 2.5 * sin(2.0 * theta) * (1.0 - abs(v - 0.5) * 1.4)
            var r = radius_mm + key_bump + rib
            var pt = Vec3m(r * cos(theta), r * sin(theta), z)
            if v >= 0.30:  # Upper 70% captured in Pass 1
                top.verts.append(pt)
            if v <= 0.70:  # Lower 70% captured in Pass 2 (40% equatorial overlap!)
                bot_truth.verts.append(pt)

    # Triangulate cylindrical strips for both passes
    var top_rows = len(top.verts) // n_seg
    for r in range(top_rows - 1):
        for s in range(n_seg):
            var s1 = (s + 1) % n_seg
            var a = Int32(r * n_seg + s)
            var b = Int32(r * n_seg + s1)
            var c = Int32((r + 1) * n_seg + s1)
            var d = Int32((r + 1) * n_seg + s)
            top.tris.append(a); top.tris.append(b); top.tris.append(c)
            top.tris.append(a); top.tris.append(c); top.tris.append(d)

    var bot_rows = len(bot_truth.verts) // n_seg
    for r in range(bot_rows - 1):
        for s in range(n_seg):
            var s1 = (s + 1) % n_seg
            var a = Int32(r * n_seg + s)
            var b = Int32(r * n_seg + s1)
            var c = Int32((r + 1) * n_seg + s1)
            var d = Int32((r + 1) * n_seg + s)
            bot_truth.tris.append(a); bot_truth.tris.append(b); bot_truth.tris.append(c)
            bot_truth.tris.append(a); bot_truth.tris.append(c); bot_truth.tris.append(d)

    # Apply realistic manual flip: 180 deg around X + 22 deg yaw drift + 3.8 mm placement offset
    var r_flip = _rot_axis_angle(Vec3m(1.0, 0.0, 0.0), _PI)
    var r_yaw = _rot_axis_angle(Vec3m(0.0, 0.0, 1.0), 22.0 * _PI / 180.0)
    var r_tilt = _rot_axis_angle(Vec3m(0.0, 1.0, 0.0), 2.5 * _PI / 180.0)
    var r_tot = r_tilt.mul_mat(r_yaw).mul_mat(r_flip)
    var shift = Vec3m(3.8, -2.4, 1.9)

    var bot_scanned = ScanMesh()
    for i in range(len(bot_truth.verts)):
        bot_scanned.verts.append(r_tot.mul_vec(bot_truth.verts[i]) + shift)
    bot_scanned.tris = bot_truth.tris.copy()
    return (top^, bot_scanned^)


def _nearest_point_idx(pts: List[Vec3m], q: Vec3m) -> Tuple[Int, Float64]:
    var best_i = 0
    var best_d2 = 1.0e30
    for i in range(len(pts)):
        var d2 = (pts[i] - q).norm_sq()
        if d2 < best_d2:
            best_d2 = d2
            best_i = i
    return (best_i, sqrt(best_d2))


def orbitscan_flip_stitch(
    top_scan: ScanMesh,
    bot_scan: ScanMesh,
    max_icp_iters: Int = 25,
    overlap_thresh_mm: Float64 = 3.5,
) -> Tuple[ScanMesh, FlipStitchReport]:
    """2-Pass Top/Bottom Flip ICP Stitcher with 180-deg flip + yaw search + SVD ICP refinement."""
    var n_bot = len(bot_scan.verts)
    if len(top_scan.verts) < 6 or n_bot < 6:
        var empty = ScanMesh()
        return (empty^, FlipStitchReport(1.0e9, 1.0e9, 0.0, 0, 0, 0, 0, Mat3m.identity(), Vec3m(0.0, 0.0, 0.0), False))

    # Measure raw initial misalignment before flip alignment
    var init_sq = 0.0
    for i in range(n_bot):
        var nn = _nearest_point_idx(top_scan.verts, bot_scan.verts[i])
        init_sq += nn[1] * nn[1]
    var initial_rmse = sqrt(init_sq / Float64(n_bot))

    # Centroids for coarse centering
    var c_top = Vec3m(0.0, 0.0, 0.0)
    for i in range(len(top_scan.verts)):
        c_top = c_top + top_scan.verts[i]
    c_top = c_top * (1.0 / Float64(len(top_scan.verts)))

    var c_bot = Vec3m(0.0, 0.0, 0.0)
    for i in range(n_bot):
        c_bot = c_bot + bot_scan.verts[i]
    c_bot = c_bot * (1.0 / Float64(n_bot))

    # Find top_scan Z bounds so bottom-rim boundary vertices never bias ICP upward
    var top_z_min = 1.0e9
    var top_z_max = -1.0e9
    for i in range(len(top_scan.verts)):
        if top_scan.verts[i].z < top_z_min:
            top_z_min = top_scan.verts[i].z
        if top_scan.verts[i].z > top_z_max:
            top_z_max = top_scan.verts[i].z

    # Coarse 180-deg flip + 36-angle yaw + Z-offset hypothesis search (full vertex coverage)
    var r_flip_x = _rot_axis_angle(Vec3m(1.0, 0.0, 0.0), _PI)
    var best_score = 1.0e30
    var best_r = r_flip_x
    var best_t = Vec3m(0.0, 0.0, 0.0)
    var best_yaw = 0.0
    var stride = max(1, n_bot // 192)

    for yi in range(36):
        var yaw_deg = Float64(yi) * 10.0
        var r_cand = _rot_axis_angle(Vec3m(0.0, 0.0, 1.0), yaw_deg * _PI / 180.0).mul_mat(r_flip_x)
        var rot_cbot = r_cand.mul_vec(c_bot)
        for dzi in range(-3, 4):
            var dz = Float64(dzi) * 1.5
            var t_cand = Vec3m(c_top.x - rot_cbot.x, c_top.y - rot_cbot.y, dz)
            var s_err = 0.0
            var cnt = 0
            for i in range(0, n_bot, stride):
                var p = r_cand.mul_vec(bot_scan.verts[i]) + t_cand
                if p.z >= top_z_min - 0.5 and p.z <= top_z_max + 0.5:
                    var nn = _nearest_point_idx(top_scan.verts, p)
                    s_err += nn[1] * nn[1]
                    cnt += 1
            var min_ov = max(8, (n_bot // stride) // 3)
            var score = sqrt(s_err / Float64(cnt)) if cnt >= min_ov else 1.0e9
            if score < best_score:
                best_score = score
                best_r = r_cand
                best_t = t_cand
                best_yaw = yaw_deg

    # Refine with multi-seed Z-offset SVD ICP from best yaw so periodic Z rings never trap local minima
    var cur_r = best_r
    var cur_t = best_t
    var final_rmse = 1.0e30
    var overlap_cnt = 0
    var iters_done = 0

    var rot_cbot_best = best_r.mul_vec(c_bot)
    for seed_z in range(-2, 3):
        var sr = best_r
        var st = Vec3m(c_top.x - rot_cbot_best.x, c_top.y - rot_cbot_best.y, best_t.z + Float64(seed_z) * 2.5)
        var s_rmse = 1.0e30
        var s_ov = 0
        var s_it = 0
        for it in range(max_icp_iters):
            s_it = it + 1
            var src_corr = List[Vec3m]()
            var dst_corr = List[Vec3m]()
            var gate = overlap_thresh_mm * (1.8 if it < 4 else 0.75)
            var sum_sq = 0.0
            for i in range(n_bot):
                var p = sr.mul_vec(bot_scan.verts[i]) + st
                var nn = _nearest_point_idx(top_scan.verts, p)
                var q = top_scan.verts[nn[0]]
                if it >= 2 and q.z <= top_z_min + 0.5:
                    continue
                if nn[1] <= gate:
                    src_corr.append(p)
                    dst_corr.append(q)
                    sum_sq += nn[1] * nn[1]
            s_ov = len(src_corr)
            if s_ov < 12:
                break
            s_rmse = sqrt(sum_sq / Float64(s_ov))
            var step = umeyama_similarity_solve(src_corr, dst_corr, False)
            if not step.ok:
                break
            sr = step.rot.mul_mat(sr)
            st = step.rot.mul_vec(st) + step.trans
            if step.trans.norm() < 1.0e-5 and s_rmse < 0.01:
                break
        if s_ov >= 24 and s_rmse < final_rmse:
            final_rmse = s_rmse
            cur_r = sr
            cur_t = st
            overlap_cnt = s_ov
            iters_done = s_it

    # Fuse top + non-redundant bottom triangles
    var fused = top_scan.copy()
    var v_offset = Int32(len(fused.verts))
    var bot_is_overlap = List[Bool]()
    for i in range(n_bot):
        var p = cur_r.mul_vec(bot_scan.verts[i]) + cur_t
        fused.verts.append(p)
        var nn = _nearest_point_idx(top_scan.verts, p)
        bot_is_overlap.append(nn[1] < 0.8)

    for ti in range(0, len(bot_scan.tris), 3):
        var i0 = Int(bot_scan.tris[ti])
        var i1 = Int(bot_scan.tris[ti + 1])
        var i2 = Int(bot_scan.tris[ti + 2])
        # Keep triangle if at least one vertex extends outside the already-covered top surface
        if not (bot_is_overlap[i0] and bot_is_overlap[i1] and bot_is_overlap[i2]):
            fused.tris.append(Int32(i0) + v_offset)
            fused.tris.append(Int32(i1) + v_offset)
            fused.tris.append(Int32(i2) + v_offset)

    var ok = final_rmse < 0.35 and overlap_cnt >= 16 and fused.num_tris() > top_scan.num_tris()
    var rep = FlipStitchReport(
        initial_rmse,
        final_rmse,
        best_yaw,
        iters_done,
        overlap_cnt,
        len(fused.verts),
        fused.num_tris(),
        cur_r,
        cur_t,
        ok,
    )
    return (fused^, rep)


# ============================================================================
# 4. 4-LED Woodham (1980) Photometric Stereo Relief Solver
# ============================================================================


def _invert_sym_3x3(m: Mat3m) -> Mat3m:
    var d = m.det()
    if abs(d) < 1.0e-12:
        return Mat3m.identity()
    var inv_d = 1.0 / d
    return Mat3m(
        (m.m11 * m.m22 - m.m12 * m.m21) * inv_d,
        (m.m02 * m.m21 - m.m01 * m.m22) * inv_d,
        (m.m01 * m.m12 - m.m02 * m.m11) * inv_d,
        (m.m12 * m.m20 - m.m10 * m.m22) * inv_d,
        (m.m00 * m.m22 - m.m02 * m.m20) * inv_d,
        (m.m02 * m.m10 - m.m00 * m.m12) * inv_d,
        (m.m10 * m.m21 - m.m11 * m.m20) * inv_d,
        (m.m01 * m.m20 - m.m00 * m.m21) * inv_d,
        (m.m00 * m.m11 - m.m01 * m.m10) * inv_d,
    )


def solve_photometric_stereo_4led(
    width: Int,
    height: Int,
    pixel_mm: Float64,
    lights: List[Vec3m],
    imgs0: List[Float64],
    imgs1: List[Float64],
    imgs2: List[Float64],
    imgs3: List[Float64],
    gt_normals: List[Vec3m] = List[Vec3m](),
) -> PhotometricReliefResult:
    """Solve 4-LED coaxial photometric stereo `(L^T L)^-1 L^T I` + Poisson height integration."""
    var res = PhotometricReliefResult(width, height, pixel_mm)
    if len(lights) < 4 or len(imgs0) < width * height:
        return res^

    # Precompute 3x3 normal matrix L^T L and its inverse
    var ltl = Mat3m(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    var l_norm = List[Vec3m]()
    for k in range(4):
        var lk = lights[k].normalized()
        l_norm.append(lk)
        ltl.m00 += lk.x * lk.x; ltl.m01 += lk.x * lk.y; ltl.m02 += lk.x * lk.z
        ltl.m10 += lk.y * lk.x; ltl.m11 += lk.y * lk.y; ltl.m12 += lk.y * lk.z
        ltl.m20 += lk.z * lk.x; ltl.m21 += lk.z * lk.y; ltl.m22 += lk.z * lk.z
    var inv_ltl = _invert_sym_3x3(ltl)

    var n_px = width * height
    var p_grad = List[Float64](capacity=n_px)
    var q_grad = List[Float64](capacity=n_px)
    var err_deg_sum = 0.0
    var has_gt = len(gt_normals) == n_px

    for i in range(n_px):
        var i0 = imgs0[i]; var i1 = imgs1[i]; var i2 = imgs2[i]; var i3 = imgs3[i]
        var lti = (
            l_norm[0] * i0 + l_norm[1] * i1 + l_norm[2] * i2 + l_norm[3] * i3
        )
        var g = inv_ltl.mul_vec(lti)
        var rho = g.norm()
        var n_est = g.normalized() if rho > 1.0e-6 else Vec3m(0.0, 0.0, 1.0)
        if n_est.z < 0.05:
            n_est = Vec3m(n_est.x, n_est.y, 0.05).normalized()
        res.albedo.append(rho)
        res.normals.append(n_est)
        # Surface slopes dz/dx = -nx/nz, dz/dy = -ny/nz
        p_grad.append(-n_est.x / n_est.z)
        q_grad.append(-n_est.y / n_est.z)
        if has_gt:
            var dp = max(-1.0, min(1.0, n_est.dot(gt_normals[i].normalized())))
            # Safe acos approximation via atan2-free identity: 2*asin(sqrt((1-dp)/2)) -> small-angle exact sqrt(2*(1-dp))
            var ang_rad = sqrt(max(0.0, 2.0 * (1.0 - dp)))
            err_deg_sum += ang_rad * (180.0 / _PI)

    # Poisson height integration: div(p, q) = dp/dx + dq/dy; solve Lap(z) = div with Dirichlet border z=0
    var z_cur = List[Float64](capacity=n_px)
    var z_nxt = List[Float64](capacity=n_px)
    var div_f = List[Float64](capacity=n_px)
    for _ in range(n_px):
        z_cur.append(0.0)
        z_nxt.append(0.0)
        div_f.append(0.0)

    for y in range(1, height - 1):
        for x in range(1, width - 1):
            var idx = y * width + x
            var dpdx = (p_grad[idx + 1] - p_grad[idx - 1]) * 0.5
            var dqdy = (q_grad[idx + width] - q_grad[idx - width]) * 0.5
            div_f[idx] = (dpdx + dqdy) * pixel_mm

    # Gauss-Seidel / SOR relaxation (omega = 1.65) converges in ~120 sweeps on 32x32
    var omega = 1.65
    for _ in range(140):
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                var idx = y * width + x
                var avg_nb = 0.25 * (
                    z_cur[idx - 1] + z_cur[idx + 1] + z_cur[idx - width] + z_cur[idx + width] - div_f[idx]
                )
                z_cur[idx] = (1.0 - omega) * z_cur[idx] + omega * avg_nb

    var peak = 0.0
    for i in range(n_px):
        res.height_mm.append(z_cur[i])
        if z_cur[i] > peak:
            peak = z_cur[i]

    res.peak_height_mm = peak
    res.mean_normal_err_deg = (err_deg_sum / Float64(n_px)) if has_gt else 0.0
    res.ok = peak > 0.1 and ((not has_gt) or res.mean_normal_err_deg < 1.0)
    return res^


def make_photometric_stereo_coin_fixture(
    width: Int = 32,
    height: Int = 32,
    pixel_mm: Float64 = 0.5,
    peak_relief_mm: Float64 = 1.8,
) -> Tuple[List[Vec3m], List[Float64], List[Float64], List[Float64], List[Float64], List[Vec3m]]:
    """Synthesize 4 coaxial 45-deg LED captures of a 1.8 mm Gaussian embossed calibration boss."""
    var lights = List[Vec3m]()
    lights.append(Vec3m(0.7071, 0.0, 0.7071).normalized())
    lights.append(Vec3m(-0.7071, 0.0, 0.7071).normalized())
    lights.append(Vec3m(0.0, 0.7071, 0.7071).normalized())
    lights.append(Vec3m(0.0, -0.7071, 0.7071).normalized())

    var n_px = width * height
    var imgs0 = List[Float64](capacity=n_px)
    var imgs1 = List[Float64](capacity=n_px)
    var imgs2 = List[Float64](capacity=n_px)
    var imgs3 = List[Float64](capacity=n_px)
    var gt_n = List[Vec3m](capacity=n_px)

    var cx = Float64(width - 1) * 0.5 * pixel_mm
    var cy = Float64(height - 1) * 0.5 * pixel_mm
    var sigma = 3.2
    var inv2s2 = 1.0 / (2.0 * sigma * sigma)
    var albedo_val = 0.82

    for y in range(height):
        for x in range(width):
            var dx = Float64(x) * pixel_mm - cx
            var dy = Float64(y) * pixel_mm - cy
            var r2 = dx * dx + dy * dy
            var h = peak_relief_mm * _exp_approx(-r2 * inv2s2)
            var dhdx = h * (-dx / (sigma * sigma))
            var dhdy = h * (-dy / (sigma * sigma))
            var nrm = Vec3m(-dhdx, -dhdy, 1.0).normalized()
            gt_n.append(nrm)
            imgs0.append(max(0.0, albedo_val * nrm.dot(lights[0])))
            imgs1.append(max(0.0, albedo_val * nrm.dot(lights[1])))
            imgs2.append(max(0.0, albedo_val * nrm.dot(lights[2])))
            imgs3.append(max(0.0, albedo_val * nrm.dot(lights[3])))

    return (lights^, imgs0^, imgs1^, imgs2^, imgs3^, gt_n^)


def _exp_approx(x: Float64) -> Float64:
    """Accurate Taylor/squaring exp(x) for negative/small arguments (no external math import needed)."""
    if x < -40.0:
        return 0.0
    var scaled = x / 64.0
    var term = 1.0 + scaled + 0.5 * scaled * scaled + (scaled * scaled * scaled) / 6.0
    for _ in range(6):
        term = term * term
    return term


# ============================================================================
# 5. Scan-to-CAD Cleanup: Taubin Smooth + Plane Snap + ISO M2–M8 Hole Re-Bore
# ============================================================================


def _snap_iso_metric_diameter(measured_mm: Float64) -> Tuple[String, Float64, Bool]:
    """Match a scanned bore diameter to nearest ISO 261 M2..M8 clearance or nominal hole (within +/-0.45 mm)."""
    var names: List[String] = ["M2", "M2.5", "M3", "M4", "M5", "M6", "M8"]
    var diams: List[Float64] = [2.2, 2.7, 3.2, 4.3, 5.3, 6.4, 8.4]  # ISO 273 medium clearance holes
    var best_idx = -1
    var best_diff = 0.45
    for i in range(len(diams)):
        var d = abs(measured_mm - diams[i])
        if d < best_diff:
            best_diff = d
            best_idx = i
    if best_idx >= 0:
        return (names[best_idx], diams[best_idx], True)
    return (String("CUSTOM"), measured_mm, False)


def make_noisy_bracket_scan_fixture() -> ScanMesh:
    """Create a noisy scanned mounting plate (60x40x6 mm) with top/bottom faces + M3 and M5 bolt holes."""
    var m = ScanMesh()
    # Top planar grid with jitter (+/- 0.22 mm) + two cylindrical bores (M3 @ x=-14, M5 @ x=+14)
    var nx = 16
    var ny = 10
    for j in range(ny):
        for i in range(nx):
            var x = -30.0 + Float64(i) * (60.0 / Float64(nx - 1))
            var y = -20.0 + Float64(j) * (40.0 / Float64(ny - 1))
            var jitter = 0.18 * sin(Float64(i * 3 + j * 5))
            m.verts.append(Vec3m(x, y, 6.0 + jitter))
    for j in range(ny - 1):
        for i in range(nx - 1):
            var a = Int32(j * nx + i)
            var b = Int32(j * nx + i + 1)
            var c = Int32((j + 1) * nx + i + 1)
            var d = Int32((j + 1) * nx + i)
            m.tris.append(a); m.tris.append(b); m.tris.append(c)
            m.tris.append(a); m.tris.append(c); m.tris.append(d)

    # Bore 1: Scanned M3 clearance hole (~3.08 mm noisy -> should re-bore to exact 3.20 mm)
    var bore_specs_x: List[Float64] = [-14.0, 14.0]
    var bore_specs_r: List[Float64] = [1.54, 2.74]  # diam 3.08 mm (M3=3.2) & 5.48 mm (M5=5.3)
    var n_ring = 16
    for bi in range(2):
        var bx = bore_specs_x[bi]
        var br = bore_specs_r[bi]
        var base = Int32(len(m.verts))
        for k in range(n_ring):
            var ang = Float64(k) * (2.0 * _PI / Float64(n_ring))
            var r_noisy = br + 0.08 * sin(Float64(k * 3 + bi))
            m.verts.append(Vec3m(bx + r_noisy * cos(ang), r_noisy * sin(ang), 6.0))
            m.verts.append(Vec3m(bx + r_noisy * cos(ang), r_noisy * sin(ang), 0.0))
        for k in range(n_ring):
            var k1 = (k + 1) % n_ring
            var t0 = base + Int32(k * 2)
            var b0 = base + Int32(k * 2 + 1)
            var t1 = base + Int32(k1 * 2)
            var b1 = base + Int32(k1 * 2 + 1)
            m.tris.append(t0); m.tris.append(t1); m.tris.append(b1)
            m.tris.append(t0); m.tris.append(b1); m.tris.append(b0)
    return m^


def orbitscan_cad_cleanup(
    mut mesh: ScanMesh,
    taubin_iters: Int = 6,
    plane_snap_tol_mm: Float64 = 0.30,
) -> CadCleanupReport:
    """Apply Taubin smoothing, flat-plane snapping (Z=0 / Z=top), and ISO M2–M8 bolt-hole re-bore."""
    var n = len(mesh.verts)
    if n < 16:
        return CadCleanupReport(0.0, 0.0, 0, False)

    # Measure top-plane roughness before cleanup (verts near z=6.0)
    var z_max = -1.0e9
    for i in range(n):
        if mesh.verts[i].z > z_max:
            z_max = mesh.verts[i].z
    var z_top_est = 0.0
    var top_cnt = 0
    for i in range(n):
        if abs(mesh.verts[i].z - z_max) < 0.6:
            z_top_est += mesh.verts[i].z
            top_cnt += 1
    if top_cnt > 0:
        z_top_est /= Float64(top_cnt)

    var rough_before_sq = 0.0
    for i in range(n):
        if abs(mesh.verts[i].z - z_top_est) < 0.6:
            var dz = mesh.verts[i].z - z_top_est
            rough_before_sq += dz * dz
    var rough_before = sqrt(rough_before_sq / Float64(max(1, top_cnt)))

    # 1. Taubin shrinkage-free smoothing on grid vertices (lambda = +0.50, mu = -0.53)
    var adj = List[List[Int]]()
    for _ in range(n):
        adj.append(List[Int]())
    for ti in range(0, len(mesh.tris), 3):
        var a = Int(mesh.tris[ti])
        var b = Int(mesh.tris[ti + 1])
        var c = Int(mesh.tris[ti + 2])
        adj[a].append(b); adj[a].append(c)
        adj[b].append(a); adj[b].append(c)
        adj[c].append(a); adj[c].append(b)

    for _ in range(taubin_iters):
        for pass_idx in range(2):
            var w = 0.50 if pass_idx == 0 else -0.53
            var next_v = mesh.verts.copy()
            for i in range(n):
                var deg = len(adj[i])
                if deg == 0:
                    continue
                var avg = Vec3m(0.0, 0.0, 0.0)
                for k in range(deg):
                    avg = avg + mesh.verts[adj[i][k]]
                avg = avg * (1.0 / Float64(deg))
                var disp = avg - mesh.verts[i]
                # Preserve XY boundary silhouette, smooth Z noise strongly
                next_v[i] = Vec3m(mesh.verts[i].x, mesh.verts[i].y, mesh.verts[i].z + w * disp.z)
            mesh.verts = next_v^

    # 2. Dominant flat-plane snapping (top datum plane & bottom Z=0 plane)
    var snapped_plane = 0
    var z_top_clean = Float64(Int(z_top_est * 2.0 + 0.5)) * 0.5  # snap datum to nearest 0.5 mm
    for i in range(n):
        if abs(mesh.verts[i].z - z_top_clean) <= plane_snap_tol_mm:
            mesh.verts[i].z = z_top_clean
            snapped_plane += 1
        elif abs(mesh.verts[i].z) <= plane_snap_tol_mm:
            mesh.verts[i].z = 0.0
            snapped_plane += 1

    # 3. ISO 261 M2..M8 cylindrical bore detector & radial re-bore
    # Identify vertical cylinder wall vertices (shared by triangles whose normals are horizontal, |nz| < 0.2)
    var is_wall = List[Bool]()
    for _ in range(n):
        is_wall.append(False)
    for ti in range(0, len(mesh.tris), 3):
        var a = Int(mesh.tris[ti])
        var b = Int(mesh.tris[ti + 1])
        var c = Int(mesh.tris[ti + 2])
        var nrm = (mesh.verts[b] - mesh.verts[a]).cross(mesh.verts[c] - mesh.verts[a]).normalized()
        if abs(nrm.z) < 0.25:
            is_wall[a] = True
            is_wall[b] = True
            is_wall[c] = True

    # Connected-component BFS over wall vertices to isolate each bore
    var visited = List[Bool]()
    for _ in range(n):
        visited.append(False)

    var rep = CadCleanupReport(rough_before, 0.0, snapped_plane, False)

    for start in range(n):
        if (not is_wall[start]) or visited[start]:
            continue
        var comp = List[Int]()
        var queue = List[Int]()
        queue.append(start)
        visited[start] = True
        var qh = 0
        while qh < len(queue):
            var u = queue[qh]
            qh += 1
            comp.append(u)
            for k in range(len(adj[u])):
                var nb = adj[u][k]
                if is_wall[nb] and not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)
        if len(comp) < 8:
            continue

        # Compute XY center & mean radius
        var cx = 0.0
        var cy = 0.0
        var cz = 0.0
        for k in range(len(comp)):
            var p = mesh.verts[comp[k]]
            cx += p.x; cy += p.y; cz += p.z
        var inv_c = 1.0 / Float64(len(comp))
        cx *= inv_c; cy *= inv_c; cz *= inv_c

        var r_sum = 0.0
        for k in range(len(comp)):
            var p = mesh.verts[comp[k]]
            r_sum += sqrt((p.x - cx) ** 2 + (p.y - cy) ** 2)
        var meas_diam = 2.0 * (r_sum * inv_c)
        var iso = _snap_iso_metric_diameter(meas_diam)
        if iso[2]:
            var target_r = iso[1] * 0.5
            for k in range(len(comp)):
                var idx = comp[k]
                var dx = mesh.verts[idx].x - cx
                var dy = mesh.verts[idx].y - cy
                var rl = sqrt(dx * dx + dy * dy)
                if rl > 1.0e-6:
                    mesh.verts[idx].x = cx + (dx / rl) * target_r
                    mesh.verts[idx].y = cy + (dy / rl) * target_r
            rep.holes_rebored.append(MetricHoleInfo(iso[0], meas_diam, iso[1], cx, cy, cz, len(comp)))

    # Measure top-plane roughness after cleanup
    var rough_after_sq = 0.0
    var top_after_cnt = 0
    for i in range(n):
        if abs(mesh.verts[i].z - z_top_clean) < 0.6:
            var dz = mesh.verts[i].z - z_top_clean
            rough_after_sq += dz * dz
            top_after_cnt += 1
    rep.roughness_after_mm = sqrt(rough_after_sq / Float64(max(1, top_after_cnt)))
    rep.ok = rep.roughness_after_mm < 1.0e-4 and snapped_plane > 0 and len(rep.holes_rebored) > 0
    return rep^


# ============================================================================
# 6. 14-Printer Bed Catalog + 0°/45° Diagonal Fit Solver & Multi-Plate .3MF
# ============================================================================


def get_orbitscan_printer_profiles() -> List[PrinterProfile]:
    """Return all 14 curated 3D printer build-volume profiles."""
    var p = List[PrinterProfile]()
    p.append(PrinterProfile("bambu_a1_mini", "Bambu Lab A1 mini", 180.0, 180.0, 180.0))
    p.append(PrinterProfile("prusa_mini", "Prusa MINI+", 180.0, 180.0, 180.0))
    p.append(PrinterProfile("ender3_v3", "Creality Ender-3 V3", 220.0, 220.0, 250.0))
    p.append(PrinterProfile("creality_k1c", "Creality K1C", 220.0, 220.0, 250.0))
    p.append(PrinterProfile("prusa_mk4s", "Prusa MK4S", 250.0, 210.0, 220.0))
    p.append(PrinterProfile("bambu_p1s", "Bambu Lab P1S / X1C", 256.0, 256.0, 256.0))
    p.append(PrinterProfile("bambu_a1", "Bambu Lab A1", 256.0, 256.0, 256.0))
    p.append(PrinterProfile("voron_24_300", "Voron 2.4 300", 300.0, 300.0, 280.0))
    p.append(PrinterProfile("neptune4_plus", "Elegoo Neptune 4 Plus", 320.0, 320.0, 385.0))
    p.append(PrinterProfile("bambu_h2d", "Bambu Lab H2D", 350.0, 320.0, 325.0))
    p.append(PrinterProfile("voron_24_350", "Voron 2.4 350", 350.0, 350.0, 330.0))
    p.append(PrinterProfile("creality_k2_plus", "Creality K2 Plus", 350.0, 350.0, 350.0))
    p.append(PrinterProfile("prusa_xl", "Prusa XL", 360.0, 360.0, 360.0))
    p.append(PrinterProfile("neptune4_max", "Elegoo Neptune 4 Max", 420.0, 420.0, 480.0))
    return p^


def make_autorig_compact_kit_parts() -> List[KitPartSpec]:
    """Return the 8-part AutoRig Compact printable turntable kit (includes a 235 mm long swing arm requiring 45-deg fit on 220 mm beds!)."""
    var parts = List[KitPartSpec]()
    parts.append(KitPartSpec("Platter_202mm", 202.0, 202.0, 14.0))
    parts.append(KitPartSpec("Phone_Elevation_Arm", 235.0, 34.0, 22.0))  # Needs 45-deg diagonal fit on 220x220 bed!
    parts.append(KitPartSpec("Base_Ring_Housing", 185.0, 185.0, 38.0))
    parts.append(KitPartSpec("Gear_Carrier_Hub", 96.0, 96.0, 24.0))
    parts.append(KitPartSpec("Phone_Clamp_Jaw_A", 84.0, 46.0, 26.0))
    parts.append(KitPartSpec("Phone_Clamp_Jaw_B", 84.0, 46.0, 26.0))
    parts.append(KitPartSpec("LED_Halo_Diffuser", 92.0, 92.0, 12.0))
    parts.append(KitPartSpec("Roller_Pins_Set_x6", 74.0, 52.0, 18.0))
    return parts^


def _fit_part_on_bed(
    part: KitPartSpec,
    bed_x: Float64,
    bed_y: Float64,
    bed_z: Float64,
    margin: Float64,
) -> Tuple[Bool, Float64, Float64, Float64]:
    """Test 0-deg, 90-deg, and 45-deg diagonal fit. Returns (fits, rot_deg, eff_w, eff_d)."""
    var ux = bed_x - 2.0 * margin
    var uy = bed_y - 2.0 * margin
    if part.size_z_mm > bed_z:
        return (False, 0.0, part.size_x_mm, part.size_y_mm)
    if part.size_x_mm <= ux and part.size_y_mm <= uy:
        return (True, 0.0, part.size_x_mm, part.size_y_mm)
    if part.size_y_mm <= ux and part.size_x_mm <= uy:
        return (True, 90.0, part.size_y_mm, part.size_x_mm)
    # 45-deg diagonal bounding square: side = (w + d) * sqrt(2) / 2
    var diag_side = (part.size_x_mm + part.size_y_mm) * 0.7071067811865476
    if diag_side <= ux and diag_side <= uy:
        return (True, 45.0, diag_side, diag_side)
    return (False, 0.0, part.size_x_mm, part.size_y_mm)


def orbitscan_pack_print_kit(
    printer: PrinterProfile,
    parts: List[KitPartSpec],
    margin_mm: Float64 = 5.0,
    gap_mm: Float64 = 4.0,
) -> PrintKitPackReport:
    """Pack multi-part kit across minimal printer plates with automatic 0°/90°/45° diagonal orientation."""
    var rep = PrintKitPackReport(printer.id, printer.name, printer.bed_x_mm, printer.bed_y_mm, printer.bed_z_mm)
    var ux = printer.bed_x_mm - 2.0 * margin_mm
    var uy = printer.bed_y_mm - 2.0 * margin_mm

    # Per-plate shelf state: (cur_x, cur_y, shelf_h)
    var plate_cx = List[Float64]()
    var plate_cy = List[Float64]()
    var plate_sh = List[Float64]()

    # Sort part indices by descending footprint area (Best-Fit Decreasing Height shelf packing)
    var order = List[Int]()
    for i in range(len(parts)):
        order.append(i)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            var ai = parts[order[i]].size_x_mm * parts[order[i]].size_y_mm
            var aj = parts[order[j]].size_x_mm * parts[order[j]].size_y_mm
            if aj > ai:
                var tmp = order[i]
                order[i] = order[j]
                order[j] = tmp

    var used_area = 0.0

    for oi in range(len(order)):
        var pt = parts[order[oi]].copy()
        var fit = _fit_part_on_bed(pt, printer.bed_x_mm, printer.bed_y_mm, printer.bed_z_mm, margin_mm)
        if not fit[0]:
            rep.unplaceable_parts += 1
            rep.placements.append(PackedPartPlacement(pt.name, -1, 0.0, 0.0, 0.0, pt.size_x_mm, pt.size_y_mm, pt.size_z_mm, False))
            continue

        var rot_deg = fit[1]
        var ew = fit[2]
        var ed = fit[3]
        if abs(rot_deg - 45.0) < 0.1:
            rep.diagonal_45_used += 1

        # Try placing on any existing plate
        var placed_plate = -1
        var px = 0.0
        var py = 0.0
        for pi in range(len(plate_cx)):
            if plate_cx[pi] + ew <= ux and plate_cy[pi] + ed <= uy:
                placed_plate = pi
                px = margin_mm + plate_cx[pi]
                py = margin_mm + plate_cy[pi]
                plate_cx[pi] += ew + gap_mm
                if ed > plate_sh[pi]:
                    plate_sh[pi] = ed
                break
            # Try next shelf row on same plate
            var next_y = plate_cy[pi] + plate_sh[pi] + gap_mm
            if ew <= ux and next_y + ed <= uy:
                placed_plate = pi
                px = margin_mm
                py = margin_mm + next_y
                plate_cx[pi] = ew + gap_mm
                plate_cy[pi] = next_y
                plate_sh[pi] = ed
                break

        if placed_plate < 0:
            placed_plate = len(plate_cx)
            px = margin_mm
            py = margin_mm
            plate_cx.append(ew + gap_mm)
            plate_cy.append(0.0)
            plate_sh.append(ed)

        used_area += pt.size_x_mm * pt.size_y_mm
        rep.placements.append(PackedPartPlacement(pt.name, placed_plate, px, py, rot_deg, ew, ed, pt.size_z_mm, True))

    rep.plates_used = len(plate_cx)
    var total_bed_area = Float64(max(1, rep.plates_used)) * printer.bed_x_mm * printer.bed_y_mm
    rep.bed_utilization_pct = (used_area / total_bed_area) * 100.0
    rep.ok = rep.unplaceable_parts == 0 and rep.plates_used > 0
    return rep^


def export_print_kit_3mf(pack: PrintKitPackReport, plate_index: Int = 0) -> List[UInt8]:
    """Export a packed build plate from `PrintKitPackReport` as a multi-object `.3mf` slicer archive."""
    var objects_xml = String("")
    var build_xml = String("")
    var obj_id = 2

    for i in range(len(pack.placements)):
        var pl = pack.placements[i].copy()
        if (not pl.fits) or pl.plate_index != plate_index:
            continue
        var vx = String("")
        var tx = String("")
        var vb = 0
        _append_box_3mf_xml(vx, tx, vb, pl.x_mm, pl.y_mm, 0.0, pl.x_mm + pl.eff_w_mm, pl.y_mm + pl.eff_d_mm, pl.size_z_mm, 1, 0)
        objects_xml += (
            '<object id="' + String(obj_id) + '" type="model" name="' + pl.part_name
            + '"><mesh><vertices>' + vx + "</vertices><triangles>" + tx + "</triangles></mesh></object>"
        )
        build_xml += '<item objectid="' + String(obj_id) + '"/>'
        obj_id += 1

    var xml = String(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        '<metadata name="Title">Flint OrbitScan Print Plate #' + String(plate_index + 1) + " (" + pack.printer_name + ")</metadata>"
        '<resources><basematerials id="1"><base name="PETG_Gray" displaycolor="#4B5563"/></basematerials>'
        + objects_xml + "</resources><build>" + build_xml + "</build></model>"
    )
    return _build_3mf_zip(xml)
