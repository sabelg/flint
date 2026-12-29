"""Clean-Room Pure-Mojo 1.2 Native Scan-to-CAD Drone Harness Engine (`flint.procedural.scan_cad`).

100% Pure Mojo 1.2 (Apache-2.0 clean-room architecture, zero Node/Python/C++ deps):
  - Virtual Inspection Drone (`ScanDrone`): spawn/move/look-at/orbit/focus camera with perspective
    and orthographic (`top`, `front`, `side`, custom-axis) ray generation.
  - Pure-Mojo Z-Buffered Inspection Renderer: captures `cloud`, `cad`, `overlay`, and `empty`
    PNG views plus 4-view silhouette registration QA (`silhouette_iou`, `cad_support`,
    `cloud_coverage`, `centroid_offset_px`, `area_ratio`).
  - Picking, Measurements & Region Ownership: exact ray-cone scan picking, labeled distance and
    3-point angle measurements, AABB/OBB/sphere/index regions with `inspect` / `exclude` modes,
    and non-overlapping semantic CAD object ownership.
  - Scan-to-CAD Geometric Fitting:
      * PCA 3x3 symmetric Jacobi + 2D rotating-calipers minimum OBB (`fit_minimum_obb`) -> `BRepSolid`
      * Deterministic RANSAC + PCA plane refinement (`fit_plane_surface`) -> `BRepSolid` slab
      * Normal/RANSAC + Kasa circle least-squares cylinder fit (`fit_cylinder`) -> analytic `BRepSolid`
      * Parametric CAD authoring (`add_box`, `add_cylinder`, `add_extruded_slab_with_openings`)
  - BVH-Accelerated Scan-vs-CAD Fit Evaluation (`evaluate_fit`): computes `mean`, `rms`, `median`,
    `p95`, `max`, `inlier_fraction`, and `cad_coverage_fraction` against active (non-excluded) points.
  - Native Exports: ISO 10303-21 STEP AP214 (`BRepAssembly`), binary GLB (`NativeModel`),
    layered orthographic ASCII DXF, and structured JSON session reports.
"""
from std.collections import List
from std.math import abs, acos, atan2, cos, isfinite, max, min, sin, sqrt, tan

from flint.app.engine_app import Resource
from flint.assets.glb_writer import write_native_glb
from flint.assets.image import write_png
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh, NativeModel, NativeNode
from flint.assets.point_cloud import (
    PointCloud,
    PointCloudGrid,
    PointPickHit,
    demo_scan_by_name,
    point_cloud_from_mesh,
    query_points_in_aabb,
    query_points_in_obb,
    query_points_in_sphere,
    ray_pick_point_cloud,
)
from flint.core.math import Quat, Vec2, Vec3
from flint.physics.bvh import Bvh8MeshCollider
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.procedural.brep import (
    BRepSolid,
    Vec3d,
    Wire2D,
    brep_box,
    brep_cylinder_analytic,
    brep_extrude,
    brep_to_mesh,
    brep_transformed,
)
from flint.procedural.brep_assembly import BRepAssembly
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.dxf import DxfDocument, export_dxf
from flint.procedural.shapes import merge as merge_meshes
from flint.procedural.step_export import (
    STEP_UNIT_M,
    STEP_UNIT_MM,
    STEP_UP_Y,
    STEP_UP_Z,
    StepExportConfig,
    export_brep_assembly_tree_step,
)


comptime _PI: Float32 = 3.14159265
comptime _DEG2RAD: Float32 = 0.0174532925
comptime _RAD2DEG: Float32 = 57.2957795


# ---------------------------------------------------------------------------
# Linear Algebra & Orientation Helpers (100% Pure Mojo)
# ---------------------------------------------------------------------------


@always_inline
def _pack_argb(r: Int, g: Int, b: Int, a: Int = 255) -> UInt32:
    var cr = UInt32(max(0, min(255, r)))
    var cg = UInt32(max(0, min(255, g)))
    var cb = UInt32(max(0, min(255, b)))
    var ca = UInt32(max(0, min(255, a)))
    return (ca << UInt32(24)) | (cr << UInt32(16)) | (cg << UInt32(8)) | cb


def _orthonormal_basis_from_normal(n_in: Vec3) -> Tuple[Vec3, Vec3, Vec3]:
    var n = n_in.normalized()
    if n.length_squared() < Float32(1e-8):
        n = Vec3(0.0, 1.0, 0.0)
    var ref_v = Vec3(1.0, 0.0, 0.0) if abs(n.x) < Float32(0.85) else Vec3(0.0, 0.0, 1.0)
    var u = ref_v.cross(n).normalized()
    var v = n.cross(u).normalized()
    return (u, n, v)


def _quat_from_basis(ax_in: Vec3, ay_in: Vec3, az_in: Vec3) -> Quat:
    """Converts a right-handed orthonormal basis `(ax, ay, az)` (columns of R) to a unit `Quat`."""
    var ax = ax_in.normalized()
    var ay = ay_in.normalized()
    var az = ax.cross(ay).normalized()
    ay = az.cross(ax).normalized()
    # Ensure handedness matches az_in if close
    if az.dot(az_in) < Float32(0.0):
        az = az * Float32(-1.0)
        ax = ax * Float32(-1.0)

    var m00 = Float64(ax.x)
    var m01 = Float64(ay.x)
    var m02 = Float64(az.x)
    var m10 = Float64(ax.y)
    var m11 = Float64(ay.y)
    var m12 = Float64(az.y)
    var m20 = Float64(ax.z)
    var m21 = Float64(ay.z)
    var m22 = Float64(az.z)

    var tr = m00 + m11 + m22
    var qw: Float64
    var qx: Float64
    var qy: Float64
    var qz: Float64
    if tr > 0.0:
        var s = sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        var s = sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        var s = sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        var s = sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    return Quat(Float32(qx), Float32(qy), Float32(qz), Float32(qw)).normalized()


def _jacobi_eigen_3x3(
    c00: Float64,
    c01: Float64,
    c02: Float64,
    c11: Float64,
    c12: Float64,
    c22: Float64,
) -> Tuple[Vec3, Vec3, Vec3, Vec3]:
    """Symmetric 3x3 Jacobi eigendecomposition returning `(eigenvalues_desc, v0, v1, v2)`."""
    var a = [c00, c01, c02, c01, c11, c12, c02, c12, c22]
    var v = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    for _ in range(24):
        var p = 0
        var q = 1
        var max_off = abs(a[1])
        if abs(a[2]) > max_off:
            max_off = abs(a[2])
            p = 0
            q = 2
        if abs(a[5]) > max_off:
            max_off = abs(a[5])
            p = 1
            q = 2
        if max_off < 1e-12:
            break
        var app = a[p * 3 + p]
        var aqq = a[q * 3 + q]
        var apq = a[p * 3 + q]
        var tau = (aqq - app) / (2.0 * apq)
        var t = (1.0 / (tau + sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + sqrt(1.0 + tau * tau)))
        var c = 1.0 / sqrt(1.0 + t * t)
        var s = t * c
        a[p * 3 + p] = app - t * apq
        a[q * 3 + q] = aqq + t * apq
        a[p * 3 + q] = 0.0
        a[q * 3 + p] = 0.0
        var r = 3 - p - q
        var arp = a[r * 3 + p]
        var arq = a[r * 3 + q]
        a[r * 3 + p] = c * arp - s * arq
        a[p * 3 + r] = a[r * 3 + p]
        a[r * 3 + q] = s * arp + c * arq
        a[q * 3 + r] = a[r * 3 + q]
        for row in range(3):
            var vrp = v[row * 3 + p]
            var vrq = v[row * 3 + q]
            v[row * 3 + p] = c * vrp - s * vrq
            v[row * 3 + q] = s * vrp + c * vrq

    var evals = [a[0], a[4], a[8]]
    var order = [0, 1, 2]
    if evals[order[1]] > evals[order[0]]:
        var tmp = order[0]
        order[0] = order[1]
        order[1] = tmp
    if evals[order[2]] > evals[order[1]]:
        var tmp = order[1]
        order[1] = order[2]
        order[2] = tmp
    if evals[order[1]] > evals[order[0]]:
        var tmp = order[0]
        order[0] = order[1]
        order[1] = tmp

    var k0 = order[0]
    var k1 = order[1]
    var k2 = order[2]
    var e0 = Vec3(Float32(v[0 * 3 + k0]), Float32(v[1 * 3 + k0]), Float32(v[2 * 3 + k0])).normalized()
    var e1 = Vec3(Float32(v[0 * 3 + k1]), Float32(v[1 * 3 + k1]), Float32(v[2 * 3 + k1])).normalized()
    var e2 = e0.cross(e1).normalized()
    if e2.length_squared() < Float32(1e-8):
        var basis = _orthonormal_basis_from_normal(e0)
        e1 = basis[0]
        e2 = basis[2]
    return (Vec3(Float32(evals[k0]), Float32(evals[k1]), Float32(evals[k2])), e0, e1, e2)


def _sort_f32_inplace(mut xs: List[Float32]):
    """Deterministic in-place heap sort for Float32 residual quantiles."""
    var n = len(xs)
    if n <= 1:
        return
    var start = (n - 2) // 2
    while start >= 0:
        var root = start
        while root * 2 + 1 < n:
            var child = root * 2 + 1
            var swp = root
            if xs[swp] < xs[child]:
                swp = child
            if child + 1 < n and xs[swp] < xs[child + 1]:
                swp = child + 1
            if swp == root:
                break
            var t = xs[root]
            xs[root] = xs[swp]
            xs[swp] = t
            root = swp
        start -= 1
    var end = n - 1
    while end > 0:
        var t = xs[end]
        xs[end] = xs[0]
        xs[0] = t
        end -= 1
        var root = 0
        while root * 2 + 1 <= end:
            var child = root * 2 + 1
            var swp = root
            if xs[swp] < xs[child]:
                swp = child
            if child + 1 <= end and xs[swp] < xs[child + 1]:
                swp = child + 1
            if swp == root:
                break
            var tt = xs[root]
            xs[root] = xs[swp]
            xs[swp] = tt
            root = swp


def _nearest_on_bvh(tree: Bvh8MeshCollider, p: Vec3) -> Tuple[Vec3, Float32]:
    if tree.root_node < 0 or len(tree.triangles) == 0:
        return (p, Float32(0.0))
    var stack = List[Int](capacity=32)
    stack.append(tree.root_node)
    var best = tree.triangles[0].v0
    var best_d2 = (p - best).length_squared()
    while len(stack) > 0:
        var ni = stack.pop()
        ref node = tree.nodes[ni]
        for c in range(8):
            var index = Int(node.child_indices[c])
            var count = Int(node.child_counts[c])
            if index == 0 and count == 0:
                continue
            var dx = max(Float32(0.0), max(Float32(node.min_x[c]) - p.x, p.x - Float32(node.max_x[c])))
            var dy = max(Float32(0.0), max(Float32(node.min_y[c]) - p.y, p.y - Float32(node.max_y[c])))
            var dz = max(Float32(0.0), max(Float32(node.min_z[c]) - p.z, p.z - Float32(node.max_z[c])))
            if dx * dx + dy * dy + dz * dz >= best_d2:
                continue
            if count == 0:
                stack.append(index)
            else:
                var tri_base = -index - 1
                for ti in range(tri_base, tri_base + count):
                    var q = tree.triangles[ti].closest_point(p)[0]
                    var d2 = (q - p).length_squared()
                    if d2 < best_d2:
                        best = q
                        best_d2 = d2
    return (best, sqrt(best_d2))


def _bvh_from_native_mesh(mesh: NativeMesh) -> Bvh8MeshCollider:
    var n_verts = len(mesh.positions) // 3
    var verts = List[Vec3](capacity=n_verts)
    for i in range(n_verts):
        verts.append(Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2]))
    var idxs = List[Int32](capacity=len(mesh.indices))
    for i in range(len(mesh.indices)):
        idxs.append(Int32(mesh.indices[i]))
    return Bvh8MeshCollider.build(verts, idxs)


def _write_text_file(path: String, text: String) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    var buf = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        buf.append(b)
    return write_file_durable(path, buf)


def _fmt_vec3(v: Vec3) -> String:
    return "[" + String(Float64(v.x)) + "," + String(Float64(v.y)) + "," + String(Float64(v.z)) + "]"


# ---------------------------------------------------------------------------
# Virtual Inspection Drone, Measurements, Regions & Objects
# ---------------------------------------------------------------------------


struct ScanDrone(Copyable, Movable):
    var id: String
    var position: Vec3
    var target: Vec3
    var up: Vec3
    var fov_deg: Float32
    var ortho_half_height: Float32
    var has_focus: Bool
    var focus_min: Vec3
    var focus_max: Vec3

    def __init__(
        out self,
        id: String = "drone_0",
        position: Vec3 = Vec3(4.0, 3.0, 5.0),
        target: Vec3 = Vec3(0.0, 1.0, 0.0),
        fov_deg: Float32 = Float32(55.0),
        ortho_half_height: Float32 = Float32(3.5),
    ):
        self.id = id
        self.position = position
        self.target = target
        self.up = Vec3(0.0, 1.0, 0.0)
        self.fov_deg = max(Float32(10.0), min(Float32(120.0), fov_deg))
        self.ortho_half_height = max(Float32(0.05), ortho_half_height)
        self.has_focus = False
        self.focus_min = Vec3()
        self.focus_max = Vec3()

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.position = copy.position
        self.target = copy.target
        self.up = copy.up
        self.fov_deg = copy.fov_deg
        self.ortho_half_height = copy.ortho_half_height
        self.has_focus = copy.has_focus
        self.focus_min = copy.focus_min
        self.focus_max = copy.focus_max

    def basis(self) -> Tuple[Vec3, Vec3, Vec3]:
        """Returns `(right, cam_up, forward)` in Flint Y-up world space."""
        var fwd = (self.target - self.position).normalized()
        if fwd.length_squared() < Float32(1e-8):
            fwd = Vec3(0.0, 0.0, -1.0)
        var ref_up = self.up.normalized()
        if abs(fwd.dot(ref_up)) > Float32(0.995):
            ref_up = Vec3(0.0, 0.0, -1.0) if abs(fwd.y) > Float32(0.9) else Vec3(0.0, 1.0, 0.0)
        var right = fwd.cross(ref_up).normalized()
        var cam_up = right.cross(fwd).normalized()
        return (right, cam_up, fwd)

    def ray_for_uv(
        self,
        u_norm: Float32,
        v_norm: Float32,
        orthographic: Bool = False,
        aspect: Float32 = Float32(1.5),
    ) -> Tuple[Vec3, Vec3]:
        """Generates a world-space `(origin, dir)` ray for normalized viewport UV `(0..1, 0..1)` (v=0 top)."""
        var b = self.basis()
        var right = b[0]
        var cam_up = b[1]
        var fwd = b[2]
        var ndc_x = u_norm * Float32(2.0) - Float32(1.0)
        var ndc_y = Float32(1.0) - v_norm * Float32(2.0)
        if orthographic:
            var half_h = self.ortho_half_height
            var half_w = half_h * max(Float32(0.1), aspect)
            var ro = self.position + right * (ndc_x * half_w) + cam_up * (ndc_y * half_h)
            return (ro, fwd)
        var half_tan = tan(self.fov_deg * Float32(0.5) * _DEG2RAD)
        var rd = (fwd + right * (ndc_x * half_tan * aspect) + cam_up * (ndc_y * half_tan)).normalized()
        return (self.position, rd)

    def orbit(mut self, azimuth_deg: Float32, elevation_deg: Float32, distance_m: Float32):
        var az = azimuth_deg * _DEG2RAD
        var el = max(Float32(-88.0), min(Float32(88.0), elevation_deg)) * _DEG2RAD
        var d = max(Float32(0.05), distance_m)
        var ce = cos(el)
        self.position = self.target + Vec3(sin(az) * ce * d, sin(el) * d, cos(az) * ce * d)


struct ScanMeasurement(Copyable, Movable):
    var id: String
    var kind: String
    var label: String
    var p0: Vec3
    var p1: Vec3
    var p2: Vec3
    var distance_m: Float32
    var angle_deg: Float32

    def __init__(
        out self,
        id: String = "",
        kind: String = "distance",
        label: String = "",
        p0: Vec3 = Vec3(),
        p1: Vec3 = Vec3(),
        p2: Vec3 = Vec3(),
        distance_m: Float32 = Float32(0.0),
        angle_deg: Float32 = Float32(0.0),
    ):
        self.id = id
        self.kind = kind
        self.label = label
        self.p0 = p0
        self.p1 = p1
        self.p2 = p2
        self.distance_m = distance_m
        self.angle_deg = angle_deg

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.kind = copy.kind
        self.label = copy.label
        self.p0 = copy.p0
        self.p1 = copy.p1
        self.p2 = copy.p2
        self.distance_m = copy.distance_m
        self.angle_deg = copy.angle_deg


struct ScanRegion(Copyable, Movable):
    var id: String
    var name: String
    var mode: String
    var reason: String
    var volume_kind: String
    var center: Vec3
    var half_extents: Vec3
    var radius: Float32
    var point_indices: List[Int]

    def __init__(
        out self,
        id: String = "region_0",
        name: String = "region",
        mode: String = "inspect",
        reason: String = "",
        volume_kind: String = "aabb",
        center: Vec3 = Vec3(),
        half_extents: Vec3 = Vec3(0.5, 0.5, 0.5),
        radius: Float32 = Float32(0.5),
    ):
        self.id = id
        self.name = name
        self.mode = mode
        self.reason = reason
        self.volume_kind = volume_kind
        self.center = center
        self.half_extents = half_extents
        self.radius = radius
        self.point_indices = List[Int]()

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.name = copy.name
        self.mode = copy.mode
        self.reason = copy.reason
        self.volume_kind = copy.volume_kind
        self.center = copy.center
        self.half_extents = copy.half_extents
        self.radius = copy.radius
        self.point_indices = copy.point_indices.copy()


struct ScanObject(Copyable, Movable):
    var id: String
    var name: String
    var object_class: String
    var visible: Bool
    var region_ids: List[String]
    var solid_indices: List[Int]

    def __init__(
        out self,
        id: String = "obj_0",
        name: String = "part",
        object_class: String = "structural",
    ):
        self.id = id
        self.name = name
        self.object_class = object_class
        self.visible = True
        self.region_ids = List[String]()
        self.solid_indices = List[Int]()

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.name = copy.name
        self.object_class = copy.object_class
        self.visible = copy.visible
        self.region_ids = copy.region_ids.copy()
        self.solid_indices = copy.solid_indices.copy()


# ---------------------------------------------------------------------------
# Fitted Primitives & QA Metrics
# ---------------------------------------------------------------------------


struct FittedObb(Copyable, Movable):
    var ok: Bool
    var center: Vec3
    var axis_x: Vec3
    var axis_y: Vec3
    var axis_z: Vec3
    var half_extents: Vec3
    var volume_m3: Float32
    var rms_m: Float32
    var point_count: Int

    def __init__(out self):
        self.ok = False
        self.center = Vec3()
        self.axis_x = Vec3(1.0, 0.0, 0.0)
        self.axis_y = Vec3(0.0, 1.0, 0.0)
        self.axis_z = Vec3(0.0, 0.0, 1.0)
        self.half_extents = Vec3(0.5, 0.5, 0.5)
        self.volume_m3 = Float32(0.0)
        self.rms_m = Float32(0.0)
        self.point_count = 0

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.center = copy.center
        self.axis_x = copy.axis_x
        self.axis_y = copy.axis_y
        self.axis_z = copy.axis_z
        self.half_extents = copy.half_extents
        self.volume_m3 = copy.volume_m3
        self.rms_m = copy.rms_m
        self.point_count = copy.point_count

    def to_brep_solid(self, name: String = "FittedOBB") -> BRepSolid:
        var sx = max(Float32(1e-3), self.half_extents.x * Float32(2.0))
        var sy = max(Float32(1e-3), self.half_extents.y * Float32(2.0))
        var sz = max(Float32(1e-3), self.half_extents.z * Float32(2.0))
        var local_box = brep_box(sx, sy, sz, Vec3(), name)
        var q = _quat_from_basis(self.axis_x, self.axis_y, self.axis_z)
        return brep_transformed(local_box, self.center, q)


struct FittedPlane(Copyable, Movable):
    var ok: Bool
    var origin: Vec3
    var normal: Vec3
    var u_axis: Vec3
    var v_axis: Vec3
    var min_u: Float32
    var max_u: Float32
    var min_v: Float32
    var max_v: Float32
    var inlier_count: Int
    var inlier_fraction: Float32
    var rms_m: Float32

    def __init__(out self):
        self.ok = False
        self.origin = Vec3()
        self.normal = Vec3(0.0, 1.0, 0.0)
        self.u_axis = Vec3(1.0, 0.0, 0.0)
        self.v_axis = Vec3(0.0, 0.0, 1.0)
        self.min_u = Float32(0.0)
        self.max_u = Float32(0.0)
        self.min_v = Float32(0.0)
        self.max_v = Float32(0.0)
        self.inlier_count = 0
        self.inlier_fraction = Float32(0.0)
        self.rms_m = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.origin = copy.origin
        self.normal = copy.normal
        self.u_axis = copy.u_axis
        self.v_axis = copy.v_axis
        self.min_u = copy.min_u
        self.max_u = copy.max_u
        self.min_v = copy.min_v
        self.max_v = copy.max_v
        self.inlier_count = copy.inlier_count
        self.inlier_fraction = copy.inlier_fraction
        self.rms_m = copy.rms_m

    def to_brep_slab(self, name: String = "FittedPlaneSlab", thickness_m: Float32 = Float32(0.04)) -> BRepSolid:
        var width = max(Float32(0.01), self.max_u - self.min_u)
        var depth = max(Float32(0.01), self.max_v - self.min_v)
        var thick = max(Float32(0.002), thickness_m)
        var mid_u = (self.min_u + self.max_u) * Float32(0.5)
        var mid_v = (self.min_v + self.max_v) * Float32(0.5)
        var world_center = self.origin + self.u_axis * mid_u + self.v_axis * mid_v - self.normal * (thick * Float32(0.5))
        var local_slab = brep_box(width, thick, depth, Vec3(), name)
        var q = _quat_from_basis(self.u_axis, self.normal, self.v_axis)
        return brep_transformed(local_slab, world_center, q)


struct FittedCylinder(Copyable, Movable):
    var ok: Bool
    var center: Vec3
    var axis: Vec3
    var radius_m: Float32
    var height_m: Float32
    var inlier_count: Int
    var inlier_fraction: Float32
    var rms_m: Float32

    def __init__(out self):
        self.ok = False
        self.center = Vec3()
        self.axis = Vec3(0.0, 1.0, 0.0)
        self.radius_m = Float32(0.05)
        self.height_m = Float32(0.10)
        self.inlier_count = 0
        self.inlier_fraction = Float32(0.0)
        self.rms_m = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.center = copy.center
        self.axis = copy.axis
        self.radius_m = copy.radius_m
        self.height_m = copy.height_m
        self.inlier_count = copy.inlier_count
        self.inlier_fraction = copy.inlier_fraction
        self.rms_m = copy.rms_m

    def to_brep_solid(self, name: String = "FittedCylinder", segs: Int = 24) -> BRepSolid:
        var local_cyl = brep_cylinder_analytic(
            Float64(max(Float32(0.002), self.radius_m)),
            Float64(max(Float32(0.004), self.height_m)),
            max(12, segs),
            Vec3d(0.0, 0.0, 0.0),
            name,
        )
        var b = _orthonormal_basis_from_normal(self.axis)
        var q = _quat_from_basis(b[0], b[1], b[2])
        return brep_transformed(local_cyl, self.center, q)


struct FitEvaluationReport(Copyable, Movable):
    var ok: Bool
    var evaluated_points: Int
    var excluded_points: Int
    var cad_triangles: Int
    var tolerance_m: Float32
    var mean_error_m: Float32
    var rms_error_m: Float32
    var median_error_m: Float32
    var p95_error_m: Float32
    var max_error_m: Float32
    var inlier_fraction: Float32
    var cad_coverage_fraction: Float32
    var passed: Bool

    def __init__(out self):
        self.ok = False
        self.evaluated_points = 0
        self.excluded_points = 0
        self.cad_triangles = 0
        self.tolerance_m = Float32(0.05)
        self.mean_error_m = Float32(0.0)
        self.rms_error_m = Float32(0.0)
        self.median_error_m = Float32(0.0)
        self.p95_error_m = Float32(0.0)
        self.max_error_m = Float32(0.0)
        self.inlier_fraction = Float32(0.0)
        self.cad_coverage_fraction = Float32(0.0)
        self.passed = False

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.evaluated_points = copy.evaluated_points
        self.excluded_points = copy.excluded_points
        self.cad_triangles = copy.cad_triangles
        self.tolerance_m = copy.tolerance_m
        self.mean_error_m = copy.mean_error_m
        self.rms_error_m = copy.rms_error_m
        self.median_error_m = copy.median_error_m
        self.p95_error_m = copy.p95_error_m
        self.max_error_m = copy.max_error_m
        self.inlier_fraction = copy.inlier_fraction
        self.cad_coverage_fraction = copy.cad_coverage_fraction
        self.passed = copy.passed


struct RegistrationQaMetrics(Copyable, Movable):
    var width: Int
    var height: Int
    var cloud_pixels: Int
    var cad_pixels: Int
    var intersection_pixels: Int
    var union_pixels: Int
    var silhouette_iou: Float32
    var cad_support: Float32
    var cloud_coverage: Float32
    var centroid_offset_px: Float32
    var area_ratio: Float32
    var passed: Bool

    def __init__(out self):
        self.width = 0
        self.height = 0
        self.cloud_pixels = 0
        self.cad_pixels = 0
        self.intersection_pixels = 0
        self.union_pixels = 0
        self.silhouette_iou = Float32(0.0)
        self.cad_support = Float32(0.0)
        self.cloud_coverage = Float32(0.0)
        self.centroid_offset_px = Float32(0.0)
        self.area_ratio = Float32(0.0)
        self.passed = False

    def __init__(out self, *, copy: Self):
        self.width = copy.width
        self.height = copy.height
        self.cloud_pixels = copy.cloud_pixels
        self.cad_pixels = copy.cad_pixels
        self.intersection_pixels = copy.intersection_pixels
        self.union_pixels = copy.union_pixels
        self.silhouette_iou = copy.silhouette_iou
        self.cad_support = copy.cad_support
        self.cloud_coverage = copy.cloud_coverage
        self.centroid_offset_px = copy.centroid_offset_px
        self.area_ratio = copy.area_ratio
        self.passed = copy.passed


# ---------------------------------------------------------------------------
# Pure-Mojo Geometric Fitting Algorithms
# ---------------------------------------------------------------------------


def fit_minimum_obb(cloud: PointCloud, indices: List[Int]) -> FittedObb:
    """Fits a minimum oriented bounding box via 3x3 PCA Jacobi + 2D angular calipers refinement."""
    var res = FittedObb()
    var n = len(indices)
    if n < 4:
        return res^

    var sx = Float64(0.0)
    var sy = Float64(0.0)
    var sz = Float64(0.0)
    for i in range(n):
        var p = cloud.positions[indices[i]]
        sx += Float64(p.x)
        sy += Float64(p.y)
        sz += Float64(p.z)
    var inv = 1.0 / Float64(n)
    var mean = Vec3(Float32(sx * inv), Float32(sy * inv), Float32(sz * inv))

    var c00 = 0.0
    var c01 = 0.0
    var c02 = 0.0
    var c11 = 0.0
    var c12 = 0.0
    var c22 = 0.0
    for i in range(n):
        var d = cloud.positions[indices[i]] - mean
        var dx = Float64(d.x)
        var dy = Float64(d.y)
        var dz = Float64(d.z)
        c00 += dx * dx
        c01 += dx * dy
        c02 += dx * dz
        c11 += dy * dy
        c12 += dy * dz
        c22 += dz * dz
    c00 *= inv
    c01 *= inv
    c02 *= inv
    c11 *= inv
    c12 *= inv
    c22 *= inv

    var eig = _jacobi_eigen_3x3(c00, c01, c02, c11, c12, c22)
    var rx = eig[1]
    var ry = eig[2]
    var rz = rx.cross(ry).normalized()

    # Helper inline check: compare PCA basis against world axis-aligned basis first
    var best_vol = Float32(1e30)
    var best_rx = rx
    var best_ry = ry
    var best_rz = rz
    for cand in range(2):
        var cx = rx if cand == 0 else Vec3(1.0, 0.0, 0.0)
        var cy = ry if cand == 0 else Vec3(0.0, 1.0, 0.0)
        var cz = rz if cand == 0 else Vec3(0.0, 0.0, 1.0)
        var lo_c = Vec3(1e30, 1e30, 1e30)
        var hi_c = Vec3(-1e30, -1e30, -1e30)
        for i in range(n):
            var d = cloud.positions[indices[i]] - mean
            var px = d.dot(cx)
            var py = d.dot(cy)
            var pz = d.dot(cz)
            lo_c = Vec3(min(lo_c.x, px), min(lo_c.y, py), min(lo_c.z, pz))
            hi_c = Vec3(max(hi_c.x, px), max(hi_c.y, py), max(hi_c.z, pz))
        var vol = (hi_c.x - lo_c.x) * (hi_c.y - lo_c.y) * (hi_c.z - lo_c.z)
        if vol < best_vol:
            best_vol = vol
            best_rx = cx
            best_ry = cy
            best_rz = cz
    rx = best_rx
    ry = best_ry
    rz = best_rz

    # 3-plane rotating-calipers angular refinement minimizing projected bounding area in each principal plane
    for _pass in range(2):
        for plane in range(3):
            var u0 = rx if plane == 0 else (ry if plane == 1 else rz)
            var v0 = ry if plane == 0 else (rz if plane == 1 else rx)
            var best_ang = Float32(0.0)
            var best_area = Float32(1e30)
            for step in range(36):
                var ang = (_PI * Float32(0.5)) * Float32(step) / Float32(36.0)
                var ca = cos(ang)
                var sa = sin(ang)
                var tu = (u0 * ca + v0 * sa).normalized()
                var tv = (v0 * ca - u0 * sa).normalized()
                var lo_u = Float32(1e30)
                var hi_u = Float32(-1e30)
                var lo_v = Float32(1e30)
                var hi_v = Float32(-1e30)
                for i in range(n):
                    var d = cloud.positions[indices[i]] - mean
                    var pu = d.dot(tu)
                    var pv = d.dot(tv)
                    lo_u = min(lo_u, pu)
                    hi_u = max(hi_u, pu)
                    lo_v = min(lo_v, pv)
                    hi_v = max(hi_v, pv)
                var area = (hi_u - lo_u) * (hi_v - lo_v)
                if area < best_area:
                    best_area = area
                    best_ang = ang
            var ca = cos(best_ang)
            var sa = sin(best_ang)
            var nu = (u0 * ca + v0 * sa).normalized()
            var nv = (v0 * ca - u0 * sa).normalized()
            if plane == 0:
                rx = nu
                ry = nv
                rz = rx.cross(ry).normalized()
            elif plane == 1:
                ry = nu
                rz = nv
                rx = ry.cross(rz).normalized()
            else:
                rz = nu
                rx = nv
                ry = rz.cross(rx).normalized()

    var lo = Vec3(1e30, 1e30, 1e30)
    var hi = Vec3(-1e30, -1e30, -1e30)
    for i in range(n):
        var d = cloud.positions[indices[i]] - mean
        var px = d.dot(rx)
        var py = d.dot(ry)
        var pz = d.dot(rz)
        lo = Vec3(min(lo.x, px), min(lo.y, py), min(lo.z, pz))
        hi = Vec3(max(hi.x, px), max(hi.y, py), max(hi.z, pz))

    var mid = (lo + hi) * Float32(0.5)
    var he = (hi - lo) * Float32(0.5)
    he = Vec3(max(Float32(1e-3), he.x), max(Float32(1e-3), he.y), max(Float32(1e-3), he.z))
    var center = mean + rx * mid.x + ry * mid.y + rz * mid.z

    # Compute RMS distance of points to the OBB boundary surface
    var sq_sum = Float64(0.0)
    for i in range(n):
        var d = cloud.positions[indices[i]] - center
        var lx = abs(d.dot(rx)) - he.x
        var ly = abs(d.dot(ry)) - he.y
        var lz = abs(d.dot(rz)) - he.z
        var sd: Float32
        if lx > Float32(0.0) or ly > Float32(0.0) or lz > Float32(0.0):
            var ox = max(Float32(0.0), lx)
            var oy = max(Float32(0.0), ly)
            var oz = max(Float32(0.0), lz)
            sd = sqrt(ox * ox + oy * oy + oz * oz)
        else:
            sd = abs(max(lx, max(ly, lz)))
        sq_sum += Float64(sd) * Float64(sd)

    res.ok = True
    res.center = center
    res.axis_x = rx
    res.axis_y = ry
    res.axis_z = rz
    res.half_extents = he
    res.volume_m3 = Float32(8.0) * he.x * he.y * he.z
    res.rms_m = Float32(sqrt(sq_sum * inv))
    res.point_count = n
    return res^


def fit_plane_surface(
    cloud: PointCloud,
    indices: List[Int],
    inlier_thresh_m: Float32 = Float32(0.025),
    ransac_iters: Int = 96,
) -> FittedPlane:
    """Fits the dominant planar surface via deterministic RANSAC + PCA normal refinement."""
    var res = FittedPlane()
    var n = len(indices)
    if n < 3:
        return res^

    var thresh = max(Float32(1e-4), inlier_thresh_m)
    var best_count = 0
    var best_p = cloud.positions[indices[0]]
    var best_n = Vec3(0.0, 1.0, 0.0)
    var rng = UInt64(982451653)

    for _ in range(max(12, ransac_iters)):
        rng = rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var i0 = Int(rng % UInt64(n))
        rng = rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var i1 = Int(rng % UInt64(n))
        rng = rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var i2 = Int(rng % UInt64(n))
        if i0 == i1 or i1 == i2 or i0 == i2:
            continue
        var p0 = cloud.positions[indices[i0]]
        var p1 = cloud.positions[indices[i1]]
        var p2 = cloud.positions[indices[i2]]
        var nrm = (p1 - p0).cross(p2 - p0)
        if nrm.length_squared() < Float32(1e-8):
            continue
        nrm = nrm.normalized()
        var cnt = 0
        for k in range(n):
            var dist = abs((cloud.positions[indices[k]] - p0).dot(nrm))
            if dist <= thresh:
                cnt += 1
        if cnt > best_count:
            best_count = cnt
            best_p = p0
            best_n = nrm

    if best_count < 3:
        return res^

    # Gather inliers and refine with PCA smallest eigenvector
    var inliers = List[Int](capacity=best_count)
    var sx = 0.0
    var sy = 0.0
    var sz = 0.0
    for k in range(n):
        var pid = indices[k]
        if abs((cloud.positions[pid] - best_p).dot(best_n)) <= thresh:
            inliers.append(pid)
            var p = cloud.positions[pid]
            sx += Float64(p.x)
            sy += Float64(p.y)
            sz += Float64(p.z)

    var m = len(inliers)
    if m < 3:
        return res^
    var inv = 1.0 / Float64(m)
    var mean = Vec3(Float32(sx * inv), Float32(sy * inv), Float32(sz * inv))

    var c00 = 0.0
    var c01 = 0.0
    var c02 = 0.0
    var c11 = 0.0
    var c12 = 0.0
    var c22 = 0.0
    for k in range(m):
        var d = cloud.positions[inliers[k]] - mean
        var dx = Float64(d.x)
        var dy = Float64(d.y)
        var dz = Float64(d.z)
        c00 += dx * dx
        c01 += dx * dy
        c02 += dx * dz
        c11 += dy * dy
        c12 += dy * dz
        c22 += dz * dz
    var eig = _jacobi_eigen_3x3(c00 * inv, c01 * inv, c02 * inv, c11 * inv, c12 * inv, c22 * inv)
    var u_ax = eig[1]
    var v_ax = eig[2]
    var n_ref = eig[3]
    if n_ref.dot(best_n) < Float32(0.0):
        n_ref = n_ref * Float32(-1.0)
        v_ax = v_ax * Float32(-1.0)

    var lo_u = Float32(1e30)
    var hi_u = Float32(-1e30)
    var lo_v = Float32(1e30)
    var hi_v = Float32(-1e30)
    var sq_err = 0.0
    for k in range(m):
        var d = cloud.positions[inliers[k]] - mean
        var pu = d.dot(u_ax)
        var pv = d.dot(v_ax)
        var pn = d.dot(n_ref)
        lo_u = min(lo_u, pu)
        hi_u = max(hi_u, pu)
        lo_v = min(lo_v, pv)
        hi_v = max(hi_v, pv)
        sq_err += Float64(pn) * Float64(pn)

    res.ok = True
    res.origin = mean
    res.normal = n_ref
    res.u_axis = u_ax
    res.v_axis = v_ax
    res.min_u = lo_u
    res.max_u = hi_u
    res.min_v = lo_v
    res.max_v = hi_v
    res.inlier_count = m
    res.inlier_fraction = Float32(m) / Float32(n)
    res.rms_m = Float32(sqrt(sq_err * inv))
    return res^


def _fit_circle_2d_kasa(xs: List[Float64], ys: List[Float64]) -> Tuple[Bool, Float64, Float64, Float64]:
    """Algebraic Kasa 2D circle least-squares fit returning `(ok, cx, cy, radius)`."""
    var n = len(xs)
    if n < 3:
        return (False, 0.0, 0.0, 0.0)
    var mx = 0.0
    var my = 0.0
    for i in range(n):
        mx += xs[i]
        my += ys[i]
    mx /= Float64(n)
    my /= Float64(n)

    var suu = 0.0
    var suv = 0.0
    var svv = 0.0
    var suuu = 0.0
    var svvv = 0.0
    var suvv = 0.0
    var svuu = 0.0
    for i in range(n):
        var u = xs[i] - mx
        var v = ys[i] - my
        var u2 = u * u
        var v2 = v * v
        suu += u2
        suv += u * v
        svv += v2
        suuu += u2 * u
        svvv += v2 * v
        suvv += u * v2
        svuu += v * u2

    var det = suu * svv - suv * suv
    if abs(det) < 1e-12:
        return (False, mx, my, 0.0)
    var b1 = 0.5 * (suuu + suvv)
    var b2 = 0.5 * (svvv + svuu)
    var uc = (b1 * svv - b2 * suv) / det
    var vc = (suu * b2 - suv * b1) / det
    var r2 = uc * uc + vc * vc + (suu + svv) / Float64(n)
    if r2 <= 1e-12:
        return (False, mx, my, 0.0)
    return (True, mx + uc, my + vc, sqrt(r2))


def fit_cylinder_surface(
    cloud: PointCloud,
    indices: List[Int],
    inlier_thresh_m: Float32 = Float32(0.015),
    axis_hint: Vec3 = Vec3(),
) -> FittedCylinder:
    """Fits an analytic cylinder via PCA / normal-cross axis estimation + Kasa 2D circle fit."""
    var res = FittedCylinder()
    var n = len(indices)
    if n < 8:
        return res^

    var sx = 0.0
    var sy = 0.0
    var sz = 0.0
    for i in range(n):
        var p = cloud.positions[indices[i]]
        sx += Float64(p.x)
        sy += Float64(p.y)
        sz += Float64(p.z)
    var inv = 1.0 / Float64(n)
    var mean = Vec3(Float32(sx * inv), Float32(sy * inv), Float32(sz * inv))

    var axis = axis_hint.normalized()
    if axis.length_squared() < Float32(0.5):
        # Estimate candidate axis from normals cross-products if normals exist, else largest PCA eigenvector
        var c00 = 0.0
        var c01 = 0.0
        var c02 = 0.0
        var c11 = 0.0
        var c12 = 0.0
        var c22 = 0.0
        if cloud.has_normals and len(cloud.normals) >= cloud.count():
            # For a cylinder, surface normals are perpendicular to the axis -> smallest eigenvector of normal covariance!
            for i in range(n):
                var nm = cloud.normals[indices[i]]
                var nx = Float64(nm.x)
                var ny = Float64(nm.y)
                var nz = Float64(nm.z)
                c00 += nx * nx
                c01 += nx * ny
                c02 += nx * nz
                c11 += ny * ny
                c12 += ny * nz
                c22 += nz * nz
            var neig = _jacobi_eigen_3x3(c00 * inv, c01 * inv, c02 * inv, c11 * inv, c12 * inv, c22 * inv)
            axis = neig[3]
        else:
            for i in range(n):
                var d = cloud.positions[indices[i]] - mean
                var dx = Float64(d.x)
                var dy = Float64(d.y)
                var dz = Float64(d.z)
                c00 += dx * dx
                c01 += dx * dy
                c02 += dx * dz
                c11 += dy * dy
                c12 += dy * dz
                c22 += dz * dz
            var peig = _jacobi_eigen_3x3(c00 * inv, c01 * inv, c02 * inv, c11 * inv, c12 * inv, c22 * inv)
            axis = peig[1]

    var basis = _orthonormal_basis_from_normal(axis)
    var u_ax = basis[0]
    var ax = basis[1]
    var v_ax = basis[2]

    var xs = List[Float64](capacity=n)
    var ys = List[Float64](capacity=n)
    var lo_h = Float32(1e30)
    var hi_h = Float32(-1e30)
    for i in range(n):
        var d = cloud.positions[indices[i]] - mean
        xs.append(Float64(d.dot(u_ax)))
        ys.append(Float64(d.dot(v_ax)))
        var h = d.dot(ax)
        lo_h = min(lo_h, h)
        hi_h = max(hi_h, h)

    var cfit = _fit_circle_2d_kasa(xs, ys)
    if not cfit[0]:
        return res^
    var cu = Float32(cfit[1])
    var cv = Float32(cfit[2])
    var rad = Float32(cfit[3])
    var mid_h = (lo_h + hi_h) * Float32(0.5)
    var world_center = mean + u_ax * cu + v_ax * cv + ax * mid_h

    var thresh = max(Float32(1e-4), inlier_thresh_m)
    var inliers = 0
    var sq_sum = 0.0
    for i in range(n):
        var d = cloud.positions[indices[i]] - world_center
        var du = d.dot(u_ax)
        var dv = d.dot(v_ax)
        var r_obs = sqrt(du * du + dv * dv)
        var err = abs(r_obs - rad)
        if err <= thresh:
            inliers += 1
        sq_sum += Float64(err) * Float64(err)

    res.ok = True
    res.center = world_center
    res.axis = ax
    res.radius_m = rad
    res.height_m = max(Float32(0.005), hi_h - lo_h)
    res.inlier_count = inliers
    res.inlier_fraction = Float32(inliers) / Float32(n)
    res.rms_m = Float32(sqrt(sq_sum * inv))
    return res^


# ---------------------------------------------------------------------------
# Pure-Mojo Z-Buffered Scan/CAD Inspection Rasterizer
# ---------------------------------------------------------------------------


def _project_point(
    drone: ScanDrone,
    right: Vec3,
    cam_up: Vec3,
    fwd: Vec3,
    p: Vec3,
    width: Int,
    height: Int,
    orthographic: Bool,
) -> Tuple[Bool, Float32, Float32, Float32]:
    var rel = p - drone.position
    var z = rel.dot(fwd)
    if z <= Float32(0.02):
        return (False, Float32(0.0), Float32(0.0), z)
    var x = rel.dot(right)
    var y = rel.dot(cam_up)
    var aspect = Float32(width) / Float32(max(1, height))
    var ndc_x: Float32
    var ndc_y: Float32
    if orthographic:
        var half_h = drone.ortho_half_height
        var half_w = half_h * aspect
        ndc_x = x / max(Float32(1e-5), half_w)
        ndc_y = y / max(Float32(1e-5), half_h)
    else:
        var half_tan = tan(drone.fov_deg * Float32(0.5) * _DEG2RAD)
        ndc_x = x / (z * half_tan * aspect)
        ndc_y = y / (z * half_tan)
    var sx = (ndc_x * Float32(0.5) + Float32(0.5)) * Float32(width)
    var sy = (Float32(0.5) - ndc_y * Float32(0.5)) * Float32(height)
    return (True, sx, sy, z)


def _draw_line_2d(
    mut pixels: List[UInt32],
    width: Int,
    height: Int,
    x0: Int,
    y0: Int,
    x1: Int,
    y1: Int,
    color: UInt32,
):
    var dx = abs(x1 - x0)
    var sx = 1 if x0 < x1 else -1
    var dy = -abs(y1 - y0)
    var sy = 1 if y0 < y1 else -1
    var err = dx + dy
    var cx = x0
    var cy = y0
    for _ in range(max(width, height) * 2 + 4):
        if cx >= 0 and cx < width and cy >= 0 and cy < height:
            pixels[cy * width + cx] = color
        if cx == x1 and cy == y1:
            break
        var e2 = 2 * err
        if e2 >= dy:
            err += dy
            cx += sx
        if e2 <= dx:
            err += dx
            cy += sy


def _rasterize_cad_mesh(
    mut pixels: List[UInt32],
    mut zbuf: List[Float32],
    width: Int,
    height: Int,
    drone: ScanDrone,
    orthographic: Bool,
    mesh: NativeMesh,
    tint: Vec3,
    alpha: Float32,
):
    var b = drone.basis()
    var right = b[0]
    var cam_up = b[1]
    var fwd = b[2]
    var light_dir = Vec3(0.45, 0.78, 0.42).normalized()
    var n_verts = len(mesh.positions) // 3
    var n_tris = len(mesh.indices) // 3

    for t in range(n_tris):
        var i0 = mesh.indices[t * 3]
        var i1 = mesh.indices[t * 3 + 1]
        var i2 = mesh.indices[t * 3 + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
            continue
        var v0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var v1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var v2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var p0 = _project_point(drone, right, cam_up, fwd, v0, width, height, orthographic)
        var p1 = _project_point(drone, right, cam_up, fwd, v1, width, height, orthographic)
        var p2 = _project_point(drone, right, cam_up, fwd, v2, width, height, orthographic)
        if not p0[0] or not p1[0] or not p2[0]:
            continue

        var x0 = p0[1]
        var y0 = p0[2]
        var z0 = p0[3]
        var x1 = p1[1]
        var y1 = p1[2]
        var z1 = p1[3]
        var x2 = p2[1]
        var y2 = p2[2]
        var z2 = p2[3]

        var area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < Float32(1e-3):
            continue
        var inv_area = Float32(1.0) / area

        var min_x = max(0, Int(min(x0, min(x1, x2))))
        var max_x = min(width - 1, Int(max(x0, max(x1, x2))) + 1)
        var min_y = max(0, Int(min(y0, min(y1, y2))))
        var max_y = min(height - 1, Int(max(y0, max(y1, y2))) + 1)
        if min_x > max_x or min_y > max_y:
            continue

        var nrm = (v1 - v0).cross(v2 - v0).normalized()
        var ndotl = abs(nrm.dot(light_dir))
        var shade = Float32(0.32) + Float32(0.68) * ndotl
        var cr = Int(min(Float32(1.0), tint.x * shade) * Float32(255.0))
        var cg = Int(min(Float32(1.0), tint.y * shade) * Float32(255.0))
        var cb = Int(min(Float32(1.0), tint.z * shade) * Float32(255.0))

        for py in range(min_y, max_y + 1):
            var fy = Float32(py) + Float32(0.5)
            for px in range(min_x, max_x + 1):
                var fx = Float32(px) + Float32(0.5)
                var w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv_area
                var w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv_area
                var w2 = Float32(1.0) - w0 - w1
                if w0 < Float32(-1e-4) or w1 < Float32(-1e-4) or w2 < Float32(-1e-4):
                    continue
                var z = w0 * z0 + w1 * z1 + w2 * z2
                var idx = py * width + px
                if z < zbuf[idx]:
                    zbuf[idx] = z
                    if alpha >= Float32(0.99):
                        pixels[idx] = _pack_argb(cr, cg, cb)
                    else:
                        var dst = pixels[idx]
                        var dr = Int((dst >> UInt32(16)) & UInt32(0xFF))
                        var dg = Int((dst >> UInt32(8)) & UInt32(0xFF))
                        var db = Int(dst & UInt32(0xFF))
                        var mr = Int(Float32(dr) * (Float32(1.0) - alpha) + Float32(cr) * alpha)
                        var mg = Int(Float32(dg) * (Float32(1.0) - alpha) + Float32(cg) * alpha)
                        var mb = Int(Float32(db) * (Float32(1.0) - alpha) + Float32(cb) * alpha)
                        pixels[idx] = _pack_argb(mr, mg, mb)


# ---------------------------------------------------------------------------
# Stateful Scan-to-CAD Session Resource (`ScanCadSession`)
# ---------------------------------------------------------------------------


struct ScanCadSession(Resource, Copyable, Movable):
    """Live Scan-to-CAD Drone Harness session stored as a Flint ECS/Studio `Resource`."""

    comptime RESOURCE_ID: UInt64 = UInt64(0x5343414E_43414431)

    var cloud: PointCloud
    var grid: PointCloudGrid
    var drones: List[ScanDrone]
    var active_drone_idx: Int
    var regions: List[ScanRegion]
    var measurements: List[ScanMeasurement]
    var solids: List[BRepSolid]
    var objects: List[ScanObject]
    var excluded_mask: List[Bool]
    var model_revision: Int
    var last_fit: FitEvaluationReport
    var last_reg_qa: RegistrationQaMetrics
    var source_path: String

    def __init__(out self):
        self.cloud = PointCloud("empty")
        self.grid = PointCloudGrid()
        self.drones = List[ScanDrone]()
        self.drones.append(ScanDrone("drone_0"))
        self.active_drone_idx = 0
        self.regions = List[ScanRegion]()
        self.measurements = List[ScanMeasurement]()
        self.solids = List[BRepSolid]()
        self.objects = List[ScanObject]()
        self.excluded_mask = List[Bool]()
        self.model_revision = 0
        self.last_fit = FitEvaluationReport()
        self.last_reg_qa = RegistrationQaMetrics()
        self.source_path = ""

    def __init__(out self, *, copy: Self):
        self.cloud = copy.cloud.copy()
        self.grid = copy.grid.copy()
        self.drones = List[ScanDrone]()
        for i in range(len(copy.drones)):
            self.drones.append(copy.drones[i].copy())
        self.active_drone_idx = copy.active_drone_idx
        self.regions = List[ScanRegion]()
        for i in range(len(copy.regions)):
            self.regions.append(copy.regions[i].copy())
        self.measurements = List[ScanMeasurement]()
        for i in range(len(copy.measurements)):
            self.measurements.append(copy.measurements[i].copy())
        self.solids = List[BRepSolid]()
        for i in range(len(copy.solids)):
            self.solids.append(copy.solids[i].copy())
        self.objects = List[ScanObject]()
        for i in range(len(copy.objects)):
            self.objects.append(copy.objects[i].copy())
        self.excluded_mask = copy.excluded_mask.copy()
        self.model_revision = copy.model_revision
        self.last_fit = copy.last_fit.copy()
        self.last_reg_qa = copy.last_reg_qa.copy()
        self.source_path = copy.source_path

    def load_cloud(mut self, var cloud: PointCloud, source_path: String = ""):
        self.cloud = cloud^
        self.cloud.recompute_bounds()
        self.grid = PointCloudGrid.build(self.cloud)
        self.source_path = source_path
        self.regions.clear()
        self.measurements.clear()
        self.solids.clear()
        self.objects.clear()
        self.excluded_mask = List[Bool](length=self.cloud.count(), fill=False)
        self.model_revision += 1
        self.last_fit = FitEvaluationReport()
        self.last_reg_qa = RegistrationQaMetrics()

        # Frame default drone cleanly around the scan bounds
        var c = self.cloud.centroid
        var diag = max(Float32(0.5), self.cloud.diagonal_length())
        var d0 = ScanDrone(
            id="drone_0",
            position=c + Vec3(diag * Float32(0.85), diag * Float32(0.55), diag * Float32(0.95)),
            target=c,
            fov_deg=Float32(55.0),
            ortho_half_height=diag * Float32(0.55),
        )
        self.drones.clear()
        self.drones.append(d0^)
        self.active_drone_idx = 0

    def load_demo(mut self, demo_name: String = "gabled_building"):
        var c = demo_scan_by_name(demo_name)
        self.load_cloud(c^, "demo:" + demo_name)

    def active_drone(self) -> ScanDrone:
        if len(self.drones) == 0:
            return ScanDrone("drone_0")
        var idx = max(0, min(len(self.drones) - 1, self.active_drone_idx))
        return self.drones[idx].copy()

    def ensure_drone(mut self, drone_id: String) -> Int:
        for i in range(len(self.drones)):
            if self.drones[i].id == drone_id:
                self.active_drone_idx = i
                return i
        var base = self.active_drone()
        base.id = drone_id
        self.drones.append(base^)
        self.active_drone_idx = len(self.drones) - 1
        return self.active_drone_idx

    def move_drone(
        mut self,
        drone_id: String,
        position: Vec3,
        target: Vec3,
        fov_deg: Float32 = Float32(-1.0),
        ortho_half_height: Float32 = Float32(-1.0),
    ):
        var idx = self.ensure_drone(drone_id)
        self.drones[idx].position = position
        self.drones[idx].target = target
        if fov_deg > Float32(0.0):
            self.drones[idx].fov_deg = max(Float32(10.0), min(Float32(120.0), fov_deg))
        if ortho_half_height > Float32(0.0):
            self.drones[idx].ortho_half_height = max(Float32(0.05), ortho_half_height)

    def set_ortho_preset(mut self, view: String, drone_id: String = "drone_0"):
        var idx = self.ensure_drone(drone_id)
        var c = self.cloud.centroid
        var diag = max(Float32(0.5), self.cloud.diagonal_length())
        var dist = diag * Float32(1.5)
        self.drones[idx].target = c
        self.drones[idx].ortho_half_height = diag * Float32(0.55)
        if view == "top" or view == "plan":
            self.drones[idx].position = c + Vec3(Float32(0.0), dist, Float32(0.001))
            self.drones[idx].up = Vec3(0.0, 0.0, -1.0)
        elif view == "front":
            self.drones[idx].position = c + Vec3(Float32(0.0), Float32(0.0), dist)
            self.drones[idx].up = Vec3(0.0, 1.0, 0.0)
        elif view == "side" or view == "right":
            self.drones[idx].position = c + Vec3(dist, Float32(0.0), Float32(0.0))
            self.drones[idx].up = Vec3(0.0, 1.0, 0.0)
        elif view == "left":
            self.drones[idx].position = c + Vec3(-dist, Float32(0.0), Float32(0.0))
            self.drones[idx].up = Vec3(0.0, 1.0, 0.0)
        elif view == "back":
            self.drones[idx].position = c + Vec3(Float32(0.0), Float32(0.0), -dist)
            self.drones[idx].up = Vec3(0.0, 1.0, 0.0)
        else:
            self.drones[idx].position = c + Vec3(diag * Float32(0.85), diag * Float32(0.55), diag * Float32(0.95))
            self.drones[idx].up = Vec3(0.0, 1.0, 0.0)

    def recompute_exclusion_mask(mut self):
        var n = self.cloud.count()
        self.excluded_mask = List[Bool](length=n, fill=False)
        for ri in range(len(self.regions)):
            ref reg = self.regions[ri]
            if reg.mode == "exclude":
                for pi in range(len(reg.point_indices)):
                    var pid = reg.point_indices[pi]
                    if pid >= 0 and pid < n:
                        self.excluded_mask[pid] = True

    def _upsert_region(mut self, var r: ScanRegion):
        var found = -1
        for i in range(len(self.regions)):
            if self.regions[i].id == r.id:
                found = i
                break
        if found >= 0:
            self.regions[found] = r^
        else:
            self.regions.append(r^)
        self.recompute_exclusion_mask()
        self.model_revision += 1

    def mark_region_aabb(
        mut self,
        id: String,
        name: String,
        lo: Vec3,
        hi: Vec3,
        mode: String = "inspect",
        reason: String = "",
    ) -> Int:
        var r = ScanRegion(
            id=id,
            name=name,
            mode=mode,
            reason=reason,
            volume_kind="aabb",
            center=(lo + hi) * Float32(0.5),
            half_extents=(hi - lo) * Float32(0.5),
        )
        r.point_indices = query_points_in_aabb(self.cloud, lo, hi)
        var cnt = len(r.point_indices)
        self._upsert_region(r^)
        return cnt

    def mark_region_sphere(
        mut self,
        id: String,
        name: String,
        center: Vec3,
        radius: Float32,
        mode: String = "inspect",
        reason: String = "",
    ) -> Int:
        var r = ScanRegion(
            id=id,
            name=name,
            mode=mode,
            reason=reason,
            volume_kind="sphere",
            center=center,
            radius=radius,
        )
        r.point_indices = query_points_in_sphere(self.cloud, center, radius)
        var cnt = len(r.point_indices)
        self._upsert_region(r^)
        return cnt

    def mark_region_indices(
        mut self,
        id: String,
        name: String,
        var indices: List[Int],
        mode: String = "inspect",
        reason: String = "",
    ) -> Int:
        var r = ScanRegion(
            id=id,
            name=name,
            mode=mode,
            reason=reason,
            volume_kind="indices",
        )
        var n = self.cloud.count()
        for i in range(len(indices)):
            if indices[i] >= 0 and indices[i] < n:
                r.point_indices.append(indices[i])
        var cnt = len(r.point_indices)
        self._upsert_region(r^)
        return cnt

    def active_point_indices(self, region_id: String = "") -> List[Int]:
        """Returns non-excluded point indices (either from `region_id` or the whole cloud)."""
        var out = List[Int]()
        var n = self.cloud.count()
        if region_id.byte_length() > 0:
            for ri in range(len(self.regions)):
                if self.regions[ri].id == region_id:
                    ref pts = self.regions[ri].point_indices
                    for i in range(len(pts)):
                        var pid = pts[i]
                        if pid >= 0 and pid < n and (pid >= len(self.excluded_mask) or not self.excluded_mask[pid]):
                            out.append(pid)
                    return out^
            return out^
        out.reserve(n)
        for i in range(n):
            if i >= len(self.excluded_mask) or not self.excluded_mask[i]:
                out.append(i)
        return out^

    def pick_from_drone(
        self,
        u_norm: Float32 = Float32(0.5),
        v_norm: Float32 = Float32(0.5),
        orthographic: Bool = False,
        aspect: Float32 = Float32(1.5),
        cone_tan: Float32 = Float32(0.035),
    ) -> PointPickHit:
        var d = self.active_drone()
        var ray = d.ray_for_uv(u_norm, v_norm, orthographic, aspect)
        return ray_pick_point_cloud(self.cloud, ray[0], ray[1], self.excluded_mask, cone_tan=cone_tan)

    def pick_ray(self, origin: Vec3, direction: Vec3, cone_tan: Float32 = Float32(0.035)) -> PointPickHit:
        return ray_pick_point_cloud(self.cloud, origin, direction, self.excluded_mask, cone_tan=cone_tan)

    def measure_distance(mut self, p0: Vec3, p1: Vec3, label: String = "") -> ScanMeasurement:
        var d = (p1 - p0).length()
        var mid = "meas_" + String(len(self.measurements))
        var m = ScanMeasurement(mid, "distance", label if label.byte_length() > 0 else mid, p0, p1, Vec3(), d, Float32(0.0))
        self.measurements.append(m.copy())
        return m^

    def measure_angle(mut self, p0: Vec3, vertex: Vec3, p2: Vec3, label: String = "") -> ScanMeasurement:
        var a = (p0 - vertex).normalized()
        var b = (p2 - vertex).normalized()
        var dp = max(Float32(-1.0), min(Float32(1.0), a.dot(b)))
        var ang = acos(dp) * _RAD2DEG
        var mid = "meas_" + String(len(self.measurements))
        var m = ScanMeasurement(mid, "angle", label if label.byte_length() > 0 else mid, p0, vertex, p2, Float32(0.0), ang)
        self.measurements.append(m.copy())
        return m^

    def add_solid(
        mut self,
        var solid: BRepSolid,
        object_name: String = "",
        object_class: String = "reconstructed",
        region_id: String = "",
    ) -> Int:
        var idx = len(self.solids)
        var sname = solid.name if solid.name.byte_length() > 0 else ("Part_" + String(idx))
        self.solids.append(solid^)
        var obj = ScanObject("obj_" + String(len(self.objects)), object_name if object_name.byte_length() > 0 else sname, object_class)
        obj.solid_indices.append(idx)
        if region_id.byte_length() > 0:
            obj.region_ids.append(region_id)
        self.objects.append(obj^)
        self.model_revision += 1
        return idx

    def fit_obb_region(
        mut self,
        region_id: String = "",
        commit_solid: Bool = True,
        name: String = "FittedOBB",
    ) -> Tuple[FittedObb, Int]:
        var idxs = self.active_point_indices(region_id)
        var fit = fit_minimum_obb(self.cloud, idxs)
        var sid = -1
        if fit.ok and commit_solid:
            sid = self.add_solid(fit.to_brep_solid(name), name, "obb", region_id)
        return (fit^, sid)

    def fit_plane_region(
        mut self,
        region_id: String = "",
        inlier_thresh_m: Float32 = Float32(0.025),
        ransac_iters: Int = 96,
        thickness_m: Float32 = Float32(0.04),
        commit_solid: Bool = True,
        name: String = "FittedPlane",
    ) -> Tuple[FittedPlane, Int]:
        var idxs = self.active_point_indices(region_id)
        var fit = fit_plane_surface(self.cloud, idxs, inlier_thresh_m, ransac_iters)
        var sid = -1
        if fit.ok and commit_solid:
            sid = self.add_solid(fit.to_brep_slab(name, thickness_m), name, "plane_slab", region_id)
        return (fit^, sid)

    def fit_cylinder_region(
        mut self,
        region_id: String = "",
        inlier_thresh_m: Float32 = Float32(0.015),
        axis_hint: Vec3 = Vec3(),
        commit_solid: Bool = True,
        name: String = "FittedCylinder",
    ) -> Tuple[FittedCylinder, Int]:
        var idxs = self.active_point_indices(region_id)
        var fit = fit_cylinder_surface(self.cloud, idxs, inlier_thresh_m, axis_hint)
        var sid = -1
        if fit.ok and commit_solid:
            sid = self.add_solid(fit.to_brep_solid(name), name, "cylinder", region_id)
        return (fit^, sid)

    def add_slab_with_openings(
        mut self,
        outer_pts: List[Vec2],
        hole_loops: List[List[Vec2]],
        height_m: Float32,
        y_base: Float32 = Float32(0.0),
        name: String = "SlabWithOpenings",
    ) -> Int:
        var ow = Wire2D()
        for i in range(len(outer_pts)):
            ow.points.append(outer_pts[i])
        ow.ensure_ccw()
        var holes = List[Wire2D]()
        for hi in range(len(hole_loops)):
            var hw = Wire2D()
            for pi in range(len(hole_loops[hi])):
                hw.points.append(hole_loops[hi][pi])
            hw.ensure_cw()
            holes.append(hw^)
        var s = brep_extrude(ow, holes, height_m, y_base, name)
        return self.add_solid(s^, name, "slab_with_openings")

    def build_combined_cad_mesh(self) -> NativeMesh:
        var parts = List[NativeMesh]()
        for i in range(len(self.solids)):
            var m = brep_to_mesh(self.solids[i])
            if m.triangle_count() > 0:
                parts.append(m^)
        if len(parts) == 0:
            var empty = NativeMesh()
            empty.name = self.cloud.name + "_cad"
            return empty^
        if len(parts) == 1:
            parts[0].name = self.cloud.name + "_cad"
            return parts[0].copy()
        var merged = merge_meshes(parts)
        merged.name = self.cloud.name + "_cad"
        return merged^

    def evaluate_fit(
        mut self,
        tolerance_m: Float32 = Float32(0.05),
        region_id: String = "",
    ) -> FitEvaluationReport:
        """Evaluates active scan points against visible CAD solids using Flint's `Bvh8MeshCollider`."""
        var rep = FitEvaluationReport()
        rep.tolerance_m = max(Float32(1e-4), tolerance_m)
        var excluded_n = 0
        for i in range(len(self.excluded_mask)):
            if self.excluded_mask[i]:
                excluded_n += 1
        rep.excluded_points = excluded_n

        var cad_mesh = self.build_combined_cad_mesh()
        rep.cad_triangles = cad_mesh.triangle_count()
        if rep.cad_triangles == 0:
            self.last_fit = rep.copy()
            return rep^

        var pts = self.active_point_indices(region_id)
        if len(pts) == 0:
            self.last_fit = rep.copy()
            return rep^

        var bvh = _bvh_from_native_mesh(cad_mesh)
        var dists = List[Float32](capacity=len(pts))
        var sum_d = 0.0
        var sum_d2 = 0.0
        var max_d = Float32(0.0)
        var inliers = 0
        for i in range(len(pts)):
            var p = self.cloud.positions[pts[i]]
            var d = _nearest_on_bvh(bvh, p)[1]
            dists.append(d)
            sum_d += Float64(d)
            sum_d2 += Float64(d) * Float64(d)
            if d > max_d:
                max_d = d
            if d <= rep.tolerance_m:
                inliers += 1

        _sort_f32_inplace(dists)
        var m = len(dists)
        rep.ok = True
        rep.evaluated_points = m
        rep.mean_error_m = Float32(sum_d / Float64(m))
        rep.rms_error_m = Float32(sqrt(sum_d2 / Float64(m)))
        rep.median_error_m = dists[m // 2]
        rep.p95_error_m = dists[min(m - 1, (m * 95) // 100)]
        rep.max_error_m = max_d
        rep.inlier_fraction = Float32(inliers) / Float32(m)

        # CAD surface coverage: sample CAD mesh and check support against scan points
        var cad_samples = point_cloud_from_mesh(cad_mesh, min(512, max(64, rep.cad_triangles * 4)), seed=4242)
        var supported = 0
        for si in range(cad_samples.count()):
            var nr = self.grid.nearest_point(self.cloud, cad_samples.positions[si], self.excluded_mask, rep.tolerance_m * Float32(2.5))
            if nr[0] >= 0 and nr[1] <= rep.tolerance_m * Float32(2.0):
                supported += 1
        rep.cad_coverage_fraction = (
            Float32(supported) / Float32(cad_samples.count()) if cad_samples.count() > 0 else Float32(0.0)
        )
        rep.passed = rep.inlier_fraction >= Float32(0.80) and rep.rms_error_m <= rep.tolerance_m
        self.last_fit = rep.copy()
        return rep^

    def capture_view_argb(
        self,
        width: Int = 320,
        height: Int = 200,
        mode: String = "overlay",
        orthographic: Bool = False,
    ) -> List[UInt32]:
        var w = max(32, min(1024, width))
        var h = max(32, min(1024, height))
        var bg = _pack_argb(18, 21, 27)
        var pixels = List[UInt32](length=w * h, fill=bg)
        var zbuf = List[Float32](length=w * h, fill=Float32(1e30))

        if mode == "empty":
            return pixels^

        var drone = self.active_drone()
        var b = drone.basis()
        var right = b[0]
        var cam_up = b[1]
        var fwd = b[2]

        # Build region highlight lookup for inspect regions
        var highlighted = List[Bool](length=self.cloud.count(), fill=False)
        for ri in range(len(self.regions)):
            if self.regions[ri].mode == "inspect":
                ref pts = self.regions[ri].point_indices
                for pi in range(len(pts)):
                    var pid = pts[pi]
                    if pid >= 0 and pid < len(highlighted):
                        highlighted[pid] = True

        if mode == "cloud" or mode == "overlay":
            var splat_r = 1 if w <= 400 else 2
            for i in range(self.cloud.count()):
                if i < len(self.excluded_mask) and self.excluded_mask[i]:
                    continue
                var proj = _project_point(drone, right, cam_up, fwd, self.cloud.positions[i], w, h, orthographic)
                if not proj[0]:
                    continue
                var ix = Int(proj[1])
                var iy = Int(proj[2])
                var pz = proj[3]
                if ix < 0 or ix >= w or iy < 0 or iy >= h:
                    continue
                var col = self.cloud.colors[i] if i < len(self.cloud.colors) else Vec3(0.75, 0.78, 0.82)
                if highlighted[i]:
                    col = Vec3(0.98, 0.76, 0.24)
                var argb = _pack_argb(
                    Int(col.x * Float32(255.0)),
                    Int(col.y * Float32(255.0)),
                    Int(col.z * Float32(255.0)),
                )
                for dy in range(-splat_r, splat_r + 1):
                    var yy = iy + dy
                    if yy < 0 or yy >= h:
                        continue
                    for dx in range(-splat_r, splat_r + 1):
                        var xx = ix + dx
                        if xx < 0 or xx >= w:
                            continue
                        var idx = yy * w + xx
                        if pz < zbuf[idx]:
                            zbuf[idx] = pz
                            pixels[idx] = argb

        if mode == "cad" or mode == "overlay":
            var cad_mesh = self.build_combined_cad_mesh()
            if cad_mesh.triangle_count() > 0:
                var tint = Vec3(0.32, 0.78, 0.96) if mode == "overlay" else Vec3(0.78, 0.84, 0.90)
                var alpha = Float32(0.55) if mode == "overlay" else Float32(1.0)
                _rasterize_cad_mesh(pixels, zbuf, w, h, drone, orthographic, cad_mesh, tint, alpha)

        if mode == "overlay":
            var meas_col = _pack_argb(255, 96, 64)
            for mi in range(len(self.measurements)):
                ref m = self.measurements[mi]
                var q0 = _project_point(drone, right, cam_up, fwd, m.p0, w, h, orthographic)
                var q1 = _project_point(drone, right, cam_up, fwd, m.p1, w, h, orthographic)
                if q0[0] and q1[0]:
                    _draw_line_2d(pixels, w, h, Int(q0[1]), Int(q0[2]), Int(q1[1]), Int(q1[2]), meas_col)

        return pixels^

    def capture_view_png(
        self,
        out_path: String,
        width: Int = 320,
        height: Int = 200,
        mode: String = "overlay",
        orthographic: Bool = False,
    ) -> Bool:
        var parent = parent_directory(out_path)
        if parent.byte_length() > 0 and parent != ".":
            _ = make_dirs(parent)
        var pix = self.capture_view_argb(width, height, mode, orthographic)
        return write_png(out_path, pix, max(32, min(1024, width)), max(32, min(1024, height)))

    def evaluate_registration_qa(
        mut self,
        width: Int = 240,
        height: Int = 160,
        orthographic: Bool = False,
    ) -> RegistrationQaMetrics:
        """4-view silhouette registration QA (`empty`, `cloud`, `cad`, `overlay`) from active drone pose."""
        var w = max(32, min(1024, width))
        var h = max(32, min(1024, height))
        var empty_px = self.capture_view_argb(w, h, "empty", orthographic)
        var cloud_px = self.capture_view_argb(w, h, "cloud", orthographic)
        var cad_px = self.capture_view_argb(w, h, "cad", orthographic)

        var cloud_mask = List[Bool](length=w * h, fill=False)
        var cad_mask = List[Bool](length=w * h, fill=False)
        var cloud_n = 0
        var cad_n = 0
        var cx_cloud = 0.0
        var cy_cloud = 0.0
        var cx_cad = 0.0
        var cy_cad = 0.0
        for y in range(h):
            for x in range(w):
                var idx = y * w + x
                if cloud_px[idx] != empty_px[idx]:
                    cloud_mask[idx] = True
                    cloud_n += 1
                    cx_cloud += Float64(x)
                    cy_cloud += Float64(y)
                if cad_px[idx] != empty_px[idx]:
                    cad_mask[idx] = True
                    cad_n += 1
                    cx_cad += Float64(x)
                    cy_cad += Float64(y)

        # Dilate sparse point-cloud silhouette by 2 px so point splats compare fairly against solid CAD faces
        var cloud_dil = List[Bool](length=w * h, fill=False)
        for y in range(h):
            for x in range(w):
                if cloud_mask[y * w + x]:
                    for dy in range(-2, 3):
                        var yy = y + dy
                        if yy < 0 or yy >= h:
                            continue
                        for dx in range(-2, 3):
                            var xx = x + dx
                            if xx >= 0 and xx < w:
                                cloud_dil[yy * w + xx] = True

        var inter = 0
        var uni = 0
        var cad_in_cloud = 0
        var cloud_in_cad = 0
        for idx in range(w * h):
            var a = cloud_dil[idx]
            var b = cad_mask[idx]
            if a and b:
                inter += 1
            if a or b:
                uni += 1
            if b and a:
                cad_in_cloud += 1
            if cloud_mask[idx] and b:
                cloud_in_cad += 1

        var m = RegistrationQaMetrics()
        m.width = w
        m.height = h
        m.cloud_pixels = cloud_n
        m.cad_pixels = cad_n
        m.intersection_pixels = inter
        m.union_pixels = uni
        m.silhouette_iou = Float32(inter) / Float32(max(1, uni))
        m.cad_support = Float32(cad_in_cloud) / Float32(max(1, cad_n))
        m.cloud_coverage = Float32(cloud_in_cad) / Float32(max(1, cloud_n))
        if cloud_n > 0 and cad_n > 0:
            var dx = (cx_cloud / Float64(cloud_n)) - (cx_cad / Float64(cad_n))
            var dy = (cy_cloud / Float64(cloud_n)) - (cy_cad / Float64(cad_n))
            m.centroid_offset_px = Float32(sqrt(dx * dx + dy * dy))
            m.area_ratio = Float32(cad_n) / Float32(cloud_n)
        m.passed = cloud_n > 0 and cad_n > 0 and m.silhouette_iou >= Float32(0.35) and m.cad_support >= Float32(0.55)
        self.last_reg_qa = m.copy()
        return m^

    def build_brep_assembly(self, name: String = "FlintScanCadAssembly") -> BRepAssembly:
        var asm = BRepAssembly(name)
        for i in range(len(self.solids)):
            var s_idx = asm.add_solid(self.solids[i].copy())
            var inst_id = self.solids[i].name if self.solids[i].name.byte_length() > 0 else ("part_" + String(i))
            _ = asm.place_instance(inst_id, s_idx, Vec3(), Quat.identity())
        return asm^

    def export_step_text(
        self,
        units_mm: Bool = True,
        z_up: Bool = True,
        assembly_name: String = "FlintScanCadAssembly",
    ) -> String:
        var asm = self.build_brep_assembly(assembly_name)
        var cfg = StepExportConfig(
            STEP_UNIT_MM if units_mm else STEP_UNIT_M,
            STEP_UP_Z if z_up else STEP_UP_Y,
            assembly_name,
        )
        return export_brep_assembly_tree_step(asm, assembly_name, cfg)

    def export_step_file(
        self,
        out_path: String,
        units_mm: Bool = True,
        z_up: Bool = True,
        assembly_name: String = "FlintScanCadAssembly",
    ) -> Tuple[Bool, Int]:
        var text = self.export_step_text(units_mm, z_up, assembly_name)
        var ok = _write_text_file(out_path, text)
        return (ok, text.byte_length())

    def export_glb_file(self, out_path: String) -> Tuple[Bool, Int]:
        var mesh = self.build_combined_cad_mesh()
        if mesh.triangle_count() == 0:
            return (False, 0)
        var parent = parent_directory(out_path)
        if parent.byte_length() > 0 and parent != ".":
            _ = make_dirs(parent)
        var model = NativeModel()
        model.meshes.append(mesh.copy())
        var node = NativeNode()
        node.name = self.cloud.name + "_cad"
        node.mesh = 0
        model.nodes.append(node^)
        model.roots.append(0)
        var ok = write_native_glb(out_path, model)
        return (ok, mesh.triangle_count())

    def export_ortho_dxf_text(self, view: String = "top") -> String:
        """Exports a layered 2D orthographic DXF (`CAD-OUTLINE`, `CAD-MEASURE`, `SCAN-BOUNDS`) in millimetres."""
        var doc = DxfDocument(self.cloud.name + "_" + view, "mm")
        doc.ensure_layer("SCAN-BOUNDS", 8)
        doc.ensure_layer("CAD-OUTLINE", 7)
        doc.ensure_layer("CAD-MEASURE", 1)
        var s = Float32(1000.0)

        # Project scan AABB onto selected plane
        var lo = self.cloud.bounds_min
        var hi = self.cloud.bounds_max
        var bpts = List[Vec2]()
        if view == "front":
            bpts.append(Vec2(lo.x * s, lo.y * s))
            bpts.append(Vec2(hi.x * s, lo.y * s))
            bpts.append(Vec2(hi.x * s, hi.y * s))
            bpts.append(Vec2(lo.x * s, hi.y * s))
        elif view == "side":
            bpts.append(Vec2(lo.z * s, lo.y * s))
            bpts.append(Vec2(hi.z * s, lo.y * s))
            bpts.append(Vec2(hi.z * s, hi.y * s))
            bpts.append(Vec2(lo.z * s, hi.y * s))
        else:
            bpts.append(Vec2(lo.x * s, lo.z * s))
            bpts.append(Vec2(hi.x * s, lo.z * s))
            bpts.append(Vec2(hi.x * s, hi.z * s))
            bpts.append(Vec2(lo.x * s, hi.z * s))
        doc.add_polyline(bpts^, True, "SCAN-BOUNDS")

        # Project every B-Rep face outer loop onto the orthographic plane
        for si in range(len(self.solids)):
            ref sol = self.solids[si]
            for fi in range(len(sol.faces)):
                ref face = sol.faces[fi]
                var loop_pts = List[Vec2]()
                for vi in range(len(face.outer)):
                    var vid = face.outer[vi]
                    if vid < 0 or vid >= len(sol.vertices):
                        continue
                    var v = sol.vertices[vid]
                    if view == "front":
                        loop_pts.append(Vec2(v.x * s, v.y * s))
                    elif view == "side":
                        loop_pts.append(Vec2(v.z * s, v.y * s))
                    else:
                        loop_pts.append(Vec2(v.x * s, v.z * s))
                if len(loop_pts) >= 3:
                    doc.add_polyline(loop_pts^, True, "CAD-OUTLINE")

        # Add dimension lines for recorded distance measurements
        for mi in range(len(self.measurements)):
            ref m = self.measurements[mi]
            if m.kind != "distance":
                continue
            if view == "front":
                doc.add_dimension(m.p0.x * s, m.p0.y * s, m.p1.x * s, m.p1.y * s, m.label, "CAD-MEASURE")
            elif view == "side":
                doc.add_dimension(m.p0.z * s, m.p0.y * s, m.p1.z * s, m.p1.y * s, m.label, "CAD-MEASURE")
            else:
                doc.add_dimension(m.p0.x * s, m.p0.z * s, m.p1.x * s, m.p1.z * s, m.label, "CAD-MEASURE")

        return export_dxf(doc)

    def export_ortho_dxf_file(self, out_path: String, view: String = "top") -> Tuple[Bool, Int]:
        var text = self.export_ortho_dxf_text(view)
        var ok = _write_text_file(out_path, text)
        return (ok, text.byte_length())

    def state_summary_json(self) -> String:
        var d = self.active_drone()
        var excluded_n = 0
        for i in range(len(self.excluded_mask)):
            if self.excluded_mask[i]:
                excluded_n += 1
        var solids_json = String("[")
        for i in range(len(self.solids)):
            if i > 0:
                solids_json += ","
            var meas = brep_measure(self.solids[i])
            var val = brep_validate(self.solids[i])
            solids_json += (
                '{"index":' + String(i)
                + ',"name":' + json_quote(self.solids[i].name)
                + ',"faces":' + String(meas.face_count)
                + ',"volume_m3":' + String(Float64(meas.volume))
                + ',"watertight":' + ("true" if val.valid else "false") + "}"
            )
        solids_json += "]"

        var regions_json = String("[")
        for i in range(len(self.regions)):
            if i > 0:
                regions_json += ","
            ref r = self.regions[i]
            regions_json += (
                '{"id":' + json_quote(r.id)
                + ',"name":' + json_quote(r.name)
                + ',"mode":' + json_quote(r.mode)
                + ',"volume_kind":' + json_quote(r.volume_kind)
                + ',"point_count":' + String(len(r.point_indices)) + "}"
            )
        regions_json += "]"

        var meas_json = String("[")
        for i in range(len(self.measurements)):
            if i > 0:
                meas_json += ","
            ref m = self.measurements[i]
            meas_json += (
                '{"id":' + json_quote(m.id)
                + ',"kind":' + json_quote(m.kind)
                + ',"label":' + json_quote(m.label)
                + ',"distance_m":' + String(Float64(m.distance_m))
                + ',"angle_deg":' + String(Float64(m.angle_deg)) + "}"
            )
        meas_json += "]"

        return (
            '{"ok":true'
            + ',"scan_name":' + json_quote(self.cloud.name)
            + ',"source_path":' + json_quote(self.source_path)
            + ',"point_count":' + String(self.cloud.count())
            + ',"excluded_points":' + String(excluded_n)
            + ',"bounds_min":' + _fmt_vec3(self.cloud.bounds_min)
            + ',"bounds_max":' + _fmt_vec3(self.cloud.bounds_max)
            + ',"centroid":' + _fmt_vec3(self.cloud.centroid)
            + ',"model_revision":' + String(self.model_revision)
            + ',"active_drone":{"id":' + json_quote(d.id)
            + ',"position":' + _fmt_vec3(d.position)
            + ',"target":' + _fmt_vec3(d.target)
            + ',"fov_deg":' + String(Float64(d.fov_deg))
            + ',"ortho_half_height":' + String(Float64(d.ortho_half_height)) + "}"
            + ',"regions":' + regions_json
            + ',"measurements":' + meas_json
            + ',"solids":' + solids_json
            + ',"last_fit":{"ok":' + ("true" if self.last_fit.ok else "false")
            + ',"rms_error_m":' + String(Float64(self.last_fit.rms_error_m))
            + ',"p95_error_m":' + String(Float64(self.last_fit.p95_error_m))
            + ',"inlier_fraction":' + String(Float64(self.last_fit.inlier_fraction))
            + ',"cad_coverage_fraction":' + String(Float64(self.last_fit.cad_coverage_fraction))
            + ',"passed":' + ("true" if self.last_fit.passed else "false") + "}}"
        )
