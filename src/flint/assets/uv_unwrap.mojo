"""Automated LSCM UV Unwrapping, Chart Segmentation, Island Packing & MikkTSpace Tangents (`flint.assets.uv_unwrap`).

100% Pure Mojo 1.2 (clean-room Apache-2.0 implementation, zero external libraries):
  1. Dihedral / normal-clustered chart segmentation with seam-vertex splitting.
  2. Sparse Conjugate-Gradient Least Squares Conformal Maps (LSCM, Levy et al. 2002).
  3. Texel-density-normalized skyline atlas island packing into `[0, 1]^2` with gutter margin.
  4. MikkTSpace-consistent Gram-Schmidt tangent + handedness (`vec4`) generation.
"""
from std.collections import Dict, List
from std.math import abs, cos, max, min, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3


struct UvUnwrapConfig(Copyable, ImplicitlyCopyable, Movable):
    var crease_angle_deg: Float32
    var padding: Float32
    var cg_max_iters: Int
    var cg_tol: Float64
    var generate_tangents: Bool

    def __init__(
        out self,
        crease_angle_deg: Float32 = Float32(45.0),
        padding: Float32 = Float32(0.01),
        cg_max_iters: Int = 128,
        cg_tol: Float64 = 1.0e-6,
        generate_tangents: Bool = True,
    ):
        self.crease_angle_deg = crease_angle_deg
        self.padding = padding
        self.cg_max_iters = cg_max_iters
        self.cg_tol = cg_tol
        self.generate_tangents = generate_tangents


struct UvUnwrapResult(Copyable, Movable):
    var mesh: NativeMesh
    var chart_count: Int
    var seam_vertices_split: Int
    var packing_efficiency: Float32
    var max_conformal_error: Float32
    var out_of_bounds_uvs: Int

    def __init__(out self):
        self.mesh = NativeMesh()
        self.chart_count = 0
        self.seam_vertices_split = 0
        self.packing_efficiency = Float32(0.0)
        self.max_conformal_error = Float32(0.0)
        self.out_of_bounds_uvs = 0


@always_inline
def _edge_key(a: Int, b: Int) -> UInt64:
    var lo = a if a < b else b
    var hi = b if a < b else a
    return (UInt64(lo) << UInt64(32)) | UInt64(hi)


@always_inline
def _vpos(mesh: NativeMesh, vi: Int) -> Vec3:
    var b = vi * 3
    return Vec3(mesh.positions[b], mesh.positions[b + 1], mesh.positions[b + 2])


def _copy_mesh_meta(src: NativeMesh) -> NativeMesh:
    var out = NativeMesh()
    out.name = src.name
    out.material_name = src.material_name
    out.base_color = src.base_color
    out.roughness = src.roughness
    out.metallic = src.metallic
    out.clearcoat = src.clearcoat
    out.clearcoat_roughness = src.clearcoat_roughness
    out.alpha_mode = src.alpha_mode
    out.alpha_cutoff = src.alpha_cutoff
    out.double_sided = src.double_sided
    out.texture = src.texture
    out.normal_orm_texture = src.normal_orm_texture
    out.orm_texture = src.orm_texture
    out.occlusion_texture = src.occlusion_texture
    out.emissive_texture = src.emissive_texture
    out.emissive_color = src.emissive_color
    out.emissive_strength = src.emissive_strength
    out.specular_factor = src.specular_factor
    out.iridescence = src.iridescence
    out.iridescence_thickness_nm = src.iridescence_thickness_nm
    out.iridescence_ior = src.iridescence_ior
    out.sheen_color = src.sheen_color
    out.sheen_roughness = src.sheen_roughness
    out.skin = src.skin
    return out^


def _segment_charts(
    mesh: NativeMesh,
    tri_normals: List[Vec3],
    cos_thresh: Float32,
) -> List[List[Int]]:
    """Dihedral & normal-cone clustered chart segmentation."""
    var fc = len(mesh.indices) // 3
    var adj = List[List[Int]](capacity=fc)
    for _ in range(fc):
        adj.append(List[Int]())

    var edge_first_tri = Dict[UInt64, Int]()
    for f in range(fc):
        var i0 = mesh.indices[f * 3]
        var i1 = mesh.indices[f * 3 + 1]
        var i2 = mesh.indices[f * 3 + 2]
        var ks = [_edge_key(i0, i1), _edge_key(i1, i2), _edge_key(i2, i0)]
        for ei in range(3):
            var k = ks[ei]
            var prev = edge_first_tri.get(k)
            if prev:
                var pf = prev.value()
                if pf != f:
                    adj[f].append(pf)
                    adj[pf].append(f)
            else:
                edge_first_tri[k] = f

    var visited = List[Bool](length=fc, fill=False)
    var charts = List[List[Int]]()
    for seed in range(fc):
        if visited[seed]:
            continue
        var chart = List[Int]()
        var queue = List[Int]()
        queue.append(seed)
        visited[seed] = True
        var seed_n = tri_normals[seed]
        var qh = 0
        while qh < len(queue):
            var f = queue[qh]
            qh += 1
            chart.append(f)
            var nf = tri_normals[f]
            for ni in range(len(adj[f])):
                var nb = adj[f][ni]
                if visited[nb]:
                    continue
                var nnb = tri_normals[nb]
                # Require both local dihedral smoothness and chart normal-cone coherence
                # so closed curved surfaces split cleanly into flattenable disks.
                if nf.dot(nnb) >= cos_thresh and seed_n.dot(nnb) >= Float32(0.25):
                    visited[nb] = True
                    queue.append(nb)
        charts.append(chart^)
    return charts^


def _lscm_unwrap_chart(
    mesh: NativeMesh,
    chart_tris: List[Int],
    max_iters: Int,
    tol: Float64,
) -> Tuple[List[Int], List[Vec2], Float32, Float32]:
    """Sparse Conjugate-Gradient LSCM conformal flattening for one connected chart.

    Returns `(local_to_global_vert, local_uvs, surface_area_3d, conformal_error)`.
    """
    var g2l = Dict[Int, Int]()
    var l2g = List[Int]()
    var ltris = List[Int](capacity=len(chart_tris) * 3)
    var area3d = Float32(0.0)

    for ci in range(len(chart_tris)):
        var f = chart_tris[ci]
        for k in range(3):
            var gv = mesh.indices[f * 3 + k]
            var found = g2l.get(gv)
            var lv: Int
            if found:
                lv = found.value()
            else:
                lv = len(l2g)
                g2l[gv] = lv
                l2g.append(gv)
            ltris.append(lv)

    var nv = len(l2g)
    var nf = len(chart_tris)
    if nv < 3 or nf == 0:
        var empty_uv = List[Vec2](length=nv, fill=Vec2(0.0, 0.0))
        return (l2g^, empty_uv^, Float32(0.0), Float32(0.0))

    # Build chart-local vertex positions and pick two pinned vertices maximally far apart.
    var pos = List[Vec3](capacity=nv)
    var avg_n = Vec3(0.0, 0.0, 0.0)
    for i in range(nv):
        pos.append(_vpos(mesh, l2g[i]))
    for t in range(nf):
        var p0 = pos[ltris[t * 3]]
        var p1 = pos[ltris[t * 3 + 1]]
        var p2 = pos[ltris[t * 3 + 2]]
        var cr = (p1 - p0).cross(p2 - p0)
        area3d += cr.length() * Float32(0.5)
        avg_n = avg_n + cr

    # Project onto best-fit chart tangent plane as initial guess & pin selection
    var n_dir = avg_n.normalized() if avg_n.length_squared() > Float32(1.0e-10) else Vec3(0.0, 1.0, 0.0)
    var up_ref = Vec3(0.0, 1.0, 0.0) if abs(n_dir.y) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
    var t_u = up_ref.cross(n_dir).normalized()
    var t_v = n_dir.cross(t_u).normalized()

    var pin0 = 0
    var pin1 = 1
    var best_d2 = Float32(-1.0)
    for i in range(nv):
        var di = (pos[i] - pos[0]).length_squared()
        if di > best_d2:
            best_d2 = di
            pin0 = i
    best_d2 = Float32(-1.0)
    for i in range(nv):
        var di = (pos[i] - pos[pin0]).length_squared()
        if di > best_d2:
            best_d2 = di
            pin1 = i
    if pin1 == pin0:
        pin1 = (pin0 + 1) % nv

    # Initial planar UVs
    var init_uv = List[Vec2](capacity=nv)
    for i in range(nv):
        var rel = pos[i] - pos[pin0]
        init_uv.append(Vec2(rel.dot(t_u), rel.dot(t_v)))

    # If only 3 vertices (1 triangle), exact planar projection is already isometric & conformal.
    if nv <= 3:
        return (l2g^, init_uv^, area3d, Float32(0.0))

    # Build LSCM per-triangle local 2D basis (x0,y0)=(0,0), (x1,y1)=(|e1|,0), (x2,y2)
    # Free variables: 2 * (nv - 2) for (u_i, v_i) of unpinned vertices.
    var v_to_free = List[Int](length=nv, fill=-1)
    var n_free_v = 0
    for i in range(nv):
        if i != pin0 and i != pin1:
            v_to_free[i] = n_free_v
            n_free_v += 1
    var n_dof = n_free_v * 2

    # Pin values: pin0 -> (0, 0), pin1 -> (|p1 - p0|, 0)
    var pin_span = max(Float64(1.0e-5), Float64((pos[pin1] - pos[pin0]).length()))
    var pin_u = List[Float64](length=nv, fill=0.0)
    var pin_v = List[Float64](length=nv, fill=0.0)
    pin_u[pin0] = 0.0; pin_v[pin0] = 0.0
    pin_u[pin1] = pin_span; pin_v[pin1] = 0.0

    # Precompute per-triangle LSCM coefficients (d_k = (dx_k, dy_k) / sqrt(2 * area))
    # Each triangle contributes two linear equations:
    #   eq1: sum_k (rx_k * u_k - ry_k * v_k) = 0
    #   eq2: sum_k (ry_k * u_k + rx_k * v_k) = 0
    var tri_rx = List[Float64](length=nf * 3, fill=0.0)
    var tri_ry = List[Float64](length=nf * 3, fill=0.0)
    var tri_valid = List[Bool](length=nf, fill=False)

    for t in range(nf):
        var i0 = ltris[t * 3]
        var i1 = ltris[t * 3 + 1]
        var i2 = ltris[t * 3 + 2]
        var e1 = pos[i1] - pos[i0]
        var e2 = pos[i2] - pos[i0]
        var l1 = Float64(e1.length())
        if l1 < 1.0e-8:
            continue
        var x1 = l1
        var ex = e1 * Float32(1.0 / l1)
        var x2 = Float64(e2.dot(ex))
        var perp = e2 - ex * Float32(x2)
        var y2 = Float64(perp.length())
        if y2 < 1.0e-8:
            continue
        var area2 = x1 * y2
        var inv_s = 1.0 / sqrt(area2)
        # Complex gradient coefficients for (p0, p1, p2):
        # z1 - z2 = (x1 - x2, -y2), z2 - z0 = (x2, y2), z0 - z1 = (-x1, 0)
        tri_rx[t * 3 + 0] = (x1 - x2) * inv_s
        tri_ry[t * 3 + 0] = (-y2) * inv_s
        tri_rx[t * 3 + 1] = x2 * inv_s
        tri_ry[t * 3 + 1] = y2 * inv_s
        tri_rx[t * 3 + 2] = (-x1) * inv_s
        tri_ry[t * 3 + 2] = 0.0
        tri_valid[t] = True

    # Matrix-free sparse normal equations: (M^T M + reg*I) x = -M^T b_pin
    # Compute rhs = -M^T b_pin and Jacobi diagonal preconditioner in O(F).
    var rhs = List[Float64](length=n_dof, fill=0.0)
    var diag = List[Float64](length=n_dof, fill=1.0e-6)
    var reg = Float64(1.0e-6)

    for t in range(nf):
        if not tri_valid[t]:
            continue
        var b1 = Float64(0.0)
        var b2 = Float64(0.0)
        for k in range(3):
            var v = ltris[t * 3 + k]
            var rx = tri_rx[t * 3 + k]
            var ry = tri_ry[t * 3 + k]
            if v_to_free[v] < 0:
                b1 += rx * pin_u[v] - ry * pin_v[v]
                b2 += ry * pin_u[v] + rx * pin_v[v]
            else:
                var fi = v_to_free[v] * 2
                var c2 = rx * rx + ry * ry
                diag[fi] += c2
                diag[fi + 1] += c2
        for k in range(3):
            var v = ltris[t * 3 + k]
            var fv = v_to_free[v]
            if fv >= 0:
                var rx = tri_rx[t * 3 + k]
                var ry = tri_ry[t * 3 + k]
                rhs[fv * 2] -= rx * b1 + ry * b2
                rhs[fv * 2 + 1] -= (-ry) * b1 + rx * b2

    # Initialize x from planar projection aligned with pin0->pin1
    var x = List[Float64](length=n_dof, fill=0.0)
    var pdir = (pos[pin1] - pos[pin0]).normalized()
    var qdir = n_dir.cross(pdir).normalized()
    for i in range(nv):
        var fv = v_to_free[i]
        if fv >= 0:
            var rel = pos[i] - pos[pin0]
            x[fv * 2] = Float64(rel.dot(pdir))
            x[fv * 2 + 1] = Float64(rel.dot(qdir))

    # Helper inline matvec: y = (M^T M + reg*I) * p
    var r_vec = List[Float64](length=n_dof, fill=0.0)
    var z_vec = List[Float64](length=n_dof, fill=0.0)
    var p_vec = List[Float64](length=n_dof, fill=0.0)
    var ap_vec = List[Float64](length=n_dof, fill=0.0)

    # Compute initial residual r = rhs - A * x
    for i in range(n_dof):
        ap_vec[i] = reg * x[i]
    for t in range(nf):
        if not tri_valid[t]:
            continue
        var e1 = Float64(0.0)
        var e2 = Float64(0.0)
        for k in range(3):
            var fv = v_to_free[ltris[t * 3 + k]]
            if fv >= 0:
                var rx = tri_rx[t * 3 + k]
                var ry = tri_ry[t * 3 + k]
                e1 += rx * x[fv * 2] - ry * x[fv * 2 + 1]
                e2 += ry * x[fv * 2] + rx * x[fv * 2 + 1]
        for k in range(3):
            var fv = v_to_free[ltris[t * 3 + k]]
            if fv >= 0:
                var rx = tri_rx[t * 3 + k]
                var ry = tri_ry[t * 3 + k]
                ap_vec[fv * 2] += rx * e1 + ry * e2
                ap_vec[fv * 2 + 1] += (-ry) * e1 + rx * e2

    var rz_old = Float64(0.0)
    for i in range(n_dof):
        r_vec[i] = rhs[i] - ap_vec[i]
        z_vec[i] = r_vec[i] / diag[i]
        p_vec[i] = z_vec[i]
        rz_old += r_vec[i] * z_vec[i]

    var iters = max(8, min(max_iters, n_dof * 2 + 16))
    for _ in range(iters):
        if rz_old < tol * tol:
            break
        for i in range(n_dof):
            ap_vec[i] = reg * p_vec[i]
        for t in range(nf):
            if not tri_valid[t]:
                continue
            var e1 = Float64(0.0)
            var e2 = Float64(0.0)
            for k in range(3):
                var fv = v_to_free[ltris[t * 3 + k]]
                if fv >= 0:
                    var rx = tri_rx[t * 3 + k]
                    var ry = tri_ry[t * 3 + k]
                    e1 += rx * p_vec[fv * 2] - ry * p_vec[fv * 2 + 1]
                    e2 += ry * p_vec[fv * 2] + rx * p_vec[fv * 2 + 1]
            for k in range(3):
                var fv = v_to_free[ltris[t * 3 + k]]
                if fv >= 0:
                    var rx = tri_rx[t * 3 + k]
                    var ry = tri_ry[t * 3 + k]
                    ap_vec[fv * 2] += rx * e1 + ry * e2
                    ap_vec[fv * 2 + 1] += (-ry) * e1 + rx * e2
        var pap = Float64(0.0)
        for i in range(n_dof):
            pap += p_vec[i] * ap_vec[i]
        if pap <= 1.0e-18:
            break
        var alpha = rz_old / pap
        var rz_new = Float64(0.0)
        for i in range(n_dof):
            x[i] += alpha * p_vec[i]
            r_vec[i] -= alpha * ap_vec[i]
            z_vec[i] = r_vec[i] / diag[i]
            rz_new += r_vec[i] * z_vec[i]
        var beta = rz_new / max(1.0e-18, rz_old)
        for i in range(n_dof):
            p_vec[i] = z_vec[i] + beta * p_vec[i]
        rz_old = rz_new

    # Assemble final local UVs and measure conformal energy
    var uvs = List[Vec2](capacity=nv)
    for i in range(nv):
        var fv = v_to_free[i]
        if fv >= 0:
            uvs.append(Vec2(Float32(x[fv * 2]), Float32(x[fv * 2 + 1])))
        else:
            uvs.append(Vec2(Float32(pin_u[i]), Float32(pin_v[i])))

    var conf_err = Float64(0.0)
    for t in range(nf):
        if not tri_valid[t]:
            continue
        var e1 = Float64(0.0)
        var e2 = Float64(0.0)
        for k in range(3):
            var lv = ltris[t * 3 + k]
            var rx = tri_rx[t * 3 + k]
            var ry = tri_ry[t * 3 + k]
            e1 += rx * Float64(uvs[lv].x) - ry * Float64(uvs[lv].y)
            e2 += ry * Float64(uvs[lv].x) + rx * Float64(uvs[lv].y)
        conf_err += e1 * e1 + e2 * e2

    var norm_conf = Float32(sqrt(conf_err) / max(1.0e-5, Float64(area3d)))
    return (l2g^, uvs^, area3d, norm_conf)


def generate_mikkt_tangents(mut mesh: NativeMesh):
    """Generates MikkTSpace-consistent Gram-Schmidt orthogonalized `vec4` tangents."""
    var vc = mesh.vertex_count()
    var fc = len(mesh.indices) // 3
    if vc == 0 or fc == 0 or len(mesh.texcoords) < vc * 2:
        return
    if len(mesh.normals) < vc * 3:
        mesh.normals = List[Float32](length=vc * 3, fill=Float32(0.0))
        for f in range(fc):
            var i0 = mesh.indices[f * 3]
            var i1 = mesh.indices[f * 3 + 1]
            var i2 = mesh.indices[f * 3 + 2]
            var fn_v = (_vpos(mesh, i1) - _vpos(mesh, i0)).cross(_vpos(mesh, i2) - _vpos(mesh, i0))
            for k in [i0, i1, i2]:
                mesh.normals[k * 3] += fn_v.x
                mesh.normals[k * 3 + 1] += fn_v.y
                mesh.normals[k * 3 + 2] += fn_v.z
        for v in range(vc):
            var n = Vec3(mesh.normals[v * 3], mesh.normals[v * 3 + 1], mesh.normals[v * 3 + 2])
            n = n.normalized() if n.length_squared() > Float32(1.0e-12) else Vec3(0.0, 1.0, 0.0)
            mesh.normals[v * 3] = n.x
            mesh.normals[v * 3 + 1] = n.y
            mesh.normals[v * 3 + 2] = n.z

    var tan1 = List[Vec3](length=vc, fill=Vec3(0.0, 0.0, 0.0))
    var tan2 = List[Vec3](length=vc, fill=Vec3(0.0, 0.0, 0.0))

    for f in range(fc):
        var i0 = mesh.indices[f * 3]
        var i1 = mesh.indices[f * 3 + 1]
        var i2 = mesh.indices[f * 3 + 2]
        var p0 = _vpos(mesh, i0)
        var p1 = _vpos(mesh, i1)
        var p2 = _vpos(mesh, i2)
        var e1 = p1 - p0
        var e2 = p2 - p0
        var du1 = mesh.texcoords[i1 * 2] - mesh.texcoords[i0 * 2]
        var dv1 = mesh.texcoords[i1 * 2 + 1] - mesh.texcoords[i0 * 2 + 1]
        var du2 = mesh.texcoords[i2 * 2] - mesh.texcoords[i0 * 2]
        var dv2 = mesh.texcoords[i2 * 2 + 1] - mesh.texcoords[i0 * 2 + 1]
        var det = du1 * dv2 - du2 * dv1
        if abs(det) < Float32(1.0e-10):
            continue
        var inv_d = Float32(1.0) / det
        var sdir = (e1 * dv2 - e2 * dv1) * inv_d
        var tdir = (e2 * du1 - e1 * du2) * inv_d
        tan1[i0] = tan1[i0] + sdir
        tan1[i1] = tan1[i1] + sdir
        tan1[i2] = tan1[i2] + sdir
        tan2[i0] = tan2[i0] + tdir
        tan2[i1] = tan2[i1] + tdir
        tan2[i2] = tan2[i2] + tdir

    mesh.tangents = List[Float32](length=vc * 4, fill=Float32(0.0))
    for v in range(vc):
        var n = Vec3(mesh.normals[v * 3], mesh.normals[v * 3 + 1], mesh.normals[v * 3 + 2]).normalized()
        var t = tan1[v]
        var ortho = t - n * n.dot(t)
        if ortho.length_squared() < Float32(1.0e-10):
            var ref_up = Vec3(0.0, 1.0, 0.0) if abs(n.y) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
            ortho = ref_up.cross(n).normalized()
        else:
            ortho = ortho.normalized()
        var w = Float32(-1.0) if n.cross(t).dot(tan2[v]) < Float32(0.0) else Float32(1.0)
        mesh.tangents[v * 4] = ortho.x
        mesh.tangents[v * 4 + 1] = ortho.y
        mesh.tangents[v * 4 + 2] = ortho.z
        mesh.tangents[v * 4 + 3] = w


def unwrap_mesh_uvs(
    src: NativeMesh, cfg: UvUnwrapConfig = UvUnwrapConfig()
) -> UvUnwrapResult:
    """Segments, LSCM-unwraps, texel-density-packs, and tangent-generates `src` into `[0, 1]^2`."""
    var res = UvUnwrapResult()
    var vc = src.vertex_count()
    var fc = len(src.indices) // 3
    if vc < 3 or fc == 0:
        res.mesh = src.copy()
        return res^

    var tri_normals = List[Vec3](capacity=fc)
    for f in range(fc):
        var p0 = _vpos(src, src.indices[f * 3])
        var p1 = _vpos(src, src.indices[f * 3 + 1])
        var p2 = _vpos(src, src.indices[f * 3 + 2])
        var cr = (p1 - p0).cross(p2 - p0)
        tri_normals.append(cr.normalized() if cr.length_squared() > Float32(1.0e-12) else Vec3(0.0, 1.0, 0.0))

    var cos_thresh = cos(cfg.crease_angle_deg * Float32(0.0174532925))
    var charts = _segment_charts(src, tri_normals, cos_thresh)
    var n_charts = len(charts)
    res.chart_count = n_charts

    var chart_l2g = List[List[Int]](capacity=n_charts)
    var chart_uvs = List[List[Vec2]](capacity=n_charts)
    var chart_w = List[Float32](capacity=n_charts)
    var chart_h = List[Float32](capacity=n_charts)
    var chart_min = List[Vec2](capacity=n_charts)
    var chart_area_uv = Float32(0.0)
    var worst_conf = Float32(0.0)

    for ci in range(n_charts):
        var unwrapped = _lscm_unwrap_chart(src, charts[ci], cfg.cg_max_iters, cfg.cg_tol)
        var l2g = unwrapped[0].copy()
        var uvs = unwrapped[1].copy()
        var area3d = unwrapped[2]
        var conf_err = unwrapped[3]
        if conf_err > worst_conf:
            worst_conf = conf_err

        # Compute raw UV bounding box and UV area for texel-density normalization
        var umin = Float32(1.0e9); var vmin = Float32(1.0e9)
        var umax = Float32(-1.0e9); var vmax = Float32(-1.0e9)
        for i in range(len(uvs)):
            if uvs[i].x < umin: umin = uvs[i].x
            if uvs[i].y < vmin: vmin = uvs[i].y
            if uvs[i].x > umax: umax = uvs[i].x
            if uvs[i].y > vmax: vmax = uvs[i].y
        var span_u = max(Float32(1.0e-5), umax - umin)
        var span_v = max(Float32(1.0e-5), vmax - vmin)
        var cur_box_area = span_u * span_v
        var target_scale = sqrt(max(Float32(1.0e-6), area3d) / max(Float32(1.0e-6), cur_box_area))
        for i in range(len(uvs)):
            uvs[i] = Vec2((uvs[i].x - umin) * target_scale, (uvs[i].y - vmin) * target_scale)
        var w = span_u * target_scale
        var h = span_v * target_scale
        chart_l2g.append(l2g^)
        chart_uvs.append(uvs^)
        chart_w.append(w)
        chart_h.append(h)
        chart_min.append(Vec2(0.0, 0.0))
        chart_area_uv += w * h

    res.max_conformal_error = worst_conf

    # Sort chart indices descending by height for skyline shelf packing
    var order = List[Int](capacity=n_charts)
    for ci in range(n_charts):
        order.append(ci)
    for i in range(1, n_charts):
        var key = order[i]
        var kh = chart_h[key]
        var j = i - 1
        while j >= 0 and chart_h[order[j]] < kh:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = key

    var target_side = max(Float32(1.0e-4), sqrt(chart_area_uv) * Float32(1.18))
    var pad = max(Float32(0.002), min(Float32(0.05), cfg.padding))
    var pad_world = pad * target_side
    var place_x = List[Float32](length=n_charts, fill=Float32(0.0))
    var place_y = List[Float32](length=n_charts, fill=Float32(0.0))

    var shelf_x = pad_world
    var shelf_y = pad_world
    var shelf_h = Float32(0.0)
    var used_w = Float32(0.0)
    var used_h = Float32(0.0)

    for oi in range(n_charts):
        var ci = order[oi]
        var w = chart_w[ci]
        var h = chart_h[ci]
        if shelf_x > pad_world and shelf_x + w + pad_world > target_side:
            shelf_y += shelf_h + pad_world
            shelf_x = pad_world
            shelf_h = Float32(0.0)
        place_x[ci] = shelf_x
        place_y[ci] = shelf_y
        shelf_x += w + pad_world
        if h > shelf_h:
            shelf_h = h
        if shelf_x > used_w:
            used_w = shelf_x
        if shelf_y + shelf_h + pad_world > used_h:
            used_h = shelf_y + shelf_h + pad_world

    var atlas_side = max(Float32(1.0e-4), max(used_w, used_h))
    var inv_atlas = Float32(1.0) / atlas_side
    res.packing_efficiency = min(Float32(1.0), chart_area_uv / (atlas_side * atlas_side))

    # Emit output NativeMesh with seam-split vertices and packed [0, 1]^2 UVs
    var out = _copy_mesh_meta(src)
    var has_n = len(src.normals) >= vc * 3
    var has_col = len(src.colors) >= vc * 4
    var has_skin = len(src.joints) >= vc * 4 and len(src.weights) >= vc * 4
    var total_out_v = 0

    for ci in range(n_charts):
        var base_v = total_out_v
        ref l2g = chart_l2g[ci]
        ref uvs = chart_uvs[ci]
        var g2out = Dict[Int, Int]()
        for lv in range(len(l2g)):
            var gv = l2g[lv]
            var ov = base_v + lv
            g2out[gv] = ov
            out.positions.append(src.positions[gv * 3])
            out.positions.append(src.positions[gv * 3 + 1])
            out.positions.append(src.positions[gv * 3 + 2])
            if has_n:
                out.normals.append(src.normals[gv * 3])
                out.normals.append(src.normals[gv * 3 + 1])
                out.normals.append(src.normals[gv * 3 + 2])
            if has_col:
                for c in range(4):
                    out.colors.append(src.colors[gv * 4 + c])
            if has_skin:
                for k in range(4):
                    out.joints.append(src.joints[gv * 4 + k])
                    out.weights.append(src.weights[gv * 4 + k])
            var pu = (place_x[ci] + uvs[lv].x) * inv_atlas
            var pv = (place_y[ci] + uvs[lv].y) * inv_atlas
            if pu < Float32(0.0) or pu > Float32(1.0) or pv < Float32(0.0) or pv > Float32(1.0):
                res.out_of_bounds_uvs += 1
            out.texcoords.append(max(Float32(0.0), min(Float32(1.0), pu)))
            out.texcoords.append(max(Float32(0.0), min(Float32(1.0), pv)))
        total_out_v += len(l2g)
        for ti in range(len(charts[ci])):
            var f = charts[ci][ti]
            out.indices.append(g2out.get(src.indices[f * 3], base_v))
            out.indices.append(g2out.get(src.indices[f * 3 + 1], base_v))
            out.indices.append(g2out.get(src.indices[f * 3 + 2], base_v))

    res.seam_vertices_split = max(0, total_out_v - vc)
    if cfg.generate_tangents:
        generate_mikkt_tangents(out)
    res.mesh = out^
    return res^
