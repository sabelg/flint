"""High-level Pure-Mojo procedural geometry, spline/profile generators, and sculpting ops (`flint.procedural.shapes`)."""
from std.collections import Dict, List
from std.math import abs, floor, isfinite, max, min, round, sqrt
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.detmath import PI, det_acos, det_atan2, det_cos, det_sin
from flint.core.math import Vec2, Vec3
from flint.procedural.loft_bevel import (
    compute_rmf_frames,
    dedup_polygon_2d,
    extrude_profile_beveled,
    sweep_profile_rmf,
    triangulate_ccw_polygon_2d,
)
from flint.procedural.subd import SubdCage, subdivide_to_mesh


comptime HeightFn = def(Float32, Float32) thin -> Float32
comptime TubeRadiusFn = def(Float32) thin -> Float32
comptime DisplaceFn = def(Vec3, Vec3) thin -> Vec3

comptime _TAU_F32: Float32 = Float32(6.283185307179586)
comptime _MAX_SUBDIV_TRIS: Int = 250000


@always_inline
def _is_finite_v2(v: Vec2) -> Bool:
    return isfinite(v.x) and isfinite(v.y)


@always_inline
def _is_finite_v3(v: Vec3) -> Bool:
    return isfinite(v.x) and isfinite(v.y) and isfinite(v.z)


@always_inline
def _safe_normal(n: Vec3, fallback: Vec3 = Vec3(0.0, 1.0, 0.0)) -> Vec3:
    if not _is_finite_v3(n):
        return fallback
    var m = max(abs(n.x), max(abs(n.y), abs(n.z)))
    if m < Float32(1e-20):
        return fallback
    var scaled = n * (Float32(1.0) / m)
    var l2 = scaled.length_squared()
    if not isfinite(l2) or l2 < Float32(1e-12):
        return fallback
    var res = scaled * (Float32(1.0) / sqrt(l2))
    return res if _is_finite_v3(res) else fallback


@always_inline
def _quant_key_i3(qx: Int, qy: Int, qz: Int) -> UInt64:
    var h = UInt64(qx) * UInt64(0x9E3779B97F4A7C15)
    h ^= UInt64(qy) * UInt64(0xBF58476D1CE4E5B9)
    h ^= UInt64(qz) * UInt64(0x94D049BB133111EB)
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    return h


@always_inline
def _quant_coord(v: Float32, scale: Float64) -> Int:
    if not isfinite(v):
        return 0
    var scaled = round(Float64(v) * scale)
    if not isfinite(scaled):
        return 0
    return Int(max(-4.0e18, min(4.0e18, scaled)))


@always_inline
def _quant_pos(p: Vec3, scale: Float64 = 100000.0) -> Tuple[Int, Int, Int]:
    return (
        _quant_coord(p.x, scale),
        _quant_coord(p.y, scale),
        _quant_coord(p.z, scale),
    )


def _copy_material_props(mut dst: NativeMesh, src: NativeMesh):
    dst.texture = src.texture
    dst.normal_orm_texture = src.normal_orm_texture
    dst.orm_texture = src.orm_texture
    dst.occlusion_texture = src.occlusion_texture
    dst.occlusion_texcoord = src.occlusion_texcoord
    dst.occlusion_strength = src.occlusion_strength
    dst.emissive_texture = src.emissive_texture
    dst.emissive_texcoord = src.emissive_texcoord
    dst.base_color = src.base_color
    dst.roughness = src.roughness
    dst.metallic = src.metallic
    dst.emissive_color = src.emissive_color
    dst.emissive_strength = src.emissive_strength
    dst.clearcoat = src.clearcoat
    dst.clearcoat_roughness = src.clearcoat_roughness
    dst.specular_factor = src.specular_factor
    dst.iridescence = src.iridescence
    dst.iridescence_thickness_nm = src.iridescence_thickness_nm
    dst.iridescence_ior = src.iridescence_ior
    dst.sheen_color = src.sheen_color
    dst.sheen_roughness = src.sheen_roughness
    dst.alpha_mode = src.alpha_mode
    dst.alpha_cutoff = src.alpha_cutoff
    dst.double_sided = src.double_sided


def _get_pos(mesh: NativeMesh, vi: Int) -> Vec3:
    var b = vi * 3
    if b + 2 >= len(mesh.positions):
        return Vec3(0.0, 0.0, 0.0)
    var x = mesh.positions[b]
    var y = mesh.positions[b + 1]
    var z = mesh.positions[b + 2]
    return Vec3(
        x if isfinite(x) else Float32(0.0),
        y if isfinite(y) else Float32(0.0),
        z if isfinite(z) else Float32(0.0),
    )


def _get_norm(mesh: NativeMesh, vi: Int) -> Vec3:
    var b = vi * 3
    if b + 2 >= len(mesh.normals):
        return Vec3(0.0, 1.0, 0.0)
    return _safe_normal(Vec3(mesh.normals[b], mesh.normals[b + 1], mesh.normals[b + 2]))


def _get_uv(mesh: NativeMesh, vi: Int) -> Vec2:
    var b = vi * 2
    if b + 1 >= len(mesh.texcoords):
        return Vec2(0.0, 0.0)
    var u = mesh.texcoords[b]
    var v = mesh.texcoords[b + 1]
    return Vec2(
        u if isfinite(u) else Float32(0.0),
        v if isfinite(v) else Float32(0.0),
    )


def _sanitize_positions(mut mesh: NativeMesh):
    var n_pos = (len(mesh.positions) // 3) * 3
    for i in range(n_pos):
        if not isfinite(mesh.positions[i]):
            mesh.positions[i] = Float32(0.0)
    var n_nrm_tris = len(mesh.normals) // 3
    for vi in range(n_nrm_tris):
        var b = vi * 3
        var nx = mesh.normals[b]
        var ny = mesh.normals[b + 1]
        var nz = mesh.normals[b + 2]
        if not (isfinite(nx) and isfinite(ny) and isfinite(nz)):
            mesh.normals[b] = Float32(0.0)
            mesh.normals[b + 1] = Float32(1.0)
            mesh.normals[b + 2] = Float32(0.0)
    for i in range(n_nrm_tris * 3, len(mesh.normals)):
        if not isfinite(mesh.normals[i]):
            mesh.normals[i] = Float32(0.0)
    for i in range(len(mesh.texcoords)):
        if not isfinite(mesh.texcoords[i]):
            mesh.texcoords[i] = Float32(0.0)


def _refresh_bounds_safe(mut mesh: NativeMesh):
    var n_floats = len(mesh.positions)
    mesh.bounds_verts = n_floats
    var vc = n_floats // 3
    if vc <= 0:
        mesh.bounds_center = Vec3()
        mesh.bounds_radius = Float32(0.0)
        return
    var p0 = _get_pos(mesh, 0)
    var min_x = Float64(p0.x)
    var max_x = min_x
    var min_y = Float64(p0.y)
    var max_y = min_y
    var min_z = Float64(p0.z)
    var max_z = min_z
    for i in range(1, vc):
        var p = _get_pos(mesh, i)
        var px = Float64(p.x)
        var py = Float64(p.y)
        var pz = Float64(p.z)
        if px < min_x:
            min_x = px
        elif px > max_x:
            max_x = px
        if py < min_y:
            min_y = py
        elif py > max_y:
            max_y = py
        if pz < min_z:
            min_z = pz
        elif pz > max_z:
            max_z = pz
    var cx = min_x * 0.5 + max_x * 0.5
    var cy = min_y * 0.5 + max_y * 0.5
    var cz = min_z * 0.5 + max_z * 0.5
    var cx_f = Float32(cx)
    var cy_f = Float32(cy)
    var cz_f = Float32(cz)
    mesh.bounds_center = Vec3(
        cx_f if isfinite(cx_f) else Float32(0.0),
        cy_f if isfinite(cy_f) else Float32(0.0),
        cz_f if isfinite(cz_f) else Float32(0.0),
    )
    var max_r2 = 0.0
    for i in range(vc):
        var p = _get_pos(mesh, i)
        var dx = Float64(p.x) - cx
        var dy = Float64(p.y) - cy
        var dz = Float64(p.z) - cz
        var r2 = dx * dx + dy * dy + dz * dz
        if r2 > max_r2:
            max_r2 = r2
    var r = Float32(sqrt(max_r2) + 0.01)
    mesh.bounds_radius = r if isfinite(r) else Float32(3.4e38)


def _flat_split_mesh(mesh: NativeMesh) -> NativeMesh:
    var vc = mesh.vertex_count()
    var tc = mesh.triangle_count()
    if vc == 0 or tc == 0:
        return NativeMesh()
    var out = NativeMesh()
    _copy_material_props(out, mesh)
    var has_idx = len(mesh.indices) >= tc * 3
    var has_col = len(mesh.colors) >= vc * 4
    var has_ao = len(mesh.ao) >= vc

    out.positions.reserve(tc * 9)
    out.normals.reserve(tc * 9)
    out.texcoords.reserve(tc * 6)
    out.colors.reserve(tc * 12)
    out.ao.reserve(tc * 3)
    out.indices.reserve(tc * 3)

    for ti in range(tc):
        var i0 = mesh.indices[ti * 3] if has_idx else ti * 3
        var i1 = mesh.indices[ti * 3 + 1] if has_idx else ti * 3 + 1
        var i2 = mesh.indices[ti * 3 + 2] if has_idx else ti * 3 + 2
        if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
            continue
        var p0 = _get_pos(mesh, i0)
        var p1 = _get_pos(mesh, i1)
        var p2 = _get_pos(mesh, i2)
        var face_n = _safe_normal((p1 - p0).cross(p2 - p0), _get_norm(mesh, i0))

        var corners: List[Int] = [i0, i1, i2]
        var base_v = out.vertex_count()
        for k in range(3):
            var ci = corners[k]
            var p = _get_pos(mesh, ci)
            var uv = _get_uv(mesh, ci)
            out.positions.append(p.x)
            out.positions.append(p.y)
            out.positions.append(p.z)
            out.normals.append(face_n.x)
            out.normals.append(face_n.y)
            out.normals.append(face_n.z)
            out.texcoords.append(uv.x)
            out.texcoords.append(uv.y)
            if has_col:
                out.colors.append(mesh.colors[ci * 4])
                out.colors.append(mesh.colors[ci * 4 + 1])
                out.colors.append(mesh.colors[ci * 4 + 2])
                out.colors.append(mesh.colors[ci * 4 + 3])
            else:
                out.colors.append(UInt8(255))
                out.colors.append(UInt8(255))
                out.colors.append(UInt8(255))
                out.colors.append(UInt8(255))
            out.ao.append(mesh.ao[ci] if has_ao else UInt8(255))
            out.indices.append(base_v + k)

    _refresh_bounds_safe(out)
    return out^


def _weld_positions(mesh: NativeMesh) -> Tuple[List[Vec3], List[Int]]:
    """Welds coincident vertex positions (`eps=1e-5`) and returns `(unique_positions, vert_to_pid)`."""
    var vc = mesh.vertex_count()
    var unique_pos = List[Vec3]()
    var unique_q = List[Tuple[Int, Int, Int]]()
    var vert_to_pid = List[Int](length=vc, fill=0)
    var buckets = Dict[UInt64, Int]()
    var bucket_lists = List[List[Int]]()

    for vi in range(vc):
        var p = _get_pos(mesh, vi)
        var q = _quant_pos(p, 100000.0)
        var key = _quant_key_i3(q[0], q[1], q[2])
        var found = -1
        var b_opt = buckets.get(key)
        if b_opt:
            ref bucket = bucket_lists[b_opt.value()]
            for bi in range(len(bucket)):
                var pid = bucket[bi]
                var uq = unique_q[pid]
                if uq[0] == q[0] and uq[1] == q[1] and uq[2] == q[2]:
                    found = pid
                    break
        if found < 0:
            found = len(unique_pos)
            unique_pos.append(p)
            unique_q.append(q)
            if b_opt:
                bucket_lists[b_opt.value()].append(found)
            else:
                var bl = len(bucket_lists)
                var nl = List[Int]()
                nl.append(found)
                bucket_lists.append(nl^)
                buckets[key] = bl
        vert_to_pid[vi] = found

    return (unique_pos^, vert_to_pid^)


def _recompute_normals_preserving_creases(mut mesh: NativeMesh, old_normals: List[Float32]):
    """Recomputes area-weighted vertex normals while keeping hard edges where prior normals differed."""
    var vc = mesh.vertex_count()
    var tc = mesh.triangle_count()
    if vc == 0 or tc == 0:
        return
    var has_idx = len(mesh.indices) >= tc * 3

    # Build vertex groups sharing welded position and nearly identical prior normal.
    var welded = _weld_positions(mesh)
    ref vert_to_pid = welded[1]
    var vgroup = List[Int](length=vc, fill=0)
    var g_buckets = Dict[UInt64, Int]()
    var g_bucket_lists = List[List[Int]]()
    var g_pids = List[Int]()
    var g_nrms = List[Vec3]()
    for vi in range(vc):
        var pid = vert_to_pid[vi]
        var on = Vec3(0.0, 1.0, 0.0)
        if vi * 3 + 2 < len(old_normals):
            on = _safe_normal(Vec3(old_normals[vi * 3], old_normals[vi * 3 + 1], old_normals[vi * 3 + 2]))
        var nq = _quant_pos(on, 100.0)
        var key = _quant_key_i3(pid, nq[0] * 131 + nq[1], nq[2])
        var found = -1
        var b_opt = g_buckets.get(key)
        if b_opt:
            ref b = g_bucket_lists[b_opt.value()]
            for bi in range(len(b)):
                var gid = b[bi]
                if g_pids[gid] == pid and g_nrms[gid].dot(on) > Float32(0.985):
                    found = gid
                    break
        if found < 0:
            found = len(g_pids)
            g_pids.append(pid)
            g_nrms.append(on)
            if b_opt:
                g_bucket_lists[b_opt.value()].append(found)
            else:
                var bl = len(g_bucket_lists)
                var nl = List[Int]()
                nl.append(found)
                g_bucket_lists.append(nl^)
                g_buckets[key] = bl
        vgroup[vi] = found

    var g_acc = List[Vec3](length=len(g_pids), fill=Vec3(0.0, 0.0, 0.0))
    for ti in range(tc):
        var i0 = mesh.indices[ti * 3] if has_idx else ti * 3
        var i1 = mesh.indices[ti * 3 + 1] if has_idx else ti * 3 + 1
        var i2 = mesh.indices[ti * 3 + 2] if has_idx else ti * 3 + 2
        if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
            continue
        var p0 = _get_pos(mesh, i0)
        var p1 = _get_pos(mesh, i1)
        var p2 = _get_pos(mesh, i2)
        var c = (p1 - p0).cross(p2 - p0)
        if not _is_finite_v3(c):
            continue
        g_acc[vgroup[i0]] = g_acc[vgroup[i0]] + c
        g_acc[vgroup[i1]] = g_acc[vgroup[i1]] + c
        g_acc[vgroup[i2]] = g_acc[vgroup[i2]] + c

    mesh.normals = List[Float32](length=vc * 3, fill=Float32(0.0))
    for vi in range(vc):
        var fallback = Vec3(0.0, 1.0, 0.0)
        if vi * 3 + 2 < len(old_normals):
            fallback = _safe_normal(Vec3(old_normals[vi * 3], old_normals[vi * 3 + 1], old_normals[vi * 3 + 2]))
        var n = _safe_normal(g_acc[vgroup[vi]], fallback)
        mesh.normals[vi * 3] = n.x
        mesh.normals[vi * 3 + 1] = n.y
        mesh.normals[vi * 3 + 2] = n.z
    mesh.tangents = List[Float32]()
    _refresh_bounds_safe(mesh)


# ============================================================================
# 1. Parametric Primitives
# ============================================================================


def box(
    w: Float32 = 1.0,
    h: Float32 = 1.0,
    d: Float32 = 1.0,
    bevel: Float32 = 0.0,
    smooth: Bool = False,
) -> NativeMesh:
    """Box primitive centered at origin with optional chamfered `bevel` and `smooth` shading."""
    if not (isfinite(w) and isfinite(h) and isfinite(d)):
        return NativeMesh()
    if w <= Float32(0.0) or h <= Float32(0.0) or d <= Float32(0.0):
        return NativeMesh()

    var hx = w * Float32(0.5)
    var hy = h * Float32(0.5)
    var hz = d * Float32(0.5)
    var safe_bevel = bevel if isfinite(bevel) else Float32(0.0)

    if safe_bevel > Float32(1e-5):
        var b = min(safe_bevel, min(hx, min(hy, hz)) * Float32(0.38))
        var ix = hx - b
        var iy = hy - b
        var iz = hz - b
        var mb = MeshBuilder()
        var vx = List[Int](capacity=8)
        var vy = List[Int](capacity=8)
        var vz = List[Int](capacity=8)
        for sx_i in range(2):
            var sx = Float32(1.0) if sx_i == 1 else Float32(-1.0)
            for sy_i in range(2):
                var sy = Float32(1.0) if sy_i == 1 else Float32(-1.0)
                for sz_i in range(2):
                    var sz = Float32(1.0) if sz_i == 1 else Float32(-1.0)
                    var ux = Float32(1 - sz_i) if sx_i == 1 else Float32(sz_i)
                    var vx_uv = Float32(1 - sy_i)
                    vx.append(mb.add_vertex(Vec3(sx * hx, sy * iy, sz * iz), Vec3(sx, 0.0, 0.0), ux, vx_uv))
                    var uy = Float32(sx_i)
                    var vy_uv = Float32(1 - sz_i) if sy_i == 1 else Float32(sz_i)
                    vy.append(mb.add_vertex(Vec3(sx * ix, sy * hy, sz * iz), Vec3(0.0, sy, 0.0), uy, vy_uv))
                    var uz = Float32(sx_i) if sz_i == 1 else Float32(1 - sx_i)
                    var vz_uv = Float32(1 - sy_i)
                    vz.append(mb.add_vertex(Vec3(sx * ix, sy * iy, sz * hz), Vec3(0.0, 0.0, sz), uz, vz_uv))

        mb.add_quad(vx[4], vx[5], vx[7], vx[6])
        mb.add_quad(vx[1], vx[0], vx[2], vx[3])
        mb.add_quad(vy[2], vy[3], vy[7], vy[6])
        mb.add_quad(vy[0], vy[4], vy[5], vy[1])
        mb.add_quad(vz[1], vz[5], vz[7], vz[3])
        mb.add_quad(vz[4], vz[0], vz[2], vz[6])

        for sx_i in range(2):
            for sz_i in range(2):
                var lo = sx_i * 4 + sz_i
                var hi = sx_i * 4 + 2 + sz_i
                mb.add_quad(vx[lo], vz[lo], vz[hi], vx[hi])
        for sy_i in range(2):
            for sz_i in range(2):
                var lo = sy_i * 2 + sz_i
                var hi = 4 + sy_i * 2 + sz_i
                mb.add_quad(vy[lo], vz[lo], vz[hi], vy[hi])
        for sx_i in range(2):
            for sy_i in range(2):
                var lo = sx_i * 4 + sy_i * 2
                var hi = sx_i * 4 + sy_i * 2 + 1
                mb.add_quad(vx[lo], vy[lo], vy[hi], vx[hi])
        for oct_i in range(8):
            mb.add_tri(vx[oct_i], vy[oct_i], vz[oct_i])

        var out_b = mb^.finish()
        if not smooth:
            return _flat_split_mesh(out_b)
        _refresh_bounds_safe(out_b)
        return out_b^

    # Unbeveled 24-vertex box
    var mb = MeshBuilder()
    # +X
    var a0 = mb.add_vertex(Vec3(hx, -hy, hz), Vec3(1, 0, 0), 0.0, 1.0)
    var a1 = mb.add_vertex(Vec3(hx, -hy, -hz), Vec3(1, 0, 0), 1.0, 1.0)
    var a2 = mb.add_vertex(Vec3(hx, hy, -hz), Vec3(1, 0, 0), 1.0, 0.0)
    var a3 = mb.add_vertex(Vec3(hx, hy, hz), Vec3(1, 0, 0), 0.0, 0.0)
    mb.add_quad(a0, a1, a2, a3)
    # -X
    var b0 = mb.add_vertex(Vec3(-hx, -hy, -hz), Vec3(-1, 0, 0), 0.0, 1.0)
    var b1 = mb.add_vertex(Vec3(-hx, -hy, hz), Vec3(-1, 0, 0), 1.0, 1.0)
    var b2 = mb.add_vertex(Vec3(-hx, hy, hz), Vec3(-1, 0, 0), 1.0, 0.0)
    var b3 = mb.add_vertex(Vec3(-hx, hy, -hz), Vec3(-1, 0, 0), 0.0, 0.0)
    mb.add_quad(b0, b1, b2, b3)
    # +Y
    var c0 = mb.add_vertex(Vec3(-hx, hy, hz), Vec3(0, 1, 0), 0.0, 1.0)
    var c1 = mb.add_vertex(Vec3(hx, hy, hz), Vec3(0, 1, 0), 1.0, 1.0)
    var c2 = mb.add_vertex(Vec3(hx, hy, -hz), Vec3(0, 1, 0), 1.0, 0.0)
    var c3 = mb.add_vertex(Vec3(-hx, hy, -hz), Vec3(0, 1, 0), 0.0, 0.0)
    mb.add_quad(c0, c1, c2, c3)
    # -Y
    var d0 = mb.add_vertex(Vec3(-hx, -hy, -hz), Vec3(0, -1, 0), 0.0, 1.0)
    var d1 = mb.add_vertex(Vec3(hx, -hy, -hz), Vec3(0, -1, 0), 1.0, 1.0)
    var d2 = mb.add_vertex(Vec3(hx, -hy, hz), Vec3(0, -1, 0), 1.0, 0.0)
    var d3 = mb.add_vertex(Vec3(-hx, -hy, hz), Vec3(0, -1, 0), 0.0, 0.0)
    mb.add_quad(d0, d1, d2, d3)
    # +Z
    var e0 = mb.add_vertex(Vec3(-hx, -hy, hz), Vec3(0, 0, 1), 0.0, 1.0)
    var e1 = mb.add_vertex(Vec3(hx, -hy, hz), Vec3(0, 0, 1), 1.0, 1.0)
    var e2 = mb.add_vertex(Vec3(hx, hy, hz), Vec3(0, 0, 1), 1.0, 0.0)
    var e3 = mb.add_vertex(Vec3(-hx, hy, hz), Vec3(0, 0, 1), 0.0, 0.0)
    mb.add_quad(e0, e1, e2, e3)
    # -Z
    var f0 = mb.add_vertex(Vec3(hx, -hy, -hz), Vec3(0, 0, -1), 0.0, 1.0)
    var f1 = mb.add_vertex(Vec3(-hx, -hy, -hz), Vec3(0, 0, -1), 1.0, 1.0)
    var f2 = mb.add_vertex(Vec3(-hx, hy, -hz), Vec3(0, 0, -1), 1.0, 0.0)
    var f3 = mb.add_vertex(Vec3(hx, hy, -hz), Vec3(0, 0, -1), 0.0, 0.0)
    mb.add_quad(f0, f1, f2, f3)

    var out = mb^.finish()
    if smooth:
        return recompute_normals(out, Float32(180.0))
    _refresh_bounds_safe(out)
    return out^


def sphere(r: Float32 = 0.5, segs: Int = 24, smooth: Bool = True) -> NativeMesh:
    """UV sphere primitive centered at origin."""
    if not isfinite(r) or r <= Float32(0.0):
        return NativeMesh()
    var s = max(3, min(256, segs))
    var rings = max(3, (s + 1) // 2)
    var mb = MeshBuilder()
    for ri in range(rings + 1):
        var tr = Float32(ri) / Float32(rings)
        var theta = tr * PI
        var st = det_sin(theta)
        var ct = det_cos(theta)
        for si in range(s + 1):
            var ts = Float32(si) / Float32(s)
            var phi = ts * _TAU_F32
            var n = Vec3(st * det_cos(phi), ct, st * det_sin(phi))
            _ = mb.add_vertex(n * r, n, ts, tr)
    var stride = s + 1
    for ri in range(rings):
        for si in range(s):
            var i0 = ri * stride + si
            var i1 = i0 + 1
            var i2 = i0 + stride + 1
            var i3 = i0 + stride
            if ri == 0:
                mb.add_tri(i0, i2, i3)
            elif ri == rings - 1:
                mb.add_tri(i0, i1, i3)
            else:
                mb.add_quad(i0, i1, i2, i3)
    var out = mb^.finish()
    if not smooth:
        return _flat_split_mesh(out)
    _refresh_bounds_safe(out)
    return out^


def _ico_midpoint(
    a: Int,
    b: Int,
    mut verts: List[Vec3],
    mut cache: Dict[UInt64, Int],
) -> Int:
    var lo = min(a, b)
    var hi = max(a, b)
    var key = (UInt64(lo) << 32) | UInt64(hi)
    var existing = cache.get(key)
    if existing:
        return existing.value()
    var mid = (verts[lo] + verts[hi]).normalized()
    var idx = len(verts)
    verts.append(mid)
    cache[key] = idx
    return idx


def icosahedron(r: Float32 = 0.5, detail: Int = 2, smooth: Bool = True) -> NativeMesh:
    """Subdivided icosahedron sphere of radius `r` (`detail` clamped to `0..6`)."""
    if not isfinite(r) or r <= Float32(0.0):
        return NativeMesh()
    var det = max(0, min(6, detail))
    var t = Float32(0.5) * (Float32(1.0) + sqrt(Float32(5.0)))
    var verts = List[Vec3](capacity=12)
    verts.append(Vec3(-1.0, t, 0.0).normalized())
    verts.append(Vec3(1.0, t, 0.0).normalized())
    verts.append(Vec3(-1.0, -t, 0.0).normalized())
    verts.append(Vec3(1.0, -t, 0.0).normalized())
    verts.append(Vec3(0.0, -1.0, t).normalized())
    verts.append(Vec3(0.0, 1.0, t).normalized())
    verts.append(Vec3(0.0, -1.0, -t).normalized())
    verts.append(Vec3(0.0, 1.0, -t).normalized())
    verts.append(Vec3(t, 0.0, -1.0).normalized())
    verts.append(Vec3(t, 0.0, 1.0).normalized())
    verts.append(Vec3(-t, 0.0, -1.0).normalized())
    verts.append(Vec3(-t, 0.0, 1.0).normalized())

    var tris: List[Int] = [
        0, 11, 5,  0, 5, 1,   0, 1, 7,   0, 7, 10,  0, 10, 11,
        1, 5, 9,   5, 11, 4,  11, 10, 2, 10, 7, 6,  7, 1, 8,
        3, 9, 4,   3, 4, 2,   3, 2, 6,   3, 6, 8,   3, 8, 9,
        4, 9, 5,   2, 4, 11,  6, 2, 10,  8, 6, 7,   9, 8, 1,
    ]

    for _ in range(det):
        var next_tris = List[Int](capacity=len(tris) * 4)
        var edge_cache = Dict[UInt64, Int]()
        var tri_count = len(tris) // 3
        for ti in range(tri_count):
            var v0 = tris[ti * 3]
            var v1 = tris[ti * 3 + 1]
            var v2 = tris[ti * 3 + 2]
            var a = _ico_midpoint(v0, v1, verts, edge_cache)
            var b = _ico_midpoint(v1, v2, verts, edge_cache)
            var c = _ico_midpoint(v2, v0, verts, edge_cache)
            next_tris.append(v0); next_tris.append(a); next_tris.append(c)
            next_tris.append(v1); next_tris.append(b); next_tris.append(a)
            next_tris.append(v2); next_tris.append(c); next_tris.append(b)
            next_tris.append(a); next_tris.append(b); next_tris.append(c)
        tris = next_tris^

    var mb = MeshBuilder()
    for vi in range(len(verts)):
        var n = verts[vi]
        var u = Float32(0.5) + det_atan2(n.z, n.x) / _TAU_F32
        var v = det_acos(max(Float32(-1.0), min(Float32(1.0), n.y))) / PI
        _ = mb.add_vertex(n * r, n, u, v)
    var tc = len(tris) // 3
    for ti in range(tc):
        mb.add_tri(tris[ti * 3], tris[ti * 3 + 1], tris[ti * 3 + 2])
    var out = mb^.finish()
    if not smooth:
        return _flat_split_mesh(out)
    _refresh_bounds_safe(out)
    return out^


def cylinder(
    r_top: Float32 = 0.5,
    r_bot: Float32 = 0.5,
    h: Float32 = 1.0,
    segs: Int = 24,
    smooth: Bool = True,
) -> NativeMesh:
    """Cylinder / frustum centered at origin along `Y` (`[-h/2, +h/2]`)."""
    if not (isfinite(r_top) and isfinite(r_bot) and isfinite(h)):
        return NativeMesh()
    if h <= Float32(0.0) or r_top < Float32(0.0) or r_bot < Float32(0.0):
        return NativeMesh()
    if r_top <= Float32(0.0) and r_bot <= Float32(0.0):
        return NativeMesh()

    var s = max(3, min(256, segs))
    var hy = h * Float32(0.5)
    var slope_y = r_bot - r_top
    var mb = MeshBuilder()

    # Side rings (`s + 1` columns for clean U seam)
    var bot_ring = List[Int](capacity=s + 1)
    var top_ring = List[Int](capacity=s + 1)
    for i in range(s + 1):
        var u = Float32(i) / Float32(s)
        var phi = u * _TAU_F32
        var cp = det_cos(phi)
        var sp = det_sin(phi)
        var n = _safe_normal(Vec3(cp * h, slope_y, sp * h), Vec3(cp, 0.0, sp))
        bot_ring.append(mb.add_vertex(Vec3(r_bot * cp, -hy, r_bot * sp), n, u, Float32(1.0)))
        top_ring.append(mb.add_vertex(Vec3(r_top * cp, hy, r_top * sp), n, u, Float32(0.0)))

    for i in range(s):
        if r_top > Float32(1e-6) and r_bot > Float32(1e-6):
            mb.add_quad(bot_ring[i], bot_ring[i + 1], top_ring[i + 1], top_ring[i])
        elif r_top <= Float32(1e-6):
            mb.add_tri(bot_ring[i], bot_ring[i + 1], top_ring[i])
        else:
            mb.add_tri(bot_ring[i], top_ring[i + 1], top_ring[i])

    # Bottom cap
    if r_bot > Float32(1e-6):
        var bc = mb.add_vertex(Vec3(0.0, -hy, 0.0), Vec3(0.0, -1.0, 0.0), 0.5, 0.5)
        var b_cap = List[Int](capacity=s)
        for i in range(s):
            var phi = Float32(i) / Float32(s) * _TAU_F32
            var cp = det_cos(phi)
            var sp = det_sin(phi)
            b_cap.append(mb.add_vertex(Vec3(r_bot * cp, -hy, r_bot * sp), Vec3(0.0, -1.0, 0.0), 0.5 + 0.5 * cp, 0.5 + 0.5 * sp))
        for i in range(s):
            mb.add_tri(bc, b_cap[i], b_cap[(i + 1) % s])

    # Top cap
    if r_top > Float32(1e-6):
        var tc = mb.add_vertex(Vec3(0.0, hy, 0.0), Vec3(0.0, 1.0, 0.0), 0.5, 0.5)
        var t_cap = List[Int](capacity=s)
        for i in range(s):
            var phi = Float32(i) / Float32(s) * _TAU_F32
            var cp = det_cos(phi)
            var sp = det_sin(phi)
            t_cap.append(mb.add_vertex(Vec3(r_top * cp, hy, r_top * sp), Vec3(0.0, 1.0, 0.0), 0.5 + 0.5 * cp, 0.5 + 0.5 * sp))
        for i in range(s):
            mb.add_tri(tc, t_cap[(i + 1) % s], t_cap[i])

    var out = mb^.finish()
    if not smooth:
        return _flat_split_mesh(out)
    _refresh_bounds_safe(out)
    return out^


def cone(r: Float32 = 0.5, h: Float32 = 1.0, segs: Int = 24, smooth: Bool = True) -> NativeMesh:
    """Cone primitive centered at origin (`y in [-h/2, +h/2]`)."""
    if not (isfinite(r) and isfinite(h)) or r <= Float32(0.0) or h <= Float32(0.0):
        return NativeMesh()
    return cylinder(r_top=Float32(0.0), r_bot=r, h=h, segs=segs, smooth=smooth)


def torus(
    major_r: Float32 = 1.0,
    minor_r: Float32 = 0.25,
    segs: Int = 32,
    sides: Int = 16,
    smooth: Bool = True,
) -> NativeMesh:
    """Torus in XZ plane around `Y` axis (`minor_r < major_r`)."""
    if not (isfinite(major_r) and isfinite(minor_r)):
        return NativeMesh()
    if major_r <= Float32(0.0) or minor_r <= Float32(0.0) or minor_r >= major_r:
        return NativeMesh()
    var s = max(3, min(256, segs))
    var sd = max(3, min(128, sides))
    var mb = MeshBuilder()
    for i in range(s + 1):
        var u = Float32(i) / Float32(s)
        var phi = u * _TAU_F32
        var cp = det_cos(phi)
        var sp = det_sin(phi)
        for j in range(sd + 1):
            var v = Float32(j) / Float32(sd)
            var theta = v * _TAU_F32
            var ct = det_cos(theta)
            var st = det_sin(theta)
            var rad_64 = Float64(major_r) + Float64(minor_r) * Float64(ct)
            var px_64 = rad_64 * Float64(cp)
            var py_64 = Float64(minor_r) * Float64(st)
            var pz_64 = rad_64 * Float64(sp)
            var pos = Vec3(
                Float32(max(-3.4e38, min(3.4e38, px_64))),
                Float32(max(-3.4e38, min(3.4e38, py_64))),
                Float32(max(-3.4e38, min(3.4e38, pz_64))),
            )
            var nrm = _safe_normal(Vec3(ct * cp, st, ct * sp))
            _ = mb.add_vertex(pos, nrm, u, v)
    var stride = sd + 1
    for i in range(s):
        for j in range(sd):
            var i0 = i * stride + j
            var i1 = i0 + 1
            var i2 = i0 + stride + 1
            var i3 = i0 + stride
            mb.add_quad(i0, i1, i2, i3)
    var out = mb^.finish()
    if not smooth:
        return _flat_split_mesh(out)
    _refresh_bounds_safe(out)
    return out^


def torus_knot(
    p: Int = 2,
    q: Int = 3,
    major_r: Float32 = 1.0,
    minor_r: Float32 = 0.25,
    segs: Int = 96,
    sides: Int = 12,
    smooth: Bool = True,
) -> NativeMesh:
    """(p, q) torus knot swept with twist-free RMF tube."""
    if not (isfinite(major_r) and isfinite(minor_r)):
        return NativeMesh()
    if major_r <= Float32(0.0) or minor_r <= Float32(0.0) or p == 0 or q == 0:
        return NativeMesh()
    var s = max(12, min(1024, segs))
    var sd = max(3, min(64, sides))

    var max_abs = max(Float64(major_r), Float64(minor_r))
    var res_scale = 1.0
    var eff_major = Float64(major_r)
    var eff_minor = Float64(minor_r)
    if max_abs > 1.0e12:
        res_scale = max_abs
        var inv_s = 1.0 / res_scale
        eff_major *= inv_s
        eff_minor *= inv_s

    var path_pts = List[Vec3](capacity=s)
    var pf = Float32(p)
    var qf = Float32(q)
    for i in range(s):
        var t = Float32(i) / Float32(s) * _TAU_F32
        var r_ring = eff_major * (0.72 + 0.28 * Float64(det_cos(qf * t)))
        path_pts.append(
            Vec3(
                Float32(r_ring * Float64(det_cos(pf * t))),
                Float32(eff_major * 0.32 * Float64(det_sin(qf * t))),
                Float32(r_ring * Float64(det_sin(pf * t))),
            )
        )

    var prof = List[Vec2](capacity=sd)
    for j in range(sd):
        var a = Float32(j) / Float32(sd) * _TAU_F32
        prof.append(Vec2(Float32(eff_minor * Float64(det_cos(a))), Float32(eff_minor * Float64(det_sin(a)))))

    var out = sweep_profile_rmf(
        path_pts,
        prof,
        closed_loop=True,
        closed_profile=True,
        cap_ends=False,
    )
    if res_scale > 1.0:
        for pi in range(len(out.positions)):
            var v = Float64(out.positions[pi]) * res_scale
            out.positions[pi] = Float32(max(-3.4e38, min(3.4e38, v)))
    _sanitize_positions(out)
    if not smooth:
        return _flat_split_mesh(out)
    _refresh_bounds_safe(out)
    return out^


def capsule(
    r: Float32 = 0.35,
    h: Float32 = 1.0,
    segs: Int = 20,
    smooth: Bool = True,
) -> NativeMesh:
    """Capsule along `Y` with cylinder height `h` and hemispherical caps of radius `r`."""
    if not (isfinite(r) and isfinite(h)) or r <= Float32(0.0) or h <= Float32(0.0):
        return NativeMesh()
    var s = max(3, min(256, segs))
    var hemi = max(2, s // 3)
    var half_h_64 = Float64(h) * 0.5
    var r_64 = Float64(r)
    var rings = List[Tuple[Float32, Float32, Float32, Float32]]()  # (y, rad, ny, v)
    var total_h_64 = Float64(h) + 2.0 * r_64
    var inv_total_h = 1.0 / max(1.0e-12, total_h_64)

    # Top hemisphere: phi_lat from PI/2 (pole) down to 0 (equator)
    for i in range(hemi + 1):
        var frac = Float32(i) / Float32(hemi)
        var lat = (Float32(1.0) - frac) * (PI * Float32(0.5))
        var cl = det_cos(lat)
        var sl = det_sin(lat)
        var y_64 = half_h_64 + r_64 * Float64(sl)
        var y = Float32(max(-3.4e38, min(3.4e38, y_64)))
        var v = Float32((half_h_64 + r_64 - y_64) * inv_total_h)
        rings.append((y, r * cl, sl, v))

    # Bottom hemisphere: lat from 0 down to -PI/2
    for i in range(hemi + 1):
        var frac = Float32(i) / Float32(hemi)
        var lat = -frac * (PI * Float32(0.5))
        var cl = det_cos(lat)
        var sl = det_sin(lat)
        var y_64 = -half_h_64 + r_64 * Float64(sl)
        var y = Float32(max(-3.4e38, min(3.4e38, y_64)))
        var v = Float32((half_h_64 + r_64 - y_64) * inv_total_h)
        rings.append((y, r * cl, sl, v))

    var mb = MeshBuilder()
    var n_rings = len(rings)
    var stride = s + 1
    for ri in range(n_rings):
        var st = rings[ri]
        var horiz = sqrt(max(Float32(0.0), Float32(1.0) - st[2] * st[2]))
        for si in range(stride):
            var u = Float32(si) / Float32(s)
            var phi = u * _TAU_F32
            var cp = det_cos(phi)
            var sp = det_sin(phi)
            var pos = Vec3(st[1] * cp, st[0], st[1] * sp)
            var nrm = _safe_normal(Vec3(horiz * cp, st[2], horiz * sp))
            _ = mb.add_vertex(pos, nrm, u, st[3])

    for ri in range(n_rings - 1):
        for si in range(s):
            var i0 = ri * stride + si
            var i1 = i0 + 1
            var i2 = i0 + stride + 1
            var i3 = i0 + stride
            if ri == 0:
                mb.add_tri(i0, i2, i3)
            elif ri == n_rings - 2:
                mb.add_tri(i0, i1, i3)
            else:
                mb.add_quad(i0, i1, i2, i3)

    var out = mb^.finish()
    if not smooth:
        return _flat_split_mesh(out)
    _refresh_bounds_safe(out)
    return out^


def disc(r: Float32 = 0.5, segs: Int = 24, smooth: Bool = True) -> NativeMesh:
    """Flat circular disc in XZ plane at `y = 0` facing `+Y`."""
    if not isfinite(r) or r <= Float32(0.0):
        return NativeMesh()
    var s = max(3, min(256, segs))
    var mb = MeshBuilder()
    var center = mb.add_vertex(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), 0.5, 0.5)
    var ring = List[Int](capacity=s)
    for i in range(s):
        var phi = Float32(i) / Float32(s) * _TAU_F32
        var cp = det_cos(phi)
        var sp = det_sin(phi)
        ring.append(
            mb.add_vertex(
                Vec3(r * cp, 0.0, r * sp),
                Vec3(0.0, 1.0, 0.0),
                Float32(0.5) + Float32(0.5) * cp,
                Float32(0.5) + Float32(0.5) * sp,
            )
        )
    for i in range(s):
        mb.add_tri(center, ring[(i + 1) % s], ring[i])
    var out = mb^.finish()
    if not smooth:
        return _flat_split_mesh(out)
    _refresh_bounds_safe(out)
    return out^


def grid(
    w: Float32 = 4.0,
    d: Float32 = 4.0,
    nx: Int = 16,
    nz: Int = 16,
    smooth: Bool = True,
) -> NativeMesh:
    """Subdivided planar grid in XZ centered at origin facing `+Y`."""
    if not (isfinite(w) and isfinite(d)) or w <= Float32(0.0) or d <= Float32(0.0):
        return NativeMesh()
    var cx = max(1, min(512, nx))
    var cz = max(1, min(512, nz))
    var mb = MeshBuilder()
    var stride = cx + 1
    for iz in range(cz + 1):
        var tz = Float32(iz) / Float32(cz)
        var pz = (tz - Float32(0.5)) * d
        for ix in range(cx + 1):
            var tx = Float32(ix) / Float32(cx)
            var px = (tx - Float32(0.5)) * w
            _ = mb.add_vertex(Vec3(px, 0.0, pz), Vec3(0.0, 1.0, 0.0), tx, tz)
    for iz in range(cz):
        for ix in range(cx):
            var i0 = iz * stride + ix
            var i1 = i0 + 1
            var i2 = i0 + stride + 1
            var i3 = i0 + stride
            mb.add_quad(i0, i3, i2, i1)
    var out = mb^.finish()
    if not smooth:
        return _flat_split_mesh(out)
    _refresh_bounds_safe(out)
    return out^


# ============================================================================
# 2. Spline & Profile Generators
# ============================================================================


def lathe(
    profile_2d: List[Vec2],
    segs: Int = 24,
    smooth: Bool = True,
) -> NativeMesh:
    """Revolves a 2D `(radius, y)` profile around the `+Y` axis."""
    var m = len(profile_2d)
    if m < 2 or segs < 3:
        return NativeMesh()
    var has_pos_radius = False
    for i in range(m):
        if not _is_finite_v2(profile_2d[i]):
            return NativeMesh()
        if profile_2d[i].x > Float32(1e-5):
            has_pos_radius = True
    if not has_pos_radius:
        return NativeMesh()
    var s = min(256, segs)

    # Compute arc-length V and outward 2D normals (nr, ny) in Float64 to prevent 1e38 overflow.
    var arc_v = List[Float64](capacity=m)
    arc_v.append(0.0)
    var total_len = 0.0
    var signed_y_sum = 0.0
    for i in range(m - 1):
        var r0 = max(0.0, Float64(profile_2d[i].x))
        var r1 = max(0.0, Float64(profile_2d[i + 1].x))
        var dr = r1 - r0
        var dy = Float64(profile_2d[i + 1].y) - Float64(profile_2d[i].y)
        total_len += sqrt(dr * dr + dy * dy)
        arc_v.append(total_len)
        signed_y_sum += (r0 + r1) * dy
    var inv_len = 1.0 / max(1.0e-12, total_len)
    var n_sign_64 = 1.0 if signed_y_sum >= 0.0 else -1.0
    var n_sign = Float32(n_sign_64)

    var prof_n = List[Vec2](capacity=m)
    for i in range(m):
        var acc_x = 0.0
        var acc_y = 0.0
        if i > 0:
            var dr = max(0.0, Float64(profile_2d[i].x)) - max(0.0, Float64(profile_2d[i - 1].x))
            var dy = Float64(profile_2d[i].y) - Float64(profile_2d[i - 1].y)
            var l = sqrt(dr * dr + dy * dy)
            if l > 1.0e-12:
                acc_x += dy * n_sign_64 / l
                acc_y += -dr * n_sign_64 / l
        if i + 1 < m:
            var dr = max(0.0, Float64(profile_2d[i + 1].x)) - max(0.0, Float64(profile_2d[i].x))
            var dy = Float64(profile_2d[i + 1].y) - Float64(profile_2d[i].y)
            var l = sqrt(dr * dr + dy * dy)
            if l > 1.0e-12:
                acc_x += dy * n_sign_64 / l
                acc_y += -dr * n_sign_64 / l
        var al = sqrt(acc_x * acc_x + acc_y * acc_y)
        if al > 1.0e-12:
            prof_n.append(Vec2(Float32(acc_x / al), Float32(acc_y / al)))
        else:
            prof_n.append(Vec2(1.0, 0.0))

    var mb = MeshBuilder()
    var stride = s + 1
    for i in range(m):
        var r = max(Float32(0.0), profile_2d[i].x)
        var y = profile_2d[i].y
        var n2 = prof_n[i]
        var tv = Float32(arc_v[i] * inv_len)
        for j in range(stride):
            var u = Float32(j) / Float32(s)
            # Both UV seam vertices must share the exact same position and normal.
            var phi = Float32(0) if j == s else u * _TAU_F32
            var cp = det_cos(phi)
            var sp = det_sin(phi)
            var pos = Vec3(r * cp, y, r * sp)
            var nrm = _safe_normal(Vec3(n2.x * cp, n2.y, n2.x * sp), Vec3(0.0, n_sign, 0.0))
            _ = mb.add_vertex(pos, nrm, u, tv)

    for i in range(m - 1):
        var r0 = max(Float32(0.0), profile_2d[i].x)
        var r1 = max(Float32(0.0), profile_2d[i + 1].x)
        for j in range(s):
            var i0 = i * stride + j
            var i1 = i0 + 1
            var i2 = i0 + stride + 1
            var i3 = i0 + stride
            if r0 <= Float32(1e-5) and r1 <= Float32(1e-5):
                continue
            elif r0 <= Float32(1e-5):
                mb.add_tri(i0, i2, i3)
            elif r1 <= Float32(1e-5):
                mb.add_tri(i0, i1, i3)
            else:
                mb.add_quad(i0, i1, i2, i3)

    var out = mb^.finish()
    if len(out.indices) == 0:
        return NativeMesh()
    if not smooth:
        return _flat_split_mesh(out)
    _refresh_bounds_safe(out)
    return out^


def _signed_area_2d(pts: List[Vec2]) -> Float64:
    var n = len(pts)
    var a2 = 0.0
    for i in range(n):
        var p = pts[i]
        var q = pts[(i + 1) % n]
        a2 += Float64(p.x) * Float64(q.y) - Float64(q.x) * Float64(p.y)
    return a2 * 0.5


def _triangulate_ccw_polygon_2d(pts: List[Vec2]) -> List[Int]:
    """Simple 2D ear-clipping triangulation for CCW polygons (handles concave shapes)."""
    return triangulate_ccw_polygon_2d(pts)


def extrude(
    polygon_2d: List[Vec2],
    depth: Float32 = 1.0,
    bevel: Float32 = 0.0,
    smooth: Bool = False,
) -> NativeMesh:
    """Extrudes a 2D `(x, y)` polygon symmetrically along `Z in [-depth/2, +depth/2]`."""
    if len(polygon_2d) < 3 or not isfinite(depth) or depth <= Float32(0.0):
        return NativeMesh()
    for i in range(len(polygon_2d)):
        if not _is_finite_v2(polygon_2d[i]):
            return NativeMesh()
    var cleaned = dedup_polygon_2d(polygon_2d)
    var n = len(cleaned)
    if n < 3:
        return NativeMesh()
    var area = _signed_area_2d(cleaned)
    if abs(area) < 1e-6:
        return NativeMesh()

    var poly = List[Vec2](capacity=n)
    if area >= 0.0:
        for i in range(n):
            poly.append(cleaned[i])
    else:
        for i in range(n):
            poly.append(cleaned[n - 1 - i])

    var safe_bevel = bevel if isfinite(bevel) else Float32(0.0)
    if safe_bevel > Float32(1e-5):
        var min_x = Float64(poly[0].x); var max_x = min_x
        var min_y = Float64(poly[0].y); var max_y = min_y
        for i in range(1, n):
            var px = Float64(poly[i].x)
            var py = Float64(poly[i].y)
            min_x = min(min_x, px); max_x = max(max_x, px)
            min_y = min(min_y, py); max_y = max(max_y, py)
        var span_x = max_x - min_x
        var span_y = max_y - min_y
        var raw_span = span_x if span_x < span_y else span_y
        var min_span = raw_span if raw_span > 1.0e-4 else 1.0e-4
        var depth_64 = Float64(depth)
        var bev_64 = Float64(safe_bevel)
        var clamped_fillet_64 = bev_64 if bev_64 < min_span * 0.22 else min_span * 0.22
        var clamped_chamfer_64 = bev_64 * 0.6
        if depth_64 * 0.30 < clamped_chamfer_64:
            clamped_chamfer_64 = depth_64 * 0.30
        if min_span * 0.20 < clamped_chamfer_64:
            clamped_chamfer_64 = min_span * 0.20

        var max_abs = max(depth_64, max(abs(min_x), max(abs(max_x), max(abs(min_y), abs(max_y)))))
        var res_scale = 1.0
        var work_poly = poly.copy()
        var work_depth = depth
        var work_fillet = Float32(clamped_fillet_64)
        var work_chamfer = Float32(clamped_chamfer_64)
        if max_abs > 1.0e12:
            res_scale = max_abs
            var inv_s = 1.0 / res_scale
            for i in range(n):
                work_poly[i] = Vec2(Float32(Float64(poly[i].x) * inv_s), Float32(Float64(poly[i].y) * inv_s))
            work_depth = Float32(depth_64 * inv_s)
            work_fillet = Float32(clamped_fillet_64 * inv_s)
            work_chamfer = Float32(clamped_chamfer_64 * inv_s)

        var raw = extrude_profile_beveled(
            work_poly,
            work_depth,
            corner_fillet=work_fillet,
            cap_chamfer=work_chamfer,
        )
        if raw.vertex_count() == 0 or raw.triangle_count() == 0:
            return NativeMesh()
        # Remap `(x, y_extrude, z_prof)` -> `(x, z_prof, y_extrude - depth*0.5)` and flip triangle winding.
        var half_d_64 = depth_64 * 0.5
        var vc = raw.vertex_count()
        for vi in range(vc):
            var px = Float64(raw.positions[vi * 3]) * res_scale
            var py = Float64(raw.positions[vi * 3 + 1]) * res_scale
            var pz = Float64(raw.positions[vi * 3 + 2]) * res_scale
            raw.positions[vi * 3] = Float32(max(-3.4e38, min(3.4e38, px)))
            raw.positions[vi * 3 + 1] = Float32(max(-3.4e38, min(3.4e38, pz)))
            raw.positions[vi * 3 + 2] = Float32(max(-3.4e38, min(3.4e38, py - half_d_64)))
            if vi * 3 + 2 < len(raw.normals):
                var nx = raw.normals[vi * 3]
                var ny = raw.normals[vi * 3 + 1]
                var nz = raw.normals[vi * 3 + 2]
                raw.normals[vi * 3] = nx
                raw.normals[vi * 3 + 1] = nz
                raw.normals[vi * 3 + 2] = ny
        var tc = raw.triangle_count()
        for ti in range(tc):
            var t1 = raw.indices[ti * 3 + 1]
            var t2 = raw.indices[ti * 3 + 2]
            raw.indices[ti * 3 + 1] = t2
            raw.indices[ti * 3 + 2] = t1
        _sanitize_positions(raw)
        if not smooth:
            return _flat_split_mesh(raw)
        _refresh_bounds_safe(raw)
        return raw^

    # Unbeveled 1-strip XY -> Z prism
    var half_d = depth * Float32(0.5)
    var min_x = Float64(poly[0].x); var max_x = min_x
    var min_y = Float64(poly[0].y); var max_y = min_y
    var perim = 0.0
    var edge_u = List[Float64](capacity=n + 1)
    edge_u.append(0.0)
    for i in range(n):
        var px = Float64(poly[i].x)
        var py = Float64(poly[i].y)
        min_x = min(min_x, px); max_x = max(max_x, px)
        min_y = min(min_y, py); max_y = max(max_y, py)
        var q = poly[(i + 1) % n]
        var ex = Float64(q.x) - px
        var ey = Float64(q.y) - py
        perim += sqrt(ex * ex + ey * ey)
        edge_u.append(perim)
    var inv_perim = 1.0 / max(1.0e-12, perim)
    var inv_span_x = 1.0 / max(1.0e-12, max_x - min_x)
    var inv_span_y = 1.0 / max(1.0e-12, max_y - min_y)

    var mb = MeshBuilder()
    # Side quads
    for i in range(n):
        var p0 = poly[i]
        var p1 = poly[(i + 1) % n]
        var e = p1 - p0
        var n_side = _safe_normal(Vec3(e.y, -e.x, 0.0), Vec3(1.0, 0.0, 0.0))
        var u0 = Float32(edge_u[i] * inv_perim)
        var u1 = Float32(edge_u[i + 1] * inv_perim)
        var v0 = mb.add_vertex(Vec3(p0.x, p0.y, -half_d), n_side, u0, Float32(0.0))
        var v1 = mb.add_vertex(Vec3(p1.x, p1.y, -half_d), n_side, u1, Float32(0.0))
        var v2 = mb.add_vertex(Vec3(p1.x, p1.y, half_d), n_side, u1, Float32(1.0))
        var v3 = mb.add_vertex(Vec3(p0.x, p0.y, half_d), n_side, u0, Float32(1.0))
        mb.add_quad(v0, v1, v2, v3)

    # Front (+Z) and back (-Z) caps
    var cap_tris = _triangulate_ccw_polygon_2d(poly)
    var front_verts = List[Int](capacity=n)
    var back_verts = List[Int](capacity=n)
    for i in range(n):
        var u = Float32((Float64(poly[i].x) - min_x) * inv_span_x)
        var v = Float32((Float64(poly[i].y) - min_y) * inv_span_y)
        front_verts.append(mb.add_vertex(Vec3(poly[i].x, poly[i].y, half_d), Vec3(0.0, 0.0, 1.0), u, v))
        back_verts.append(mb.add_vertex(Vec3(poly[i].x, poly[i].y, -half_d), Vec3(0.0, 0.0, -1.0), u, v))

    var cap_tc = len(cap_tris) // 3
    for ti in range(cap_tc):
        var ia = cap_tris[ti * 3]
        var ib = cap_tris[ti * 3 + 1]
        var ic = cap_tris[ti * 3 + 2]
        mb.add_tri(front_verts[ia], front_verts[ib], front_verts[ic])
        mb.add_tri(back_verts[ia], back_verts[ic], back_verts[ib])

    var out = mb^.finish()
    if smooth:
        return recompute_normals(out, Float32(60.0))
    _refresh_bounds_safe(out)
    return out^


def _sample_catmull_rom(pts: List[Vec3], segs: Int, closed: Bool) -> List[Vec3]:
    var n = len(pts)
    var out = List[Vec3]()
    if n < 2:
        return out^
    var s = max(2, segs)
    var num_spans = n if (closed and n >= 3) else (n - 1)
    var sample_count = s if (closed and n >= 3) else (s + 1)

    for i in range(sample_count):
        var u = Float64(i) / Float64(s) * Float64(num_spans)
        var seg_idx = Int(floor(u))
        if seg_idx >= num_spans:
            seg_idx = num_spans - 1
        var t = u - Float64(seg_idx)

        var p0_x: Float64; var p0_y: Float64; var p0_z: Float64
        var p1_x: Float64; var p1_y: Float64; var p1_z: Float64
        var p2_x: Float64; var p2_y: Float64; var p2_z: Float64
        var p3_x: Float64; var p3_y: Float64; var p3_z: Float64
        if closed and n >= 3:
            ref q0 = pts[(seg_idx + n - 1) % n]
            ref q1 = pts[seg_idx % n]
            ref q2 = pts[(seg_idx + 1) % n]
            ref q3 = pts[(seg_idx + 2) % n]
            p0_x = Float64(q0.x); p0_y = Float64(q0.y); p0_z = Float64(q0.z)
            p1_x = Float64(q1.x); p1_y = Float64(q1.y); p1_z = Float64(q1.z)
            p2_x = Float64(q2.x); p2_y = Float64(q2.y); p2_z = Float64(q2.z)
            p3_x = Float64(q3.x); p3_y = Float64(q3.y); p3_z = Float64(q3.z)
        else:
            ref q1 = pts[seg_idx]
            ref q2 = pts[seg_idx + 1]
            p1_x = Float64(q1.x); p1_y = Float64(q1.y); p1_z = Float64(q1.z)
            p2_x = Float64(q2.x); p2_y = Float64(q2.y); p2_z = Float64(q2.z)
            if seg_idx > 0:
                ref q0 = pts[seg_idx - 1]
                p0_x = Float64(q0.x); p0_y = Float64(q0.y); p0_z = Float64(q0.z)
            else:
                p0_x = p1_x * 2.0 - p2_x; p0_y = p1_y * 2.0 - p2_y; p0_z = p1_z * 2.0 - p2_z
            if (seg_idx + 2) < n:
                ref q3 = pts[seg_idx + 2]
                p3_x = Float64(q3.x); p3_y = Float64(q3.y); p3_z = Float64(q3.z)
            else:
                p3_x = p2_x * 2.0 - p1_x; p3_y = p2_y * 2.0 - p1_y; p3_z = p2_z * 2.0 - p1_z

        var t2 = t * t
        var t3 = t2 * t
        var ox = ((p1_x * 2.0) + (-p0_x + p2_x) * t + (p0_x * 2.0 - p1_x * 5.0 + p2_x * 4.0 - p3_x) * t2 + (-p0_x + p1_x * 3.0 - p2_x * 3.0 + p3_x) * t3) * 0.5
        var oy = ((p1_y * 2.0) + (-p0_y + p2_y) * t + (p0_y * 2.0 - p1_y * 5.0 + p2_y * 4.0 - p3_y) * t2 + (-p0_y + p1_y * 3.0 - p2_y * 3.0 + p3_y) * t3) * 0.5
        var oz = ((p1_z * 2.0) + (-p0_z + p2_z) * t + (p0_z * 2.0 - p1_z * 5.0 + p2_z * 4.0 - p3_z) * t2 + (-p0_z + p1_z * 3.0 - p2_z * 3.0 + p3_z) * t3) * 0.5
        out.append(
            Vec3(
                Float32(max(-3.4e38, min(3.4e38, ox))),
                Float32(max(-3.4e38, min(3.4e38, oy))),
                Float32(max(-3.4e38, min(3.4e38, oz))),
            )
        )
    return out^


def tube(
    pts: List[Vec3],
    radius: Float32 = 0.1,
    segs: Int = 24,
    sides: Int = 10,
    smooth: Bool = True,
    closed: Bool = False,
) -> NativeMesh:
    """Sweeps a circular cross-section of constant `radius` along Catmull-Rom `pts`."""
    if len(pts) < 2 or not isfinite(radius) or radius <= Float32(0.0):
        return NativeMesh()
    for i in range(len(pts)):
        if not _is_finite_v3(pts[i]):
            return NativeMesh()

    var s = max(2, min(512, segs))
    var sd = max(3, min(64, sides))
    var sampled = _sample_catmull_rom(pts, s, closed)
    if len(sampled) < 2:
        return NativeMesh()

    var max_abs = Float64(radius)
    for i in range(len(sampled)):
        ref p = sampled[i]
        max_abs = max(max_abs, max(abs(Float64(p.x)), max(abs(Float64(p.y)), abs(Float64(p.z)))))
    var res_scale = 1.0
    var eff_rad = Float64(radius)
    if max_abs > 1.0e12:
        res_scale = max_abs
        var inv_s = 1.0 / res_scale
        eff_rad *= inv_s
        for i in range(len(sampled)):
            ref p = sampled[i]
            sampled[i] = Vec3(Float32(Float64(p.x) * inv_s), Float32(Float64(p.y) * inv_s), Float32(Float64(p.z) * inv_s))

    var prof = List[Vec2](capacity=sd)
    for j in range(sd):
        var a = Float32(j) / Float32(sd) * _TAU_F32
        prof.append(Vec2(Float32(eff_rad * Float64(det_cos(a))), Float32(eff_rad * Float64(det_sin(a)))))

    var out = sweep_profile_rmf(
        sampled,
        prof,
        closed_loop=closed,
        closed_profile=True,
        cap_ends=not closed,
    )
    if res_scale > 1.0:
        for pi in range(len(out.positions)):
            var v = Float64(out.positions[pi]) * res_scale
            out.positions[pi] = Float32(max(-3.4e38, min(3.4e38, v)))
    _sanitize_positions(out)
    if not smooth:
        return _flat_split_mesh(out)
    _refresh_bounds_safe(out)
    return out^


def tube_var(
    pts: List[Vec3],
    radius_fn: TubeRadiusFn,
    segs: Int = 24,
    sides: Int = 10,
    smooth: Bool = True,
    closed: Bool = False,
) -> NativeMesh:
    """Sweeps a variable-radius circle (`radius_fn(t in [0, 1])`) along Catmull-Rom `pts`."""
    if len(pts) < 2:
        return NativeMesh()
    for i in range(len(pts)):
        if not _is_finite_v3(pts[i]):
            return NativeMesh()

    var s = max(2, min(512, segs))
    var sd = max(3, min(64, sides))
    var sampled = _sample_catmull_rom(pts, s, closed)
    var n_pts = len(sampled)
    if n_pts < 2:
        return NativeMesh()

    var radii = List[Float32](capacity=n_pts)
    var max_r = Float32(0.0)
    for i in range(n_pts):
        var t = Float32(i) / Float32(n_pts if closed else max(1, n_pts - 1))
        var r = radius_fn(t)
        if not isfinite(r) or r < Float32(0.0):
            r = Float32(0.0)
        max_r = max(max_r, r)
        radii.append(max(Float32(1e-4), r))
    if max_r <= Float32(0.0):
        return NativeMesh()

    var max_abs = 0.0
    for i in range(n_pts):
        ref p = sampled[i]
        max_abs = max(max_abs, max(abs(Float64(p.x)), max(abs(Float64(p.y)), abs(Float64(p.z)))))
    var rmf_pts = sampled.copy()
    if max_abs > 1.0e12:
        var inv_s = 1.0 / max_abs
        for i in range(n_pts):
            ref p = rmf_pts[i]
            rmf_pts[i] = Vec3(Float32(Float64(p.x) * inv_s), Float32(Float64(p.y) * inv_s), Float32(Float64(p.z) * inv_s))
    var frames = compute_rmf_frames(rmf_pts, closed_loop=closed)
    ref rights = frames[0]
    ref ups = frames[1]
    ref tangs = frames[2]

    var ring_count = n_pts + (1 if closed else 0)
    var stride = sd + 1
    var mb = MeshBuilder()

    var path_dist = 0.0
    var total_dist = 0.0
    for i in range(1, ring_count):
        ref p_cur = sampled[i % n_pts]
        ref p_prv = sampled[(i - 1) % n_pts]
        var dx = Float64(p_cur.x) - Float64(p_prv.x)
        var dy = Float64(p_cur.y) - Float64(p_prv.y)
        var dz = Float64(p_cur.z) - Float64(p_prv.z)
        total_dist += sqrt(dx * dx + dy * dy + dz * dz)
    var inv_dist = 1.0 / max(1.0e-12, total_dist)

    for si in range(ring_count):
        var idx = si % n_pts
        if si > 0:
            ref p_cur = sampled[idx]
            ref p_prv = sampled[(si - 1) % n_pts]
            var dx = Float64(p_cur.x) - Float64(p_prv.x)
            var dy = Float64(p_cur.y) - Float64(p_prv.y)
            var dz = Float64(p_cur.z) - Float64(p_prv.z)
            path_dist += sqrt(dx * dx + dy * dy + dz * dz)
        var tv = Float32(path_dist * inv_dist)
        var r_cur = radii[idx]
        var idx_p = (idx + n_pts - 1) % n_pts if closed else max(0, idx - 1)
        var idx_n = (idx + 1) % n_pts if closed else min(n_pts - 1, idx + 1)
        ref p_prev = sampled[idx_p]
        ref p_next = sampled[idx_n]
        var dpx = Float64(p_next.x) - Float64(p_prev.x)
        var dpy = Float64(p_next.y) - Float64(p_prev.y)
        var dpz = Float64(p_next.z) - Float64(p_prev.z)
        var ds = max(1.0e-4, sqrt(dpx * dpx + dpy * dpy + dpz * dpz))
        var dr_ds = Float32((Float64(radii[idx_n]) - Float64(radii[idx_p])) / ds)
        var origin = sampled[idx]
        var r_vec = rights[idx]
        var u_vec = ups[idx]
        var t_vec = tangs[idx]

        for j in range(stride):
            var tu = Float32(j) / Float32(sd)
            var a = tu * _TAU_F32
            var ca = det_cos(a)
            var sa = det_sin(a)
            var radial = r_vec * ca + u_vec * sa
            var pos_x = Float64(origin.x) + Float64(radial.x) * Float64(r_cur)
            var pos_y = Float64(origin.y) + Float64(radial.y) * Float64(r_cur)
            var pos_z = Float64(origin.z) + Float64(radial.z) * Float64(r_cur)
            var pos = Vec3(
                Float32(max(-3.4e38, min(3.4e38, pos_x))),
                Float32(max(-3.4e38, min(3.4e38, pos_y))),
                Float32(max(-3.4e38, min(3.4e38, pos_z))),
            )
            var nrm = _safe_normal(radial - t_vec * dr_ds, radial)
            _ = mb.add_vertex(pos, nrm, tu, tv)

    for si in range(ring_count - 1):
        for j in range(sd):
            var i0 = si * stride + j
            var i1 = i0 + 1
            var i2 = i0 + stride + 1
            var i3 = i0 + stride
            mb.add_quad(i0, i1, i2, i3)

    if not closed:
        for end_k in range(2):
            var si = 0 if end_k == 0 else (n_pts - 1)
            var cap_n = (-tangs[0]) if end_k == 0 else tangs[n_pts - 1]
            var c_v = mb.add_vertex(sampled[si], cap_n, 0.5, 0.5)
            var cap_ring = List[Int](capacity=sd)
            for j in range(sd):
                var a = Float32(j) / Float32(sd) * _TAU_F32
                var ca = det_cos(a)
                var sa = det_sin(a)
                var origin = sampled[si]
                var radial = rights[si] * ca + ups[si] * sa
                var r_end = Float64(radii[si])
                var px_64 = Float64(origin.x) + Float64(radial.x) * r_end
                var py_64 = Float64(origin.y) + Float64(radial.y) * r_end
                var pz_64 = Float64(origin.z) + Float64(radial.z) * r_end
                var p = Vec3(
                    Float32(max(-3.4e38, min(3.4e38, px_64))),
                    Float32(max(-3.4e38, min(3.4e38, py_64))),
                    Float32(max(-3.4e38, min(3.4e38, pz_64))),
                )
                cap_ring.append(mb.add_vertex(p, cap_n, 0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
            for j in range(sd):
                var jn = (j + 1) % sd
                if end_k == 0:
                    mb.add_tri(c_v, cap_ring[jn], cap_ring[j])
                else:
                    mb.add_tri(c_v, cap_ring[j], cap_ring[jn])

    var out = mb^.finish()
    if not smooth:
        return _flat_split_mesh(out)
    _refresh_bounds_safe(out)
    return out^


def heightfield(
    w: Float32,
    d: Float32,
    nx: Int,
    nz: Int,
    height_fn: HeightFn,
    smooth: Bool = True,
) -> NativeMesh:
    """Generates a displaced terrain grid over `[-w/2, +w/2] x [-d/2, +d/2]`."""
    if not (isfinite(w) and isfinite(d)) or w <= Float32(0.0) or d <= Float32(0.0):
        return NativeMesh()
    var cx = max(1, min(512, nx))
    var cz = max(1, min(512, nz))
    var stride = cx + 1
    var ys = List[Float32](capacity=stride * (cz + 1))

    for iz in range(cz + 1):
        var tz = Float32(iz) / Float32(cz)
        var pz = (tz - Float32(0.5)) * d
        for ix in range(cx + 1):
            var tx = Float32(ix) / Float32(cx)
            var px = (tx - Float32(0.5)) * w
            var hy = height_fn(px, pz)
            ys.append(hy if isfinite(hy) else Float32(0.0))

    var dx = w / Float32(cx)
    var dz = d / Float32(cz)
    var mb = MeshBuilder()
    for iz in range(cz + 1):
        var tz = Float32(iz) / Float32(cz)
        var pz = (tz - Float32(0.5)) * d
        var iz_p = max(0, iz - 1)
        var iz_n = min(cz, iz + 1)
        var span_z = Float32(iz_n - iz_p) * dz
        for ix in range(cx + 1):
            var tx = Float32(ix) / Float32(cx)
            var px = (tx - Float32(0.5)) * w
            var ix_p = max(0, ix - 1)
            var ix_n = min(cx, ix + 1)
            var span_x = Float32(ix_n - ix_p) * dx

            var h_l = ys[iz * stride + ix_p]
            var h_r = ys[iz * stride + ix_n]
            var h_d = ys[iz_p * stride + ix]
            var h_u = ys[iz_n * stride + ix]
            var tx_v = Vec3(span_x, h_r - h_l, 0.0)
            var tz_v = Vec3(0.0, h_u - h_d, span_z)
            var nrm = _safe_normal(tz_v.cross(tx_v), Vec3(0.0, 1.0, 0.0))
            _ = mb.add_vertex(Vec3(px, ys[iz * stride + ix], pz), nrm, tx, tz)

    for iz in range(cz):
        for ix in range(cx):
            var i0 = iz * stride + ix
            var i1 = i0 + 1
            var i2 = i0 + stride + 1
            var i3 = i0 + stride
            mb.add_quad(i0, i3, i2, i1)

    var out = mb^.finish()
    if not smooth:
        return _flat_split_mesh(out)
    _refresh_bounds_safe(out)
    return out^


# ============================================================================
# 3. Sculpting & Composition Ops
# ============================================================================


def displace(mesh: NativeMesh, disp_fn: DisplaceFn) -> NativeMesh:
    """Applies `new_pos = disp_fn(pos, normal)` per vertex and safely recomputes smooth normals."""
    var vc = mesh.vertex_count()
    var tc = mesh.triangle_count()
    if vc == 0:
        return NativeMesh()

    var out = mesh.copy()
    _sanitize_positions(out)
    if len(out.normals) != vc * 3:
        out.normals = List[Float32](length=vc * 3, fill=Float32(0.0))
        for vi in range(vc):
            out.normals[vi * 3 + 1] = Float32(1.0)
    var old_normals = out.normals.copy()

    # Weld coincident positions before displacement so flat-shaded/UV-seamed meshes never crack open.
    var pre_welded = _weld_positions(out)
    ref pre_unique_pos = pre_welded[0]
    ref pre_v2p = pre_welded[1]
    var n_pids = len(pre_unique_pos)
    var pid_nrm_acc = List[Vec3](length=n_pids, fill=Vec3(0.0, 0.0, 0.0))
    for vi in range(vc):
        var pid = pre_v2p[vi]
        var vn = _get_norm(out, vi)
        pid_nrm_acc[pid] = pid_nrm_acc[pid] + vn
    var pid_new_pos = List[Vec3](capacity=n_pids)
    for pid in range(n_pids):
        var wp = pre_unique_pos[pid]
        var wn = _safe_normal(pid_nrm_acc[pid], Vec3(0.0, 1.0, 0.0))
        var np = disp_fn(wp, wn)
        pid_new_pos.append(np if _is_finite_v3(np) else wp)
    for vi in range(vc):
        var np = pid_new_pos[pre_v2p[vi]]
        out.positions[vi * 3] = np.x
        out.positions[vi * 3 + 1] = np.y
        out.positions[vi * 3 + 2] = np.z

    if tc > 0:
        # Accumulate area-weighted face normals at welded positions so UV seams stay smooth.
        var welded = _weld_positions(out)
        ref unique_pos = welded[0]
        ref vert_to_pid = welded[1]
        var p_acc = List[Vec3](length=len(unique_pos), fill=Vec3(0.0, 0.0, 0.0))
        var has_idx = len(out.indices) >= tc * 3
        for ti in range(tc):
            var i0 = out.indices[ti * 3] if has_idx else ti * 3
            var i1 = out.indices[ti * 3 + 1] if has_idx else ti * 3 + 1
            var i2 = out.indices[ti * 3 + 2] if has_idx else ti * 3 + 2
            if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
                continue
            var p0 = _get_pos(out, i0)
            var p1 = _get_pos(out, i1)
            var p2 = _get_pos(out, i2)
            var c = (p1 - p0).cross(p2 - p0)
            if not _is_finite_v3(c) or c.length_squared() < Float32(1e-14):
                continue
            p_acc[vert_to_pid[i0]] = p_acc[vert_to_pid[i0]] + c
            p_acc[vert_to_pid[i1]] = p_acc[vert_to_pid[i1]] + c
            p_acc[vert_to_pid[i2]] = p_acc[vert_to_pid[i2]] + c

        for vi in range(vc):
            var fallback = _safe_normal(
                Vec3(old_normals[vi * 3], old_normals[vi * 3 + 1], old_normals[vi * 3 + 2]),
                Vec3(0.0, 1.0, 0.0),
            )
            var n = _safe_normal(p_acc[vert_to_pid[vi]], fallback)
            out.normals[vi * 3] = n.x
            out.normals[vi * 3 + 1] = n.y
            out.normals[vi * 3 + 2] = n.z

    out.tangents = List[Float32]()
    _refresh_bounds_safe(out)
    return out^


def twist(mesh: NativeMesh, angle_rad_per_m: Float32 = 1.0) -> NativeMesh:
    """Twists vertices around the `Y` axis proportionally to `y * angle_rad_per_m`."""
    var vc = mesh.vertex_count()
    if vc == 0:
        return NativeMesh()
    var out = mesh.copy()
    _sanitize_positions(out)
    if not isfinite(angle_rad_per_m) or abs(angle_rad_per_m) < Float32(1e-6):
        _refresh_bounds_safe(out)
        return out^

    var old_normals = out.normals.copy()
    for vi in range(vc):
        var px = out.positions[vi * 3]
        var py = out.positions[vi * 3 + 1]
        var pz = out.positions[vi * 3 + 2]
        var theta = py * angle_rad_per_m
        if not isfinite(theta):
            continue
        var c = det_cos(theta)
        var s = det_sin(theta)
        var nx = px * c - pz * s
        var nz = px * s + pz * c
        if isfinite(nx) and isfinite(nz):
            out.positions[vi * 3] = nx
            out.positions[vi * 3 + 2] = nz

    _recompute_normals_preserving_creases(out, old_normals)
    return out^


def _bend_arc_2d(
    axis_v: Float64,
    trans_v: Float64,
    mid_axis: Float64,
    span_axis: Float64,
    safe_angle: Float64,
) -> Tuple[Float32, Float32]:
    var d = axis_v - mid_axis
    var u = d / span_axis
    var theta = u * safe_angle
    var s = Float64(det_sin(Float32(theta)))
    var c = Float64(det_cos(Float32(theta)))
    var radius_f32 = Float32(span_axis / safe_angle)
    var new_axis: Float64
    var new_trans: Float64
    if not isfinite(radius_f32) or abs(radius_f32) > Float32(1e12):
        var s_half = Float64(det_sin(Float32(theta * 0.5)))
        var sinc_t = (s / theta) if abs(theta) > 1e-6 else (1.0 - theta * theta / 6.0)
        var sinc_h = (s_half / (theta * 0.5)) if abs(theta) > 1e-6 else (1.0 - theta * theta / 24.0)
        new_axis = mid_axis + d * sinc_t + trans_v * s
        new_trans = trans_v * c - 0.5 * d * theta * sinc_h * sinc_h
    else:
        var radius = span_axis / safe_angle
        var r_eff = radius + trans_v
        new_axis = mid_axis + r_eff * s
        new_trans = r_eff * c - radius
    var ax_f = Float32(new_axis)
    var tr_f = Float32(new_trans)
    if not isfinite(ax_f) or not isfinite(tr_f):
        return (Float32(axis_v), Float32(trans_v))
    return (ax_f, tr_f)


def bend(mesh: NativeMesh, angle_rad: Float32 = 0.5) -> NativeMesh:
    """Circular-arc bends along the dominant bounding-box axis (`X`/`Z` arch in `Y`, `Y` curves in `X`)."""
    var vc = mesh.vertex_count()
    if vc == 0:
        return NativeMesh()
    var out = mesh.copy()
    _sanitize_positions(out)
    if not isfinite(angle_rad) or abs(angle_rad) < Float32(1e-5):
        _refresh_bounds_safe(out)
        return out^

    var min_p = _get_pos(out, 0)
    var max_p = min_p
    for vi in range(1, vc):
        var p = _get_pos(out, vi)
        min_p = Vec3(min(min_p.x, p.x), min(min_p.y, p.y), min(min_p.z, p.z))
        max_p = Vec3(max(max_p.x, p.x), max(max_p.y, p.y), max(max_p.z, p.z))
    var span_x = Float64(max_p.x) - Float64(min_p.x)
    var span_y = Float64(max_p.y) - Float64(min_p.y)
    var span_z = Float64(max_p.z) - Float64(min_p.z)
    var mid_x = Float64(min_p.x) * 0.5 + Float64(max_p.x) * 0.5
    var mid_y = Float64(min_p.y) * 0.5 + Float64(max_p.y) * 0.5
    var mid_z = Float64(min_p.z) * 0.5 + Float64(max_p.z) * 0.5
    var safe_angle = Float64(max(Float32(-6.2831853), min(Float32(6.2831853), angle_rad)))
    var old_normals = out.normals.copy()

    if span_x >= span_y and span_x >= span_z and span_x > 1e-5:
        for vi in range(vc):
            var px = Float64(out.positions[vi * 3])
            var py = Float64(out.positions[vi * 3 + 1])
            var res = _bend_arc_2d(px, py, mid_x, span_x, safe_angle)
            out.positions[vi * 3] = res[0]
            out.positions[vi * 3 + 1] = res[1]
    elif span_z > span_x and span_z >= span_y and span_z > 1e-5:
        for vi in range(vc):
            var py = Float64(out.positions[vi * 3 + 1])
            var pz = Float64(out.positions[vi * 3 + 2])
            var res = _bend_arc_2d(pz, py, mid_z, span_z, safe_angle)
            out.positions[vi * 3 + 2] = res[0]
            out.positions[vi * 3 + 1] = res[1]
    elif span_y > 1e-5:
        for vi in range(vc):
            var px = Float64(out.positions[vi * 3])
            var py = Float64(out.positions[vi * 3 + 1])
            var res = _bend_arc_2d(py, px, mid_y, span_y, safe_angle)
            out.positions[vi * 3 + 1] = res[0]
            out.positions[vi * 3] = res[1]

    _recompute_normals_preserving_creases(out, old_normals)
    return out^


def taper(mesh: NativeMesh, factor: Float32 = 0.5) -> NativeMesh:
    """Linearly scales `(x, z)` from `1.0` at `min_y` to `max(0.05, 1.0 - factor)` at `max_y`."""
    var vc = mesh.vertex_count()
    if vc == 0:
        return NativeMesh()
    var out = mesh.copy()
    _sanitize_positions(out)
    if not isfinite(factor) or abs(factor) < Float32(1e-6):
        _refresh_bounds_safe(out)
        return out^

    var min_y = Float64(out.positions[1])
    var max_y = min_y
    for vi in range(1, vc):
        var y = Float64(out.positions[vi * 3 + 1])
        min_y = min(min_y, y)
        max_y = max(max_y, y)
    var span_y = max_y - min_y
    if span_y < 1e-5:
        _refresh_bounds_safe(out)
        return out^

    var old_normals = out.normals.copy()
    var inv_span = 1.0 / span_y
    var safe_factor = max(Float64(-100.0), min(Float64(100.0), Float64(factor)))
    for vi in range(vc):
        var t = (Float64(out.positions[vi * 3 + 1]) - min_y) * inv_span
        var sc = Float32(max(0.05, min(8.0, 1.0 - safe_factor * t)))
        var nx = out.positions[vi * 3] * sc
        var nz = out.positions[vi * 3 + 2] * sc
        if isfinite(nx) and isfinite(nz):
            out.positions[vi * 3] = nx
            out.positions[vi * 3 + 2] = nz

    _recompute_normals_preserving_creases(out, old_normals)
    return out^


def merge(meshes: List[NativeMesh]) -> NativeMesh:
    """Combines non-empty `meshes` into a single `NativeMesh` with normalized vertex attributes."""
    var out = NativeMesh()
    var first_valid = True

    for mi in range(len(meshes)):
        ref m = meshes[mi]
        var vc = m.vertex_count()
        var tc = m.triangle_count()
        if vc == 0 or tc == 0:
            continue
        if first_valid:
            _copy_material_props(out, m)
            first_valid = False

        var base_v = out.vertex_count()
        var has_nrm = len(m.normals) >= vc * 3
        var has_uv = len(m.texcoords) >= vc * 2
        var has_col = len(m.colors) >= vc * 4
        var has_ao = len(m.ao) >= vc

        for vi in range(vc):
            var p = _get_pos(m, vi)
            out.positions.append(p.x)
            out.positions.append(p.y)
            out.positions.append(p.z)
            if has_nrm:
                var n = _safe_normal(Vec3(m.normals[vi * 3], m.normals[vi * 3 + 1], m.normals[vi * 3 + 2]))
                out.normals.append(n.x)
                out.normals.append(n.y)
                out.normals.append(n.z)
            else:
                out.normals.append(Float32(0.0))
                out.normals.append(Float32(1.0))
                out.normals.append(Float32(0.0))
            if has_uv:
                var uv = _get_uv(m, vi)
                out.texcoords.append(uv.x)
                out.texcoords.append(uv.y)
            else:
                out.texcoords.append(Float32(0.0))
                out.texcoords.append(Float32(0.0))
            if has_col:
                out.colors.append(m.colors[vi * 4])
                out.colors.append(m.colors[vi * 4 + 1])
                out.colors.append(m.colors[vi * 4 + 2])
                out.colors.append(m.colors[vi * 4 + 3])
            else:
                out.colors.append(UInt8(255))
                out.colors.append(UInt8(255))
                out.colors.append(UInt8(255))
                out.colors.append(UInt8(255))
            out.ao.append(m.ao[vi] if has_ao else UInt8(255))

        var has_idx = len(m.indices) >= tc * 3
        for ti in range(tc):
            var i0 = m.indices[ti * 3] if has_idx else ti * 3
            var i1 = m.indices[ti * 3 + 1] if has_idx else ti * 3 + 1
            var i2 = m.indices[ti * 3 + 2] if has_idx else ti * 3 + 2
            if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
                continue
            out.indices.append(base_v + i0)
            out.indices.append(base_v + i1)
            out.indices.append(base_v + i2)

    if first_valid:
        return NativeMesh()
    out.tangents = List[Float32]()
    _refresh_bounds_safe(out)
    return out^


def recompute_normals(mesh: NativeMesh, angle_deg: Float32 = 60.0) -> NativeMesh:
    """Recomputes vertex normals with position welding (`eps=1e-5`) and crease threshold `angle_deg` (`0..180`)."""
    var vc = mesh.vertex_count()
    var tc = mesh.triangle_count()
    if vc == 0 or tc == 0:
        var empty_copy = mesh.copy()
        _sanitize_positions(empty_copy)
        _refresh_bounds_safe(empty_copy)
        return empty_copy^

    var safe_deg = max(Float32(0.0), min(Float32(180.0), angle_deg if isfinite(angle_deg) else Float32(60.0)))
    var cos_thresh = det_cos(safe_deg * (PI / Float32(180.0))) - Float32(1e-4)

    var welded = _weld_positions(mesh)
    ref unique_pos = welded[0]
    ref vert_to_pid = welded[1]
    var num_pos = len(unique_pos)

    var has_idx = len(mesh.indices) >= tc * 3
    var tri_verts = List[Int](capacity=tc * 3)
    var tri_area_n = List[Vec3](capacity=tc)
    var tri_unit_n = List[Vec3](capacity=tc)
    var pos_tris = List[List[Int]](length=num_pos, fill=List[Int]())

    for ti in range(tc):
        var i0 = mesh.indices[ti * 3] if has_idx else ti * 3
        var i1 = mesh.indices[ti * 3 + 1] if has_idx else ti * 3 + 1
        var i2 = mesh.indices[ti * 3 + 2] if has_idx else ti * 3 + 2
        if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
            continue
        var p0 = _get_pos(mesh, i0)
        var p1 = _get_pos(mesh, i1)
        var p2 = _get_pos(mesh, i2)
        var c = (p1 - p0).cross(p2 - p0)
        var face_n = _safe_normal(c, Vec3(0.0, 1.0, 0.0))
        var valid_ti = len(tri_area_n)
        tri_verts.append(i0)
        tri_verts.append(i1)
        tri_verts.append(i2)
        tri_area_n.append(c if _is_finite_v3(c) else Vec3(0.0, 1.0, 0.0))
        tri_unit_n.append(face_n)
        pos_tris[vert_to_pid[i0]].append(valid_ti)
        pos_tris[vert_to_pid[i1]].append(valid_ti)
        pos_tris[vert_to_pid[i2]].append(valid_ti)

    var valid_tc = len(tri_area_n)
    if valid_tc == 0:
        return NativeMesh()

    var out = NativeMesh()
    _copy_material_props(out, mesh)
    var has_col = len(mesh.colors) >= vc * 4
    var has_ao = len(mesh.ao) >= vc

    # Deduplicate output vertices by `(pid, quantized_normal, quantized_uv)`
    var out_buckets = Dict[UInt64, Int]()
    var out_bucket_lists = List[List[Int]]()
    var out_pids = List[Int]()
    var out_nqs = List[Tuple[Int, Int, Int]]()
    var out_uqs = List[Tuple[Int, Int]]()

    for ti in range(valid_tc):
        var fn_ti = tri_unit_n[ti]
        for k in range(3):
            var vi = tri_verts[ti * 3 + k]
            var pid = vert_to_pid[vi]
            var acc = Vec3(0.0, 0.0, 0.0)
            ref inc = pos_tris[pid]
            for ii in range(len(inc)):
                var tj = inc[ii]
                if fn_ti.dot(tri_unit_n[tj]) >= cos_thresh:
                    acc = acc + tri_area_n[tj]
            var cn = _safe_normal(acc, fn_ti)
            var uv = _get_uv(mesh, vi)
            var nq = _quant_pos(cn, 10000.0)
            var uq = (_quant_coord(uv.x, 100000.0), _quant_coord(uv.y, 100000.0))
            var key = _quant_key_i3(pid ^ (uq[0] * 73856093), nq[0] * 19349663 + nq[1], nq[2] ^ (uq[1] * 83492791))

            var found = -1
            var b_opt = out_buckets.get(key)
            if b_opt:
                ref bucket = out_bucket_lists[b_opt.value()]
                for bi in range(len(bucket)):
                    var oi = bucket[bi]
                    var onq = out_nqs[oi]
                    var ouq = out_uqs[oi]
                    if (
                        out_pids[oi] == pid
                        and onq[0] == nq[0] and onq[1] == nq[1] and onq[2] == nq[2]
                        and ouq[0] == uq[0] and ouq[1] == uq[1]
                    ):
                        found = oi
                        break
            if found < 0:
                found = out.vertex_count()
                var p = unique_pos[pid]
                out.positions.append(p.x)
                out.positions.append(p.y)
                out.positions.append(p.z)
                out.normals.append(cn.x)
                out.normals.append(cn.y)
                out.normals.append(cn.z)
                out.texcoords.append(uv.x)
                out.texcoords.append(uv.y)
                if has_col:
                    out.colors.append(mesh.colors[vi * 4])
                    out.colors.append(mesh.colors[vi * 4 + 1])
                    out.colors.append(mesh.colors[vi * 4 + 2])
                    out.colors.append(mesh.colors[vi * 4 + 3])
                else:
                    out.colors.append(UInt8(255))
                    out.colors.append(UInt8(255))
                    out.colors.append(UInt8(255))
                    out.colors.append(UInt8(255))
                out.ao.append(mesh.ao[vi] if has_ao else UInt8(255))
                out_pids.append(pid)
                out_nqs.append(nq)
                out_uqs.append(uq)
                if b_opt:
                    out_bucket_lists[b_opt.value()].append(found)
                else:
                    var bl = len(out_bucket_lists)
                    var nl = List[Int]()
                    nl.append(found)
                    out_bucket_lists.append(nl^)
                    out_buckets[key] = bl
            out.indices.append(found)

    _refresh_bounds_safe(out)
    return out^


def subdivide(mesh: NativeMesh, levels: Int = 1) -> NativeMesh:
    """Catmull-Clark subdivides `mesh` via `SubdCage` (`levels` clamped to `0..5` and `<=250k` tris)."""
    var vc = mesh.vertex_count()
    var tc = mesh.triangle_count()
    if vc == 0 or tc == 0:
        return NativeMesh()

    var req = max(0, min(5, levels))
    if req == 0:
        var out0 = mesh.copy()
        _sanitize_positions(out0)
        _refresh_bounds_safe(out0)
        return out0^

    # Compute safe iteration count respecting triangle cap
    var eff_iters = 0
    var est_faces = tc
    for lv in range(1, req + 1):
        var next_quads = (est_faces * 3) if lv == 1 else (est_faces * 4)
        if next_quads * 2 > _MAX_SUBDIV_TRIS:
            break
        est_faces = next_quads
        eff_iters = lv
    if eff_iters == 0:
        var out_cap = mesh.copy()
        _sanitize_positions(out_cap)
        _refresh_bounds_safe(out_cap)
        return out_cap^

    var welded = _weld_positions(mesh)
    ref unique_pos = welded[0]
    ref vert_to_pid = welded[1]

    var cage = SubdCage()
    for pid in range(len(unique_pos)):
        _ = cage.add_vert(unique_pos[pid])

    var has_idx = len(mesh.indices) >= tc * 3
    for ti in range(tc):
        var i0 = mesh.indices[ti * 3] if has_idx else ti * 3
        var i1 = mesh.indices[ti * 3 + 1] if has_idx else ti * 3 + 1
        var i2 = mesh.indices[ti * 3 + 2] if has_idx else ti * 3 + 2
        if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
            continue
        var p0 = vert_to_pid[i0]
        var p1 = vert_to_pid[i1]
        var p2 = vert_to_pid[i2]
        if p0 == p1 or p1 == p2 or p2 == p0:
            continue
        var u0 = cage.add_uv(_get_uv(mesh, i0))
        var u1 = cage.add_uv(_get_uv(mesh, i1))
        var u2 = cage.add_uv(_get_uv(mesh, i2))
        cage.face_verts.append(p0)
        cage.face_verts.append(p1)
        cage.face_verts.append(p2)
        cage.face_uvs.append(u0)
        cage.face_uvs.append(u1)
        cage.face_uvs.append(u2)
        cage.face_offsets.append(len(cage.face_verts))
        cage.face_group.append(0)

    if cage.num_faces() == 0:
        return NativeMesh()

    var out = subdivide_to_mesh(cage, levels=eff_iters)
    _copy_material_props(out, mesh)
    _sanitize_positions(out)
    _refresh_bounds_safe(out)
    return out^
