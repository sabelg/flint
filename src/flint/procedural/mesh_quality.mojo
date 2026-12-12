"""Pure-Mojo Mesh Topology Quality Analyzer, 3D-Print Checker & Auto-Repair.

Inspects `NativeMesh` assets for manifoldness, watertightness, winding
consistency, loose/duplicate vertices, degenerate/sliver faces, >45 deg print
overhangs, and UV coverage, and provides one-call topological auto-repair.
"""
from std.collections import Dict, List
from std.math import floor, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec3


struct MeshQualityReport(Copyable, Movable):
    var vertex_count: Int
    var triangle_count: Int
    var unique_edges: Int
    var non_manifold_edges: Int
    var boundary_open_edges: Int
    var flipped_winding_edges: Int
    var loose_vertices: Int
    var duplicate_vertices: Int
    var zero_area_faces: Int
    var sliver_faces: Int
    var overhang_faces_deg45: Int
    var has_uvs: Bool
    var out_of_bounds_uvs: Int
    var bounds_min: Vec3
    var bounds_max: Vec3
    var is_watertight: Bool
    var is_manifold: Bool
    var consistent_winding: Bool
    var health_score: Int
    var recommendations: List[String]

    def __init__(out self):
        self.vertex_count = 0
        self.triangle_count = 0
        self.unique_edges = 0
        self.non_manifold_edges = 0
        self.boundary_open_edges = 0
        self.flipped_winding_edges = 0
        self.loose_vertices = 0
        self.duplicate_vertices = 0
        self.zero_area_faces = 0
        self.sliver_faces = 0
        self.overhang_faces_deg45 = 0
        self.has_uvs = False
        self.out_of_bounds_uvs = 0
        self.bounds_min = Vec3(0.0, 0.0, 0.0)
        self.bounds_max = Vec3(0.0, 0.0, 0.0)
        self.is_watertight = False
        self.is_manifold = False
        self.consistent_winding = False
        self.health_score = 0
        self.recommendations = List[String]()


struct MeshRepairReport(Copyable, Movable):
    var vertices_before: Int
    var vertices_after: Int
    var triangles_before: Int
    var triangles_after: Int
    var welded_vertices: Int
    var dropped_degenerate_triangles: Int
    var removed_loose_vertices: Int
    var recomputed_normals: Bool

    def __init__(out self):
        self.vertices_before = 0
        self.vertices_after = 0
        self.triangles_before = 0
        self.triangles_after = 0
        self.welded_vertices = 0
        self.dropped_degenerate_triangles = 0
        self.removed_loose_vertices = 0
        self.recomputed_normals = False


@always_inline
def _quant_key(x: Float32, y: Float32, z: Float32, inv_tol: Float64) -> String:
    var qx = Int(floor(Float64(x) * inv_tol + 0.5))
    var qy = Int(floor(Float64(y) * inv_tol + 0.5))
    var qz = Int(floor(Float64(z) * inv_tol + 0.5))
    return String(qx) + "," + String(qy) + "," + String(qz)


@always_inline
def _quant_pos_norm_key(
    x: Float32,
    y: Float32,
    z: Float32,
    nx: Float32,
    ny: Float32,
    nz: Float32,
    inv_tol: Float64,
) -> String:
    var qx = Int(floor(Float64(x) * inv_tol + 0.5))
    var qy = Int(floor(Float64(y) * inv_tol + 0.5))
    var qz = Int(floor(Float64(z) * inv_tol + 0.5))
    var qnx = Int(floor(Float64(nx) * 1000.0 + 0.5))
    var qny = Int(floor(Float64(ny) * 1000.0 + 0.5))
    var qnz = Int(floor(Float64(nz) * 1000.0 + 0.5))
    return (
        String(qx) + "," + String(qy) + "," + String(qz)
        + "|" + String(qnx) + "," + String(qny) + "," + String(qnz)
    )


def _edge_key(a: Int, b: Int) -> UInt64:
    var lo = a if a < b else b
    var hi = b if a < b else a
    return (UInt64(lo) << 32) | UInt64(hi)


def _vert_pos(mesh: NativeMesh, idx: Int) -> Vec3:
    var b = idx * 3
    return Vec3(mesh.positions[b], mesh.positions[b + 1], mesh.positions[b + 2])


def analyze_mesh_quality(mesh: NativeMesh, weld_tol: Float32 = 1e-5) -> MeshQualityReport:
    """Runs full topological, geometric, 3D-print overhang, and UV QA on a `NativeMesh`."""
    var rep = MeshQualityReport()
    var n_verts = len(mesh.positions) // 3
    var n_tris = len(mesh.indices) // 3
    rep.vertex_count = n_verts
    rep.triangle_count = n_tris

    if n_verts == 0:
        rep.recommendations.append("Mesh has zero vertices; generate or import geometry before QA.")
        return rep^

    var has_normals = len(mesh.normals) >= n_verts * 3
    var tol = weld_tol if weld_tol > 1e-9 else Float32(1e-5)
    var inv_tol = 1.0 / Float64(tol)

    # Spatial welding map (for topological edge adjacency even across hard-normal seams)
    # and duplicate detector (coincident position + matching normal when normals exist).
    var spatial_map = Dict[String, Int]()
    var spatial_id = List[Int](length=n_verts, fill=0)
    var next_spatial = 0

    var exact_map = Dict[String, Int]()
    var dup_count = 0

    var min_p = _vert_pos(mesh, 0)
    var max_p = min_p

    for vi in range(n_verts):
        var p = _vert_pos(mesh, vi)
        if p.x < min_p.x:
            min_p.x = p.x
        if p.y < min_p.y:
            min_p.y = p.y
        if p.z < min_p.z:
            min_p.z = p.z
        if p.x > max_p.x:
            max_p.x = p.x
        if p.y > max_p.y:
            max_p.y = p.y
        if p.z > max_p.z:
            max_p.z = p.z

        var sk = _quant_key(p.x, p.y, p.z, inv_tol)
        if sk in spatial_map:
            try:
                spatial_id[vi] = spatial_map[sk]
            except:
                spatial_id[vi] = 0
        else:
            spatial_map[sk] = next_spatial
            spatial_id[vi] = next_spatial
            next_spatial += 1

        var ek: String
        if has_normals:
            var nb = vi * 3
            ek = _quant_pos_norm_key(
                p.x, p.y, p.z, mesh.normals[nb], mesh.normals[nb + 1], mesh.normals[nb + 2], inv_tol
            )
        else:
            ek = sk
        if ek in exact_map:
            dup_count += 1
        else:
            exact_map[ek] = vi

    rep.bounds_min = min_p
    rep.bounds_max = max_p
    rep.duplicate_vertices = dup_count

    # UV coverage & [0, 1] bounds audit
    var n_uvs = len(mesh.texcoords) // 2
    rep.has_uvs = n_uvs >= n_verts and n_verts > 0
    if n_uvs > 0:
        var oob = 0
        for ui in range(n_uvs):
            var u = mesh.texcoords[ui * 2]
            var v = mesh.texcoords[ui * 2 + 1]
            if u < -1e-4 or u > 1.0001 or v < -1e-4 or v > 1.0001:
                oob += 1
        rep.out_of_bounds_uvs = oob

    # Triangle, edge manifoldness, winding consistency, sliver & overhang checks
    var used_vert = List[Bool](length=n_verts, fill=False)
    var edge_to_slot = Dict[UInt64, Int]()
    var edge_fwd = List[Int]()
    var edge_rev = List[Int]()

    for ti in range(n_tris):
        var i0 = mesh.indices[ti * 3]
        var i1 = mesh.indices[ti * 3 + 1]
        var i2 = mesh.indices[ti * 3 + 2]
        if i0 < 0 or i0 >= n_verts or i1 < 0 or i1 >= n_verts or i2 < 0 or i2 >= n_verts:
            rep.zero_area_faces += 1
            continue
        used_vert[i0] = True
        used_vert[i1] = True
        used_vert[i2] = True

        var p0 = _vert_pos(mesh, i0)
        var p1 = _vert_pos(mesh, i1)
        var p2 = _vert_pos(mesh, i2)
        var e01 = p1 - p0
        var e02 = p2 - p0
        var e12 = p2 - p1
        var cx = e01.y * e02.z - e01.z * e02.y
        var cy = e01.z * e02.x - e01.x * e02.z
        var cz = e01.x * e02.y - e01.y * e02.x
        var cross_len = sqrt(Float64(cx) * Float64(cx) + Float64(cy) * Float64(cy) + Float64(cz) * Float64(cz))
        var area = 0.5 * cross_len

        if area < 1e-10:
            rep.zero_area_faces += 1
        else:
            var l0 = sqrt(Float64(e01.x) * Float64(e01.x) + Float64(e01.y) * Float64(e01.y) + Float64(e01.z) * Float64(e01.z))
            var l1 = sqrt(Float64(e02.x) * Float64(e02.x) + Float64(e02.y) * Float64(e02.y) + Float64(e02.z) * Float64(e02.z))
            var l2 = sqrt(Float64(e12.x) * Float64(e12.x) + Float64(e12.y) * Float64(e12.y) + Float64(e12.z) * Float64(e12.z))
            var max_e = l0
            if l1 > max_e:
                max_e = l1
            if l2 > max_e:
                max_e = l2
            var aspect = (max_e * max_e) / (2.0 * area)
            if aspect > 20.0:
                rep.sliver_faces += 1
            var ny = Float64(cy) / cross_len
            if ny < -0.70710678:
                rep.overhang_faces_deg45 += 1

        var s0 = spatial_id[i0]
        var s1 = spatial_id[i1]
        var s2 = spatial_id[i2]
        var ea: Array[Int, 3] = [s0, s1, s2]
        var eb: Array[Int, 3] = [s1, s2, s0]
        for k in range(3):
            var a = ea[k]
            var b = eb[k]
            if a == b:
                continue
            var ek = _edge_key(a, b)
            var slot: Int
            if ek in edge_to_slot:
                try:
                    slot = edge_to_slot[ek]
                except:
                    slot = 0
            else:
                slot = len(edge_fwd)
                edge_to_slot[ek] = slot
                edge_fwd.append(0)
                edge_rev.append(0)
            if a < b:
                edge_fwd[slot] += 1
            else:
                edge_rev[slot] += 1

    var loose = 0
    for vi in range(n_verts):
        if not used_vert[vi]:
            loose += 1
    rep.loose_vertices = loose

    rep.unique_edges = len(edge_fwd)
    for ei in range(len(edge_fwd)):
        var tot = edge_fwd[ei] + edge_rev[ei]
        if tot == 1:
            rep.boundary_open_edges += 1
        elif tot > 2:
            rep.non_manifold_edges += 1
        elif tot == 2:
            if edge_fwd[ei] != 1:
                rep.flipped_winding_edges += 1

    rep.is_manifold = rep.non_manifold_edges == 0 and n_tris > 0
    rep.is_watertight = rep.is_manifold and rep.boundary_open_edges == 0
    rep.consistent_winding = rep.flipped_winding_edges == 0 and n_tris > 0

    # Weighted 0..100 health score & actionable recommendations
    var score = 100
    if rep.non_manifold_edges > 0:
        score -= min(30, 10 + rep.non_manifold_edges * 2)
        rep.recommendations.append(
            "Fix " + String(rep.non_manifold_edges) + " non-manifold edges (>2 incident triangles)."
        )
    if rep.boundary_open_edges > 0:
        score -= min(25, 8 + rep.boundary_open_edges)
        rep.recommendations.append(
            "Close " + String(rep.boundary_open_edges) + " open boundary edges to make the mesh watertight."
        )
    if rep.flipped_winding_edges > 0:
        score -= min(20, 6 + rep.flipped_winding_edges * 2)
        rep.recommendations.append(
            "Recalculate consistent outward normals (" + String(rep.flipped_winding_edges) + " flipped-winding seams)."
        )
    if rep.zero_area_faces > 0:
        score -= min(15, 5 + rep.zero_area_faces * 2)
        rep.recommendations.append(
            "Remove " + String(rep.zero_area_faces) + " degenerate zero-area triangles via repair_mesh_topology."
        )
    if rep.loose_vertices > 0:
        score -= min(10, 3 + rep.loose_vertices)
        rep.recommendations.append(
            "Compact " + String(rep.loose_vertices) + " unreferenced loose vertices."
        )
    if rep.duplicate_vertices > 0:
        score -= min(10, 2 + rep.duplicate_vertices // 4)
        rep.recommendations.append(
            "Weld " + String(rep.duplicate_vertices) + " redundant duplicate vertices."
        )
    if rep.sliver_faces > 0:
        score -= min(10, 2 + rep.sliver_faces)
        rep.recommendations.append(
            "Retopologize " + String(rep.sliver_faces) + " high-aspect sliver triangles (>20:1)."
        )
    if rep.overhang_faces_deg45 > 0:
        rep.recommendations.append(
            "3D-print note: " + String(rep.overhang_faces_deg45) + " faces exceed 45-deg overhang; add supports or reorient."
        )
    if not rep.has_uvs:
        rep.recommendations.append("Add UV coordinates before PBR texture baking.")
    elif rep.out_of_bounds_uvs > 0:
        rep.recommendations.append(
            "Pack " + String(rep.out_of_bounds_uvs) + " UV vertices back inside [0, 1] space."
        )

    rep.health_score = max(0, min(100, score))
    return rep^


def repair_mesh_topology(
    mesh: NativeMesh,
    weld_tol: Float32 = 1e-5,
    preserve_hard_normals: Bool = True,
) -> Tuple[NativeMesh, MeshRepairReport]:
    """Welds redundant duplicate vertices, drops degenerate faces, and compacts loose vertices."""
    var rep = MeshRepairReport()
    var n_verts = len(mesh.positions) // 3
    var n_tris = len(mesh.indices) // 3
    rep.vertices_before = n_verts
    rep.triangles_before = n_tris

    var out = NativeMesh()
    out.name = mesh.name
    out.material_name = mesh.material_name
    out.base_color = mesh.base_color
    out.roughness = mesh.roughness
    out.metallic = mesh.metallic
    out.texture = mesh.texture
    out.normal_orm_texture = mesh.normal_orm_texture
    out.orm_texture = mesh.orm_texture
    out.occlusion_texture = mesh.occlusion_texture
    out.base_texcoord = mesh.base_texcoord
    out.normal_texcoord = mesh.normal_texcoord
    out.metal_rough_texcoord = mesh.metal_rough_texcoord
    out.occlusion_texcoord = mesh.occlusion_texcoord
    out.occlusion_strength = mesh.occlusion_strength
    out.emissive_texture = mesh.emissive_texture
    out.emissive_texcoord = mesh.emissive_texcoord
    out.emissive_color = mesh.emissive_color
    out.emissive_strength = mesh.emissive_strength
    out.clearcoat = mesh.clearcoat
    out.clearcoat_roughness = mesh.clearcoat_roughness
    out.specular_factor = mesh.specular_factor
    out.iridescence = mesh.iridescence
    out.iridescence_thickness_nm = mesh.iridescence_thickness_nm
    out.iridescence_ior = mesh.iridescence_ior
    out.sheen_color = mesh.sheen_color
    out.sheen_roughness = mesh.sheen_roughness
    out.skin = mesh.skin
    out.alpha_mode = mesh.alpha_mode
    out.alpha_cutoff = mesh.alpha_cutoff
    out.double_sided = mesh.double_sided

    if n_verts == 0 or n_tris == 0:
        return (out^, rep^)

    var has_normals = len(mesh.normals) >= n_verts * 3
    var has_tangents = len(mesh.tangents) >= n_verts * 4
    var has_uvs = len(mesh.texcoords) >= n_verts * 2
    var has_uvs1 = len(mesh.texcoords1) >= n_verts * 2
    var has_colors = len(mesh.colors) >= n_verts * 4
    var has_ao = len(mesh.ao) >= n_verts
    var has_joints = len(mesh.joints) >= n_verts * 4
    var has_weights = len(mesh.weights) >= n_verts * 4
    var has_centers = len(mesh.centers) >= n_verts * 3
    var tol = weld_tol if weld_tol > 1e-9 else Float32(1e-5)
    var inv_tol = 1.0 / Float64(tol)

    # Step 1: Weld vertices into canonical slots.
    var key_to_welded = Dict[String, Int]()
    var old_to_welded = List[Int](length=n_verts, fill=0)
    var welded_src = List[Int]()
    for vi in range(n_verts):
        var p = _vert_pos(mesh, vi)
        var k: String
        if preserve_hard_normals and has_normals:
            var nb = vi * 3
            k = _quant_pos_norm_key(
                p.x, p.y, p.z, mesh.normals[nb], mesh.normals[nb + 1], mesh.normals[nb + 2], inv_tol
            )
        else:
            k = _quant_key(p.x, p.y, p.z, inv_tol)
        if k in key_to_welded:
            try:
                old_to_welded[vi] = key_to_welded[k]
            except:
                old_to_welded[vi] = 0
            rep.welded_vertices += 1
        else:
            var wid = len(welded_src)
            key_to_welded[k] = wid
            old_to_welded[vi] = wid
            welded_src.append(vi)

    # Step 2: Remap triangles and drop out-of-range / collapsed / zero-area triangles.
    var n_welded = len(welded_src)
    var used_welded = List[Bool](length=n_welded, fill=False)
    var kept_tris = List[Int]()
    for ti in range(n_tris):
        var o0 = mesh.indices[ti * 3]
        var o1 = mesh.indices[ti * 3 + 1]
        var o2 = mesh.indices[ti * 3 + 2]
        if o0 < 0 or o0 >= n_verts or o1 < 0 or o1 >= n_verts or o2 < 0 or o2 >= n_verts:
            rep.dropped_degenerate_triangles += 1
            continue
        var w0 = old_to_welded[o0]
        var w1 = old_to_welded[o1]
        var w2 = old_to_welded[o2]
        if w0 == w1 or w1 == w2 or w2 == w0:
            rep.dropped_degenerate_triangles += 1
            continue
        var p0 = _vert_pos(mesh, welded_src[w0])
        var p1 = _vert_pos(mesh, welded_src[w1])
        var p2 = _vert_pos(mesh, welded_src[w2])
        var e01 = p1 - p0
        var e02 = p2 - p0
        var cx = e01.y * e02.z - e01.z * e02.y
        var cy = e01.z * e02.x - e01.x * e02.z
        var cz = e01.x * e02.y - e01.y * e02.x
        var area = 0.5 * sqrt(Float64(cx) * Float64(cx) + Float64(cy) * Float64(cy) + Float64(cz) * Float64(cz))
        if area < 1e-10:
            rep.dropped_degenerate_triangles += 1
            continue
        used_welded[w0] = True
        used_welded[w1] = True
        used_welded[w2] = True
        kept_tris.append(w0)
        kept_tris.append(w1)
        kept_tris.append(w2)

    # Step 3: Compact loose/unreferenced vertices.
    var welded_to_final = List[Int](length=n_welded, fill=-1)
    var final_count = 0
    for wi in range(n_welded):
        if not used_welded[wi]:
            rep.removed_loose_vertices += 1
            continue
        welded_to_final[wi] = final_count
        final_count += 1
        var sv = welded_src[wi]
        var pb = sv * 3
        out.positions.append(mesh.positions[pb])
        out.positions.append(mesh.positions[pb + 1])
        out.positions.append(mesh.positions[pb + 2])
        if has_normals:
            out.normals.append(mesh.normals[pb])
            out.normals.append(mesh.normals[pb + 1])
            out.normals.append(mesh.normals[pb + 2])
        if has_tangents:
            var tb = sv * 4
            out.tangents.append(mesh.tangents[tb])
            out.tangents.append(mesh.tangents[tb + 1])
            out.tangents.append(mesh.tangents[tb + 2])
            out.tangents.append(mesh.tangents[tb + 3])
        if has_uvs:
            var ub = sv * 2
            out.texcoords.append(mesh.texcoords[ub])
            out.texcoords.append(mesh.texcoords[ub + 1])
        if has_uvs1:
            var ub1 = sv * 2
            out.texcoords1.append(mesh.texcoords1[ub1])
            out.texcoords1.append(mesh.texcoords1[ub1 + 1])
        if has_colors:
            var cb = sv * 4
            out.colors.append(mesh.colors[cb])
            out.colors.append(mesh.colors[cb + 1])
            out.colors.append(mesh.colors[cb + 2])
            out.colors.append(mesh.colors[cb + 3])
        if has_ao:
            out.ao.append(mesh.ao[sv])
        if has_joints:
            var jb = sv * 4
            out.joints.append(mesh.joints[jb])
            out.joints.append(mesh.joints[jb + 1])
            out.joints.append(mesh.joints[jb + 2])
            out.joints.append(mesh.joints[jb + 3])
        if has_weights:
            var wb = sv * 4
            out.weights.append(mesh.weights[wb])
            out.weights.append(mesh.weights[wb + 1])
            out.weights.append(mesh.weights[wb + 2])
            out.weights.append(mesh.weights[wb + 3])
        if has_centers:
            out.centers.append(mesh.centers[pb])
            out.centers.append(mesh.centers[pb + 1])
            out.centers.append(mesh.centers[pb + 2])

    if mesh.morph_count > 0 and final_count > 0 and len(mesh.morph_positions) >= mesh.morph_count * n_verts * 3:
        out.morph_count = mesh.morph_count
        out.morph_names = mesh.morph_names.copy()
        var has_morph_normals = len(mesh.morph_normals) >= mesh.morph_count * n_verts * 3
        out.morph_positions.reserve(mesh.morph_count * final_count * 3)
        if has_morph_normals:
            out.morph_normals.reserve(mesh.morph_count * final_count * 3)
        for mi in range(mesh.morph_count):
            var m_base = mi * n_verts * 3
            for wi in range(n_welded):
                if not used_welded[wi]:
                    continue
                var mb = m_base + welded_src[wi] * 3
                out.morph_positions.append(mesh.morph_positions[mb])
                out.morph_positions.append(mesh.morph_positions[mb + 1])
                out.morph_positions.append(mesh.morph_positions[mb + 2])
                if has_morph_normals:
                    out.morph_normals.append(mesh.morph_normals[mb])
                    out.morph_normals.append(mesh.morph_normals[mb + 1])
                    out.morph_normals.append(mesh.morph_normals[mb + 2])

    for k in range(len(kept_tris)):
        out.indices.append(welded_to_final[kept_tris[k]])

    # Step 4: Recompute smooth area-weighted vertex normals if normals were absent.
    if not has_normals and final_count > 0:
        rep.recomputed_normals = True
        var acc_x = List[Float64](length=final_count, fill=0.0)
        var acc_y = List[Float64](length=final_count, fill=0.0)
        var acc_z = List[Float64](length=final_count, fill=0.0)
        var nt_out = len(out.indices) // 3
        for ti in range(nt_out):
            var a = out.indices[ti * 3]
            var b = out.indices[ti * 3 + 1]
            var c = out.indices[ti * 3 + 2]
            var pa = _vert_pos(out, a)
            var pb = _vert_pos(out, b)
            var pc = _vert_pos(out, c)
            var e1 = pb - pa
            var e2 = pc - pa
            var nx = Float64(e1.y * e2.z - e1.z * e2.y)
            var ny = Float64(e1.z * e2.x - e1.x * e2.z)
            var nz = Float64(e1.x * e2.y - e1.y * e2.x)
            acc_x[a] += nx; acc_y[a] += ny; acc_z[a] += nz
            acc_x[b] += nx; acc_y[b] += ny; acc_z[b] += nz
            acc_x[c] += nx; acc_y[c] += ny; acc_z[c] += nz
        for vi in range(final_count):
            var l = sqrt(acc_x[vi] * acc_x[vi] + acc_y[vi] * acc_y[vi] + acc_z[vi] * acc_z[vi])
            if l > 1e-12:
                out.normals.append(Float32(acc_x[vi] / l))
                out.normals.append(Float32(acc_y[vi] / l))
                out.normals.append(Float32(acc_z[vi] / l))
            else:
                out.normals.append(Float32(0.0))
                out.normals.append(Float32(1.0))
                out.normals.append(Float32(0.0))

    rep.vertices_after = final_count
    rep.triangles_after = len(out.indices) // 3
    return (out^, rep^)


# ---------------------------------------------------------------------------
# Watertight Repair (BFS Winding, Hole Triangulation, Non-Manifold Split) & BVH Printability
# ---------------------------------------------------------------------------


def _undir_edge_key_mq(a: Int, b: Int) -> UInt64:
    var lo = a if a < b else b
    var hi = b if a < b else a
    return (UInt64(lo) << UInt64(32)) | UInt64(hi)


def compute_signed_volume(mesh: NativeMesh) -> Float64:
    """Exact polyhedral signed volume (positive for outward-oriented closed manifold)."""
    var nt = len(mesh.indices) // 3
    var vol6 = Float64(0.0)
    for t in range(nt):
        var p0 = _vert_pos(mesh, mesh.indices[t * 3])
        var p1 = _vert_pos(mesh, mesh.indices[t * 3 + 1])
        var p2 = _vert_pos(mesh, mesh.indices[t * 3 + 2])
        var cr = p1.cross(p2)
        vol6 += Float64(p0.dot(cr))
    return vol6 / 6.0


def fix_winding_consistent_outward(mut mesh: NativeMesh) -> Int:
    """BFS winding propagation across shared edges + signed-volume outward orientation.
    Returns number of triangles flipped."""
    var nt = len(mesh.indices) // 3
    if nt == 0:
        return 0

    # Map undirected edge -> incident (tri_idx, directed_a, directed_b)
    var edge_tris = Dict[UInt64, List[Int]]()
    for t in range(nt):
        var i0 = mesh.indices[t * 3]
        var i1 = mesh.indices[t * 3 + 1]
        var i2 = mesh.indices[t * 3 + 2]
        var ks = [_undir_edge_key_mq(i0, i1), _undir_edge_key_mq(i1, i2), _undir_edge_key_mq(i2, i0)]
        for ei in range(3):
            var k = ks[ei]
            if k not in edge_tris:
                edge_tris[k] = List[Int]()
            try:
                edge_tris[k].append(t)
            except:
                pass

    var visited = List[Bool](length=nt, fill=False)
    var flipped_cnt = 0

    for seed in range(nt):
        if visited[seed]:
            continue
        var queue = List[Int]()
        var comp = List[Int]()
        queue.append(seed)
        visited[seed] = True
        var qh = 0
        while qh < len(queue):
            var cur = queue[qh]
            qh += 1
            comp.append(cur)
            var ca = mesh.indices[cur * 3]
            var cb = mesh.indices[cur * 3 + 1]
            var cc = mesh.indices[cur * 3 + 2]
            var c_edges_a = [ca, cb, cc]
            var c_edges_b = [cb, cc, ca]
            for ei in range(3):
                var u = c_edges_a[ei]
                var v = c_edges_b[ei]
                var k = _undir_edge_key_mq(u, v)
                if k not in edge_tris:
                    continue
                var nb: Int
                try:
                    ref inc = edge_tris[k]
                    if len(inc) != 2:
                        continue
                    nb = inc[0] if inc[1] == cur else inc[1]
                except:
                    continue
                if visited[nb]:
                    continue
                # Check whether nb traverses (u -> v) in the SAME direction (inconsistent!)
                var na = mesh.indices[nb * 3]
                var nb_v = mesh.indices[nb * 3 + 1]
                var nc = mesh.indices[nb * 3 + 2]
                var same_dir = (na == u and nb_v == v) or (nb_v == u and nc == v) or (nc == u and na == v)
                if same_dir:
                    mesh.indices[nb * 3 + 1] = nc
                    mesh.indices[nb * 3 + 2] = nb_v
                    flipped_cnt += 1
                visited[nb] = True
                queue.append(nb)

        # Check component signed volume; if negative, flip whole component outward
        var comp_vol6 = Float64(0.0)
        for ci in range(len(comp)):
            var t = comp[ci]
            var p0 = _vert_pos(mesh, mesh.indices[t * 3])
            var p1 = _vert_pos(mesh, mesh.indices[t * 3 + 1])
            var p2 = _vert_pos(mesh, mesh.indices[t * 3 + 2])
            comp_vol6 += Float64(p0.dot(p1.cross(p2)))
        if comp_vol6 < -1.0e-10:
            for ci in range(len(comp)):
                var t = comp[ci]
                var tmp = mesh.indices[t * 3 + 1]
                mesh.indices[t * 3 + 1] = mesh.indices[t * 3 + 2]
                mesh.indices[t * 3 + 2] = tmp
                flipped_cnt += 1
    return flipped_cnt


def fill_boundary_holes(mut mesh: NativeMesh) -> Tuple[Int, Int]:
    """Detects closed boundary edge loops and triangulates holes (fan/centroid cap).
    Returns `(holes_filled, triangles_added)`."""
    var nt = len(mesh.indices) // 3
    var nv = len(mesh.positions) // 3
    if nt == 0 or nv < 3:
        return (0, 0)

    var edge_count = Dict[UInt64, Int]()
    var dir_edge_end = Dict[UInt64, Int]()
    var out_next = Dict[Int, List[Int]]()

    for t in range(nt):
        var i0 = mesh.indices[t * 3]
        var i1 = mesh.indices[t * 3 + 1]
        var i2 = mesh.indices[t * 3 + 2]
        var ks = [_undir_edge_key_mq(i0, i1), _undir_edge_key_mq(i1, i2), _undir_edge_key_mq(i2, i0)]
        for ei in range(3):
            var k = ks[ei]
            edge_count[k] = edge_count.get(k, 0) + 1

    # Boundary half-edge for an open edge (a->b) on an existing face needs opposite (b->a) in the cap!
    for t in range(nt):
        var vs = [mesh.indices[t * 3], mesh.indices[t * 3 + 1], mesh.indices[t * 3 + 2]]
        for ei in range(3):
            var a = vs[ei]
            var b = vs[(ei + 1) % 3]
            if edge_count.get(_undir_edge_key_mq(a, b), 0) == 1:
                if b not in out_next:
                    out_next[b] = List[Int]()
                try:
                    out_next[b].append(a)
                except:
                    pass
                dir_edge_end[(UInt64(b) << UInt64(32)) | UInt64(a)] = 1

    var used_edge = Dict[UInt64, Bool]()
    var holes_filled = 0
    var tris_added = 0
    var orig_nv = nv
    var has_n = len(mesh.normals) >= orig_nv * 3
    var has_tang = len(mesh.tangents) >= orig_nv * 4
    var has_uv = len(mesh.texcoords) >= orig_nv * 2
    var has_uv1 = len(mesh.texcoords1) >= orig_nv * 2
    var has_col = len(mesh.colors) >= orig_nv * 4
    var has_ao = len(mesh.ao) >= orig_nv
    var has_joints = len(mesh.joints) >= orig_nv * 4
    var has_weights = len(mesh.weights) >= orig_nv * 4
    var has_centers = len(mesh.centers) >= orig_nv * 3
    var added_loops = List[List[Int]]()

    for t in range(nt):
        var vs = [mesh.indices[t * 3], mesh.indices[t * 3 + 1], mesh.indices[t * 3 + 2]]
        for ei in range(3):
            var a = vs[ei]
            var b = vs[(ei + 1) % 3]
            if edge_count.get(_undir_edge_key_mq(a, b), 0) != 1:
                continue
            var start_k = (UInt64(b) << UInt64(32)) | UInt64(a)
            if used_edge.get(start_k, False):
                continue
            # Trace loop starting at b -> a -> ... -> b
            var loop = List[Int]()
            loop.append(b)
            var cur = a
            used_edge[start_k] = True
            var steps = 0
            while cur != b and steps < 512:
                loop.append(cur)
                steps += 1
                if cur not in out_next:
                    break
                var nxt = -1
                try:
                    ref cands = out_next[cur]
                    for ci in range(len(cands)):
                        var cand = cands[ci]
                        var ck = (UInt64(cur) << UInt64(32)) | UInt64(cand)
                        if not used_edge.get(ck, False):
                            used_edge[ck] = True
                            nxt = cand
                            break
                except:
                    pass
                if nxt < 0:
                    break
                cur = nxt
            if cur == b and len(loop) >= 3:
                holes_filled += 1
                if len(loop) == 3:
                    mesh.indices.append(loop[0])
                    mesh.indices.append(loop[1])
                    mesh.indices.append(loop[2])
                    tris_added += 1
                else:
                    # Insert centroid vertex (interpolating all present vertex attributes) and fan-triangulate
                    var lcnt = len(loop)
                    var inv_l = Float32(1.0) / Float32(lcnt)
                    var cen = Vec3(0.0, 0.0, 0.0)
                    for li in range(lcnt):
                        cen = cen + _vert_pos(mesh, loop[li])
                    cen = cen * inv_l
                    var c_idx = len(mesh.positions) // 3
                    mesh.positions.append(cen.x)
                    mesh.positions.append(cen.y)
                    mesh.positions.append(cen.z)
                    if has_n:
                        var nsum = Vec3(0.0, 0.0, 0.0)
                        for li in range(lcnt):
                            var lv = loop[li]
                            nsum = nsum + Vec3(mesh.normals[lv * 3], mesh.normals[lv * 3 + 1], mesh.normals[lv * 3 + 2])
                        var nrm = nsum.normalized()
                        if nrm.length_squared() < Float32(1.0e-6):
                            nrm = Vec3(0.0, 1.0, 0.0)
                        mesh.normals.append(nrm.x); mesh.normals.append(nrm.y); mesh.normals.append(nrm.z)
                    if has_tang:
                        var tsum = Vec3(0.0, 0.0, 0.0)
                        var wsum = Float32(0.0)
                        for li in range(lcnt):
                            var lv = loop[li]
                            tsum = tsum + Vec3(mesh.tangents[lv * 4], mesh.tangents[lv * 4 + 1], mesh.tangents[lv * 4 + 2])
                            wsum += mesh.tangents[lv * 4 + 3]
                        var tn = tsum.normalized()
                        if tn.length_squared() < Float32(1.0e-6):
                            tn = Vec3(1.0, 0.0, 0.0)
                        mesh.tangents.append(tn.x); mesh.tangents.append(tn.y); mesh.tangents.append(tn.z)
                        mesh.tangents.append(Float32(1.0) if wsum >= Float32(0.0) else Float32(-1.0))
                    if has_uv:
                        var u = Float32(0.0); var v_uv = Float32(0.0)
                        for li in range(lcnt):
                            var lv = loop[li]
                            u += mesh.texcoords[lv * 2]; v_uv += mesh.texcoords[lv * 2 + 1]
                        mesh.texcoords.append(u * inv_l); mesh.texcoords.append(v_uv * inv_l)
                    if has_uv1:
                        var u1 = Float32(0.0); var v1 = Float32(0.0)
                        for li in range(lcnt):
                            var lv = loop[li]
                            u1 += mesh.texcoords1[lv * 2]; v1 += mesh.texcoords1[lv * 2 + 1]
                        mesh.texcoords1.append(u1 * inv_l); mesh.texcoords1.append(v1 * inv_l)
                    if has_col:
                        var cr = 0; var cg = 0; var cb = 0; var ca = 0
                        for li in range(lcnt):
                            var lv = loop[li]
                            cr += Int(mesh.colors[lv * 4]); cg += Int(mesh.colors[lv * 4 + 1])
                            cb += Int(mesh.colors[lv * 4 + 2]); ca += Int(mesh.colors[lv * 4 + 3])
                        mesh.colors.append(UInt8(cr // lcnt)); mesh.colors.append(UInt8(cg // lcnt))
                        mesh.colors.append(UInt8(cb // lcnt)); mesh.colors.append(UInt8(ca // lcnt))
                    if has_ao:
                        var aos = 0
                        for li in range(lcnt):
                            aos += Int(mesh.ao[loop[li]])
                        mesh.ao.append(UInt8(aos // lcnt))
                    if has_joints:
                        var lv0 = loop[0]
                        for k in range(4):
                            mesh.joints.append(mesh.joints[lv0 * 4 + k])
                    if has_weights:
                        var lv0 = loop[0]
                        for k in range(4):
                            mesh.weights.append(mesh.weights[lv0 * 4 + k])
                    if has_centers:
                        var csum = Vec3(0.0, 0.0, 0.0)
                        for li in range(lcnt):
                            var lv = loop[li]
                            csum = csum + Vec3(mesh.centers[lv * 3], mesh.centers[lv * 3 + 1], mesh.centers[lv * 3 + 2])
                        csum = csum * inv_l
                        mesh.centers.append(csum.x); mesh.centers.append(csum.y); mesh.centers.append(csum.z)
                    added_loops.append(loop.copy())
                    for li in range(lcnt):
                        var v0 = loop[li]
                        var v1 = loop[(li + 1) % lcnt]
                        mesh.indices.append(v0)
                        mesh.indices.append(v1)
                        mesh.indices.append(c_idx)
                        tris_added += 1

    # Rebuild morph target deltas so every newly inserted centroid vertex has exact averaged morph displacements
    if len(added_loops) > 0 and mesh.morph_count > 0:
        var new_nv = len(mesh.positions) // 3
        if len(mesh.morph_positions) >= mesh.morph_count * orig_nv * 3:
            var new_mp = List[Float32](capacity=mesh.morph_count * new_nv * 3)
            for mi in range(mesh.morph_count):
                var base = mi * orig_nv * 3
                for vi in range(orig_nv * 3):
                    new_mp.append(mesh.morph_positions[base + vi])
                for li in range(len(added_loops)):
                    ref lp = added_loops[li]
                    var inv_l = Float32(1.0) / Float32(max(1, len(lp)))
                    var dx = Float32(0.0); var dy = Float32(0.0); var dz = Float32(0.0)
                    for k in range(len(lp)):
                        var lv = lp[k]
                        if lv < orig_nv:
                            dx += mesh.morph_positions[base + lv * 3]
                            dy += mesh.morph_positions[base + lv * 3 + 1]
                            dz += mesh.morph_positions[base + lv * 3 + 2]
                    new_mp.append(dx * inv_l); new_mp.append(dy * inv_l); new_mp.append(dz * inv_l)
            mesh.morph_positions = new_mp^
        if len(mesh.morph_normals) >= mesh.morph_count * orig_nv * 3:
            var new_mn = List[Float32](capacity=mesh.morph_count * new_nv * 3)
            for mi in range(mesh.morph_count):
                var base = mi * orig_nv * 3
                for vi in range(orig_nv * 3):
                    new_mn.append(mesh.morph_normals[base + vi])
                for li in range(len(added_loops)):
                    ref lp = added_loops[li]
                    var inv_l = Float32(1.0) / Float32(max(1, len(lp)))
                    var dx = Float32(0.0); var dy = Float32(0.0); var dz = Float32(0.0)
                    for k in range(len(lp)):
                        var lv = lp[k]
                        if lv < orig_nv:
                            dx += mesh.morph_normals[base + lv * 3]
                            dy += mesh.morph_normals[base + lv * 3 + 1]
                            dz += mesh.morph_normals[base + lv * 3 + 2]
                    new_mn.append(dx * inv_l); new_mn.append(dy * inv_l); new_mn.append(dz * inv_l)
            mesh.morph_normals = new_mn^
    return (holes_filled, tris_added)


def split_non_manifold_vertices(mut mesh: NativeMesh) -> Int:
    """Detects pinch / bowtie non-manifold vertices and duplicates them per edge-connected umbrella,
    preserving all vertex attributes (`tangents`, `texcoords1`, `colors`, `ao`, `joints`, `weights`,
    `centers`, and `morph_*`)."""
    var nv = len(mesh.positions) // 3
    var nt = len(mesh.indices) // 3
    if nv == 0 or nt == 0:
        return 0

    var v_tris = List[List[Int]](capacity=nv)
    for _ in range(nv):
        v_tris.append(List[Int]())
    for t in range(nt):
        v_tris[mesh.indices[t * 3]].append(t)
        v_tris[mesh.indices[t * 3 + 1]].append(t)
        v_tris[mesh.indices[t * 3 + 2]].append(t)

    var has_n = len(mesh.normals) >= nv * 3
    var has_tang = len(mesh.tangents) >= nv * 4
    var has_uv = len(mesh.texcoords) >= nv * 2
    var has_uv1 = len(mesh.texcoords1) >= nv * 2
    var has_col = len(mesh.colors) >= nv * 4
    var has_ao = len(mesh.ao) >= nv
    var has_joints = len(mesh.joints) >= nv * 4
    var has_weights = len(mesh.weights) >= nv * 4
    var has_centers = len(mesh.centers) >= nv * 3
    var dup_src_verts = List[Int]()
    var splits = 0

    for v in range(nv):
        ref inc = v_tris[v]
        var m = len(inc)
        if m <= 1:
            continue
        var comp = List[Int](length=m, fill=-1)
        var n_comp = 0
        for i in range(m):
            if comp[i] >= 0:
                continue
            var q = List[Int]()
            q.append(i)
            comp[i] = n_comp
            var qh = 0
            while qh < len(q):
                var ci = q[qh]
                qh += 1
                var ta = inc[ci]
                var a0 = mesh.indices[ta * 3]; var a1 = mesh.indices[ta * 3 + 1]; var a2 = mesh.indices[ta * 3 + 2]
                for j in range(m):
                    if comp[j] >= 0:
                        continue
                    var tb = inc[j]
                    var b0 = mesh.indices[tb * 3]; var b1 = mesh.indices[tb * 3 + 1]; var b2 = mesh.indices[tb * 3 + 2]
                    # Two incident triangles share an edge at v if they share >= 2 vertices
                    var shared = 0
                    for av in [a0, a1, a2]:
                        if av == b0 or av == b1 or av == b2:
                            shared += 1
                    if shared >= 2:
                        comp[j] = n_comp
                        q.append(j)
            n_comp += 1
        if n_comp > 1:
            for c_id in range(1, n_comp):
                var new_v = len(mesh.positions) // 3
                mesh.positions.append(mesh.positions[v * 3])
                mesh.positions.append(mesh.positions[v * 3 + 1])
                mesh.positions.append(mesh.positions[v * 3 + 2])
                if has_n:
                    mesh.normals.append(mesh.normals[v * 3])
                    mesh.normals.append(mesh.normals[v * 3 + 1])
                    mesh.normals.append(mesh.normals[v * 3 + 2])
                if has_tang:
                    mesh.tangents.append(mesh.tangents[v * 4])
                    mesh.tangents.append(mesh.tangents[v * 4 + 1])
                    mesh.tangents.append(mesh.tangents[v * 4 + 2])
                    mesh.tangents.append(mesh.tangents[v * 4 + 3])
                if has_uv:
                    mesh.texcoords.append(mesh.texcoords[v * 2])
                    mesh.texcoords.append(mesh.texcoords[v * 2 + 1])
                if has_uv1:
                    mesh.texcoords1.append(mesh.texcoords1[v * 2])
                    mesh.texcoords1.append(mesh.texcoords1[v * 2 + 1])
                if has_col:
                    mesh.colors.append(mesh.colors[v * 4])
                    mesh.colors.append(mesh.colors[v * 4 + 1])
                    mesh.colors.append(mesh.colors[v * 4 + 2])
                    mesh.colors.append(mesh.colors[v * 4 + 3])
                if has_ao:
                    mesh.ao.append(mesh.ao[v])
                if has_joints:
                    mesh.joints.append(mesh.joints[v * 4])
                    mesh.joints.append(mesh.joints[v * 4 + 1])
                    mesh.joints.append(mesh.joints[v * 4 + 2])
                    mesh.joints.append(mesh.joints[v * 4 + 3])
                if has_weights:
                    mesh.weights.append(mesh.weights[v * 4])
                    mesh.weights.append(mesh.weights[v * 4 + 1])
                    mesh.weights.append(mesh.weights[v * 4 + 2])
                    mesh.weights.append(mesh.weights[v * 4 + 3])
                if has_centers:
                    mesh.centers.append(mesh.centers[v * 3])
                    mesh.centers.append(mesh.centers[v * 3 + 1])
                    mesh.centers.append(mesh.centers[v * 3 + 2])
                dup_src_verts.append(v)
                for i in range(m):
                    if comp[i] == c_id:
                        var t = inc[i]
                        for k in range(3):
                            if mesh.indices[t * 3 + k] == v:
                                mesh.indices[t * 3 + k] = new_v
                splits += 1

    # Duplicate morph target displacements onto split vertices
    if len(dup_src_verts) > 0 and mesh.morph_count > 0:
        var new_nv = len(mesh.positions) // 3
        if len(mesh.morph_positions) >= mesh.morph_count * nv * 3:
            var new_mp = List[Float32](capacity=mesh.morph_count * new_nv * 3)
            for mi in range(mesh.morph_count):
                var base = mi * nv * 3
                for vi in range(nv * 3):
                    new_mp.append(mesh.morph_positions[base + vi])
                for di in range(len(dup_src_verts)):
                    var sv = dup_src_verts[di]
                    new_mp.append(mesh.morph_positions[base + sv * 3])
                    new_mp.append(mesh.morph_positions[base + sv * 3 + 1])
                    new_mp.append(mesh.morph_positions[base + sv * 3 + 2])
            mesh.morph_positions = new_mp^
        if len(mesh.morph_normals) >= mesh.morph_count * nv * 3:
            var new_mn = List[Float32](capacity=mesh.morph_count * new_nv * 3)
            for mi in range(mesh.morph_count):
                var base = mi * nv * 3
                for vi in range(nv * 3):
                    new_mn.append(mesh.morph_normals[base + vi])
                for di in range(len(dup_src_verts)):
                    var sv = dup_src_verts[di]
                    new_mn.append(mesh.morph_normals[base + sv * 3])
                    new_mn.append(mesh.morph_normals[base + sv * 3 + 1])
                    new_mn.append(mesh.morph_normals[base + sv * 3 + 2])
            mesh.morph_normals = new_mn^
    return splits


struct _MqBvhNode(Copyable, ImplicitlyCopyable, Movable):
    var bmin: Vec3
    var bmax: Vec3
    var left: Int
    var right: Int
    var first: Int
    var count: Int

    def __init__(out self):
        self.bmin = Vec3()
        self.bmax = Vec3()
        self.left = -1
        self.right = -1
        self.first = 0
        self.count = 0


struct _MqBvh(Movable):
    var nodes: List[_MqBvhNode]
    var order: List[Int]

    def __init__(out self):
        self.nodes = List[_MqBvhNode]()
        self.order = List[Int]()

    def build(mut self, p0: List[Vec3], p1: List[Vec3], p2: List[Vec3]):
        var n = len(p0)
        self.nodes = List[_MqBvhNode](capacity=max(1, n * 2))
        self.order = List[Int](capacity=n)
        for i in range(n):
            self.order.append(i)
        if n > 0:
            _ = self._build(0, n, p0, p1, p2, 0)

    def _build(mut self, s: Int, e: Int, p0: List[Vec3], p1: List[Vec3], p2: List[Vec3], depth: Int) -> Int:
        var idx = len(self.nodes)
        var nd = _MqBvhNode()
        var t0 = self.order[s]
        var bmin = p0[t0]; var bmax = p0[t0]
        var cmin = (p0[t0] + p1[t0] + p2[t0]) * Float32(0.33333334)
        var cmax = cmin
        for k in range(s, e):
            var ti = self.order[k]
            var a = p0[ti]; var b = p1[ti]; var c = p2[ti]
            bmin = Vec3(min(bmin.x, min(a.x, min(b.x, c.x))), min(bmin.y, min(a.y, min(b.y, c.y))), min(bmin.z, min(a.z, min(b.z, c.z))))
            bmax = Vec3(max(bmax.x, max(a.x, max(b.x, c.x))), max(bmax.y, max(a.y, max(b.y, c.y))), max(bmax.z, max(a.z, max(b.z, c.z))))
            var cc = (a + b + c) * Float32(0.33333334)
            cmin = Vec3(min(cmin.x, cc.x), min(cmin.y, cc.y), min(cmin.z, cc.z))
            cmax = Vec3(max(cmax.x, cc.x), max(cmax.y, cc.y), max(cmax.z, cc.z))
        nd.bmin = bmin; nd.bmax = bmax
        var cnt = e - s
        if cnt <= 4 or depth >= 22:
            nd.first = s; nd.count = cnt
            self.nodes.append(nd)
            return idx
        var ext = cmax - cmin
        var axis = 0
        if ext.y >= ext.x and ext.y >= ext.z: axis = 1
        elif ext.z >= ext.x and ext.z >= ext.y: axis = 2
        var split = (cmin.x + cmax.x) * Float32(0.5) if axis == 0 else ((cmin.y + cmax.y) * Float32(0.5) if axis == 1 else (cmin.z + cmax.z) * Float32(0.5))
        var mid = s
        for k in range(s, e):
            var ti = self.order[k]
            var cc = (p0[ti] + p1[ti] + p2[ti]) * Float32(0.33333334)
            var v = cc.x if axis == 0 else (cc.y if axis == 1 else cc.z)
            if v < split:
                var tmp = self.order[mid]; self.order[mid] = ti; self.order[k] = tmp
                mid += 1
        if mid == s or mid == e:
            mid = s + cnt // 2
        self.nodes.append(nd)
        var l = self._build(s, mid, p0, p1, p2, depth + 1)
        var r = self._build(mid, e, p0, p1, p2, depth + 1)
        self.nodes[idx].left = l; self.nodes[idx].right = r
        return idx

    def closest_ray_hit(self, orig: Vec3, dir: Vec3, max_t: Float32, skip_tri: Int, p0: List[Vec3], p1: List[Vec3], p2: List[Vec3]) -> Float32:
        if len(self.nodes) == 0:
            return max_t
        var inv = Vec3(
            Float32(1.0) / dir.x if abs(dir.x) > Float32(1.0e-8) else Float32(1.0e18),
            Float32(1.0) / dir.y if abs(dir.y) > Float32(1.0e-8) else Float32(1.0e18),
            Float32(1.0) / dir.z if abs(dir.z) > Float32(1.0e-8) else Float32(1.0e18),
        )
        var best = max_t
        var stack = List[Int](capacity=64)
        stack.append(0)
        while len(stack) > 0:
            var ni = stack.pop()
            var nd = self.nodes[ni]
            var t0x = (nd.bmin.x - orig.x) * inv.x; var t1x = (nd.bmax.x - orig.x) * inv.x
            var tmin = min(t0x, t1x); var tmax = max(t0x, t1x)
            var t0y = (nd.bmin.y - orig.y) * inv.y; var t1y = (nd.bmax.y - orig.y) * inv.y
            tmin = max(tmin, min(t0y, t1y)); tmax = min(tmax, max(t0y, t1y))
            var t0z = (nd.bmin.z - orig.z) * inv.z; var t1z = (nd.bmax.z - orig.z) * inv.z
            tmin = max(tmin, min(t0z, t1z)); tmax = min(tmax, max(t0z, t1z))
            if tmax < max(Float32(0.0), tmin) or tmin > best:
                continue
            if nd.count > 0:
                for k in range(nd.first, nd.first + nd.count):
                    var ti = self.order[k]
                    if ti == skip_tri:
                        continue
                    var e1 = p1[ti] - p0[ti]; var e2 = p2[ti] - p0[ti]
                    var h = dir.cross(e2); var a = e1.dot(h)
                    if abs(a) < Float32(1.0e-7): continue
                    var f = Float32(1.0) / a; var s = orig - p0[ti]
                    var u = f * s.dot(h)
                    if u < Float32(0.0) or u > Float32(1.0): continue
                    var q = s.cross(e1); var v = f * dir.dot(q)
                    if v < Float32(0.0) or u + v > Float32(1.0): continue
                    var t = f * e2.dot(q)
                    if t > Float32(1.0e-4) and t < best:
                        best = t
            else:
                if nd.left >= 0: stack.append(nd.left)
                if nd.right >= 0: stack.append(nd.right)
        return best


def _seg_tri_intersect_mq(a: Vec3, b: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Bool:
    var d = b - a
    var e1 = v1 - v0; var e2 = v2 - v0
    var h = d.cross(e2); var det = e1.dot(h)
    if abs(det) < Float32(1.0e-7):
        return False
    var inv = Float32(1.0) / det
    var s = a - v0
    var u = inv * s.dot(h)
    if u <= Float32(1.0e-4) or u >= Float32(1.0 - 1.0e-4):
        return False
    var q = s.cross(e1)
    var v = inv * d.dot(q)
    if v <= Float32(1.0e-4) or u + v >= Float32(1.0 - 1.0e-4):
        return False
    var t = inv * e2.dot(q)
    return t > Float32(1.0e-4) and t < Float32(1.0 - 1.0e-4)


struct PrintabilityBvhReport(Copyable, ImplicitlyCopyable, Movable):
    var signed_volume: Float64
    var min_wall_thickness: Float32
    var thin_wall_faces: Int
    var self_intersecting_pairs: Int
    var printable: Bool

    def __init__(out self):
        self.signed_volume = 0.0
        self.min_wall_thickness = Float32(0.0)
        self.thin_wall_faces = 0
        self.self_intersecting_pairs = 0
        self.printable = False


def check_3d_printability_bvh(
    mesh: NativeMesh, min_wall_thickness_m: Float32 = Float32(0.001)
) -> PrintabilityBvhReport:
    """BVH-accelerated wall-thickness, triangle self-intersection & signed-volume 3D-print audit."""
    var rep = PrintabilityBvhReport()
    var nt = len(mesh.indices) // 3
    if nt == 0:
        return rep^
    rep.signed_volume = compute_signed_volume(mesh)

    var p0 = List[Vec3](capacity=nt); var p1 = List[Vec3](capacity=nt); var p2 = List[Vec3](capacity=nt)
    var bmins = List[Vec3](capacity=nt); var bmaxs = List[Vec3](capacity=nt)
    for t in range(nt):
        var a = _vert_pos(mesh, mesh.indices[t * 3])
        var b = _vert_pos(mesh, mesh.indices[t * 3 + 1])
        var c = _vert_pos(mesh, mesh.indices[t * 3 + 2])
        p0.append(a); p1.append(b); p2.append(c)
        bmins.append(Vec3(min(a.x, min(b.x, c.x)), min(a.y, min(b.y, c.y)), min(a.z, min(b.z, c.z))))
        bmaxs.append(Vec3(max(a.x, max(b.x, c.x)), max(a.y, max(b.y, c.y)), max(a.z, max(b.z, c.z))))

    var bvh = _MqBvh()
    bvh.build(p0, p1, p2)

    var min_thick = Float32(1.0e9)
    for t in range(nt):
        var cen = (p0[t] + p1[t] + p2[t]) * Float32(0.33333334)
        var n = (p1[t] - p0[t]).cross(p2[t] - p0[t])
        if n.length_squared() < Float32(1.0e-12):
            continue
        var nn = n.normalized()
        var d = bvh.closest_ray_hit(cen - nn * Float32(1.0e-4), -nn, Float32(100.0), t, p0, p1, p2)
        if d < Float32(99.0):
            if d < min_thick:
                min_thick = d
            if d < min_wall_thickness_m:
                rep.thin_wall_faces += 1

        # BVH query for non-adjacent self-intersecting triangles
        var ta0 = mesh.indices[t * 3]; var ta1 = mesh.indices[t * 3 + 1]; var ta2 = mesh.indices[t * 3 + 2]
        var stack = List[Int](capacity=64)
        if len(bvh.nodes) > 0:
            stack.append(0)
        while len(stack) > 0:
            var ni = stack.pop()
            var nd = bvh.nodes[ni]
            if nd.bmax.x < bmins[t].x or nd.bmin.x > bmaxs[t].x or nd.bmax.y < bmins[t].y or nd.bmin.y > bmaxs[t].y or nd.bmax.z < bmins[t].z or nd.bmin.z > bmaxs[t].z:
                continue
            if nd.count > 0:
                for k in range(nd.first, nd.first + nd.count):
                    var o = bvh.order[k]
                    if o <= t:
                        continue
                    var ob0 = mesh.indices[o * 3]; var ob1 = mesh.indices[o * 3 + 1]; var ob2 = mesh.indices[o * 3 + 2]
                    if ta0 == ob0 or ta0 == ob1 or ta0 == ob2 or ta1 == ob0 or ta1 == ob1 or ta1 == ob2 or ta2 == ob0 or ta2 == ob1 or ta2 == ob2:
                        continue
                    # Symmetric (t, o) AND (o, t) edge-triangle piercing tests
                    if (
                        _seg_tri_intersect_mq(p0[t], p1[t], p0[o], p1[o], p2[o])
                        or _seg_tri_intersect_mq(p1[t], p2[t], p0[o], p1[o], p2[o])
                        or _seg_tri_intersect_mq(p2[t], p0[t], p0[o], p1[o], p2[o])
                        or _seg_tri_intersect_mq(p0[o], p1[o], p0[t], p1[t], p2[t])
                        or _seg_tri_intersect_mq(p1[o], p2[o], p0[t], p1[t], p2[t])
                        or _seg_tri_intersect_mq(p2[o], p0[o], p0[t], p1[t], p2[t])
                    ):
                        rep.self_intersecting_pairs += 1
            else:
                if nd.left >= 0: stack.append(nd.left)
                if nd.right >= 0: stack.append(nd.right)

    rep.min_wall_thickness = min_thick if min_thick < Float32(1.0e8) else Float32(0.0)
    rep.printable = (
        rep.signed_volume > 1.0e-9
        and rep.thin_wall_faces == 0
        and rep.self_intersecting_pairs == 0
    )
    return rep^


struct WatertightRepairReport(Copyable, ImplicitlyCopyable, Movable):
    var vertices_welded: Int
    var non_manifold_splits: Int
    var holes_filled: Int
    var hole_tris_added: Int
    var faces_flipped: Int
    var watertight_after: Bool

    def __init__(out self):
        self.vertices_welded = 0
        self.non_manifold_splits = 0
        self.holes_filled = 0
        self.hole_tris_added = 0
        self.faces_flipped = 0
        self.watertight_after = False


def repair_mesh_watertight(
    mesh: NativeMesh, weld_tol: Float32 = Float32(1.0e-5)
) -> Tuple[NativeMesh, WatertightRepairReport]:
    """Full watertight repair: weld -> split non-manifold vertices -> fill holes -> BFS outward winding."""
    var wrep = WatertightRepairReport()
    var base = repair_mesh_topology(mesh, weld_tol, preserve_hard_normals=False)
    var out = base[0].copy()
    wrep.vertices_welded = base[1].welded_vertices
    wrep.non_manifold_splits = split_non_manifold_vertices(out)
    var hf = fill_boundary_holes(out)
    wrep.holes_filled = hf[0]
    wrep.hole_tris_added = hf[1]
    wrep.faces_flipped = fix_winding_consistent_outward(out)
    var qa = analyze_mesh_quality(out)
    wrep.watertight_after = qa.is_watertight
    return (out^, wrep^)
