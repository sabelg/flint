"""LOD chains and meshlet clusters for Flint's geometry kit (`flint.assets.mesh_lod`).

  - `build_lod_chain`: a chain of QEM edge-collapse LODs (Garland & Heckbert 1997 quadrics with
    boundary-plane penalties, seam-preserving attribute interpolation of normals / UVs / colours and
    top-4 renormalised skin weights; see `flint.assets.meshlet.simplify_mesh_qem`). Each level is
    simplified from the previous one, measured against LOD 0 with a sampled symmetric Hausdorff
    distance, and the chain stops early once a level would exceed the error budget.
  - `build_meshlets`: greedy adjacency-driven meshlet builder after Kapoulkine's meshoptimizer
    `buildMeshlets` (published algorithm, re-implemented): grow each cluster through triangles that
    share its vertices, preferring candidates that add the fewest new vertices, then the ones whose
    vertices have the fewest remaining triangles (so no orphans are left behind), then the closest
    to the cluster's centroid and normal cone. When a cluster has no adjacent candidate it restarts
    from the nearest unassigned triangle in Morton order. Each meshlet carries a bounding sphere and
    a backface-culling normal cone (apex / axis / cutoff).
"""
from std.math import max, min, sqrt
from flint.core.math import Vec3
from flint.assets.model import NativeMesh
from flint.assets.meshlet import (
    MESHLET_MAX_TRIS,
    MESHLET_MAX_VERTS,
    PackedMeshletBuffer,
    pack_clusterized_meshlets,
    simplify_mesh_qem,
)
from flint.assets.mesh_kit import unit, EdgeMap, HausdorffResult, hausdorff_distance, vpos
from flint.render.sota_geometry_cluster_dag import clusterize_triangles, weld_positions


# ------------------------------------------------------------------------------- LOD chain

struct LodLevel(Copyable, Movable):
    var mesh: NativeMesh
    var target_ratio: Float32
    var qem_error: Float32
    var hausdorff: HausdorffResult

    def __init__(out self, var mesh: NativeMesh, target_ratio: Float32, qem_error: Float32, h: HausdorffResult):
        self.mesh = mesh^
        self.target_ratio = target_ratio
        self.qem_error = qem_error
        self.hausdorff = h


struct LodConfig(Copyable, Movable):
    """`ratios` are triangle-count fractions of LOD 0 (first entry 1.0 = the source).
    `max_relative_error` stops the chain when a level's Hausdorff error over the bounding-box
    diagonal exceeds it. `measure_samples` = 0 skips Hausdorff measurement (fast cooking)."""
    var ratios: List[Float32]
    var lock_boundaries: Bool
    var max_relative_error: Float32
    var measure_samples: Int
    var min_triangles: Int

    def __init__(out self):
        self.ratios = [Float32(1.0), 0.5, 0.25, 0.125, 0.0625]
        self.lock_boundaries = False
        self.max_relative_error = 0.05
        self.measure_samples = 20000
        self.min_triangles = 32


def build_lod_chain(mesh: NativeMesh, cfg: LodConfig) -> List[LodLevel]:
    var out = List[LodLevel]()
    var base_tris = mesh.triangle_count()
    var zero = HausdorffResult(0, 0, 0, 0, 0)
    out.append(LodLevel(mesh.copy(), 1.0, 0.0, zero))
    var prev = mesh.copy()
    for i in range(len(cfg.ratios)):
        var r = cfg.ratios[i]
        if r >= 0.999:
            continue
        var target = max(cfg.min_triangles, Int(Float32(base_tris) * r))
        if target >= prev.triangle_count():
            continue
        var res = simplify_mesh_qem(prev, target, cfg.lock_boundaries)
        var lod = res[0].copy()
        if lod.triangle_count() >= prev.triangle_count():
            break
        var h = zero
        if cfg.measure_samples > 0:
            h = hausdorff_distance(mesh, lod, cfg.measure_samples)
            if h.relative() > cfg.max_relative_error:
                break
        prev = lod.copy()
        out.append(LodLevel(lod^, r, res[1], h))
    return out^


def lod_morph_targets_valid(lod: NativeMesh) -> Bool:
    """Verifies that preserved QEM LOD morph target delta arrays match `morph_count * vertex_count() * 3`."""
    if lod.morph_count <= 0:
        return True
    var expected = lod.morph_count * lod.vertex_count() * 3
    if len(lod.morph_positions) > 0 and len(lod.morph_positions) != expected:
        return False
    if len(lod.morph_normals) > 0 and len(lod.morph_normals) != expected:
        return False
    if len(lod.morph_tangents) > 0 and len(lod.morph_tangents) != expected:
        return False
    return len(lod.morph_positions) == expected or len(lod.morph_normals) == expected or len(lod.morph_tangents) == expected


# ------------------------------------------------------------------------------- meshlets

@fieldwise_init
struct MeshletInfo(Copyable, ImplicitlyCopyable, Movable):
    var vertex_offset: Int
    var vertex_count: Int
    var triangle_offset: Int   # into `MeshletSet.local_indices`, in units of indices (3 per tri)
    var triangle_count: Int
    var center: Vec3
    var radius: Float32
    var cone_apex: Vec3
    var cone_axis: Vec3
    var cone_cutoff: Float32   # cull when dot(normalize(apex - eye), axis) >= cutoff


struct MeshletSet(Movable):
    var meshlets: List[MeshletInfo]
    var vertices: List[Int]         # global vertex ids per meshlet (concatenated)
    var local_indices: List[UInt8]  # 3 local ids per triangle (concatenated)
    var max_vertices: Int
    var max_triangles: Int

    def __init__(out self, max_vertices: Int, max_triangles: Int):
        self.meshlets = List[MeshletInfo]()
        self.vertices = List[Int]()
        self.local_indices = List[UInt8]()
        self.max_vertices = max_vertices
        self.max_triangles = max_triangles

    def count(self) -> Int:
        return len(self.meshlets)

    def triangle_total(self) -> Int:
        return len(self.local_indices) // 3

    def vertex_refs_per_triangle(self) -> Float32:
        """Meshlet vertex references per triangle (lower = better reuse; ideal ~0.5 on grids)."""
        return Float32(len(self.vertices)) / max(Float32(1), Float32(self.triangle_total()))

    def fill_ratio(self) -> Float32:
        return Float32(self.triangle_total()) / max(Float32(1), Float32(self.count() * self.max_triangles))


def _tri_normal_from_verts(mesh: NativeMesh, i0: Int, i1: Int, i2: Int) -> Vec3:
    var a = vpos(mesh, i0)
    return unit((vpos(mesh, i1) - a).cross(vpos(mesh, i2) - a))


def build_meshlets_packed(
    mesh: NativeMesh,
    max_vertices: Int = MESHLET_MAX_VERTS,
    max_triangles: Int = MESHLET_MAX_TRIS,
) -> PackedMeshletBuffer:
    """Canonical single-path clusterization via `sota_geometry_cluster_dag.clusterize_triangles`
    packed directly into `PackedMeshletBuffer` (`12 B/vert` + `3 B/tri`)."""
    var nv = mesh.vertex_count()
    var nt = mesh.triangle_count()
    if nv == 0 or nt == 0:
        return PackedMeshletBuffer()
    var welded = weld_positions(mesh)
    var vstamp = List[Int](length=nv, fill=0)
    var stamp_base = 0
    var clusters = clusterize_triangles(mesh, welded[0], welded[1], mesh.indices, vstamp, stamp_base)
    return pack_clusterized_meshlets(mesh, clusters, max_verts=max_vertices, max_tris=max_triangles)


def build_meshlets(mesh: NativeMesh, max_vertices: Int = MESHLET_MAX_VERTS, max_triangles: Int = MESHLET_MAX_TRIS,
                   cone_weight: Float32 = 0.25) -> MeshletSet:
    """Builds `MeshletSet` via the canonical `sota_geometry_cluster_dag.clusterize_triangles` +
    `PackedMeshletBuffer` pipeline (eliminating duplicated ad-hoc Morton/radix sorting loops)."""
    _ = cone_weight
    var out = MeshletSet(max_vertices, max_triangles)
    if mesh.triangle_count() == 0:
        return out^
    var packed = build_meshlets_packed(mesh, max_vertices=max_vertices, max_triangles=max_triangles)
    for mi in range(len(packed.meshlets)):
        ref ml = packed.meshlets[mi]
        var vo = len(out.vertices)
        var to = len(out.local_indices)
        for vi in range(ml.vertex_count):
            out.vertices.append(Int(packed.local_vertex_remap[ml.vertex_offset + vi]))
        for idx in range(ml.tri_count * 3):
            out.local_indices.append(packed.micro_indices[ml.micro_index_offset + idx])
        # Compute exact normal-cone apex & cutoff over this cluster's triangles
        var axis = Vec3(0, 0, 0)
        var tri_ns = List[Vec3](capacity=ml.tri_count)
        for t in range(ml.tri_count):
            var a = out.vertices[vo + Int(out.local_indices[to + t * 3])]
            var b = out.vertices[vo + Int(out.local_indices[to + t * 3 + 1])]
            var c = out.vertices[vo + Int(out.local_indices[to + t * 3 + 2])]
            var tn = _tri_normal_from_verts(mesh, a, b, c)
            tri_ns.append(tn)
            axis = axis + tn
        axis = unit(axis)
        var mindp: Float32 = 1
        for t in range(ml.tri_count):
            mindp = min(mindp, axis.dot(tri_ns[t]))
        var apex = ml.center
        var cutoff: Float32 = 1
        if mindp > 0.0 and axis.length_squared() > 0.5:
            var maxt: Float32 = 0
            for t in range(ml.tri_count):
                var a = out.vertices[vo + Int(out.local_indices[to + t * 3])]
                var n = tri_ns[t]
                var p0 = vpos(mesh, a)
                var dc = (ml.center - p0).dot(n)
                var dn = axis.dot(n)
                if dn > 1e-6:
                    maxt = max(maxt, dc / dn)
            apex = ml.center - axis * maxt
            cutoff = sqrt(max(Float32(0), 1.0 - mindp * mindp))
        out.meshlets.append(
            MeshletInfo(vo, ml.vertex_count, to, ml.tri_count, ml.center, ml.radius, apex, axis, cutoff)
        )
    return out^


def meshlet_cone_culls(m: MeshletInfo, eye: Vec3) -> Bool:
    """True when every triangle of the meshlet faces away from `eye`."""
    if m.cone_cutoff >= 1.0:
        return False
    var d = (m.cone_apex - eye)
    var l = d.length()
    if l < 1e-9:
        return False
    return d.dot(m.cone_axis) / l >= m.cone_cutoff


def validate_meshlets(mesh: NativeMesh, ms: MeshletSet) -> Bool:
    """Every source triangle appears exactly once and every meshlet respects its limits."""
    var nt = mesh.triangle_count()
    if ms.triangle_total() != nt:
        return False
    # multiset of sorted-vertex triangle keys must match the source
    var src_keys = List[UInt64](capacity=nt)
    for t in range(nt):
        src_keys.append(_tri_key(mesh.indices[t * 3], mesh.indices[t * 3 + 1], mesh.indices[t * 3 + 2]))
    var counts = List[Int]()
    var key_map = EdgeMap(nt)
    for t in range(nt):
        var slot = key_map.insert(src_keys[t], len(counts))
        if slot == len(counts):
            counts.append(0)
        counts[slot] += 1
    for mi in range(ms.count()):
        var m = ms.meshlets[mi]
        if m.vertex_count > ms.max_vertices or m.triangle_count > ms.max_triangles:
            return False
        for t in range(m.triangle_count):
            var a = ms.vertices[m.vertex_offset + Int(ms.local_indices[m.triangle_offset + t * 3])]
            var b = ms.vertices[m.vertex_offset + Int(ms.local_indices[m.triangle_offset + t * 3 + 1])]
            var c = ms.vertices[m.vertex_offset + Int(ms.local_indices[m.triangle_offset + t * 3 + 2])]
            var slot = key_map.find(_tri_key(a, b, c))
            if slot < 0:
                return False
            counts[slot] -= 1
            # sphere must contain the triangle
            for v in [a, b, c]:
                if (vpos(mesh, v) - m.center).length() > m.radius * 1.0001 + 1e-6:
                    return False
    for i in range(len(counts)):
        if counts[i] != 0:
            return False
    return True


@always_inline
def _tri_key(a: Int, b: Int, c: Int) -> UInt64:
    # rotation-invariant (keeps winding): start at the smallest index
    var x = a
    var y = b
    var z = c
    if b < x and b < c:
        x = b; y = c; z = a
    elif c < x and c < b:
        x = c; y = a; z = b
    return (UInt64(x & 0x1FFFFF) << 42) | (UInt64(y & 0x1FFFFF) << 21) | UInt64(z & 0x1FFFFF)
