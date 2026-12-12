"""Next-Best-View (NBV) Adaptive Camera Planner & Asset Certificate (`flint.render.nbv_planner`).

100% Pure Mojo 1.2 (Apache-2.0 clean-room algorithms, zero C/C++/Rust dependencies):
  - `plan_next_best_views(mesh, ...)`: Generates candidate orbit/hemisphere cameras around
    an asset, computes self-occluded per-face visibility & viewing angle quality, and greedily
    selects the next `K` camera viewpoints that maximize newly covered surface area (optionally
    weighted by per-face residual/uncertainty from `unrender_fit` or `qa_score`).
  - `AssetCertificate` & `certify_asset_json`: Produces a deterministic, machine-readable
    `certificate.json` aggregating mesh topology, exact polyhedral volume/inertia, resting
    stability margin, NBV surface coverage, and overall pass/fail gate.
"""
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from flint.assets.json_write import json_quote
from flint.assets.mesh_conditioner import (
    compute_polyhedral_mass_properties,
    stabilize_mesh_to_stand,
    STABILIZE_COUNTERWEIGHT,
)
from flint.assets.model import NativeMesh
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.core.math import Vec3


comptime _PI: Float32 = 3.14159265
comptime _TAU: Float32 = 6.28318530


# ---------------------------------------------------------------------------
# 1. Next-Best-View (NBV) Adaptive Camera Planner
# ---------------------------------------------------------------------------


struct NbvCameraView(Copyable, ImplicitlyCopyable, Movable):
    """Selected NBV camera viewpoint with marginal coverage gain telemetry."""

    var view_index: Int
    var azimuth_deg: Float32
    var elevation_deg: Float32
    var position: Vec3
    var look_at: Vec3
    var marginal_gain_area: Float32
    var cumulative_coverage: Float32

    def __init__(
        out self,
        view_index: Int = 0,
        azimuth_deg: Float32 = Float32(0.0),
        elevation_deg: Float32 = Float32(0.0),
        position: Vec3 = Vec3(0, 0, 1),
        look_at: Vec3 = Vec3(0, 0, 0),
        marginal_gain_area: Float32 = Float32(0.0),
        cumulative_coverage: Float32 = Float32(0.0),
    ):
        self.view_index = view_index
        self.azimuth_deg = azimuth_deg
        self.elevation_deg = elevation_deg
        self.position = position
        self.look_at = look_at
        self.marginal_gain_area = marginal_gain_area
        self.cumulative_coverage = cumulative_coverage


struct NbvPlanResult(Copyable, Movable):
    """Greedy Next-Best-View camera plan maximizing surface coverage."""

    var views: List[NbvCameraView]
    var total_weighted_area: Float32
    var final_coverage: Float32
    var candidate_count: Int
    var used_bvh_occlusion: Bool
    var occlusion_rays_cast: Int
    var occluded_samples: Int

    def __init__(out self):
        self.views = List[NbvCameraView]()
        self.total_weighted_area = Float32(0.0)
        self.final_coverage = Float32(0.0)
        self.candidate_count = 0
        self.used_bvh_occlusion = False
        self.occlusion_rays_cast = 0
        self.occluded_samples = 0


struct _NbvBvhNode(Copyable, ImplicitlyCopyable, Movable):
    var bmin: Vec3
    var bmax: Vec3
    var left: Int
    var right: Int
    var first: Int
    var count: Int

    def __init__(out self):
        self.bmin = Vec3(0, 0, 0)
        self.bmax = Vec3(0, 0, 0)
        self.left = -1
        self.right = -1
        self.first = 0
        self.count = 0


struct _NbvBvh(Copyable, Movable):
    var nodes: List[_NbvBvhNode]
    var tri_order: List[Int]

    def __init__(out self):
        self.nodes = List[_NbvBvhNode]()
        self.tri_order = List[Int]()

    def build(
        mut self,
        tri_v0: List[Vec3],
        tri_v1: List[Vec3],
        tri_v2: List[Vec3],
        tri_c: List[Vec3],
    ):
        var n = len(tri_v0)
        self.nodes = List[_NbvBvhNode](capacity=max(1, n * 2))
        self.tri_order = List[Int](capacity=n)
        for i in range(n):
            self.tri_order.append(i)
        if n == 0:
            return
        _ = self._build_range(0, n, tri_v0, tri_v1, tri_v2, tri_c, 0)

    def _build_range(
        mut self,
        start: Int,
        end: Int,
        tri_v0: List[Vec3],
        tri_v1: List[Vec3],
        tri_v2: List[Vec3],
        tri_c: List[Vec3],
        depth: Int,
    ) -> Int:
        var node_idx = len(self.nodes)
        var node = _NbvBvhNode()
        var first_ti = self.tri_order[start]
        var bmin = tri_v0[first_ti]
        var bmax = tri_v0[first_ti]
        var cmin = tri_c[first_ti]
        var cmax = tri_c[first_ti]
        for k in range(start, end):
            var ti = self.tri_order[k]
            var p0 = tri_v0[ti]
            var p1 = tri_v1[ti]
            var p2 = tri_v2[ti]
            bmin = Vec3(
                min(bmin.x, min(p0.x, min(p1.x, p2.x))),
                min(bmin.y, min(p0.y, min(p1.y, p2.y))),
                min(bmin.z, min(p0.z, min(p1.z, p2.z))),
            )
            bmax = Vec3(
                max(bmax.x, max(p0.x, max(p1.x, p2.x))),
                max(bmax.y, max(p0.y, max(p1.y, p2.y))),
                max(bmax.z, max(p0.z, max(p1.z, p2.z))),
            )
            var c = tri_c[ti]
            cmin = Vec3(min(cmin.x, c.x), min(cmin.y, c.y), min(cmin.z, c.z))
            cmax = Vec3(max(cmax.x, c.x), max(cmax.y, c.y), max(cmax.z, c.z))
        node.bmin = bmin
        node.bmax = bmax
        var cnt = end - start
        if cnt <= 4 or depth >= 28:
            node.first = start
            node.count = cnt
            self.nodes.append(node)
            return node_idx
        var ext = cmax - cmin
        var axis = 0
        if ext.y >= ext.x and ext.y >= ext.z:
            axis = 1
        elif ext.z >= ext.x and ext.z >= ext.y:
            axis = 2
        var split_val = (cmin.x + cmax.x) * Float32(0.5)
        if axis == 1:
            split_val = (cmin.y + cmax.y) * Float32(0.5)
        elif axis == 2:
            split_val = (cmin.z + cmax.z) * Float32(0.5)
        var mid = start
        for k in range(start, end):
            var ti = self.tri_order[k]
            var cv = tri_c[ti].x if axis == 0 else (tri_c[ti].y if axis == 1 else tri_c[ti].z)
            if cv < split_val:
                var tmp = self.tri_order[mid]
                self.tri_order[mid] = ti
                self.tri_order[k] = tmp
                mid += 1
        if mid == start or mid == end:
            mid = start + cnt // 2
        self.nodes.append(node)
        var left_idx = self._build_range(start, mid, tri_v0, tri_v1, tri_v2, tri_c, depth + 1)
        var right_idx = self._build_range(mid, end, tri_v0, tri_v1, tri_v2, tri_c, depth + 1)
        self.nodes[node_idx].left = left_idx
        self.nodes[node_idx].right = right_idx
        return node_idx

    @always_inline
    def _aabb_hit(self, bmin: Vec3, bmax: Vec3, orig: Vec3, inv_dir: Vec3, max_t: Float32) -> Bool:
        var t0x = (bmin.x - orig.x) * inv_dir.x
        var t1x = (bmax.x - orig.x) * inv_dir.x
        var tmin = min(t0x, t1x)
        var tmax = max(t0x, t1x)
        var t0y = (bmin.y - orig.y) * inv_dir.y
        var t1y = (bmax.y - orig.y) * inv_dir.y
        tmin = max(tmin, min(t0y, t1y))
        tmax = min(tmax, max(t0y, t1y))
        var t0z = (bmin.z - orig.z) * inv_dir.z
        var t1z = (bmax.z - orig.z) * inv_dir.z
        tmin = max(tmin, min(t0z, t1z))
        tmax = min(tmax, max(t0z, t1z))
        return tmax >= max(Float32(0.0), tmin) and tmin <= max_t

    def any_hit(
        self,
        orig: Vec3,
        dir: Vec3,
        max_t: Float32,
        skip_tri: Int,
        tri_v0: List[Vec3],
        tri_v1: List[Vec3],
        tri_v2: List[Vec3],
    ) -> Bool:
        if len(self.nodes) == 0:
            return False
        var inv_x = Float32(1.0) / dir.x if abs(dir.x) > Float32(1.0e-8) else Float32(1.0e18)
        var inv_y = Float32(1.0) / dir.y if abs(dir.y) > Float32(1.0e-8) else Float32(1.0e18)
        var inv_z = Float32(1.0) / dir.z if abs(dir.z) > Float32(1.0e-8) else Float32(1.0e18)
        var inv_dir = Vec3(inv_x, inv_y, inv_z)
        var stack = List[Int](capacity=64)
        stack.append(0)
        while len(stack) > 0:
            var idx = stack.pop()
            var nd = self.nodes[idx]
            if not self._aabb_hit(nd.bmin, nd.bmax, orig, inv_dir, max_t):
                continue
            if nd.count > 0:
                for k in range(nd.first, nd.first + nd.count):
                    var oi = self.tri_order[k]
                    if oi == skip_tri:
                        continue
                    if _ray_tri_hit(orig, dir, tri_v0[oi], tri_v1[oi], tri_v2[oi], max_t):
                        return True
            else:
                if nd.left >= 0:
                    stack.append(nd.left)
                if nd.right >= 0:
                    stack.append(nd.right)
        return False


@always_inline
def _ray_tri_hit(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3, max_t: Float32) -> Bool:
    var e1 = v1 - v0
    var e2 = v2 - v0
    var h = dir.cross(e2)
    var a = e1.dot(h)
    if abs(a) < Float32(1.0e-7):
        return False
    var f = Float32(1.0) / a
    var s = orig - v0
    var u = f * s.dot(h)
    if u < Float32(0.0) or u > Float32(1.0):
        return False
    var q = s.cross(e1)
    var v = f * dir.dot(q)
    if v < Float32(0.0) or u + v > Float32(1.0):
        return False
    var t = f * e2.dot(q)
    return t > Float32(1.0e-3) and t < max_t - Float32(1.0e-3)


def plan_next_best_views(
    mesh: NativeMesh,
    budget: Int = 6,
    azimuth_steps: Int = 12,
    elevation_rings: Int = 3,
    min_view_cos: Float32 = Float32(0.18),
    check_self_occlusion: Bool = True,
    face_weights: List[Float32] = List[Float32](),
) -> NbvPlanResult:
    """Greedily selects up to `budget` camera views maximizing newly observed surface area.

    Optional `face_weights` (e.g., per-face depth/paint residuals) biases NBV selection
    toward high-uncertainty regions just like Co-Evolution's adaptive capture loop.
    """
    var res = NbvPlanResult()
    var vc = mesh.vertex_count()
    var ic = len(mesh.indices)
    var n_tris = ic // 3
    if vc < 3 or n_tris == 0 or budget <= 0:
        return res^

    # Compute mesh bounds & per-triangle centroid / outward normal / weighted area
    var lo = Vec3(mesh.positions[0], mesh.positions[1], mesh.positions[2])
    var hi = lo
    for i in range(1, vc):
        var p = Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var center = (lo + hi) * Float32(0.5)
    var radius = max(Float32(0.1), (hi - lo).length() * Float32(0.5))
    var orbit_r = radius * Float32(2.6)

    var tri_c = List[Vec3](capacity=n_tris)
    var tri_n = List[Vec3](capacity=n_tris)
    var tri_w = List[Float32](capacity=n_tris)
    var tri_v0 = List[Vec3](capacity=n_tris)
    var tri_v1 = List[Vec3](capacity=n_tris)
    var tri_v2 = List[Vec3](capacity=n_tris)
    var total_w = Float32(0.0)

    for ti in range(n_tris):
        var i0 = mesh.indices[ti * 3]
        var i1 = mesh.indices[ti * 3 + 1]
        var i2 = mesh.indices[ti * 3 + 2]
        var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var cr = (p1 - p0).cross(p2 - p0)
        var area = cr.length() * Float32(0.5)
        var fn_v = cr.normalized() if area > Float32(1.0e-8) else Vec3(0, 1, 0)
        var mult = face_weights[ti] if ti < len(face_weights) else Float32(1.0)
        var w = max(Float32(0.0), area * mult)
        tri_c.append((p0 + p1 + p2) * Float32(0.33333334))
        tri_n.append(fn_v)
        tri_w.append(w)
        tri_v0.append(p0)
        tri_v1.append(p1)
        tri_v2.append(p2)
        total_w += w

    res.total_weighted_area = total_w
    if total_w < Float32(1.0e-8):
        return res^

    # Build candidate camera sphere (multi-ring azimuth/elevation + top & bottom poles)
    var cand_az = List[Float32]()
    var cand_el = List[Float32]()
    var cand_pos = List[Vec3]()
    var az_n = max(4, azimuth_steps)
    var el_n = max(1, elevation_rings)

    for er in range(el_n):
        var el_deg = Float32(-18.0) + Float32(72.0) * Float32(er) / Float32(max(1, el_n - 1)) if el_n > 1 else Float32(20.0)
        var el = el_deg * _PI / Float32(180.0)
        var ce = cos(el)
        var se = sin(el)
        for ar in range(az_n):
            var az_deg = Float32(360.0) * Float32(ar) / Float32(az_n)
            var az = az_deg * _PI / Float32(180.0)
            cand_az.append(az_deg)
            cand_el.append(el_deg)
            cand_pos.append(center + Vec3(sin(az) * ce, se, cos(az) * ce) * orbit_r)
    # Add zenith (+82 deg) and nadir (-82 deg) candidates so tops & undersides can be covered
    cand_az.append(Float32(0.0)); cand_el.append(Float32(82.0))
    cand_pos.append(center + Vec3(Float32(0.14), Float32(0.99), Float32(0.0)).normalized() * orbit_r)
    cand_az.append(Float32(180.0)); cand_el.append(Float32(-82.0))
    cand_pos.append(center + Vec3(Float32(-0.14), Float32(-0.99), Float32(0.0)).normalized() * orbit_r)

    var n_cands = len(cand_pos)
    res.candidate_count = n_cands

    # Precompute visibility quality matrix [n_cands * n_tris] in [0, 1] using BVH raycasting
    # (no 1,200-triangle occlusion cutoff; handles arbitrary production triangle counts in O(log F)).
    var vis = List[Float32](length=n_cands * n_tris, fill=Float32(0.0))
    var do_occ = check_self_occlusion
    var bvh = _NbvBvh()
    if do_occ:
        bvh.build(tri_v0, tri_v1, tri_v2, tri_c)
        res.used_bvh_occlusion = True

    for ci in range(n_cands):
        var cpos = cand_pos[ci]
        for ti in range(n_tris):
            if tri_w[ti] <= Float32(0.0):
                continue
            var to_cam = cpos - tri_c[ti]
            var dist = to_cam.length()
            if dist < Float32(1.0e-5):
                continue
            var vdir = to_cam * (Float32(1.0) / dist)
            var ndv = tri_n[ti].dot(vdir)
            if ndv < min_view_cos:
                continue
            var occluded = False
            if do_occ:
                res.occlusion_rays_cast += 1
                var ray_o = tri_c[ti] + tri_n[ti] * Float32(1.0e-3)
                occluded = bvh.any_hit(ray_o, vdir, dist, ti, tri_v0, tri_v1, tri_v2)
                if occluded:
                    res.occluded_samples += 1
            if not occluded:
                # Quality score rewards frontal views over grazing angles
                vis[ci * n_tris + ti] = min(Float32(1.0), (ndv - min_view_cos) / max(Float32(0.1), Float32(0.55) - min_view_cos))

    # Greedy submodular maximization of covered weighted surface area
    var covered = List[Float32](length=n_tris, fill=Float32(0.0))
    var picked = List[UInt8](length=n_cands, fill=UInt8(0))
    var cur_cov_area = Float32(0.0)
    var k_budget = min(budget, n_cands)

    for _ in range(k_budget):
        var best_ci = -1
        var best_gain = Float32(0.0)
        for ci in range(n_cands):
            if picked[ci] != 0:
                continue
            var gain = Float32(0.0)
            var base = ci * n_tris
            for ti in range(n_tris):
                var q = vis[base + ti]
                if q > covered[ti]:
                    gain += (q - covered[ti]) * tri_w[ti]
            if gain > best_gain:
                best_gain = gain
                best_ci = ci
        if best_ci < 0 or best_gain <= Float32(1.0e-7):
            break
        picked[best_ci] = UInt8(1)
        var base = best_ci * n_tris
        for ti in range(n_tris):
            var q = vis[base + ti]
            if q > covered[ti]:
                cur_cov_area += (q - covered[ti]) * tri_w[ti]
                covered[ti] = q
        var cov_frac = min(Float32(1.0), cur_cov_area / total_w)
        res.views.append(
            NbvCameraView(
                best_ci,
                cand_az[best_ci],
                cand_el[best_ci],
                cand_pos[best_ci],
                center,
                best_gain,
                cov_frac,
            )
        )
        res.final_coverage = cov_frac
        if cov_frac >= Float32(0.995):
            break

    return res^


# ---------------------------------------------------------------------------
# 2. Machine-Readable Asset Verification Certificate (`certificate.json`)
# ---------------------------------------------------------------------------


struct AssetCertificate(Copyable, Movable):
    """Unified machine-readable asset QA certificate across topology, physics & NBV coverage."""

    var asset_name: String
    var vertex_count: Int
    var triangle_count: Int
    var boundary_edges: Int
    var non_manifold_edges: Int
    var is_watertight: Bool
    var volume_m3: Float64
    var resting_margin_m: Float32
    var is_resting_stable: Bool
    var nbv_view_count: Int
    var nbv_surface_coverage: Float32
    var qa_passed: Bool

    def __init__(out self, asset_name: String = "asset"):
        self.asset_name = asset_name
        self.vertex_count = 0
        self.triangle_count = 0
        self.boundary_edges = 0
        self.non_manifold_edges = 0
        self.is_watertight = False
        self.volume_m3 = 0.0
        self.resting_margin_m = Float32(0.0)
        self.is_resting_stable = False
        self.nbv_view_count = 0
        self.nbv_surface_coverage = Float32(0.0)
        self.qa_passed = False

    def to_json(self) -> String:
        return (
            '{"asset":' + json_quote(self.asset_name)
            + ',"topology":{"vertices":' + String(self.vertex_count)
            + ',"triangles":' + String(self.triangle_count)
            + ',"boundary_edges":' + String(self.boundary_edges)
            + ',"non_manifold_edges":' + String(self.non_manifold_edges)
            + ',"watertight":' + ("true" if self.is_watertight else "false")
            + '},"physics":{"volume_m3":' + String(self.volume_m3)
            + ',"resting_margin_m":' + String(Float64(self.resting_margin_m))
            + ',"resting_stable":' + ("true" if self.is_resting_stable else "false")
            + '},"nbv":{"views":' + String(self.nbv_view_count)
            + ',"surface_coverage":' + String(Float64(self.nbv_surface_coverage))
            + '},"qa_passed":' + ("true" if self.qa_passed else "false") + "}"
        )


def certify_asset(
    mesh: NativeMesh,
    asset_name: String = "asset",
    nbv_budget: Int = 6,
    min_coverage: Float32 = Float32(0.85),
) -> AssetCertificate:
    """Runs topology, polyhedral volume, resting stability, and NBV coverage certification."""
    var cert = AssetCertificate(asset_name)
    var topo = inspect_mesh_topology(mesh)
    cert.vertex_count = topo.vertices
    cert.triangle_count = topo.faces
    cert.boundary_edges = topo.boundary_edges
    cert.non_manifold_edges = topo.non_manifold_edges
    cert.is_watertight = topo.watertight and topo.faces >= 4

    var mass = compute_polyhedral_mass_properties(mesh)
    cert.volume_m3 = mass.volume

    var stab = stabilize_mesh_to_stand(mesh, STABILIZE_COUNTERWEIGHT, Float32(0.0))
    cert.resting_margin_m = stab.initial_margin_m
    cert.is_resting_stable = stab.initial_margin_m >= Float32(0.0)

    var nbv = plan_next_best_views(mesh, nbv_budget, 10, 3, Float32(0.18), True)
    cert.nbv_view_count = len(nbv.views)
    cert.nbv_surface_coverage = nbv.final_coverage

    cert.qa_passed = (
        cert.non_manifold_edges == 0
        and cert.volume_m3 > 1.0e-6
        and cert.is_resting_stable
        and cert.nbv_surface_coverage >= min_coverage
    )
    return cert^
