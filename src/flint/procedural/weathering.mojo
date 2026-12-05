"""Pure-Mojo 1.2 Geometry-Aware Curvature, Cavity & Weathering Mask Baker (`flint.procedural.weathering`).

Analyzes any indexed or unindexed `NativeMesh` (including split-vertex hard-edge meshes via
spatial position welding) deterministically without requiring UVs:
  - Per-vertex signed mean curvature (`> 0` convex ridges/edges -> edge wear/chipping;
    `< 0` concave creases/valleys -> cavity/grime), boosted by edge dihedral sharpness.
  - Multi-ring horizon ambient cavity & occlusion (`ambient_occlusion` in `[0, 1]`).
  - Upward slope & directional rain-exposure streaks (moss/snow/water streaks).
  - Ground-proximity / waterline dampness.
  - Normalized 4-channel PBR material blend weights (`WeatheringMaterialWeights`).
  - UV-free RGBA mask baking into `NativeMesh.colors` (`R=wear, G=cavity, B=upward, A=damp`)
    and `NativeMesh.ao`, plus palette vertex-color baking.
"""
from std.collections import Dict, List
from std.math import abs, isfinite, max, min, round, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.noise import fbm3d


@always_inline
def _clamp01(v: Float32) -> Float32:
    if not isfinite(v):
        return Float32(0.0)
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _smoothstep(edge0: Float32, edge1: Float32, x: Float32) -> Float32:
    if not isfinite(x):
        return Float32(0.0)
    var span = edge1 - edge0
    if abs(span) < Float32(1e-6):
        return Float32(1.0) if x >= edge1 else Float32(0.0)
    var t = _clamp01((x - edge0) / span)
    return t * t * (Float32(3.0) - Float32(2.0) * t)


@always_inline
def _safe_unit(v: Vec3, fallback: Vec3 = Vec3(0.0, 1.0, 0.0)) -> Vec3:
    if not (isfinite(v.x) and isfinite(v.y) and isfinite(v.z)):
        return fallback
    var l2 = v.length_squared()
    if not isfinite(l2) or l2 < Float32(1e-16):
        return fallback
    return v * (Float32(1.0) / sqrt(l2))


@always_inline
def _to_u8(v: Float32) -> UInt8:
    return UInt8(Int(_clamp01(v) * Float32(255.0) + Float32(0.5)))


@always_inline
def _weld_key(p: Vec3, inv_eps: Float64 = 10000.0) -> UInt64:
    var qx = Int(round(Float64(p.x) * inv_eps)) if isfinite(p.x) else 0
    var qy = Int(round(Float64(p.y) * inv_eps)) if isfinite(p.y) else 0
    var qz = Int(round(Float64(p.z) * inv_eps)) if isfinite(p.z) else 0
    var h = UInt64(qx) * UInt64(0x9E3779B97F4A7C15)
    h ^= UInt64(qy) * UInt64(0xBF58476D1CE4E5B9)
    h ^= UInt64(qz) * UInt64(0x94D049BB133111EB)
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    return h


@always_inline
def _edge_key(a: Int, b: Int, n_verts: Int) -> UInt64:
    var lo = min(a, b)
    var hi = max(a, b)
    return UInt64(lo) * UInt64(n_verts + 1) + UInt64(hi)


@fieldwise_init
struct WeatheringConfig(Copyable, Movable):
    """Parameters driving geometry-aware curvature, cavity, moss/snow, and dampness masks."""
    var edge_wear_gain: Float32
    var edge_wear_threshold: Float32
    var cavity_gain: Float32
    var cavity_threshold: Float32
    var slope_min_ny: Float32
    var slope_max_ny: Float32
    var rain_dir: Vec3
    var rain_streak_strength: Float32
    var noise_breakup: Float32
    var noise_frequency: Float32
    var ground_y: Float32
    var ground_damp_height: Float32
    var ao_strength: Float32
    var seed: Int

    @staticmethod
    def default(ground_y: Float32 = 0.0) -> Self:
        return Self(
            edge_wear_gain=Float32(1.45),
            edge_wear_threshold=Float32(0.05),
            cavity_gain=Float32(1.60),
            cavity_threshold=Float32(0.04),
            slope_min_ny=Float32(0.45),
            slope_max_ny=Float32(0.88),
            rain_dir=Vec3(0.0, 1.0, 0.0),
            rain_streak_strength=Float32(0.25),
            noise_breakup=Float32(0.12),
            noise_frequency=Float32(3.5),
            ground_y=ground_y,
            ground_damp_height=Float32(0.65),
            ao_strength=Float32(0.85),
            seed=4201,
        )


@fieldwise_init
struct WeatheringMaterialWeights(Copyable, ImplicitlyCopyable, Movable):
    """Normalized 4-layer PBR blend weights (`base + edge_wear + cavity_dirt + moss_snow == 1.0`)."""
    var base_weight: Float32
    var edge_wear_weight: Float32
    var cavity_dirt_weight: Float32
    var moss_snow_weight: Float32


@fieldwise_init
struct WeatheringPalette(Copyable, Movable):
    """Linear RGB material palette for direct vertex-color weathering preview/export."""
    var base_color: Vec3
    var edge_wear_color: Vec3
    var cavity_color: Vec3
    var moss_snow_color: Vec3
    var damp_darken: Float32

    @staticmethod
    def weathered_stone() -> Self:
        return Self(
            base_color=Vec3(0.42, 0.41, 0.39),
            edge_wear_color=Vec3(0.72, 0.70, 0.65),
            cavity_color=Vec3(0.14, 0.13, 0.11),
            moss_snow_color=Vec3(0.22, 0.36, 0.16),
            damp_darken=Float32(0.35),
        )


struct WeatheringAnalysis(Copyable, Movable):
    """Full per-vertex geometry analysis & normalized PBR material blend weights."""
    var mean_curvature: List[Float32]
    var edge_wear: List[Float32]
    var cavity: List[Float32]
    var upward_exposure: List[Float32]
    var ground_damp: List[Float32]
    var ambient_occlusion: List[Float32]
    var material_weights: List[WeatheringMaterialWeights]

    def __init__(out self, vertex_count: Int = 0):
        self.mean_curvature = List[Float32](length=vertex_count, fill=Float32(0.0))
        self.edge_wear = List[Float32](length=vertex_count, fill=Float32(0.0))
        self.cavity = List[Float32](length=vertex_count, fill=Float32(0.0))
        self.upward_exposure = List[Float32](length=vertex_count, fill=Float32(0.0))
        self.ground_damp = List[Float32](length=vertex_count, fill=Float32(0.0))
        self.ambient_occlusion = List[Float32](length=vertex_count, fill=Float32(1.0))
        self.material_weights = List[WeatheringMaterialWeights](
            length=vertex_count,
            fill=WeatheringMaterialWeights(Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0)),
        )

    def vertex_count(self) -> Int:
        return len(self.mean_curvature)

    def to_splat_weights_u24(self) -> List[UInt32]:
        """Packs per-vertex normalized 4-layer PBR weathering weights into 24-bit words for
        `MeshletStore.append_splat_mesh` / `AaaRenderer.add_splat_mesh`:
          - bits `[0..7]`: `edge_wear_weight` (layer 1)
          - bits `[8..15]`: `cavity_dirt_weight` (layer 2)
          - bits `[16..23]`: `moss_snow_weight` (layer 3)
        Layer 0 (`base_weight`) is reconstructed on the GPU as `max(0, 1 - (w1 + w2 + w3))`."""
        var vc = len(self.material_weights)
        var out = List[UInt32](capacity=vc)
        for vi in range(vc):
            var mw = self.material_weights[vi]
            var w1 = UInt32(_to_u8(mw.edge_wear_weight))
            var w2 = UInt32(_to_u8(mw.cavity_dirt_weight))
            var w3 = UInt32(_to_u8(mw.moss_snow_weight))
            # Clamp sum <= 255 so base layer remains non-negative under GPU reconstruction
            var sum123 = w1 + w2 + w3
            if sum123 > UInt32(255):
                var scale = Float32(255.0) / Float32(sum123)
                w1 = UInt32(Int(Float32(w1) * scale))
                w2 = UInt32(Int(Float32(w2) * scale))
                w3 = min(UInt32(255) - w1 - w2, UInt32(Int(Float32(w3) * scale)))
            out.append((w1 & UInt32(0xFF)) | ((w2 & UInt32(0xFF)) << UInt32(8)) | ((w3 & UInt32(0xFF)) << UInt32(16)))
        return out^

    def apply_damp_ao(self, mut mesh: NativeMesh, damp_darken: Float32 = 0.25):
        """Folds `ambient_occlusion` and `ground_damp` into `mesh.ao` for splat-mesh rendering."""
        var vc = min(mesh.vertex_count(), len(self.ambient_occlusion))
        if len(mesh.ao) < vc:
            mesh.ao = List[UInt8](length=vc, fill=UInt8(255))
        var dd = _clamp01(damp_darken)
        for vi in range(vc):
            var damp_factor = Float32(1.0) - self.ground_damp[vi] * dd
            mesh.ao[vi] = _to_u8(self.ambient_occlusion[vi] * damp_factor)


struct _WeldedTopology(Movable):
    var orig_to_weld: List[Int]
    var weld_pos: List[Vec3]
    var weld_nrm: List[Vec3]
    var neighbors: List[List[Int]]
    var convex_dihedral: List[Float32]
    var concave_dihedral: List[Float32]

    def __init__(out self):
        self.orig_to_weld = List[Int]()
        self.weld_pos = List[Vec3]()
        self.weld_nrm = List[Vec3]()
        self.neighbors = List[List[Int]]()
        self.convex_dihedral = List[Float32]()
        self.concave_dihedral = List[Float32]()


def _build_welded_topology(mesh: NativeMesh) -> _WeldedTopology:
    var topo = _WeldedTopology()
    var vc = mesh.vertex_count()
    if vc <= 0:
        return topo^

    topo.orig_to_weld = List[Int](length=vc, fill=0)
    var pos_map = Dict[UInt64, List[Int]]()
    comptime WELD_EPS_SQ: Float32 = Float32(1e-7)

    for vi in range(vc):
        var p = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
        if not (isfinite(p.x) and isfinite(p.y) and isfinite(p.z)):
            p = Vec3(0.0, 0.0, 0.0)
        var k = _weld_key(p)
        var found = -1
        var bucket_opt = pos_map.get(k)
        if bucket_opt:
            var bucket = bucket_opt.value().copy()
            for bi in range(len(bucket)):
                var wi = bucket[bi]
                if (topo.weld_pos[wi] - p).length_squared() <= WELD_EPS_SQ:
                    found = wi
                    break
        if found < 0:
            found = len(topo.weld_pos)
            topo.weld_pos.append(p)
            topo.weld_nrm.append(Vec3(0.0, 0.0, 0.0))
            topo.neighbors.append(List[Int]())
            topo.convex_dihedral.append(Float32(0.0))
            topo.concave_dihedral.append(Float32(0.0))
            if k in pos_map:
                try:
                    pos_map[k].append(found)
                except:
                    pass
            else:
                var nl = List[Int]()
                nl.append(found)
                pos_map[k] = nl^
        topo.orig_to_weld[vi] = found

    var nw = len(topo.weld_pos)
    var tc = mesh.triangle_count()
    var has_idx = len(mesh.indices) >= tc * 3

    # Edge-to-first-face map for exact dihedral angle curvature across shared edges.
    var edge_seen = Dict[UInt64, Int]()
    var face_normals = List[Vec3](capacity=tc)
    var face_centroids = List[Vec3](capacity=tc)
    var neighbor_seen = Dict[UInt64, Bool]()

    for ti in range(tc):
        var i0 = mesh.indices[ti * 3] if has_idx else ti * 3
        var i1 = mesh.indices[ti * 3 + 1] if has_idx else ti * 3 + 1
        var i2 = mesh.indices[ti * 3 + 2] if has_idx else ti * 3 + 2
        if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
            face_normals.append(Vec3(0.0, 1.0, 0.0))
            face_centroids.append(Vec3(0.0, 0.0, 0.0))
            continue
        var w0 = topo.orig_to_weld[i0]
        var w1 = topo.orig_to_weld[i1]
        var w2 = topo.orig_to_weld[i2]
        var p0 = topo.weld_pos[w0]
        var p1 = topo.weld_pos[w1]
        var p2 = topo.weld_pos[w2]
        var cr = (p1 - p0).cross(p2 - p0)
        var fn_unit = _safe_unit(cr, Vec3(0.0, 1.0, 0.0))
        face_normals.append(fn_unit)
        face_centroids.append((p0 + p1 + p2) * Float32(1.0 / 3.0))

        # Area-weighted welded vertex normals
        topo.weld_nrm[w0] = topo.weld_nrm[w0] + cr
        topo.weld_nrm[w1] = topo.weld_nrm[w1] + cr
        topo.weld_nrm[w2] = topo.weld_nrm[w2] + cr

        # Record unique undirected edges and compute signed dihedral sharpness on shared edges
        var pairs_a: List[Int] = [w0, w1, w2]
        var pairs_b: List[Int] = [w1, w2, w0]
        for ei in range(3):
            var a = pairs_a[ei]
            var b = pairs_b[ei]
            if a == b:
                continue
            var ek = _edge_key(a, b, nw)
            if ek not in neighbor_seen:
                neighbor_seen[ek] = True
                topo.neighbors[a].append(b)
                topo.neighbors[b].append(a)

            var prev_opt = edge_seen.get(ek)
            if prev_opt:
                var prev_ti = prev_opt.value()
                var fn_a = face_normals[prev_ti]
                var fn_b = fn_unit
                var dot_n = max(Float32(-1.0), min(Float32(1.0), fn_a.dot(fn_b)))
                var bend = Float32(1.0) - dot_n  # 0 on flat, 1 on 90 deg, 2 on 180 deg
                if bend > Float32(1e-4):
                    # Sign check: vector from face_a centroid to face_b centroid dotted with fn_a.
                    # If < 0 -> face_b bends behind face_a -> CONVEX edge!
                    # If > 0 -> face_b bends in front of face_a -> CONCAVE crease!
                    var c_delta = face_centroids[ti] - face_centroids[prev_ti]
                    var side = c_delta.dot(fn_a)
                    if side < Float32(-1e-6):
                        topo.convex_dihedral[a] = max(topo.convex_dihedral[a], bend)
                        topo.convex_dihedral[b] = max(topo.convex_dihedral[b], bend)
                    elif side > Float32(1e-6):
                        topo.concave_dihedral[a] = max(topo.concave_dihedral[a], bend)
                        topo.concave_dihedral[b] = max(topo.concave_dihedral[b], bend)
            else:
                edge_seen[ek] = ti

    # Normalize welded vertex normals (fall back to mesh normals if degenerate)
    var has_nrm = len(mesh.normals) >= vc * 3
    for wi in range(nw):
        if topo.weld_nrm[wi].length_squared() > Float32(1e-16):
            topo.weld_nrm[wi] = _safe_unit(topo.weld_nrm[wi])
        else:
            topo.weld_nrm[wi] = Vec3(0.0, 1.0, 0.0)
    if has_nrm:
        for vi in range(vc):
            var wi = topo.orig_to_weld[vi]
            if topo.weld_nrm[wi].length_squared() <= Float32(1e-12):
                var mn = Vec3(mesh.normals[vi * 3], mesh.normals[vi * 3 + 1], mesh.normals[vi * 3 + 2])
                topo.weld_nrm[wi] = _safe_unit(mn, Vec3(0.0, 1.0, 0.0))

    return topo^


def _mesh_bounds_scale(weld_pos: List[Vec3]) -> Float32:
    var nw = len(weld_pos)
    if nw == 0:
        return Float32(1.0)
    var lo = weld_pos[0]
    var hi = weld_pos[0]
    for i in range(1, nw):
        var p = weld_pos[i]
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var half_diag = (hi - lo).length() * Float32(0.5)
    return max(Float32(0.25), half_diag)


def compute_vertex_mean_curvature(mesh: NativeMesh) -> List[Float32]:
    """Computes per-vertex scale- and resolution-invariant signed mean curvature (`> 0` convex, `< 0` concave)."""
    var vc = mesh.vertex_count()
    var out = List[Float32](length=vc, fill=Float32(0.0))
    if vc <= 0:
        return out^

    var topo = _build_welded_topology(mesh)
    var nw = len(topo.weld_pos)
    var bounds_scale = _mesh_bounds_scale(topo.weld_pos)
    var weld_curv = List[Float32](length=nw, fill=Float32(0.0))

    for wi in range(nw):
        ref nbs = topo.neighbors[wi]
        var deg = len(nbs)
        if deg == 0:
            continue
        var p = topo.weld_pos[wi]
        var n = topo.weld_nrm[wi]
        var lap = Vec3(0.0, 0.0, 0.0)
        var w_sum = Float32(0.0)
        var len_sum = Float32(0.0)
        for ni in range(deg):
            var nb = topo.weld_pos[nbs[ni]]
            var d = nb - p
            var elen = d.length()
            if elen < Float32(1e-6):
                continue
            var w = Float32(1.0) / elen
            lap = lap + d * w
            w_sum += w
            len_sum += elen
        if w_sum > Float32(1e-8) and len_sum > Float32(1e-8):
            var avg_disp = lap * (Float32(1.0) / w_sum)
            var avg_len = len_sum / Float32(deg)
            # Dimensionless discrete mean curvature: sagitta / h^2 * bounds_scale (invariant to tessellation & scale)
            var lap_curv = (-avg_disp.dot(n) / max(Float32(1e-6), avg_len * avg_len)) * bounds_scale
            var dihed = (topo.convex_dihedral[wi] - topo.concave_dihedral[wi]) * Float32(0.5)
            weld_curv[wi] = lap_curv + dihed

    for vi in range(vc):
        out[vi] = weld_curv[topo.orig_to_weld[vi]]
    return out^


def analyze_mesh_weathering(
    mesh: NativeMesh,
    config: WeatheringConfig = WeatheringConfig.default(),
) -> WeatheringAnalysis:
    """Computes deterministic per-vertex curvature, cavity, upward exposure, dampness, AO & PBR blend weights."""
    var vc = mesh.vertex_count()
    var res = WeatheringAnalysis(vc)
    if vc <= 0:
        return res^

    var topo = _build_welded_topology(mesh)
    var nw = len(topo.weld_pos)
    var bounds_scale = _mesh_bounds_scale(topo.weld_pos)
    var rain_dir = _safe_unit(config.rain_dir, Vec3(0.0, 1.0, 0.0))
    var n_freq = max(Float32(1e-4), config.noise_frequency)
    var damp_h = max(Float32(1e-4), config.ground_damp_height)

    var w_curv = List[Float32](length=nw, fill=Float32(0.0))
    var w_wear = List[Float32](length=nw, fill=Float32(0.0))
    var w_cav = List[Float32](length=nw, fill=Float32(0.0))
    var w_ao = List[Float32](length=nw, fill=Float32(1.0))

    for wi in range(nw):
        ref nbs = topo.neighbors[wi]
        var deg = len(nbs)
        var p = topo.weld_pos[wi]
        var n = topo.weld_nrm[wi]

        var lap_curv = Float32(0.0)
        var horizon_occ = Float32(0.0)
        var horizon_cnt = 0

        if deg > 0:
            var lap = Vec3(0.0, 0.0, 0.0)
            var w_sum = Float32(0.0)
            var len_sum = Float32(0.0)
            for ni in range(deg):
                var nb_idx = nbs[ni]
                var d = topo.weld_pos[nb_idx] - p
                var elen = d.length()
                if elen < Float32(1e-6):
                    continue
                var inv_l = Float32(1.0) / elen
                lap = lap + d * inv_l
                w_sum += inv_l
                len_sum += elen

                # 1-ring horizon occlusion: positive elevation above tangent plane occludes hemisphere
                var elev = max(Float32(0.0), (d * inv_l).dot(n))
                horizon_occ += elev
                horizon_cnt += 1

                # 2-ring horizon sampling for broader cavity / alcove detection
                ref nbs2 = topo.neighbors[nb_idx]
                var n2_lim = min(len(nbs2), 6)
                for n2i in range(n2_lim):
                    var nb2 = nbs2[n2i]
                    if nb2 == wi:
                        continue
                    var d2 = topo.weld_pos[nb2] - p
                    var l2 = d2.length()
                    if l2 > Float32(1e-5):
                        var elev2 = max(Float32(0.0), (d2 * (Float32(1.0) / l2)).dot(n))
                        horizon_occ += elev2 * Float32(0.5)
                        horizon_cnt += 1

            if w_sum > Float32(1e-8) and len_sum > Float32(1e-8):
                var avg_disp = lap * (Float32(1.0) / w_sum)
                var avg_len = len_sum / Float32(deg)
                lap_curv = (-avg_disp.dot(n) / max(Float32(1e-6), avg_len * avg_len)) * bounds_scale

        var convex_d = topo.convex_dihedral[wi]
        var concave_d = topo.concave_dihedral[wi]
        var signed_c = lap_curv + (convex_d - concave_d) * Float32(0.5)
        w_curv[wi] = signed_c

        # Edge wear from convex curvature + sharp convex dihedral angle
        var wear_signal = max(Float32(0.0), signed_c) * config.edge_wear_gain + convex_d * Float32(0.35)
        var wear = _smoothstep(config.edge_wear_threshold, Float32(1.0), wear_signal)

        # Cavity from concave curvature + concave dihedral crease + multi-ring horizon occlusion
        var mean_horizon = (horizon_occ / Float32(horizon_cnt)) if horizon_cnt > 0 else Float32(0.0)
        var cav_signal = max(Float32(0.0), -signed_c) * config.cavity_gain + concave_d * Float32(0.45) + mean_horizon * Float32(1.25)
        var cav = _smoothstep(config.cavity_threshold, Float32(1.0), cav_signal)
        var ao = _clamp01(Float32(1.0) - cav * config.ao_strength)

        w_wear[wi] = wear
        w_cav[wi] = cav
        w_ao[wi] = ao

    var has_nrm = len(mesh.normals) >= vc * 3
    for vi in range(vc):
        var wi = topo.orig_to_weld[vi]
        var p = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
        var vn = topo.weld_nrm[wi]
        if has_nrm:
            var mn = Vec3(mesh.normals[vi * 3], mesh.normals[vi * 3 + 1], mesh.normals[vi * 3 + 2])
            if mn.length_squared() > Float32(1e-12):
                vn = _safe_unit(mn, vn)

        var curv = w_curv[wi]
        var wear = w_wear[wi]
        var cav = w_cav[wi]
        var ao = w_ao[wi]

        # Subtle deterministic 3D FBM breakup so wear/moss/streaks look organic rather than sterile
        var breakup = Float32(0.0)
        if config.noise_breakup > Float32(0.0):
            breakup = fbm3d(p.x * n_freq, p.y * n_freq, p.z * n_freq, octaves=3, seed=config.seed) * config.noise_breakup

        if wear > Float32(0.01):
            wear = _clamp01(wear + breakup)
        if cav > Float32(0.01):
            cav = _clamp01(cav + breakup * Float32(0.5))

        # Upward slope + directional rain streaks (stretched along Y for water-runoff streaks)
        var up_slope = _smoothstep(config.slope_min_ny, config.slope_max_ny, vn.y)
        var rain_dot = _clamp01(vn.dot(rain_dir))
        var streak_n = Float32(0.5) + Float32(0.5) * fbm3d(
            p.x * n_freq * Float32(1.5),
            p.y * n_freq * Float32(0.3),
            p.z * n_freq * Float32(1.5),
            octaves=3,
            seed=config.seed + 7919,
        )
        var rain_streak = rain_dot * streak_n * config.rain_streak_strength
        var upward = _clamp01(up_slope * (Float32(1.0) - cav * Float32(0.25)) + rain_streak + breakup * Float32(0.4))

        # Ground-proximity / waterline dampness boosted inside concave bases
        var h_above = max(Float32(0.0), p.y - config.ground_y)
        var damp = _clamp01((Float32(1.0) - _smoothstep(Float32(0.0), damp_h, h_above)) * (Float32(0.75) + Float32(0.25) * cav))

        # Normalized 4-layer PBR blend weights
        var w_e = wear * Float32(0.70)
        var w_c = cav * Float32(0.80)
        var w_m = upward * Float32(0.65) * (Float32(1.0) - wear * Float32(0.5))
        var layer_sum = w_e + w_c + w_m
        var w_b: Float32
        if layer_sum >= Float32(1.0):
            var inv_s = Float32(1.0) / layer_sum
            w_e *= inv_s
            w_c *= inv_s
            w_m *= inv_s
            w_b = Float32(0.0)
        else:
            w_b = Float32(1.0) - layer_sum

        res.mean_curvature[vi] = curv
        res.edge_wear[vi] = wear
        res.cavity[vi] = cav
        res.upward_exposure[vi] = upward
        res.ground_damp[vi] = damp
        res.ambient_occlusion[vi] = ao
        res.material_weights[vi] = WeatheringMaterialWeights(w_b, w_e, w_c, w_m)

    return res^


def bake_weathering_masks(
    mut mesh: NativeMesh,
    config: WeatheringConfig = WeatheringConfig.default(),
) -> WeatheringAnalysis:
    """Bakes UV-free RGBA weathering masks into `mesh.colors` (`R=wear, G=cavity, B=upward, A=damp`) and `mesh.ao`."""
    var analysis = analyze_mesh_weathering(mesh, config)
    var vc = analysis.vertex_count()
    mesh.colors = List[UInt8](capacity=vc * 4)
    mesh.ao = List[UInt8](capacity=vc)
    for vi in range(vc):
        mesh.colors.append(_to_u8(analysis.edge_wear[vi]))
        mesh.colors.append(_to_u8(analysis.cavity[vi]))
        mesh.colors.append(_to_u8(analysis.upward_exposure[vi]))
        mesh.colors.append(_to_u8(analysis.ground_damp[vi]))
        mesh.ao.append(_to_u8(analysis.ambient_occlusion[vi]))
    return analysis^


def bake_weathering_vertex_colors(
    mut mesh: NativeMesh,
    analysis: WeatheringAnalysis,
    palette: WeatheringPalette = WeatheringPalette.weathered_stone(),
):
    """Bakes blended linear RGB weathering vertex colors from `analysis` + `palette` into `mesh.colors` & `mesh.ao`."""
    var vc = min(mesh.vertex_count(), analysis.vertex_count())
    mesh.colors = List[UInt8](capacity=vc * 4)
    mesh.ao = List[UInt8](capacity=vc)
    for vi in range(vc):
        var w = analysis.material_weights[vi]
        var col = (
            palette.base_color * w.base_weight
            + palette.edge_wear_color * w.edge_wear_weight
            + palette.cavity_color * w.cavity_dirt_weight
            + palette.moss_snow_color * w.moss_snow_weight
        )
        var damp_mul = Float32(1.0) - analysis.ground_damp[vi] * _clamp01(palette.damp_darken)
        var ao_mul = Float32(0.35) + Float32(0.65) * analysis.ambient_occlusion[vi]
        col = col * (damp_mul * ao_mul)
        mesh.colors.append(_to_u8(col.x))
        mesh.colors.append(_to_u8(col.y))
        mesh.colors.append(_to_u8(col.z))
        mesh.colors.append(UInt8(255))
        mesh.ao.append(_to_u8(analysis.ambient_occlusion[vi]))
