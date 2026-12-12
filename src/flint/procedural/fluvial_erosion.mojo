"""Tectonic Uplift & Implicit Stream-Power Fluvial Erosion + River Extractor (`flint.procedural.fluvial_erosion`).

100% Pure Mojo 1.2 (MIT clean-room adaptation of Braun & Willett 2013 / Cordonnier et al. 2016
as used in `SamG-Coder/SmartImposter`):
  - Priority-flood depression-free receiver graph from sea-level edges (zero closed pits).
  - Reverse-topological upstream drainage-area accumulation `A`.
  - Unconditionally stable implicit stream-power fluvial erosion `dh/dt = U - K * A^m * S`
    coupled with hillslope diffusion.
  - Automatic Chaikin-smoothed river polyline extraction with hydraulic catchment widths
    `w ~ A^0.45` and monotonic downstream water-level enforcement.
"""
from std.collections import List
from std.math import floor, max, min, pow, sqrt

from flint.assets.image import encode_png
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3


@fieldwise_init
struct ErosionConfig(Copyable, ImplicitlyCopyable, Movable):
    var grid_n: Int
    var world_size_m: Float32
    var iters: Int
    var dt: Float32
    var uplift_rate: Float32
    var k_erode: Float32
    var m_area: Float32
    var diffusion: Float32
    var max_height_m: Float32
    var river_area_thresh_m2: Float32
    var seed: UInt32

    @staticmethod
    def default_cfg(grid_n: Int = 64) -> Self:
        return Self(
            max(16, grid_n),
            Float32(4000.0),
            48,
            Float32(1.0),
            Float32(1.2),
            Float32(2.2e-4),
            Float32(0.45),
            Float32(0.08),
            Float32(1200.0),
            Float32(1.8e5),
            UInt32(1337),
        )


struct RiverPolyline(Copyable, Movable):
    var points_xz: List[Vec2]
    var widths_m: List[Float32]
    var water_y: List[Float32]

    def __init__(out self):
        self.points_xz = List[Vec2]()
        self.widths_m = List[Float32]()
        self.water_y = List[Float32]()


struct ErodedTerrain(Copyable, Movable):
    var grid_n: Int
    var world_size_m: Float32
    var cell_size_m: Float32
    var heights: List[Float32]
    var drainage_area: List[Float32]
    var river_mask: List[Bool]
    var rivers: List[RiverPolyline]
    var max_elevation_m: Float32
    var river_cell_count: Int

    def __init__(out self, grid_n: Int = 64, world_size_m: Float32 = Float32(4000.0)):
        self.grid_n = max(16, grid_n)
        self.world_size_m = world_size_m
        self.cell_size_m = world_size_m / Float32(max(1, self.grid_n - 1))
        var n2 = self.grid_n * self.grid_n
        self.heights = List[Float32](length=n2, fill=Float32(0.0))
        self.drainage_area = List[Float32](length=n2, fill=Float32(0.0))
        self.river_mask = List[Bool](length=n2, fill=False)
        self.rivers = List[RiverPolyline]()
        self.max_elevation_m = Float32(0.0)
        self.river_cell_count = 0


@always_inline
def _hash01(ix: Int, iz: Int, seed: UInt32) -> Float32:
    var h = (UInt32(ix) * UInt32(0x8DA6B343)) ^ (UInt32(iz) * UInt32(0xD8163841)) ^ (seed * UInt32(0xCB1AB31F))
    h ^= h >> 13
    h *= UInt32(0x5BD1E995)
    h ^= h >> 15
    return Float32(h & UInt32(0x00FFFFFF)) / Float32(16777215.0)


def _vnoise(x: Float32, z: Float32, seed: UInt32) -> Float32:
    var ix = Int(floor(x))
    var iz = Int(floor(z))
    var fx = x - Float32(ix)
    var fz = z - Float32(iz)
    var ux = fx * fx * (Float32(3.0) - Float32(2.0) * fx)
    var uz = fz * fz * (Float32(3.0) - Float32(2.0) * fz)
    var a = _hash01(ix, iz, seed)
    var b = _hash01(ix + 1, iz, seed)
    var c = _hash01(ix, iz + 1, seed)
    var d = _hash01(ix + 1, iz + 1, seed)
    var ab = a + (b - a) * ux
    var cd = c + (d - c) * ux
    return ab + (cd - ab) * uz


def _fbm(x: Float32, z: Float32, seed: UInt32) -> Float32:
    var s = Float32(0.0)
    var amp = Float32(1.0)
    var freq = Float32(1.0)
    var norm = Float32(0.0)
    for o in range(4):
        s += (_vnoise(x * freq, z * freq, seed + UInt32(o * 101)) * Float32(2.0) - Float32(1.0)) * amp
        norm += amp
        amp *= Float32(0.5)
        freq *= Float32(2.03)
    return s / norm


struct _MinHeap(Copyable, Movable):
    var keys: List[Float32]
    var vals: List[Int]

    def __init__(out self, cap: Int = 256):
        self.keys = List[Float32](capacity=cap)
        self.vals = List[Int](capacity=cap)

    def push(mut self, k: Float32, v: Int):
        var i = len(self.keys)
        self.keys.append(k)
        self.vals.append(v)
        while i > 0:
            var p = (i - 1) // 2
            if self.keys[p] <= self.keys[i]:
                break
            var tk = self.keys[p]; self.keys[p] = self.keys[i]; self.keys[i] = tk
            var tv = self.vals[p]; self.vals[p] = self.vals[i]; self.vals[i] = tv
            i = p

    def pop(mut self) -> Tuple[Float32, Int]:
        var rk = self.keys[0]
        var rv = self.vals[0]
        var last = len(self.keys) - 1
        self.keys[0] = self.keys[last]
        self.vals[0] = self.vals[last]
        _ = self.keys.pop()
        _ = self.vals.pop()
        var n = len(self.keys)
        var i = 0
        while True:
            var l = i * 2 + 1
            var r = l + 1
            var sm = i
            if l < n and self.keys[l] < self.keys[sm]:
                sm = l
            if r < n and self.keys[r] < self.keys[sm]:
                sm = r
            if sm == i:
                break
            var tk = self.keys[i]; self.keys[i] = self.keys[sm]; self.keys[sm] = tk
            var tv = self.vals[i]; self.vals[i] = self.vals[sm]; self.vals[sm] = tv
            i = sm
        return (rk, rv)


def _priority_flood_receivers(
    heights: List[Float32],
    gn: Int,
) -> Tuple[List[Int], List[Int]]:
    """Priority-flood from all 4 sea-level boundaries -> depression-free `(receiver, topo_order)`."""
    var n2 = gn * gn
    var receiver = List[Int](length=n2, fill=-1)
    var visited = List[Bool](length=n2, fill=False)
    var topo = List[Int](capacity=n2)
    var heap = _MinHeap(n2)

    for z in range(gn):
        for x in range(gn):
            if x == 0 or x == gn - 1 or z == 0 or z == gn - 1:
                var idx = z * gn + x
                visited[idx] = True
                receiver[idx] = idx
                heap.push(heights[idx], idx)

    while len(heap.keys) > 0:
        var top = heap.pop()
        var cur = top[1]
        topo.append(cur)
        var cx = cur % gn
        var cz = cur // gn
        for dz in range(-1, 2):
            for dx in range(-1, 2):
                if dx == 0 and dz == 0:
                    continue
                var nx = cx + dx
                var nz = cz + dz
                if nx < 0 or nx >= gn or nz < 0 or nz >= gn:
                    continue
                var nidx = nz * gn + nx
                if visited[nidx]:
                    continue
                visited[nidx] = True
                receiver[nidx] = cur
                heap.push(max(heights[nidx], top[0] + Float32(1e-4)), nidx)

    return (receiver^, topo^)


def _chaikin_smooth_river(raw: RiverPolyline) -> RiverPolyline:
    var n = len(raw.points_xz)
    if n < 3:
        return raw.copy()
    var out = RiverPolyline()
    out.points_xz.append(raw.points_xz[0])
    out.widths_m.append(raw.widths_m[0])
    out.water_y.append(raw.water_y[0])
    for i in range(n - 1):
        var p0 = raw.points_xz[i]
        var p1 = raw.points_xz[i + 1]
        var w0 = raw.widths_m[i]
        var w1 = raw.widths_m[i + 1]
        var y0 = raw.water_y[i]
        var y1 = raw.water_y[i + 1]
        out.points_xz.append(Vec2(p0.x * Float32(0.75) + p1.x * Float32(0.25), p0.y * Float32(0.75) + p1.y * Float32(0.25)))
        out.widths_m.append(w0 * Float32(0.75) + w1 * Float32(0.25))
        out.water_y.append(min(out.water_y[len(out.water_y) - 1], y0 * Float32(0.75) + y1 * Float32(0.25)))
        out.points_xz.append(Vec2(p0.x * Float32(0.25) + p1.x * Float32(0.75), p0.y * Float32(0.25) + p1.y * Float32(0.75)))
        out.widths_m.append(w0 * Float32(0.25) + w1 * Float32(0.75))
        out.water_y.append(min(out.water_y[len(out.water_y) - 1], y0 * Float32(0.25) + y1 * Float32(0.75)))
    out.points_xz.append(raw.points_xz[n - 1])
    out.widths_m.append(raw.widths_m[n - 1])
    out.water_y.append(min(out.water_y[len(out.water_y) - 1], raw.water_y[n - 1]))
    return out^


def simulate_fluvial_erosion(cfg: ErosionConfig) -> ErodedTerrain:
    """Runs tectonic uplift + implicit stream-power fluvial erosion and extracts smoothed river networks."""
    var gn = max(16, cfg.grid_n)
    var terr = ErodedTerrain(gn, cfg.world_size_m)
    var n2 = gn * gn
    var cell_m = terr.cell_size_m
    var cell_area = cell_m * cell_m

    # Initial tectonic uplift mask (mountain massif interior tapering to sea-level edges)
    var uplift = List[Float32](length=n2, fill=Float32(0.0))
    for z in range(gn):
        var fz = Float32(z) / Float32(gn - 1)
        var ez = min(fz, Float32(1.0) - fz) * Float32(4.0)
        for x in range(gn):
            var fx = Float32(x) / Float32(gn - 1)
            var ex = min(fx, Float32(1.0) - fx) * Float32(4.0)
            var edge_mask = max(Float32(0.0), min(Float32(1.0), min(ex, ez)))
            var ridge = Float32(0.55) + Float32(0.45) * _fbm(fx * Float32(3.2), fz * Float32(3.2), cfg.seed)
            var u = max(Float32(0.05), ridge) * edge_mask * cfg.uplift_rate
            var idx = z * gn + x
            uplift[idx] = u
            terr.heights[idx] = u * Float32(4.0) + _hash01(x, z, cfg.seed + 7) * Float32(0.5) * edge_mask

    var receiver = List[Int](length=n2, fill=0)

    for _ in range(max(1, cfg.iters)):
        var pf = _priority_flood_receivers(terr.heights, gn)
        receiver = pf[0].copy()
        ref topo = pf[1]

        # Accumulate upstream drainage area A in reverse topological order
        for i in range(n2):
            terr.drainage_area[i] = cell_area
        for ti in range(len(topo) - 1, -1, -1):
            var c = topo[ti]
            var rec = receiver[c]
            if rec != c:
                terr.drainage_area[rec] += terr.drainage_area[c]

        # Implicit stream-power erosion in downstream topological order
        for ti in range(len(topo)):
            var c = topo[ti]
            var rec = receiver[c]
            if rec == c:
                terr.heights[c] = Float32(0.0)
                continue
            var cx = c % gn; var cz = c // gn
            var rx = rec % gn; var rz = rec // gn
            var dist = cell_m * (Float32(1.4142135) if (cx != rx and cz != rz) else Float32(1.0))
            var area_pow = pow(max(Float32(1.0), terr.drainage_area[c]), cfg.m_area)
            var coeff = cfg.dt * cfg.k_erode * area_pow / max(Float32(1e-3), dist)
            var h_new = (terr.heights[c] + cfg.dt * uplift[c] + coeff * terr.heights[rec]) / (Float32(1.0) + coeff)
            terr.heights[c] = max(terr.heights[rec], h_new)

        # Gentle hillslope diffusion rounding ridges
        if cfg.diffusion > Float32(0.0):
            var nxt = terr.heights.copy()
            for z in range(1, gn - 1):
                for x in range(1, gn - 1):
                    var i = z * gn + x
                    var avg = (terr.heights[i - 1] + terr.heights[i + 1] + terr.heights[i - gn] + terr.heights[i + gn]) * Float32(0.25)
                    nxt[i] = terr.heights[i] + (avg - terr.heights[i]) * cfg.diffusion
            terr.heights = nxt^

    # Rescale peak summit to cfg.max_height_m
    var peak = Float32(1e-3)
    for i in range(n2):
        if terr.heights[i] > peak:
            peak = terr.heights[i]
    var scale = cfg.max_height_m / peak
    for i in range(n2):
        terr.heights[i] *= scale
    terr.max_elevation_m = cfg.max_height_m

    # Mark river cells & trace downstream polylines from river headwaters
    var has_river_in = List[Bool](length=n2, fill=False)
    for i in range(n2):
        if terr.drainage_area[i] >= cfg.river_area_thresh_m2:
            terr.river_mask[i] = True
            terr.river_cell_count += 1
            if receiver[i] != i:
                has_river_in[receiver[i]] = True

    var traced = List[Bool](length=n2, fill=False)
    for i in range(n2):
        if terr.river_mask[i] and not has_river_in[i]:
            var rp = RiverPolyline()
            var cur = i
            var steps = 0
            while steps < gn * 2:
                var cx = cur % gn
                var cz = cur // gn
                var wx = Float32(cx) * cell_m
                var wz = Float32(cz) * cell_m
                var w_river = max(Float32(3.0), Float32(0.06) * pow(max(Float32(1.0), terr.drainage_area[cur]), Float32(0.45)))
                var wy = terr.heights[cur]
                if len(rp.water_y) > 0:
                    wy = min(wy, rp.water_y[len(rp.water_y) - 1])
                rp.points_xz.append(Vec2(wx, wz))
                rp.widths_m.append(w_river)
                rp.water_y.append(wy)
                traced[cur] = True
                var nxt = receiver[cur]
                if nxt == cur or traced[nxt]:
                    break
                cur = nxt
                steps += 1
            if len(rp.points_xz) >= 3:
                terr.rivers.append(_chaikin_smooth_river(rp))

    return terr^


def export_erosion_heightmap_png(terrain: ErodedTerrain) -> List[UInt8]:
    """Exports hypsometric elevation + cyan river-network preview PNG."""
    var gn = terrain.grid_n
    var px = List[UInt32](length=gn * gn, fill=UInt32(0xFF000000))
    var inv_max = Float32(1.0) / max(Float32(1.0), terrain.max_elevation_m)
    for i in range(gn * gn):
        if terrain.river_mask[i]:
            px[i] = (UInt32(255) << 24) | (UInt32(46) << 16) | (UInt32(142) << 8) | UInt32(226)
        else:
            var h = max(Float32(0.0), min(Float32(1.0), terrain.heights[i] * inv_max))
            var r = Int((Float32(48.0) + Float32(198.0) * h) + Float32(0.5))
            var g = Int((Float32(92.0) + Float32(150.0) * h) + Float32(0.5))
            var b = Int((Float32(52.0) + Float32(182.0) * h * h) + Float32(0.5))
            px[i] = (UInt32(255) << 24) | (UInt32(min(255, r)) << 16) | (UInt32(min(255, g)) << 8) | UInt32(min(255, b))
    return encode_png(px, gn, gn, "Flint FluvialErosion", alpha=False)


def eroded_terrain_to_mesh(terrain: ErodedTerrain) -> NativeMesh:
    var gn = terrain.grid_n
    var mb = MeshBuilder()
    for z in range(gn):
        for x in range(gn):
            var i = z * gn + x
            var h = terrain.heights[i]
            var hl = terrain.heights[z * gn + max(0, x - 1)]
            var hr = terrain.heights[z * gn + min(gn - 1, x + 1)]
            var hd = terrain.heights[max(0, z - 1) * gn + x]
            var hu = terrain.heights[min(gn - 1, z + 1) * gn + x]
            var n = Vec3(hl - hr, Float32(2.0) * terrain.cell_size_m, hd - hu)
            var nl = max(Float32(1e-6), sqrt(n.x * n.x + n.y * n.y + n.z * n.z))
            _ = mb.add_vertex(
                Vec3(Float32(x) * terrain.cell_size_m, h, Float32(z) * terrain.cell_size_m),
                Vec3(n.x / nl, n.y / nl, n.z / nl),
                Float32(x) / Float32(gn - 1),
                Float32(z) / Float32(gn - 1),
            )
    for z in range(gn - 1):
        for x in range(gn - 1):
            var i0 = z * gn + x
            mb.add_quad(i0, i0 + gn, i0 + gn + 1, i0 + 1)
    return mb^.finish()


def _priority_flood_receivers_rect(
    heights: List[Float32],
    nx: Int,
    nz: Int,
) -> Tuple[List[Int], List[Int]]:
    """Priority-flood from all 4 boundaries on a rectangular `(nx, nz)` grid."""
    var n2 = nx * nz
    var receiver = List[Int](length=n2, fill=-1)
    var visited = List[Bool](length=n2, fill=False)
    var topo = List[Int](capacity=n2)
    var heap = _MinHeap(n2)

    for z in range(nz):
        for x in range(nx):
            if x == 0 or x == nx - 1 or z == 0 or z == nz - 1:
                var idx = z * nx + x
                visited[idx] = True
                receiver[idx] = idx
                heap.push(heights[idx], idx)

    while len(heap.keys) > 0:
        var top = heap.pop()
        var cur = top[1]
        topo.append(cur)
        var cx = cur % nx
        var cz = cur // nx
        for dz in range(-1, 2):
            for dx in range(-1, 2):
                if dx == 0 and dz == 0:
                    continue
                var nxx = cx + dx
                var nzz = cz + dz
                if nxx < 0 or nxx >= nx or nzz < 0 or nzz >= nz:
                    continue
                var nidx = nzz * nx + nxx
                if visited[nidx]:
                    continue
                visited[nidx] = True
                receiver[nidx] = cur
                heap.push(max(heights[nidx], top[0] + Float32(1e-4)), nidx)

    return (receiver^, topo^)


def apply_fluvial_erosion_inplace(
    mut heights: List[Float32],
    mut drainage_area: List[Float32],
    nx: Int,
    nz: Int,
    cell_size_m: Float32,
    hardness: List[Float32],
    iters: Int = 4,
    dt: Float32 = Float32(0.5),
    uplift_rate: Float32 = Float32(0.0),
    k_erode: Float32 = Float32(1.6e-4),
    m_area: Float32 = Float32(0.45),
    diffusion: Float32 = Float32(0.04),
    preserve_boundary_heights: Bool = True,
) -> Float64:
    """Runs strata-hardness-aware implicit stream-power fluvial erosion directly on a rectangular height grid.

    Returns total volume eroded (sum of `max(0, h_before - h_after)`). When
    `preserve_boundary_heights=True`, outer border cells keep their input elevation
    instead of clamping to sea level, allowing seamless tiled halo-border erosion.
    """
    var n2 = nx * nz
    if nx < 3 or nz < 3 or len(heights) < n2:
        return Float64(0.0)
    if len(drainage_area) < n2:
        drainage_area = List[Float32](length=n2, fill=Float32(0.0))

    var cell_m = max(Float32(0.05), cell_size_m)
    var cell_area = cell_m * cell_m
    var has_hard = len(hardness) >= n2
    var total_eroded = Float64(0.0)

    for _ in range(max(1, iters)):
        var pf = _priority_flood_receivers_rect(heights, nx, nz)
        ref receiver = pf[0]
        ref topo = pf[1]

        for i in range(n2):
            drainage_area[i] = cell_area
        for ti in range(len(topo) - 1, -1, -1):
            var c = topo[ti]
            var rec = receiver[c]
            if rec != c:
                drainage_area[rec] += drainage_area[c]

        for ti in range(len(topo)):
            var c = topo[ti]
            var rec = receiver[c]
            if rec == c:
                if not preserve_boundary_heights:
                    heights[c] = Float32(0.0)
                continue
            var cx = c % nx
            var cz = c // nx
            var rx = rec % nx
            var rz = rec // nx
            var dist = cell_m * (Float32(1.4142135) if (cx != rx and cz != rz) else Float32(1.0))
            var area_pow = pow(max(Float32(1.0), drainage_area[c]), m_area)
            var erod_mul = Float32(1.0)
            if has_hard:
                erod_mul = max(Float32(0.15), Float32(1.12) - hardness[c] * Float32(0.95))
            var coeff = dt * k_erode * erod_mul * area_pow / max(Float32(1e-3), dist)
            var h_old = heights[c]
            var h_new = (h_old + dt * uplift_rate + coeff * heights[rec]) / (Float32(1.0) + coeff)
            var h_clamped = max(heights[rec], h_new)
            if h_clamped < h_old:
                total_eroded += Float64(h_old - h_clamped)
            heights[c] = h_clamped

        if diffusion > Float32(0.0):
            var nxt = heights.copy()
            for z in range(1, nz - 1):
                for x in range(1, nx - 1):
                    var i = z * nx + x
                    var avg = (
                        heights[i - 1]
                        + heights[i + 1]
                        + heights[i - nx]
                        + heights[i + nx]
                    ) * Float32(0.25)
                    var d_mul = Float32(1.0)
                    if has_hard:
                        d_mul = max(Float32(0.25), Float32(1.05) - hardness[i] * Float32(0.75))
                    nxt[i] = heights[i] + (avg - heights[i]) * (diffusion * d_mul)
            heights = nxt^

    return total_eroded

