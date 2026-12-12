"""Freestanding Zero-Allocation Pure-Mojo WASM Procedural `#remix=` World Runtime (`flint.wasm.pcg_runtime`).

Compiles cleanly both natively (`-I src -I tests -O3 --fp-mode contract=off --Werror`)
and to a freestanding `<120 KiB` `wasm32-unknown-unknown` binary via:
    `python3 tools/sketch_wasm.py --mode pcg-runtime <mojo> src/flint/wasm/pcg_runtime.mojo <out.wasm>`

Zero heap allocations, zero OS syscalls, deterministic IEEE-754 procedural world cooking
directly in WASM linear memory from a compact 64-byte (`<256 B`) `#remix=` seed/param struct:
  - Multi-octave value/ridge FBM terrain heightfield (`grid_res` up to 64x64)
  - Catmull-Rom spline river channel carving + spline road embankment grading
  - Deterministic hydraulic droplet erosion + thermal talus relaxation
  - Analytic SDF rock boulders & stone arches with displaced procedural meshes snapped to terrain
  - Biome-aware deterministic scatter transform slab (12 floats/instance matching WebGPU slab layout)
  - Zero-copy linear-memory vertex (`12 f32/vert`: pos, normal, uv, rgb, ao), index (`u32`),
    spline, and instance buffers + deterministic 64-bit FNV-1a world hash.
"""
from std.math import abs, cos, floor, isfinite, max, min, sin, sqrt
from std.memory import bitcast
from std.sys import size_of

comptime PCG_MAX_GRID: Int = 64
comptime PCG_MAX_CELLS: Int = PCG_MAX_GRID * PCG_MAX_GRID  # 4096
comptime PCG_VERT_FLOATS: Int = 12  # px, py, pz, nx, ny, nz, u, v, r, g, b, ao
comptime PCG_MAX_VERTS: Int = 8192
comptime PCG_MAX_INDICES: Int = 36864
comptime PCG_SPLINE_SAMPLES: Int = 64
comptime PCG_SPLINE_FLOATS: Int = 4  # x, y, z, width
comptime PCG_MAX_INSTANCES: Int = 512
comptime PCG_INST_FLOATS: Int = 12  # [kind, flags, px, py, pz, qx, qy, qz, qw, sx, sy, sz]
comptime PCG_MAX_SDF_PROPS: Int = 40  # up to 32 rocks + 8 arches

# Biome IDs
comptime PCG_BIOME_FJORD: Int32 = 0
comptime PCG_BIOME_CANYON: Int32 = 1
comptime PCG_BIOME_MEADOW: Int32 = 2
comptime PCG_BIOME_VOLCANIC: Int32 = 3

# Scatter / prop instance kinds (stored in instance[0])
comptime PCG_INST_TREE: Int32 = 1
comptime PCG_INST_SHRUB: Int32 = 2
comptime PCG_INST_GRASS_CLUMP: Int32 = 3
comptime PCG_INST_SDF_ROCK: Int32 = 4
comptime PCG_INST_SDF_ARCH: Int32 = 5

# Parameter IDs for `flint_pcg_set_param`
comptime PCG_PARAM_SEED: Int32 = 0
comptime PCG_PARAM_GRID_RES: Int32 = 1
comptime PCG_PARAM_WORLD_SIZE: Int32 = 2
comptime PCG_PARAM_HEIGHT_SCALE: Int32 = 3
comptime PCG_PARAM_EROSION_ITERS: Int32 = 4
comptime PCG_PARAM_EROSION_STRENGTH: Int32 = 5
comptime PCG_PARAM_RIVER_MEANDER: Int32 = 6
comptime PCG_PARAM_RIVER_WIDTH: Int32 = 7
comptime PCG_PARAM_RIVER_DEPTH: Int32 = 8
comptime PCG_PARAM_ROAD_WIDTH: Int32 = 9
comptime PCG_PARAM_ROCK_COUNT: Int32 = 10
comptime PCG_PARAM_ARCH_COUNT: Int32 = 11
comptime PCG_PARAM_SCATTER_DENSITY: Int32 = 12
comptime PCG_PARAM_BIOME_ID: Int32 = 13
comptime PCG_PARAM_WATER_LEVEL: Int32 = 14
comptime PCG_PARAM_WIND_STRENGTH: Int32 = 15

comptime _PCG_PI: Float32 = 3.14159265
comptime _PCG_TAU: Float32 = 6.28318531


@always_inline
def _pcg_clamp(v: Float32, lo: Float32, hi: Float32, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return max(lo, min(hi, v))


@always_inline
def _pcg_smoothstep(edge0: Float32, edge1: Float32, x: Float32) -> Float32:
    var span = edge1 - edge0
    if abs(span) < Float32(1e-6):
        return Float32(1.0) if x >= edge1 else Float32(0.0)
    var t = _pcg_clamp((x - edge0) / span, 0.0, 1.0, 0.0)
    return t * t * (Float32(3.0) - Float32(2.0) * t)


@always_inline
def _pcg_hash_u32(x: UInt32) -> UInt32:
    var v = x
    v ^= v >> 16
    v *= UInt32(0x7FEB352D)
    v ^= v >> 15
    v *= UInt32(0x846CA68B)
    v ^= v >> 16
    return v


@always_inline
def _pcg_hash2(ix: Int, iz: Int, seed: UInt32) -> Float32:
    var h = _pcg_hash_u32(UInt32(ix * 374761393) ^ UInt32(iz * 668265263) ^ seed)
    return Float32(h & UInt32(0x00FFFFFF)) * Float32(1.0 / 16777216.0)


@always_inline
def _pcg_rng_next(mut state: UInt32) -> Float32:
    state = state * UInt32(1664525) + UInt32(1013904223)
    var h = _pcg_hash_u32(state)
    return Float32(h & UInt32(0x00FFFFFF)) * Float32(1.0 / 16777216.0)


@always_inline
def _pcg_value_noise2(x: Float32, z: Float32, seed: UInt32) -> Float32:
    var fx = floor(x)
    var fz = floor(z)
    var ix = Int(fx)
    var iz = Int(fz)
    var tx = x - fx
    var tz = z - fz
    var ux = tx * tx * (Float32(3.0) - Float32(2.0) * tx)
    var uz = tz * tz * (Float32(3.0) - Float32(2.0) * tz)
    var n00 = _pcg_hash2(ix, iz, seed)
    var n10 = _pcg_hash2(ix + 1, iz, seed)
    var n01 = _pcg_hash2(ix, iz + 1, seed)
    var n11 = _pcg_hash2(ix + 1, iz + 1, seed)
    var nx0 = n00 + (n10 - n00) * ux
    var nx1 = n01 + (n11 - n01) * ux
    return nx0 + (nx1 - nx0) * uz


def _pcg_fbm2(x: Float32, z: Float32, seed: UInt32, octaves: Int) -> Float32:
    var sum = Float32(0.0)
    var amp = Float32(0.5)
    var freq = Float32(1.0)
    var norm = Float32(0.0)
    for o in range(octaves):
        var n = _pcg_value_noise2(x * freq, z * freq, seed ^ UInt32(o * 1013 + 17))
        sum += n * amp
        norm += amp
        freq *= Float32(2.03)
        amp *= Float32(0.5)
    return sum / max(Float32(1e-5), norm)


def _pcg_ridge_fbm2(x: Float32, z: Float32, seed: UInt32, octaves: Int) -> Float32:
    var sum = Float32(0.0)
    var amp = Float32(0.55)
    var freq = Float32(1.0)
    var norm = Float32(0.0)
    for o in range(octaves):
        var n = _pcg_value_noise2(x * freq, z * freq, seed ^ UInt32(o * 2029 + 97))
        var r = Float32(1.0) - abs(n * Float32(2.0) - Float32(1.0))
        sum += r * r * amp
        norm += amp
        freq *= Float32(2.05)
        amp *= Float32(0.48)
    return sum / max(Float32(1e-5), norm)


@always_inline
def _pcg_catmull_rom(p0: Float32, p1: Float32, p2: Float32, p3: Float32, t: Float32) -> Float32:
    var t2 = t * t
    var t3 = t2 * t
    return Float32(0.5) * (
        Float32(2.0) * p1
        + (-p0 + p2) * t
        + (Float32(2.0) * p0 - Float32(5.0) * p1 + Float32(4.0) * p2 - p3) * t2
        + (-p0 + Float32(3.0) * p1 - Float32(3.0) * p2 + p3) * t3
    )


@always_inline
def _pcg_smin(a: Float32, b: Float32, k: Float32) -> Float32:
    var h = max(k - abs(a - b), Float32(0.0)) / max(Float32(1e-4), k)
    return min(a, b) - h * h * k * Float32(0.25)


@always_inline
def _pcg_fnv1a_u32(h: UInt64, v: UInt32) -> UInt64:
    var out = h ^ UInt64(v & 0xFF)
    out *= UInt64(1099511628211)
    out ^= UInt64((v >> 8) & 0xFF)
    out *= UInt64(1099511628211)
    out ^= UInt64((v >> 16) & 0xFF)
    out *= UInt64(1099511628211)
    out ^= UInt64((v >> 24) & 0xFF)
    out *= UInt64(1099511628211)
    return out


@always_inline
def _pcg_fnv1a_f32(h: UInt64, v: Float32) -> UInt64:
    var clean = Float32(0.0) if (not isfinite(v) or v == Float32(0.0)) else v
    return _pcg_fnv1a_u32(h, bitcast[DType.uint32](clean))


@fieldwise_init
struct WasmPcgParams(Copyable, ImplicitlyCopyable, Movable):
    """Compact 64-byte (`<256 B`) `#remix=` world recipe parameter struct."""
    var seed: UInt32
    var grid_res: Int32
    var world_size: Float32
    var height_scale: Float32
    var erosion_iters: Int32
    var erosion_strength: Float32
    var river_meander: Float32
    var river_width: Float32
    var river_depth: Float32
    var road_width: Float32
    var rock_count: Int32
    var arch_count: Int32
    var scatter_density: Float32
    var biome_id: Int32
    var water_level: Float32
    var wind_strength: Float32

    def __init__(out self, seed: UInt32 = 1337):
        self.seed = seed
        self.grid_res = 32
        self.world_size = 64.0
        self.height_scale = 14.0
        self.erosion_iters = 256
        self.erosion_strength = 0.45
        self.river_meander = 0.35
        self.river_width = 4.5
        self.river_depth = 3.2
        self.road_width = 2.6
        self.rock_count = 10
        self.arch_count = 2
        self.scatter_density = 0.65
        self.biome_id = PCG_BIOME_FJORD
        self.water_level = 1.6
        self.wind_strength = 0.40


@fieldwise_init
struct _PcgSdfProp(Copyable, ImplicitlyCopyable, Movable):
    """Analytic SDF primitive record for rocks (`kind=0`) and stone arches (`kind=1`)."""
    var active: Int32
    var kind: Int32  # 0 = displaced rock ellipsoid, 1 = stone arch (torus + pillars)
    var px: Float32
    var py: Float32
    var pz: Float32
    var yaw: Float32
    var rx: Float32
    var ry: Float32
    var rz: Float32
    var seed: UInt32

    def __init__(out self):
        self.active = 0
        self.kind = 0
        self.px = 0.0
        self.py = 0.0
        self.pz = 0.0
        self.yaw = 0.0
        self.rx = 1.0
        self.ry = 1.0
        self.rz = 1.0
        self.seed = 1


struct WasmPcgWorld(Copyable, Movable):
    """Freestanding zero-allocation WASM procedural world generator and mesh/instance arena."""
    var params: WasmPcgParams
    var grid_res: Int32
    var vertex_count: Int32
    var index_count: Int32
    var terrain_vert_count: Int32
    var terrain_index_count: Int32
    var prop_vert_count: Int32
    var prop_index_count: Int32
    var instance_count: Int32
    var sdf_prop_count: Int32
    var cook_count: Int32
    var world_hash: UInt64

    var heights: Array[Float32, PCG_MAX_CELLS]
    var wetness: Array[Float32, PCG_MAX_CELLS]
    var road_mask: Array[Float32, PCG_MAX_CELLS]
    var river_spline: Array[Float32, PCG_SPLINE_SAMPLES * PCG_SPLINE_FLOATS]
    var road_spline: Array[Float32, PCG_SPLINE_SAMPLES * PCG_SPLINE_FLOATS]
    var sdf_props: Array[_PcgSdfProp, PCG_MAX_SDF_PROPS]
    var vertices: Array[Float32, PCG_MAX_VERTS * PCG_VERT_FLOATS]
    var indices: Array[UInt32, PCG_MAX_INDICES]
    var instances: Array[Float32, PCG_MAX_INSTANCES * PCG_INST_FLOATS]

    def __init__(out self, seed: UInt32 = 1337):
        self.params = WasmPcgParams(seed)
        self.grid_res = 32
        self.vertex_count = 0
        self.index_count = 0
        self.terrain_vert_count = 0
        self.terrain_index_count = 0
        self.prop_vert_count = 0
        self.prop_index_count = 0
        self.instance_count = 0
        self.sdf_prop_count = 0
        self.cook_count = 0
        self.world_hash = 0
        self.heights = Array[Float32, PCG_MAX_CELLS](fill=0.0)
        self.wetness = Array[Float32, PCG_MAX_CELLS](fill=0.0)
        self.road_mask = Array[Float32, PCG_MAX_CELLS](fill=0.0)
        self.river_spline = Array[Float32, PCG_SPLINE_SAMPLES * PCG_SPLINE_FLOATS](fill=0.0)
        self.road_spline = Array[Float32, PCG_SPLINE_SAMPLES * PCG_SPLINE_FLOATS](fill=0.0)
        self.sdf_props = Array[_PcgSdfProp, PCG_MAX_SDF_PROPS](fill=_PcgSdfProp())
        self.vertices = Array[Float32, PCG_MAX_VERTS * PCG_VERT_FLOATS](fill=0.0)
        self.indices = Array[UInt32, PCG_MAX_INDICES](fill=0)
        self.instances = Array[Float32, PCG_MAX_INSTANCES * PCG_INST_FLOATS](fill=0.0)

    def reset(mut self, seed: UInt32 = 1337):
        """In-place zero-allocation initializer safe on zeroed WASM linear memory."""
        self.params = WasmPcgParams(seed)
        self.grid_res = 32
        self.vertex_count = 0
        self.index_count = 0
        self.terrain_vert_count = 0
        self.terrain_index_count = 0
        self.prop_vert_count = 0
        self.prop_index_count = 0
        self.instance_count = 0
        self.sdf_prop_count = 0
        self.cook_count = 0
        self.world_hash = 0
        for i in range(PCG_MAX_SDF_PROPS):
            self.sdf_props[i] = _PcgSdfProp()

    def set_param(mut self, param_id: Int32, value: Float32) -> Bool:
        if not isfinite(value):
            return False
        if param_id == PCG_PARAM_SEED:
            self.params.seed = UInt32(max(0, Int(value)))
            return True
        if param_id == PCG_PARAM_GRID_RES:
            self.params.grid_res = Int32(max(8, min(PCG_MAX_GRID, Int(value))))
            return True
        if param_id == PCG_PARAM_WORLD_SIZE:
            self.params.world_size = _pcg_clamp(value, 16.0, 256.0, 64.0)
            return True
        if param_id == PCG_PARAM_HEIGHT_SCALE:
            self.params.height_scale = _pcg_clamp(value, 1.0, 48.0, 14.0)
            return True
        if param_id == PCG_PARAM_EROSION_ITERS:
            self.params.erosion_iters = Int32(max(0, min(2048, Int(value))))
            return True
        if param_id == PCG_PARAM_EROSION_STRENGTH:
            self.params.erosion_strength = _pcg_clamp(value, 0.0, 1.5, 0.45)
            return True
        if param_id == PCG_PARAM_RIVER_MEANDER:
            self.params.river_meander = _pcg_clamp(value, 0.0, 1.0, 0.35)
            return True
        if param_id == PCG_PARAM_RIVER_WIDTH:
            self.params.river_width = _pcg_clamp(value, 0.0, 16.0, 4.5)
            return True
        if param_id == PCG_PARAM_RIVER_DEPTH:
            self.params.river_depth = _pcg_clamp(value, 0.0, 12.0, 3.2)
            return True
        if param_id == PCG_PARAM_ROAD_WIDTH:
            self.params.road_width = _pcg_clamp(value, 0.0, 10.0, 2.6)
            return True
        if param_id == PCG_PARAM_ROCK_COUNT:
            self.params.rock_count = Int32(max(0, min(32, Int(value))))
            return True
        if param_id == PCG_PARAM_ARCH_COUNT:
            self.params.arch_count = Int32(max(0, min(8, Int(value))))
            return True
        if param_id == PCG_PARAM_SCATTER_DENSITY:
            self.params.scatter_density = _pcg_clamp(value, 0.0, 1.0, 0.65)
            return True
        if param_id == PCG_PARAM_BIOME_ID:
            self.params.biome_id = Int32(max(0, min(3, Int(value))))
            return True
        if param_id == PCG_PARAM_WATER_LEVEL:
            self.params.water_level = _pcg_clamp(value, -8.0, 24.0, 1.6)
            return True
        if param_id == PCG_PARAM_WIND_STRENGTH:
            self.params.wind_strength = _pcg_clamp(value, 0.0, 2.0, 0.4)
            return True
        return False

    @always_inline
    def _cell_idx(self, gx: Int, gz: Int, res: Int) -> Int:
        var cx = max(0, min(res - 1, gx))
        var cz = max(0, min(res - 1, gz))
        return cz * res + cx

    def sample_height(self, wx: Float32, wz: Float32) -> Float32:
        """Bilinear heightfield interpolation at world `(wx, wz)`."""
        var res = max(2, Int(self.grid_res))
        var half = self.params.world_size * Float32(0.5)
        var u = _pcg_clamp((wx + half) / max(Float32(1.0), self.params.world_size), 0.0, 1.0, 0.5)
        var v = _pcg_clamp((wz + half) / max(Float32(1.0), self.params.world_size), 0.0, 1.0, 0.5)
        var fx = u * Float32(res - 1)
        var fz = v * Float32(res - 1)
        var x0 = min(res - 2, max(0, Int(floor(fx))))
        var z0 = min(res - 2, max(0, Int(floor(fz))))
        var tx = fx - Float32(x0)
        var tz = fz - Float32(z0)
        var h00 = self.heights[z0 * res + x0]
        var h10 = self.heights[z0 * res + x0 + 1]
        var h01 = self.heights[(z0 + 1) * res + x0]
        var h11 = self.heights[(z0 + 1) * res + x0 + 1]
        var hx0 = h00 + (h10 - h00) * tx
        var hx1 = h01 + (h11 - h01) * tx
        return hx0 + (hx1 - hx0) * tz

    def sample_normal(self, wx: Float32, wz: Float32) -> Tuple[Float32, Float32, Float32]:
        var eps = max(Float32(0.25), self.params.world_size / Float32(max(8, Int(self.grid_res))))
        var hl = self.sample_height(wx - eps, wz)
        var hr = self.sample_height(wx + eps, wz)
        var hd = self.sample_height(wx, wz - eps)
        var hu = self.sample_height(wx, wz + eps)
        var nx = hl - hr
        var ny = Float32(2.0) * eps
        var nz = hd - hu
        var inv = Float32(1.0) / max(Float32(1e-5), sqrt(nx * nx + ny * ny + nz * nz))
        return (nx * inv, ny * inv, nz * inv)

    def _eval_prop_sdf(self, prop: _PcgSdfProp, wx: Float32, wy: Float32, wz: Float32) -> Float32:
        var dx = wx - prop.px
        var dy = wy - prop.py
        var dz = wz - prop.pz
        var cy = cos(-prop.yaw)
        var sy = sin(-prop.yaw)
        var lx = dx * cy - dz * sy
        var lz = dx * sy + dz * cy
        if prop.kind == 0:
            # Displaced stratified boulder SDF
            var ex = lx / max(Float32(0.2), prop.rx)
            var ey = dy / max(Float32(0.2), prop.ry)
            var ez = lz / max(Float32(0.2), prop.rz)
            var k0 = sqrt(ex * ex + ey * ey + ez * ez)
            var min_r = min(prop.rx, min(prop.ry, prop.rz))
            var base_d = (k0 - Float32(1.0)) * min_r
            var disp = (
                sin(lx * Float32(2.7) + Float32(prop.seed & 15))
                * cos(dy * Float32(3.1) + lz * Float32(2.3))
                * min_r
                * Float32(0.14)
            )
            return base_d + disp
        else:
            # Stone arch SDF: semi-torus span + two grounded pillars joined via smooth-min
            var span_r = max(Float32(1.0), prop.rx)
            var tube_r = max(Float32(0.25), prop.rz)
            var arch_cy = prop.ry * Float32(0.45)
            var ax = lx
            var ay = max(Float32(0.0), dy - arch_cy)
            var q_ring = sqrt(ax * ax + ay * ay) - span_r
            var d_arch = sqrt(q_ring * q_ring + lz * lz) - tube_r
            # Left and right pillars
            var px_l = abs(lx) - span_r
            var py_p = max(Float32(0.0), dy - arch_cy)
            var d_pillar = sqrt(px_l * px_l + lz * lz + py_p * py_p) - tube_r * Float32(1.12)
            return _pcg_smin(d_arch, d_pillar, tube_r * Float32(0.45))

    def eval_sdf(self, wx: Float32, wy: Float32, wz: Float32) -> Float32:
        """Evaluates combined terrain + SDF rock/arch signed distance field at `(wx, wy, wz)`."""
        var d = wy - self.sample_height(wx, wz)
        var n = Int(self.sdf_prop_count)
        for i in range(n):
            if self.sdf_props[i].active != 0:
                var dp = self._eval_prop_sdf(self.sdf_props[i], wx, wy, wz)
                d = _pcg_smin(d, dp, Float32(0.35))
        return d

    def eval_sdf_normal(self, wx: Float32, wy: Float32, wz: Float32) -> Tuple[Float32, Float32, Float32]:
        """Computes normalized central-difference gradient normal of the combined terrain+SDF field."""
        var eps = Float32(0.08)
        var gx = self.eval_sdf(wx + eps, wy, wz) - self.eval_sdf(wx - eps, wy, wz)
        var gy = self.eval_sdf(wx, wy + eps, wz) - self.eval_sdf(wx, wy - eps, wz)
        var gz = self.eval_sdf(wx, wy, wz + eps) - self.eval_sdf(wx, wy, wz - eps)
        var l2 = gx * gx + gy * gy + gz * gz
        if not isfinite(l2) or l2 <= Float32(1e-10):
            return (Float32(0.0), Float32(1.0), Float32(0.0))
        var inv = Float32(1.0) / sqrt(l2)
        return (gx * inv, gy * inv, gz * inv)

    def _push_vert(
        mut self,
        px: Float32, py: Float32, pz: Float32,
        nx: Float32, ny: Float32, nz: Float32,
        u: Float32, v: Float32,
        r: Float32, g: Float32, b: Float32, ao: Float32,
    ) -> Int:
        var idx = Int(self.vertex_count)
        if idx >= PCG_MAX_VERTS:
            return -1
        var base = idx * PCG_VERT_FLOATS
        self.vertices[base + 0] = px
        self.vertices[base + 1] = py
        self.vertices[base + 2] = pz
        self.vertices[base + 3] = nx
        self.vertices[base + 4] = ny
        self.vertices[base + 5] = nz
        self.vertices[base + 6] = u
        self.vertices[base + 7] = v
        self.vertices[base + 8] = r
        self.vertices[base + 9] = g
        self.vertices[base + 10] = b
        self.vertices[base + 11] = ao
        self.vertex_count += 1
        return idx

    def _push_tri(mut self, i0: Int, i1: Int, i2: Int):
        var cur = Int(self.index_count)
        if i0 < 0 or i1 < 0 or i2 < 0 or cur + 3 > PCG_MAX_INDICES:
            return
        self.indices[cur + 0] = UInt32(i0)
        self.indices[cur + 1] = UInt32(i1)
        self.indices[cur + 2] = UInt32(i2)
        self.index_count += 3

    def _push_instance(
        mut self,
        kind: Int32,
        flags: Int32,
        px: Float32, py: Float32, pz: Float32,
        yaw: Float32,
        sx: Float32, sy: Float32, sz: Float32,
    ):
        var idx = Int(self.instance_count)
        if idx >= PCG_MAX_INSTANCES:
            return
        var half_y = yaw * Float32(0.5)
        var qy = sin(half_y)
        var qw = cos(half_y)
        var base = idx * PCG_INST_FLOATS
        self.instances[base + 0] = Float32(kind)
        self.instances[base + 1] = Float32(flags)
        self.instances[base + 2] = px
        self.instances[base + 3] = py
        self.instances[base + 4] = pz
        self.instances[base + 5] = 0.0
        self.instances[base + 6] = qy
        self.instances[base + 7] = 0.0
        self.instances[base + 8] = qw
        self.instances[base + 9] = sx
        self.instances[base + 10] = sy
        self.instances[base + 11] = sz
        self.instance_count += 1

    def _build_splines(mut self, seed: UInt32):
        var half = self.params.world_size * Float32(0.5)
        var amp = self.params.river_meander * half * Float32(0.55)
        var st = seed ^ UInt32(0x51A7C0DE)

        # 6 control points along Z for river
        var rx = Array[Float32, 6](fill=0.0)
        for i in range(6):
            var r = (_pcg_rng_next(st) * Float32(2.0) - Float32(1.0)) * amp
            var s = sin(Float32(i) * Float32(1.25)) * amp * Float32(0.65)
            rx[i] = _pcg_clamp(r * Float32(0.55) + s * Float32(0.45), -half * Float32(0.75), half * Float32(0.75), 0.0)

        # 6 control points along X for road crossing valley
        var rz = Array[Float32, 6](fill=0.0)
        for i in range(6):
            var r = (_pcg_rng_next(st) * Float32(2.0) - Float32(1.0)) * half * Float32(0.32)
            rz[i] = _pcg_clamp(r + cos(Float32(i) * Float32(1.1)) * half * Float32(0.18), -half * Float32(0.7), half * Float32(0.7), 0.0)

        for i in range(PCG_SPLINE_SAMPLES):
            var t_norm = Float32(i) / Float32(PCG_SPLINE_SAMPLES - 1)
            var seg_f = t_norm * Float32(3.0)
            var seg = min(2, Int(floor(seg_f)))
            var lt = seg_f - Float32(seg)

            var r_x = _pcg_catmull_rom(rx[seg], rx[seg + 1], rx[seg + 2], rx[seg + 3], lt)
            var r_z = -half + t_norm * self.params.world_size
            var r_w = self.params.river_width * (Float32(0.85) + Float32(0.3) * sin(t_norm * _PCG_PI))
            var rb = i * PCG_SPLINE_FLOATS
            self.river_spline[rb + 0] = r_x
            self.river_spline[rb + 1] = self.params.water_level
            self.river_spline[rb + 2] = r_z
            self.river_spline[rb + 3] = r_w

            var rd_x = -half + t_norm * self.params.world_size
            var rd_z = _pcg_catmull_rom(rz[seg], rz[seg + 1], rz[seg + 2], rz[seg + 3], lt)
            self.road_spline[rb + 0] = rd_x
            self.road_spline[rb + 1] = self.params.water_level + Float32(1.0)
            self.road_spline[rb + 2] = rd_z
            self.road_spline[rb + 3] = self.params.road_width

    def _generate_base_heightfield(mut self, res: Int):
        var seed = self.params.seed
        var ws = self.params.world_size
        var half = ws * Float32(0.5)
        var hscale = self.params.height_scale
        var biome = self.params.biome_id

        for gz in range(res):
            var wz = -half + (Float32(gz) / Float32(res - 1)) * ws
            for gx in range(res):
                var wx = -half + (Float32(gx) / Float32(res - 1)) * ws
                var nx = wx / max(Float32(8.0), ws * Float32(0.35))
                var nz = wz / max(Float32(8.0), ws * Float32(0.35))
                var fbm = _pcg_fbm2(nx + Float32(3.7), nz - Float32(2.1), seed, 4)
                var ridge = _pcg_ridge_fbm2(nx * Float32(1.25) - Float32(1.3), nz * Float32(1.25) + Float32(4.2), seed ^ UInt32(0x9E3779B9), 3)

                # Island / basin radial envelope
                var rn = sqrt((wx / half) * (wx / half) + (wz / half) * (wz / half))
                var falloff = Float32(1.0) - _pcg_smoothstep(0.65, 1.18, rn) * Float32(0.55)

                var h: Float32
                if biome == PCG_BIOME_CANYON:
                    # Stratified mesas
                    var raw = (fbm * Float32(0.55) + ridge * Float32(0.45)) * falloff
                    var stepped = floor(raw * Float32(5.0)) / Float32(5.0)
                    h = (raw * Float32(0.45) + stepped * Float32(0.55)) * hscale
                elif biome == PCG_BIOME_MEADOW:
                    h = (fbm * Float32(0.82) + ridge * Float32(0.18)) * falloff * hscale * Float32(0.65)
                elif biome == PCG_BIOME_VOLCANIC:
                    var crater = max(Float32(0.0), Float32(1.0) - rn * Float32(1.25))
                    var caldera = _pcg_smoothstep(0.0, 0.25, rn) * Float32(0.55) + Float32(0.45)
                    h = (ridge * Float32(0.6) + crater * Float32(0.55)) * caldera * hscale
                else:
                    # Fjord: crisp ridges + coastal slope
                    h = (fbm * Float32(0.42) + ridge * Float32(0.58)) * falloff * hscale

                var idx = gz * res + gx
                self.heights[idx] = h
                self.wetness[idx] = Float32(1.0) if h <= self.params.water_level else Float32(0.0)
                self.road_mask[idx] = Float32(0.0)

    def _carve_river_and_road(mut self, res: Int):
        var ws = self.params.world_size
        var half = ws * Float32(0.5)
        var r_depth = self.params.river_depth
        var has_river = self.params.river_width > Float32(0.25) and r_depth > Float32(0.05)
        var has_road = self.params.road_width > Float32(0.25)

        for gz in range(res):
            var wz = -half + (Float32(gz) / Float32(res - 1)) * ws
            for gx in range(res):
                var wx = -half + (Float32(gx) / Float32(res - 1)) * ws
                var idx = gz * res + gx
                var h = self.heights[idx]

                if has_river:
                    var best_d2 = Float32(1e12)
                    var best_w = self.params.river_width
                    for si in range(PCG_SPLINE_SAMPLES):
                        var sb = si * PCG_SPLINE_FLOATS
                        var dx = wx - self.river_spline[sb + 0]
                        var dz = wz - self.river_spline[sb + 2]
                        var d2 = dx * dx + dz * dz
                        if d2 < best_d2:
                            best_d2 = d2
                            best_w = self.river_spline[sb + 3]
                    var dist = sqrt(best_d2)
                    if dist < best_w * Float32(1.6):
                        var t = Float32(1.0) - _pcg_smoothstep(best_w * Float32(0.35), best_w * Float32(1.55), dist)
                        var bed_target = self.params.water_level - r_depth * Float32(0.45)
                        h = h * (Float32(1.0) - t) + min(h - r_depth * t, bed_target) * t
                        self.wetness[idx] = max(self.wetness[idx], t)

                if has_road:
                    var best_d2 = Float32(1e12)
                    var best_w = self.params.road_width
                    for si in range(PCG_SPLINE_SAMPLES):
                        var sb = si * PCG_SPLINE_FLOATS
                        var dx = wx - self.road_spline[sb + 0]
                        var dz = wz - self.road_spline[sb + 2]
                        var d2 = dx * dx + dz * dz
                        if d2 < best_d2:
                            best_d2 = d2
                            best_w = self.road_spline[sb + 3]
                    var dist = sqrt(best_d2)
                    if dist < best_w * Float32(1.5):
                        var t = Float32(1.0) - _pcg_smoothstep(best_w * Float32(0.4), best_w * Float32(1.4), dist)
                        # Grade road slightly above water level (bridge/causeway over river)
                        var road_h = max(h, self.params.water_level + Float32(0.65))
                        h = h * (Float32(1.0) - t * Float32(0.75)) + road_h * (t * Float32(0.75))
                        self.road_mask[idx] = max(self.road_mask[idx], t)

                self.heights[idx] = h

        # Update spline sample Y heights from carved heightfield
        for si in range(PCG_SPLINE_SAMPLES):
            var sb = si * PCG_SPLINE_FLOATS
            self.river_spline[sb + 1] = self.sample_height(self.river_spline[sb + 0], self.river_spline[sb + 2])
            self.road_spline[sb + 1] = self.sample_height(self.road_spline[sb + 0], self.road_spline[sb + 2])

    def _erode_heightfield(mut self, res: Int):
        var iters = Int(self.params.erosion_iters)
        var strength = self.params.erosion_strength
        if iters <= 0 or strength <= Float32(1e-4):
            return
        var st = self.params.seed ^ UInt32(0xE8051042)
        var max_steps = 24
        var inertia = Float32(0.25)
        var deposit_rate = Float32(0.25) * strength
        var erode_rate = Float32(0.28) * strength
        var evap = Float32(0.04)

        for _ in range(iters):
            var px = Float32(1.0) + _pcg_rng_next(st) * Float32(res - 3)
            var pz = Float32(1.0) + _pcg_rng_next(st) * Float32(res - 3)
            var dir_x = Float32(0.0)
            var dir_z = Float32(0.0)
            var speed = Float32(1.0)
            var water = Float32(1.0)
            var sediment = Float32(0.0)

            for _step in range(max_steps):
                var gx = Int(floor(px))
                var gz = Int(floor(pz))
                if gx < 1 or gz < 1 or gx >= res - 2 or gz >= res - 2:
                    break
                var tx = px - Float32(gx)
                var tz = pz - Float32(gz)
                var i00 = gz * res + gx
                var i10 = i00 + 1
                var i01 = i00 + res
                var i11 = i01 + 1
                var h00 = self.heights[i00]
                var h10 = self.heights[i10]
                var h01 = self.heights[i01]
                var h11 = self.heights[i11]

                var grad_x = (h10 - h00) * (Float32(1.0) - tz) + (h11 - h01) * tz
                var grad_z = (h01 - h00) * (Float32(1.0) - tx) + (h11 - h10) * tx
                dir_x = dir_x * inertia - grad_x * (Float32(1.0) - inertia)
                dir_z = dir_z * inertia - grad_z * (Float32(1.0) - inertia)
                var dlen = sqrt(dir_x * dir_x + dir_z * dir_z)
                if dlen < Float32(1e-5):
                    break
                dir_x /= dlen
                dir_z /= dlen

                var nx = px + dir_x
                var nz = pz + dir_z
                var ngx = Int(floor(nx))
                var ngz = Int(floor(nz))
                if ngx < 1 or ngz < 1 or ngx >= res - 2 or ngz >= res - 2:
                    break

                var cur_h = (h00 * (Float32(1.0) - tx) + h10 * tx) * (Float32(1.0) - tz) + (h01 * (Float32(1.0) - tx) + h11 * tx) * tz
                var ntx = nx - Float32(ngx)
                var ntz = nz - Float32(ngz)
                var ni00 = ngz * res + ngx
                var new_h = (
                    (self.heights[ni00] * (Float32(1.0) - ntx) + self.heights[ni00 + 1] * ntx) * (Float32(1.0) - ntz)
                    + (self.heights[ni00 + res] * (Float32(1.0) - ntx) + self.heights[ni00 + res + 1] * ntx) * ntz
                )
                var dh = new_h - cur_h
                var cap = max(-dh * speed * water * Float32(3.5), Float32(0.01))

                if sediment > cap or dh > Float32(0.0):
                    var dep = min(dh, sediment) if dh > Float32(0.0) else (sediment - cap) * deposit_rate
                    dep = max(Float32(0.0), min(dep, Float32(0.35)))
                    sediment -= dep
                    self.heights[i00] += dep * (Float32(1.0) - tx) * (Float32(1.0) - tz)
                    self.heights[i10] += dep * tx * (Float32(1.0) - tz)
                    self.heights[i01] += dep * (Float32(1.0) - tx) * tz
                    self.heights[i11] += dep * tx * tz
                else:
                    var er = min((cap - sediment) * erode_rate, -dh * Float32(0.5))
                    er = max(Float32(0.0), min(er, Float32(0.35)))
                    sediment += er
                    self.heights[i00] -= er * (Float32(1.0) - tx) * (Float32(1.0) - tz)
                    self.heights[i10] -= er * tx * (Float32(1.0) - tz)
                    self.heights[i01] -= er * (Float32(1.0) - tx) * tz
                    self.heights[i11] -= er * tx * tz
                    self.wetness[i00] = min(Float32(1.0), self.wetness[i00] + er * Float32(0.4))

                speed = sqrt(max(Float32(0.05), speed * speed - dh * Float32(3.0)))
                water *= Float32(1.0) - evap
                px = nx
                pz = nz

        # 2 passes of thermal talus smoothing
        var cell_s = self.params.world_size / Float32(max(2, res - 1))
        var talus = cell_s * Float32(0.72)
        for _pass in range(2):
            for gz in range(1, res - 1):
                for gx in range(1, res - 1):
                    var idx = gz * res + gx
                    var h = self.heights[idx]
                    var avg = (
                        self.heights[idx - 1]
                        + self.heights[idx + 1]
                        + self.heights[idx - res]
                        + self.heights[idx + res]
                    ) * Float32(0.25)
                    var diff = h - avg
                    if abs(diff) > talus:
                        self.heights[idx] = h - diff * Float32(0.22) * min(Float32(1.0), strength)

    def _biome_color(self, h: Float32, ny: Float32, wet: Float32, road: Float32) -> Tuple[Float32, Float32, Float32]:
        var biome = self.params.biome_id
        var r: Float32
        var g: Float32
        var b: Float32
        if biome == PCG_BIOME_CANYON:
            r = 0.68; g = 0.36; b = 0.22
        elif biome == PCG_BIOME_MEADOW:
            r = 0.28; g = 0.56; b = 0.24
        elif biome == PCG_BIOME_VOLCANIC:
            r = 0.20; g = 0.19; b = 0.22
        else:
            # Fjord emerald moss & slate
            r = 0.22; g = 0.40; b = 0.26

        # Steep rock blend
        var cliff = _pcg_smoothstep(0.84, 0.56, ny)
        var cr = Float32(0.46) if biome != PCG_BIOME_VOLCANIC else Float32(0.14)
        var cg = Float32(0.44) if biome != PCG_BIOME_VOLCANIC else Float32(0.13)
        var cb = Float32(0.42) if biome != PCG_BIOME_VOLCANIC else Float32(0.15)
        r = r + (cr - r) * cliff
        g = g + (cg - g) * cliff
        b = b + (cb - b) * cliff

        # Snow peaks or volcanic ember rim
        if h > self.params.height_scale * Float32(0.62) and biome != PCG_BIOME_CANYON:
            var snow = _pcg_smoothstep(self.params.height_scale * Float32(0.62), self.params.height_scale * Float32(0.85), h)
            if biome == PCG_BIOME_VOLCANIC:
                r = r + (Float32(0.75) - r) * snow * Float32(0.5)
                g = g + (Float32(0.28) - g) * snow * Float32(0.5)
                b = b + (Float32(0.12) - b) * snow * Float32(0.5)
            else:
                r = r + (Float32(0.90) - r) * snow
                g = g + (Float32(0.93) - g) * snow
                b = b + (Float32(0.96) - b) * snow

        # Wet riverbed sand / gravel
        if wet > Float32(0.05):
            var w = min(Float32(1.0), wet)
            r = r * (Float32(1.0) - w * Float32(0.55)) + Float32(0.16) * w * Float32(0.55)
            g = g * (Float32(1.0) - w * Float32(0.55)) + Float32(0.24) * w * Float32(0.55)
            b = b * (Float32(1.0) - w * Float32(0.55)) + Float32(0.28) * w * Float32(0.55)

        # Packed gravel road tint
        if road > Float32(0.05):
            var rd = min(Float32(1.0), road)
            r = r + (Float32(0.54) - r) * rd * Float32(0.75)
            g = g + (Float32(0.49) - g) * rd * Float32(0.75)
            b = b + (Float32(0.41) - b) * rd * Float32(0.75)

        return (r, g, b)

    def _build_terrain_mesh(mut self, res: Int):
        var ws = self.params.world_size
        var half = ws * Float32(0.5)
        var step = ws / Float32(max(1, res - 1))

        for gz in range(res):
            var v = Float32(gz) / Float32(res - 1)
            var wz = -half + v * ws
            for gx in range(res):
                var u = Float32(gx) / Float32(res - 1)
                var wx = -half + u * ws
                var idx = gz * res + gx
                var h = self.heights[idx]
                var hl = self.heights[self._cell_idx(gx - 1, gz, res)]
                var hr = self.heights[self._cell_idx(gx + 1, gz, res)]
                var hd = self.heights[self._cell_idx(gx, gz - 1, res)]
                var hu = self.heights[self._cell_idx(gx, gz + 1, res)]
                var nx = hl - hr
                var ny = Float32(2.0) * step
                var nz = hd - hu
                var inv = Float32(1.0) / max(Float32(1e-5), sqrt(nx * nx + ny * ny + nz * nz))
                nx *= inv; ny *= inv; nz *= inv
                var col = self._biome_color(h, ny, self.wetness[idx], self.road_mask[idx])
                var ao = _pcg_clamp(Float32(0.55) + ny * Float32(0.45) - self.wetness[idx] * Float32(0.15), 0.25, 1.0, 0.85)
                _ = self._push_vert(wx, h, wz, nx, ny, nz, u, v, col[0], col[1], col[2], ao)

        for gz in range(res - 1):
            for gx in range(res - 1):
                var i00 = gz * res + gx
                var i10 = i00 + 1
                var i01 = i00 + res
                var i11 = i01 + 1
                self._push_tri(i00, i01, i10)
                self._push_tri(i10, i01, i11)

        self.terrain_vert_count = self.vertex_count
        self.terrain_index_count = self.index_count

    def _emit_sdf_rock_mesh(mut self, prop: _PcgSdfProp):
        """Extracts a displaced SDF boulder mesh (UV-sphere projected onto analytic `_eval_prop_sdf`)."""
        var rings = 5
        var segs = 8
        var base_v = Int(self.vertex_count)
        var cy = cos(prop.yaw)
        var sy = sin(prop.yaw)
        var cr = Float32(0.46) if self.params.biome_id != PCG_BIOME_VOLCANIC else Float32(0.18)
        var cg = Float32(0.43) if self.params.biome_id != PCG_BIOME_VOLCANIC else Float32(0.17)
        var cb = Float32(0.40) if self.params.biome_id != PCG_BIOME_VOLCANIC else Float32(0.20)
        if self.params.biome_id == PCG_BIOME_CANYON:
            cr = 0.64; cg = 0.34; cb = 0.22

        for r_i in range(rings + 1):
            var phi = (Float32(r_i) / Float32(rings)) * _PCG_PI
            var sp = sin(phi)
            var cp = cos(phi)
            for s_i in range(segs):
                var theta = (Float32(s_i) / Float32(segs)) * _PCG_TAU
                var dx = sp * cos(theta)
                var dy = cp
                var dz = sp * sin(theta)
                # Displace along ray using deterministic strata noise matching `_eval_prop_sdf`
                var wobble = Float32(1.0) + Float32(0.16) * sin(dx * Float32(4.2) + Float32(prop.seed & 15)) * cos(dy * Float32(3.7) + dz * Float32(3.1))
                var lx = dx * prop.rx * wobble
                var ly = dy * prop.ry * wobble
                var lz = dz * prop.rz * wobble
                var wx = prop.px + (lx * cy - lz * sy)
                var wy = prop.py + ly
                var wz = prop.pz + (lx * sy + lz * cy)
                var nwx = dx * cy - dz * sy
                var nwz = dx * sy + dz * cy
                var ao = _pcg_clamp(Float32(0.5) + dy * Float32(0.45), 0.2, 1.0, 0.7)
                _ = self._push_vert(
                    wx, wy, wz, nwx, dy, nwz,
                    Float32(s_i) / Float32(segs), Float32(r_i) / Float32(rings),
                    cr, cg, cb, ao,
                )

        for r_i in range(rings):
            for s_i in range(segs):
                var sn = (s_i + 1) % segs
                var a = base_v + r_i * segs + s_i
                var b = base_v + r_i * segs + sn
                var c = base_v + (r_i + 1) * segs + s_i
                var d = base_v + (r_i + 1) * segs + sn
                self._push_tri(a, c, b)
                self._push_tri(b, c, d)

    def _emit_sdf_arch_mesh(mut self, prop: _PcgSdfProp):
        """Extracts a stone arch tube mesh along a semicircular SDF arch span."""
        var span_steps = 10
        var tube_segs = 6
        var base_v = Int(self.vertex_count)
        var cy = cos(prop.yaw)
        var sy = sin(prop.yaw)
        var span_r = max(Float32(1.0), prop.rx)
        var tube_r = max(Float32(0.25), prop.rz)
        var lift_y = prop.ry * Float32(0.45)

        for si in range(span_steps + 1):
            var u = Float32(si) / Float32(span_steps)
            var ang = u * _PCG_PI
            var ca = cos(ang)
            var sa = sin(ang)
            var cx = ca * span_r
            var cy_local = lift_y + sa * span_r
            # Radial outward vector in arch plane: (ca, sa, 0); binormal: (0, 0, 1)
            var thick = tube_r * (Float32(1.18) - Float32(0.28) * sa)
            for ti in range(tube_segs):
                var tang = (Float32(ti) / Float32(tube_segs)) * _PCG_TAU
                var ct = cos(tang)
                var st_t = sin(tang)
                var nx_l = ca * ct
                var ny_l = sa * ct
                var nz_l = st_t
                var lx = cx + nx_l * thick
                var ly = cy_local + ny_l * thick
                var lz = nz_l * thick
                var wx = prop.px + (lx * cy - lz * sy)
                var wy = prop.py + ly
                var wz = prop.pz + (lx * sy + lz * cy)
                var nwx = nx_l * cy - nz_l * sy
                var nwz = nx_l * sy + nz_l * cy
                _ = self._push_vert(
                    wx, wy, wz, nwx, ny_l, nwz,
                    u, Float32(ti) / Float32(tube_segs),
                    Float32(0.56), Float32(0.52), Float32(0.47),
                    _pcg_clamp(Float32(0.55) + ny_l * Float32(0.35), 0.3, 1.0, 0.75),
                )

        for si in range(span_steps):
            for ti in range(tube_segs):
                var tn = (ti + 1) % tube_segs
                var a = base_v + si * tube_segs + ti
                var b = base_v + si * tube_segs + tn
                var c = base_v + (si + 1) * tube_segs + ti
                var d = base_v + (si + 1) * tube_segs + tn
                self._push_tri(a, c, b)
                self._push_tri(b, c, d)

    def _build_sdf_props(mut self):
        var st = self.params.seed ^ UInt32(0x5DF0A8C1)
        var half = self.params.world_size * Float32(0.42)
        self.sdf_prop_count = 0

        # 1. Place SDF stone arches straddling the road/ridge
        var n_arches = max(0, min(8, Int(self.params.arch_count)))
        for a in range(n_arches):
            var sp_idx = min(PCG_SPLINE_SAMPLES - 1, max(4, (a + 1) * (PCG_SPLINE_SAMPLES // (n_arches + 1))))
            var sb = sp_idx * PCG_SPLINE_FLOATS
            var px = self.road_spline[sb + 0]
            var pz = self.road_spline[sb + 2]
            var py = self.sample_height(px, pz)
            var yaw = _pcg_rng_next(st) * _PCG_TAU
            var span_r = Float32(2.6) + _pcg_rng_next(st) * Float32(1.4)
            var tube_r = Float32(0.45) + _pcg_rng_next(st) * Float32(0.22)
            var prop = _PcgSdfProp(1, 1, px, py - Float32(0.3), pz, yaw, span_r, span_r, tube_r, st)
            var pidx = Int(self.sdf_prop_count)
            if pidx < PCG_MAX_SDF_PROPS:
                self.sdf_props[pidx] = prop
                self.sdf_prop_count += 1
                self._emit_sdf_arch_mesh(prop)
                self._push_instance(PCG_INST_SDF_ARCH, self.params.biome_id, px, py, pz, yaw, span_r, span_r, tube_r)

        # 2. Place SDF displaced boulders on dry terrain outside road
        var n_rocks = max(0, min(32, Int(self.params.rock_count)))
        var placed = 0
        var attempts = 0
        while placed < n_rocks and attempts < n_rocks * 4:
            attempts += 1
            var px = (_pcg_rng_next(st) * Float32(2.0) - Float32(1.0)) * half
            var pz = (_pcg_rng_next(st) * Float32(2.0) - Float32(1.0)) * half
            var py = self.sample_height(px, pz)
            if py < self.params.water_level + Float32(0.2):
                continue
            var rx = Float32(0.9) + _pcg_rng_next(st) * Float32(1.8)
            var ry = Float32(0.65) + _pcg_rng_next(st) * Float32(1.3)
            var rz = Float32(0.85) + _pcg_rng_next(st) * Float32(1.7)
            var yaw = _pcg_rng_next(st) * _PCG_TAU
            var prop = _PcgSdfProp(1, 0, px, py + ry * Float32(0.35), pz, yaw, rx, ry, rz, st)
            var pidx = Int(self.sdf_prop_count)
            if pidx < PCG_MAX_SDF_PROPS:
                self.sdf_props[pidx] = prop
                self.sdf_prop_count += 1
                self._emit_sdf_rock_mesh(prop)
                self._push_instance(PCG_INST_SDF_ROCK, self.params.biome_id, px, py, pz, yaw, rx, ry, rz)
                placed += 1

        self.prop_vert_count = self.vertex_count - self.terrain_vert_count
        self.prop_index_count = self.index_count - self.terrain_index_count

    def _scatter_biome_instances(mut self, res: Int):
        var density = self.params.scatter_density
        if density <= Float32(0.01):
            return
        var st = self.params.seed ^ UInt32(0xB10E5CA7)
        var target = min(PCG_MAX_INSTANCES - Int(self.instance_count), max(8, Int(density * Float32(360.0))))
        var half = self.params.world_size * Float32(0.46)
        var ws = self.params.world_size

        var spawned = 0
        var tries = 0
        while spawned < target and tries < target * 5 and Int(self.instance_count) < PCG_MAX_INSTANCES:
            tries += 1
            var wx = (_pcg_rng_next(st) * Float32(2.0) - Float32(1.0)) * half
            var wz = (_pcg_rng_next(st) * Float32(2.0) - Float32(1.0)) * half
            var gx = min(res - 1, max(0, Int(((wx + ws * Float32(0.5)) / ws) * Float32(res - 1))))
            var gz = min(res - 1, max(0, Int(((wz + ws * Float32(0.5)) / ws) * Float32(res - 1))))
            var cidx = gz * res + gx
            if self.wetness[cidx] > Float32(0.45) or self.road_mask[cidx] > Float32(0.35):
                continue
            var wy = self.sample_height(wx, wz)
            if wy < self.params.water_level + Float32(0.25):
                continue
            var nrm = self.sample_normal(wx, wz)
            if nrm[1] < Float32(0.68):
                continue

            var pick = _pcg_rng_next(st)
            var yaw = _pcg_rng_next(st) * _PCG_TAU
            var sc = Float32(0.75) + _pcg_rng_next(st) * Float32(0.85)
            var kind = PCG_INST_GRASS_CLUMP
            if pick < Float32(0.26):
                kind = PCG_INST_TREE
                sc = Float32(0.9) + _pcg_rng_next(st) * Float32(1.1)
            elif pick < Float32(0.52):
                kind = PCG_INST_SHRUB
            self._push_instance(kind, self.params.biome_id, wx, wy, wz, yaw, sc, sc * Float32(1.1), sc)
            spawned += 1

    def _compute_world_hash(mut self) -> UInt64:
        var h = UInt64(14695981039346656037)
        h = _pcg_fnv1a_u32(h, self.params.seed)
        h = _pcg_fnv1a_u32(h, UInt32(self.vertex_count))
        h = _pcg_fnv1a_u32(h, UInt32(self.index_count))
        h = _pcg_fnv1a_u32(h, UInt32(self.instance_count))
        var v_step = max(1, Int(self.vertex_count) // 256)
        var vi = 0
        while vi < Int(self.vertex_count):
            var b = vi * PCG_VERT_FLOATS
            h = _pcg_fnv1a_f32(h, self.vertices[b + 0])
            h = _pcg_fnv1a_f32(h, self.vertices[b + 1])
            h = _pcg_fnv1a_f32(h, self.vertices[b + 2])
            vi += v_step
        for ii in range(Int(self.instance_count)):
            var ib = ii * PCG_INST_FLOATS
            h = _pcg_fnv1a_f32(h, self.instances[ib + 0])
            h = _pcg_fnv1a_f32(h, self.instances[ib + 2])
            h = _pcg_fnv1a_f32(h, self.instances[ib + 3])
            h = _pcg_fnv1a_f32(h, self.instances[ib + 4])
        self.world_hash = h
        return h

    def cook(mut self) -> Int32:
        """Deterministically cooks heightfield, splines, erosion, SDF props, and biome scatter in-place."""
        var res = max(8, min(PCG_MAX_GRID, Int(self.params.grid_res)))
        self.grid_res = Int32(res)
        self.vertex_count = 0
        self.index_count = 0
        self.terrain_vert_count = 0
        self.terrain_index_count = 0
        self.prop_vert_count = 0
        self.prop_index_count = 0
        self.instance_count = 0
        self.sdf_prop_count = 0

        self._build_splines(self.params.seed)
        self._generate_base_heightfield(res)
        self._carve_river_and_road(res)
        self._erode_heightfield(res)
        self._build_terrain_mesh(res)
        self._build_sdf_props()
        self._scatter_biome_instances(res)
        _ = self._compute_world_hash()
        self.cook_count += 1
        return self.index_count // Int32(3)


# ==============================================================================
# C-ABI Freestanding WASM Exports (Zero Allocation, Linear Memory Only)
# ==============================================================================

@export("flint_pcg_world_size")
def flint_pcg_world_size() abi("C") -> Int32:
    """Returns byte size of `WasmPcgWorld` for WASM linear-memory placement."""
    return Int32(size_of[WasmPcgWorld]())


@export("flint_pcg_params_size")
def flint_pcg_params_size() abi("C") -> Int32:
    """Returns byte size of the compact `<256 B` `#remix=` `WasmPcgParams` struct (64 B)."""
    return Int32(size_of[WasmPcgParams]())


@export("flint_pcg_init")
def flint_pcg_init(world_ptr: Int, seed: UInt32) abi("C") -> Int32:
    """Initializes a `WasmPcgWorld` in-place at `world_ptr`."""
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmPcgWorld, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    w.reset(seed)
    return Int32(0)


@export("flint_pcg_params_ptr")
def flint_pcg_params_ptr(world_ptr: Int) abi("C") -> Int32:
    """Returns linear-memory byte pointer to `WasmPcgParams` inside `WasmPcgWorld`."""
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmPcgWorld, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(Int(Pointer(to=w.params)))


@export("flint_pcg_set_param")
def flint_pcg_set_param(world_ptr: Int, param_id: Int32, value: Float32) abi("C") -> Int32:
    """Updates one `#remix=` procedural generation parameter."""
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmPcgWorld, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(0) if w.set_param(param_id, value) else Int32(-2)


@export("flint_pcg_cook")
def flint_pcg_cook(world_ptr: Int) abi("C") -> Int32:
    """Cooks the full procedural world in WASM linear memory and returns triangle count."""
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmPcgWorld, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.cook()


@export("flint_pcg_vertex_ptr")
def flint_pcg_vertex_ptr(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmPcgWorld, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(Int(w.vertices.unsafe_ptr()))


@export("flint_pcg_vertex_count")
def flint_pcg_vertex_count(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmPcgWorld, ImmutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.vertex_count


@export("flint_pcg_index_ptr")
def flint_pcg_index_ptr(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmPcgWorld, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(Int(w.indices.unsafe_ptr()))


@export("flint_pcg_index_count")
def flint_pcg_index_count(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmPcgWorld, ImmutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.index_count


@export("flint_pcg_instance_ptr")
def flint_pcg_instance_ptr(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmPcgWorld, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(Int(w.instances.unsafe_ptr()))


@export("flint_pcg_instance_count")
def flint_pcg_instance_count(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmPcgWorld, ImmutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.instance_count


@export("flint_pcg_river_spline_ptr")
def flint_pcg_river_spline_ptr(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmPcgWorld, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(Int(w.river_spline.unsafe_ptr()))


@export("flint_pcg_road_spline_ptr")
def flint_pcg_road_spline_ptr(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmPcgWorld, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(Int(w.road_spline.unsafe_ptr()))


@export("flint_pcg_sample_height")
def flint_pcg_sample_height(world_ptr: Int, x: Float32, z: Float32) abi("C") -> Float32:
    if world_ptr == 0:
        return Float32(0.0)
    ref w = Pointer[WasmPcgWorld, ImmutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.sample_height(x, z)


@export("flint_pcg_eval_sdf")
def flint_pcg_eval_sdf(world_ptr: Int, x: Float32, y: Float32, z: Float32) abi("C") -> Float32:
    if world_ptr == 0:
        return Float32(0.0)
    ref w = Pointer[WasmPcgWorld, ImmutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.eval_sdf(x, y, z)


@export("flint_pcg_world_hash")
def flint_pcg_world_hash(world_ptr: Int) abi("C") -> UInt64:
    if world_ptr == 0:
        return UInt64(0)
    ref w = Pointer[WasmPcgWorld, ImmutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.world_hash
