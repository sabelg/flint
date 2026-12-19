"""Linear-memory layout and collision queries shared by physics and terrain generation."""
from std.builtin.globals import global_constant
from std.sys import align_of, size_of
from std.math import abs, cos, floor, isfinite, max, min, sin, sqrt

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

@always_inline
def _pcg_clamp(v: Float32, lo: Float32, hi: Float32, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return max(lo, min(hi, v))


@always_inline
def _pcg_smin(a: Float32, b: Float32, k: Float32) -> Float32:
    var h = max(k - abs(a - b), Float32(0.0)) / max(Float32(1e-4), k)
    return min(a, b) - h * h * k * Float32(0.25)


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


struct WasmPcgStorage(Copyable, Movable):
    """Cooked terrain, mesh and instance buffers shared with the physics runtime."""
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

# Versioned little-endian words retained in each linked module's data section.
# Field and type identities distinguish same-width fields, including nested records.
comptime _LayoutWords = 4 + 3 * 3 + 5 * (
    reflect[WasmPcgStorage].field_count() + reflect[WasmPcgParams].field_count()
    + reflect[_PcgSdfProp].field_count()
)


def _layout_name_hash(name: StaticString) -> UInt32:
    var h = UInt32(2166136261)
    for b in name.as_bytes():
        h = (h ^ UInt32(b)) * UInt32(16777619)
    return h


def _append_layout[T: AnyType](mut words: Array[UInt32, _LayoutWords], mut at: Int):
    comptime r = reflect[T]
    words[at] = UInt32(size_of[T]())
    words[at + 1] = UInt32(align_of[T]())
    words[at + 2] = UInt32(r.field_count())
    at += 3
    comptime for i in range(r.field_count()):
        comptime F = r.field_types()[i]
        words[at] = _layout_name_hash(r.field_names()[i])
        words[at + 1] = UInt32(r.field_offset[index=i]())
        words[at + 2] = UInt32(size_of[F]())
        words[at + 3] = UInt32(align_of[F]())
        words[at + 4] = _layout_name_hash(reflect[F].name())
        at += 5


def _compiled_layout() -> Array[UInt32, _LayoutWords]:
    var words = Array[UInt32, _LayoutWords](fill=0)
    words[0] = 0x544E4C46  # FLNT
    words[1] = 0x49424150  # PABI
    words[2] = 1
    words[3] = UInt32(_LayoutWords)
    var at = 4
    _append_layout[WasmPcgStorage](words, at)
    _append_layout[WasmPcgParams](words, at)
    _append_layout[_PcgSdfProp](words, at)
    return words^


def compiled_pcg_layout_ptr() -> Int:
    comptime words = _compiled_layout()
    ref data = global_constant[words]()
    return Int(data.unsafe_ptr())
