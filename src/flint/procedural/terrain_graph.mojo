"""Deterministic Terrain Erosion & Catmull-Rom Spline Road/River/Bridge Graph (`flint.procedural.terrain_graph`).

Pure-Mojo 1.2 non-destructive terrain synthesis, erosion, and spline carving:
  - `TerrainField`: multi-channel `(nx x nz)` terrain grid (`heights`, `sediment`,
    `flow_accumulation`, `wetness`, `road_mask`, `river_mask`, `exclusion_mask`,
    and 24-bit VisBuffer `splat_u24` weights).
  - Deterministic particle-based hydraulic erosion (`erode_hydraulic`) with strict
    mass conservation (eroded soil is deposited along slopes and settled before exit).
  - Deterministic thermal talus erosion (`erode_thermal`) with strict mass conservation
    and talus fan sediment accumulation.
  - `SplineNetworkGraph`: Catmull-Rom road/river splines that grade cut-and-fill roadbeds,
    carve incised rivers, auto-spawn arched bridges over river/ravine crossings via
    `sweep_profile_rmf_banked`, emit `BiomeExclusionZone.corridor_xz` masks, and export
    1:1 `HeightfieldCollider` + `NativeMesh`.
"""
from std.collections import List
from std.math import abs, ceil, exp, floor, isfinite, max, min, pow, sqrt
from flint.core.math import Vec2, Vec3
from flint.core.detmath import det_cos, det_sin
from flint.core.rng import DetRng
from flint.assets.model import NativeMesh
from flint.procedural.noise import fbm2d, ridged2d
from flint.procedural.loft_bevel import sweep_profile_rmf_banked
from flint.procedural.biome_scatter import BiomeExclusionZone
from flint.procedural.shapes import merge
from flint.procedural.geology import StrataColumn
from flint.procedural.fluvial_erosion import _priority_flood_receivers_rect
from flint.physics.shapes_v5 import HeightfieldCollider
from flint.render.shader_dsl import ShaderDsl, ShaderParamBlock
from flint.render.surface_shader import (
    SURFACE_SHADING_PBR_STANDARD,
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)

comptime SPLINE_KIND_ROAD: Int = 0
comptime SPLINE_KIND_RIVER: Int = 1

comptime PAGED_TILE_CORE_DEFAULT: Int = 128
comptime PAGED_TILE_HALO_DEFAULT: Int = 2
comptime CDLOD_MORPH_DELTA_SCALE_M: Float32 = Float32(16.0)


@always_inline
def _encode_cdlod_morph_delta_u8(delta_h: Float32, scale_m: Float32 = CDLOD_MORPH_DELTA_SCALE_M) -> UInt8:
    """Packs signed CDLOD vertex height delta `parent_h - h` into `[0, 255]` (`128 == 0.0`)."""
    var s = max(Float32(0.25), scale_m)
    var norm = Float32(0.5) + max(Float32(-0.5), min(Float32(0.5), delta_h / (Float32(2.0) * s)))
    return UInt8(max(0, min(255, Int(norm * Float32(255.0) + Float32(0.5)))))


@always_inline
def _splat_u24_to_rgb(sp: UInt32) -> Tuple[UInt8, UInt8, UInt8]:
    """Unpacks 24-bit biome splat weights `(rock, sediment, wet, grass)` into RGB vertex albedo."""
    var w_rock = Float32(sp & UInt32(0xFF)) * Float32(1.0 / 255.0)
    var w_sed = Float32((sp >> UInt32(8)) & UInt32(0xFF)) * Float32(1.0 / 255.0)
    var w_wet = Float32((sp >> UInt32(16)) & UInt32(0xFF)) * Float32(1.0 / 255.0)
    var w_grass = max(Float32(0.0), Float32(1.0) - min(Float32(1.0), w_rock + w_sed + w_wet))
    var al_r = w_grass * Float32(0.25) + w_rock * Float32(0.43) + w_sed * Float32(0.51) + w_wet * Float32(0.18)
    var al_g = w_grass * Float32(0.37) + w_rock * Float32(0.41) + w_sed * Float32(0.43) + w_wet * Float32(0.23)
    var al_b = w_grass * Float32(0.17) + w_rock * Float32(0.38) + w_sed * Float32(0.31) + w_wet * Float32(0.19)
    return (
        UInt8(max(0, min(255, Int(al_r * Float32(255.0) + Float32(0.5))))),
        UInt8(max(0, min(255, Int(al_g * Float32(255.0) + Float32(0.5))))),
        UInt8(max(0, min(255, Int(al_b * Float32(255.0) + Float32(0.5))))),
    )


def make_cdlod_morph_params(
    morph_factor: Float32 = Float32(0.0),
    tile_span_m: Float32 = Float32(128.0),
    grid_step_m: Float32 = Float32(1.0),
    morph_delta_scale_m: Float32 = CDLOD_MORPH_DELTA_SCALE_M,
) -> ShaderParamBlock:
    """Creates per-instance GPU CDLOD geomorphing `ShaderParamBlock` uniforms."""
    var params = ShaderParamBlock()
    _ = params.param_float("morph_factor", default=max(Float32(0.0), min(Float32(1.0), morph_factor)), min_val=Float32(0.0), max_val=Float32(1.0))
    _ = params.param_float("tile_span_m", default=max(Float32(1.0), tile_span_m), min_val=Float32(1.0), max_val=Float32(65536.0))
    _ = params.param_float("grid_step_m", default=max(Float32(0.05), grid_step_m), min_val=Float32(0.05), max_val=Float32(1024.0))
    _ = params.param_float("morph_delta_scale_m", default=max(Float32(0.25), morph_delta_scale_m), min_val=Float32(0.25), max_val=Float32(512.0))
    return params^


def _eval_cdlod_geomorph_wpo(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    """ShaderIR vertex-WPO CDLOD geomorphing over static per-LOD tile meshes using per-instance `instance_param_f32()`."""
    var morph_f = inp.instance_param_f32()
    var dh_scale = inp.param_f32(3)
    var decoded_dh = (inp.vertex_ao - dsl.f32(0.5)) * (dh_scale * dsl.f32(2.0))
    var dy = decoded_dh * morph_f
    var wpo = dsl.vec3(dsl.f32(0.0), dy, dsl.f32(0.0))
    return SurfaceShaderOutputs(
        base_color=inp.color,
        roughness=dsl.f32(0.86),
        metallic=dsl.f32(0.0),
        world_pos_offset=wpo,
    )


def build_cdlod_geomorph_surface_shader(
    morph_factor: Float32 = Float32(0.0),
    tile_span_m: Float32 = Float32(128.0),
    grid_step_m: Float32 = Float32(1.0),
    morph_delta_scale_m: Float32 = CDLOD_MORPH_DELTA_SCALE_M,
    shader_name: String = "cdlod_gpu_geomorph",
) -> SurfaceShader:
    """Builds a ShaderIR `SurfaceShader` performing GPU vertex-shader CDLOD geomorphing
    (`compile_ir`, `compile_spirv_wpo_vertex`, `compile_wpo_wgsl`, `compile_wpo_glsl_es300`)."""
    var shader = SurfaceShader(shader_name, _eval_cdlod_geomorph_wpo, SURFACE_SHADING_PBR_STANDARD)
    return shader.with_params(make_cdlod_morph_params(morph_factor, tile_span_m, grid_step_m, morph_delta_scale_m))

comptime _DEG_TO_RAD: Float32 = 0.01745329252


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
    """Strata-hardness-aware implicit stream-power fluvial erosion preserving incoming
    Phase 1 cross-tile `flow_accumulation` (`drainage_area`) across tile borders."""
    var n2 = nx * nz
    if nx < 3 or nz < 3 or len(heights) < n2:
        return Float64(0.0)
    if len(drainage_area) < n2:
        drainage_area = List[Float32](length=n2, fill=Float32(0.0))

    # Preserve Phase 1 cross-tile global watershed discharge seeded before per-tile erosion
    var phase1_flow = drainage_area.copy()
    var local_area = List[Float32](length=n2, fill=Float32(0.0))
    var cell_m = max(Float32(0.05), cell_size_m)
    var cell_area = cell_m * cell_m
    var has_hard = len(hardness) >= n2
    var total_eroded = Float64(0.0)

    for _ in range(max(1, iters)):
        var pf = _priority_flood_receivers_rect(heights, nx, nz)
        ref receiver = pf[0]
        ref topo = pf[1]

        for i in range(n2):
            local_area[i] = cell_area
        for ti in range(len(topo) - 1, -1, -1):
            var c = topo[ti]
            var rec = receiver[c]
            if rec != c:
                local_area[rec] += local_area[c]
        for i in range(n2):
            drainage_area[i] = max(phase1_flow[i], local_area[i])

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
                        d_mul = max(Float32(0.1), Float32(1.0) - hardness[i] * Float32(0.8))
                    nxt[i] = heights[i] + (avg - heights[i]) * min(Float32(0.5), diffusion * d_mul)
            heights = nxt^
    return total_eroded


@always_inline
def _clamp_f32(v: Float32, lo: Float32, hi: Float32, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return max(lo, min(hi, v))


@always_inline
def _smoothstep(edge0: Float32, edge1: Float32, x: Float32) -> Float32:
    var span = edge1 - edge0
    if abs(span) < Float32(1.0e-7):
        return Float32(1.0) if x >= edge1 else Float32(0.0)
    var t = max(Float32(0.0), min(Float32(1.0), (x - edge0) / span))
    return t * t * (Float32(3.0) - Float32(2.0) * t)


@always_inline
def _pack_u24(w0: Float32, w1: Float32, w2: Float32, w3: Float32) -> UInt32:
    """Packs normalized 4-layer splat weights into 24-bit `(w1, w2, w3)` matching `MeshletStore.append_splat_mesh`."""
    var a0 = max(Float32(0.0), w0)
    var a1 = max(Float32(0.0), w1)
    var a2 = max(Float32(0.0), w2)
    var a3 = max(Float32(0.0), w3)
    var s = a0 + a1 + a2 + a3
    if s <= Float32(1.0e-6):
        return UInt32(0)
    var inv = Float32(255.0) / s
    var b1 = UInt32(max(0, min(255, Int(a1 * inv + Float32(0.5)))))
    var b2 = UInt32(max(0, min(255, Int(a2 * inv + Float32(0.5)))))
    var b3 = UInt32(max(0, min(255, Int(a3 * inv + Float32(0.5)))))
    return b1 | (b2 << UInt32(8)) | (b3 << UInt32(16))


@fieldwise_init
struct HydraulicErosionConfig(Copyable, ImplicitlyCopyable, Movable):
    """Parameters for deterministic particle-based hydraulic erosion."""
    var num_droplets: Int
    var max_lifetime: Int
    var inertia: Float32
    var sediment_capacity_factor: Float32
    var min_sediment_capacity: Float32
    var erode_speed: Float32
    var deposit_speed: Float32
    var evaporate_speed: Float32
    var gravity: Float32
    var initial_water: Float32
    var initial_speed: Float32
    var seed: Int

    def __init__(out self):
        self.num_droplets = 4000
        self.max_lifetime = 48
        self.inertia = 0.08
        self.sediment_capacity_factor = 4.0
        self.min_sediment_capacity = 0.01
        self.erode_speed = 0.25
        self.deposit_speed = 0.28
        self.evaporate_speed = 0.025
        self.gravity = 4.0
        self.initial_water = 1.0
        self.initial_speed = 1.0
        self.seed = 202607


@fieldwise_init
struct ThermalErosionConfig(Copyable, ImplicitlyCopyable, Movable):
    """Parameters for mass-conserving talus-angle thermal erosion."""
    var iterations: Int
    var talus_angle_deg: Float32
    var transfer_rate: Float32

    def __init__(out self):
        self.iterations = 16
        self.talus_angle_deg = 36.0
        self.transfer_rate = 0.4


@fieldwise_init
struct ErosionStats(Copyable, ImplicitlyCopyable, Movable):
    """Diagnostic mass-balance statistics returned by hydraulic/thermal erosion."""
    var steps_executed: Int
    var total_eroded: Float64
    var total_deposited: Float64
    var mass_before: Float64
    var mass_after: Float64
    var mass_delta: Float64

    def __init__(out self):
        self.steps_executed = 0
        self.total_eroded = 0.0
        self.total_deposited = 0.0
        self.mass_before = 0.0
        self.mass_after = 0.0
        self.mass_delta = 0.0


struct TerrainField(Copyable, Movable):
    """Multi-channel procedural terrain heightfield supporting erosion, spline carving,
    4-layer VisBuffer splatting, and 1:1 `HeightfieldCollider` + `NativeMesh` export."""
    var nx: Int
    var nz: Int
    var origin: Vec3
    var cell_size: Float32
    var heights: List[Float32]
    var sediment: List[Float32]
    var flow_accumulation: List[Float32]
    var wetness: List[Float32]
    var road_mask: List[Float32]
    var river_mask: List[Float32]
    var exclusion_mask: List[Float32]
    var splat_u24: List[UInt32]

    def __init__(
        out self,
        nx: Int = 32,
        nz: Int = 32,
        cell_size: Float32 = 2.0,
        origin: Vec3 = Vec3(),
    ):
        var safe_nx = max(4, min(2048, nx))
        var safe_nz = max(4, min(2048, nz))
        var n = safe_nx * safe_nz
        self.nx = safe_nx
        self.nz = safe_nz
        self.origin = origin if (isfinite(origin.x) and isfinite(origin.y) and isfinite(origin.z)) else Vec3()
        self.cell_size = _clamp_f32(cell_size, 0.05, 1000.0, 2.0)
        self.heights = List[Float32](length=n, fill=Float32(0.0))
        self.sediment = List[Float32](length=n, fill=Float32(0.0))
        self.flow_accumulation = List[Float32](length=n, fill=Float32(0.0))
        self.wetness = List[Float32](length=n, fill=Float32(0.0))
        self.road_mask = List[Float32](length=n, fill=Float32(0.0))
        self.river_mask = List[Float32](length=n, fill=Float32(0.0))
        self.exclusion_mask = List[Float32](length=n, fill=Float32(0.0))
        self.splat_u24 = List[UInt32](length=n, fill=UInt32(0))

    @staticmethod
    def from_procedural_noise(
        nx: Int,
        nz: Int,
        cell_size: Float32 = 2.0,
        height_scale: Float32 = 16.0,
        frequency: Float32 = 0.025,
        ridge_weight: Float32 = 0.35,
        seed: Int = 1337,
        origin: Vec3 = Vec3(),
    ) -> Self:
        var tf = Self(nx, nz, cell_size, origin)
        var hs = _clamp_f32(height_scale, 0.0, 500.0, 16.0)
        var freq = _clamp_f32(frequency, 1.0e-4, 10.0, 0.025)
        var rw = _clamp_f32(ridge_weight, 0.0, 1.0, 0.35)
        var ox = Float32(seed % 1024) * Float32(1.73)
        var oz = Float32((seed // 17) % 1024) * Float32(2.19)
        for iz in range(tf.nz):
            var wz = tf.origin.z + Float32(iz) * tf.cell_size
            for ix in range(tf.nx):
                var wx = tf.origin.x + Float32(ix) * tf.cell_size
                var n_fbm = fbm2d(wx * freq + ox, wz * freq + oz, 4)
                var n_ridge = ridged2d(wx * freq * Float32(0.8) - oz, wz * freq * Float32(0.8) + ox, 3)
                var h = tf.origin.y + (n_fbm * (Float32(1.0) - rw) + n_ridge * rw) * hs
                tf.heights[iz * tf.nx + ix] = h if isfinite(h) else tf.origin.y
        tf.compute_splat_weights_u24()
        return tf^

    @always_inline
    def idx(self, ix: Int, iz: Int) -> Int:
        var cx = max(0, min(self.nx - 1, ix))
        var cz = max(0, min(self.nz - 1, iz))
        return cz * self.nx + cx

    @always_inline
    def world_x(self, ix: Int) -> Float32:
        return self.origin.x + Float32(ix) * self.cell_size

    @always_inline
    def world_z(self, iz: Int) -> Float32:
        return self.origin.z + Float32(iz) * self.cell_size

    def total_mass(self) -> Float64:
        """Exact Float64 sum of terrain heights for conservation invariants."""
        var acc = Float64(0.0)
        for i in range(len(self.heights)):
            acc += Float64(self.heights[i])
        return acc

    def sample_height_grid(self, gx: Float32, gz: Float32) -> Float32:
        """Bilinear height sample in continuous grid coordinates `[0..nx-1] x [0..nz-1]`."""
        var fx = _clamp_f32(gx, 0.0, Float32(self.nx - 1) - Float32(1.0e-4), 0.0)
        var fz = _clamp_f32(gz, 0.0, Float32(self.nz - 1) - Float32(1.0e-4), 0.0)
        var x0 = Int(floor(fx))
        var z0 = Int(floor(fz))
        var x1 = min(self.nx - 1, x0 + 1)
        var z1 = min(self.nz - 1, z0 + 1)
        var u = fx - Float32(x0)
        var v = fz - Float32(z0)
        var h00 = self.heights[z0 * self.nx + x0]
        var h10 = self.heights[z0 * self.nx + x1]
        var h01 = self.heights[z1 * self.nx + x0]
        var h11 = self.heights[z1 * self.nx + x1]
        var hx0 = h00 + (h10 - h00) * u
        var hx1 = h01 + (h11 - h01) * u
        return hx0 + (hx1 - hx0) * v

    def sample_height(self, wx: Float32, wz: Float32) -> Float32:
        """Bilinear height sample in world XZ coordinates."""
        var gx = (wx - self.origin.x) / self.cell_size
        var gz = (wz - self.origin.z) / self.cell_size
        return self.sample_height_grid(gx, gz)

    def sample_gradient_grid(self, gx: Float32, gz: Float32) -> Tuple[Float32, Float32, Float32]:
        """Returns `(height, dh_dx, dh_dz)` in grid space using bilinear partial derivatives."""
        var fx = _clamp_f32(gx, 0.0, Float32(self.nx - 1) - Float32(1.0e-4), 0.0)
        var fz = _clamp_f32(gz, 0.0, Float32(self.nz - 1) - Float32(1.0e-4), 0.0)
        var x0 = Int(floor(fx))
        var z0 = Int(floor(fz))
        var x1 = min(self.nx - 1, x0 + 1)
        var z1 = min(self.nz - 1, z0 + 1)
        var u = fx - Float32(x0)
        var v = fz - Float32(z0)
        var h00 = self.heights[z0 * self.nx + x0]
        var h10 = self.heights[z0 * self.nx + x1]
        var h01 = self.heights[z1 * self.nx + x0]
        var h11 = self.heights[z1 * self.nx + x1]
        var grad_x = (h10 - h00) * (Float32(1.0) - v) + (h11 - h01) * v
        var grad_z = (h01 - h00) * (Float32(1.0) - u) + (h11 - h10) * u
        var h = (h00 * (Float32(1.0) - u) + h10 * u) * (Float32(1.0) - v) + (h01 * (Float32(1.0) - u) + h11 * u) * v
        return (h, grad_x, grad_z)

    def sample_normal(self, wx: Float32, wz: Float32) -> Vec3:
        var gx = (wx - self.origin.x) / self.cell_size
        var gz = (wz - self.origin.z) / self.cell_size
        var g = self.sample_gradient_grid(gx, gz)
        var inv_cs = Float32(1.0) / self.cell_size
        return Vec3(-g[1] * inv_cs, Float32(1.0), -g[2] * inv_cs).normalized()

    def sample_slope(self, wx: Float32, wz: Float32) -> Float32:
        """Returns terrain slope magnitude `sqrt((dh/dx)^2 + (dh/dz)^2)` at world `(wx, wz)`."""
        var gx = (wx - self.origin.x) / self.cell_size
        var gz = (wz - self.origin.z) / self.cell_size
        var g = self.sample_gradient_grid(gx, gz)
        var inv_cs = Float32(1.0) / self.cell_size
        var sx = g[1] * inv_cs
        var sz = g[2] * inv_cs
        return sqrt(sx * sx + sz * sz)

    def sample_exclusion(self, wx: Float32, wz: Float32) -> Float32:
        """Bilinear sample of `exclusion_mask` (`>0` on carved roads/rivers) in world XZ coordinates."""
        if len(self.exclusion_mask) < self.nx * self.nz:
            return Float32(0.0)
        var gx = (wx - self.origin.x) / self.cell_size
        var gz = (wz - self.origin.z) / self.cell_size
        if gx < Float32(0.0) or gz < Float32(0.0) or gx > Float32(self.nx - 1) or gz > Float32(self.nz - 1):
            return Float32(0.0)
        var fx = _clamp_f32(gx, 0.0, Float32(self.nx - 1) - Float32(1.0e-4), 0.0)
        var fz = _clamp_f32(gz, 0.0, Float32(self.nz - 1) - Float32(1.0e-4), 0.0)
        var x0 = Int(floor(fx))
        var z0 = Int(floor(fz))
        var x1 = min(self.nx - 1, x0 + 1)
        var z1 = min(self.nz - 1, z0 + 1)
        var u = fx - Float32(x0)
        var v = fz - Float32(z0)
        var e00 = self.exclusion_mask[z0 * self.nx + x0]
        var e10 = self.exclusion_mask[z0 * self.nx + x1]
        var e01 = self.exclusion_mask[z1 * self.nx + x0]
        var e11 = self.exclusion_mask[z1 * self.nx + x1]
        var ex0 = e00 + (e10 - e00) * u
        var ex1 = e01 + (e11 - e01) * u
        return ex0 + (ex1 - ex0) * v

    def _deposit_bilinear(mut self, x0: Int, z0: Int, u: Float32, v: Float32, amount: Float32):
        var x1 = min(self.nx - 1, x0 + 1)
        var z1 = min(self.nz - 1, z0 + 1)
        var w00 = (Float32(1.0) - u) * (Float32(1.0) - v)
        var w10 = u * (Float32(1.0) - v)
        var w01 = (Float32(1.0) - u) * v
        var w11 = u * v
        var i00 = z0 * self.nx + x0
        var i10 = z0 * self.nx + x1
        var i01 = z1 * self.nx + x0
        var i11 = z1 * self.nx + x1
        self.heights[i00] += amount * w00
        self.heights[i10] += amount * w10
        self.heights[i01] += amount * w01
        self.heights[i11] += amount * w11
        if amount > Float32(0.0):
            self.sediment[i00] += amount * w00
            self.sediment[i10] += amount * w10
            self.sediment[i01] += amount * w01
            self.sediment[i11] += amount * w11

    def erode_hydraulic(mut self, cfg: HydraulicErosionConfig) -> ErosionStats:
        """Deterministic particle-based hydraulic erosion with strict mass conservation.

        Every unit of soil lifted into a droplet's carried sediment is returned to the
        heightfield along gentle slopes or settled before droplet termination/exit.
        """
        var stats = ErosionStats()
        stats.mass_before = self.total_mass()
        if self.nx < 4 or self.nz < 4 or cfg.num_droplets <= 0:
            stats.mass_after = stats.mass_before
            return stats

        var rng = DetRng(UInt64(cfg.seed if cfg.seed != 0 else 1))
        var inertia = _clamp_f32(cfg.inertia, 0.0, 0.98, 0.08)
        var cap_fac = _clamp_f32(cfg.sediment_capacity_factor, 0.1, 32.0, 4.0)
        var min_cap = _clamp_f32(cfg.min_sediment_capacity, 1.0e-4, 1.0, 0.01)
        var erode_spd = _clamp_f32(cfg.erode_speed, 0.01, 1.0, 0.25)
        var dep_spd = _clamp_f32(cfg.deposit_speed, 0.01, 1.0, 0.28)
        var evap_spd = _clamp_f32(cfg.evaporate_speed, 0.001, 0.5, 0.025)
        var grav = _clamp_f32(cfg.gravity, 0.1, 40.0, 4.0)
        var max_life = max(1, min(256, cfg.max_lifetime))
        var max_x = Float32(self.nx - 2)
        var max_z = Float32(self.nz - 2)

        for _ in range(cfg.num_droplets):
            var px = Float32(1.0) + rng.next_f32() * max(Float32(0.01), max_x - Float32(1.0))
            var pz = Float32(1.0) + rng.next_f32() * max(Float32(0.01), max_z - Float32(1.0))
            var dir_x = Float32(0.0)
            var dir_z = Float32(0.0)
            var speed = max(Float32(0.1), _clamp_f32(cfg.initial_speed, 0.1, 20.0, 1.0))
            var water = max(Float32(0.1), _clamp_f32(cfg.initial_water, 0.1, 20.0, 1.0))
            var carried = Float32(0.0)

            var last_x0 = Int(floor(px))
            var last_z0 = Int(floor(pz))
            var last_u = px - Float32(last_x0)
            var last_v = pz - Float32(last_z0)

            for _ in range(max_life):
                var x0 = max(0, min(self.nx - 2, Int(floor(px))))
                var z0 = max(0, min(self.nz - 2, Int(floor(pz))))
                var u = max(Float32(0.0), min(Float32(1.0), px - Float32(x0)))
                var v = max(Float32(0.0), min(Float32(1.0), pz - Float32(z0)))
                last_x0 = x0
                last_z0 = z0
                last_u = u
                last_v = v

                var hg = self.sample_gradient_grid(px, pz)
                var h_old = hg[0]
                var gx = hg[1]
                var gz = hg[2]

                dir_x = dir_x * inertia - gx * (Float32(1.0) - inertia)
                dir_z = dir_z * inertia - gz * (Float32(1.0) - inertia)
                var dlen = sqrt(dir_x * dir_x + dir_z * dir_z)
                if dlen < Float32(1.0e-5):
                    var ang = rng.next_f32() * Float32(6.2831853)
                    dir_x = det_cos(ang)
                    dir_z = det_sin(ang)
                else:
                    dir_x /= dlen
                    dir_z /= dlen

                var nx_p = px + dir_x
                var nz_p = pz + dir_z
                if nx_p < Float32(1.0) or nx_p >= max_x or nz_p < Float32(1.0) or nz_p >= max_z:
                    break

                var h_new = self.sample_height_grid(nx_p, nz_p)
                var delta_h = h_new - h_old
                var capacity = max(-delta_h * speed * water * cap_fac, min_cap)

                if carried > capacity or delta_h > Float32(0.0):
                    var dep = (
                        min(delta_h, carried)
                        if delta_h > Float32(0.0)
                        else (carried - capacity) * dep_spd
                    )
                    dep = max(Float32(0.0), min(carried, dep))
                    carried -= dep
                    self._deposit_bilinear(x0, z0, u, v, dep)
                    stats.total_deposited += Float64(dep)
                else:
                    var er = min((capacity - carried) * erode_spd, max(Float32(0.0), -delta_h))
                    er = max(Float32(0.0), er)
                    carried += er
                    self._deposit_bilinear(x0, z0, u, v, -er)
                    stats.total_eroded += Float64(er)

                var cell_i = z0 * self.nx + x0
                self.flow_accumulation[cell_i] += water * Float32(0.05)
                self.wetness[cell_i] = min(Float32(1.0), self.wetness[cell_i] + water * Float32(0.015))

                var v2 = max(Float32(0.01), speed * speed + max(Float32(-0.5), -delta_h) * grav)
                speed = min(Float32(16.0), sqrt(v2))
                water *= (Float32(1.0) - evap_spd)
                px = nx_p
                pz = nz_p
                stats.steps_executed += 1
                if water < Float32(0.01):
                    break

            # Settle remaining suspended sediment at final interior cell so mass is strictly conserved
            if carried > Float32(0.0):
                self._deposit_bilinear(last_x0, last_z0, last_u, last_v, carried)
                stats.total_deposited += Float64(carried)

        self.compute_splat_weights_u24()
        stats.mass_after = self.total_mass()
        stats.mass_delta = stats.mass_after - stats.mass_before
        return stats

    def erode_thermal(mut self, cfg: ThermalErosionConfig) -> ErosionStats:
        """Mass-conserving 8-neighbor talus slope relaxation."""
        var stats = ErosionStats()
        stats.mass_before = self.total_mass()
        if self.nx < 3 or self.nz < 3 or cfg.iterations <= 0:
            stats.mass_after = stats.mass_before
            return stats

        var angle_rad = _clamp_f32(cfg.talus_angle_deg, 5.0, 80.0, 36.0) * _DEG_TO_RAD
        var tan_ang = det_sin(angle_rad) / max(Float32(1.0e-4), det_cos(angle_rad))
        var talus_h = self.cell_size * max(Float32(0.05), tan_ang)
        var rate = _clamp_f32(cfg.transfer_rate, 0.01, 0.5, 0.4)
        var n = self.nx * self.nz
        var delta = List[Float32](length=n, fill=Float32(0.0))

        var dx_off = Array[Int, 8](fill=0)
        dx_off[0] = 1; dx_off[1] = -1; dx_off[2] = 0; dx_off[3] = 0
        dx_off[4] = 1; dx_off[5] = -1; dx_off[6] = 1; dx_off[7] = -1
        var dz_off = Array[Int, 8](fill=0)
        dz_off[0] = 0; dz_off[1] = 0; dz_off[2] = 1; dz_off[3] = -1
        dz_off[4] = 1; dz_off[5] = 1; dz_off[6] = -1; dz_off[7] = -1
        var dist_mul = Array[Float32, 8](fill=Float32(1.0))
        dist_mul[4] = Float32(1.4142135); dist_mul[5] = Float32(1.4142135)
        dist_mul[6] = Float32(1.4142135); dist_mul[7] = Float32(1.4142135)

        for _ in range(cfg.iterations):
            for i in range(n):
                delta[i] = Float32(0.0)
            for iz in range(1, self.nz - 1):
                for ix in range(1, self.nx - 1):
                    var ci = iz * self.nx + ix
                    var hc = self.heights[ci]
                    var max_excess = Float32(0.0)
                    var sum_excess = Float32(0.0)
                    var excesses = Array[Float32, 8](fill=Float32(0.0))
                    for k in range(8):
                        var ni = (iz + dz_off[k]) * self.nx + (ix + dx_off[k])
                        var diff = hc - self.heights[ni]
                        var thresh = talus_h * dist_mul[k]
                        if diff > thresh:
                            var ex = diff - thresh
                            excesses[k] = ex
                            sum_excess += ex
                            if ex > max_excess:
                                max_excess = ex
                    if sum_excess > Float32(1.0e-6):
                        var move_total = rate * Float32(0.5) * max_excess
                        delta[ci] -= move_total
                        stats.total_eroded += Float64(move_total)
                        var inv_sum = move_total / sum_excess
                        for k in range(8):
                            if excesses[k] > Float32(0.0):
                                var ni = (iz + dz_off[k]) * self.nx + (ix + dx_off[k])
                                var share = excesses[k] * inv_sum
                                delta[ni] += share
                                self.sediment[ni] += share
                                stats.total_deposited += Float64(share)
            for i in range(n):
                self.heights[i] += delta[i]
            stats.steps_executed += 1

        self.compute_splat_weights_u24()
        stats.mass_after = self.total_mass()
        stats.mass_delta = stats.mass_after - stats.mass_before
        return stats

    def compute_splat_weights_u24(mut self):
        """Derives 4-layer VisBuffer splat weights: (0: grass, 1: cliff rock, 2: alluvial sediment/road, 3: wet bank)."""
        var inv_2cs = Float32(0.5) / self.cell_size
        for iz in range(self.nz):
            var zm = max(0, iz - 1)
            var zp = min(self.nz - 1, iz + 1)
            for ix in range(self.nx):
                var xm = max(0, ix - 1)
                var xp = min(self.nx - 1, ix + 1)
                var i = iz * self.nx + ix
                var dhdx = (self.heights[iz * self.nx + xp] - self.heights[iz * self.nx + xm]) * inv_2cs
                var dhdz = (self.heights[zp * self.nx + ix] - self.heights[zm * self.nx + ix]) * inv_2cs
                var slope = sqrt(dhdx * dhdx + dhdz * dhdz)
                var w_rock = _smoothstep(Float32(0.35), Float32(0.95), slope)
                var w_sed = min(Float32(1.0), self.sediment[i] * Float32(2.5) + self.road_mask[i])
                var w_wet = min(Float32(1.0), self.wetness[i] + self.river_mask[i])
                var w_grass = max(Float32(0.05), Float32(1.0) - max(w_rock, max(w_sed, w_wet)))
                self.splat_u24[i] = _pack_u24(w_grass, w_rock, w_sed, w_wet)

    def to_heightfield_collider(self, material_id: UInt16 = 0) -> HeightfieldCollider:
        """Builds a 1:1 quantized `HeightfieldCollider` matching this terrain grid."""
        return HeightfieldCollider.build(
            self.heights, self.nx, self.nz, self.origin, self.cell_size, material_id
        )

    def to_native_mesh(self) -> NativeMesh:
        """Exports a triangle-diagonal-matched `NativeMesh` with normals, UVs, and splat preview colors."""
        var m = NativeMesh()
        var n = self.nx * self.nz
        m.positions.reserve(n * 3)
        m.normals.reserve(n * 3)
        m.texcoords.reserve(n * 2)
        m.colors.reserve(n * 4)
        m.ao.reserve(n)

        var inv_nx = Float32(1.0) / Float32(max(1, self.nx - 1))
        var inv_nz = Float32(1.0) / Float32(max(1, self.nz - 1))
        var inv_2cs = Float32(0.5) / self.cell_size
        for iz in range(self.nz):
            var wz = self.world_z(iz)
            var zm = max(0, iz - 1)
            var zp = min(self.nz - 1, iz + 1)
            for ix in range(self.nx):
                var wx = self.world_x(ix)
                var xm = max(0, ix - 1)
                var xp = min(self.nx - 1, ix + 1)
                var i = iz * self.nx + ix
                var dhdx = (self.heights[iz * self.nx + xp] - self.heights[iz * self.nx + xm]) * inv_2cs
                var dhdz = (self.heights[zp * self.nx + ix] - self.heights[zm * self.nx + ix]) * inv_2cs
                var nrm = Vec3(-dhdx, Float32(1.0), -dhdz).normalized()
                m.positions.append(wx)
                m.positions.append(self.heights[i])
                m.positions.append(wz)
                m.normals.append(nrm.x)
                m.normals.append(nrm.y)
                m.normals.append(nrm.z)
                m.texcoords.append(Float32(ix) * inv_nx)
                m.texcoords.append(Float32(iz) * inv_nz)
                var sp = self.splat_u24[i]
                var w_rock = Float32(sp & UInt32(0xFF)) * Float32(1.0 / 255.0)
                var w_sed = Float32((sp >> UInt32(8)) & UInt32(0xFF)) * Float32(1.0 / 255.0)
                var w_wet = Float32((sp >> UInt32(16)) & UInt32(0xFF)) * Float32(1.0 / 255.0)
                var w_grass = max(Float32(0.0), Float32(1.0) - min(Float32(1.0), w_rock + w_sed + w_wet))
                # Natural biome albedo & slope/wetness AO (never neon-RGB debug splats!)
                var slope_val = sqrt(dhdx * dhdx + dhdz * dhdz)
                var ao_f = max(Float32(0.55), Float32(1.0) - self.wetness[i] * Float32(0.24) - min(Float32(0.22), slope_val * Float32(0.14)))
                var al_r = (
                    w_grass * Float32(0.25)
                    + w_rock * Float32(0.43)
                    + w_sed * Float32(0.51)
                    + w_wet * Float32(0.18)
                ) * ao_f
                var al_g = (
                    w_grass * Float32(0.37)
                    + w_rock * Float32(0.41)
                    + w_sed * Float32(0.43)
                    + w_wet * Float32(0.23)
                ) * ao_f
                var al_b = (
                    w_grass * Float32(0.17)
                    + w_rock * Float32(0.38)
                    + w_sed * Float32(0.31)
                    + w_wet * Float32(0.19)
                ) * ao_f
                m.colors.append(UInt8(max(0, min(255, Int(al_r * Float32(255.0) + Float32(0.5))))))
                m.colors.append(UInt8(max(0, min(255, Int(al_g * Float32(255.0) + Float32(0.5))))))
                m.colors.append(UInt8(max(0, min(255, Int(al_b * Float32(255.0) + Float32(0.5))))))
                m.colors.append(UInt8(255))
                m.ao.append(UInt8(max(135, min(255, Int(ao_f * Float32(255.0) + Float32(0.5))))))

        var n_cells = (self.nx - 1) * (self.nz - 1)
        m.indices.reserve(n_cells * 6)
        for iz in range(self.nz - 1):
            for ix in range(self.nx - 1):
                var i00 = iz * self.nx + ix
                var i10 = iz * self.nx + (ix + 1)
                var i01 = (iz + 1) * self.nx + ix
                var i11 = (iz + 1) * self.nx + (ix + 1)
                m.indices.append(i00)
                m.indices.append(i01)
                m.indices.append(i10)
                m.indices.append(i10)
                m.indices.append(i01)
                m.indices.append(i11)

        m.ensure_bounds()
        return m^


# ---------------------------------------------------------------------------
# Catmull-Rom Spline Road / River / Bridge Carver
# ---------------------------------------------------------------------------


def eval_catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t_in: Float32) -> Vec3:
    """Evaluates uniform Catmull-Rom spline segment between `p1` and `p2` at `t in [0, 1]`."""
    var t = _clamp_f32(t_in, 0.0, 1.0, 0.0)
    var t2 = t * t
    var t3 = t2 * t
    var c0 = p1 * Float32(2.0)
    var c1 = p2 - p0
    var c2 = p0 * Float32(2.0) - p1 * Float32(5.0) + p2 * Float32(4.0) - p3
    var c3 = p1 * Float32(3.0) - p0 - p2 * Float32(3.0) + p3
    return (c0 + c1 * t + c2 * t2 + c3 * t3) * Float32(0.5)


def sample_catmull_rom_polyline(control_points: List[Vec3], steps_per_segment: Int = 8) -> List[Vec3]:
    """Samples a smooth Catmull-Rom polyline through `control_points`."""
    var out = List[Vec3]()
    var n = len(control_points)
    if n < 2:
        for i in range(n):
            out.append(control_points[i])
        return out^
    var steps = max(2, min(64, steps_per_segment))
    for seg in range(n - 1):
        var p0 = control_points[max(0, seg - 1)]
        var p1 = control_points[seg]
        var p2 = control_points[seg + 1]
        var p3 = control_points[min(n - 1, seg + 2)]
        var count = steps + (1 if seg == n - 2 else 0)
        for s in range(count):
            var t = Float32(s) / Float32(steps)
            out.append(eval_catmull_rom(p0, p1, p2, p3, t))
    return out^


@fieldwise_init
struct TerrainSpline(Copyable, Movable):
    """Parametric Catmull-Rom road or river spline specification."""
    var id: Int
    var kind: Int
    var control_points: List[Vec3]
    var half_width: Float32
    var shoulder_width: Float32
    var carve_depth: Float32
    var bank_angle_rad: Float32
    var bridge_clearance: Float32
    var subdivisions: Int

    @staticmethod
    def road(
        id: Int,
        var control_points: List[Vec3],
        half_width: Float32 = 2.5,
        shoulder_width: Float32 = 2.0,
        bridge_clearance: Float32 = 1.4,
    ) -> Self:
        return Self(
            id=id,
            kind=SPLINE_KIND_ROAD,
            control_points=control_points^,
            half_width=max(Float32(0.5), half_width),
            shoulder_width=max(Float32(0.5), shoulder_width),
            carve_depth=Float32(0.0),
            bank_angle_rad=Float32(0.0),
            bridge_clearance=max(Float32(0.3), bridge_clearance),
            subdivisions=10,
        )

    @staticmethod
    def river(
        id: Int,
        var control_points: List[Vec3],
        half_width: Float32 = 3.0,
        shoulder_width: Float32 = 2.5,
        carve_depth: Float32 = 2.2,
    ) -> Self:
        return Self(
            id=id,
            kind=SPLINE_KIND_RIVER,
            control_points=control_points^,
            half_width=max(Float32(0.5), half_width),
            shoulder_width=max(Float32(0.5), shoulder_width),
            carve_depth=max(Float32(0.2), carve_depth),
            bank_angle_rad=Float32(0.0),
            bridge_clearance=Float32(0.0),
            subdivisions=10,
        )


struct SplineCarveResult(Copyable, Movable):
    """Combined geometry, biome exclusion masks, and collider produced by `SplineNetworkGraph.carve`."""
    var road_mesh: NativeMesh
    var river_water_mesh: NativeMesh
    var bridge_mesh: NativeMesh
    var bridge_count: Int
    var road_sample_count: Int
    var river_sample_count: Int
    var exclusion_zones: List[BiomeExclusionZone]
    var heightfield: HeightfieldCollider

    def __init__(out self):
        self.road_mesh = NativeMesh()
        self.river_water_mesh = NativeMesh()
        self.bridge_mesh = NativeMesh()
        self.bridge_count = 0
        self.road_sample_count = 0
        self.river_sample_count = 0
        self.exclusion_zones = List[BiomeExclusionZone]()
        self.heightfield = HeightfieldCollider()


def _closest_dist_to_segment_xz(px: Float32, pz: Float32, a: Vec3, b: Vec3) -> Tuple[Float32, Float32]:
    """Returns `(distance_xz, t_clamped)` from `(px, pz)` to segment `(a, b)` in XZ."""
    var dx = b.x - a.x
    var dz = b.z - a.z
    var l2 = dx * dx + dz * dz
    if l2 <= Float32(1.0e-8):
        var ex = px - a.x
        var ez = pz - a.z
        return (sqrt(ex * ex + ez * ez), Float32(0.0))
    var t = max(Float32(0.0), min(Float32(1.0), ((px - a.x) * dx + (pz - a.z) * dz) / l2))
    var qx = a.x + dx * t
    var qz = a.z + dz * t
    var ex = px - qx
    var ez = pz - qz
    return (sqrt(ex * ex + ez * ez), t)


def _build_ribbon_profile(half_width: Float32, thickness: Float32, parapet_h: Float32 = 0.0) -> List[Vec2]:
    """Builds a closed 2D cross-section `(x=right, y=up)` for road, water, or bridge decks."""
    var p = List[Vec2]()
    if parapet_h > Float32(0.01):
        var wall_w = min(Float32(0.35), half_width * Float32(0.18))
        p.append(Vec2(-half_width, -thickness))
        p.append(Vec2(half_width, -thickness))
        p.append(Vec2(half_width, parapet_h))
        p.append(Vec2(half_width - wall_w, parapet_h))
        p.append(Vec2(half_width - wall_w, Float32(0.0)))
        p.append(Vec2(-half_width + wall_w, Float32(0.0)))
        p.append(Vec2(-half_width + wall_w, parapet_h))
        p.append(Vec2(-half_width, parapet_h))
    else:
        p.append(Vec2(-half_width, -thickness))
        p.append(Vec2(half_width, -thickness))
        p.append(Vec2(half_width, Float32(0.0)))
        p.append(Vec2(-half_width, Float32(0.0)))
    return p^


struct SplineNetworkGraph(Copyable, Movable):
    """Collection of Catmull-Rom road and river splines carved deterministically into a `TerrainField`."""
    var splines: List[TerrainSpline]

    def __init__(out self):
        self.splines = List[TerrainSpline]()

    def add_spline(mut self, var spline: TerrainSpline) -> Int:
        var idx = len(self.splines)
        self.splines.append(spline^)
        return idx

    def carve(self, mut terrain: TerrainField) -> SplineCarveResult:
        """Grades terrain for rivers and roads, auto-generates arched bridges over crossings,
        outputs water/road/bridge meshes, emits `BiomeExclusionZone`s, and builds `HeightfieldCollider`."""
        var res = SplineCarveResult()
        var road_meshes = List[NativeMesh]()
        var river_meshes = List[NativeMesh]()
        var bridge_meshes = List[NativeMesh]()

        # Pass 1: Carve rivers first so roads can detect river crossings and spawn bridges
        for s_idx in range(len(self.splines)):
            ref sp = self.splines[s_idx]
            if sp.kind != SPLINE_KIND_RIVER or len(sp.control_points) < 2:
                continue
            var pts = sample_catmull_rom_polyline(sp.control_points, sp.subdivisions)
            if len(pts) < 2:
                continue
            res.river_sample_count += len(pts)

            # Enforce monotonic downhill / terrain-conforming river bed profile
            var water_pts = List[Vec3](capacity=len(pts))
            var running_y = terrain.sample_height(pts[0].x, pts[0].z)
            for k in range(len(pts)):
                var ty = terrain.sample_height(pts[k].x, pts[k].z)
                if ty < running_y:
                    running_y = ty
                var bed_y = running_y - sp.carve_depth
                water_pts.append(Vec3(pts[k].x, bed_y + sp.carve_depth * Float32(0.68), pts[k].z))
                pts[k] = Vec3(pts[k].x, bed_y, pts[k].z)

            # Stamp river channel into TerrainField
            var total_r = sp.half_width + sp.shoulder_width
            for k in range(len(pts) - 1):
                var a = pts[k]
                var b = pts[k + 1]
                res.exclusion_zones.append(BiomeExclusionZone.corridor_xz(a, b, sp.half_width + sp.shoulder_width * Float32(0.5)))
                var min_x = max(0, Int(floor((min(a.x, b.x) - total_r - terrain.origin.x) / terrain.cell_size)))
                var max_x = min(terrain.nx - 1, Int(ceil((max(a.x, b.x) + total_r - terrain.origin.x) / terrain.cell_size)))
                var min_z = max(0, Int(floor((min(a.z, b.z) - total_r - terrain.origin.z) / terrain.cell_size)))
                var max_z = min(terrain.nz - 1, Int(ceil((max(a.z, b.z) + total_r - terrain.origin.z) / terrain.cell_size)))
                for iz in range(min_z, max_z + 1):
                    var wz = terrain.world_z(iz)
                    for ix in range(min_x, max_x + 1):
                        var wx = terrain.world_x(ix)
                        var dt = _closest_dist_to_segment_xz(wx, wz, a, b)
                        var d = dt[0]
                        if d <= total_r:
                            var t = dt[1]
                            var target_bed = a.y + (b.y - a.y) * t
                            var w = Float32(1.0) - _smoothstep(sp.half_width * Float32(0.4), total_r, d)
                            var ci = iz * terrain.nx + ix
                            var cur_h = terrain.heights[ci]
                            var new_h = min(cur_h, cur_h + (target_bed - cur_h) * w)
                            terrain.heights[ci] = new_h
                            terrain.river_mask[ci] = max(terrain.river_mask[ci], w)
                            terrain.wetness[ci] = max(terrain.wetness[ci], min(Float32(1.0), w * Float32(1.3)))
                            terrain.exclusion_mask[ci] = max(terrain.exclusion_mask[ci], w)

            # Sweep river water ribbon mesh
            var banks = List[Float32](length=len(water_pts), fill=Float32(0.0))
            var prof = _build_ribbon_profile(sp.half_width * Float32(0.92), Float32(0.18))
            var rmesh = sweep_profile_rmf_banked(
                water_pts, prof, banks, False, True, Vec3(0.0, 1.0, 0.0), 0.25, 0.25, True, 0xFFCC7733
            )
            if rmesh.vertex_count() > 0:
                river_meshes.append(rmesh^)

        # Pass 2: Carve roads & detect river/ravine bridge spans
        for s_idx in range(len(self.splines)):
            ref sp = self.splines[s_idx]
            if sp.kind != SPLINE_KIND_ROAD or len(sp.control_points) < 2:
                continue
            var pts = sample_catmull_rom_polyline(sp.control_points, sp.subdivisions)
            if len(pts) < 2:
                continue
            res.road_sample_count += len(pts)

            # Sample baseline terrain elevations along road and flag bridge samples over rivers/ravines
            var is_bridge = List[Bool](length=len(pts), fill=False)
            var road_pts = List[Vec3](capacity=len(pts))
            for k in range(len(pts)):
                var gx = max(0, min(terrain.nx - 1, Int(floor((pts[k].x - terrain.origin.x) / terrain.cell_size + Float32(0.5)))))
                var gz = max(0, min(terrain.nz - 1, Int(floor((pts[k].z - terrain.origin.z) / terrain.cell_size + Float32(0.5)))))
                var ci = gz * terrain.nx + gx
                var ty = terrain.sample_height(pts[k].x, pts[k].z)
                var over_river = terrain.river_mask[ci] > Float32(0.25)
                var over_ravine = (pts[k].y - ty) > sp.bridge_clearance and abs(pts[k].y) > Float32(1.0e-4)
                is_bridge[k] = over_river or over_ravine
                var ry = pts[k].y if over_ravine else (ty + Float32(0.08))
                road_pts.append(Vec3(pts[k].x, ry, pts[k].z))

            # Smooth non-bridge road elevations & lift bridge spans cleanly into gentle arches
            var k = 0
            while k < len(road_pts):
                if is_bridge[k]:
                    var start_b = k
                    while k < len(road_pts) and is_bridge[k]:
                        k += 1
                    var end_b = k - 1
                    var a_idx = max(0, start_b - 1)
                    var b_idx = min(len(road_pts) - 1, end_b + 1)
                    var y_start = road_pts[a_idx].y
                    var y_end = road_pts[b_idx].y
                    var span_len = max(1, b_idx - a_idx)
                    var arch_pts = List[Vec3]()
                    for j in range(a_idx, b_idx + 1):
                        var u = Float32(j - a_idx) / Float32(span_len)
                        var arch = Float32(4.0) * u * (Float32(1.0) - u) * sp.bridge_clearance
                        var by = y_start + (y_end - y_start) * u + arch + Float32(0.35)
                        road_pts[j] = Vec3(road_pts[j].x, by, road_pts[j].z)
                        arch_pts.append(road_pts[j])
                    if len(arch_pts) >= 2:
                        var b_banks = List[Float32](length=len(arch_pts), fill=Float32(0.0))
                        var b_prof = _build_ribbon_profile(sp.half_width * Float32(1.05), Float32(0.45), Float32(0.85))
                        var bmesh = sweep_profile_rmf_banked(
                            arch_pts, b_prof, b_banks, False, True, Vec3(0.0, 1.0, 0.0), 0.3, 0.3, True, 0xFF888480
                        )
                        if bmesh.vertex_count() > 0:
                            bridge_meshes.append(bmesh^)
                            res.bridge_count += 1
                else:
                    k += 1

            # Grade non-bridge road segments into terrain & emit biome exclusions
            var total_r = sp.half_width + sp.shoulder_width
            for seg in range(len(road_pts) - 1):
                var a = road_pts[seg]
                var b = road_pts[seg + 1]
                res.exclusion_zones.append(BiomeExclusionZone.corridor_xz(a, b, sp.half_width + sp.shoulder_width * Float32(0.5)))
                if is_bridge[seg] and is_bridge[seg + 1]:
                    continue
                var min_x = max(0, Int(floor((min(a.x, b.x) - total_r - terrain.origin.x) / terrain.cell_size)))
                var max_x = min(terrain.nx - 1, Int(ceil((max(a.x, b.x) + total_r - terrain.origin.x) / terrain.cell_size)))
                var min_z = max(0, Int(floor((min(a.z, b.z) - total_r - terrain.origin.z) / terrain.cell_size)))
                var max_z = min(terrain.nz - 1, Int(ceil((max(a.z, b.z) + total_r - terrain.origin.z) / terrain.cell_size)))
                for iz in range(min_z, max_z + 1):
                    var wz = terrain.world_z(iz)
                    for ix in range(min_x, max_x + 1):
                        var wx = terrain.world_x(ix)
                        var dt = _closest_dist_to_segment_xz(wx, wz, a, b)
                        var d = dt[0]
                        if d <= total_r:
                            var t = dt[1]
                            var target_y = a.y + (b.y - a.y) * t - Float32(0.05)
                            var w = Float32(1.0) - _smoothstep(sp.half_width, total_r, d)
                            var ci = iz * terrain.nx + ix
                            if terrain.river_mask[ci] < Float32(0.2):
                                terrain.heights[ci] = terrain.heights[ci] + (target_y - terrain.heights[ci]) * w
                                terrain.road_mask[ci] = max(terrain.road_mask[ci], w)
                            terrain.exclusion_mask[ci] = max(terrain.exclusion_mask[ci], w)

            # Sweep road surface mesh
            var r_banks = List[Float32](length=len(road_pts), fill=sp.bank_angle_rad)
            var r_prof = _build_ribbon_profile(sp.half_width, Float32(0.14))
            var rd_mesh = sweep_profile_rmf_banked(
                road_pts, r_prof, r_banks, False, True, Vec3(0.0, 1.0, 0.0), 0.3, 0.3, True, 0xFF666666
            )
            if rd_mesh.vertex_count() > 0:
                road_meshes.append(rd_mesh^)

        if len(road_meshes) > 0:
            res.road_mesh = merge(road_meshes)
        if len(river_meshes) > 0:
            res.river_water_mesh = merge(river_meshes)
        if len(bridge_meshes) > 0:
            res.bridge_mesh = merge(bridge_meshes)

        terrain.compute_splat_weights_u24()
        res.heightfield = terrain.to_heightfield_collider()
        return res^


# ---------------------------------------------------------------------------
# Halo-Tiled CDLOD PagedTerrainAtlas & Cross-Border Erosion / Strata (#77)
# ---------------------------------------------------------------------------


@fieldwise_init
struct CdlodNode(Copyable, ImplicitlyCopyable, Movable):
    """Selected CDLOD quadtree node with smooth morph weight for crack-free terrain LOD."""

    var tile_x: Int
    var tile_z: Int
    var span_tiles: Int
    var lod_level: Int
    var morph_factor: Float32
    var min_x: Float32
    var min_y: Float32
    var min_z: Float32
    var max_x: Float32
    var max_y: Float32
    var max_z: Float32
    var distance_m: Float32


struct PagedTerrainTile(Copyable, Movable):
    """Single `core_size x core_size` quad terrain tile with `halo`-texel ghost borders.

    Buffer dimensions are `stride x stride` where `stride = core_size + 2 * halo + 1`,
    so `cx in [0..core_size]` spans the exact `core_size` quads of the tile and adjacent
    tiles share `cx = core_size` <-> `cx = 0` with `halo` overlap rings on all 4 sides.
    """

    var tx: Int
    var tz: Int
    var core_size: Int
    var halo: Int
    var stride: Int
    var cell_size: Float32
    var origin: Vec3
    var heights: List[Float32]
    var bedrock: List[Float32]
    var sediment: List[Float32]
    var hardness: List[Float32]
    var flow_accumulation: List[Float32]
    var wetness: List[Float32]
    var river_mask: List[Float32]
    var road_mask: List[Float32]
    var exclusion_mask: List[Float32]
    var splat_u24: List[UInt32]
    var min_y: Float32
    var max_y: Float32
    var dirty: Bool

    def __init__(
        out self,
        tx: Int,
        tz: Int,
        core_size: Int = PAGED_TILE_CORE_DEFAULT,
        halo: Int = PAGED_TILE_HALO_DEFAULT,
        cell_size: Float32 = Float32(4.0),
        world_origin: Vec3 = Vec3(),
    ):
        var safe_core = max(8, core_size)
        var safe_halo = max(1, min(16, halo))
        var st = safe_core + 2 * safe_halo + 1
        var n = st * st
        var cs = _clamp_f32(cell_size, Float32(0.1), Float32(1000.0), Float32(4.0))
        self.tx = tx
        self.tz = tz
        self.core_size = safe_core
        self.halo = safe_halo
        self.stride = st
        self.cell_size = cs
        self.origin = Vec3(
            world_origin.x + Float32(tx * safe_core) * cs,
            world_origin.y,
            world_origin.z + Float32(tz * safe_core) * cs,
        )
        self.heights = List[Float32](length=n, fill=Float32(0.0))
        self.bedrock = List[Float32](length=n, fill=Float32(0.0))
        self.sediment = List[Float32](length=n, fill=Float32(0.0))
        self.hardness = List[Float32](length=n, fill=Float32(0.55))
        self.flow_accumulation = List[Float32](length=n, fill=Float32(0.0))
        self.wetness = List[Float32](length=n, fill=Float32(0.0))
        self.river_mask = List[Float32](length=n, fill=Float32(0.0))
        self.road_mask = List[Float32](length=n, fill=Float32(0.0))
        self.exclusion_mask = List[Float32](length=n, fill=Float32(0.0))
        self.splat_u24 = List[UInt32](length=n, fill=UInt32(0))
        self.min_y = Float32(0.0)
        self.max_y = Float32(0.0)
        self.dirty = True

    @always_inline
    def buf_idx(self, bx: Int, bz: Int) -> Int:
        var cx = max(0, min(self.stride - 1, bx))
        var cz = max(0, min(self.stride - 1, bz))
        return cz * self.stride + cx

    @always_inline
    def core_idx(self, cx: Int, cz: Int) -> Int:
        return self.buf_idx(cx + self.halo, cz + self.halo)

    @always_inline
    def world_x(self, cx: Int) -> Float32:
        return self.origin.x + Float32(cx) * self.cell_size

    @always_inline
    def world_z(self, cz: Int) -> Float32:
        return self.origin.z + Float32(cz) * self.cell_size

    def update_bounds(mut self):
        var lo = Float32(1.0e9)
        var hi = Float32(-1.0e9)
        for cz in range(self.core_size + 1):
            for cx in range(self.core_size + 1):
                var h = self.heights[self.core_idx(cx, cz)]
                if h < lo:
                    lo = h
                if h > hi:
                    hi = h
        if lo > hi:
            lo = Float32(0.0)
            hi = Float32(0.0)
        self.min_y = lo
        self.max_y = hi
        self.dirty = False

    def compute_splat_weights_u24(mut self):
        var inv_2cs = Float32(0.5) / self.cell_size
        for bz in range(self.stride):
            var zm = max(0, bz - 1)
            var zp = min(self.stride - 1, bz + 1)
            for bx in range(self.stride):
                var xm = max(0, bx - 1)
                var xp = min(self.stride - 1, bx + 1)
                var i = bz * self.stride + bx
                var dhdx = (self.heights[bz * self.stride + xp] - self.heights[bz * self.stride + xm]) * inv_2cs
                var dhdz = (self.heights[zp * self.stride + bx] - self.heights[zm * self.stride + bx]) * inv_2cs
                var slope = sqrt(dhdx * dhdx + dhdz * dhdz)
                var hard_bias = (self.hardness[i] - Float32(0.5)) * Float32(0.25)
                var w_rock = _smoothstep(Float32(0.32), Float32(0.92), slope + hard_bias)
                var w_sed = min(Float32(1.0), self.sediment[i] * Float32(0.45) + self.road_mask[i])
                var w_wet = min(Float32(1.0), self.wetness[i] + self.river_mask[i])
                var w_grass = max(Float32(0.05), Float32(1.0) - max(w_rock, max(w_sed, w_wet)))
                self.splat_u24[i] = _pack_u24(w_grass, w_rock, w_sed, w_wet)

    def sample_height(self, wx: Float32, wz: Float32) -> Float32:
        var fx = (wx - self.origin.x) / self.cell_size + Float32(self.halo)
        var fz = (wz - self.origin.z) / self.cell_size + Float32(self.halo)
        var cfx = _clamp_f32(fx, Float32(0.0), Float32(self.stride - 1) - Float32(1.0e-4), Float32(0.0))
        var cfz = _clamp_f32(fz, Float32(0.0), Float32(self.stride - 1) - Float32(1.0e-4), Float32(0.0))
        var x0 = Int(floor(cfx))
        var z0 = Int(floor(cfz))
        var x1 = min(self.stride - 1, x0 + 1)
        var z1 = min(self.stride - 1, z0 + 1)
        var u = cfx - Float32(x0)
        var v = cfz - Float32(z0)
        var h00 = self.heights[z0 * self.stride + x0]
        var h10 = self.heights[z0 * self.stride + x1]
        var h01 = self.heights[z1 * self.stride + x0]
        var h11 = self.heights[z1 * self.stride + x1]
        return (h00 + (h10 - h00) * u) * (Float32(1.0) - v) + (h01 + (h11 - h01) * u) * v

    def to_terrain_field(self) -> TerrainField:
        """Converts this tile's core `(core_size + 1) x (core_size + 1)` grid into a `TerrainField`."""
        var dim = self.core_size + 1
        var tf = TerrainField(dim, dim, self.cell_size, self.origin)
        for cz in range(dim):
            for cx in range(dim):
                var src = self.core_idx(cx, cz)
                var dst = cz * dim + cx
                tf.heights[dst] = self.heights[src]
                tf.sediment[dst] = self.sediment[src]
                tf.flow_accumulation[dst] = self.flow_accumulation[src]
                tf.wetness[dst] = self.wetness[src]
                tf.river_mask[dst] = self.river_mask[src]
                tf.road_mask[dst] = self.road_mask[src]
                tf.exclusion_mask[dst] = self.exclusion_mask[src]
                tf.splat_u24[dst] = self.splat_u24[src]
        return tf^

    def to_heightfield_collider(self, material_id: UInt16 = 0) -> HeightfieldCollider:
        var tf = self.to_terrain_field()
        return tf.to_heightfield_collider(material_id)

    def build_lod_mesh(
        self,
        lod_level: Int = 0,
        morph_factor: Float32 = Float32(0.0),
        skirt_depth: Float32 = Float32(4.0),
    ) -> NativeMesh:
        """Builds a CDLOD-morphed, perimeter-skirted `NativeMesh` at `step = 1 << lod_level`.

        - Odd grid samples smoothly morph toward the midpoint of their adjacent coarse
          samples using `morph_factor in [0, 1]`, eliminating LOD popping.
        - Vertical skirts of depth `skirt_depth` around all 4 tile edges eliminate any
          T-junction cracks between neighboring tiles at different LODs.
        """
        var safe_lod = max(0, min(6, lod_level))
        var step = 1 << safe_lod
        while step > self.core_size and step > 1:
            step = step >> 1
        var morph = _clamp_f32(morph_factor, Float32(0.0), Float32(1.0), Float32(0.0))
        var sk_d = max(Float32(0.0), skirt_depth)

        var gx_count = self.core_size // step + 1
        var gz_count = self.core_size // step + 1
        var n_grid = gx_count * gz_count
        var m = NativeMesh()
        var perim_verts = 2 * gx_count + 2 * gz_count
        m.positions.reserve((n_grid + perim_verts) * 3)
        m.normals.reserve((n_grid + perim_verts) * 3)
        m.texcoords.reserve((n_grid + perim_verts) * 2)
        m.colors.reserve((n_grid + perim_verts) * 4)
        m.ao.reserve(n_grid + perim_verts)

        var inv_2cs = Float32(0.5) / self.cell_size
        var inv_core = Float32(1.0) / Float32(max(1, self.core_size))
        for jz in range(gz_count):
            var cz = min(self.core_size, jz * step)
            var bz = cz + self.halo
            var wz = self.world_z(cz)
            for jx in range(gx_count):
                var cx = min(self.core_size, jx * step)
                var bx = cx + self.halo
                var wx = self.world_x(cx)
                var idx = bz * self.stride + bx
                var h_base = self.heights[idx]
                var morph_dh = Float32(0.0)
                var odd_x = (jx & 1) != 0 and jx > 0 and jx < gx_count - 1
                var odd_z = (jz & 1) != 0 and jz > 0 and jz < gz_count - 1
                if odd_x and odd_z:
                    # Coarse quad diagonal matches `(i01, i10)` triangulation below (#077)
                    var h01 = self.heights[self.core_idx(max(0, cx - step), min(self.core_size, cz + step))]
                    var h10 = self.heights[self.core_idx(min(self.core_size, cx + step), max(0, cz - step))]
                    morph_dh = (h01 + h10) * Float32(0.5) - h_base
                elif odd_x:
                    var hl = self.heights[self.core_idx(max(0, cx - step), cz)]
                    var hr = self.heights[self.core_idx(min(self.core_size, cx + step), cz)]
                    morph_dh = (hl + hr) * Float32(0.5) - h_base
                elif odd_z:
                    var hd = self.heights[self.core_idx(cx, max(0, cz - step))]
                    var hu = self.heights[self.core_idx(cx, min(self.core_size, cz + step))]
                    morph_dh = (hd + hu) * Float32(0.5) - h_base
                var h = h_base + morph_dh * morph if morph > Float32(1.0e-4) else h_base

                var dhdx = (self.heights[bz * self.stride + min(self.stride - 1, bx + 1)] - self.heights[bz * self.stride + max(0, bx - 1)]) * inv_2cs
                var dhdz = (self.heights[min(self.stride - 1, bz + 1) * self.stride + bx] - self.heights[max(0, bz - 1) * self.stride + bx]) * inv_2cs
                var nrm = Vec3(-dhdx, Float32(1.0), -dhdz).normalized()
                m.positions.append(wx)
                m.positions.append(h)
                m.positions.append(wz)
                m.normals.append(nrm.x)
                m.normals.append(nrm.y)
                m.normals.append(nrm.z)
                m.texcoords.append(Float32(cx) * inv_core)
                m.texcoords.append(Float32(cz) * inv_core)

                var rgb = _splat_u24_to_rgb(self.splat_u24[idx])
                m.colors.append(rgb[0])
                m.colors.append(rgb[1])
                m.colors.append(rgb[2])
                m.colors.append(UInt8(255))
                m.ao.append(_encode_cdlod_morph_delta_u8(morph_dh))

        for jz in range(gz_count - 1):
            for jx in range(gx_count - 1):
                var i00 = jz * gx_count + jx
                var i10 = i00 + 1
                var i01 = (jz + 1) * gx_count + jx
                var i11 = i01 + 1
                m.indices.append(i00)
                m.indices.append(i01)
                m.indices.append(i10)
                m.indices.append(i10)
                m.indices.append(i01)
                m.indices.append(i11)

        # Append 4 perimeter skirts dropping by `sk_d` to seal T-junctions between differing LODs
        if sk_d > Float32(1.0e-3):
            # North edge (jz = 0, jx = 0..gx_count-1)
            var base_n = m.vertex_count()
            for jx in range(gx_count):
                var src = jx
                m.positions.append(m.positions[src * 3])
                m.positions.append(m.positions[src * 3 + 1] - sk_d)
                m.positions.append(m.positions[src * 3 + 2])
                m.normals.append(Float32(0.0)); m.normals.append(Float32(0.0)); m.normals.append(Float32(-1.0))
                m.texcoords.append(m.texcoords[src * 2]); m.texcoords.append(m.texcoords[src * 2 + 1])
                m.colors.append(m.colors[src * 4]); m.colors.append(m.colors[src * 4 + 1]); m.colors.append(m.colors[src * 4 + 2]); m.colors.append(UInt8(255))
                m.ao.append(UInt8(180))
            for jx in range(gx_count - 1):
                var t0 = jx; var t1 = jx + 1
                var b0 = base_n + jx; var b1 = base_n + jx + 1
                m.indices.append(t0); m.indices.append(t1); m.indices.append(b0)
                m.indices.append(t1); m.indices.append(b1); m.indices.append(b0)

            # South edge (jz = gz_count - 1)
            var base_s = m.vertex_count()
            var row_s = (gz_count - 1) * gx_count
            for jx in range(gx_count):
                var src = row_s + jx
                m.positions.append(m.positions[src * 3])
                m.positions.append(m.positions[src * 3 + 1] - sk_d)
                m.positions.append(m.positions[src * 3 + 2])
                m.normals.append(Float32(0.0)); m.normals.append(Float32(0.0)); m.normals.append(Float32(1.0))
                m.texcoords.append(m.texcoords[src * 2]); m.texcoords.append(m.texcoords[src * 2 + 1])
                m.colors.append(m.colors[src * 4]); m.colors.append(m.colors[src * 4 + 1]); m.colors.append(m.colors[src * 4 + 2]); m.colors.append(UInt8(255))
                m.ao.append(UInt8(180))
            for jx in range(gx_count - 1):
                var t0 = row_s + jx; var t1 = row_s + jx + 1
                var b0 = base_s + jx; var b1 = base_s + jx + 1
                m.indices.append(t0); m.indices.append(b0); m.indices.append(t1)
                m.indices.append(t1); m.indices.append(b0); m.indices.append(b1)

            # West edge (jx = 0)
            var base_w = m.vertex_count()
            for jz in range(gz_count):
                var src = jz * gx_count
                m.positions.append(m.positions[src * 3])
                m.positions.append(m.positions[src * 3 + 1] - sk_d)
                m.positions.append(m.positions[src * 3 + 2])
                m.normals.append(Float32(-1.0)); m.normals.append(Float32(0.0)); m.normals.append(Float32(0.0))
                m.texcoords.append(m.texcoords[src * 2]); m.texcoords.append(m.texcoords[src * 2 + 1])
                m.colors.append(m.colors[src * 4]); m.colors.append(m.colors[src * 4 + 1]); m.colors.append(m.colors[src * 4 + 2]); m.colors.append(UInt8(255))
                m.ao.append(UInt8(180))
            for jz in range(gz_count - 1):
                var t0 = jz * gx_count; var t1 = (jz + 1) * gx_count
                var b0 = base_w + jz; var b1 = base_w + jz + 1
                m.indices.append(t0); m.indices.append(b0); m.indices.append(t1)
                m.indices.append(t1); m.indices.append(b0); m.indices.append(b1)

            # East edge (jx = gx_count - 1)
            var base_e = m.vertex_count()
            for jz in range(gz_count):
                var src = jz * gx_count + (gx_count - 1)
                m.positions.append(m.positions[src * 3])
                m.positions.append(m.positions[src * 3 + 1] - sk_d)
                m.positions.append(m.positions[src * 3 + 2])
                m.normals.append(Float32(1.0)); m.normals.append(Float32(0.0)); m.normals.append(Float32(0.0))
                m.texcoords.append(m.texcoords[src * 2]); m.texcoords.append(m.texcoords[src * 2 + 1])
                m.colors.append(m.colors[src * 4]); m.colors.append(m.colors[src * 4 + 1]); m.colors.append(m.colors[src * 4 + 2]); m.colors.append(UInt8(255))
                m.ao.append(UInt8(180))
            for jz in range(gz_count - 1):
                var t0 = jz * gx_count + (gx_count - 1); var t1 = (jz + 1) * gx_count + (gx_count - 1)
                var b0 = base_e + jz; var b1 = base_e + jz + 1
                m.indices.append(t0); m.indices.append(t1); m.indices.append(b0)
                m.indices.append(t1); m.indices.append(b1); m.indices.append(b0)

        m.ensure_bounds()
        return m^


struct PagedTerrainAtlas(Copyable, Movable):
    """Kilometer-scale halo-tiled CDLOD terrain atlas removing the monolithic `<=2048` cap.

    Partitions arbitrary `(tiles_x x tiles_z)` worlds into `core_size x core_size` tiles
    (default `128x128`) surrounded by `halo`-texel ghost borders (default `2`), supporting
    seamless cross-border hydraulic/fluvial/thermal erosion, geological `StrataColumn`
    hardness resistance, and crack-free CDLOD quadtree LOD selection with skirts & morphing.
    """

    var tiles_x: Int
    var tiles_z: Int
    var tile_core: Int
    var halo: Int
    var cell_size: Float32
    var origin: Vec3
    var max_lod: Int
    var tiles: List[PagedTerrainTile]
    var strata: StrataColumn

    def __init__(
        out self,
        tiles_x: Int = 2,
        tiles_z: Int = 2,
        tile_core: Int = PAGED_TILE_CORE_DEFAULT,
        halo: Int = PAGED_TILE_HALO_DEFAULT,
        cell_size: Float32 = Float32(4.0),
        origin: Vec3 = Vec3(),
        max_lod: Int = 4,
    ):
        var tx_n = max(1, tiles_x)
        var tz_n = max(1, tiles_z)
        var safe_core = max(8, tile_core)
        var safe_halo = max(1, min(16, halo))
        var cs = _clamp_f32(cell_size, Float32(0.1), Float32(1000.0), Float32(4.0))
        self.tiles_x = tx_n
        self.tiles_z = tz_n
        self.tile_core = safe_core
        self.halo = safe_halo
        self.cell_size = cs
        self.origin = origin
        self.max_lod = max(0, min(6, max_lod))
        self.tiles = List[PagedTerrainTile](capacity=tx_n * tz_n)
        for tz in range(tz_n):
            for tx in range(tx_n):
                self.tiles.append(PagedTerrainTile(tx, tz, safe_core, safe_halo, cs, origin))
        self.strata = StrataColumn.default_sedimentary()

    @staticmethod
    def generate_km_world(
        tiles_x: Int,
        tiles_z: Int,
        tile_core: Int = PAGED_TILE_CORE_DEFAULT,
        halo: Int = PAGED_TILE_HALO_DEFAULT,
        cell_size: Float32 = Float32(4.0),
        height_scale: Float32 = Float32(110.0),
        frequency: Float32 = Float32(0.0018),
        ridge_weight: Float32 = Float32(0.42),
        seed: Int = 1337,
        origin: Vec3 = Vec3(),
    ) -> Self:
        """Synthesizes a seamless multi-tile world with geological bedrock/sediment strata."""
        var atlas = Self(tiles_x, tiles_z, tile_core, halo, cell_size, origin, 4)
        atlas.strata = StrataColumn.default_sedimentary(UInt32(max(1, seed)))
        var hs = _clamp_f32(height_scale, Float32(1.0), Float32(2000.0), Float32(110.0))
        var freq = _clamp_f32(frequency, Float32(1.0e-5), Float32(1.0), Float32(0.0018))
        var rw = _clamp_f32(ridge_weight, Float32(0.0), Float32(1.0), Float32(0.42))
        var ox = Float32(seed % 1024) * Float32(1.73)
        var oz = Float32((seed // 17) % 1024) * Float32(2.19)

        for ti in range(len(atlas.tiles)):
            var st = atlas.tiles[ti].stride
            var h_off = atlas.tiles[ti].halo
            var t_ox = atlas.tiles[ti].origin.x
            var t_oy = atlas.tiles[ti].origin.y
            var t_oz = atlas.tiles[ti].origin.z
            var cs = atlas.tiles[ti].cell_size
            for bz in range(st):
                var wz = t_oz + Float32(bz - h_off) * cs
                for bx in range(st):
                    var wx = t_ox + Float32(bx - h_off) * cs
                    var n_fbm = fbm2d(wx * freq + ox, wz * freq + oz, 5)
                    var n_ridge = ridged2d(wx * freq * Float32(0.85) - oz, wz * freq * Float32(0.85) + ox, 4)
                    var h = t_oy + (n_fbm * (Float32(1.0) - rw) + n_ridge * rw) * hs
                    if not isfinite(h):
                        h = t_oy
                    var idx = bz * st + bx
                    var hard = atlas.strata.sample_strata_hardness(wx, h, wz)
                    # Initial weathered regolith sediment blanket inversely proportional to hardness
                    var regolith = max(Float32(0.15), (Float32(1.0) - hard) * Float32(2.4))
                    atlas.tiles[ti].heights[idx] = h
                    atlas.tiles[ti].bedrock[idx] = h - regolith
                    atlas.tiles[ti].sediment[idx] = regolith
                    atlas.tiles[ti].hardness[idx] = hard
            atlas.tiles[ti].compute_splat_weights_u24()
            atlas.tiles[ti].update_bounds()
        return atlas^

    @always_inline
    def tile_index(self, tx: Int, tz: Int) -> Int:
        var cx = max(0, min(self.tiles_x - 1, tx))
        var cz = max(0, min(self.tiles_z - 1, tz))
        return cz * self.tiles_x + cx

    @always_inline
    def total_samples_x(self) -> Int:
        return self.tiles_x * self.tile_core + 1

    @always_inline
    def total_samples_z(self) -> Int:
        return self.tiles_z * self.tile_core + 1

    @always_inline
    def world_size_x_m(self) -> Float32:
        return Float32(self.tiles_x * self.tile_core) * self.cell_size

    @always_inline
    def world_size_z_m(self) -> Float32:
        return Float32(self.tiles_z * self.tile_core) * self.cell_size

    def sample_height(self, wx: Float32, wz: Float32) -> Float32:
        """Seamless bilinear height query across the full multi-tile atlas."""
        var tile_span = Float32(self.tile_core) * self.cell_size
        var tx = max(0, min(self.tiles_x - 1, Int(floor((wx - self.origin.x) / tile_span))))
        var tz = max(0, min(self.tiles_z - 1, Int(floor((wz - self.origin.z) / tile_span))))
        return self.tiles[self.tile_index(tx, tz)].sample_height(wx, wz)

    def max_border_seam_error(self) -> Float32:
        """Measures the maximum height discontinuity along all shared tile boundaries."""
        var max_err = Float32(0.0)
        var core = self.tile_core
        for tz in range(self.tiles_z):
            for tx in range(self.tiles_x):
                var cur = self.tile_index(tx, tz)
                if tx + 1 < self.tiles_x:
                    var nxt = self.tile_index(tx + 1, tz)
                    for cz in range(core + 1):
                        var h_l = self.tiles[cur].heights[self.tiles[cur].core_idx(core, cz)]
                        var h_r = self.tiles[nxt].heights[self.tiles[nxt].core_idx(0, cz)]
                        var err = abs(h_l - h_r)
                        if err > max_err:
                            max_err = err
                if tz + 1 < self.tiles_z:
                    var nxt = self.tile_index(tx, tz + 1)
                    for cx in range(core + 1):
                        var h_d = self.tiles[cur].heights[self.tiles[cur].core_idx(cx, core)]
                        var h_u = self.tiles[nxt].heights[self.tiles[nxt].core_idx(cx, 0)]
                        var err = abs(h_d - h_u)
                        if err > max_err:
                            max_err = err
        return max_err

    def sync_tile_halos(mut self) -> Int:
        """Exchanges `halo`-texel ghost strips and averages shared seams across all adjacent tiles.

        Returns total number of border/halo cells synchronized.
        """
        var core = self.tile_core
        var h = self.halo
        var synced = 0

        # 1. Average shared east-west seams (cx = core on left <-> cx = 0 on right)
        for tz in range(self.tiles_z):
            for tx in range(self.tiles_x - 1):
                var l_i = self.tile_index(tx, tz)
                var r_i = self.tile_index(tx + 1, tz)
                for cz in range(core + 1):
                    var li = self.tiles[l_i].core_idx(core, cz)
                    var ri = self.tiles[r_i].core_idx(0, cz)
                    var hm = (self.tiles[l_i].heights[li] + self.tiles[r_i].heights[ri]) * Float32(0.5)
                    var bm = (self.tiles[l_i].bedrock[li] + self.tiles[r_i].bedrock[ri]) * Float32(0.5)
                    var sm = (self.tiles[l_i].sediment[li] + self.tiles[r_i].sediment[ri]) * Float32(0.5)
                    var fm = (self.tiles[l_i].flow_accumulation[li] + self.tiles[r_i].flow_accumulation[ri]) * Float32(0.5)
                    var wm = (self.tiles[l_i].wetness[li] + self.tiles[r_i].wetness[ri]) * Float32(0.5)
                    var rvm = max(self.tiles[l_i].river_mask[li], self.tiles[r_i].river_mask[ri])
                    var rdm = max(self.tiles[l_i].road_mask[li], self.tiles[r_i].road_mask[ri])
                    var exm = max(self.tiles[l_i].exclusion_mask[li], self.tiles[r_i].exclusion_mask[ri])
                    self.tiles[l_i].heights[li] = hm; self.tiles[r_i].heights[ri] = hm
                    self.tiles[l_i].bedrock[li] = bm; self.tiles[r_i].bedrock[ri] = bm
                    self.tiles[l_i].sediment[li] = sm; self.tiles[r_i].sediment[ri] = sm
                    self.tiles[l_i].flow_accumulation[li] = fm; self.tiles[r_i].flow_accumulation[ri] = fm
                    self.tiles[l_i].wetness[li] = wm; self.tiles[r_i].wetness[ri] = wm
                    self.tiles[l_i].river_mask[li] = rvm; self.tiles[r_i].river_mask[ri] = rvm
                    self.tiles[l_i].road_mask[li] = rdm; self.tiles[r_i].road_mask[ri] = rdm
                    self.tiles[l_i].exclusion_mask[li] = exm; self.tiles[r_i].exclusion_mask[ri] = exm
                    synced += 2

        # 2. Average shared north-south seams (cz = core on bottom <-> cz = 0 on top)
        for tz in range(self.tiles_z - 1):
            for tx in range(self.tiles_x):
                var d_i = self.tile_index(tx, tz)
                var u_i = self.tile_index(tx, tz + 1)
                for cx in range(core + 1):
                    var di = self.tiles[d_i].core_idx(cx, core)
                    var ui = self.tiles[u_i].core_idx(cx, 0)
                    var hm = (self.tiles[d_i].heights[di] + self.tiles[u_i].heights[ui]) * Float32(0.5)
                    var bm = (self.tiles[d_i].bedrock[di] + self.tiles[u_i].bedrock[ui]) * Float32(0.5)
                    var sm = (self.tiles[d_i].sediment[di] + self.tiles[u_i].sediment[ui]) * Float32(0.5)
                    var fm = (self.tiles[d_i].flow_accumulation[di] + self.tiles[u_i].flow_accumulation[ui]) * Float32(0.5)
                    var wm = (self.tiles[d_i].wetness[di] + self.tiles[u_i].wetness[ui]) * Float32(0.5)
                    var rvm = max(self.tiles[d_i].river_mask[di], self.tiles[u_i].river_mask[ui])
                    var rdm = max(self.tiles[d_i].road_mask[di], self.tiles[u_i].road_mask[ui])
                    var exm = max(self.tiles[d_i].exclusion_mask[di], self.tiles[u_i].exclusion_mask[ui])
                    self.tiles[d_i].heights[di] = hm; self.tiles[u_i].heights[ui] = hm
                    self.tiles[d_i].bedrock[di] = bm; self.tiles[u_i].bedrock[ui] = bm
                    self.tiles[d_i].sediment[di] = sm; self.tiles[u_i].sediment[ui] = sm
                    self.tiles[d_i].flow_accumulation[di] = fm; self.tiles[u_i].flow_accumulation[ui] = fm
                    self.tiles[d_i].wetness[di] = wm; self.tiles[u_i].wetness[ui] = wm
                    self.tiles[d_i].river_mask[di] = rvm; self.tiles[u_i].river_mask[ui] = rvm
                    self.tiles[d_i].road_mask[di] = rdm; self.tiles[u_i].road_mask[ui] = rdm
                    self.tiles[d_i].exclusion_mask[di] = exm; self.tiles[u_i].exclusion_mask[ui] = exm
                    synced += 2

        # 3. Sync 4-way tile corner vertices so diagonal seams match identically
        for tz in range(self.tiles_z - 1):
            for tx in range(self.tiles_x - 1):
                var i00 = self.tile_index(tx, tz)
                var i10 = self.tile_index(tx + 1, tz)
                var i01 = self.tile_index(tx, tz + 1)
                var i11 = self.tile_index(tx + 1, tz + 1)
                var c00 = self.tiles[i00].core_idx(core, core)
                var c10 = self.tiles[i10].core_idx(0, core)
                var c01 = self.tiles[i01].core_idx(core, 0)
                var c11 = self.tiles[i11].core_idx(0, 0)
                var hm = (
                    self.tiles[i00].heights[c00]
                    + self.tiles[i10].heights[c10]
                    + self.tiles[i01].heights[c01]
                    + self.tiles[i11].heights[c11]
                ) * Float32(0.25)
                var rvm = max(
                    max(self.tiles[i00].river_mask[c00], self.tiles[i10].river_mask[c10]),
                    max(self.tiles[i01].river_mask[c01], self.tiles[i11].river_mask[c11]),
                )
                var rdm = max(
                    max(self.tiles[i00].road_mask[c00], self.tiles[i10].road_mask[c10]),
                    max(self.tiles[i01].road_mask[c01], self.tiles[i11].road_mask[c11]),
                )
                var exm = max(
                    max(self.tiles[i00].exclusion_mask[c00], self.tiles[i10].exclusion_mask[c10]),
                    max(self.tiles[i01].exclusion_mask[c01], self.tiles[i11].exclusion_mask[c11]),
                )
                self.tiles[i00].heights[c00] = hm
                self.tiles[i10].heights[c10] = hm
                self.tiles[i01].heights[c01] = hm
                self.tiles[i11].heights[c11] = hm
                self.tiles[i00].river_mask[c00] = rvm
                self.tiles[i10].river_mask[c10] = rvm
                self.tiles[i01].river_mask[c01] = rvm
                self.tiles[i11].river_mask[c11] = rvm
                self.tiles[i00].road_mask[c00] = rdm
                self.tiles[i10].road_mask[c10] = rdm
                self.tiles[i01].road_mask[c01] = rdm
                self.tiles[i11].road_mask[c11] = rdm
                self.tiles[i00].exclusion_mask[c00] = exm
                self.tiles[i10].exclusion_mask[c10] = exm
                self.tiles[i01].exclusion_mask[c01] = exm
                self.tiles[i11].exclusion_mask[c11] = exm
                synced += 4

        # 4. Copy interior strips into neighbor east-west halos
        for tz in range(self.tiles_z):
            for tx in range(self.tiles_x - 1):
                var l_i = self.tile_index(tx, tz)
                var r_i = self.tile_index(tx + 1, tz)
                for cz in range(core + 1):
                    for k in range(1, h + 1):
                        # Left tile's right halo (core + k) <- Right tile's interior (k)
                        var l_dst = self.tiles[l_i].core_idx(core + k, cz)
                        var r_src = self.tiles[r_i].core_idx(k, cz)
                        self.tiles[l_i].heights[l_dst] = self.tiles[r_i].heights[r_src]
                        self.tiles[l_i].bedrock[l_dst] = self.tiles[r_i].bedrock[r_src]
                        self.tiles[l_i].sediment[l_dst] = self.tiles[r_i].sediment[r_src]
                        self.tiles[l_i].flow_accumulation[l_dst] = self.tiles[r_i].flow_accumulation[r_src]
                        self.tiles[l_i].wetness[l_dst] = self.tiles[r_i].wetness[r_src]
                        self.tiles[l_i].river_mask[l_dst] = self.tiles[r_i].river_mask[r_src]
                        self.tiles[l_i].road_mask[l_dst] = self.tiles[r_i].road_mask[r_src]
                        self.tiles[l_i].exclusion_mask[l_dst] = self.tiles[r_i].exclusion_mask[r_src]
                        # Right tile's left halo (-k) <- Left tile's interior (core - k)
                        var r_dst = self.tiles[r_i].core_idx(-k, cz)
                        var l_src = self.tiles[l_i].core_idx(core - k, cz)
                        self.tiles[r_i].heights[r_dst] = self.tiles[l_i].heights[l_src]
                        self.tiles[r_i].bedrock[r_dst] = self.tiles[l_i].bedrock[l_src]
                        self.tiles[r_i].sediment[r_dst] = self.tiles[l_i].sediment[l_src]
                        self.tiles[r_i].flow_accumulation[r_dst] = self.tiles[l_i].flow_accumulation[l_src]
                        self.tiles[r_i].wetness[r_dst] = self.tiles[l_i].wetness[l_src]
                        self.tiles[r_i].river_mask[r_dst] = self.tiles[l_i].river_mask[l_src]
                        self.tiles[r_i].road_mask[r_dst] = self.tiles[l_i].road_mask[l_src]
                        self.tiles[r_i].exclusion_mask[r_dst] = self.tiles[l_i].exclusion_mask[l_src]
                        synced += 2

        # 5. Copy interior strips (including already-updated E/W halo columns!) into N/S halos
        for tz in range(self.tiles_z - 1):
            for tx in range(self.tiles_x):
                var d_i = self.tile_index(tx, tz)
                var u_i = self.tile_index(tx, tz + 1)
                var st = self.tiles[d_i].stride
                for bx in range(st):
                    var cx = bx - h
                    for k in range(1, h + 1):
                        var d_dst = self.tiles[d_i].core_idx(cx, core + k)
                        var u_src = self.tiles[u_i].core_idx(cx, k)
                        self.tiles[d_i].heights[d_dst] = self.tiles[u_i].heights[u_src]
                        self.tiles[d_i].bedrock[d_dst] = self.tiles[u_i].bedrock[u_src]
                        self.tiles[d_i].sediment[d_dst] = self.tiles[u_i].sediment[u_src]
                        self.tiles[d_i].flow_accumulation[d_dst] = self.tiles[u_i].flow_accumulation[u_src]
                        self.tiles[d_i].wetness[d_dst] = self.tiles[u_i].wetness[u_src]
                        self.tiles[d_i].river_mask[d_dst] = self.tiles[u_i].river_mask[u_src]
                        self.tiles[d_i].road_mask[d_dst] = self.tiles[u_i].road_mask[u_src]
                        self.tiles[d_i].exclusion_mask[d_dst] = self.tiles[u_i].exclusion_mask[u_src]

                        var u_dst = self.tiles[u_i].core_idx(cx, -k)
                        var d_src = self.tiles[d_i].core_idx(cx, core - k)
                        self.tiles[u_i].heights[u_dst] = self.tiles[d_i].heights[d_src]
                        self.tiles[u_i].bedrock[u_dst] = self.tiles[d_i].bedrock[d_src]
                        self.tiles[u_i].sediment[u_dst] = self.tiles[d_i].sediment[d_src]
                        self.tiles[u_i].flow_accumulation[u_dst] = self.tiles[d_i].flow_accumulation[d_src]
                        self.tiles[u_i].wetness[u_dst] = self.tiles[d_i].wetness[d_src]
                        self.tiles[u_i].river_mask[u_dst] = self.tiles[d_i].river_mask[d_src]
                        self.tiles[u_i].road_mask[u_dst] = self.tiles[d_i].road_mask[d_src]
                        self.tiles[u_i].exclusion_mask[u_dst] = self.tiles[d_i].exclusion_mask[d_src]
                        synced += 2

        return synced

    def _propagate_global_coarse_watershed(mut self):
        """Phase 1 O(N log N) priority-flood global watershed across all tiles via `_priority_flood_receivers_rect`
        so river drainage area flows seamlessly across tile borders and pits."""
        var sub = 4
        var gx_n = self.tiles_x * sub + 1
        var gz_n = self.tiles_z * sub + 1
        var n_tot = gx_n * gz_n
        var ch = List[Float32](length=n_tot, fill=Float32(0.0))
        var wx_span = self.world_size_x_m()
        var wz_span = self.world_size_z_m()
        for gz in range(gz_n):
            var wz = self.origin.z + Float32(gz) * (wz_span / Float32(max(1, gz_n - 1)))
            for gx in range(gx_n):
                var wx = self.origin.x + Float32(gx) * (wx_span / Float32(max(1, gx_n - 1)))
                ch[gz * gx_n + gx] = self.sample_height(wx, wz)

        # O(N log N) Priority-Flood depression-filling receivers + topological order
        var pf = _priority_flood_receivers_rect(ch, gx_n, gz_n)
        ref receiver = pf[0]
        ref topo = pf[1]

        var cell_area = (wx_span / Float32(max(1, gx_n - 1))) * (wz_span / Float32(max(1, gz_n - 1)))
        var accum = List[Float32](length=n_tot, fill=cell_area)
        for ti in range(len(topo) - 1, -1, -1):
            var c = topo[ti]
            var rec = receiver[c]
            if rec >= 0 and rec != c:
                accum[rec] += accum[c]

        # Seed each tile's flow_accumulation & baseline wetness from global watershed
        var inv_wx = Float32(gx_n - 1) / max(Float32(1.0), wx_span)
        var inv_wz = Float32(gz_n - 1) / max(Float32(1.0), wz_span)
        for ti in range(len(self.tiles)):
            var st = self.tiles[ti].stride
            var h_off = self.tiles[ti].halo
            var t_ox = self.tiles[ti].origin.x
            var t_oz = self.tiles[ti].origin.z
            var cs = self.tiles[ti].cell_size
            for bz in range(st):
                var wz = t_oz + Float32(bz - h_off) * cs
                var fz = max(Float32(0.0), min(Float32(gz_n - 1), (wz - self.origin.z) * inv_wz))
                var z0 = min(gz_n - 1, Int(floor(fz)))
                for bx in range(st):
                    var wx = t_ox + Float32(bx - h_off) * cs
                    var fx = max(Float32(0.0), min(Float32(gx_n - 1), (wx - self.origin.x) * inv_wx))
                    var x0 = min(gx_n - 1, Int(floor(fx)))
                    var g_acc = accum[z0 * gx_n + x0]
                    var idx = bz * st + bx
                    if g_acc > self.tiles[ti].flow_accumulation[idx]:
                        self.tiles[ti].flow_accumulation[idx] = g_acc

    def erode_paged_atlas(
        mut self,
        passes: Int = 2,
        fluvial_iters_per_pass: Int = 3,
        hydraulic_droplets_per_tile: Int = 300,
        seed: Int = 202607,
    ) -> ErosionStats:
        """Runs two-phase cross-border strata-aware erosion across all paged tiles:
          Phase 1: Global coarse D8 watershed accumulation propagating upstream drainage across tile borders.
          Phase 2: Per-tile fluvial erosion + hydraulic droplets with cross-tile boundary handoff queue + `sync_tile_halos()`.
        """
        var stats = ErosionStats()
        for ti in range(len(self.tiles)):
            var core = self.tile_core
            for cz in range(core + 1):
                for cx in range(core + 1):
                    stats.mass_before += Float64(self.tiles[ti].heights[self.tiles[ti].core_idx(cx, cz)])

        var n_passes = max(1, passes)
        for p in range(n_passes):
            # Phase 1: Global coarse watershed propagation across all tiles
            self._propagate_global_coarse_watershed()

            # Cross-tile hydraulic droplet handoff queue: (dst_ti, px, pz, vx, vz, speed, water, sed, steps_left)
            var handoff_ti = List[Int]()
            var handoff_px = List[Float32]()
            var handoff_pz = List[Float32]()
            var handoff_vx = List[Float32]()
            var handoff_vz = List[Float32]()
            var handoff_spd = List[Float32]()
            var handoff_wat = List[Float32]()
            var handoff_sed = List[Float32]()
            var handoff_stp = List[Int]()

            for ti in range(len(self.tiles)):
                var st = self.tiles[ti].stride
                var h_off = self.tiles[ti].halo
                var core = self.tile_core
                var tx_i = ti % self.tiles_x
                var tz_i = ti // self.tiles_x
                var t_ox = self.tiles[ti].origin.x
                var t_oz = self.tiles[ti].origin.z
                var cs = self.tiles[ti].cell_size
                for bz in range(st):
                    var wz = t_oz + Float32(bz - h_off) * cs
                    for bx in range(st):
                        var wx = t_ox + Float32(bx - h_off) * cs
                        var idx = bz * st + bx
                        self.tiles[ti].hardness[idx] = self.strata.sample_strata_hardness(
                            wx, self.tiles[ti].heights[idx], wz
                        )

                # 1. Strata-modulated implicit stream-power fluvial erosion
                var eroded = apply_fluvial_erosion_inplace(
                    self.tiles[ti].heights,
                    self.tiles[ti].flow_accumulation,
                    st,
                    st,
                    cs,
                    self.tiles[ti].hardness,
                    max(1, fluvial_iters_per_pass),
                    Float32(0.45),
                    Float32(0.0),
                    Float32(1.8e-4),
                    Float32(0.45),
                    Float32(0.03),
                    True,
                )
                stats.total_eroded += eroded

                # 2. Deterministic strata-aware hydraulic droplets with cross-tile boundary handoff
                var rng = DetRng(UInt64(seed + p * 7919 + ti * 1009))
                var n_drop = max(0, hydraulic_droplets_per_tile)
                for _ in range(n_drop):
                    var px = Float32(h_off) + rng.next_f32() * Float32(max(1, core - 1))
                    var pz = Float32(h_off) + rng.next_f32() * Float32(max(1, core - 1))
                    var vx = Float32(0.0)
                    var vz = Float32(0.0)
                    var speed = Float32(1.0)
                    var water = Float32(1.0)
                    var sed = Float32(0.0)
                    var handed_off = False
                    for step_i in range(28):
                        var x0 = max(1, min(st - 2, Int(floor(px))))
                        var z0 = max(1, min(st - 2, Int(floor(pz))))
                        var idx = z0 * st + x0
                        var gx = (self.tiles[ti].heights[idx + 1] - self.tiles[ti].heights[idx - 1]) * Float32(0.5)
                        var gz = (self.tiles[ti].heights[idx + st] - self.tiles[ti].heights[idx - st]) * Float32(0.5)
                        vx = vx * Float32(0.1) - gx * Float32(0.9)
                        vz = vz * Float32(0.1) - gz * Float32(0.9)
                        var vl = sqrt(vx * vx + vz * vz)
                        if vl < Float32(1.0e-5):
                            break
                        vx /= vl; vz /= vl
                        var nx = px + vx
                        var nz = pz + vz
                        # Detect crossing into adjacent tile and enqueue cross-tile droplet handoff
                        var dtx = 0
                        var dtz = 0
                        if nx < Float32(h_off):
                            dtx = -1
                        elif nx >= Float32(h_off + core):
                            dtx = 1
                        if nz < Float32(h_off):
                            dtz = -1
                        elif nz >= Float32(h_off + core):
                            dtz = 1
                        if (dtx != 0 or dtz != 0) and step_i < 26:
                            var ntx = tx_i + dtx
                            var ntz = tz_i + dtz
                            if ntx >= 0 and ntx < self.tiles_x and ntz >= 0 and ntz < self.tiles_z:
                                var dst_ti = self.tile_index(ntx, ntz)
                                var hpx = nx - Float32(dtx * core)
                                var hpz = nz - Float32(dtz * core)
                                handoff_ti.append(dst_ti)
                                handoff_px.append(max(Float32(1.0), min(Float32(st - 2), hpx)))
                                handoff_pz.append(max(Float32(1.0), min(Float32(st - 2), hpz)))
                                handoff_vx.append(vx)
                                handoff_vz.append(vz)
                                handoff_spd.append(speed)
                                handoff_wat.append(water)
                                handoff_sed.append(sed)
                                handoff_stp.append(27 - step_i)
                                handed_off = True
                                break
                        if nx < Float32(1.0) or nx >= Float32(st - 2) or nz < Float32(1.0) or nz >= Float32(st - 2):
                            break
                        var nx0 = Int(floor(nx))
                        var nz0 = Int(floor(nz))
                        var nidx = nz0 * st + nx0
                        var dh = self.tiles[ti].heights[nidx] - self.tiles[ti].heights[idx]
                        var cap = max(Float32(0.01), -dh * speed * water * Float32(3.5))
                        if sed > cap or dh > Float32(0.0):
                            var dep = min(sed, dh) if dh > Float32(0.0) else (sed - cap) * Float32(0.3)
                            self.tiles[ti].heights[idx] += dep
                            self.tiles[ti].sediment[idx] += dep
                            sed -= dep
                            stats.total_deposited += Float64(dep)
                        else:
                            var erod_mul = max(Float32(0.15), Float32(1.12) - self.tiles[ti].hardness[idx] * Float32(0.95))
                            var amt = min((cap - sed) * Float32(0.22) * erod_mul, -dh * Float32(0.85))
                            self.tiles[ti].heights[idx] -= amt
                            var s_take = min(self.tiles[ti].sediment[idx], amt)
                            self.tiles[ti].sediment[idx] -= s_take
                            self.tiles[ti].bedrock[idx] -= (amt - s_take)
                            sed += amt
                            stats.total_eroded += Float64(amt)
                        self.tiles[ti].wetness[idx] = min(Float32(1.0), self.tiles[ti].wetness[idx] + water * Float32(0.05))
                        speed = sqrt(max(Float32(0.01), speed * speed + max(Float32(0.0), -dh) * Float32(4.0)))
                        water *= Float32(0.96)
                        px = nx; pz = nz
                        stats.steps_executed += 1
                    if not handed_off and sed > Float32(0.0):
                        var fx = max(1, min(st - 2, Int(floor(px))))
                        var fz = max(1, min(st - 2, Int(floor(pz))))
                        var fidx = fz * st + fx
                        self.tiles[ti].heights[fidx] += sed
                        self.tiles[ti].sediment[fidx] += sed
                        stats.total_deposited += Float64(sed)

            # Multi-hop drain of cross-tile handed-off hydraulic droplets across adjacent tiles
            var hop = 0
            while len(handoff_ti) > 0 and hop < 8:
                hop += 1
                var next_ti = List[Int]()
                var next_px = List[Float32]()
                var next_pz = List[Float32]()
                var next_vx = List[Float32]()
                var next_vz = List[Float32]()
                var next_spd = List[Float32]()
                var next_wat = List[Float32]()
                var next_sed = List[Float32]()
                var next_stp = List[Int]()
                for hi in range(len(handoff_ti)):
                    var ti = handoff_ti[hi]
                    var st = self.tiles[ti].stride
                    var h_off = self.tiles[ti].halo
                    var core = self.tile_core
                    var tx_i = ti % self.tiles_x
                    var tz_i = ti // self.tiles_x
                    var px = handoff_px[hi]; var pz = handoff_pz[hi]
                    var vx = handoff_vx[hi]; var vz = handoff_vz[hi]
                    var speed = handoff_spd[hi]; var water = handoff_wat[hi]; var sed = handoff_sed[hi]
                    var n_st = handoff_stp[hi]
                    var re_handed = False
                    for step_h in range(n_st):
                        var x0 = max(1, min(st - 2, Int(floor(px))))
                        var z0 = max(1, min(st - 2, Int(floor(pz))))
                        var idx = z0 * st + x0
                        var gx = (self.tiles[ti].heights[idx + 1] - self.tiles[ti].heights[idx - 1]) * Float32(0.5)
                        var gz = (self.tiles[ti].heights[idx + st] - self.tiles[ti].heights[idx - st]) * Float32(0.5)
                        vx = vx * Float32(0.1) - gx * Float32(0.9)
                        vz = vz * Float32(0.1) - gz * Float32(0.9)
                        var vl = sqrt(vx * vx + vz * vz)
                        if vl < Float32(1.0e-5):
                            break
                        vx /= vl; vz /= vl
                        var nx = px + vx; var nz = pz + vz
                        var dtx = 0; var dtz = 0
                        if nx < Float32(h_off):
                            dtx = -1
                        elif nx >= Float32(h_off + core):
                            dtx = 1
                        if nz < Float32(h_off):
                            dtz = -1
                        elif nz >= Float32(h_off + core):
                            dtz = 1
                        if (dtx != 0 or dtz != 0) and (n_st - step_h) > 1:
                            var ntx = tx_i + dtx
                            var ntz = tz_i + dtz
                            if ntx >= 0 and ntx < self.tiles_x and ntz >= 0 and ntz < self.tiles_z:
                                next_ti.append(self.tile_index(ntx, ntz))
                                next_px.append(max(Float32(1.0), min(Float32(st - 2), nx - Float32(dtx * core))))
                                next_pz.append(max(Float32(1.0), min(Float32(st - 2), nz - Float32(dtz * core))))
                                next_vx.append(vx); next_vz.append(vz)
                                next_spd.append(speed); next_wat.append(water); next_sed.append(sed)
                                next_stp.append(n_st - step_h - 1)
                                re_handed = True
                                break
                        if nx < Float32(1.0) or nx >= Float32(st - 2) or nz < Float32(1.0) or nz >= Float32(st - 2):
                            break
                        var nidx = Int(floor(nz)) * st + Int(floor(nx))
                        var dh = self.tiles[ti].heights[nidx] - self.tiles[ti].heights[idx]
                        var cap = max(Float32(0.01), -dh * speed * water * Float32(3.5))
                        if sed > cap or dh > Float32(0.0):
                            var dep = min(sed, dh) if dh > Float32(0.0) else (sed - cap) * Float32(0.3)
                            self.tiles[ti].heights[idx] += dep
                            self.tiles[ti].sediment[idx] += dep
                            sed -= dep
                            stats.total_deposited += Float64(dep)
                        else:
                            var erod_mul = max(Float32(0.15), Float32(1.12) - self.tiles[ti].hardness[idx] * Float32(0.95))
                            var amt = min((cap - sed) * Float32(0.22) * erod_mul, -dh * Float32(0.85))
                            self.tiles[ti].heights[idx] -= amt
                            var s_take = min(self.tiles[ti].sediment[idx], amt)
                            self.tiles[ti].sediment[idx] -= s_take
                            self.tiles[ti].bedrock[idx] -= (amt - s_take)
                            sed += amt
                            stats.total_eroded += Float64(amt)
                        self.tiles[ti].wetness[idx] = min(Float32(1.0), self.tiles[ti].wetness[idx] + water * Float32(0.05))
                        speed = sqrt(max(Float32(0.01), speed * speed + max(Float32(0.0), -dh) * Float32(4.0)))
                        water *= Float32(0.96)
                        px = nx; pz = nz
                        stats.steps_executed += 1
                    if not re_handed and sed > Float32(0.0):
                        var fidx = max(1, min(st - 2, Int(floor(pz)))) * st + max(1, min(st - 2, Int(floor(px))))
                        self.tiles[ti].heights[fidx] += sed
                        self.tiles[ti].sediment[fidx] += sed
                        stats.total_deposited += Float64(sed)
                handoff_ti = next_ti^
                handoff_px = next_px^
                handoff_pz = next_pz^
                handoff_vx = next_vx^
                handoff_vz = next_vz^
                handoff_spd = next_spd^
                handoff_wat = next_wat^
                handoff_sed = next_sed^
                handoff_stp = next_stp^

            for ti in range(len(self.tiles)):
                var st = self.tiles[ti].stride
                var cs = self.tiles[ti].cell_size
                var area_norm = Float32(1.0) / max(Float32(1.0), cs * cs * Float32(40.0))
                for i in range(st * st):
                    var fl_wet = min(Float32(1.0), self.tiles[ti].flow_accumulation[i] * area_norm * Float32(0.15))
                    self.tiles[ti].wetness[i] = max(self.tiles[ti].wetness[i], fl_wet)

            _ = self.sync_tile_halos()

        for ti in range(len(self.tiles)):
            self.tiles[ti].compute_splat_weights_u24()
            self.tiles[ti].update_bounds()
            var core = self.tile_core
            for cz in range(core + 1):
                for cx in range(core + 1):
                    stats.mass_after += Float64(self.tiles[ti].heights[self.tiles[ti].core_idx(cx, cz)])
        stats.mass_delta = stats.mass_after - stats.mass_before
        return stats

    def _select_cdlod_rec(
        self,
        tx0: Int,
        tz0: Int,
        span: Int,
        lod_level: Int,
        camera_pos: Vec3,
        lod_range_base: Float32,
        morph_start_ratio: Float32,
        mut out_nodes: List[CdlodNode],
    ):
        if tx0 >= self.tiles_x or tz0 >= self.tiles_z:
            return
        var tx1 = min(self.tiles_x, tx0 + span)
        var tz1 = min(self.tiles_z, tz0 + span)
        var tile_span = Float32(self.tile_core) * self.cell_size
        var min_x = self.origin.x + Float32(tx0) * tile_span
        var max_x = self.origin.x + Float32(tx1) * tile_span
        var min_z = self.origin.z + Float32(tz0) * tile_span
        var max_z = self.origin.z + Float32(tz1) * tile_span
        var min_y = Float32(1.0e9)
        var max_y = Float32(-1.0e9)
        for tz in range(tz0, tz1):
            for tx in range(tx0, tx1):
                var ti = self.tile_index(tx, tz)
                if self.tiles[ti].min_y < min_y:
                    min_y = self.tiles[ti].min_y
                if self.tiles[ti].max_y > max_y:
                    max_y = self.tiles[ti].max_y
        if min_y > max_y:
            min_y = Float32(0.0); max_y = Float32(0.0)

        var dx = max(Float32(0.0), max(min_x - camera_pos.x, camera_pos.x - max_x))
        var dy = max(Float32(0.0), max(min_y - camera_pos.y, camera_pos.y - max_y))
        var dz = max(Float32(0.0), max(min_z - camera_pos.z, camera_pos.z - max_z))
        var dist = sqrt(dx * dx + dy * dy + dz * dz)

        var lod_range = lod_range_base * Float32(1 << lod_level)
        if lod_level > 0 and span > 1 and dist < lod_range * Float32(0.65):
            var half = span // 2
            self._select_cdlod_rec(tx0, tz0, half, lod_level - 1, camera_pos, lod_range_base, morph_start_ratio, out_nodes)
            self._select_cdlod_rec(tx0 + half, tz0, half, lod_level - 1, camera_pos, lod_range_base, morph_start_ratio, out_nodes)
            self._select_cdlod_rec(tx0, tz0 + half, half, lod_level - 1, camera_pos, lod_range_base, morph_start_ratio, out_nodes)
            self._select_cdlod_rec(tx0 + half, tz0 + half, half, lod_level - 1, camera_pos, lod_range_base, morph_start_ratio, out_nodes)
            return

        # Compute CDLOD morph factor in [0, 1] over [morph_start_ratio * lod_range, lod_range]
        var m_start = lod_range * _clamp_f32(morph_start_ratio, Float32(0.1), Float32(0.95), Float32(0.7))
        var morph = _clamp_f32(
            (dist - m_start) / max(Float32(1.0e-3), lod_range - m_start),
            Float32(0.0),
            Float32(1.0),
            Float32(0.0),
        )
        # Emit leaf/coarse node(s): for single-tile nodes use exact lod_level, or coarse per-tile LOD
        if span == 1:
            out_nodes.append(
                CdlodNode(tx0, tz0, 1, lod_level, morph, min_x, min_y, min_z, max_x, max_y, max_z, dist)
            )
        else:
            # Coarse node spans multiple tiles -> emit one coarse CdlodNode entry covering the block
            out_nodes.append(
                CdlodNode(tx0, tz0, span, lod_level, morph, min_x, min_y, min_z, max_x, max_y, max_z, dist)
            )

    def select_cdlod_nodes(
        self,
        camera_pos: Vec3,
        lod_range_base: Float32 = Float32(320.0),
        morph_start_ratio: Float32 = Float32(0.7),
    ) -> List[CdlodNode]:
        """Selects CDLOD quadtree nodes around `camera_pos` with smooth morph weights."""
        var nodes = List[CdlodNode]()
        var root_span = 1
        var root_lod = 0
        var max_dim = max(self.tiles_x, self.tiles_z)
        while root_span < max_dim:
            root_span *= 2
            root_lod += 1
        root_lod = min(self.max_lod, root_lod)
        var base_r = max(Float32(32.0), lod_range_base)
        self._select_cdlod_rec(0, 0, root_span, root_lod, camera_pos, base_r, morph_start_ratio, nodes)
        return nodes^

    def sample_river_mask(self, wx: Float32, wz: Float32) -> Float32:
        var tile_span = Float32(self.tile_core) * self.cell_size
        var tx = max(0, min(self.tiles_x - 1, Int(floor((wx - self.origin.x) / tile_span))))
        var tz = max(0, min(self.tiles_z - 1, Int(floor((wz - self.origin.z) / tile_span))))
        ref t = self.tiles[self.tile_index(tx, tz)]
        var cx = max(0, min(t.core_size, Int(floor((wx - t.origin.x) / t.cell_size + Float32(0.5)))))
        var cz = max(0, min(t.core_size, Int(floor((wz - t.origin.z) / t.cell_size + Float32(0.5)))))
        return t.river_mask[t.core_idx(cx, cz)]

    def to_global_terrain_field(self, max_dim: Int = 96) -> TerrainField:
        """Samples the entire multi-tile `PagedTerrainAtlas` into a single global `TerrainField`
        (heights, wetness, river_mask, road_mask, exclusion_mask, splats) for downstream world ops."""
        var sx = self.world_size_x_m()
        var sz = self.world_size_z_m()
        var target_nx = min(max(8, max_dim), self.total_samples_x())
        var target_nz = min(max(8, max_dim), self.total_samples_z())
        var cs_x = sx / Float32(max(1, target_nx - 1))
        var cs_z = sz / Float32(max(1, target_nz - 1))
        var cs = max(Float32(0.25), (cs_x + cs_z) * Float32(0.5))
        var nx = max(4, Int(floor(sx / cs)) + 1)
        var nz = max(4, Int(floor(sz / cs)) + 1)
        var tf = TerrainField(nx, nz, cs, self.origin)
        var tile_span = Float32(self.tile_core) * self.cell_size
        for gz in range(nz):
            var wz = self.origin.z + Float32(gz) * cs
            var tz = max(0, min(self.tiles_z - 1, Int(floor((wz - self.origin.z) / tile_span))))
            for gx in range(nx):
                var wx = self.origin.x + Float32(gx) * cs
                var tx = max(0, min(self.tiles_x - 1, Int(floor((wx - self.origin.x) / tile_span))))
                ref t = self.tiles[self.tile_index(tx, tz)]
                var cx = max(0, min(t.core_size, Int(floor((wx - t.origin.x) / t.cell_size + Float32(0.5)))))
                var cz = max(0, min(t.core_size, Int(floor((wz - t.origin.z) / t.cell_size + Float32(0.5)))))
                var ti = t.core_idx(cx, cz)
                var dst = gz * nx + gx
                tf.heights[dst] = t.sample_height(wx, wz)
                tf.sediment[dst] = t.sediment[ti]
                tf.flow_accumulation[dst] = t.flow_accumulation[ti]
                tf.wetness[dst] = t.wetness[ti]
                tf.river_mask[dst] = t.river_mask[ti]
                tf.road_mask[dst] = t.road_mask[ti]
                tf.exclusion_mask[dst] = t.exclusion_mask[ti]
        tf.compute_splat_weights_u24()
        return tf^

    def sample_splat_u24(self, wx: Float32, wz: Float32) -> UInt32:
        """Samples the packed 24-bit biome `splat_u24` weight word at world `(wx, wz)`."""
        var tile_span = Float32(self.tile_core) * self.cell_size
        if tile_span <= Float32(1.0e-5) or len(self.tiles) == 0:
            return UInt32(0)
        var fx = (wx - self.origin.x) / tile_span
        var fz = (wz - self.origin.z) / tile_span
        var tx = max(0, min(self.tiles_x - 1, Int(floor(fx))))
        var tz = max(0, min(self.tiles_z - 1, Int(floor(fz))))
        ref t = self.tiles[self.tile_index(tx, tz)]
        var lfx = (wx - t.origin.x) / t.cell_size
        var lfz = (wz - t.origin.z) / t.cell_size
        var cx = max(0, min(t.core_size, Int(lfx + Float32(0.5))))
        var cz = max(0, min(t.core_size, Int(lfz + Float32(0.5))))
        var idx = t.core_idx(cx, cz)
        if idx >= 0 and idx < len(t.splat_u24):
            return t.splat_u24[idx]
        return UInt32(0)

    def build_block_lod_mesh(
        self,
        tx0: Int,
        tz0: Int,
        span_tiles: Int,
        lod_level: Int,
        morph_factor: Float32 = Float32(0.0),
        skirt_depth: Float32 = Float32(4.0),
    ) -> NativeMesh:
        """Builds a single coalesced coarse CDLOD mesh spanning `span_tiles x span_tiles` tiles
        with per-vertex `splat_u24` biome albedo and GPU vertex-shader geomorph deltas encoded in `ao`."""
        var tx1 = min(self.tiles_x, tx0 + max(1, span_tiles))
        var tz1 = min(self.tiles_z, tz0 + max(1, span_tiles))
        if tx1 <= tx0 or tz1 <= tz0:
            return NativeMesh()
        if tx1 - tx0 == 1 and tz1 - tz0 == 1:
            return self.tiles[self.tile_index(tx0, tz0)].build_lod_mesh(lod_level, morph_factor, skirt_depth)

        var tile_span = Float32(self.tile_core) * self.cell_size
        var min_x = self.origin.x + Float32(tx0) * tile_span
        var min_z = self.origin.z + Float32(tz0) * tile_span
        var span_x = Float32(tx1 - tx0) * tile_span
        var span_z = Float32(tz1 - tz0) * tile_span
        var quads_x = max(4, min(self.tile_core, (self.tile_core * (tx1 - tx0)) // max(1, 1 << min(5, max(0, lod_level)))))
        var quads_z = max(4, min(self.tile_core, (self.tile_core * (tz1 - tz0)) // max(1, 1 << min(5, max(0, lod_level)))))
        var nx = quads_x + 1
        var nz = quads_z + 1
        var dx = span_x / Float32(quads_x)
        var dz = span_z / Float32(quads_z)
        var morph = _clamp_f32(morph_factor, Float32(0.0), Float32(1.0), Float32(0.0))

        var mesh = NativeMesh()
        mesh.name = "cdlod_block_" + String(tx0) + "_" + String(tz0) + "_s" + String(span_tiles) + "_l" + String(lod_level)
        var hs = List[Float32](capacity=nx * nz)
        var morph_dhs = List[Float32](length=nx * nz, fill=Float32(0.0))
        for iz in range(nz):
            var wz = min_z + Float32(iz) * dz
            for ix in range(nx):
                var wx = min_x + Float32(ix) * dx
                hs.append(self.sample_height(wx, wz))

        # Compute exact per-vertex CDLOD parent deltas for GPU vertex-shader WPO geomorphing
        for iz in range(nz):
            for ix in range(nx):
                var odd_x = (ix & 1) != 0 and ix > 0 and ix < nx - 1
                var odd_z = (iz & 1) != 0 and iz > 0 and iz < nz - 1
                var dh = Float32(0.0)
                if odd_x and odd_z:
                    var parent_h = (
                        hs[(iz - 1) * nx + (ix - 1)]
                        + hs[(iz - 1) * nx + (ix + 1)]
                        + hs[(iz + 1) * nx + (ix - 1)]
                        + hs[(iz + 1) * nx + (ix + 1)]
                    ) * Float32(0.25)
                    dh = parent_h - hs[iz * nx + ix]
                elif odd_x:
                    var parent_h = (hs[iz * nx + (ix - 1)] + hs[iz * nx + (ix + 1)]) * Float32(0.5)
                    dh = parent_h - hs[iz * nx + ix]
                elif odd_z:
                    var parent_h = (hs[(iz - 1) * nx + ix] + hs[(iz + 1) * nx + ix]) * Float32(0.5)
                    dh = parent_h - hs[iz * nx + ix]
                morph_dhs[iz * nx + ix] = dh
        if morph > Float32(1.0e-3):
            for i in range(nx * nz):
                hs[i] = hs[i] + morph_dhs[i] * morph

        for iz in range(nz):
            var wz = min_z + Float32(iz) * dz
            var zm = max(0, iz - 1); var zp = min(nz - 1, iz + 1)
            for ix in range(nx):
                var wx = min_x + Float32(ix) * dx
                var xm = max(0, ix - 1); var xp = min(nx - 1, ix + 1)
                var h = hs[iz * nx + ix]
                var gx = (hs[iz * nx + xp] - hs[iz * nx + xm]) / max(Float32(0.1), Float32(xp - xm) * dx)
                var gz = (hs[zp * nx + ix] - hs[zm * nx + ix]) / max(Float32(0.1), Float32(zp - zm) * dz)
                var n = Vec3(-gx, Float32(1.0), -gz).normalized()
                var rgb = _splat_u24_to_rgb(self.sample_splat_u24(wx, wz))
                mesh.positions.append(wx); mesh.positions.append(h); mesh.positions.append(wz)
                mesh.normals.append(n.x); mesh.normals.append(n.y); mesh.normals.append(n.z)
                mesh.texcoords.append(Float32(ix) / Float32(quads_x))
                mesh.texcoords.append(Float32(iz) / Float32(quads_z))
                mesh.colors.append(rgb[0]); mesh.colors.append(rgb[1])
                mesh.colors.append(rgb[2]); mesh.colors.append(UInt8(255))
                mesh.ao.append(_encode_cdlod_morph_delta_u8(morph_dhs[iz * nx + ix]))

        for iz in range(quads_z):
            for ix in range(quads_x):
                var i00 = iz * nx + ix
                var i10 = i00 + 1
                var i01 = i00 + nx
                var i11 = i01 + 1
                mesh.indices.append(i00); mesh.indices.append(i01); mesh.indices.append(i10)
                mesh.indices.append(i10); mesh.indices.append(i01); mesh.indices.append(i11)

        # Drop vertical perimeter skirts to guarantee zero cracks against finer neighbor nodes
        if skirt_depth > Float32(1.0e-3):
            var base_v = nx * nz
            var border_idx = List[Int]()
            for ix in range(nx):
                border_idx.append(ix)
            for iz in range(1, nz):
                border_idx.append(iz * nx + (nx - 1))
            for ix in range(nx - 2, -1, -1):
                border_idx.append((nz - 1) * nx + ix)
            for iz in range(nz - 2, 0, -1):
                border_idx.append(iz * nx)
            var nb = len(border_idx)
            for k in range(nb):
                var vi = border_idx[k]
                mesh.positions.append(mesh.positions[vi * 3 + 0])
                mesh.positions.append(mesh.positions[vi * 3 + 1] - skirt_depth)
                mesh.positions.append(mesh.positions[vi * 3 + 2])
                mesh.normals.append(mesh.normals[vi * 3 + 0])
                mesh.normals.append(mesh.normals[vi * 3 + 1])
                mesh.normals.append(mesh.normals[vi * 3 + 2])
                mesh.texcoords.append(mesh.texcoords[vi * 2 + 0])
                mesh.texcoords.append(mesh.texcoords[vi * 2 + 1])
                mesh.colors.append(UInt8((Int(mesh.colors[vi * 4 + 0]) * 4) // 5))
                mesh.colors.append(UInt8((Int(mesh.colors[vi * 4 + 1]) * 4) // 5))
                mesh.colors.append(UInt8((Int(mesh.colors[vi * 4 + 2]) * 4) // 5))
                mesh.colors.append(UInt8(255))
                mesh.ao.append(mesh.ao[vi])
            for k in range(nb):
                var kn = (k + 1) % nb
                var t0 = border_idx[k]; var t1 = border_idx[kn]
                var b0 = base_v + k; var b1 = base_v + kn
                mesh.indices.append(t0); mesh.indices.append(b0); mesh.indices.append(t1)
                mesh.indices.append(t1); mesh.indices.append(b0); mesh.indices.append(b1)
        return mesh^

    def build_cdlod_mesh(
        self,
        camera_pos: Vec3,
        lod_range_base: Float32 = Float32(320.0),
        skirt_depth: Float32 = Float32(4.0),
    ) -> NativeMesh:
        """Builds a complete crack-free skirted CDLOD mesh coalescing coarse `span_tiles > 1` blocks."""
        var nodes = self.select_cdlod_nodes(camera_pos, lod_range_base, Float32(0.7))
        var parts = List[NativeMesh]()
        for ni in range(len(nodes)):
            var nd = nodes[ni]
            parts.append(self.build_block_lod_mesh(nd.tile_x, nd.tile_z, nd.span_tiles, nd.lod_level, nd.morph_factor, skirt_depth))
        if len(parts) == 0:
            return NativeMesh()
        return merge(parts)

    def extract_tile_terrain_field(self, tx: Int, tz: Int) -> TerrainField:
        """Extracts tile `(tx, tz)` as a standalone `TerrainField` for scatter/physics."""
        return self.tiles[self.tile_index(tx, tz)].to_terrain_field()

    def carve_splines(mut self, splines: SplineNetworkGraph) -> SplineCarveResult:
        """Evaluates `SplineNetworkGraph` GLOBALLY across tile seams (continuous rivers, roads & bridges)
        and stamps `heights`, `river_mask`, `road_mask`, `wetness`, and `exclusion_mask` into all
        overlapping tiles before halo synchronization."""
        var combined = SplineCarveResult()
        var road_parts = List[NativeMesh]()
        var river_parts = List[NativeMesh]()
        var bridge_parts = List[NativeMesh]()
        var tile_span = Float32(self.tile_core) * self.cell_size

        # Pass 1: Global river evaluation & cross-tile stamping
        for s_idx in range(len(splines.splines)):
            ref sp = splines.splines[s_idx]
            if sp.kind != SPLINE_KIND_RIVER or len(sp.control_points) < 2:
                continue
            var pts = sample_catmull_rom_polyline(sp.control_points, sp.subdivisions)
            if len(pts) < 2:
                continue
            combined.river_sample_count += len(pts)
            var water_pts = List[Vec3](capacity=len(pts))
            var running_y = self.sample_height(pts[0].x, pts[0].z)
            for k in range(len(pts)):
                var ty = self.sample_height(pts[k].x, pts[k].z)
                if ty < running_y:
                    running_y = ty
                var bed_y = running_y - sp.carve_depth
                water_pts.append(Vec3(pts[k].x, bed_y + sp.carve_depth * Float32(0.68), pts[k].z))
                pts[k] = Vec3(pts[k].x, bed_y, pts[k].z)

            var total_r = sp.half_width + sp.shoulder_width
            for k in range(len(pts) - 1):
                var a = pts[k]; var b = pts[k + 1]
                combined.exclusion_zones.append(
                    BiomeExclusionZone.corridor_xz(a, b, sp.half_width + sp.shoulder_width * Float32(0.5))
                )
                var tx0 = max(0, Int(floor((min(a.x, b.x) - total_r - self.origin.x) / tile_span)))
                var tx1 = min(self.tiles_x - 1, Int(floor((max(a.x, b.x) + total_r - self.origin.x) / tile_span)))
                var tz0 = max(0, Int(floor((min(a.z, b.z) - total_r - self.origin.z) / tile_span)))
                var tz1 = min(self.tiles_z - 1, Int(floor((max(a.z, b.z) + total_r - self.origin.z) / tile_span)))
                for tz in range(tz0, tz1 + 1):
                    for tx in range(tx0, tx1 + 1):
                        var ti = self.tile_index(tx, tz)
                        var core = self.tile_core
                        var cs = self.tiles[ti].cell_size
                        var ox = self.tiles[ti].origin.x
                        var oz = self.tiles[ti].origin.z
                        var ix0 = max(0, Int(floor((min(a.x, b.x) - total_r - ox) / cs)))
                        var ix1 = min(core, Int(ceil((max(a.x, b.x) + total_r - ox) / cs)))
                        var iz0 = max(0, Int(floor((min(a.z, b.z) - total_r - oz) / cs)))
                        var iz1 = min(core, Int(ceil((max(a.z, b.z) + total_r - oz) / cs)))
                        for cz in range(iz0, iz1 + 1):
                            var wz = oz + Float32(cz) * cs
                            for cx in range(ix0, ix1 + 1):
                                var wx = ox + Float32(cx) * cs
                                var dt = _closest_dist_to_segment_xz(wx, wz, a, b)
                                if dt[0] <= total_r:
                                    var target_bed = a.y + (b.y - a.y) * dt[1]
                                    var w = Float32(1.0) - _smoothstep(sp.half_width * Float32(0.4), total_r, dt[0])
                                    var ci = self.tiles[ti].core_idx(cx, cz)
                                    var cur_h = self.tiles[ti].heights[ci]
                                    self.tiles[ti].heights[ci] = min(cur_h, cur_h + (target_bed - cur_h) * w)
                                    self.tiles[ti].river_mask[ci] = max(self.tiles[ti].river_mask[ci], w)
                                    self.tiles[ti].wetness[ci] = max(self.tiles[ti].wetness[ci], min(Float32(1.0), w * Float32(1.3)))
                                    self.tiles[ti].exclusion_mask[ci] = max(self.tiles[ti].exclusion_mask[ci], w)

            var banks = List[Float32](length=len(water_pts), fill=Float32(0.0))
            var prof = _build_ribbon_profile(sp.half_width * Float32(0.92), Float32(0.18))
            var rmesh = sweep_profile_rmf_banked(
                water_pts, prof, banks, False, True, Vec3(0.0, 1.0, 0.0), 0.25, 0.25, True, 0xFFCC7733
            )
            if rmesh.vertex_count() > 0:
                river_parts.append(rmesh^)

        # Pass 2: Global road evaluation, bridge detection across tile seams & stamping
        for s_idx in range(len(splines.splines)):
            ref sp = splines.splines[s_idx]
            if sp.kind != SPLINE_KIND_ROAD or len(sp.control_points) < 2:
                continue
            var pts = sample_catmull_rom_polyline(sp.control_points, sp.subdivisions)
            if len(pts) < 2:
                continue
            combined.road_sample_count += len(pts)
            var is_bridge = List[Bool](length=len(pts), fill=False)
            var road_pts = List[Vec3](capacity=len(pts))
            for k in range(len(pts)):
                var ty = self.sample_height(pts[k].x, pts[k].z)
                var over_river = self.sample_river_mask(pts[k].x, pts[k].z) > Float32(0.25)
                var over_ravine = (pts[k].y - ty) > sp.bridge_clearance and abs(pts[k].y) > Float32(1.0e-4)
                is_bridge[k] = over_river or over_ravine
                road_pts.append(Vec3(pts[k].x, pts[k].y if over_ravine else (ty + Float32(0.08)), pts[k].z))

            var k = 0
            while k < len(road_pts):
                if is_bridge[k]:
                    var start_b = k
                    while k < len(road_pts) and is_bridge[k]:
                        k += 1
                    var end_b = k - 1
                    var a_idx = max(0, start_b - 1)
                    var b_idx = min(len(road_pts) - 1, end_b + 1)
                    var y_start = road_pts[a_idx].y
                    var y_end = road_pts[b_idx].y
                    var span_len = max(1, b_idx - a_idx)
                    var arch_pts = List[Vec3]()
                    for j in range(a_idx, b_idx + 1):
                        var u = Float32(j - a_idx) / Float32(span_len)
                        var arch = Float32(4.0) * u * (Float32(1.0) - u) * sp.bridge_clearance
                        var by = y_start + (y_end - y_start) * u + arch + Float32(0.35)
                        road_pts[j] = Vec3(road_pts[j].x, by, road_pts[j].z)
                        arch_pts.append(road_pts[j])
                    if len(arch_pts) >= 2:
                        var b_banks = List[Float32](length=len(arch_pts), fill=Float32(0.0))
                        var b_prof = _build_ribbon_profile(sp.half_width * Float32(1.05), Float32(0.45), Float32(0.85))
                        var bmesh = sweep_profile_rmf_banked(
                            arch_pts, b_prof, b_banks, False, True, Vec3(0.0, 1.0, 0.0), 0.3, 0.3, True, 0xFF888480
                        )
                        if bmesh.vertex_count() > 0:
                            bridge_parts.append(bmesh^)
                            combined.bridge_count += 1
                else:
                    k += 1

            var total_r = sp.half_width + sp.shoulder_width
            for seg in range(len(road_pts) - 1):
                var a = road_pts[seg]; var b = road_pts[seg + 1]
                combined.exclusion_zones.append(
                    BiomeExclusionZone.corridor_xz(a, b, sp.half_width + sp.shoulder_width * Float32(0.5))
                )
                if is_bridge[seg] and is_bridge[seg + 1]:
                    continue
                var tx0 = max(0, Int(floor((min(a.x, b.x) - total_r - self.origin.x) / tile_span)))
                var tx1 = min(self.tiles_x - 1, Int(floor((max(a.x, b.x) + total_r - self.origin.x) / tile_span)))
                var tz0 = max(0, Int(floor((min(a.z, b.z) - total_r - self.origin.z) / tile_span)))
                var tz1 = min(self.tiles_z - 1, Int(floor((max(a.z, b.z) + total_r - self.origin.z) / tile_span)))
                for tz in range(tz0, tz1 + 1):
                    for tx in range(tx0, tx1 + 1):
                        var ti = self.tile_index(tx, tz)
                        var core = self.tile_core
                        var cs = self.tiles[ti].cell_size
                        var ox = self.tiles[ti].origin.x
                        var oz = self.tiles[ti].origin.z
                        var ix0 = max(0, Int(floor((min(a.x, b.x) - total_r - ox) / cs)))
                        var ix1 = min(core, Int(ceil((max(a.x, b.x) + total_r - ox) / cs)))
                        var iz0 = max(0, Int(floor((min(a.z, b.z) - total_r - oz) / cs)))
                        var iz1 = min(core, Int(ceil((max(a.z, b.z) + total_r - oz) / cs)))
                        for cz in range(iz0, iz1 + 1):
                            var wz = oz + Float32(cz) * cs
                            for cx in range(ix0, ix1 + 1):
                                var wx = ox + Float32(cx) * cs
                                var dt = _closest_dist_to_segment_xz(wx, wz, a, b)
                                if dt[0] <= total_r:
                                    var target_y = a.y + (b.y - a.y) * dt[1] - Float32(0.05)
                                    var w = Float32(1.0) - _smoothstep(sp.half_width, total_r, dt[0])
                                    var ci = self.tiles[ti].core_idx(cx, cz)
                                    if self.tiles[ti].river_mask[ci] < Float32(0.2):
                                        self.tiles[ti].heights[ci] = self.tiles[ti].heights[ci] + (target_y - self.tiles[ti].heights[ci]) * w
                                        self.tiles[ti].road_mask[ci] = max(self.tiles[ti].road_mask[ci], w)
                                    self.tiles[ti].exclusion_mask[ci] = max(self.tiles[ti].exclusion_mask[ci], w)

            var r_banks = List[Float32](length=len(road_pts), fill=sp.bank_angle_rad)
            var r_prof = _build_ribbon_profile(sp.half_width, Float32(0.14))
            var rd_mesh = sweep_profile_rmf_banked(
                road_pts, r_prof, r_banks, False, True, Vec3(0.0, 1.0, 0.0), 0.3, 0.3, True, 0xFF666666
            )
            if rd_mesh.vertex_count() > 0:
                road_parts.append(rd_mesh^)

        _ = self.sync_tile_halos()
        for ti in range(len(self.tiles)):
            self.tiles[ti].compute_splat_weights_u24()
            self.tiles[ti].update_bounds()
        if len(road_parts) > 0:
            combined.road_mesh = merge(road_parts)
        if len(river_parts) > 0:
            combined.river_water_mesh = merge(river_parts)
        if len(bridge_parts) > 0:
            combined.bridge_mesh = merge(bridge_parts)
        return combined^


struct StreamedTerrainTileEntry(Copyable, Movable):
    """Live streamed static per-LOD CDLOD tile/block mesh + per-instance GPU morph `ShaderParamBlock` + optional AOI collider."""
    var tile_x: Int
    var tile_z: Int
    var span_tiles: Int
    var lod_level: Int
    var morph_factor: Float32
    var has_collider: Bool
    var mesh: NativeMesh
    var collider: HeightfieldCollider
    var morph_params: ShaderParamBlock

    def __init__(out self, tx: Int = 0, tz: Int = 0, lod: Int = 0, span: Int = 1, morph: Float32 = Float32(0.0)):
        self.tile_x = tx
        self.tile_z = tz
        self.span_tiles = max(1, span)
        self.lod_level = lod
        self.morph_factor = morph
        self.has_collider = False
        self.mesh = NativeMesh()
        self.collider = HeightfieldCollider()
        self.morph_params = make_cdlod_morph_params(morph)

    def __init__(out self, *, copy: Self):
        self.tile_x = copy.tile_x
        self.tile_z = copy.tile_z
        self.span_tiles = copy.span_tiles
        self.lod_level = copy.lod_level
        self.morph_factor = copy.morph_factor
        self.has_collider = copy.has_collider
        self.mesh = copy.mesh.copy()
        self.collider = copy.collider.copy()
        self.morph_params = copy.morph_params.copy()


struct PagedTerrainStreamer(Copyable, Movable):
    """Camera-driven CDLOD tile/block & AOI `HeightfieldCollider` streamer for `PagedTerrainAtlas`.
    Builds static per-LOD tile meshes once per LOD change and updates per-instance GPU ShaderIR
    `morph_params` uniforms on morph deltas without CPU mesh rebuilds."""
    var entries: List[StreamedTerrainTileEntry]
    var active_cdlod_nodes: List[CdlodNode]
    var last_camera_pos: Vec3
    var lod_range_base: Float32
    var collider_aoi_radius_m: Float32
    var tiles_streamed_in: Int
    var tiles_re_loded: Int
    var tiles_morphed: Int
    var tiles_culled: Int
    var cpu_mesh_rebuilds: Int
    var morph_uniform_updates: Int
    var active_collider_count: Int

    def __init__(
        out self,
        lod_range_base: Float32 = Float32(320.0),
        collider_aoi_radius_m: Float32 = Float32(256.0),
    ):
        self.entries = List[StreamedTerrainTileEntry]()
        self.active_cdlod_nodes = List[CdlodNode]()
        self.last_camera_pos = Vec3()
        self.lod_range_base = max(Float32(32.0), lod_range_base)
        self.collider_aoi_radius_m = max(Float32(32.0), collider_aoi_radius_m)
        self.tiles_streamed_in = 0
        self.tiles_re_loded = 0
        self.tiles_morphed = 0
        self.tiles_culled = 0
        self.cpu_mesh_rebuilds = 0
        self.morph_uniform_updates = 0
        self.active_collider_count = 0

    def __init__(out self, *, copy: Self):
        self.entries = copy.entries.copy()
        self.active_cdlod_nodes = copy.active_cdlod_nodes.copy()
        self.last_camera_pos = copy.last_camera_pos
        self.lod_range_base = copy.lod_range_base
        self.collider_aoi_radius_m = copy.collider_aoi_radius_m
        self.tiles_streamed_in = copy.tiles_streamed_in
        self.tiles_re_loded = copy.tiles_re_loded
        self.tiles_morphed = copy.tiles_morphed
        self.tiles_culled = copy.tiles_culled
        self.cpu_mesh_rebuilds = copy.cpu_mesh_rebuilds
        self.morph_uniform_updates = copy.morph_uniform_updates
        self.active_collider_count = copy.active_collider_count

    def _find_entry(self, tx: Int, tz: Int, span: Int = 1) -> Int:
        for i in range(len(self.entries)):
            if (
                self.entries[i].tile_x == tx
                and self.entries[i].tile_z == tz
                and self.entries[i].span_tiles == span
            ):
                return i
        return -1

    def update(
        mut self,
        atlas: PagedTerrainAtlas,
        camera_pos: Vec3,
        skirt_depth: Float32 = Float32(4.0),
        view_cull_radius_m: Float32 = Float32(0.0),
    ) -> Int:
        """Updates streamed static per-LOD CDLOD meshes, per-instance GPU morph uniforms, and AOI colliders."""
        self.last_camera_pos = camera_pos
        self.active_cdlod_nodes = atlas.select_cdlod_nodes(camera_pos, self.lod_range_base, Float32(0.7))
        var tile_span_m = Float32(atlas.tile_core) * atlas.cell_size
        var max_view_r = view_cull_radius_m if view_cull_radius_m > Float32(0.0) else (
            max(atlas.world_size_x_m(), atlas.world_size_z_m()) * Float32(2.0)
        )
        var keep_flags = List[Bool](length=len(self.entries), fill=False)

        for ni in range(len(self.active_cdlod_nodes)):
            var nd = self.active_cdlod_nodes[ni]
            var tx1 = min(atlas.tiles_x, nd.tile_x + nd.span_tiles)
            var tz1 = min(atlas.tiles_z, nd.tile_z + nd.span_tiles)
            var eff_span = max(1, max(tx1 - nd.tile_x, tz1 - nd.tile_z))
            var block_cx = (nd.min_x + nd.max_x) * Float32(0.5)
            var block_cz = (nd.min_z + nd.max_z) * Float32(0.5)
            var block_half_r = Float32(eff_span) * tile_span_m * Float32(0.75)
            var dx = block_cx - camera_pos.x
            var dz = block_cz - camera_pos.z
            var dist_xz = sqrt(dx * dx + dz * dz)
            if dist_xz > max_view_r + block_half_r:
                continue

            var want_collider = eff_span == 1 and dist_xz <= (self.collider_aoi_radius_m + tile_span_m * Float32(0.75))
            var block_span_m = Float32(eff_span) * tile_span_m
            var lod_step_m = atlas.cell_size * Float32(1 << min(5, max(0, nd.lod_level)))
            var eidx = self._find_entry(nd.tile_x, nd.tile_z, nd.span_tiles)
            if eidx < 0:
                var ent = StreamedTerrainTileEntry(nd.tile_x, nd.tile_z, nd.lod_level, nd.span_tiles, nd.morph_factor)
                # Build STATIC per-LOD mesh (`morph_factor=0.0`); vertex shader applies `morph_params[0]`.
                ent.mesh = atlas.build_block_lod_mesh(
                    nd.tile_x, nd.tile_z, nd.span_tiles, nd.lod_level, Float32(0.0), skirt_depth
                )
                ent.morph_params = make_cdlod_morph_params(nd.morph_factor, block_span_m, lod_step_m)
                if want_collider:
                    ent.collider = atlas.tiles[atlas.tile_index(nd.tile_x, nd.tile_z)].to_heightfield_collider()
                    ent.has_collider = True
                self.entries.append(ent^)
                keep_flags.append(True)
                self.tiles_streamed_in += 1
                self.cpu_mesh_rebuilds += 1
            else:
                keep_flags[eidx] = True
                var lod_changed = self.entries[eidx].lod_level != nd.lod_level
                var morph_changed = abs(self.entries[eidx].morph_factor - nd.morph_factor) > Float32(0.005)
                if lod_changed:
                    self.entries[eidx].lod_level = nd.lod_level
                    self.entries[eidx].morph_factor = nd.morph_factor
                    self.entries[eidx].mesh = atlas.build_block_lod_mesh(
                        nd.tile_x, nd.tile_z, nd.span_tiles, nd.lod_level, Float32(0.0), skirt_depth
                    )
                    self.entries[eidx].morph_params = make_cdlod_morph_params(nd.morph_factor, block_span_m, lod_step_m)
                    self.tiles_re_loded += 1
                    self.cpu_mesh_rebuilds += 1
                elif morph_changed:
                    # GPU ShaderIR vertex-WPO morph update ONLY: zero CPU NativeMesh rebuild!
                    self.entries[eidx].morph_factor = nd.morph_factor
                    if len(self.entries[eidx].morph_params.values) > 0:
                        self.entries[eidx].morph_params.values[0] = max(Float32(0.0), min(Float32(1.0), nd.morph_factor))
                    else:
                        self.entries[eidx].morph_params = make_cdlod_morph_params(nd.morph_factor, block_span_m, lod_step_m)
                    self.tiles_morphed += 1
                    self.morph_uniform_updates += 1
                if want_collider and not self.entries[eidx].has_collider:
                    self.entries[eidx].collider = atlas.tiles[atlas.tile_index(nd.tile_x, nd.tile_z)].to_heightfield_collider()
                    self.entries[eidx].has_collider = True
                elif not want_collider and self.entries[eidx].has_collider:
                    self.entries[eidx].collider = HeightfieldCollider()
                    self.entries[eidx].has_collider = False

        # Evict culled tiles/blocks outside `view_cull_radius_m` or replaced by finer/coarser spans
        var kept = List[StreamedTerrainTileEntry](capacity=len(self.entries))
        var col_cnt = 0
        for i in range(len(self.entries)):
            if keep_flags[i]:
                if self.entries[i].has_collider:
                    col_cnt += 1
                kept.append(self.entries[i].copy())
            else:
                self.tiles_culled += 1
        self.entries = kept^
        self.active_collider_count = col_cnt
        return len(self.entries)

    def build_combined_mesh(self) -> NativeMesh:
        if len(self.entries) == 0:
            return NativeMesh()
        var parts = List[NativeMesh](capacity=len(self.entries))
        for i in range(len(self.entries)):
            parts.append(self.entries[i].mesh.copy())
        return merge(parts)

