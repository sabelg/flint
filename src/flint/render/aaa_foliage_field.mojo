"""Pure-Mojo 1.2 GPU Living Landscapes: 500K Indirect Grass Field, Coherent Wind, Trampling & Normal-Blended Decals (`aaa_foliage_field.mojo`).

Implements:
  1. Toroidal GPU grass/meadow field (`FoliageFieldConfig`, `FoliageCluster`, `FoliageInstanceGpu`,
     `FoliageIndirectDrawCmd`, `FoliageFieldSystem`) scaling deterministically up to `500,000`
     indirect grass blades (`LOD 0`: 7-vert arched blade; `LOD 1`: 3-vert triangle blade).
  2. Coherent traveling-gust `WindFieldState` + up to `16` dynamic world-space `TrampleStamp`s
     with exact analytic current-vs-previous-frame 3D motion vectors for zero-ghosting FlintTSR v3.
  3. Pure-Mojo SPIR-V compute culler (`foliage_cull_indirect_compute_shader`) and forward-deferred
     procedural blade vertex/fragment shaders (`foliage_forward_vertex_shader`, `foliage_forward_fragment_shader`)
     authored with `ShaderDsl`.
  4. Clustered normal-blended & emissive deferred decal descriptors (`DecalNormalBlendDesc`,
     `DecalClusterTable`, `eval_rnm_normal_blend`, `build_decal_cluster_table`) extending
     `GpuDecalVolume` (`material_graph.mojo`).
"""
from std.collections import List
from std.math import abs, floor, isfinite, max, min, sqrt
from std.memory import bitcast
from flint.core.detmath import PI, det_cos, det_sin
from flint.core.math import Quat, Vec2, Vec3
from flint.core.rng import DetRng
from flint.core.transform import trs
from flint.physics.shapes_v5 import HeightfieldCollider
from flint.procedural.noise import simplex2d
from flint.procedural.shapes import HeightFn
from flint.procedural.terrain_graph import TerrainField
from flint.render.aaa_clustered_lights import (
    AAA_CLUSTER_COUNTS_BASE,
    AAA_CLUSTER_INDICES_BASE,
    AAA_CLUSTER_LIGHTS_BASE,
    AAA_CLUSTER_LIGHT_WORDS,
    AAA_CLUSTER_X,
    AAA_CLUSTER_Y,
    AAA_CLUSTER_Z,
    AAA_DECAL_CLUSTER_ID_WORDS_PER_CELL,
    AAA_DECAL_CLUSTER_MAX_PER_CELL,
    AAA_LIGHT_SPOT,
    AAA_MAX_LIGHTS_PER_CLUSTER,
    AAA_TOTAL_CLUSTERS,
)
from flint.render.aaa_npr_cel import (
    AAA_CEL_ENTRY_WORDS,
    AAA_GLOBALS_CEL_COUNT_WORD,
    AAA_GLOBALS_CEL_TABLE_WORD,
    AAA_MAX_CEL_MATERIALS,
)
from flint.render.aaa_sky_atmosphere import emit_oct_encode_normal_spv
from flint.render.aaa_visbuffer import AAA_PUSH_WORDS
from flint.render.aaa_vsm import emit_vsm_pcss_shadow
from flint.render.material_graph import (
    AAA_MAX_DECALS,
    BINDLESS_SLOT_NONE,
    DECAL_BLEND_ALBEDO,
    DECAL_BLEND_NORMAL,
    DECAL_BLEND_ROUGHNESS,
    GPU_DECAL_VOLUME_WORDS,
    GpuDecalVolume,
)
from flint.render.shader_dsl import (
    BufferRef,
    GpuF32,
    GpuU32,
    GpuVec3,
    ShaderDsl,
    clamp_f,
    cos_f,
    dot,
    max_f,
    min_f,
    mix_vec3,
    pow_f,
    select_f,
    sin_f,
    sqrt_f,
)
from flint.render.spirv import (
    MODEL_FRAGMENT,
    MODEL_GL_COMPUTE,
    MODEL_VERTEX,
    OP_LOAD,
    OP_STORE,
    STORAGE_INPUT,
    STORAGE_OUTPUT,
    emit,
)

# ============================================================================
# 1. Constants & Dedicated Non-Colliding Foliage Descriptor Layout
# ============================================================================

comptime FOLIAGE_MAX_BLADES: Int = 500_000
comptime FOLIAGE_MAX_TRAMPLE_STAMPS: Int = 16
# Live Wind-Mirror SSBO metadata & packed 16x16 `(vx, vz)` f16x2 grid inside `ring_globals`
# (`[626..631]` metadata: +0 enabled_u32, +1 origin_x, +2 origin_z, +3 inv_extent, +4 dim_u32, +5 data_word_off)
comptime AAA_GLOBALS_WIND_MIRROR_WORD: Int = 626
comptime AAA_GLOBALS_WIND_MIRROR_DATA_WORD: Int = 3040
comptime AAA_WIND_MIRROR_MAX_DIM: Int = 16
comptime FOLIAGE_INSTANCE_WORDS: Int = 8       # 32 B per GPU grass blade descriptor
comptime FOLIAGE_WIND_WORDS: Int = 12          # 48 B wind + gust uniform block
comptime FOLIAGE_TRAMPLE_WORDS: Int = 8        # 32 B per dynamic entity trample stamp
comptime FOLIAGE_INDIRECT_CMD_WORDS: Int = 5   # 20 B = VkDrawIndexedIndirectCommand

# Dedicated foliage descriptor set bindings (zero collision with main scene Set 0 buffers!)
# Matches `vk.create_aaa_layouts(FOLIAGE_STORAGE_COUNT=8, FOLIAGE_SAMPLER_COUNT=1, ...)` (#015):
#   0..7 = Storage Buffers, 8 = Combined Image Sampler (`vsm_img`).
comptime FOLIAGE_STORAGE_COUNT: Int = 8
comptime FOLIAGE_SAMPLER_COUNT: Int = 1
comptime BIND_FOLIAGE_BLADES: Int = 0          # Candidate `FoliageInstanceGpu` SSBO (8 words/blade)
comptime BIND_FOLIAGE_INDIRECT: Int = 1        # [0..4] LOD0 indirect cmd, [5..9] LOD1 indirect cmd
comptime BIND_FOLIAGE_VISIBLE: Int = 2         # Compacted 32-bit visible blade IDs (full 32-bit, >= 500K)
comptime BIND_FOLIAGE_TRAMPLES: Int = 3        # [0] stamp count, [1..] 8-word `TrampleStamp` structs
comptime BIND_FOLIAGE_GLOBALS: Int = 4         # Bound to `ring_globals[cur_slot]` (camera/sun/wind/SH9)
comptime BIND_FOLIAGE_HDR_OUT: Int = 5         # Bound to `buf_hdr_out` (forward-deferred HDR+Z+Vel+N)
comptime BIND_FOLIAGE_VSM_TABLE: Int = 6       # Bound to `sota_shadow_gpu.buf` (128x128 VSM page table)
comptime BIND_FOLIAGE_CLUSTERS: Int = 7        # Bound to `ring_clusters[cur_slot]` (clustered punctual lights, #015)
comptime BIND_FOLIAGE_VSM_ATLAS: Int = 8       # Bound to `vsm_img` physical 2048x2048 shadow atlas sampler

# Dedicated non-colliding `AaaCelParams` table slot base for stylized foliage (`species >= 3`):
# character skin/hair/cloth occupy slots `0..2`; foliage cel entries start at slot `3` (#015).
comptime FOLIAGE_CEL_SLOT_BASE: Int = 3


@always_inline
def foliage_cel_table_slot(species_id: Int, cel_count: Int) -> Int:
    """Maps foliage `species_id >= 3` to non-colliding `AaaCelParams` table slots `>= FOLIAGE_CEL_SLOT_BASE`
    so stylized foliage never aliases character skin/hair/cloth cel slots `0..2` (#015).
    Returns `-1` when `species_id < 3` or no foliage cel slot (`cel_count <= FOLIAGE_CEL_SLOT_BASE`) is authored."""
    if species_id < 3 or cel_count <= FOLIAGE_CEL_SLOT_BASE:
        return -1
    var slot = FOLIAGE_CEL_SLOT_BASE + (species_id - 3)
    return min(slot, cel_count - 1)

comptime FOLIAGE_LOD0_VERTS: Int = 7           # 3 tapered left/right pairs + pointed tip
comptime FOLIAGE_LOD0_INDICES: Int = 15        # 5 triangles
comptime FOLIAGE_LOD1_VERTS: Int = 3           # 1 distant triangle blade
comptime FOLIAGE_LOD1_INDICES: Int = 3         # 1 triangle

comptime DECAL_BLEND_EMISSIVE: UInt16 = 1 << 4
comptime DECAL_NORMAL_BLEND_WORDS: Int = GPU_DECAL_VOLUME_WORDS + 4  # 28 words (112 B)
comptime DECAL_CLUSTER_GRID_X: Int = 16
comptime DECAL_CLUSTER_GRID_Y: Int = 9
comptime DECAL_CLUSTER_GRID_Z: Int = 24
comptime DECAL_CLUSTER_MAX_PER_CELL: Int = 16


@always_inline
def _clamp_f32(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if not isfinite(v):
        return lo
    return max(lo, min(hi, v))


@always_inline
def _smoothstep(edge0: Float32, edge1: Float32, x: Float32) -> Float32:
    var span = edge1 - edge0
    if abs(span) < Float32(1e-6):
        return Float32(1.0) if x >= edge1 else Float32(0.0)
    var t = _clamp_f32((x - edge0) / span, Float32(0.0), Float32(1.0))
    return t * t * (Float32(3.0) - Float32(2.0) * t)


@always_inline
def _safe_unit_v3(v: Vec3, fallback: Vec3 = Vec3(0.0, 1.0, 0.0)) -> Vec3:
    if not (isfinite(v.x) and isfinite(v.y) and isfinite(v.z)):
        return fallback
    var l2 = v.length_squared()
    if not isfinite(l2) or l2 < Float32(1e-12):
        return fallback
    return v * (Float32(1.0) / sqrt(l2))


@always_inline
def _safe_unit_v2(v: Vec2, fallback: Vec2 = Vec2(1.0, 0.0)) -> Vec2:
    if not (isfinite(v.x) and isfinite(v.y)):
        return fallback
    var l2 = v.x * v.x + v.y * v.y
    if not isfinite(l2) or l2 < Float32(1e-12):
        return fallback
    var inv = Float32(1.0) / sqrt(l2)
    return Vec2(v.x * inv, v.y * inv)


@always_inline
def _hash_cell_u64(cx: Int, cz: Int, seed: UInt32) -> UInt64:
    var h = UInt64(seed) * UInt64(0x9E3779B97F4A7C15)
    h ^= UInt64(cx) * UInt64(0xBF58476D1CE4E5B9)
    h ^= UInt64(cz) * UInt64(0x94D049BB133111EB)
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    return h


# ============================================================================
# 2. Core Foliage Field, Wind, Trample & Indirect Draw Types
# ============================================================================

@fieldwise_init
struct FoliageFieldConfig(Copyable, Movable):
    """Configuration for camera-centered toroidal indirect GPU grass/meadow fields."""
    var max_blades: Int
    var field_radius_m: Float32
    var cell_size_m: Float32
    var blades_per_cell: Int
    var blade_height_min: Float32
    var blade_height_max: Float32
    var blade_width_min: Float32
    var blade_width_max: Float32
    var lod0_dist_m: Float32
    var lod1_dist_m: Float32
    var fade_end_m: Float32
    var material_id: UInt32
    var seed: UInt32

    @staticmethod
    def default_meadow(max_blades: Int = FOLIAGE_MAX_BLADES) -> Self:
        return Self(
            max_blades=max(1, min(FOLIAGE_MAX_BLADES, max_blades)),
            field_radius_m=Float32(48.0),
            cell_size_m=Float32(2.0),
            blades_per_cell=64,
            blade_height_min=Float32(0.28),
            blade_height_max=Float32(0.68),
            blade_width_min=Float32(0.025),
            blade_width_max=Float32(0.055),
            lod0_dist_m=Float32(22.0),
            lod1_dist_m=Float32(42.0),
            fade_end_m=Float32(48.0),
            material_id=UInt32(0),
            seed=UInt32(202607),
        )


@fieldwise_init
struct FoliageCluster(Copyable, Movable):
    """World-snapped toroidal cell cluster with tight AABB, LOD tier, and blade slice."""
    var cell_x: Int
    var cell_z: Int
    var aabb_min: Vec3
    var aabb_max: Vec3
    var lod_level: Int       # 0 = 7-vert arched, 1 = 3-vert tri, 2 = culled
    var blade_offset: Int
    var blade_count: Int
    var visible: Bool


@fieldwise_init
struct FoliageInstanceGpu(Copyable, ImplicitlyCopyable, Movable):
    """Compact 32-byte (`8 x UInt32`) GPU blade descriptor packed for VisBuffer indirect draws."""
    var pos: Vec3
    var yaw_rad: Float32
    var height: Float32
    var width: Float32
    var bend_stiffness: Float32
    var packed_tint_flags: UInt32

    @staticmethod
    def pack_tint_flags(rgb: Vec3, species_id: Int = 0, lod_level: Int = 0) -> UInt32:
        var r8 = UInt32(Int(_clamp_f32(rgb.x, Float32(0.0), Float32(1.0)) * Float32(255.0) + Float32(0.5)))
        var g8 = UInt32(Int(_clamp_f32(rgb.y, Float32(0.0), Float32(1.0)) * Float32(255.0) + Float32(0.5)))
        var b8 = UInt32(Int(_clamp_f32(rgb.z, Float32(0.0), Float32(1.0)) * Float32(255.0) + Float32(0.5)))
        var flags = (UInt32(species_id & 0x3F) << UInt32(2)) | UInt32(lod_level & 0x3)
        return r8 | (g8 << UInt32(8)) | (b8 << UInt32(16)) | (flags << UInt32(24))

    def unpack_tint_rgb(self) -> Vec3:
        var inv = Float32(1.0 / 255.0)
        return Vec3(
            Float32(self.packed_tint_flags & UInt32(0xFF)) * inv,
            Float32((self.packed_tint_flags >> UInt32(8)) & UInt32(0xFF)) * inv,
            Float32((self.packed_tint_flags >> UInt32(16)) & UInt32(0xFF)) * inv,
        )

    def unpack_species_id(self) -> Int:
        return Int((self.packed_tint_flags >> UInt32(26)) & UInt32(0x3F))

    def pack_words(self) -> List[UInt32]:
        var out = List[UInt32](capacity=FOLIAGE_INSTANCE_WORDS)
        out.append(bitcast[DType.uint32](self.pos.x))
        out.append(bitcast[DType.uint32](self.pos.y))
        out.append(bitcast[DType.uint32](self.pos.z))
        out.append(bitcast[DType.uint32](self.yaw_rad))
        out.append(bitcast[DType.uint32](self.height))
        out.append(bitcast[DType.uint32](self.width))
        out.append(bitcast[DType.uint32](self.bend_stiffness))
        out.append(self.packed_tint_flags)
        return out^

    @staticmethod
    def unpack_words(words: List[UInt32], offset: Int = 0) -> Self:
        return Self(
            pos=Vec3(
                bitcast[DType.float32](words[offset + 0]),
                bitcast[DType.float32](words[offset + 1]),
                bitcast[DType.float32](words[offset + 2]),
            ),
            yaw_rad=bitcast[DType.float32](words[offset + 3]),
            height=bitcast[DType.float32](words[offset + 4]),
            width=bitcast[DType.float32](words[offset + 5]),
            bend_stiffness=bitcast[DType.float32](words[offset + 6]),
            packed_tint_flags=words[offset + 7],
        )


@fieldwise_init
struct WindFieldState(Copyable, Movable):
    """Coherent scrolling-gust wind field storing both current & previous frame time for TSR motion vectors."""
    var direction_xz: Vec2
    var speed_mps: Float32
    var gust_strength: Float32
    var gust_frequency_hz: Float32
    var gust_wavelength_m: Float32
    var turbulence: Float32
    var time_s: Float32
    var prev_time_s: Float32

    @staticmethod
    def breezy(direction_xz: Vec2 = Vec2(0.8660254, 0.5), speed_mps: Float32 = 4.5) -> Self:
        return Self(
            direction_xz=_safe_unit_v2(direction_xz, Vec2(1.0, 0.0)),
            speed_mps=max(Float32(0.0), speed_mps),
            gust_strength=Float32(0.55),
            gust_frequency_hz=Float32(0.85),
            gust_wavelength_m=Float32(11.0),
            turbulence=Float32(0.28),
            time_s=Float32(0.0),
            prev_time_s=Float32(0.0),
        )

    def advance(mut self, dt_s: Float32):
        self.prev_time_s = self.time_s
        var safe_dt = dt_s if (isfinite(dt_s) and dt_s >= Float32(0.0)) else Float32(0.0)
        self.time_s += safe_dt

    def pack_words(self) -> List[UInt32]:
        var dir = _safe_unit_v2(self.direction_xz, Vec2(1.0, 0.0))
        var out = List[UInt32](capacity=FOLIAGE_WIND_WORDS)
        out.append(bitcast[DType.uint32](dir.x))
        out.append(bitcast[DType.uint32](dir.y))
        out.append(bitcast[DType.uint32](self.speed_mps))
        out.append(bitcast[DType.uint32](self.gust_strength))
        out.append(bitcast[DType.uint32](self.gust_frequency_hz))
        out.append(bitcast[DType.uint32](max(Float32(0.25), self.gust_wavelength_m)))
        out.append(bitcast[DType.uint32](self.turbulence))
        out.append(bitcast[DType.uint32](self.time_s))
        out.append(bitcast[DType.uint32](self.prev_time_s))
        out.append(UInt32(0))
        out.append(UInt32(0))
        out.append(UInt32(0))
        return out^


@fieldwise_init
struct TrampleStamp(Copyable, ImplicitlyCopyable, Movable):
    """Dynamic world-space sphere/capsule trample deformer (feet, wheels, impacts)."""
    var center: Vec3
    var radius: Float32
    var strength: Float32
    var velocity_xz: Vec2
    var decay_s: Float32

    @staticmethod
    def make(
        center: Vec3,
        radius: Float32 = 1.25,
        strength: Float32 = 0.85,
        velocity_xz: Vec2 = Vec2(0.0, 0.0),
        decay_s: Float32 = 2.0,
    ) -> Self:
        return Self(
            center=center,
            radius=max(Float32(0.05), radius),
            strength=_clamp_f32(strength, Float32(0.0), Float32(1.0)),
            velocity_xz=velocity_xz,
            decay_s=max(Float32(0.05), decay_s),
        )

    def pack_words(self) -> List[UInt32]:
        """Canonical 8-word GPU `TrampleStamp` layout (`+4/+5 = velocity_xz`, `+6 = strength`, `+7 = decay_s`),
        1:1 aligned with `FoliageFieldSystem.pack_tramples_words` and `emit_foliage_trample_wpo_dsl` (#015)."""
        var out = List[UInt32](capacity=FOLIAGE_TRAMPLE_WORDS)
        out.append(bitcast[DType.uint32](self.center.x))
        out.append(bitcast[DType.uint32](self.center.y))
        out.append(bitcast[DType.uint32](self.center.z))
        out.append(bitcast[DType.uint32](self.radius))
        out.append(bitcast[DType.uint32](self.velocity_xz.x))
        out.append(bitcast[DType.uint32](self.velocity_xz.y))
        out.append(bitcast[DType.uint32](self.strength))
        out.append(bitcast[DType.uint32](self.decay_s))
        return out^


@fieldwise_init
struct FoliageIndirectDrawCmd(Copyable, ImplicitlyCopyable, Movable):
    """Exact 20-byte Vulkan `VkDrawIndexedIndirectCommand` layout."""
    var index_count: UInt32
    var instance_count: UInt32
    var first_index: UInt32
    var vertex_offset: Int32
    var first_instance: UInt32

    def pack_words(self) -> List[UInt32]:
        var out = List[UInt32](capacity=FOLIAGE_INDIRECT_CMD_WORDS)
        out.append(self.index_count)
        out.append(self.instance_count)
        out.append(self.first_index)
        out.append(bitcast[DType.uint32](self.vertex_offset))
        out.append(self.first_instance)
        return out^


def build_lod0_blade_indices() -> List[UInt32]:
    """Returns 15 triangle indices for the 7-vertex arched LOD 0 grass blade (verts 0..6)."""
    return [
        UInt32(0), UInt32(1), UInt32(2),
        UInt32(2), UInt32(1), UInt32(3),
        UInt32(2), UInt32(3), UInt32(4),
        UInt32(4), UInt32(3), UInt32(5),
        UInt32(4), UInt32(5), UInt32(6),
    ]


def build_lod1_blade_indices() -> List[UInt32]:
    """Returns 3 triangle indices for the 3-vertex distant LOD 1 grass blade."""
    return [UInt32(0), UInt32(1), UInt32(2)]


# ============================================================================
# 3. Analytic Wind + Trampling Evaluator & Motion Vectors (CPU Mirror of GPU)
# ============================================================================

def eval_blade_wind_offset(
    base_pos: Vec3,
    height_frac: Float32,
    bend_stiffness: Float32,
    wind: WindFieldState,
    time_s: Float32,
    stamps: List[TrampleStamp],
) -> Vec3:
    """Evaluates coherent gusting wind wave + dynamic trample displacement at `(base_pos, height_frac, time_s)`.

    Matches `emit_foliage_wind_wpo_dsl` analytically so CPU physics/tests and GPU vertex shading
    produce identical root-pinned (`height_frac == 0 => Vec3(0,0,0)`) deformation and TSR motion vectors.
    """
    var h = _clamp_f32(height_frac, Float32(0.0), Float32(1.0))
    if h <= Float32(1e-6):
        return Vec3(0.0, 0.0, 0.0)

    var w_bend = h * h  # Quadratic cantilever bend keeps root fixed to ground
    var flex = Float32(1.0) / max(Float32(0.25), bend_stiffness)
    var dir = _safe_unit_v2(wind.direction_xz, Vec2(1.0, 0.0))
    var perp = Vec2(-dir.y, dir.x)
    var inv_wl = (Float32(2.0) * PI) / max(Float32(0.25), wind.gust_wavelength_m)
    var omega = (Float32(2.0) * PI) * max(Float32(0.01), wind.gust_frequency_hz)

    var proj = base_pos.x * dir.x + base_pos.z * dir.y
    var cross_proj = base_pos.x * perp.x + base_pos.z * perp.y

    # Primary coherent traveling gust wave along wind direction
    var phase1 = proj * inv_wl - time_s * omega
    var gust = Float32(0.5) + Float32(0.5) * det_sin(phase1)
    # Secondary high-frequency flutter + perpendicular swirl
    var phase2 = proj * (inv_wl * Float32(2.35)) + cross_proj * (inv_wl * Float32(1.15)) - time_s * (omega * Float32(2.4))
    var flutter = det_sin(phase2) * wind.turbulence
    var sway_perp = det_cos(phase2 * Float32(0.73)) * wind.turbulence * Float32(0.35)

    var speed_scale = max(Float32(0.0), wind.speed_mps) * Float32(0.055) * flex
    var push = speed_scale * (Float32(0.35) + wind.gust_strength * gust + flutter * Float32(0.45))
    var dx = (dir.x * push + perp.x * (speed_scale * sway_perp)) * w_bend
    var dz = (dir.y * push + perp.y * (speed_scale * sway_perp)) * w_bend
    var horiz_len = sqrt(dx * dx + dz * dz)
    # Approximate arc-length preservation (blade tips dip slightly as they lean)
    var dy = -min(Float32(0.65), horiz_len * Float32(0.45)) * w_bend

    # Dynamic world-space trample stamps (feet, vehicles, impacts)
    var n_stamps = min(len(stamps), FOLIAGE_MAX_TRAMPLE_STAMPS)
    for si in range(n_stamps):
        ref st = stamps[si]
        var rel_x = base_pos.x - st.center.x
        var rel_y = base_pos.y - st.center.y
        var rel_z = base_pos.z - st.center.z
        var d2 = rel_x * rel_x + rel_y * rel_y + rel_z * rel_z
        var r = max(Float32(0.05), st.radius)
        if d2 < r * r:
            var dist = sqrt(max(Float32(0.0), d2))
            var falloff = (Float32(1.0) - _smoothstep(Float32(0.0), r, dist)) * _clamp_f32(st.strength, Float32(0.0), Float32(1.0))
            var push_dir = _safe_unit_v2(Vec2(rel_x + st.velocity_xz.x * Float32(0.35), rel_z + st.velocity_xz.y * Float32(0.35)), dir)
            var bend_amt = falloff * r * Float32(0.48) * h
            dx += push_dir.x * bend_amt
            dz += push_dir.y * bend_amt
            dy -= falloff * Float32(0.42) * h

    return Vec3(dx, dy, dz)


def eval_blade_motion_vector(
    base_pos: Vec3,
    height_frac: Float32,
    bend_stiffness: Float32,
    wind: WindFieldState,
    cur_stamps: List[TrampleStamp],
    prev_stamps: List[TrampleStamp],
) -> Vec3:
    """Computes exact analytic 3D world motion vector `offset(cur) - offset(prev)` for TSR stability."""
    var cur = eval_blade_wind_offset(base_pos, height_frac, bend_stiffness, wind, wind.time_s, cur_stamps)
    var prev = eval_blade_wind_offset(base_pos, height_frac, bend_stiffness, wind, wind.prev_time_s, prev_stamps)
    return cur - prev


# ============================================================================
# 4. Deterministic Toroidal Cluster Generator & Indirect Draw Dispatcher
# ============================================================================

struct FoliageFieldDispatch(Copyable, Movable):
    """Per-frame culled cluster list, LOD 0/1 GPU blade instances, and indirect draw commands."""
    var clusters: List[FoliageCluster]
    var lod0_instances: List[FoliageInstanceGpu]
    var lod1_instances: List[FoliageInstanceGpu]
    var lod0_cmd: FoliageIndirectDrawCmd
    var lod1_cmd: FoliageIndirectDrawCmd
    var total_visible_blades: Int

    def __init__(out self):
        self.clusters = List[FoliageCluster]()
        self.lod0_instances = List[FoliageInstanceGpu]()
        self.lod1_instances = List[FoliageInstanceGpu]()
        self.lod0_cmd = FoliageIndirectDrawCmd(UInt32(FOLIAGE_LOD0_INDICES), UInt32(0), UInt32(0), Int32(0), UInt32(0))
        self.lod1_cmd = FoliageIndirectDrawCmd(UInt32(FOLIAGE_LOD1_INDICES), UInt32(0), UInt32(0), Int32(0), UInt32(0))
        self.total_visible_blades = 0

    def pack_instance_words(self) -> List[UInt32]:
        """Packs `[LOD0..., LOD1...]` into a contiguous `8`-word/instance SSBO payload."""
        var total = len(self.lod0_instances) + len(self.lod1_instances)
        var out = List[UInt32](capacity=total * FOLIAGE_INSTANCE_WORDS)
        for i in range(len(self.lod0_instances)):
            var w = self.lod0_instances[i].pack_words()
            for k in range(FOLIAGE_INSTANCE_WORDS):
                out.append(w[k])
        for i in range(len(self.lod1_instances)):
            var w = self.lod1_instances[i].pack_words()
            for k in range(FOLIAGE_INSTANCE_WORDS):
                out.append(w[k])
        return out^

    def pack_indirect_words(self) -> List[UInt32]:
        """Packs `[lod0_cmd, lod1_cmd]` (`10 x UInt32`) for `vkCmdDrawIndexedIndirect`."""
        var out = List[UInt32](capacity=FOLIAGE_INDIRECT_CMD_WORDS * 2)
        var w0 = self.lod0_cmd.pack_words()
        var w1 = self.lod1_cmd.pack_words()
        for k in range(FOLIAGE_INDIRECT_CMD_WORDS):
            out.append(w0[k])
        for k in range(FOLIAGE_INDIRECT_CMD_WORDS):
            out.append(w1[k])
        return out^


struct FoliageFieldSystem(Copyable, Movable):
    """Stateful GPU living meadow controller managing wind, trampling, multi-species scatter, and indirect dispatch."""
    var config: FoliageFieldConfig
    var wind: WindFieldState
    var trample_stamps: List[TrampleStamp]
    var prev_trample_stamps: List[TrampleStamp]
    var species_weights: List[Float32]

    def __init__(out self, config: FoliageFieldConfig = FoliageFieldConfig.default_meadow()):
        self.config = config.copy()
        self.wind = WindFieldState.breezy()
        self.trample_stamps = List[TrampleStamp](capacity=FOLIAGE_MAX_TRAMPLE_STAMPS)
        self.prev_trample_stamps = List[TrampleStamp](capacity=FOLIAGE_MAX_TRAMPLE_STAMPS)
        # Default multi-species meadow mix: 0 = meadow grass (65%), 1 = broad fern (20%), 2 = golden reed (15%)
        self.species_weights = [Float32(0.65), Float32(0.20), Float32(0.15)]

    def set_species_weights(mut self, weights: List[Float32]):
        """Configures deterministic multi-species scatter weights (e.g. `[grass, fern, reed, cel]`)."""
        self.species_weights = weights.copy()

    def step_wind(mut self, dt_s: Float32):
        """Advances wind clock and snapshots previous-frame trample stamps for analytic motion vectors."""
        self.prev_trample_stamps = self.trample_stamps.copy()
        self.wind.advance(dt_s)

    def clear_trample_stamps(mut self):
        self.trample_stamps.clear()

    def push_trample_stamp(mut self, stamp: TrampleStamp) -> Bool:
        if len(self.trample_stamps) >= FOLIAGE_MAX_TRAMPLE_STAMPS:
            return False
        self.trample_stamps.append(stamp)
        return True

    def eval_motion_vector(self, base_pos: Vec3, height_frac: Float32, bend_stiffness: Float32) -> Vec3:
        return eval_blade_motion_vector(
            base_pos, height_frac, bend_stiffness, self.wind, self.trample_stamps, self.prev_trample_stamps
        )

    def generate_and_cull(
        self,
        cam_pos: Vec3,
        cam_fwd: Vec3 = Vec3(0.0, 0.0, 1.0),
        frustum_cos_limit: Float32 = -1.0,
        terrain_height_y: Float32 = 0.0,
        density_threshold: Float32 = 0.0,
        species_weights: List[Float32] = List[Float32](),
    ) -> FoliageFieldDispatch:
        """Deterministically populates toroidal cells around `cam_pos`, frustum/LOD-culls, scatters
        multi-species botanical weights (`species_weights`), and emits indirect draws."""
        var disp = FoliageFieldDispatch()
        var cell = max(Float32(0.25), self.config.cell_size_m)
        var radius = max(cell, self.config.field_radius_m)
        var max_blades = max(1, min(FOLIAGE_MAX_BLADES, self.config.max_blades))
        var per_cell = max(1, self.config.blades_per_cell)

        # Build normalized multi-species scatter CDF
        var eff_weights = species_weights.copy() if len(species_weights) > 0 else self.species_weights.copy()
        var sp_cdf = List[Float32](capacity=len(eff_weights))
        var w_sum = Float32(0.0)
        for wi in range(len(eff_weights)):
            var wv = max(Float32(0.0), eff_weights[wi])
            w_sum += wv
            sp_cdf.append(w_sum)
        if w_sum > Float32(1e-6):
            var inv_wsum = Float32(1.0) / w_sum
            for wi in range(len(sp_cdf)):
                sp_cdf[wi] *= inv_wsum
        else:
            sp_cdf.clear()
            sp_cdf.append(Float32(1.0))

        var cam_cx = Int(floor(Float64(cam_pos.x) / Float64(cell)))
        var cam_cz = Int(floor(Float64(cam_pos.z) / Float64(cell)))
        var grid_r = Int(floor(Float64(radius) / Float64(cell))) + 1
        var fwd_xz = _safe_unit_v2(Vec2(cam_fwd.x, cam_fwd.z), Vec2(0.0, 1.0))
        var half_cell_diag = cell * Float32(0.70710678)
        var fade_end = max(self.config.lod1_dist_m, self.config.fade_end_m)
        var h_lo = max(Float32(0.05), min(self.config.blade_height_min, self.config.blade_height_max))
        var h_hi = max(h_lo, max(self.config.blade_height_min, self.config.blade_height_max))
        var w_lo = max(Float32(0.005), min(self.config.blade_width_min, self.config.blade_width_max))
        var w_hi = max(w_lo, max(self.config.blade_width_min, self.config.blade_width_max))

        var emitted_total = 0
        for dz in range(-grid_r, grid_r + 1):
            for dx in range(-grid_r, grid_r + 1):
                if emitted_total >= max_blades:
                    break
                var cx = cam_cx + dx
                var cz = cam_cz + dz
                var x0 = Float32(cx) * cell
                var z0 = Float32(cz) * cell
                var center_x = x0 + cell * Float32(0.5)
                var center_z = z0 + cell * Float32(0.5)

                var rel_x = center_x - cam_pos.x
                var rel_z = center_z - cam_pos.z
                var dist = sqrt(rel_x * rel_x + rel_z * rel_z)
                var aabb_min = Vec3(x0, terrain_height_y, z0)
                var aabb_max = Vec3(x0 + cell, terrain_height_y + h_hi, z0 + cell)

                # Distance & cone-frustum cluster culling
                var visible = True
                if dist - half_cell_diag > min(radius, fade_end):
                    visible = False
                elif frustum_cos_limit > Float32(-0.999) and dist > half_cell_diag * Float32(1.5):
                    var to_cell = _safe_unit_v2(Vec2(rel_x, rel_z), fwd_xz)
                    if to_cell.x * fwd_xz.x + to_cell.y * fwd_xz.y < frustum_cos_limit:
                        visible = False

                var lod = 2
                if visible:
                    if dist <= self.config.lod0_dist_m:
                        lod = 0
                    elif dist <= fade_end:
                        lod = 1
                    else:
                        visible = False

                if not visible or lod >= 2:
                    disp.clusters.append(FoliageCluster(cx, cz, aabb_min, aabb_max, 2, 0, 0, False))
                    continue

                var cell_rng = DetRng(_hash_cell_u64(cx, cz, self.config.seed), UInt64(0xDA3E39CB94B95BDB))
                # Distance-attenuated blade count for LOD 1
                var cell_target = per_cell if lod == 0 else max(1, per_cell // 2)
                var remaining = max_blades - emitted_total
                if cell_target > remaining:
                    cell_target = remaining

                var start_off = len(disp.lod0_instances) if lod == 0 else len(disp.lod1_instances)
                var cell_emitted = 0
                for _ in range(cell_target):
                    var bx = x0 + cell_rng.next_f32() * cell
                    var bz = z0 + cell_rng.next_f32() * cell
                    if density_threshold > Float32(0.0):
                        var dn = Float32(0.5) + Float32(0.5) * simplex2d(
                            bx * Float32(0.08), bz * Float32(0.08), seed=Int(self.config.seed)
                        )
                        if dn < density_threshold:
                            continue
                    var yaw = cell_rng.next_f32() * (Float32(2.0) * PI)
                    var bh = h_lo + (h_hi - h_lo) * cell_rng.next_f32()
                    var bw = w_lo + (w_hi - w_lo) * cell_rng.next_f32()
                    var stiff = Float32(0.75) + Float32(0.65) * cell_rng.next_f32()
                    var patch_n = Float32(0.5) + Float32(0.5) * simplex2d(
                        bx * Float32(0.15), bz * Float32(0.15), seed=Int(self.config.seed) + 97
                    )
                    var sp_u = cell_rng.next_f32()
                    var sp_id = len(sp_cdf) - 1
                    for si in range(len(sp_cdf)):
                        if sp_u <= sp_cdf[si]:
                            sp_id = si
                            break
                    var tint = Vec3(
                        Float32(0.22) + Float32(0.18) * patch_n,
                        Float32(0.42) + Float32(0.28) * patch_n,
                        Float32(0.10) + Float32(0.08) * cell_rng.next_f32(),
                    )
                    if sp_id == 1:
                        # Broad fern frond: wider, slightly shorter, richer emerald green
                        bh *= Float32(0.82)
                        bw *= Float32(1.85)
                        stiff *= Float32(1.15)
                        tint = Vec3(tint.x * Float32(0.72), min(Float32(1.0), tint.y * Float32(1.08)), tint.z * Float32(0.85))
                    elif sp_id == 2:
                        # Tall dry golden reed / wheat
                        bh *= Float32(1.38)
                        bw *= Float32(0.85)
                        stiff *= Float32(0.82)
                        tint = Vec3(
                            min(Float32(1.0), Float32(0.58) + Float32(0.22) * patch_n),
                            min(Float32(1.0), Float32(0.46) + Float32(0.18) * patch_n),
                            Float32(0.14) + Float32(0.06) * patch_n,
                        )
                    elif sp_id >= 3:
                        # Stylized cel wildflower / botanical accent
                        bh *= Float32(1.08)
                        bw *= Float32(1.35)
                        tint = Vec3(
                            min(Float32(1.0), Float32(0.32) + Float32(0.45) * patch_n),
                            min(Float32(1.0), Float32(0.56) + Float32(0.24) * patch_n),
                            Float32(0.18) + Float32(0.22) * patch_n,
                        )
                    var packed = FoliageInstanceGpu.pack_tint_flags(tint, species_id=sp_id, lod_level=lod)
                    var inst = FoliageInstanceGpu(
                        pos=Vec3(bx, terrain_height_y, bz),
                        yaw_rad=yaw,
                        height=bh,
                        width=bw,
                        bend_stiffness=stiff,
                        packed_tint_flags=packed,
                    )
                    if lod == 0:
                        disp.lod0_instances.append(inst)
                    else:
                        disp.lod1_instances.append(inst)
                    cell_emitted += 1
                    emitted_total += 1
                    if emitted_total >= max_blades:
                        break

                disp.clusters.append(FoliageCluster(cx, cz, aabb_min, aabb_max, lod, start_off, cell_emitted, cell_emitted > 0))

        disp.lod0_cmd = FoliageIndirectDrawCmd(
            index_count=UInt32(FOLIAGE_LOD0_INDICES),
            instance_count=UInt32(len(disp.lod0_instances)),
            first_index=UInt32(0),
            vertex_offset=Int32(0),
            first_instance=UInt32(0),
        )
        disp.lod1_cmd = FoliageIndirectDrawCmd(
            index_count=UInt32(FOLIAGE_LOD1_INDICES),
            instance_count=UInt32(len(disp.lod1_instances)),
            first_index=UInt32(0),
            vertex_offset=Int32(0),
            first_instance=UInt32(len(disp.lod0_instances)),
        )
        disp.total_visible_blades = emitted_total
        return disp^

    def pack_tramples_words(self) -> List[UInt32]:
        """Packs `[cur_count, cur_stamps (64x8w), prev_count, prev_stamps (64x8w)]` for `BIND_FOLIAGE_TRAMPLES`
        SSBO upload so `foliage_forward_vertex_shader` evaluates exact `wpo_prev` velocity (#015)."""
        var stride_words = 1 + FOLIAGE_MAX_TRAMPLE_STAMPS * FOLIAGE_TRAMPLE_WORDS
        var n_cur = min(FOLIAGE_MAX_TRAMPLE_STAMPS, len(self.trample_stamps))
        var n_prev = min(FOLIAGE_MAX_TRAMPLE_STAMPS, len(self.prev_trample_stamps))
        var out = List[UInt32](capacity=stride_words * 2)
        out.append(UInt32(n_cur))
        for i in range(n_cur):
            var pw = self.trample_stamps[i].pack_words()
            for wi in range(FOLIAGE_TRAMPLE_WORDS):
                out.append(pw[wi])
        while len(out) < stride_words:
            out.append(UInt32(0))
        out.append(UInt32(n_prev))
        for i in range(n_prev):
            var pw = self.prev_trample_stamps[i].pack_words()
            for wi in range(FOLIAGE_TRAMPLE_WORDS):
                out.append(pw[wi])
        while len(out) < stride_words * 2:
            out.append(UInt32(0))
        return out^

    def generate_and_cull_on_heightfield(
        self,
        hf: HeightfieldCollider,
        cam_pos: Vec3,
        cam_fwd: Vec3 = Vec3(0.0, 0.0, 1.0),
        frustum_cos_limit: Float32 = -1.0,
        density_threshold: Float32 = 0.0,
        min_normal_y: Float32 = 0.65,
        min_altitude: Float32 = -1e9,
        max_altitude: Float32 = 1e9,
        exclusion_mask: List[Float32] = List[Float32](),
        exclusion_threshold: Float32 = 0.15,
    ) -> FoliageFieldDispatch:
        """Populates & culls up to 500K grass blades conforming to `HeightfieldCollider` elevation,
        slope, and optional `TerrainField.exclusion_mask` (keeping grass off carved roads & rivers)."""
        var disp = self.generate_and_cull(cam_pos, cam_fwd, frustum_cos_limit, Float32(0.0), density_threshold)
        if hf.nx < 2 or hf.nz < 2:
            return disp^
        var has_excl = len(exclusion_mask) >= hf.nx * hf.nz
        var inv_cs = Float32(1.0) / max(Float32(1.0e-4), hf.cell_size)

        var kept0 = List[FoliageInstanceGpu](capacity=len(disp.lod0_instances))
        for i in range(len(disp.lod0_instances)):
            var inst = disp.lod0_instances[i]
            if has_excl:
                var gx = (inst.pos.x - hf.origin.x) * inv_cs
                var gz = (inst.pos.z - hf.origin.z) * inv_cs
                if gx >= Float32(0.0) and gz >= Float32(0.0) and gx <= Float32(hf.nx - 1) and gz <= Float32(hf.nz - 1):
                    var x0 = max(0, min(hf.nx - 1, Int(floor(gx))))
                    var z0 = max(0, min(hf.nz - 1, Int(floor(gz))))
                    var x1 = min(hf.nx - 1, x0 + 1)
                    var z1 = min(hf.nz - 1, z0 + 1)
                    var u = gx - Float32(x0)
                    var v = gz - Float32(z0)
                    var ex0 = exclusion_mask[z0 * hf.nx + x0] + (exclusion_mask[z0 * hf.nx + x1] - exclusion_mask[z0 * hf.nx + x0]) * u
                    var ex1 = exclusion_mask[z1 * hf.nx + x0] + (exclusion_mask[z1 * hf.nx + x1] - exclusion_mask[z1 * hf.nx + x0]) * u
                    if ex0 + (ex1 - ex0) * v >= exclusion_threshold:
                        continue
            var hn = hf.sample_height_and_normal(inst.pos.x, inst.pos.z)
            if hn[1].y < min_normal_y or hn[0] < min_altitude or hn[0] > max_altitude:
                continue
            inst.pos.y = hn[0]
            kept0.append(inst)
        var kept1 = List[FoliageInstanceGpu](capacity=len(disp.lod1_instances))
        for i in range(len(disp.lod1_instances)):
            var inst = disp.lod1_instances[i]
            if has_excl:
                var gx = (inst.pos.x - hf.origin.x) * inv_cs
                var gz = (inst.pos.z - hf.origin.z) * inv_cs
                if gx >= Float32(0.0) and gz >= Float32(0.0) and gx <= Float32(hf.nx - 1) and gz <= Float32(hf.nz - 1):
                    var x0 = max(0, min(hf.nx - 1, Int(floor(gx))))
                    var z0 = max(0, min(hf.nz - 1, Int(floor(gz))))
                    var x1 = min(hf.nx - 1, x0 + 1)
                    var z1 = min(hf.nz - 1, z0 + 1)
                    var u = gx - Float32(x0)
                    var v = gz - Float32(z0)
                    var ex0 = exclusion_mask[z0 * hf.nx + x0] + (exclusion_mask[z0 * hf.nx + x1] - exclusion_mask[z0 * hf.nx + x0]) * u
                    var ex1 = exclusion_mask[z1 * hf.nx + x0] + (exclusion_mask[z1 * hf.nx + x1] - exclusion_mask[z1 * hf.nx + x0]) * u
                    if ex0 + (ex1 - ex0) * v >= exclusion_threshold:
                        continue
            var hn = hf.sample_height_and_normal(inst.pos.x, inst.pos.z)
            if hn[1].y < min_normal_y or hn[0] < min_altitude or hn[0] > max_altitude:
                continue
            inst.pos.y = hn[0]
            kept1.append(inst)
        disp.lod0_instances = kept0^
        disp.lod1_instances = kept1^
        disp.lod0_cmd.instance_count = UInt32(len(disp.lod0_instances))
        disp.lod1_cmd.instance_count = UInt32(len(disp.lod1_instances))
        disp.lod1_cmd.first_instance = UInt32(len(disp.lod0_instances))
        disp.total_visible_blades = len(disp.lod0_instances) + len(disp.lod1_instances)
        return disp^

    def generate_and_cull_on_terrain_field(
        self,
        tf: TerrainField,
        cam_pos: Vec3,
        cam_fwd: Vec3 = Vec3(0.0, 0.0, 1.0),
        frustum_cos_limit: Float32 = -1.0,
        density_threshold: Float32 = 0.0,
        min_normal_y: Float32 = 0.65,
        min_altitude: Float32 = -1e9,
        max_altitude: Float32 = 1e9,
        exclusion_threshold: Float32 = 0.15,
    ) -> FoliageFieldDispatch:
        """Populates & culls grass directly on an eroded `TerrainField`, rejecting blades on
        carved roads/rivers via `tf.exclusion_mask` and steep cliffs via `tf.sample_normal`."""
        var disp = self.generate_and_cull(cam_pos, cam_fwd, frustum_cos_limit, Float32(0.0), density_threshold)
        if tf.nx < 2 or tf.nz < 2:
            return disp^
        var kept0 = List[FoliageInstanceGpu](capacity=len(disp.lod0_instances))
        for i in range(len(disp.lod0_instances)):
            var inst = disp.lod0_instances[i]
            if tf.sample_exclusion(inst.pos.x, inst.pos.z) >= exclusion_threshold:
                continue
            var nrm = tf.sample_normal(inst.pos.x, inst.pos.z)
            var hy = tf.sample_height(inst.pos.x, inst.pos.z)
            if nrm.y < min_normal_y or hy < min_altitude or hy > max_altitude:
                continue
            inst.pos.y = hy
            kept0.append(inst)
        var kept1 = List[FoliageInstanceGpu](capacity=len(disp.lod1_instances))
        for i in range(len(disp.lod1_instances)):
            var inst = disp.lod1_instances[i]
            if tf.sample_exclusion(inst.pos.x, inst.pos.z) >= exclusion_threshold:
                continue
            var nrm = tf.sample_normal(inst.pos.x, inst.pos.z)
            var hy = tf.sample_height(inst.pos.x, inst.pos.z)
            if nrm.y < min_normal_y or hy < min_altitude or hy > max_altitude:
                continue
            inst.pos.y = hy
            kept1.append(inst)
        disp.lod0_instances = kept0^
        disp.lod1_instances = kept1^
        disp.lod0_cmd.instance_count = UInt32(len(disp.lod0_instances))
        disp.lod1_cmd.instance_count = UInt32(len(disp.lod1_instances))
        disp.lod1_cmd.first_instance = UInt32(len(disp.lod0_instances))
        disp.total_visible_blades = len(disp.lod0_instances) + len(disp.lod1_instances)
        return disp^

    def generate_and_cull_with_height(
        self,
        height_fn: HeightFn,
        cam_pos: Vec3,
        cam_fwd: Vec3 = Vec3(0.0, 0.0, 1.0),
        frustum_cos_limit: Float32 = -1.0,
        density_threshold: Float32 = 0.0,
        min_altitude: Float32 = -1e9,
        max_altitude: Float32 = 1e9,
    ) -> FoliageFieldDispatch:
        """Populates & culls up to 500K grass blades conforming to an analytic `HeightFn(x, z)` terrain."""
        var disp = self.generate_and_cull(cam_pos, cam_fwd, frustum_cos_limit, Float32(0.0), density_threshold)
        var kept0 = List[FoliageInstanceGpu](capacity=len(disp.lod0_instances))
        for i in range(len(disp.lod0_instances)):
            var inst = disp.lod0_instances[i]
            var hy = height_fn(inst.pos.x, inst.pos.z)
            if not isfinite(hy) or hy < min_altitude or hy > max_altitude:
                continue
            inst.pos.y = hy
            kept0.append(inst)
        var kept1 = List[FoliageInstanceGpu](capacity=len(disp.lod1_instances))
        for i in range(len(disp.lod1_instances)):
            var inst = disp.lod1_instances[i]
            var hy = height_fn(inst.pos.x, inst.pos.z)
            if not isfinite(hy) or hy < min_altitude or hy > max_altitude:
                continue
            inst.pos.y = hy
            kept1.append(inst)
        disp.lod0_instances = kept0^
        disp.lod1_instances = kept1^
        disp.lod0_cmd.instance_count = UInt32(len(disp.lod0_instances))
        disp.lod1_cmd.instance_count = UInt32(len(disp.lod1_instances))
        disp.lod1_cmd.first_instance = UInt32(len(disp.lod0_instances))
        disp.total_visible_blades = len(disp.lod0_instances) + len(disp.lod1_instances)
        return disp^


# ============================================================================
# 5. Pure-Mojo SPIR-V Shaders (`ShaderDsl` Idioms)
# ============================================================================

def emit_foliage_wind_wpo_dsl(
    mut dsl: ShaderDsl,
    base_pos: GpuVec3,
    height_frac: GpuF32,
    stiffness: GpuF32,
    wind_dir_x: GpuF32,
    wind_dir_z: GpuF32,
    wind_speed: GpuF32,
    gust_strength: GpuF32,
    gust_freq: GpuF32,
    gust_wavelength: GpuF32,
    turbulence: GpuF32,
    time_s: GpuF32,
) -> GpuVec3:
    """Reusable `ShaderDsl` wind WPO generator matching `eval_blade_wind_offset`."""
    var h = clamp_f(height_frac, Float32(0.0), Float32(1.0))
    var w_bend = h * h
    var flex = Float32(1.0) / max_f(stiffness, Float32(0.25))
    var perp_x = dsl.f32(0.0) - wind_dir_z
    var perp_z = wind_dir_x

    var tau = dsl.f32(Float32(6.283185307179586))
    var inv_wl = tau / max_f(gust_wavelength, Float32(0.25))
    var omega = tau * max_f(gust_freq, Float32(0.01))

    var proj = base_pos.x() * wind_dir_x + base_pos.z() * wind_dir_z
    var cross_proj = base_pos.x() * perp_x + base_pos.z() * perp_z

    var phase1 = proj * inv_wl - time_s * omega
    var gust = dsl.f32(0.5) + dsl.f32(0.5) * sin_f(phase1)
    var phase2 = (
        proj * (inv_wl * dsl.f32(2.35))
        + cross_proj * (inv_wl * dsl.f32(1.15))
        - time_s * (omega * dsl.f32(2.4))
    )
    var flutter = sin_f(phase2) * turbulence
    var sway_perp = cos_f(phase2 * dsl.f32(0.73)) * turbulence * dsl.f32(0.35)

    var speed_scale = max_f(wind_speed, Float32(0.0)) * dsl.f32(0.055) * flex
    var push = speed_scale * (dsl.f32(0.35) + gust_strength * gust + flutter * dsl.f32(0.45))

    var dx = (wind_dir_x * push + perp_x * (speed_scale * sway_perp)) * w_bend
    var dz = (wind_dir_z * push + perp_z * (speed_scale * sway_perp)) * w_bend
    var horiz_len = sqrt_f(max_f(dx * dx + dz * dz, Float32(1e-12)))
    var dy = (dsl.f32(0.0) - min_f(horiz_len * dsl.f32(0.45), dsl.f32(0.65))) * w_bend
    return GpuVec3(dx, dy, dz)


comptime FOLIAGE_TRAMPLE_PREV_WORD_BASE: Int = 1 + FOLIAGE_MAX_TRAMPLE_STAMPS * FOLIAGE_TRAMPLE_WORDS
comptime FOLIAGE_TRAMPLE_TOTAL_WORDS: Int = FOLIAGE_TRAMPLE_PREV_WORD_BASE * 2


def emit_foliage_trample_wpo_dsl(
    mut dsl: ShaderDsl,
    b_tramples: BufferRef[1],
    base_pos: GpuVec3,
    height_frac: GpuF32,
    table_base_word: Int = 0,
) -> GpuVec3:
    """Evaluates up to `FOLIAGE_MAX_TRAMPLE_STAMPS` GPU trample stamps against `base_pos` starting at
    `table_base_word` (`0` = current frame, `FOLIAGE_TRAMPLE_PREV_WORD_BASE` = previous frame, #015)."""
    var h = clamp_f(height_frac, Float32(0.0), Float32(1.0))
    var t_base = dsl.u32(UInt32(table_base_word))
    var cnt = min_f(b_tramples.load_u32(t_base).to_f32(), dsl.f32(Float32(FOLIAGE_MAX_TRAMPLE_STAMPS)))
    var ox = dsl.var_f32_const(0.0)
    var oy = dsl.var_f32_const(0.0)
    var oz = dsl.var_f32_const(0.0)
    var idx = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var i_cur = idx.get()
    dsl.break_if(i_cur.to_f32().ge(cnt))
    var base = t_base + dsl.u32(1) + i_cur * UInt32(FOLIAGE_TRAMPLE_WORDS)
    var cx = b_tramples.load_f32(base)
    var cz = b_tramples.load_f32(base + UInt32(2))
    var rad = max_f(b_tramples.load_f32(base + UInt32(3)), Float32(0.05))
    var str_v = clamp_f(b_tramples.load_f32(base + UInt32(6)), Float32(0.0), Float32(1.0))
    var dx = base_pos.x() - cx
    var dz = base_pos.z() - cz
    var d2 = dx * dx + dz * dz
    var r2 = rad * rad
    dsl.if_then(d2.lt(r2))
    var dist = sqrt_f(max_f(d2, Float32(1e-8)))
    var falloff = (Float32(1.0) - dist / rad)
    var f2 = falloff * falloff * str_v * h
    var inv_d = Float32(1.0) / dist
    ox.set(ox.get() + dx * inv_d * f2 * Float32(0.45))
    oz.set(oz.get() + dz * inv_d * f2 * Float32(0.45))
    oy.set(oy.get() - f2 * Float32(0.65))
    dsl.end_if()
    idx.set(i_cur + UInt32(1))
    dsl.end_loop()
    return GpuVec3(ox.get(), oy.get(), oz.get())


def emit_foliage_screen_door_dither_discard_dsl(
    mut dsl: ShaderDsl,
    dissolve_factor: GpuF32,
    px: GpuU32,
    py: GpuU32,
):
    """4x4 ordered Bayer screen-door dither discard driven by per-instance `dissolve_factor` (`0.0 = opaque`,
    `1.0 = fully dissolved`, matching `bayer4(x, y)` / `eval_foliage_lod_dither_fade`, #079)."""
    var bx = px & UInt32(3)
    var by = py & UInt32(3)
    var xv = bx ^ by
    var bayer_u = (
        ((xv & UInt32(1)) << UInt32(3))
        | ((by & UInt32(1)) << UInt32(2))
        | (xv & UInt32(2))
        | ((by >> UInt32(1)) & UInt32(1))
    )
    var thresh = (bayer_u.to_f32() + dsl.f32(0.5)) * dsl.f32(Float32(1.0 / 16.0))
    var drop = dissolve_factor.gt(Float32(1.0e-5)) & dissolve_factor.ge(thresh)
    dsl.raw_module()[].discard_if(drop.id)


def foliage_stochastic_dissolve_keep(
    blade_id: UInt32,
    dist_sq: Float32,
    fade_start_sq: Float32,
    fade_end_sq: Float32,
    lod_state: Int = 1,
) -> Bool:
    """Coherent stochastic dissolve for `PLANT_LOD_DISSOLVE` (`lod_state == 1`, #015):
    smoothly thins blades across `[fade_start_sq .. fade_end_sq]` via a deterministic hash."""
    if dist_sq >= fade_end_sq:
        return False
    if lod_state == 0 or dist_sq <= fade_start_sq:
        return True
    var span = max(Float32(1e-4), fade_end_sq - fade_start_sq)
    var keep_prob = _clamp_f32((fade_end_sq - dist_sq) / span, Float32(0.0), Float32(1.0))
    var h = (UInt64(blade_id) * UInt64(0x9E3779B97F4A7C15)) ^ (UInt64(blade_id) >> UInt64(13))
    var r01 = Float32(UInt32(h & UInt64(0xFFFFFF))) * Float32(1.0 / 16777216.0)
    return r01 < keep_prob


def foliage_cull_indirect_compute_shader() -> List[UInt32]:
    """Pure-Mojo `ShaderDsl` compute shader culling up to 500K grass blades into LOD 0/1 indirect draws
    with 6-plane clip-space frustum culling and distance LOD compaction on dedicated non-colliding bindings.

    Dedicated Foliage Bindings (`FOLIAGE_STORAGE_COUNT = 6`):
      - `BIND_FOLIAGE_BLADES`   (0): candidate `FoliageInstanceGpu` buffer (`8` words/blade)
      - `BIND_FOLIAGE_INDIRECT` (1): `[0..4]` LOD0 `VkDrawIndexedIndirectCommand`, `[5..9]` LOD1 cmd
      - `BIND_FOLIAGE_VISIBLE`  (2): compacted full 32-bit visible blade IDs (`[0..max-1]` LOD0, `[max..]` LOD1)
      - `BIND_FOLIAGE_GLOBALS`  (4): `[0..15]` camera `view_proj`, `[32..34]` camera world position
    Push constants:
      - `push[0]`: candidate_count (UInt32)
      - `push[1]`: lod0_dist_sq (Float32)
      - `push[2]`: fade_end_sq (Float32)
      - `push[3]`: lod1_base_offset (UInt32)
      - `push[4]`: enable_frustum_cull (UInt32: 0=distance only, 1=clip-space frustum + distance)
    """
    var dsl = ShaderDsl(exec_model=MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=AAA_PUSH_WORDS)
    var b_blades = dsl.buffer[FOLIAGE_INSTANCE_WORDS](BIND_FOLIAGE_BLADES)
    var b_indirect = dsl.buffer[1](BIND_FOLIAGE_INDIRECT)
    var b_visible = dsl.buffer[1](BIND_FOLIAGE_VISIBLE)
    var b_globals = dsl.buffer[1](BIND_FOLIAGE_GLOBALS)

    var gid = dsl.global_id_x()
    var count = dsl.push_u32(0)
    dsl.return_if(gid.ge(count))

    var lod0_d2 = dsl.push_f32(1)
    var fade_d2 = dsl.push_f32(2)
    var lod1_base = dsl.push_u32(3)
    var do_frustum = dsl.push_u32(4).ne(UInt32(0))
    var global_dissolve = clamp_f(dsl.push_f32(5), Float32(0.0), Float32(1.0))
    dsl.return_if(global_dissolve.ge(Float32(0.9999)))

    var cam_x = b_globals.load_f32(dsl.u32(32))
    var cam_y = b_globals.load_f32(dsl.u32(33))
    var cam_z = b_globals.load_f32(dsl.u32(34))

    var base_w = b_blades.base_word(gid)
    var bx = b_blades.load_f32(base_w)
    var by = b_blades.load_f32(base_w + UInt32(1))
    var bz = b_blades.load_f32(base_w + UInt32(2))
    var bh = b_blades.load_f32(base_w + UInt32(4))

    var dx = bx - cam_x
    var dy = by - cam_y
    var dz = bz - cam_z
    var dist2 = dx * dx + dy * dy + dz * dz
    dsl.return_if(dist2.gt(fade_d2))

    # Real stochastic dissolve across `PLANT_LOD_DISSOLVE` band `[0.75 * fade_d2 .. fade_d2]` (#015)
    var diss_start = fade_d2 * Float32(0.75)
    dsl.if_then(dist2.gt(diss_start))
    var keep_p = clamp_f((fade_d2 - dist2) / max_f(fade_d2 - diss_start, Float32(1e-4)), Float32(0.0), Float32(1.0))
    var h_bits = ((gid * UInt32(0x9E3779B1)) ^ (gid >> UInt32(13))) & UInt32(0xFFFF)
    var r01 = h_bits.to_f32() * Float32(1.0 / 65536.0)
    dsl.return_if(r01.ge(keep_p))
    dsl.end_if()

    # 6-plane frustum culling via clip-space projection of blade midpoint with generous wind margin
    dsl.if_then(do_frustum)
    var vp = b_globals.load_mat4(dsl.u32(0))
    var mid_p = GpuVec3(bx, by + bh * Float32(0.5), bz)
    var clip = vp.mul_point(mid_p)
    var w_pad = clip.w() * Float32(1.18) + Float32(1.25)
    var outside = (
        clip.w().le(Float32(-0.5))
        | clip.x().lt(dsl.f32(0.0) - w_pad)
        | clip.x().gt(w_pad)
        | clip.y().lt(dsl.f32(0.0) - w_pad)
        | clip.y().gt(w_pad)
    )
    dsl.return_if(outside)
    dsl.end_if()

    dsl.if_then(dist2.le(lod0_d2))
    var slot0 = b_indirect.atomic_add(dsl.u32(1), dsl.u32(1))
    b_visible.store_u32(slot0, gid)
    dsl.else_branch()
    var slot1 = b_indirect.atomic_add(dsl.u32(6), dsl.u32(1))
    b_visible.store_u32(lod1_base + slot1, gid)
    dsl.end_if()

    return dsl.finish()


def foliage_forward_vertex_shader() -> List[UInt32]:
    """Forward-deferred HDR+Depth+Velocity grass vertex shader running on `self.foliage_pipe_layout`.
    Push constants:
      - `push[0]`: view_proj word offset in `BIND_FOLIAGE_GLOBALS` (0)
      - `push[1..2]`: sub-pixel TSR jitter X/Y
      - `push[3]`: is_lod1 (0=7-vert blade, 1=3-vert triangle blade)
      - `push[4]`: prev_time_s
      - `push[5..7]`: gust_strength, gust_frequency_hz, gust_wavelength_m
      - `push[8..9]`: render_w, render_h
      - `push[10]`: base_visible_offset (0 for LOD0, lod1_base for LOD1).
    """
    var dsl = ShaderDsl(exec_model=MODEL_VERTEX, push_words=AAA_PUSH_WORDS, ir_only=False)
    var b_blades = dsl.buffer[FOLIAGE_INSTANCE_WORDS](BIND_FOLIAGE_BLADES)
    var b_visible = dsl.buffer[1](BIND_FOLIAGE_VISIBLE)
    var b_tramples = dsl.buffer[1](BIND_FOLIAGE_TRAMPLES)
    var b_globals = dsl.buffer[1](BIND_FOLIAGE_GLOBALS)

    var raw = dsl.raw_module()
    var out_normal = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_vec3, location=0, flat=False)
    var out_tint = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_vec3, location=1, flat=False)
    var out_h_z = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_vec2, location=2, flat=False)
    var out_vel = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_vec2, location=3, flat=False)
    var out_wpos = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_vec3, location=4, flat=False)
    var out_species = raw[].add_stage_io(STORAGE_OUTPUT, raw[].type_uint, location=5, flat=True)

    var vtx_id = GpuU32(dsl.mod_addr, raw[].vertex_index())
    var draw_slot = GpuU32(dsl.mod_addr, raw[].instance_index())
    var vis_off = dsl.push_u32(10)
    var blade_id = b_visible.load_u32(vis_off + draw_slot)
    var base_w = b_blades.base_word(blade_id)

    var base_pos = b_blades.load_vec3(base_w)
    var yaw = b_blades.load_f32(base_w + UInt32(3))
    var blade_h = b_blades.load_f32(base_w + UInt32(4))
    var blade_w = b_blades.load_f32(base_w + UInt32(5))
    var stiffness = b_blades.load_f32(base_w + UInt32(6))
    var packed_tf = b_blades.load_u32(base_w + UInt32(7))

    var is_lod1 = dsl.push_u32(3).ne(UInt32(0))
    # LOD 0: 7 verts (rows 0..3, tip=6); LOD 1: 3 verts (base=0,1, tip=2)
    var row_u0 = vtx_id >> UInt32(1)
    var h_frac0 = clamp_f(row_u0.to_f32() * dsl.f32(Float32(1.0 / 3.0)), Float32(0.0), Float32(1.0))
    var is_tip0 = vtx_id.ge(UInt32(6))
    var is_tip1 = vtx_id.ge(UInt32(2))
    var h_frac = select_f(is_lod1, select_f(is_tip1, dsl.f32(1.0), dsl.f32(0.0)), h_frac0)
    var is_tip = (is_lod1 & is_tip1) | ((~is_lod1) & is_tip0)

    var side_u = vtx_id & UInt32(1)
    var taper = dsl.f32(1.0) - h_frac * dsl.f32(0.85)
    var half_w = select_f(is_tip, dsl.f32(0.0), blade_w * dsl.f32(0.5) * taper)
    var side_sign = select_f(side_u.eq(UInt32(0)), dsl.f32(-1.0), dsl.f32(1.0))
    var local_x = side_sign * half_w
    var local_y = blade_h * h_frac
    var local_z = blade_h * dsl.f32(0.20) * h_frac * h_frac

    var cy = cos_f(yaw)
    var sy = sin_f(yaw)
    var rot_x = local_x * cy - local_z * sy
    var rot_z = local_x * sy + local_z * cy

    var time_s = b_globals.load_f32(dsl.u32(123))
    var wind_x_v = dsl.var_f32(b_globals.load_f32(dsl.u32(128)))
    var wind_z_v = dsl.var_f32(b_globals.load_f32(dsl.u32(130)))
    # Sample live uploaded Wind-Mirror SSBO (`ring_globals[AAA_GLOBALS_WIND_MIRROR_WORD..]`) when active!
    var wm_en = b_globals.load_u32(dsl.u32(UInt32(AAA_GLOBALS_WIND_MIRROR_WORD)))
    dsl.if_then(wm_en.ne(UInt32(0)))
    var wm_ox = b_globals.load_f32(dsl.u32(UInt32(AAA_GLOBALS_WIND_MIRROR_WORD + 1)))
    var wm_oz = b_globals.load_f32(dsl.u32(UInt32(AAA_GLOBALS_WIND_MIRROR_WORD + 2)))
    var wm_inv = b_globals.load_f32(dsl.u32(UInt32(AAA_GLOBALS_WIND_MIRROR_WORD + 3)))
    var wm_dim_u = b_globals.load_u32(dsl.u32(UInt32(AAA_GLOBALS_WIND_MIRROR_WORD + 4)))
    var wm_base = b_globals.load_u32(dsl.u32(UInt32(AAA_GLOBALS_WIND_MIRROR_WORD + 5)))
    var wm_dim_f = max_f(wm_dim_u.to_f32(), Float32(1.0))
    var wm_u = clamp_f((base_pos.x() - wm_ox) * wm_inv, Float32(0.0), Float32(0.9999))
    var wm_v = clamp_f((base_pos.z() - wm_oz) * wm_inv, Float32(0.0), Float32(0.9999))
    var wm_gx = GpuU32(dsl.mod_addr, raw[].saturate_uint((wm_u * wm_dim_f).id))
    var wm_gz = GpuU32(dsl.mod_addr, raw[].saturate_uint((wm_v * wm_dim_f).id))
    var wm_pk = b_globals.load_u32(wm_base + wm_gz * wm_dim_u + wm_gx)
    var wm_xy = raw[].unpack_f16x2(wm_pk.id)
    wind_x_v.set(wind_x_v.get() + GpuF32(dsl.mod_addr, wm_xy[0]))
    wind_z_v.set(wind_z_v.get() + GpuF32(dsl.mod_addr, wm_xy[1]))
    dsl.end_if()
    var wind_x = wind_x_v.get()
    var wind_z = wind_z_v.get()
    var wind_speed = sqrt_f(max_f(wind_x * wind_x + wind_z * wind_z, Float32(1e-8)))
    var inv_ws = Float32(1.0) / wind_speed
    var wdir_x = wind_x * inv_ws
    var wdir_z = wind_z * inv_ws

    var prev_time_s = dsl.push_f32(4)
    var gust_strength = dsl.push_f32(5)
    var gust_freq = dsl.push_f32(6)
    var gust_wl = dsl.push_f32(7)
    var turb = dsl.f32(0.28)

    var trample_wpo_cur = emit_foliage_trample_wpo_dsl(dsl, b_tramples, base_pos, h_frac, table_base_word=0)
    var trample_wpo_prev = emit_foliage_trample_wpo_dsl(
        dsl, b_tramples, base_pos, h_frac, table_base_word=FOLIAGE_TRAMPLE_PREV_WORD_BASE
    )
    var wpo_cur = emit_foliage_wind_wpo_dsl(
        dsl, base_pos, h_frac, stiffness, wdir_x, wdir_z, wind_speed, gust_strength, gust_freq, gust_wl, turb, time_s
    ) + trample_wpo_cur
    var wpo_prev = emit_foliage_wind_wpo_dsl(
        dsl, base_pos, h_frac, stiffness, wdir_x, wdir_z, wind_speed, gust_strength, gust_freq, gust_wl, turb, prev_time_s
    ) + trample_wpo_prev

    var world_p = GpuVec3(
        base_pos.x() + rot_x + wpo_cur.x(),
        base_pos.y() + local_y + wpo_cur.y(),
        base_pos.z() + rot_z + wpo_cur.z(),
    )
    var prev_world_p = GpuVec3(
        base_pos.x() + rot_x + wpo_prev.x(),
        base_pos.y() + local_y + wpo_prev.y(),
        base_pos.z() + rot_z + wpo_prev.z(),
    )

    var vp = b_globals.load_mat4(dsl.push_u32(0))
    var prev_vp = b_globals.load_mat4(dsl.u32(16))
    var clip = vp.mul_point(world_p)
    var prev_clip = prev_vp.mul_point(prev_world_p)

    # Exact screen-space motion vector (current UV - previous UV) for TSR v3 zero-ghosting
    var inv_cw = Float32(1.0) / max_f(clip.w(), Float32(1e-4))
    var inv_pw = Float32(1.0) / max_f(prev_clip.w(), Float32(1e-4))
    var cur_u = clip.x() * inv_cw * Float32(0.5) + Float32(0.5)
    var cur_v = Float32(0.5) - clip.y() * inv_cw * Float32(0.5)
    var prev_u = prev_clip.x() * inv_pw * Float32(0.5) + Float32(0.5)
    var prev_v = Float32(0.5) - prev_clip.y() * inv_pw * Float32(0.5)
    var vel_u = cur_u - prev_u
    var vel_v = cur_v - prev_v

    var jx = dsl.push_f32(1)
    var jy = dsl.push_f32(2)
    raw[].write_clip_position(
        (clip.x() + jx * clip.w()).id,
        (clip.y() + jy * clip.w()).id,
        clip.z().id,
        clip.w().id,
    )

    # Unpack 8-bit RGB blade tint (`0..23`) and 6-bit `species_id` (`26..31`) from `packed_tint_flags`
    var tr = ((packed_tf & UInt32(0xFF)).to_f32()) * dsl.f32(Float32(1.0 / 255.0))
    var tg = (((packed_tf >> UInt32(8)) & UInt32(0xFF)).to_f32()) * dsl.f32(Float32(1.0 / 255.0))
    var tb = (((packed_tf >> UInt32(16)) & UInt32(0xFF)).to_f32()) * dsl.f32(Float32(1.0 / 255.0))
    var species_id = (packed_tf >> UInt32(26)) & UInt32(0x3F)
    # Smooth arched normal tilted upward + outward along blade face
    var n_blade = GpuVec3(
        dsl.f32(0.0) - sy * dsl.f32(0.45) + side_sign * cy * dsl.f32(0.25),
        dsl.f32(0.85),
        cy * dsl.f32(0.45) + side_sign * sy * dsl.f32(0.25),
    ).normalized()

    emit(raw[].code, OP_STORE, out_normal[1], raw[].vec3(n_blade.x().id, n_blade.y().id, n_blade.z().id))
    emit(raw[].code, OP_STORE, out_tint[1], raw[].vec3(tr.id, tg.id, tb.id))
    emit(raw[].code, OP_STORE, out_h_z[1], raw[].vec2(h_frac.id, max_f(clip.w(), Float32(0.05)).id))
    emit(raw[].code, OP_STORE, out_vel[1], raw[].vec2(vel_u.id, vel_v.id))
    emit(raw[].code, OP_STORE, out_wpos[1], raw[].vec3(world_p.x().id, world_p.y().id, world_p.z().id))
    emit(raw[].code, OP_STORE, out_species[1], species_id.id)
    return dsl.finish()


def foliage_forward_fragment_shader() -> List[UInt32]:
    """Forward-deferred grass fragment shader writing VSM-shadowed, clustered-light-shaded, species-branched
    two-sided SSS RGB, linear Z, analytic wind+trample velocity, and normal XY directly into `buf_hdr_out`
    (`BIND_FOLIAGE_HDR_OUT`). Runs with `early_depth=False` so `depth_write=True` never commits depth
    before screen-door dither `OpKill` discard (`#015`)."""
    var dsl = ShaderDsl(exec_model=MODEL_FRAGMENT, push_words=AAA_PUSH_WORDS, early_depth=False, ir_only=False)
    var b_globals = dsl.buffer[1](BIND_FOLIAGE_GLOBALS)
    var b_hdr = dsl.buffer[8](BIND_FOLIAGE_HDR_OUT)
    var b_vsm = dsl.buffer[1](BIND_FOLIAGE_VSM_TABLE)
    var b_clusters = dsl.buffer[1](BIND_FOLIAGE_CLUSTERS)

    var raw = dsl.raw_module()
    var vsm_samp = raw[].sampled_image_2d(BIND_FOLIAGE_VSM_ATLAS)
    var in_normal = raw[].add_stage_io(STORAGE_INPUT, raw[].type_vec3, location=0, flat=False)
    var in_tint = raw[].add_stage_io(STORAGE_INPUT, raw[].type_vec3, location=1, flat=False)
    var in_h_z = raw[].add_stage_io(STORAGE_INPUT, raw[].type_vec2, location=2, flat=False)
    var in_vel = raw[].add_stage_io(STORAGE_INPUT, raw[].type_vec2, location=3, flat=False)
    var in_wpos = raw[].add_stage_io(STORAGE_INPUT, raw[].type_vec3, location=4, flat=False)
    var in_species = raw[].add_stage_io(STORAGE_INPUT, raw[].type_uint, location=5, flat=True)

    var render_w = dsl.push_u32(8)
    var render_h = dsl.push_u32(9)
    var dissolve_factor = clamp_f(dsl.push_f32(11), Float32(0.0), Float32(1.0))
    var foliage_mat_id = dsl.push_u32(12)  # FoliageFieldConfig.material_id cel scan key (0 = unset fallback, #015)
    var fc = raw[].frag_coord()
    var px = GpuU32(dsl.mod_addr, raw[].saturate_uint(raw[].extract_f(fc, 0)))
    var py = GpuU32(dsl.mod_addr, raw[].saturate_uint(raw[].extract_f(fc, 1)))
    dsl.return_if(px.ge(render_w) | py.ge(render_h))
    emit_foliage_screen_door_dither_discard_dsl(dsl, dissolve_factor, px, py)

    var n_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_vec3, n_id, in_normal[1])
    var t_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_vec3, t_id, in_tint[1])
    var hz_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_vec2, hz_id, in_h_z[1])
    var vel_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_vec2, vel_id, in_vel[1])
    var wp_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_vec3, wp_id, in_wpos[1])
    var sp_id = raw[].fresh()
    emit(raw[].code, OP_LOAD, raw[].type_uint, sp_id, in_species[1])

    var n = GpuVec3(
        dsl.mod_addr, raw[].extract_f(n_id, 0), raw[].extract_f(n_id, 1), raw[].extract_f(n_id, 2)
    ).normalized()
    var tint = GpuVec3(
        dsl.mod_addr, raw[].extract_f(t_id, 0), raw[].extract_f(t_id, 1), raw[].extract_f(t_id, 2)
    )
    var h_frac = clamp_f(GpuF32(dsl.mod_addr, raw[].extract_f(hz_id, 0)), Float32(0.0), Float32(1.0))
    var lin_z = max_f(GpuF32(dsl.mod_addr, raw[].extract_f(hz_id, 1)), Float32(0.05))
    var vel_u = GpuF32(dsl.mod_addr, raw[].extract_f(vel_id, 0))
    var vel_v = GpuF32(dsl.mod_addr, raw[].extract_f(vel_id, 1))
    var wpos = GpuVec3(
        dsl.mod_addr, raw[].extract_f(wp_id, 0), raw[].extract_f(wp_id, 1), raw[].extract_f(wp_id, 2)
    )
    var species = GpuU32(dsl.mod_addr, sp_id)

    # Camera view direction & sun direction/color from `ring_globals`
    var cam_p = GpuVec3(
        b_globals.load_f32(dsl.u32(32)),
        b_globals.load_f32(dsl.u32(33)),
        b_globals.load_f32(dsl.u32(34)),
    )
    var v_dir = (cam_p - wpos).normalized()
    var sun_dir = GpuVec3(
        b_globals.load_f32(dsl.u32(48)),
        b_globals.load_f32(dsl.u32(49)),
        b_globals.load_f32(dsl.u32(50)),
    ).normalized()
    var sun_rgb = GpuVec3(
        b_globals.load_f32(dsl.u32(52)),
        b_globals.load_f32(dsl.u32(53)),
        b_globals.load_f32(dsl.u32(54)),
    )
    var ibl_int = b_globals.load_f32(dsl.u32(55))
    var sun_rad_uv = max_f(b_globals.load_f32(dsl.u32(51)), Float32(0.001))
    # Sky SH0 ambient term `[72..74]`
    var sky_amb = GpuVec3(
        max_f(b_globals.load_f32(dsl.u32(72)), Float32(0.04)),
        max_f(b_globals.load_f32(dsl.u32(73)), Float32(0.05)),
        max_f(b_globals.load_f32(dsl.u32(74)), Float32(0.05)),
    ) * ibl_int

    # Live 16K VSM PCSS sun shadow visibility lookup (uses toroidal clipmap & resident cascade selection)
    var vsm_vis = GpuF32(
        dsl.mod_addr,
        emit_vsm_pcss_shadow(
            raw[],
            b_globals.buf_id,
            b_vsm.buf_id,
            vsm_samp,
            wpos.x().id,
            wpos.y().id,
            wpos.z().id,
            n.x().id,
            n.y().id,
            n.z().id,
            sun_rad_uv.id,
        ),
    )

    # Root-to-tip botanical AO & `species_id` material branching:
    #   0 = meadow grass, 1 = broad fern leaf, 2 = dry golden reed/wheat, 3+ = stylized cel botanical
    var root_ao = Float32(0.28) + Float32(0.72) * h_frac
    var is_fern = species.eq(UInt32(1))
    var is_reed = species.eq(UInt32(2))
    var is_cel = species.ge(UInt32(3))

    var tip_r = select_f(is_reed, dsl.f32(1.42), select_f(is_fern, dsl.f32(0.88), dsl.f32(1.18)))
    var tip_g = select_f(is_reed, dsl.f32(1.22), select_f(is_fern, dsl.f32(1.24), dsl.f32(1.32)))
    var tip_b = select_f(is_reed, dsl.f32(0.62), select_f(is_fern, dsl.f32(0.78), dsl.f32(0.85)))
    var tip_col = GpuVec3(tint.x() * tip_r, tint.y() * tip_g, tint.z() * tip_b)
    var albedo = mix_vec3(tint * Float32(0.55), tip_col, h_frac)

    # Two-sided wrapped Lambertian diffuse + backlit subsurface leaf transmission (+ live AaaCelParams ramp for species >= 3)
    var ndl_raw = dot(n, sun_dir)
    var wrap_bias = select_f(is_fern, dsl.f32(0.45), dsl.f32(0.35))
    var wrap_ndl_pbr = clamp_f((max_f(ndl_raw, dsl.f32(0.0) - ndl_raw) + wrap_bias) * Float32(0.74), Float32(0.0), Float32(1.0))
    var back_cos = clamp_f(dot(v_dir, dsl.vec3_const(0.0, 0.0, 0.0) - sun_dir), Float32(0.0), Float32(1.0))
    var sss_gain = select_f(is_fern, dsl.f32(0.78), select_f(is_reed, dsl.f32(0.35), dsl.f32(0.55)))
    var sss = pow_f(back_cos, dsl.f32(3.0)) * (Float32(0.25) + Float32(0.75) * h_frac) * sss_gain

    var direct = sun_rgb * ((wrap_ndl_pbr * Float32(0.318309886) + sss) * vsm_vis)
    var lit_pbr = albedo * (direct + sky_amb * Float32(0.85)) * root_ao

    # Read companion `AaaCelParams` table from `b_globals` (`AAA_GLOBALS_CEL_COUNT_WORD` / `AAA_GLOBALS_CEL_TABLE_WORD`):
    # when `push[12]` (`FoliageFieldConfig.material_id`) != 0, scan the cel table by exact `material_id`;
    # only fall back to `FOLIAGE_CEL_SLOT_BASE = 3` when `material_id == 0` (unset) and `species >= 3` (#015).
    var cel_thresh = dsl.var_f32_const(0.48)
    var cel_feather = dsl.var_f32_const(0.015)
    var cel_amb = dsl.var_f32_const(0.32)
    var cel_sh_r = dsl.var_f32_const(0.58)
    var cel_sh_g = dsl.var_f32_const(0.40)
    var cel_sh_b = dsl.var_f32_const(0.44)
    var cel_rim_r = dsl.var_f32_const(0.0)
    var cel_rim_g = dsl.var_f32_const(0.0)
    var cel_rim_b = dsl.var_f32_const(0.0)
    var cel_rim_pow = dsl.var_f32_const(3.5)
    var cel_rim_th = dsl.var_f32_const(0.65)
    var lit_r = dsl.var_f32(lit_pbr.x())
    var lit_g = dsl.var_f32(lit_pbr.y())
    var lit_b = dsl.var_f32(lit_pbr.z())

    var cel_e_v = dsl.var_u32(dsl.u32(0xFFFFFFFF))
    var n_cel_raw = b_globals.load_u32(dsl.u32(UInt32(AAA_GLOBALS_CEL_COUNT_WORD)))
    var n_cel = GpuU32(dsl.mod_addr, raw[].umin(n_cel_raw.id, raw[].uint(UInt32(AAA_MAX_CEL_MATERIALS))))
    var has_mat_id = foliage_mat_id.ne(UInt32(0))
    dsl.if_then(has_mat_id)
    var target_mat16 = foliage_mat_id & UInt32(0xFFFF)
    var ci_v = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var ci = ci_v.get()
    dsl.break_if(ci.ge(n_cel))
    var scan_off = dsl.u32(UInt32(AAA_GLOBALS_CEL_TABLE_WORD)) + ci * UInt32(AAA_CEL_ENTRY_WORDS)
    var w0_e = b_globals.load_u32(scan_off)
    dsl.if_then((w0_e & UInt32(0xFFFF)).eq(target_mat16))
    cel_e_v.set(scan_off)
    dsl.break_if(dsl.u32(1).eq(UInt32(1)))
    dsl.end_if()
    ci_v.set(ci + UInt32(1))
    dsl.end_loop()
    dsl.else_branch()
    var has_foliage_cel = is_cel & n_cel.ge(UInt32(FOLIAGE_CEL_SLOT_BASE + 1))
    dsl.if_then(has_foliage_cel)
    var sp_slot = dsl.u32(UInt32(FOLIAGE_CEL_SLOT_BASE)) + (species - UInt32(3))
    var max_idx = n_cel - UInt32(1)
    var cel_idx = GpuU32(dsl.mod_addr, raw[].umin(sp_slot.id, max_idx.id))
    cel_e_v.set(dsl.u32(UInt32(AAA_GLOBALS_CEL_TABLE_WORD)) + cel_idx * UInt32(AAA_CEL_ENTRY_WORDS))
    dsl.end_if()
    dsl.end_if()

    var cel_e = cel_e_v.get()
    var found_cel = cel_e.ne(UInt32(0xFFFFFFFF))
    var apply_cel = found_cel | is_cel
    dsl.if_then(apply_cel)
    dsl.if_then(found_cel)
    cel_sh_r.set(b_globals.load_f32(cel_e + UInt32(2)))
    cel_sh_g.set(b_globals.load_f32(cel_e + UInt32(3)))
    cel_sh_b.set(b_globals.load_f32(cel_e + UInt32(4)))
    cel_thresh.set(b_globals.load_f32(cel_e + UInt32(5)))
    cel_feather.set(max_f(b_globals.load_f32(cel_e + UInt32(6)), Float32(0.001)))
    cel_rim_r.set(b_globals.load_f32(cel_e + UInt32(7)))
    cel_rim_g.set(b_globals.load_f32(cel_e + UInt32(8)))
    cel_rim_b.set(b_globals.load_f32(cel_e + UInt32(9)))
    cel_rim_pow.set(max_f(b_globals.load_f32(cel_e + UInt32(10)), Float32(0.5)))
    cel_rim_th.set(clamp_f(b_globals.load_f32(cel_e + UInt32(11)), Float32(0.05), Float32(0.98)))
    cel_amb.set(max_f(b_globals.load_f32(cel_e + UInt32(23)), Float32(0.02)))
    dsl.end_if()
    var cel_sig = wrap_ndl_pbr * vsm_vis
    var c_th = cel_thresh.get()
    var c_fe = cel_feather.get()
    var c_t = clamp_f((cel_sig - (c_th - c_fe)) / (c_fe * Float32(2.0)), Float32(0.0), Float32(1.0))
    var c_step = c_t * c_t * (Float32(3.0) - c_t * Float32(2.0))
    var sh_tint = GpuVec3(cel_sh_r.get(), cel_sh_g.get(), cel_sh_b.get()) * cel_amb.get()
    var cel_band = mix_vec3(sh_tint, dsl.vec3_const(1.0, 1.0, 1.0), c_step)
    var ndv_abs = clamp_f(max_f(dot(n, v_dir), dsl.f32(0.0) - dot(n, v_dir)), Float32(0.0), Float32(1.0))
    var rim_f = pow_f(max_f(dsl.f32(1.0) - ndv_abs, Float32(0.0)), cel_rim_pow.get())
    var rim_mask = select_f(rim_f.gt(cel_rim_th.get()), dsl.f32(1.0), dsl.f32(0.0)) * c_step * h_frac
    var rim_add = GpuVec3(cel_rim_r.get(), cel_rim_g.get(), cel_rim_b.get()) * rim_mask
    var key_rad = sun_rgb * Float32(0.318309886) + sky_amb * Float32(0.65)
    var lit_cel = GpuVec3(
        albedo.x() * cel_band.x() * key_rad.x() * root_ao + rim_add.x(),
        albedo.y() * cel_band.y() * key_rad.y() * root_ao + rim_add.y(),
        albedo.z() * cel_band.z() * key_rad.z() * root_ao + rim_add.z(),
    )
    lit_r.set(lit_cel.x())
    lit_g.set(lit_cel.y())
    lit_b.set(lit_cel.z())
    dsl.end_if()

    # Clustered punctual lights (`BIND_FOLIAGE_CLUSTERS` -> `ring_clusters[cur_slot]`, #015):
    # evaluates two-sided wrapped Lambertian + backlit SSS for PBR grass and cel-stepped Lambertian
    # using `(cel_thresh, cel_feather)` for `species >= 3` cel grass.
    var cl_buf = b_clusters.buf_id
    var cl_total = raw[].load_word(cl_buf, raw[].uint(0))
    var cl_add_r = raw[].fvar(raw[].float(0.0))
    var cl_add_g = raw[].fvar(raw[].float(0.0))
    var cl_add_b = raw[].fvar(raw[].float(0.0))
    raw[].begin_if(raw[].ine(cl_total, raw[].uint(0)))
    var cl_near = raw[].nmax(raw[].float(0.01), raw[].load_float(cl_buf, raw[].uint(1)))
    var cl_log_ratio = raw[].nmax(raw[].float(1e-4), raw[].load_float(cl_buf, raw[].uint(3)))
    var cl_x = raw[].umin(
        raw[].uint(UInt32(AAA_CLUSTER_X - 1)),
        raw[].udiv(raw[].imul(px.id, raw[].uint(UInt32(AAA_CLUSTER_X))), raw[].umax(render_w.id, raw[].uint(1))),
    )
    var cl_y = raw[].umin(
        raw[].uint(UInt32(AAA_CLUSTER_Y - 1)),
        raw[].udiv(raw[].imul(py.id, raw[].uint(UInt32(AAA_CLUSTER_Y))), raw[].umax(render_h.id, raw[].uint(1))),
    )
    var cl_znorm = raw[].nclamp(
        raw[].fdiv(raw[].log2(raw[].nmax(raw[].float(1.0), raw[].fdiv(lin_z.id, cl_near))), cl_log_ratio),
        raw[].float(0.0),
        raw[].float(0.9999),
    )
    var cl_z = raw[].umin(
        raw[].uint(UInt32(AAA_CLUSTER_Z - 1)),
        raw[].saturate_uint(raw[].fmul(cl_znorm, raw[].float(Float32(AAA_CLUSTER_Z)))),
    )
    var cl_id = raw[].iadd(
        raw[].imul(cl_z, raw[].uint(UInt32(AAA_CLUSTER_X * AAA_CLUSTER_Y))),
        raw[].iadd(raw[].imul(cl_y, raw[].uint(UInt32(AAA_CLUSTER_X))), cl_x),
    )
    var cl_cnt = raw[].umin(
        raw[].uint(UInt32(AAA_MAX_LIGHTS_PER_CLUSTER)),
        raw[].load_word(cl_buf, raw[].iadd(raw[].uint(UInt32(AAA_CLUSTER_COUNTS_BASE)), cl_id)),
    )
    var cl_list = raw[].iadd(
        raw[].uint(UInt32(AAA_CLUSTER_INDICES_BASE)),
        raw[].imul(cl_id, raw[].uint(UInt32(AAA_MAX_LIGHTS_PER_CLUSTER))),
    )
    var cl_cth = cel_thresh.get().id
    var cl_cfe = cel_feather.get().id
    var cl_inv_2fe = raw[].fdiv(raw[].float(1.0), raw[].nmax(raw[].float(0.002), raw[].fmul(cl_cfe, raw[].float(2.0))))
    var cl_th_lo = raw[].fsub(cl_cth, cl_cfe)
    var cl_k = raw[].uvar(raw[].uint(0))
    raw[].begin_loop()
    var ki = raw[].load_u(cl_k)
    raw[].break_if(raw[].uge(ki, cl_cnt))
    var li = raw[].load_word(cl_buf, raw[].iadd(cl_list, ki))
    var l_off = raw[].iadd(
        raw[].uint(UInt32(AAA_CLUSTER_LIGHTS_BASE)),
        raw[].imul(li, raw[].uint(UInt32(AAA_CLUSTER_LIGHT_WORDS))),
    )
    var lpx = raw[].load_float(cl_buf, l_off)
    var lpy = raw[].load_float(cl_buf, raw[].iadd(l_off, raw[].uint(1)))
    var lpz = raw[].load_float(cl_buf, raw[].iadd(l_off, raw[].uint(2)))
    var lrad = raw[].nmax(raw[].float(0.1), raw[].load_float(cl_buf, raw[].iadd(l_off, raw[].uint(3))))
    var lrr = raw[].load_float(cl_buf, raw[].iadd(l_off, raw[].uint(4)))
    var lrg = raw[].load_float(cl_buf, raw[].iadd(l_off, raw[].uint(5)))
    var lrb = raw[].load_float(cl_buf, raw[].iadd(l_off, raw[].uint(6)))
    var lkind = raw[].bit_and(raw[].load_word(cl_buf, raw[].iadd(l_off, raw[].uint(7))), raw[].uint(0xFF))
    var laux_x = raw[].load_float(cl_buf, raw[].iadd(l_off, raw[].uint(8)))
    var laux_y = raw[].load_float(cl_buf, raw[].iadd(l_off, raw[].uint(9)))
    var laux_z = raw[].load_float(cl_buf, raw[].iadd(l_off, raw[].uint(10)))
    var lp0 = raw[].load_float(cl_buf, raw[].iadd(l_off, raw[].uint(11)))
    var lp1 = raw[].load_float(cl_buf, raw[].iadd(l_off, raw[].uint(15)))

    var rlx = raw[].fsub(lpx, wpos.x().id)
    var rly = raw[].fsub(lpy, wpos.y().id)
    var rlz = raw[].fsub(lpz, wpos.z().id)
    var d2 = raw[].fma(rlx, rlx, raw[].fma(rly, rly, raw[].fmul(rlz, rlz)))
    var r2 = raw[].fmul(lrad, lrad)
    raw[].begin_if(raw[].flt(d2, r2))
    var inv_d = raw[].inverse_sqrt(raw[].nmax(raw[].float(1e-6), d2))
    var ldx = raw[].fmul(rlx, inv_d)
    var ldy = raw[].fmul(rly, inv_d)
    var ldz = raw[].fmul(rlz, inv_d)
    var q = raw[].fdiv(d2, r2)
    var q2 = raw[].nclamp(raw[].fsub(raw[].float(1.0), raw[].fmul(q, q)), raw[].float(0.0), raw[].float(1.0))
    var atten_v = raw[].fvar(raw[].fdiv(raw[].fmul(q2, q2), raw[].fadd(d2, raw[].float(0.25))))
    raw[].begin_if(raw[].ieq(lkind, raw[].uint(AAA_LIGHT_SPOT)))
    var cos_c = raw[].fneg(raw[].fma(ldx, laux_x, raw[].fma(ldy, laux_y, raw[].fmul(ldz, laux_z))))
    var sw = raw[].nclamp(raw[].fmul(raw[].fsub(cos_c, lp0), lp1), raw[].float(0.0), raw[].float(1.0))
    raw[].store(atten_v, raw[].fmul(raw[].load_f(atten_v), raw[].fmul(sw, sw)))
    raw[].end_if()
    var l_nd = raw[].fabs(raw[].fma(n.x().id, ldx, raw[].fma(n.y().id, ldy, raw[].fmul(n.z().id, ldz))))
    var l_wrap = raw[].nclamp(raw[].fmul(raw[].fadd(l_nd, wrap_bias.id), raw[].float(0.74)), raw[].float(0.0), raw[].float(1.0))
    var l_back = raw[].nclamp(
        raw[].fneg(raw[].fma(v_dir.x().id, ldx, raw[].fma(v_dir.y().id, ldy, raw[].fmul(v_dir.z().id, ldz)))),
        raw[].float(0.0),
        raw[].float(1.0),
    )
    var l_sss = raw[].fmul(
        raw[].fmul(raw[].fmul(l_back, l_back), l_back),
        raw[].fmul(raw[].fma(h_frac.id, raw[].float(0.75), raw[].float(0.25)), raw[].fmul(sss_gain.id, raw[].float(0.6))),
    )
    var l_pbr_k = raw[].fma(l_wrap, raw[].float(0.318309886), l_sss)
    var l_ct = raw[].nclamp(raw[].fmul(raw[].fsub(l_wrap, cl_th_lo), cl_inv_2fe), raw[].float(0.0), raw[].float(1.0))
    var l_cstep = raw[].fmul(raw[].fmul(l_ct, l_ct), raw[].fma(l_ct, raw[].float(-2.0), raw[].float(3.0)))
    var l_cel_k = raw[].fmul(l_cstep, raw[].float(0.318309886))
    var l_eff = raw[].fmul(raw[].select_f(apply_cel.id, l_cel_k, l_pbr_k), raw[].load_f(atten_v))
    raw[].store(cl_add_r, raw[].fma(lrr, l_eff, raw[].load_f(cl_add_r)))
    raw[].store(cl_add_g, raw[].fma(lrg, l_eff, raw[].load_f(cl_add_g)))
    raw[].store(cl_add_b, raw[].fma(lrb, l_eff, raw[].load_f(cl_add_b)))
    raw[].end_if()
    raw[].store(cl_k, raw[].iadd(ki, raw[].uint(1)))
    raw[].end_loop()
    raw[].end_if()

    var cl_irrad = GpuVec3(
        dsl.mod_addr,
        raw[].load_f(cl_add_r),
        raw[].load_f(cl_add_g),
        raw[].load_f(cl_add_b),
    )
    var cl_lit = albedo * cl_irrad * root_ao
    var lit = GpuVec3(lit_r.get() + cl_lit.x(), lit_g.get() + cl_lit.y(), lit_b.get() + cl_lit.z())

    var pix = py * render_w + px
    var h_off = b_hdr.base_word(pix)
    b_hdr.store_f32(h_off + UInt32(0), lit.x())
    b_hdr.store_f32(h_off + UInt32(1), lit.y())
    b_hdr.store_f32(h_off + UInt32(2), lit.z())
    b_hdr.store_f32(h_off + UInt32(3), lin_z)
    b_hdr.store_f32(h_off + UInt32(4), vel_u)
    b_hdr.store_f32(h_off + UInt32(5), vel_v)
    var oct_n = emit_oct_encode_normal_spv(raw[], n.x().id, n.y().id, n.z().id)
    b_hdr.store_f32(h_off + UInt32(6), GpuF32(dsl.mod_addr, oct_n[0]))
    b_hdr.store_f32(h_off + UInt32(7), GpuF32(dsl.mod_addr, oct_n[1]))
    return dsl.finish()


# ============================================================================
# 6. Clustered Normal-Blended & Emissive Deferred Decal Descriptors
# ============================================================================

@fieldwise_init
struct DecalNormalBlendDesc(Copyable, Movable):
    """Clustered normal-blended & emissive OBB deferred decal descriptor extending `GpuDecalVolume`."""
    var center: Vec3
    var half_extents: Vec3
    var rotation: Quat
    var albedo_slot: UInt16
    var normal_slot: UInt16
    var orm_slot: UInt16
    var emissive_slot: UInt16
    var blend_flags: UInt16
    var normal_strength: Float32
    var emissive_strength: Float32
    var tint_rgb: Vec3
    var opacity: Float32
    var normal_fade_cos: Float32
    var sort_priority: UInt32

    @staticmethod
    def make_normal_decal(
        center: Vec3,
        half_extents: Vec3 = Vec3(1.5, 0.5, 1.5),
        rotation: Quat = Quat.identity(),
        albedo_slot: UInt16 = BINDLESS_SLOT_NONE,
        normal_slot: UInt16 = BINDLESS_SLOT_NONE,
        orm_slot: UInt16 = BINDLESS_SLOT_NONE,
        normal_strength: Float32 = 1.0,
        opacity: Float32 = 1.0,
    ) -> Self:
        return Self(
            center=center,
            half_extents=Vec3(
                max(Float32(1e-3), abs(half_extents.x)),
                max(Float32(1e-3), abs(half_extents.y)),
                max(Float32(1e-3), abs(half_extents.z)),
            ),
            rotation=rotation.normalized(),
            albedo_slot=albedo_slot,
            normal_slot=normal_slot,
            orm_slot=orm_slot,
            emissive_slot=BINDLESS_SLOT_NONE,
            blend_flags=DECAL_BLEND_ALBEDO | DECAL_BLEND_NORMAL | DECAL_BLEND_ROUGHNESS,
            normal_strength=_clamp_f32(normal_strength, Float32(0.0), Float32(2.0)),
            emissive_strength=Float32(0.0),
            tint_rgb=Vec3(1.0, 1.0, 1.0),
            opacity=_clamp_f32(opacity, Float32(0.0), Float32(1.0)),
            normal_fade_cos=Float32(0.25),
            sort_priority=UInt32(0),
        )

    def to_gpu_decal_volume(self) -> GpuDecalVolume:
        """Converts to Flint's core 24-word `GpuDecalVolume` with `normal_slot` & `DECAL_BLEND_NORMAL` wired."""
        var vol = GpuDecalVolume(
            center=self.center,
            half_extents=self.half_extents,
            rotation=self.rotation,
            albedo_slot=self.albedo_slot,
            opacity=self.opacity,
        )
        vol.normal_slot = self.normal_slot
        vol.orm_slot = self.orm_slot
        vol.blend_flags = self.blend_flags
        vol.tint_rgb = self.tint_rgb
        vol.normal_fade_cos = self.normal_fade_cos
        vol.sort_priority = self.sort_priority
        return vol^

    def obb_basis(self) -> Tuple[Vec3, Vec3, Vec3]:
        """Returns orthonormal `(tangent_x, up_y, bitangent_z)` axes of the decal OBB in world space."""
        var m = trs(Vec3(), self.rotation.normalized(), Vec3(1.0, 1.0, 1.0))
        var rx = _safe_unit_v3(Vec3(m.values[0], m.values[1], m.values[2]), Vec3(1.0, 0.0, 0.0))
        var ry = _safe_unit_v3(Vec3(m.values[4], m.values[5], m.values[6]), Vec3(0.0, 1.0, 0.0))
        var rz = _safe_unit_v3(Vec3(m.values[8], m.values[9], m.values[10]), Vec3(0.0, 0.0, 1.0))
        return (rx, ry, rz)

    def world_aabb(self) -> Tuple[Vec3, Vec3]:
        """Exact tight world-space AABB enclosing this oriented decal volume."""
        var basis = self.obb_basis()
        var rx = basis[0]
        var ry = basis[1]
        var rz = basis[2]
        var ex = abs(rx.x) * self.half_extents.x + abs(ry.x) * self.half_extents.y + abs(rz.x) * self.half_extents.z
        var ey = abs(rx.y) * self.half_extents.x + abs(ry.y) * self.half_extents.y + abs(rz.y) * self.half_extents.z
        var ez = abs(rx.z) * self.half_extents.x + abs(ry.z) * self.half_extents.y + abs(rz.z) * self.half_extents.z
        var ext = Vec3(ex, ey, ez)
        return (self.center - ext, self.center + ext)

    def pack_words(self) -> List[UInt32]:
        """Packs 24-word `GpuDecalVolume` plus 4 extension words (emissive slot, normal/emissive strengths)."""
        var base = self.to_gpu_decal_volume().pack_words()
        var out = List[UInt32](capacity=DECAL_NORMAL_BLEND_WORDS)
        for i in range(len(base)):
            out.append(base[i])
        out.append(UInt32(self.emissive_slot) | (UInt32(self.blend_flags) << UInt32(16)))
        out.append(bitcast[DType.uint32](self.normal_strength))
        out.append(bitcast[DType.uint32](self.emissive_strength))
        out.append(UInt32(0))
        return out^


def eval_rnm_normal_blend(
    base_normal: Vec3,
    decal_tangent_normal: Vec3,
    decal_tangent: Vec3,
    decal_bitangent: Vec3,
    decal_up: Vec3,
    weight: Float32,
) -> Vec3:
    """Reoriented Normal Mapping (RNM) blend combining a surface normal with an OBB decal tangent-space normal."""
    var bn = _safe_unit_v3(base_normal, Vec3(0.0, 1.0, 0.0))
    var w = _clamp_f32(weight, Float32(0.0), Float32(1.0))
    if w <= Float32(1e-5):
        return bn

    var dt = _safe_unit_v3(decal_tangent, Vec3(1.0, 0.0, 0.0))
    var db = _safe_unit_v3(decal_bitangent, Vec3(0.0, 0.0, 1.0))
    var dn_axis = _safe_unit_v3(decal_up, Vec3(0.0, 1.0, 0.0))

    # Project base normal into decal OBB frame (`z` is up along decal normal)
    var t = Vec3(bn.dot(dt), bn.dot(db), max(Float32(0.01), bn.dot(dn_axis)) + Float32(1.0))
    # Lerp decal tangent normal toward neutral (0, 0, 1) by weight
    var u_raw = Vec3(
        decal_tangent_normal.x * w,
        decal_tangent_normal.y * w,
        decal_tangent_normal.z * w + (Float32(1.0) - w),
    )
    var u_unit = _safe_unit_v3(u_raw, Vec3(0.0, 0.0, 1.0))
    var u = Vec3(-u_unit.x, -u_unit.y, u_unit.z)

    # RNM formula: r = t * dot(t, u) / t.z - u
    var r_local = t * (t.dot(u) / max(Float32(1e-4), t.z)) - u
    var r_world = dt * r_local.x + db * r_local.y + dn_axis * r_local.z
    return _safe_unit_v3(r_world, bn)


struct DecalClusterTable(Copyable, Movable):
    """3D clustered decal acceleration grid storing up to `max_per_cluster` decal IDs per cell."""
    var grid_x: Int
    var grid_y: Int
    var grid_z: Int
    var max_per_cluster: Int
    var world_min: Vec3
    var world_max: Vec3
    var cluster_counts: List[UInt32]
    var cluster_ids: List[UInt16]

    def __init__(
        out self,
        grid_x: Int = DECAL_CLUSTER_GRID_X,
        grid_y: Int = DECAL_CLUSTER_GRID_Y,
        grid_z: Int = DECAL_CLUSTER_GRID_Z,
        max_per_cluster: Int = DECAL_CLUSTER_MAX_PER_CELL,
        world_min: Vec3 = Vec3(-64.0, -16.0, -64.0),
        world_max: Vec3 = Vec3(64.0, 48.0, 64.0),
    ):
        self.grid_x = max(1, grid_x)
        self.grid_y = max(1, grid_y)
        self.grid_z = max(1, grid_z)
        self.max_per_cluster = max(1, max_per_cluster)
        self.world_min = world_min
        self.world_max = world_max
        var n_cells = self.grid_x * self.grid_y * self.grid_z
        self.cluster_counts = List[UInt32](length=n_cells, fill=UInt32(0))
        self.cluster_ids = List[UInt16](length=n_cells * self.max_per_cluster, fill=UInt16(0xFFFF))

    def cell_index(self, cx: Int, cy: Int, cz: Int) -> Int:
        return (cz * self.grid_y + cy) * self.grid_x + cx

    def query_point_decals(self, world_pt: Vec3) -> List[Int]:
        """Returns decal indices assigned to the cluster containing `world_pt`."""
        var out = List[Int]()
        var span = self.world_max - self.world_min
        if span.x <= Float32(1e-5) or span.y <= Float32(1e-5) or span.z <= Float32(1e-5):
            return out^
        var fx = (world_pt.x - self.world_min.x) / span.x
        var fy = (world_pt.y - self.world_min.y) / span.y
        var fz = (world_pt.z - self.world_min.z) / span.z
        if fx < Float32(0.0) or fx >= Float32(1.0) or fy < Float32(0.0) or fy >= Float32(1.0) or fz < Float32(0.0) or fz >= Float32(1.0):
            return out^
        var cx = min(self.grid_x - 1, max(0, Int(floor(Float64(fx) * Float64(self.grid_x)))))
        var cy = min(self.grid_y - 1, max(0, Int(floor(Float64(fy) * Float64(self.grid_y)))))
        var cz = min(self.grid_z - 1, max(0, Int(floor(Float64(fz) * Float64(self.grid_z)))))
        var cid = self.cell_index(cx, cy, cz)
        var cnt = Int(self.cluster_counts[cid])
        var base = cid * self.max_per_cluster
        for i in range(cnt):
            out.append(Int(self.cluster_ids[base + i]))
        return out^

    def pack_gpu_words(self, n_decals: Int, enabled: Bool) -> List[UInt32]:
        """Packs 16-word header + `AAA_TOTAL_CLUSTERS` counts + packed `UInt16` decal ID pairs
        for direct upload into `BIND_AAA_CLUSTERS` at `AAA_DECAL_CLUSTER_HEADER_BASE`."""
        var n_cells = self.grid_x * self.grid_y * self.grid_z
        var max_per = min(self.max_per_cluster, AAA_DECAL_CLUSTER_MAX_PER_CELL)
        var id_words_per_cell = AAA_DECAL_CLUSTER_ID_WORDS_PER_CELL
        var counts_off = 16
        var ids_off = 16 + AAA_TOTAL_CLUSTERS
        var total = ids_off + AAA_TOTAL_CLUSTERS * id_words_per_cell
        var out = List[UInt32](length=total, fill=UInt32(0))
        var span = self.world_max - self.world_min
        var valid_span = (
            span.x > Float32(1e-5) and span.y > Float32(1e-5) and span.z > Float32(1e-5)
        )
        var valid_grid = (
            n_cells > 0
            and n_cells <= AAA_TOTAL_CLUSTERS
            and self.max_per_cluster <= AAA_DECAL_CLUSTER_MAX_PER_CELL
        )
        var eff_en = enabled and valid_span and valid_grid and n_decals > 8
        out[0] = UInt32(1) if eff_en else UInt32(0)
        out[1] = UInt32(self.grid_x)
        out[2] = UInt32(self.grid_y)
        out[3] = UInt32(self.grid_z)
        out[4] = UInt32(max_per)
        out[5] = bitcast[DType.uint32](self.world_min.x)
        out[6] = bitcast[DType.uint32](self.world_min.y)
        out[7] = bitcast[DType.uint32](self.world_min.z)
        var inv_x = (Float32(self.grid_x) / span.x) if valid_span else Float32(0.0)
        var inv_y = (Float32(self.grid_y) / span.y) if valid_span else Float32(0.0)
        var inv_z = (Float32(self.grid_z) / span.z) if valid_span else Float32(0.0)
        out[8] = bitcast[DType.uint32](inv_x)
        out[9] = bitcast[DType.uint32](inv_y)
        out[10] = bitcast[DType.uint32](inv_z)
        out[11] = UInt32(max(0, n_decals))
        if not eff_en:
            return out^
        for cid in range(n_cells):
            var cnt = min(UInt32(max_per), self.cluster_counts[cid])
            out[counts_off + cid] = cnt
            var src_base = cid * self.max_per_cluster
            var dst_base = ids_off + cid * id_words_per_cell
            for wi in range(id_words_per_cell):
                var lo = UInt32(self.cluster_ids[src_base + wi * 2]) if (wi * 2) < max_per else UInt32(0xFFFF)
                var hi = UInt32(self.cluster_ids[src_base + wi * 2 + 1]) if (wi * 2 + 1) < max_per else UInt32(0xFFFF)
                out[dst_base + wi] = (lo & UInt32(0xFFFF)) | ((hi & UInt32(0xFFFF)) << UInt32(16))
        return out^


def build_decal_cluster_table_from_volumes(
    decals: List[GpuDecalVolume],
    world_min: Vec3 = Vec3(-64.0, -16.0, -64.0),
    world_max: Vec3 = Vec3(64.0, 48.0, 64.0),
    grid_x: Int = DECAL_CLUSTER_GRID_X,
    grid_y: Int = DECAL_CLUSTER_GRID_Y,
    grid_z: Int = DECAL_CLUSTER_GRID_Z,
    max_per_cluster: Int = DECAL_CLUSTER_MAX_PER_CELL,
) -> DecalClusterTable:
    """Deterministically bins up to `AAA_MAX_DECALS` `GpuDecalVolume` OBBs into a 3D cluster table."""
    var n_decals = min(len(decals), AAA_MAX_DECALS)
    var eff_min = world_min
    var eff_max = world_max
    if n_decals > 0:
        # Auto-expand bounds if any decal lies outside default bounds so no decals are clipped
        var lo_all = decals[0].world_aabb()[0]
        var hi_all = decals[0].world_aabb()[1]
        for di in range(1, n_decals):
            var ab = decals[di].world_aabb()
            lo_all = Vec3(min(lo_all.x, ab[0].x), min(lo_all.y, ab[0].y), min(lo_all.z, ab[0].z))
            hi_all = Vec3(max(hi_all.x, ab[1].x), max(hi_all.y, ab[1].y), max(hi_all.z, ab[1].z))
        eff_min = Vec3(min(eff_min.x, lo_all.x - Float32(1.0)), min(eff_min.y, lo_all.y - Float32(1.0)), min(eff_min.z, lo_all.z - Float32(1.0)))
        eff_max = Vec3(max(eff_max.x, hi_all.x + Float32(1.0)), max(eff_max.y, hi_all.y + Float32(1.0)), max(eff_max.z, hi_all.z + Float32(1.0)))

    var table = DecalClusterTable(grid_x, grid_y, grid_z, max_per_cluster, eff_min, eff_max)
    var span = eff_max - eff_min
    if span.x <= Float32(1e-5) or span.y <= Float32(1e-5) or span.z <= Float32(1e-5):
        return table^

    var inv_x = Float32(table.grid_x) / span.x
    var inv_y = Float32(table.grid_y) / span.y
    var inv_z = Float32(table.grid_z) / span.z

    for di in range(n_decals):
        var aabb = decals[di].world_aabb()
        var lo = aabb[0]
        var hi = aabb[1]
        if hi.x < eff_min.x or lo.x > eff_max.x or hi.y < eff_min.y or lo.y > eff_max.y or hi.z < eff_min.z or lo.z > eff_max.z:
            continue
        var x0 = max(0, min(table.grid_x - 1, Int(floor(Float64((lo.x - eff_min.x) * inv_x)))))
        var x1 = max(0, min(table.grid_x - 1, Int(floor(Float64((hi.x - eff_min.x) * inv_x)))))
        var y0 = max(0, min(table.grid_y - 1, Int(floor(Float64((lo.y - eff_min.y) * inv_y)))))
        var y1 = max(0, min(table.grid_y - 1, Int(floor(Float64((hi.y - eff_min.y) * inv_y)))))
        var z0 = max(0, min(table.grid_z - 1, Int(floor(Float64((lo.z - eff_min.z) * inv_z)))))
        var z1 = max(0, min(table.grid_z - 1, Int(floor(Float64((hi.z - eff_min.z) * inv_z)))))

        for cz in range(z0, z1 + 1):
            for cy in range(y0, y1 + 1):
                for cx in range(x0, x1 + 1):
                    var cid = table.cell_index(cx, cy, cz)
                    var cur = Int(table.cluster_counts[cid])
                    if cur < table.max_per_cluster:
                        table.cluster_ids[cid * table.max_per_cluster + cur] = UInt16(di)
                        table.cluster_counts[cid] = UInt32(cur + 1)

    return table^


def build_decal_cluster_table(
    decals: List[DecalNormalBlendDesc],
    world_min: Vec3 = Vec3(-64.0, -16.0, -64.0),
    world_max: Vec3 = Vec3(64.0, 48.0, 64.0),
    grid_x: Int = DECAL_CLUSTER_GRID_X,
    grid_y: Int = DECAL_CLUSTER_GRID_Y,
    grid_z: Int = DECAL_CLUSTER_GRID_Z,
    max_per_cluster: Int = DECAL_CLUSTER_MAX_PER_CELL,
) -> DecalClusterTable:
    """Deterministically bins up to `AAA_MAX_DECALS` OBB decals into a 3D cluster acceleration grid."""
    var table = DecalClusterTable(grid_x, grid_y, grid_z, max_per_cluster, world_min, world_max)
    var span = world_max - world_min
    if span.x <= Float32(1e-5) or span.y <= Float32(1e-5) or span.z <= Float32(1e-5):
        return table^

    var inv_x = Float32(table.grid_x) / span.x
    var inv_y = Float32(table.grid_y) / span.y
    var inv_z = Float32(table.grid_z) / span.z

    var n_decals = min(len(decals), AAA_MAX_DECALS)
    for di in range(n_decals):
        var aabb = decals[di].world_aabb()
        var lo = aabb[0]
        var hi = aabb[1]
        if hi.x < world_min.x or lo.x > world_max.x or hi.y < world_min.y or lo.y > world_max.y or hi.z < world_min.z or lo.z > world_max.z:
            continue
        var x0 = max(0, min(table.grid_x - 1, Int(floor(Float64((lo.x - world_min.x) * inv_x)))))
        var x1 = max(0, min(table.grid_x - 1, Int(floor(Float64((hi.x - world_min.x) * inv_x)))))
        var y0 = max(0, min(table.grid_y - 1, Int(floor(Float64((lo.y - world_min.y) * inv_y)))))
        var y1 = max(0, min(table.grid_y - 1, Int(floor(Float64((hi.y - world_min.y) * inv_y)))))
        var z0 = max(0, min(table.grid_z - 1, Int(floor(Float64((lo.z - world_min.z) * inv_z)))))
        var z1 = max(0, min(table.grid_z - 1, Int(floor(Float64((hi.z - world_min.z) * inv_z)))))

        for cz in range(z0, z1 + 1):
            for cy in range(y0, y1 + 1):
                for cx in range(x0, x1 + 1):
                    var cid = table.cell_index(cx, cy, cz)
                    var cur = Int(table.cluster_counts[cid])
                    if cur < table.max_per_cluster:
                        table.cluster_ids[cid * table.max_per_cluster + cur] = UInt16(di)
                        table.cluster_counts[cid] = UInt32(cur + 1)

    return table^
