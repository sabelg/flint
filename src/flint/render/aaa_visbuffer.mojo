"""Milestone 1 (`V12`): Vulkan 1.3 Hardware Graphics `VK_KHR_dynamic_rendering`
64-Bit Visibility Buffer, GPU Meshlet Compute Culler & Bindless `BC7/BC5` Resolve.

Architecture:
  1. `meshlet_cull_shader()` (Compute): Evaluates `(Instance, Meshlet)` pairs against
     the view frustum, spherical backface normal cone, and Reverse-Z depth pyramid,
     emitting compact `VkDrawIndirectCommand` records + atomic count for
     `vkCmdDrawIndirectCount`.
  2. `visbuffer_vertex_shader()` + `visbuffer_fragment_shader()` (Hardware Graphics):
     Vertex-pulling Reverse-Z `[1 -> 0]` hardware rasterizer writing lossless 64-bit
     `( (inst_id << 16) | (meshlet_id + 1), (material_id << 16) | local_prim_id )`
     into `VK_FORMAT_R32G32_UINT` + `VK_FORMAT_D32_SFLOAT` (`EarlyFragmentTests`).
  3. Analytic Ray-Triangle Differential Helper (`emit_ray_barycentrics`):
     Computes exact perspective-correct barycentrics at `(x, y)`, `(x+1, y)`, and
     `(x, y+1)` to drive `OpImageSampleExplicitLod(..., Grad, ddx_uv, ddy_uv)` on
     bindless `16x` anisotropic `BC7` / `BC5` / `BC6H` `VkImage`s with zero quad overdraw!
"""
from std.math import floor, max, min
from flint.core.math import Vec3
from flint.render.spirv import (
    AaaSpirvModule,
    DECORATION_BINDING,
    DECORATION_DESCRIPTOR_SET,
    DIM_2D,
    MODEL_GL_COMPUTE,
    MODEL_VERTEX,
    MODEL_FRAGMENT,
    OP_DECORATE,
    OP_TYPE_IMAGE,
    OP_TYPE_POINTER,
    OP_VARIABLE,
    STORAGE_INPUT,
    STORAGE_OUTPUT,
    STORAGE_UNIFORM_CONSTANT,
    OP_LOAD,
    OP_STORE,
    emit,
)

# Unified AAA Descriptor Set 0 Layout
comptime BIND_AAA_VERTICES: Int = 0      # AAA_VERTEX_WORDS (12) per vertex
comptime BIND_AAA_INDICES: Int = 1       # 3 UInt32s per triangle
comptime BIND_AAA_MESHLETS: Int = 2      # AAA_MESHLET_WORDS (12) per meshlet
comptime BIND_AAA_INSTANCES: Int = 3     # AAA_INSTANCE_WORDS (40) per instance (cur Mat4 + prev Mat4 + meshlet/skin range)
comptime AAA_INSTANCE_PARAM_WORD: Int = 19  # Unused affine bottom-left entry of prev_world_mat (`16 + 3`), holds per-instance `instance_param: Float32`!
comptime AAA_INSTANCE_TINT_WORD: Int = 23   # Unused affine bottom entry of prev_world_mat (`16 + 7`), holds packed per-instance RGB tint (`tint_rgb_u24`, #079)!
comptime AAA_INSTANCE_TINT_VALID_BIT: UInt32 = UInt32(0x01000000)
comptime BIND_AAA_MATERIALS: Int = 4     # AAA_MATERIAL_WORDS (28) per enterprise BSDF material
comptime AAA_VIS_MATERIAL_WORDS: Int = 28
comptime IMAGE_FORMAT_R32F: UInt32 = 3   # SPIR-V Image Format R32f (mandatory core Vulkan storage image format)
comptime BIND_AAA_INDIRECT: Int = 5      # Word 0 = atomic draw count; Word 4+ = VkDrawIndirectCommand[N] (4 words each)
comptime BIND_AAA_GLOBALS: Int = 6       # Camera basis, ViewProj, Light, VSM matrix, SH9 irradiance, flags
comptime BIND_AAA_HDR_OUT: Int = 7       # Linear RGBA32F (4 floats/pixel) HDR resolve buffer + moments
comptime BIND_AAA_HISTORY: Int = 8       # TSR v2 / SVGF history RGBA32F + lock confidence
comptime BIND_AAA_VSM_TABLE: Int = 9     # 128x128 Virtual Shadow Map page table + request flags
comptime BIND_AAA_SURFCACHE: Int = 10    # Direct-lit Lumen-style per-triangle/meshlet Surface Cache RGBE/Float3
comptime BIND_AAA_OIT_NODES: Int = 11    # Per-pixel 4-layer exact short-stack OIT + 6-way volumetric plumes
comptime BIND_AAA_CLUSTERS: Int = 12     # 16x9x24 Log-Z Clustered Punctual & Heitz LTC Area Lights (V18)
comptime BIND_AAA_SKINNING: Int = 13     # Dual-Quaternion Bone Palettes + Bind-Pose + Prev Skinned Verts (V18)
comptime BIND_AAA_WORKLIST: Int = 13     # 1D Compacted Meshlet Cull Worklist (2 words/entry: `inst_idx, ml_id`)
comptime BIND_AAA_POST_SCRATCH: Int = 14 # Auto-Exposure Histogram + 5-Mip Dual-Kawase Bloom + Bokeh DoF (V19)
comptime BIND_AAA_CANDIDATES: Int = 14   # Two-Phase Hi-Z Occluded Candidates Queue (2 words/entry: `inst_idx, ml_id`)
comptime BIND_AAA_DRAW_PAIRS: Int = 15   # GPU Draw `(inst_id, ml_id)` pairs indexed by `gl_InstanceIndex`
comptime BIND_AAA_FLVM_PAGE_POOL: Int = 16  # Dedicated non-aliased resident `FLVM` page-pool SSBO (#003/#065)
comptime BIND_AAA_FLVM_RESIDENCY: Int = 17  # Dedicated non-aliased 12-word/slot `FLVM` residency + bounds table (#003/#065)
comptime AAA_FLVM_RESIDENCY_WORDS: Int = 12 # [0..3]=toc/tri|ml/bytes/flags|mat, [4..7]=sphere(cx,cy,cz,r), [8..11]=cone(ax,ay,az,sin)
comptime AAA_INSTANCE_FLVM_PAGE_BIT: UInt32 = UInt32(0x00100000)  # Instance `w39` bit 20: stream from `FLVM` page pool
comptime AAA_STORAGE_COUNT: Int = 18

comptime BIND_AAA_VIS_TEX: Int = 18      # usampler2D (VK_FORMAT_R32G32_UINT VisBuffer)
comptime BIND_AAA_DEPTH_TEX: Int = 19    # sampler2D  (VK_FORMAT_D32_SFLOAT Reverse-Z Depth)
comptime BIND_AAA_VSM_TEX: Int = 20      # sampler2D  (VK_FORMAT_R32_SFLOAT / D32_SFLOAT Physical VSM Page Pool)
comptime BIND_AAA_ENV_CUBE: Int = 21     # samplerCube (VK_FORMAT_BC6H_UFLOAT 6-Mip Split-Sum GGX Cubemap)
comptime BIND_AAA_BRDF_LUT: Int = 22     # sampler2D  (VK_FORMAT_R16G16_SFLOAT Split-Sum Multi-Scatter LUT)
comptime BIND_AAA_LTC_LUT: Int = 23      # sampler2D  (VK_FORMAT_R16G16_SFLOAT Heitz LTC 64x64 Inverse-Matrix LUT)
comptime AAA_SINGLE_SAMPLERS: Int = 6

comptime BIND_AAA_BINDLESS_TEX: Int = 24 # sampler2D[AAA_MAX_BINDLESS] (BC7_UNORM, BC7_SRGB, BC5_UNORM, BC6H_UFLOAT)
comptime AAA_MAX_BINDLESS: Int = 4096
comptime BIND_AAA_TLAS: Int = 25         # accelerationStructureKHR (Hardware BLAS/TLAS for SPV_KHR_ray_query)
comptime BIND_AAA_SWAPCHAIN_IMG: Int = 26 # writeonly/readwrite storage image2D bound to acquired swapchain image

comptime AAA_MAX_PACKED_MESHLET_ID: UInt32 = 0x3FFFFE  # 22-bit VisBuffer payload: 0 = sky, 1..0x3FFFFE = mesh ml_id + 1, 0x3FFFFF = impostor sentinel
comptime AAA_IMPOSTOR_MESHLET_SENTINEL: UInt32 = AAA_MAX_PACKED_MESHLET_ID  # Reserved ml_id (`0x3FFFFE`) for hemi-octahedral impostor VisBuffer pixels
comptime AAA_IMPOSTOR_VIS_ML_P1: UInt32 = AAA_MAX_PACKED_MESHLET_ID + 1     # Packed 22-bit VisBuffer0 lower payload (`0x3FFFFF`) skipped by mesh shade/tile passes
comptime AAA_MAX_PACKED_INSTANCES: UInt32 = 0x3FFFF    # 18-bit VisBuffer payload: inst_id in 0..262143
comptime AAA_HIZ_MAX_MIPS: Int = 8                    # Multi-mip Reverse-Z min-reduction Hi-Z pyramid (mips 0..7)

comptime AAA_PUSH_WORDS: Int = 16
comptime AAA_PUSH_BYTES: Int = 64

# Instance SSBO layout: 40 words (160 bytes) per instance
# [0..15]:  model_to_world Mat4 (column-major Float32[16])
# [16..31]: prev_model_to_world Mat4 (column-major Float32[16], for 3D per-pixel TSR/SVGF motion vectors!)
# [32]:     first_meshlet (UInt32)
# [33]:     meshlet_count (UInt32)
# [34]:     flags_and_material_override (UInt32: bit16 = is_skinned, bits[0..15] = 0xFFFF or material_override)
# [35]:     uniform_scale_bits (Float32: max axis scale for bounding sphere radius)
# [36]:     skin_bind_first_slot (UInt32: base vertex slot in BIND_AAA_SKINNING, 0 if static)
# [37]:     mesh_first_vertex (UInt32: CookedMeshEntry.first_vertex in BIND_AAA_VERTICES)
# [38]: first index. [39]: material ID, draw flags and alpha threshold.
comptime AAA_INSTANCE_WORDS: Int = 40


@always_inline
def pack_instance_tint_rgb(tint: Vec3) -> UInt32:
    """Packs per-instance RGB shade tint `[0.0 .. ~1.992]` into `AAA_INSTANCE_TINT_WORD` (`u8/128` fixed-point + valid bit #079).
    Exact at `0.0`, `0.5`, `1.0`, `1.5`; returns `0` for neutral `(1.0, 1.0, 1.0)` so untouched affine padding decodes identically."""
    var r = max(Float32(0.0), min(Float32(255.0 / 128.0), tint.x))
    var g = max(Float32(0.0), min(Float32(255.0 / 128.0), tint.y))
    var b = max(Float32(0.0), min(Float32(255.0 / 128.0), tint.z))
    var r8 = UInt32(max(0, min(255, Int(floor(r * Float32(128.0) + Float32(0.5))))))
    var g8 = UInt32(max(0, min(255, Int(floor(g * Float32(128.0) + Float32(0.5))))))
    var b8 = UInt32(max(0, min(255, Int(floor(b * Float32(128.0) + Float32(0.5))))))
    if r8 == UInt32(128) and g8 == UInt32(128) and b8 == UInt32(128):
        return UInt32(0)
    return AAA_INSTANCE_TINT_VALID_BIT | r8 | (g8 << UInt32(8)) | (b8 << UInt32(16))


@always_inline
def unpack_instance_tint_rgb(packed: UInt32) -> Vec3:
    """CPU reference decoder for `AAA_INSTANCE_TINT_WORD` (`0` -> neutral `(1.0, 1.0, 1.0)`, #079)."""
    if packed == UInt32(0):
        return Vec3(1.0, 1.0, 1.0)
    var inv = Float32(1.0 / 128.0)
    var r = Float32(Int(packed & UInt32(0xFF))) * inv
    var g = Float32(Int((packed >> UInt32(8)) & UInt32(0xFF))) * inv
    var b = Float32(Int((packed >> UInt32(16)) & UInt32(0xFF))) * inv
    return Vec3(r, g, b)


def emit_decode_instance_tint_rgb_spv(
    mut s: AaaSpirvModule,
    b_instances: UInt32,
    inst_base: UInt32,
    is_furnace: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Decodes per-instance RGB shade tint from `AAA_INSTANCE_TINT_WORD` (`0` or `is_furnace` -> `(1, 1, 1)`, #079)."""
    var w = s.load_word(b_instances, s.iadd(inst_base, s.uint(UInt32(AAA_INSTANCE_TINT_WORD))))
    var has_tint = s.logical_and(s.logical_not(is_furnace), s.ine(w, s.uint(0)))
    var inv = s.float(1.0 / 128.0)
    var tr = s.fmul(s.float_from_uint(s.bit_and(w, s.uint(0xFF))), inv)
    var tg = s.fmul(s.float_from_uint(s.bit_and(s.shr(w, s.uint(8)), s.uint(0xFF))), inv)
    var tb = s.fmul(s.float_from_uint(s.bit_and(s.shr(w, s.uint(16)), s.uint(0xFF))), inv)
    return (
        s.select_f(has_tint, tr, s.float(1.0)),
        s.select_f(has_tint, tg, s.float(1.0)),
        s.select_f(has_tint, tb, s.float(1.0)),
    )

# Instance word 39 uses bits 19..31 for an alpha threshold in units of 1/4096.
# The raster passes forward these bits alongside the low-byte albedo texture index.
@always_inline
def pack_instance_alpha_cutoff(value: Float32, opacity: Float32 = 1) -> UInt32:
    # A glTF mask tests sampled alpha * baseColorFactor.a against alphaCutoff.
    if value > opacity:
        return UInt32(8191) << 19
    var threshold = value / opacity if opacity > 0 else Float32(0)
    return UInt32(Int(max(Float32(0), min(Float32(1), threshold)) * 4096 + Float32(0.5))) << 19


def emit_alpha_cutoff(mut s: AaaSpirvModule, flags: UInt32) -> UInt32:
    return s.fmul(s.float_from_uint(s.shr(flags, s.uint(19))), s.float(1.0 / 4096.0))


# Globals SSBO layout (`BIND_AAA_GLOBALS`, 128 words = 512 bytes):
# [0..15]:  view_proj Mat4 (Reverse-Z column-major Float32[16])
# [16..31]: prev_view_proj Mat4 (for 3D motion vectors)
# [32..34]: cam_pos (x, y, z)
# [35]:     near_z
# [36..38]: cam_fwd (x, y, z)
# [39]:     tan_half_fov_x
# [40..42]: cam_right (x, y, z)
# [43]:     tan_half_fov_y
# [44..46]: cam_up (x, y, z)
# [47]:     exposure
# [48..50]: sun_dir (toward light, unit Vec3: x, y, z)
# [51]:     sun_angular_radius (for PCSS blocker-search penumbra & RT soft shadow cone)
# [52..54]: sun_radiance (linear RGB)
# [55]:     ibl_intensity
# [56..71]: light_view_proj Mat4 (for 16k Virtual Shadow Map projection)
# [72..98]: SH9 diffuse irradiance (9 x Vec3 = 27 floats: [72..98])
# [99]:     render_flags (bit0=VSM, bit1=RT_Shadows, bit2=RT_Reflections, bit3=RT_SurfaceGI, bit4=Furnace_WhiteDome)
# [100]:    frame_index (UInt32)
# [101]:    jitter_x (Float32, pixels)
# [102]:    jitter_y (Float32, pixels)
# [103]:    env_mip_count (Float32, e.g. 5.0 for 6 mips 0..5)


def emit_vec3_dot(
    mut s: AaaSpirvModule,
    ax: UInt32,
    ay: UInt32,
    az: UInt32,
    bx: UInt32,
    by: UInt32,
    bz: UInt32,
) -> UInt32:
    return s.fma(ax, bx, s.fma(ay, by, s.fmul(az, bz)))


def emit_vec3_cross(
    mut s: AaaSpirvModule,
    ax: UInt32,
    ay: UInt32,
    az: UInt32,
    bx: UInt32,
    by: UInt32,
    bz: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    var cx = s.fsub(s.fmul(ay, bz), s.fmul(az, by))
    var cy = s.fsub(s.fmul(az, bx), s.fmul(ax, bz))
    var cz = s.fsub(s.fmul(ax, by), s.fmul(ay, bx))
    return (cx, cy, cz)


def emit_vec3_normalize(
    mut s: AaaSpirvModule,
    vx: UInt32,
    vy: UInt32,
    vz: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    var len2 = s.nmax(s.float(1e-12), emit_vec3_dot(s, vx, vy, vz, vx, vy, vz))
    var inv_l = s.inverse_sqrt(len2)
    return (s.fmul(vx, inv_l), s.fmul(vy, inv_l), s.fmul(vz, inv_l))


def emit_mat4_mul_point(
    mut s: AaaSpirvModule,
    buf: UInt32,
    mat_base: UInt32,
    px: UInt32,
    py: UInt32,
    pz: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    """Column-major `Mat4 * vec4(px, py, pz, 1.0)`."""
    var m0 = s.load_float(buf, mat_base)
    var m1 = s.load_float(buf, s.iadd(mat_base, s.uint(1)))
    var m2 = s.load_float(buf, s.iadd(mat_base, s.uint(2)))
    var m3 = s.load_float(buf, s.iadd(mat_base, s.uint(3)))
    var m4 = s.load_float(buf, s.iadd(mat_base, s.uint(4)))
    var m5 = s.load_float(buf, s.iadd(mat_base, s.uint(5)))
    var m6 = s.load_float(buf, s.iadd(mat_base, s.uint(6)))
    var m7 = s.load_float(buf, s.iadd(mat_base, s.uint(7)))
    var m8 = s.load_float(buf, s.iadd(mat_base, s.uint(8)))
    var m9 = s.load_float(buf, s.iadd(mat_base, s.uint(9)))
    var m10 = s.load_float(buf, s.iadd(mat_base, s.uint(10)))
    var m11 = s.load_float(buf, s.iadd(mat_base, s.uint(11)))
    var m12 = s.load_float(buf, s.iadd(mat_base, s.uint(12)))
    var m13 = s.load_float(buf, s.iadd(mat_base, s.uint(13)))
    var m14 = s.load_float(buf, s.iadd(mat_base, s.uint(14)))
    var m15 = s.load_float(buf, s.iadd(mat_base, s.uint(15)))

    var rx = s.fma(m0, px, s.fma(m4, py, s.fma(m8, pz, m12)))
    var ry = s.fma(m1, px, s.fma(m5, py, s.fma(m9, pz, m13)))
    var rz = s.fma(m2, px, s.fma(m6, py, s.fma(m10, pz, m14)))
    var rw = s.fma(m3, px, s.fma(m7, py, s.fma(m11, pz, m15)))
    return (rx, ry, rz, rw)


comptime AAA_GLOBALS_WIND_WORD: Int = 610
comptime AAA_INSTANCE_WIND_SHIFT: Int = 24


def emit_instance_point(
    mut s: AaaSpirvModule,
    b_instances: UInt32,
    b_globals: UInt32,
    b_verts: UInt32,
    inst_base: UInt32,
    v_base: UInt32,
    px: UInt32,
    py: UInt32,
    pz: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    """A vertex in world space: the instance's matrix, then wind sway."""
    var wp = emit_mat4_mul_point(s, b_instances, inst_base, px, py, pz)
    var w8 = s.bit_and(s.shr(s.load_word(b_instances, s.iadd(inst_base, s.uint(34))), s.uint(UInt32(AAA_INSTANCE_WIND_SHIFT))), s.uint(0xFF))
    var weight = s.nclamp(s.load_float(b_verts, s.iadd(v_base, s.uint(10))), s.float(0.0), s.float(1.0))
    var k = s.fmul(s.fmul(s.float_from_uint(w8), s.float(1.0 / 255.0)), weight)
    var g = UInt32(AAA_GLOBALS_WIND_WORD)
    var t = s.load_float(b_globals, s.uint(g))
    var dx = s.load_float(b_globals, s.uint(g + 1))
    var dz = s.load_float(b_globals, s.uint(g + 2))
    var amp = s.load_float(b_globals, s.uint(g + 3))
    var hz = s.load_float(b_globals, s.uint(g + 4))
    var gust = s.load_float(b_globals, s.uint(g + 5))
    var along = s.fma(wp[0], dx, s.fmul(wp[2], dz))
    var ph = s.fsub(s.fmul(t, s.fmul(hz, s.float(6.2831853))), s.fmul(along, s.float(0.35)))
    var wave = s.fma(s.fsin(ph), s.float(0.55), s.fmul(s.fsin(s.fadd(s.fmul(ph, s.float(2.37)), s.fmul(wp[0], s.float(0.9)))), s.float(0.2)))
    var gust_w = s.fmul(gust, s.fma(s.fsin(s.fsub(s.fmul(t, s.float(0.7)), s.fmul(along, s.float(0.05)))), s.float(0.5), s.float(0.5)))
    var off = s.fmul(s.fmul(amp, k), s.fadd(s.fadd(wave, s.float(0.35)), gust_w))
    var nx = s.fma(dx, off, wp[0])
    var nz = s.fma(dz, off, wp[2])
    var ny = s.fsub(wp[1], s.fmul(s.fmul(off, off), s.fmul(k, s.float(0.3))))
    return (nx, ny, nz, wp[3])


def emit_mat4_mul_dir(
    mut s: AaaSpirvModule,
    buf: UInt32,
    mat_base: UInt32,
    dx: UInt32,
    dy: UInt32,
    dz: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Column-major upper `3x3 * vec3(dx, dy, dz)`."""
    var m0 = s.load_float(buf, mat_base)
    var m1 = s.load_float(buf, s.iadd(mat_base, s.uint(1)))
    var m2 = s.load_float(buf, s.iadd(mat_base, s.uint(2)))
    var m4 = s.load_float(buf, s.iadd(mat_base, s.uint(4)))
    var m5 = s.load_float(buf, s.iadd(mat_base, s.uint(5)))
    var m6 = s.load_float(buf, s.iadd(mat_base, s.uint(6)))
    var m8 = s.load_float(buf, s.iadd(mat_base, s.uint(8)))
    var m9 = s.load_float(buf, s.iadd(mat_base, s.uint(9)))
    var m10 = s.load_float(buf, s.iadd(mat_base, s.uint(10)))

    var rx = s.fma(m0, dx, s.fma(m4, dy, s.fmul(m8, dz)))
    var ry = s.fma(m1, dx, s.fma(m5, dy, s.fmul(m9, dz)))
    var rz = s.fma(m2, dx, s.fma(m6, dy, s.fmul(m10, dz)))
    return (rx, ry, rz)


def _emit_uf16_to_f32(mut s: AaaSpirvModule, h_u16: UInt32) -> UInt32:
    """Exact 5-instruction IEEE-754 unsigned `F16` (`0 .. 0x7BFF`) -> `Float32` decoder in SPIR-V."""
    var is_sub = s.ult(h_u16, s.uint(0x0400))
    var sub_f = s.fmul(s.float_from_uint(h_u16), s.float(5.96046448e-8))
    var norm_bits = s.shl(s.iadd(h_u16, s.uint(0x1C000)), s.uint(13))
    return s.select_f(is_sub, sub_f, s.bitcast_float(norm_bits))


def meshlet_cull_shader() -> List[UInt32]:
    """GPU Compute Meshlet Culler (`QEM LOD 0..3 Screen-Error Cut + Frustum + Normal-Cone + Reverse-Z Hi-Z`
    -> `VkDrawIndirectCommand`).
    Push[0] = instance_count, Push[1] = max_draws, Push[2] = enable_cone_cull (1/0), Push[3] = enable_hiz (1/0),
    Push[4] = screen_w, Push[5] = screen_h, Push[6] = max_lod_error_px_bits (Float32, e.g. 1.0 px),
    Push[7] = cull_phase (0 = Phase 1: queue occluded candidates, 1 = Phase 2: test candidates against fresh Hi-Z).
    Invocation X = instance_idx (or candidate workgroup thread in Phase 2), Invocation Y = local_meshlet_idx!
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_meshlets = s.buffer(BIND_AAA_MESHLETS)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_indirect = s.buffer(BIND_AAA_INDIRECT)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var depth_samp = s.sampled_image_2d(BIND_AAA_DEPTH_TEX)
    var b_worklist = s.buffer(BIND_AAA_WORKLIST)
    var b_candidates = s.buffer(BIND_AAA_CANDIDATES)
    var b_draw_pairs = s.buffer(BIND_AAA_DRAW_PAIRS)

    var work_count = s.push_word(0)
    var max_draws = s.push_word(1)
    var enable_cone = s.push_word(2)
    var enable_hiz = s.push_word(3)
    var scr_w = s.float_from_uint(s.push_word(4))
    var scr_h = s.float_from_uint(s.push_word(5))
    var max_lod_px = s.push_float(6)
    var cull_phase = s.push_word(7)
    var draw_pairs_base = s.push_word(9)

    var inst_idx_var = s.uvar(s.uint(0))
    var ml_id_var = s.uvar(s.uint(0))
    var valid_var = s.uvar(s.uint(0))

    var flat_id = s.iadd(
        s.imul(s.workgroup_axis(0), s.uint(64)),
        s.iadd(s.imul(s.local_axis(1), s.uint(8)), s.local_axis(0)),
    )

    var is_p1 = s.ieq(cull_phase, s.uint(0))
    s.begin_if(is_p1)
    # Phase 1: 1D compacted 2-word `(inst_idx, ml_id)` meshlet worklist
    s.begin_if(s.ult(flat_id, work_count))
    var wl_off = s.imul(flat_id, s.uint(2))
    s.store(inst_idx_var, s.load_word(b_worklist, wl_off))
    s.store(ml_id_var, s.load_word(b_worklist, s.iadd(wl_off, s.uint(1))))
    s.store(valid_var, s.uint(1))
    s.end_if()
    s.begin_else()
    # Phase 2: process 2-word candidate meshlets queued in b_candidates
    var cand_total = s.load_word(b_candidates, s.uint(0))
    s.begin_if(s.logical_and(s.ult(flat_id, cand_total), s.ult(flat_id, max_draws)))
    var cand_off = s.iadd(s.uint(4), s.imul(flat_id, s.uint(2)))
    s.store(inst_idx_var, s.load_word(b_candidates, cand_off))
    s.store(ml_id_var, s.load_word(b_candidates, s.iadd(cand_off, s.uint(1))))
    s.store(valid_var, s.uint(1))
    s.end_if()
    s.end_if()

    s.return_if(s.ieq(s.load_u(valid_var), s.uint(0)))

    var inst_idx = s.load_u(inst_idx_var)
    var ml_id = s.load_u(ml_id_var)
    # Guard against 22-bit ml_id (0..0x3FFFFD; 0x3FFFFE = AAA_IMPOSTOR_MESHLET_SENTINEL) and 18-bit inst_idx (0..0x3FFFF)
    s.return_if(
        s.logical_or(
            s.uge(ml_id, s.uint(AAA_MAX_PACKED_MESHLET_ID)),
            s.ult(s.uint(AAA_MAX_PACKED_INSTANCES), inst_idx),
        )
    )

    var inst_base = s.imul(inst_idx, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    # Skip alpha-masked instances (`bit 17` of `w39`); they draw in the dedicated Two-Bucket alpha-cutout pass!
    var inst_w39 = s.load_word(b_instances, s.iadd(inst_base, s.uint(39)))
    s.return_if(s.ine(s.bit_and(inst_w39, s.uint(0x00020000)), s.uint(0)))
    # Check `bit 16` of `w34` (`is_skinned`): skeletal deformation can move vertices outside bind-pose bounds & normal cones!
    var inst_w34 = s.load_word(b_instances, s.iadd(inst_base, s.uint(34)))
    var is_skinned = s.ine(s.bit_and(inst_w34, s.uint(0x00010000)), s.uint(0))
    var ml_base = s.imul(ml_id, s.uint(12))
    var lcx = s.load_float(b_meshlets, ml_base)
    var lcy = s.load_float(b_meshlets, s.iadd(ml_base, s.uint(1)))
    var lcz = s.load_float(b_meshlets, s.iadd(ml_base, s.uint(2)))
    var lrad = s.load_float(b_meshlets, s.iadd(ml_base, s.uint(3)))
    var lax = s.load_float(b_meshlets, s.iadd(ml_base, s.uint(4)))
    var lay = s.load_float(b_meshlets, s.iadd(ml_base, s.uint(5)))
    var laz = s.load_float(b_meshlets, s.iadd(ml_base, s.uint(6)))
    var cone_sin = s.load_float(b_meshlets, s.iadd(ml_base, s.uint(7)))
    var first_tri = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(8)))
    var tri_cnt = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(9)))
    var lod_err_pack = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(10)))

    var uscale = s.load_float(b_instances, s.iadd(inst_base, s.uint(35)))
    var wc = emit_mat4_mul_point(s, b_instances, inst_base, lcx, lcy, lcz)
    var wrad_base = s.fmul(lrad, uscale)
    # Conservatively inflate skinned meshlet bounding spheres so animated limbs never pop at frustum/Hi-Z edges
    var wrad = s.select_f(is_skinned, s.nmax(s.fmul(wrad_base, s.float(2.5)), s.fmul(uscale, s.float(1.5))), wrad_base)

    var cam_x = s.load_float(b_globals, s.uint(32))
    var cam_y = s.load_float(b_globals, s.uint(33))
    var cam_z = s.load_float(b_globals, s.uint(34))
    var near_z = s.load_float(b_globals, s.uint(35))
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var tan_x = s.load_float(b_globals, s.uint(39))
    var rgt_x = s.load_float(b_globals, s.uint(40))
    var rgt_y = s.load_float(b_globals, s.uint(41))
    var rgt_z = s.load_float(b_globals, s.uint(42))
    var tan_y = s.load_float(b_globals, s.uint(43))
    var up_x = s.load_float(b_globals, s.uint(44))
    var up_y = s.load_float(b_globals, s.uint(45))
    var up_z = s.load_float(b_globals, s.uint(46))

    var rx = s.fsub(wc[0], cam_x)
    var ry = s.fsub(wc[1], cam_y)
    var rz = s.fsub(wc[2], cam_z)
    var dist = s.fsqrt(s.nmax(s.float(1e-8), emit_vec3_dot(s, rx, ry, rz, rx, ry, rz)))
    var vz = emit_vec3_dot(s, rx, ry, rz, fwd_x, fwd_y, fwd_z)

    var ortho = s.fgt(s.load_float(b_globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0))

    # 0. Continuous QEM Meshlet Hierarchy Cut & Cone/Frustum tests (Phase 1 only)
    s.begin_if(is_p1)
    var h_self = s.bit_and(lod_err_pack, s.uint(0xFFFF))
    var h_parent = s.shr(lod_err_pack, s.uint(16))
    var self_err = _emit_uf16_to_f32(s, h_self)
    var parent_err = _emit_uf16_to_f32(s, h_parent)
    var safe_near = s.nmax(near_z, s.float(1e-4))
    var d_meshlet = s.nmax(safe_near, s.fsub(dist, wrad))
    var safe_uscale = s.nmax(s.float(1e-5), s.fabs(uscale))
    var px_per_m = s.fdiv(
        s.fmul(safe_uscale, scr_h),
        s.nmax(s.float(1e-5), s.fmul(s.float(2.0), s.fmul(s.select_f(ortho, s.float(1.0), d_meshlet), tan_y))),
    )
    var e_max = s.select_f(
        s.fgt(max_lod_px, s.float(0.0)),
        s.fdiv(max_lod_px, s.nmax(s.float(1e-5), px_per_m)),
        s.float(0.0),
    )
    var too_coarse = s.fgt(self_err, e_max)
    var too_fine = s.logical_and(s.flt(parent_err, s.float(65000.0)), s.fge(e_max, parent_err))
    s.return_if(s.logical_or(too_coarse, too_fine))

    # 1. Backface normal-cone cull (bypassed for skinned instances whose triangles rotate away from bind-pose cones)
    s.begin_if(
        s.logical_and(
            s.logical_and(s.logical_not(ortho), s.logical_not(is_skinned)),
            s.logical_and(s.ine(enable_cone, s.uint(0)), s.flt(cone_sin, s.float(1.5))),
        )
    )
    var waxis_raw = emit_mat4_mul_dir(s, b_instances, inst_base, lax, lay, laz)
    var waxis = emit_vec3_normalize(s, waxis_raw[0], waxis_raw[1], waxis_raw[2])
    var cdot = emit_vec3_dot(s, rx, ry, rz, waxis[0], waxis[1], waxis[2])
    var thresh = s.fma(cone_sin, dist, wrad)
    s.return_if(s.fge(cdot, thresh))
    s.end_if()

    # 2. View-frustum bounding-sphere test
    s.return_if(s.flt(s.fadd(vz, wrad), near_z))

    var vx = s.fabs(emit_vec3_dot(s, rx, ry, rz, rgt_x, rgt_y, rgt_z))
    var vy = s.fabs(emit_vec3_dot(s, rx, ry, rz, up_x, up_y, up_z))
    var sec_x = s.fsqrt(s.fma(tan_x, tan_x, s.float(1.0)))
    var sec_y = s.fsqrt(s.fma(tan_y, tan_y, s.float(1.0)))
    var vz_pos = s.select_f(ortho, s.float(1.0), s.nmax(s.float(0.0), vz))
    s.return_if(s.fgt(s.fsub(vx, s.fmul(wrad, sec_x)), s.fmul(vz_pos, tan_x)))
    s.return_if(s.fgt(s.fsub(vy, s.fmul(wrad, sec_y)), s.fmul(vz_pos, tan_y)))
    s.end_if()

    # 3. Reverse-Z 5-Tap Depth Occlusion Test (Phase 1 vs prev depth using prev_view_proj, Phase 2 vs fresh depth)
    s.begin_if(s.logical_and(s.logical_not(ortho), s.ine(enable_hiz, s.uint(0))))
    var prev_wc = emit_mat4_mul_point(s, b_instances, s.iadd(inst_base, s.uint(16)), lcx, lcy, lcz)
    var clip_mat_offset = s.select_u(is_p1, s.uint(16), s.uint(0))
    var target_pt_x = s.select_f(is_p1, prev_wc[0], wc[0])
    var target_pt_y = s.select_f(is_p1, prev_wc[1], wc[1])
    var target_pt_z = s.select_f(is_p1, prev_wc[2], wc[2])
    var clip = emit_mat4_mul_point(s, b_globals, clip_mat_offset, target_pt_x, target_pt_y, target_pt_z)
    var proj_z = clip[3]
    s.begin_if(s.fgt(s.fsub(proj_z, wrad), near_z))
    var inv_w = s.fdiv(s.float(1.0), proj_z)
    var ndc_x = s.fmul(clip[0], inv_w)
    var ndc_y = s.fmul(clip[1], inv_w)
    var u_c = s.fma(ndc_x, s.float(0.5), s.float(0.5))
    var v_c = s.fma(s.fneg(ndc_y), s.float(0.5), s.float(0.5))
    var in_uv = s.logical_and(
        s.logical_and(s.fgt(u_c, s.float(0.02)), s.flt(u_c, s.float(0.98))),
        s.logical_and(s.fgt(v_c, s.float(0.02)), s.flt(v_c, s.float(0.98))),
    )
    s.begin_if(in_uv)
    var front_z = s.nmax(near_z, s.fsub(proj_z, wrad))
    var sphere_rev_z = s.fdiv(clip[2], front_z)
    var uv_r_x = s.fdiv(wrad, s.nmax(s.float(0.001), s.fmul(proj_z, tan_x)))
    var uv_r_y = s.fdiv(wrad, s.nmax(s.float(0.001), s.fmul(proj_z, tan_y)))
    var footprint_px = s.fmul(s.nmax(s.fmul(uv_r_x, scr_w), s.fmul(uv_r_y, scr_h)), s.float(2.0))
    var hiz_mips_u = s.push_word(8)
    var max_hiz_lod = s.select_f(
        s.ult(s.uint(1), hiz_mips_u),
        s.nmin(s.float(Float32(AAA_HIZ_MAX_MIPS - 1)), s.float_from_uint(s.isub(hiz_mips_u, s.uint(1)))),
        s.float(0.0),
    )
    var hiz_lod = s.nclamp(s.log2(s.nmax(footprint_px, s.float(1.0))), s.float(0.0), max_hiz_lod)
    var d0 = s.extract_f(s.sample_2d_lod(depth_samp, s.vec2(u_c, v_c), hiz_lod), 0)
    var d1 = s.extract_f(s.sample_2d_lod(depth_samp, s.vec2(s.fsub(u_c, uv_r_x), s.fsub(v_c, uv_r_y)), hiz_lod), 0)
    var d2 = s.extract_f(s.sample_2d_lod(depth_samp, s.vec2(s.fadd(u_c, uv_r_x), s.fsub(v_c, uv_r_y)), hiz_lod), 0)
    var d3 = s.extract_f(s.sample_2d_lod(depth_samp, s.vec2(s.fsub(u_c, uv_r_x), s.fadd(v_c, uv_r_y)), hiz_lod), 0)
    var d4 = s.extract_f(s.sample_2d_lod(depth_samp, s.vec2(s.fadd(u_c, uv_r_x), s.fadd(v_c, uv_r_y)), hiz_lod), 0)
    # In Reverse-Z, a closer occluder has LARGER depth; meshlet is occluded iff ALL 5 taps > sphere_rev_z!
    var min_occ_z = s.nmin(d0, s.nmin(s.nmin(d1, d2), s.nmin(d3, d4)))
    var is_occluded = s.fgt(min_occ_z, s.fadd(sphere_rev_z, s.float(0.0005)))
    # In Phase 1: append 2-word occluded candidate pair `(inst_idx, ml_id)` into b_candidates
    # and maintain `VkDispatchIndirectCommand` at words `[1..3]` (`byte offset 4`) for Phase 2!
    s.begin_if(s.logical_and(is_occluded, is_p1))
    var cand_slot = s.atomic_add_word(b_candidates, s.uint(0), s.uint(1))
    s.begin_if(s.ult(cand_slot, max_draws))
    var c_dst = s.iadd(s.uint(4), s.imul(cand_slot, s.uint(2)))
    s.store_word(b_candidates, c_dst, inst_idx)
    s.store_word(b_candidates, s.iadd(c_dst, s.uint(1)), ml_id)
    s.begin_if(s.ieq(s.bit_and(cand_slot, s.uint(63)), s.uint(0)))
    _ = s.atomic_add_word(b_candidates, s.uint(1), s.uint(1))
    s.end_if()
    s.begin_if(s.ieq(cand_slot, s.uint(0)))
    s.store_word(b_candidates, s.uint(2), s.uint(1))
    s.store_word(b_candidates, s.uint(3), s.uint(1))
    s.end_if()
    s.end_if()
    s.end_if()
    s.return_if(is_occluded)
    s.end_if()
    s.end_if()
    s.end_if()

    # 4. Append `(inst_idx, ml_id)` to `b_draw_pairs[draw_slot]` + `VkDrawIndexedIndirectCommand`
    var slot = s.atomic_add_word(b_indirect, s.uint(0), s.uint(1))
    s.begin_if(s.ult(slot, max_draws))
    var draw_slot = s.iadd(draw_pairs_base, slot)
    var dp_off = s.imul(draw_slot, s.uint(2))
    s.store_word(b_draw_pairs, dp_off, inst_idx)
    s.store_word(b_draw_pairs, s.iadd(dp_off, s.uint(1)), ml_id)
    var cmd_base = s.iadd(s.uint(4), s.imul(slot, s.uint(5)))
    var idx_cnt = s.imul(tri_cnt, s.uint(3))
    var first_idx = s.imul(first_tri, s.uint(3))
    s.store_word(b_indirect, cmd_base, idx_cnt)
    s.store_word(b_indirect, s.iadd(cmd_base, s.uint(1)), s.uint(1))
    s.store_word(b_indirect, s.iadd(cmd_base, s.uint(2)), first_idx)
    s.store_word(b_indirect, s.iadd(cmd_base, s.uint(3)), s.uint(0))
    s.store_word(b_indirect, s.iadd(cmd_base, s.uint(4)), draw_slot)
    s.end_if()

    return s.finish()


def visbuffer_vertex_shader() -> List[UInt32]:
    """Hardware Vertex Shader for 64-Bit Visibility Buffer (`VK_KHR_dynamic_rendering`).
    Pulls hardware indexed vertices directly, reusing Forsyth post-transform cache!
    Push[0] = view_proj word offset in `BIND_AAA_GLOBALS` (0 = main camera, 56 = VSM light matrix!).
    """
    var s = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_meshlets = s.buffer(BIND_AAA_MESHLETS)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_draw_pairs = s.buffer(BIND_AAA_DRAW_PAIRS)
    _ = b_indices
    var out_vis = s.add_stage_io(STORAGE_OUTPUT, s.type_uvec2, location=0, flat=True)

    var real_vtx = s.vertex_index()
    var draw_slot = s.instance_index()
    # Direct hardware instancing indexes the same physical instance SSBO used
    # by lighting and RT. Indirect meshlet draws use their compact draw-pair table.
    var inst_var = s.uvar(draw_slot)
    var ml_var = s.uvar(s.uint(0))
    var direct_meshlet = s.push_word(3)
    s.begin_if(s.ine(direct_meshlet, s.uint(0)))
    s.store(ml_var, s.isub(direct_meshlet, s.uint(1)))
    s.begin_else()
    var dp_off = s.imul(draw_slot, s.uint(2))
    s.store(inst_var, s.load_word(b_draw_pairs, dp_off))
    s.store(ml_var, s.load_word(b_draw_pairs, s.iadd(dp_off, s.uint(1))))
    s.end_if()
    var inst_id = s.load_u(inst_var)
    var ml_id = s.load_u(ml_var)

    var ml_base = s.imul(ml_id, s.uint(12))
    var ml_mat = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(11)))

    var inst_base = s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var mat_override = s.load_word(b_instances, s.iadd(inst_base, s.uint(34)))
    var mat_ov16 = s.bit_and(mat_override, s.uint(0xFFFF))
    var final_mat = s.select_u(s.ieq(mat_ov16, s.uint(0xFFFF)), ml_mat, mat_ov16)

    var v_base = s.imul(real_vtx, s.uint(12))

    var lpx = s.load_float(b_verts, v_base)
    var lpy = s.load_float(b_verts, s.iadd(v_base, s.uint(1)))
    var lpz = s.load_float(b_verts, s.iadd(v_base, s.uint(2)))

    var wp = emit_mat4_mul_point(s, b_instances, inst_base, lpx, lpy, lpz)
    var vp_off = s.push_word(0)
    var clip = emit_mat4_mul_point(s, b_globals, vp_off, wp[0], wp[1], wp[2])

    # Apply sub-pixel TAA/TSR camera jitter when rendering main camera (vp_off == 0)
    var jx = s.push_float(1)
    var jy = s.push_float(2)
    var cx_jit = s.fma(jx, clip[3], clip[0])
    var cy_jit = s.fma(jy, clip[3], clip[1])
    s.write_clip_position(cx_jit, cy_jit, clip[2], clip[3])

    # 40-bit VisBuffer payload: word0 = ((inst_id & 0x3FF) << 22) | min(ml_id + 1, 0x3FFFFF),
    # word1_base = (final_mat << 16) | (((inst_id >> 10) & 0xFF) << 8)
    var pay0 = s.bit_or(
        s.shl(s.bit_and(inst_id, s.uint(0x3FF)), s.uint(22)),
        s.umin(s.iadd(ml_id, s.uint(1)), s.uint(0x3FFFFF)),
    )
    var pay1_base = s.bit_or(
        s.shl(final_mat, s.uint(16)),
        s.shl(s.bit_and(s.shr(inst_id, s.uint(10)), s.uint(0xFF)), s.uint(8)),
    )
    emit(s.code, OP_STORE, out_vis[1], s.uvec2(pay0, pay1_base))

    return s.finish()


def visbuffer_fragment_shader() -> List[UInt32]:
    """Hardware Fragment Shader (`EarlyFragmentTests`) writing 64-bit `R32G32_UINT` VisBuffer IDs."""
    var s = AaaSpirvModule(MODEL_FRAGMENT, push_words=AAA_PUSH_WORDS, early_depth=True)
    var prim_id = s.primitive_id()
    var in_vis = s.add_stage_io(STORAGE_INPUT, s.type_uvec2, location=0, flat=True)
    var out_col = s.add_stage_io(STORAGE_OUTPUT, s.type_uvec4, location=0, flat=False)

    var vis_val = s.fresh()
    emit(s.code, OP_LOAD, s.type_uvec2, vis_val, in_vis[1])
    var w0 = s.extract_u(vis_val, 0)
    var w1_base = s.extract_u(vis_val, 1)
    var w1 = s.bit_or(w1_base, s.bit_and(prim_id, s.uint(0xFF)))
    emit(s.code, OP_STORE, out_col[1], s.uvec4(w0, w1, s.uint(0), s.uint(1)))
    return s.finish()


def visbuffer_alphamask_vertex_shader(packed: Bool = False) -> List[UInt32]:
    """Two-Bucket Alpha-Masked Hardware Vertex Shader (`alpha_cutoff > 0.0`):
    Passes `flat uvec2(pay0, pay1_base)` (`location=0`), smooth `vec2 uv` (`location=1`),
    `flat uint t_alb` (`location=2`), and `flat float dissolve` (`location=3`) to
    `visbuffer_alphamask_fragment_shader`. When `packed=True`, vertex-pulls directly from
    `12 B/vert + 3 B/tri` `PackedMeshletBuffer` or `BIND_AAA_FLVM_PAGE_POOL` so alpha-cutout
    scenes never force full-scene 48 B/vert CPU vertex materialization (#003)."""
    var s = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_meshlets = s.buffer(BIND_AAA_MESHLETS)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_draw_pairs = s.buffer(BIND_AAA_DRAW_PAIRS)

    var out_vis = s.add_stage_io(STORAGE_OUTPUT, s.type_uvec2, location=0, flat=True)
    var out_uv = s.add_stage_io(STORAGE_OUTPUT, s.type_vec2, location=1, flat=False)
    var out_talb = s.add_stage_io(STORAGE_OUTPUT, s.type_uint, location=2, flat=True)
    var out_dissolve = s.add_stage_io(STORAGE_OUTPUT, s.type_float, location=3, flat=True)

    var vtx_or_corner = s.vertex_index()
    var draw_slot = s.instance_index()
    var dp_off = s.imul(draw_slot, s.uint(2))
    var inst_id = s.load_word(b_draw_pairs, dp_off)
    var ml_id = s.load_word(b_draw_pairs, s.iadd(dp_off, s.uint(1)))

    var inst_base = s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var mat_override = s.load_word(b_instances, s.iadd(inst_base, s.uint(34)))
    var mat_ov16 = s.bit_and(mat_override, s.uint(0xFFFF))
    var flags = s.load_word(b_instances, s.iadd(inst_base, s.uint(39)))

    var lpx: UInt32
    var lpy: UInt32
    var lpz: UInt32
    var uv_u: UInt32
    var uv_v: UInt32
    var final_mat: UInt32
    var final_ml: UInt32

    if packed:
        var b_flvm_pool = s.buffer(BIND_AAA_FLVM_PAGE_POOL)
        var b_flvm_res = s.buffer(BIND_AAA_FLVM_RESIDENCY)
        var inst_mat16 = s.bit_and(flags, s.uint(0xFFFF))
        var is_flvm = s.ine(s.bit_and(flags, s.uint(AAA_INSTANCE_FLVM_PAGE_BIT)), s.uint(0))
        var lpx_v = s.fvar(s.float(0.0)); var lpy_v = s.fvar(s.float(0.0)); var lpz_v = s.fvar(s.float(0.0))
        var uvu_v = s.fvar(s.float(0.0)); var uvv_v = s.fvar(s.float(0.0))
        var mat_v = s.uvar(s.select_u(s.ieq(mat_ov16, s.uint(0xFFFF)), inst_mat16, mat_ov16))
        var vis_ml_v = s.uvar(ml_id)

        s.begin_if(is_flvm)
        var page_slot = s.bit_and(ml_id, s.uint(0xFFFF))
        var res_base = s.imul(page_slot, s.uint(UInt32(AAA_FLVM_RESIDENCY_WORDS)))
        var res_bytes = s.load_word(b_flvm_res, s.iadd(res_base, s.uint(2)))
        var res_flags = s.load_word(b_flvm_res, s.iadd(res_base, s.uint(3)))
        var is_res = s.logical_and(
            s.ine(s.bit_and(res_flags, s.uint(1)), s.uint(0)),
            s.ine(res_bytes, s.uint(0)),
        )
        var pw_raw = s.push_word(5)
        var page_words = s.select_u(s.ine(pw_raw, s.uint(0)), s.umax(s.uint(64), pw_raw), s.uint(4096))
        var p_base = s.imul(page_slot, page_words)
        var f_unp = emit_unpack_flvm_page_vertex(s, b_flvm_pool, p_base, vtx_or_corner)
        s.store(lpx_v, s.select_f(is_res, f_unp[0], s.float(0.0)))
        s.store(lpy_v, s.select_f(is_res, f_unp[1], s.float(0.0)))
        s.store(lpz_v, s.select_f(is_res, f_unp[2], s.float(0.0)))
        s.store(uvu_v, s.select_f(is_res, f_unp[3], s.float(0.0)))
        s.store(uvv_v, s.select_f(is_res, f_unp[4], s.float(0.0)))
        var res_mat = s.shr(res_flags, s.uint(16))
        s.store(mat_v, s.select_u(s.ieq(mat_ov16, s.uint(0xFFFF)), res_mat, mat_ov16))
        s.store(vis_ml_v, page_slot)
        s.begin_else()
        var unp = emit_unpack_packed_meshlet_vertex(s, b_meshlets, b_verts, b_indices, ml_id, vtx_or_corner)
        s.store(lpx_v, unp[0]); s.store(lpy_v, unp[1]); s.store(lpz_v, unp[2])
        s.store(uvu_v, unp[3]); s.store(uvv_v, unp[4])
        s.end_if()

        lpx = s.load_f(lpx_v); lpy = s.load_f(lpy_v); lpz = s.load_f(lpz_v)
        uv_u = s.load_f(uvu_v); uv_v = s.load_f(uvv_v)
        final_mat = s.load_u(mat_v)
        final_ml = s.load_u(vis_ml_v)
    else:
        _ = b_indices
        var ml_base = s.imul(ml_id, s.uint(12))
        var ml_mat = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(11)))
        final_mat = s.select_u(s.ieq(mat_ov16, s.uint(0xFFFF)), ml_mat, mat_ov16)
        final_ml = ml_id
        var v_base = s.imul(vtx_or_corner, s.uint(12))
        lpx = s.load_float(b_verts, v_base)
        lpy = s.load_float(b_verts, s.iadd(v_base, s.uint(1)))
        lpz = s.load_float(b_verts, s.iadd(v_base, s.uint(2)))
        uv_u = s.load_float(b_verts, s.iadd(v_base, s.uint(9)))
        uv_v = s.load_float(b_verts, s.iadd(v_base, s.uint(10)))

    var m_base = s.imul(final_mat, s.uint(UInt32(AAA_VIS_MATERIAL_WORDS)))
    var tex_pk_u16 = s.load_word(b_materials, s.iadd(m_base, s.uint(24)))
    var t_alb = s.bit_and(tex_pk_u16, s.uint(0xFFFF))

    var wp = emit_mat4_mul_point(s, b_instances, inst_base, lpx, lpy, lpz)
    var vp_off = s.push_word(0)
    var clip = emit_mat4_mul_point(s, b_globals, vp_off, wp[0], wp[1], wp[2])

    var jx = s.push_float(1)
    var jy = s.push_float(2)
    var cx_jit = s.fma(jx, clip[3], clip[0])
    var cy_jit = s.fma(jy, clip[3], clip[1])
    s.write_clip_position(cx_jit, cy_jit, clip[2], clip[3])

    var pay0 = s.bit_or(
        s.shl(s.bit_and(inst_id, s.uint(0x3FF)), s.uint(22)),
        s.umin(s.iadd(final_ml, s.uint(1)), s.uint(0x3FFFFF)),
    )
    var pay1_base = s.bit_or(
        s.shl(final_mat, s.uint(16)),
        s.shl(s.bit_and(s.shr(inst_id, s.uint(10)), s.uint(0xFF)), s.uint(8)),
    )
    emit(s.code, OP_STORE, out_vis[1], s.uvec2(pay0, pay1_base))
    emit(s.code, OP_STORE, out_uv[1], s.vec2(uv_u, uv_v))
    emit(s.code, OP_STORE, out_talb[1], s.bit_or(t_alb, s.bit_and(flags, s.uint(0xFFF80000))))
    var inst_param = s.load_float(b_instances, s.iadd(inst_base, s.uint(UInt32(AAA_INSTANCE_PARAM_WORD))))
    emit(s.code, OP_STORE, out_dissolve[1], inst_param)
    return s.finish()


def visbuffer_alphamask_fragment_shader() -> List[UInt32]:
    """Two-Bucket Alpha-Cutout Fragment Shader (`early_depth = False`, `enable_bindless = True`):
    Samples `bindless_arr[t_alb]` alpha with mip-coverage preservation `a * (1.0 + 0.18 * mip_est)`,
    evaluates 4x4 Bayer screen-door LOD dissolve from per-instance `instance_param` (`#079`),
    and discards (`OpKill`) below the authored alpha cutoff, keeping `pipe_visbuffer_gfx` (`early_depth=True`) 100% untouched!"""
    var s = AaaSpirvModule(
        MODEL_FRAGMENT,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        early_depth=False,
    )
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var prim_id = s.primitive_id()
    var in_vis = s.add_stage_io(STORAGE_INPUT, s.type_uvec2, location=0, flat=True)
    var in_uv = s.add_stage_io(STORAGE_INPUT, s.type_vec2, location=1, flat=False)
    var in_talb = s.add_stage_io(STORAGE_INPUT, s.type_uint, location=2, flat=True)
    var in_dissolve = s.add_stage_io(STORAGE_INPUT, s.type_float, location=3, flat=True)
    var out_col = s.add_stage_io(STORAGE_OUTPUT, s.type_uvec4, location=0, flat=False)

    var uv_val = s.fresh()
    emit(s.code, OP_LOAD, s.type_vec2, uv_val, in_uv[1])
    var uv_x = s.extract_f(uv_val, 0)
    var uv_y = s.extract_f(uv_val, 1)

    # Compute screen-space UV derivatives in uniform quad control flow
    var ddx_u = s.dpdx(uv_x)
    var ddx_v = s.dpdx(uv_y)
    var ddy_u = s.dpdy(uv_x)
    var ddy_v = s.dpdy(uv_y)
    var gx2 = s.fma(ddx_u, ddx_u, s.fmul(ddx_v, ddx_v))
    var gy2 = s.fma(ddy_u, ddy_u, s.fmul(ddy_v, ddy_v))
    var px_foot = s.fmul(s.fsqrt(s.nmax(s.float(1e-8), s.nmax(gx2, gy2))), s.float(512.0))
    var mip_est = s.nclamp(s.log2(s.nmax(s.float(1.0), px_foot)), s.float(0.0), s.float(6.0))

    # Per-instance 4x4 Bayer screen-door dither from `instance_param` (`0.0 = opaque`, `1.0 = dissolved`, #079)
    var diss_raw = s.fresh()
    emit(s.code, OP_LOAD, s.type_float, diss_raw, in_dissolve[1])
    var diss_f = s.nclamp(diss_raw, s.float(0.0), s.float(1.0))
    var fc = s.frag_coord()
    var bx = s.bit_and(s.saturate_uint(s.extract_f(fc, 0)), s.uint(3))
    var by = s.bit_and(s.saturate_uint(s.extract_f(fc, 1)), s.uint(3))
    var b_xv = s.bit_xor(bx, by)
    var bayer_u = s.bit_or(
        s.bit_or(s.shl(s.bit_and(b_xv, s.uint(1)), s.uint(3)), s.shl(s.bit_and(by, s.uint(1)), s.uint(2))),
        s.bit_or(s.bit_and(b_xv, s.uint(2)), s.bit_and(s.shr(by, s.uint(1)), s.uint(1))),
    )
    var bayer_th = s.fmul(s.fadd(s.float_from_uint(bayer_u), s.float(0.5)), s.float(1.0 / 16.0))
    s.discard_if(s.logical_and(s.fgt(diss_f, s.float(1.0e-5)), s.fge(diss_f, bayer_th)))

    var packed = s.fresh()
    emit(s.code, OP_LOAD, s.type_uint, packed, in_talb[1])
    var t_alb = s.bit_and(packed, s.uint(0xFFFF))
    var alpha_v = s.fvar(s.float(1.0))
    s.begin_if(s.ult(t_alb, s.uint(UInt32(AAA_MAX_BINDLESS))))
    var rgba = s.sample_bindless_grad(
        bindless_arr,
        t_alb,
        uv_val,
        s.vec2(ddx_u, ddx_v),
        s.vec2(ddy_u, ddy_v),
    )
    var raw_a = s.extract_f(rgba, 3)
    s.store(alpha_v, s.fmul(raw_a, s.fma(mip_est, s.float(0.18), s.float(1.0))))
    s.end_if()

    s.discard_if(s.flt(s.nmin(s.float(1.0), s.load_f(alpha_v)), emit_alpha_cutoff(s, packed)))

    var vis_val = s.fresh()
    emit(s.code, OP_LOAD, s.type_uvec2, vis_val, in_vis[1])
    var w0 = s.extract_u(vis_val, 0)
    var w1_base = s.extract_u(vis_val, 1)
    var w1 = s.bit_or(w1_base, s.bit_and(prim_id, s.uint(0xFF)))
    emit(s.code, OP_STORE, out_col[1], s.uvec4(w0, w1, s.uint(0), s.uint(1)))
    return s.finish()


# Global SSBO words between the glass count and its aligned table.
comptime AAA_ORTHO_HEIGHT_WORD: Int = 259
comptime AAA_BACKGROUND_WORD: Int = 260
comptime AAA_CAMERA_FAR_WORD: Int = 263


def emit_background_color(
    mut s: AaaSpirvModule,
    globals: UInt32,
    sky: Tuple[UInt32, UInt32, UInt32],
) -> Tuple[UInt32, UInt32, UInt32]:
    """A zero word selects the sky. A solid background stores red as -(1 + red)."""
    var red = s.load_float(globals, s.uint(UInt32(AAA_BACKGROUND_WORD)))
    var solid = s.flt(red, s.float(0.0))
    return (
        s.select_f(solid, s.fsub(s.fneg(red), s.float(1.0)), sky[0]),
        s.select_f(solid, s.load_float(globals, s.uint(UInt32(AAA_BACKGROUND_WORD + 1))), sky[1]),
        s.select_f(solid, s.load_float(globals, s.uint(UInt32(AAA_BACKGROUND_WORD + 2))), sky[2]),
    )


def emit_projection_scale(mut s: AaaSpirvModule, globals: UInt32, depth: UInt32) -> UInt32:
    """XY extent grows with depth only for perspective cameras."""
    var ortho = s.fgt(s.load_float(globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0))
    return s.select_f(ortho, s.float(1.0), depth)


@fieldwise_init
struct ShaderCameraRay(Copyable, ImplicitlyCopyable):
    var origin: Tuple[UInt32, UInt32, UInt32]
    var direction: Tuple[UInt32, UInt32, UInt32]


def emit_camera_ray(
    mut s: AaaSpirvModule, globals: UInt32, ndc_x: UInt32, ndc_y: UInt32
) -> ShaderCameraRay:
    """Globals 39/43 hold tangent half-angles in perspective, world half-extents in ortho."""
    var ortho = s.fgt(s.load_float(globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0))
    var x = s.fmul(ndc_x, s.load_float(globals, s.uint(39)))
    var y = s.fmul(ndc_y, s.load_float(globals, s.uint(43)))
    var origin = Array[UInt32, 3](fill=0)
    var direction = Array[UInt32, 3](fill=0)
    for axis in range(3):
        var eye = s.load_float(globals, s.uint(UInt32(32 + axis)))
        var forward = s.load_float(globals, s.uint(UInt32(36 + axis)))
        var right = s.load_float(globals, s.uint(UInt32(40 + axis)))
        var up = s.load_float(globals, s.uint(UInt32(44 + axis)))
        var offset = s.fma(right, x, s.fmul(up, y))
        origin[axis] = s.select_f(ortho, s.fadd(eye, offset), eye)
        direction[axis] = s.select_f(ortho, forward, s.fma(right, x, s.fma(up, y, forward)))
    return ShaderCameraRay(
        (origin[0], origin[1], origin[2]),
        emit_vec3_normalize(s, direction[0], direction[1], direction[2]),
    )


def emit_ray_barycentrics(
    mut s: AaaSpirvModule,
    ox: UInt32,
    oy: UInt32,
    oz: UInt32,
    dx: UInt32,
    dy: UInt32,
    dz: UInt32,
    dx_rx: UInt32,
    dx_ry: UInt32,
    dx_rz: UInt32,
    dy_rx: UInt32,
    dy_ry: UInt32,
    dy_rz: UInt32,
    p0x: UInt32,
    p0y: UInt32,
    p0z: UInt32,
    p1x: UInt32,
    p1y: UInt32,
    p1z: UInt32,
    p2x: UInt32,
    p2y: UInt32,
    p2z: UInt32,
    origin_dx: Tuple[UInt32, UInt32, UInt32] = (0, 0, 0),
    origin_dy: Tuple[UInt32, UInt32, UInt32] = (0, 0, 0),
) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32, UInt32]:
    """Analytic 3-Ray Möller-Trumbore Differential Solver!
    Returns `(b1, b2, b1_dx, b2_dx, b1_dy, b2_dy)` for exact perspective-correct
    barycentric interpolation AND screen-space UV gradients `(ddx_uv, ddy_uv)`.
    """
    var e1x = s.fsub(p1x, p0x)
    var e1y = s.fsub(p1y, p0y)
    var e1z = s.fsub(p1z, p0z)
    var e2x = s.fsub(p2x, p0x)
    var e2y = s.fsub(p2y, p0y)
    var e2z = s.fsub(p2z, p0z)
    var tx = s.fsub(ox, p0x)
    var ty = s.fsub(oy, p0y)
    var tz = s.fsub(oz, p0z)
    var qvec = emit_vec3_cross(s, tx, ty, tz, e1x, e1y, e1z)

    # Center pixel ray `D`
    var pvec = emit_vec3_cross(s, dx, dy, dz, e2x, e2y, e2z)
    var det = emit_vec3_dot(s, e1x, e1y, e1z, pvec[0], pvec[1], pvec[2])
    var safe_det = s.select_f(
        s.fge(det, s.float(0.0)),
        s.nmax(det, s.float(1e-12)),
        s.nmin(det, s.float(-1e-12)),
    )
    var inv_det = s.fdiv(s.float(1.0), safe_det)
    var b1 = s.nclamp(s.fmul(emit_vec3_dot(s, tx, ty, tz, pvec[0], pvec[1], pvec[2]), inv_det), s.float(0.0), s.float(1.0))
    var b2 = s.nclamp(s.fmul(emit_vec3_dot(s, dx, dy, dz, qvec[0], qvec[1], qvec[2]), inv_det), s.float(0.0), s.float(1.0))

    # Neighbor `+X` ray `D_dx`
    var pvec_x = emit_vec3_cross(s, dx_rx, dx_ry, dx_rz, e2x, e2y, e2z)
    var det_x = emit_vec3_dot(s, e1x, e1y, e1z, pvec_x[0], pvec_x[1], pvec_x[2])
    var safe_det_x = s.select_f(
        s.fge(det_x, s.float(0.0)),
        s.nmax(det_x, s.float(1e-12)),
        s.nmin(det_x, s.float(-1e-12)),
    )
    var inv_det_x = s.fdiv(s.float(1.0), safe_det_x)
    var t_x = (tx, ty, tz)
    if origin_dx[0] != 0:
        t_x = (s.fsub(origin_dx[0], p0x), s.fsub(origin_dx[1], p0y), s.fsub(origin_dx[2], p0z))
    var q_x = emit_vec3_cross(s, t_x[0], t_x[1], t_x[2], e1x, e1y, e1z)
    var b1_dx = s.fmul(emit_vec3_dot(s, t_x[0], t_x[1], t_x[2], pvec_x[0], pvec_x[1], pvec_x[2]), inv_det_x)
    var b2_dx = s.fmul(emit_vec3_dot(s, dx_rx, dx_ry, dx_rz, q_x[0], q_x[1], q_x[2]), inv_det_x)

    # Neighbor `+Y` ray `D_dy`
    var pvec_y = emit_vec3_cross(s, dy_rx, dy_ry, dy_rz, e2x, e2y, e2z)
    var det_y = emit_vec3_dot(s, e1x, e1y, e1z, pvec_y[0], pvec_y[1], pvec_y[2])
    var safe_det_y = s.select_f(
        s.fge(det_y, s.float(0.0)),
        s.nmax(det_y, s.float(1e-12)),
        s.nmin(det_y, s.float(-1e-12)),
    )
    var inv_det_y = s.fdiv(s.float(1.0), safe_det_y)
    var t_y = (tx, ty, tz)
    if origin_dy[0] != 0:
        t_y = (s.fsub(origin_dy[0], p0x), s.fsub(origin_dy[1], p0y), s.fsub(origin_dy[2], p0z))
    var q_y = emit_vec3_cross(s, t_y[0], t_y[1], t_y[2], e1x, e1y, e1z)
    var b1_dy = s.fmul(emit_vec3_dot(s, t_y[0], t_y[1], t_y[2], pvec_y[0], pvec_y[1], pvec_y[2]), inv_det_y)
    var b2_dy = s.fmul(emit_vec3_dot(s, dy_rx, dy_ry, dy_rz, q_y[0], q_y[1], q_y[2]), inv_det_y)

    return (b1, b2, b1_dx, b2_dx, b1_dy, b2_dy)


def make_reverse_z_perspective(
    fov_y_rad: Float32,
    aspect: Float32,
    near_z: Float32,
) -> List[Float32]:
    """Infinite Reverse-Z `[1.0 -> 0.0]` column-major projection matrix (`z_clip = near_z, w_clip = z_view`)."""
    from std.math import tan
    var f = Float32(1.0) / tan(fov_y_rad * Float32(0.5))
    var m = List[Float32](length=16, fill=0.0)
    m[0] = f / max(Float32(0.001), aspect)
    m[5] = f
    m[11] = Float32(1.0)     # w_clip = +z_view (left-handed forward +Z in view space!)
    m[14] = near_z           # z_clip = near_z -> z_ndc = near_z / z_view (1.0 at near_z, -> 0.0 at infinity!)
    return m^


def compute_hiz_mip_levels(width: Int, height: Int) -> Int:
    """Computes the number of Hi-Z pyramid mip levels (clamped to `1..AAA_HIZ_MAX_MIPS`)."""
    var dim = width if width > height else height
    var mips = 1
    while dim > 1 and mips < AAA_HIZ_MAX_MIPS:
        dim = dim >> 1
        mips += 1
    return mips


def _declare_r32f_storage_mip_views(
    mut s: AaaSpirvModule,
    base_binding: Int,
    count: Int,
) -> List[Tuple[UInt32, UInt32]]:
    """Declares `count` mandatory core-Vulkan `R32f` (`IMAGE_FORMAT_R32F = 3`) 2D storage-image bindings."""
    var img_t = s.fresh()
    emit(s.globals, OP_TYPE_IMAGE, img_t, s.type_float, DIM_2D, 0, 0, 0, 2, IMAGE_FORMAT_R32F)
    var ptr_t = s.fresh()
    emit(s.globals, OP_TYPE_POINTER, ptr_t, STORAGE_UNIFORM_CONSTANT, img_t)
    var out = List[Tuple[UInt32, UInt32]](capacity=count)
    for m in range(count):
        var var_id = s.fresh()
        emit(s.globals, OP_VARIABLE, ptr_t, var_id, STORAGE_UNIFORM_CONSTANT)
        emit(s.decorations, OP_DECORATE, var_id, DECORATION_DESCRIPTOR_SET, UInt32(0))
        emit(s.decorations, OP_DECORATE, var_id, DECORATION_BINDING, UInt32(base_binding + m))
        s.interface_vars.append(var_id)
        out.append((img_t, var_id))
    return out^


def hiz_depth_downsample_shader(hiz_mip_binding_base: Int = BIND_AAA_SWAPCHAIN_IMG + 1) -> List[UInt32]:
    """Compute Shader (`8x8x1`) building a conservative Reverse-Z min-reduction Hi-Z pyramid (`R32_SFLOAT`)
    directly into per-mip `R32f` storage-image views (`hiz_mip_binding_base + 0..11`, zero buffer-to-image copies!).
    Uses the unified AAA descriptor set:
      - `BIND_AAA_DEPTH_TEX` (`D32_SFLOAT` depth buffer) for `mip_level == 0`
      - `hiz_mip_binding_base + m` (`image2D r32f` per-mip views of `hiz_img` in `LAYOUT_GENERAL`)
    Push constants:
      - `push[0]`: `dst_w`
      - `push[1]`: `dst_h`
      - `push[2]`: `src_w`
      - `push[3]`: `src_h`
      - `push[6]`: `mip_level` (`0` = sample depth -> mip 0 storage view; `> 0` = 2x2 conservative min-reduction)
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var depth_samp = s.sampled_image_2d(BIND_AAA_DEPTH_TEX)
    var hiz_mips = _declare_r32f_storage_mip_views(s, hiz_mip_binding_base, AAA_HIZ_MAX_MIPS)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var dst_w = s.push_word(0)
    var dst_h = s.push_word(1)
    var src_w = s.push_word(2)
    var src_h = s.push_word(3)
    var mip_level = s.push_word(6)

    s.return_if(s.logical_or(s.uge(px, dst_w), s.uge(py, dst_h)))
    var dst_coord = s.uvec2(px, py)
    var zero_f = s.float(0.0)
    var one_f = s.float(1.0)

    s.begin_if(s.ieq(mip_level, s.uint(0)))
    var u = s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), s.float_from_uint(dst_w))
    var v = s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), s.float_from_uint(dst_h))
    var d0 = s.extract_f(s.sample_2d_lod(depth_samp, s.vec2(u, v), zero_f), 0)
    s.image_write(hiz_mips[0], dst_coord, s.vec4(d0, zero_f, zero_f, one_f))
    s.begin_else()
    var max_sx = s.isub(src_w, s.uint(1))
    var max_sy = s.isub(src_h, s.uint(1))
    var sx0 = s.imul(px, s.uint(2))
    var sy0 = s.imul(py, s.uint(2))
    var sx1 = s.umin(s.iadd(sx0, s.uint(1)), max_sx)
    var sy1 = s.umin(s.iadd(sy0, s.uint(1)), max_sy)
    var odd_w = s.logical_and(s.ine(s.bit_and(src_w, s.uint(1)), s.uint(0)), s.ieq(px, s.isub(dst_w, s.uint(1))))
    var odd_h = s.logical_and(s.ine(s.bit_and(src_h, s.uint(1)), s.uint(0)), s.ieq(py, s.isub(dst_h, s.uint(1))))

    for m in range(1, AAA_HIZ_MAX_MIPS):
        s.begin_if(s.ieq(mip_level, s.uint(UInt32(m))))
        var src_img = hiz_mips[m - 1]
        var dst_img = hiz_mips[m]
        var t00 = s.extract_f(s.image_read(src_img, s.uvec2(sx0, sy0)), 0)
        var t10 = s.extract_f(s.image_read(src_img, s.uvec2(sx1, sy0)), 0)
        var t01 = s.extract_f(s.image_read(src_img, s.uvec2(sx0, sy1)), 0)
        var t11 = s.extract_f(s.image_read(src_img, s.uvec2(sx1, sy1)), 0)
        var min_d = s.fvar(s.nmin(s.nmin(t00, t10), s.nmin(t01, t11)))

        # Conservative odd-width / odd-height edge reduction for non-power-of-two resolutions
        s.begin_if(odd_w)
        var t20 = s.extract_f(s.image_read(src_img, s.uvec2(max_sx, sy0)), 0)
        var t21 = s.extract_f(s.image_read(src_img, s.uvec2(max_sx, sy1)), 0)
        s.store(min_d, s.nmin(s.load_f(min_d), s.nmin(t20, t21)))
        s.end_if()
        s.begin_if(odd_h)
        var t02 = s.extract_f(s.image_read(src_img, s.uvec2(sx0, max_sy)), 0)
        var t12 = s.extract_f(s.image_read(src_img, s.uvec2(sx1, max_sy)), 0)
        s.store(min_d, s.nmin(s.load_f(min_d), s.nmin(t02, t12)))
        s.begin_if(odd_w)
        var t22 = s.extract_f(s.image_read(src_img, s.uvec2(max_sx, max_sy)), 0)
        s.store(min_d, s.nmin(s.load_f(min_d), t22))
        s.end_if()
        s.end_if()

        s.image_write(dst_img, dst_coord, s.vec4(s.load_f(min_d), zero_f, zero_f, one_f))
        s.end_if()
    s.end_if()

    return s.finish()


# ============================================================================
# 5. SPIR-V Vertex-Pull Unpacking for `PackedMeshletBuffer` (12 B/vert + 3 B/tri)
# ============================================================================

def emit_unpack_packed_meshlet_vertex(
    mut s: AaaSpirvModule,
    b_packed_meta: UInt32,
    b_packed_verts: UInt32,
    b_packed_micro_idx: UInt32,
    meshlet_id: UInt32,
    local_corner_idx: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32]:
    """Unpacks one quantized vertex from `PackedMeshletBuffer` GPU streams (`12 B/vert` + `3 B/tri`
    uint8 micro-indices) returning `(pos_x, pos_y, pos_z, uv_u, uv_v, norm_x, norm_y, norm_z)`.
    - `b_packed_meta` (8 words/meshlet): `[0..2] aabb_min.xyz`, `[3..5] aabb_ext.xyz`,
      `[6] vertex_offset`, `[7] (micro_index_byte_offset << 8) | tri_count`.
    - `b_packed_verts` (3 words/vert = 12 B): `[0] (qy<<16)|qx`, `[1] (oct_ny<<24)|(oct_nx<<16)|qz`, `[2] f16_uv`."""
    var m_base = s.imul(meshlet_id, s.uint(8))
    var min_x = s.load_float(b_packed_meta, m_base)
    var min_y = s.load_float(b_packed_meta, s.iadd(m_base, s.uint(1)))
    var min_z = s.load_float(b_packed_meta, s.iadd(m_base, s.uint(2)))
    var ext_x = s.load_float(b_packed_meta, s.iadd(m_base, s.uint(3)))
    var ext_y = s.load_float(b_packed_meta, s.iadd(m_base, s.uint(4)))
    var ext_z = s.load_float(b_packed_meta, s.iadd(m_base, s.uint(5)))
    var vtx_off = s.load_word(b_packed_meta, s.iadd(m_base, s.uint(6)))
    var mi_pack = s.load_word(b_packed_meta, s.iadd(m_base, s.uint(7)))
    var mi_byte_off = s.shr(mi_pack, s.uint(8))

    # Byte-unpack `UInt8` micro-index from packed 32-bit word stream
    var byte_pos = s.iadd(mi_byte_off, local_corner_idx)
    var idx_word = s.load_word(b_packed_micro_idx, s.shr(byte_pos, s.uint(2)))
    var byte_shift = s.shl(s.bit_and(byte_pos, s.uint(3)), s.uint(3))
    var local_v = s.bit_and(s.shr(idx_word, byte_shift), s.uint(0xFF))

    var v_word_base = s.imul(s.iadd(vtx_off, local_v), s.uint(3))
    var w0 = s.load_word(b_packed_verts, v_word_base)
    var w1 = s.load_word(b_packed_verts, s.iadd(v_word_base, s.uint(1)))
    var w2 = s.load_word(b_packed_verts, s.iadd(v_word_base, s.uint(2)))

    var inv_u16 = s.float(1.0 / 65535.0)
    var qx = s.float_from_uint(s.bit_and(w0, s.uint(0xFFFF)))
    var qy = s.float_from_uint(s.shr(w0, s.uint(16)))
    var qz = s.float_from_uint(s.bit_and(w1, s.uint(0xFFFF)))
    var px = s.fma(s.fmul(qx, inv_u16), ext_x, min_x)
    var py = s.fma(s.fmul(qy, inv_u16), ext_y, min_y)
    var pz = s.fma(s.fmul(qz, inv_u16), ext_z, min_z)
    var uv = s.unpack_f16x2(w2)

    # Unpack signed-8-bit octahedral normal `(oct_nx, oct_ny)` from upper 16 bits of `w1`
    var bx_u = s.bit_and(s.shr(w1, s.uint(16)), s.uint(0xFF))
    var by_u = s.bit_and(s.shr(w1, s.uint(24)), s.uint(0xFF))
    var bx_f = s.float_from_uint(bx_u)
    var by_f = s.float_from_uint(by_u)
    var sx_f = s.select_f(s.fge(bx_f, s.float(128.0)), s.fsub(bx_f, s.float(256.0)), bx_f)
    var sy_f = s.select_f(s.fge(by_f, s.float(128.0)), s.fsub(by_f, s.float(256.0)), by_f)
    var ox = s.nclamp(s.fmul(sx_f, s.float(1.0 / 127.0)), s.float(-1.0), s.float(1.0))
    var oy = s.nclamp(s.fmul(sy_f, s.float(1.0 / 127.0)), s.float(-1.0), s.float(1.0))
    var oz = s.fsub(s.fsub(s.float(1.0), s.fabs(ox)), s.fabs(oy))
    var sign_x = s.select_f(s.fge(ox, s.float(0.0)), s.float(1.0), s.float(-1.0))
    var sign_y = s.select_f(s.fge(oy, s.float(0.0)), s.float(1.0), s.float(-1.0))
    var fold = s.flt(oz, s.float(0.0))
    var rx = s.select_f(fold, s.fmul(s.fsub(s.float(1.0), s.fabs(oy)), sign_x), ox)
    var ry = s.select_f(fold, s.fmul(s.fsub(s.float(1.0), s.fabs(ox)), sign_y), oy)
    var nrm = emit_vec3_normalize(s, rx, ry, oz)
    return (px, py, pz, uv[0], uv[1], nrm[0], nrm[1], nrm[2])


def emit_unpack_flvm_page_vertex(
    mut s: AaaSpirvModule,
    b_flvm_pool: UInt32,
    p_base: UInt32,
    local_corner_idx: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32]:
    """Unpacks one quantized vertex from a resident `FLVM` page in `BIND_AAA_FLVM_PAGE_POOL` (#003/#065),
    returning `(pos_x, pos_y, pos_z, uv_u, uv_v, norm_x, norm_y, norm_z)` matching `emit_unpack_packed_meshlet_vertex`.
    Page header at `p_base`: `[0..2]=aabb_min.xyz`, `[3..5]=aabb_ext.xyz`, `[6]=vtx_word_off`, `[7]=mi_byte_off`."""
    var min_x = s.load_float(b_flvm_pool, p_base)
    var min_y = s.load_float(b_flvm_pool, s.iadd(p_base, s.uint(1)))
    var min_z = s.load_float(b_flvm_pool, s.iadd(p_base, s.uint(2)))
    var ext_x = s.load_float(b_flvm_pool, s.iadd(p_base, s.uint(3)))
    var ext_y = s.load_float(b_flvm_pool, s.iadd(p_base, s.uint(4)))
    var ext_z = s.load_float(b_flvm_pool, s.iadd(p_base, s.uint(5)))
    var v_off = s.load_word(b_flvm_pool, s.iadd(p_base, s.uint(6)))
    var mi_off = s.load_word(b_flvm_pool, s.iadd(p_base, s.uint(7)))

    var bpos = s.iadd(mi_off, local_corner_idx)
    var iw = s.load_word(b_flvm_pool, s.iadd(p_base, s.shr(bpos, s.uint(2))))
    var lv = s.bit_and(s.shr(iw, s.shl(s.bit_and(bpos, s.uint(3)), s.uint(3))), s.uint(0xFF))
    var vw = s.iadd(s.iadd(p_base, v_off), s.imul(lv, s.uint(3)))
    var w0 = s.load_word(b_flvm_pool, vw)
    var w1 = s.load_word(b_flvm_pool, s.iadd(vw, s.uint(1)))
    var w2 = s.load_word(b_flvm_pool, s.iadd(vw, s.uint(2)))

    var inv_u16 = s.float(1.0 / 65535.0)
    var qx = s.float_from_uint(s.bit_and(w0, s.uint(0xFFFF)))
    var qy = s.float_from_uint(s.shr(w0, s.uint(16)))
    var qz = s.float_from_uint(s.bit_and(w1, s.uint(0xFFFF)))
    var px = s.fma(s.fmul(qx, inv_u16), ext_x, min_x)
    var py = s.fma(s.fmul(qy, inv_u16), ext_y, min_y)
    var pz = s.fma(s.fmul(qz, inv_u16), ext_z, min_z)
    var uv = s.unpack_f16x2(w2)

    var bx_u = s.bit_and(s.shr(w1, s.uint(16)), s.uint(0xFF))
    var by_u = s.bit_and(s.shr(w1, s.uint(24)), s.uint(0xFF))
    var bx_f = s.float_from_uint(bx_u)
    var by_f = s.float_from_uint(by_u)
    var sx_f = s.select_f(s.fge(bx_f, s.float(128.0)), s.fsub(bx_f, s.float(256.0)), bx_f)
    var sy_f = s.select_f(s.fge(by_f, s.float(128.0)), s.fsub(by_f, s.float(256.0)), by_f)
    var ox = s.nclamp(s.fmul(sx_f, s.float(1.0 / 127.0)), s.float(-1.0), s.float(1.0))
    var oy = s.nclamp(s.fmul(sy_f, s.float(1.0 / 127.0)), s.float(-1.0), s.float(1.0))
    var oz = s.fsub(s.fsub(s.float(1.0), s.fabs(ox)), s.fabs(oy))
    var sign_x = s.select_f(s.fge(ox, s.float(0.0)), s.float(1.0), s.float(-1.0))
    var sign_y = s.select_f(s.fge(oy, s.float(0.0)), s.float(1.0), s.float(-1.0))
    var fold = s.flt(oz, s.float(0.0))
    var rx = s.select_f(fold, s.fmul(s.fsub(s.float(1.0), s.fabs(oy)), sign_x), ox)
    var ry = s.select_f(fold, s.fmul(s.fsub(s.float(1.0), s.fabs(ox)), sign_y), oy)
    var nrm = emit_vec3_normalize(s, rx, ry, oz)
    return (px, py, pz, uv[0], uv[1], nrm[0], nrm[1], nrm[2])


def visbuffer_packed_meshlet_vertex_shader() -> List[UInt32]:
    """Vertex-Pull VisBuffer64 Vertex Shader reading `PackedMeshletBuffer` (`12 B/vert` + `3 B/tri`
    uint8 micro-indices) directly without unpacking to 48 B/vert + 12 B/tri on CPU, and reading
    resident `(toc_idx, page_slot)` payloads from dedicated `BIND_AAA_FLVM_PAGE_POOL` /
    `BIND_AAA_FLVM_RESIDENCY` when `AAA_INSTANCE_FLVM_PAGE_BIT` is set (#003/#065)."""
    var s = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
    var b_packed_verts = s.buffer(BIND_AAA_VERTICES)
    var b_packed_micro = s.buffer(BIND_AAA_INDICES)
    var b_packed_meta = s.buffer(BIND_AAA_MESHLETS)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_flvm_pool = s.buffer(BIND_AAA_FLVM_PAGE_POOL)
    var b_flvm_res = s.buffer(BIND_AAA_FLVM_RESIDENCY)
    var b_draw_pairs = s.buffer(BIND_AAA_DRAW_PAIRS)
    var out_vis = s.add_stage_io(STORAGE_OUTPUT, s.type_uvec2, location=0, flat=True)

    var corner_idx = s.vertex_index()
    var draw_slot = s.instance_index()
    var dp_off = s.imul(draw_slot, s.uint(2))
    var inst_id = s.load_word(b_draw_pairs, dp_off)
    var ml_id = s.load_word(b_draw_pairs, s.iadd(dp_off, s.uint(1)))

    var inst_base = s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var mat_override = s.load_word(b_instances, s.iadd(inst_base, s.uint(34)))
    var mat_ov16 = s.bit_and(mat_override, s.uint(0xFFFF))
    var inst_w39 = s.load_word(b_instances, s.iadd(inst_base, s.uint(39)))
    var inst_mat16 = s.bit_and(inst_w39, s.uint(0xFFFF))
    var is_flvm = s.ine(s.bit_and(inst_w39, s.uint(AAA_INSTANCE_FLVM_PAGE_BIT)), s.uint(0))

    var lpx_v = s.fvar(s.float(0.0))
    var lpy_v = s.fvar(s.float(0.0))
    var lpz_v = s.fvar(s.float(0.0))
    var mat_v = s.uvar(s.select_u(s.ieq(mat_ov16, s.uint(0xFFFF)), inst_mat16, mat_ov16))
    var vis_ml_v = s.uvar(ml_id)

    s.begin_if(is_flvm)
    # Resident `page_slot` lookup in dedicated `BIND_AAA_FLVM_RESIDENCY` (`AAA_FLVM_RESIDENCY_WORDS` = 12 words/slot):
    #   word 0 = toc_idx, word 1 = tri_cnt|(ml_cnt<<16), word 2 = payload_bytes, word 3 = resident_bit|(mat_id<<16),
    #   words 4..7 = sphere(cx,cy,cz,r), words 8..11 = cone(ax,ay,az,sin)
    var page_slot = s.bit_and(ml_id, s.uint(0xFFFF))
    var res_base = s.imul(page_slot, s.uint(UInt32(AAA_FLVM_RESIDENCY_WORDS)))
    var res_bytes = s.load_word(b_flvm_res, s.iadd(res_base, s.uint(2)))
    var res_flags = s.load_word(b_flvm_res, s.iadd(res_base, s.uint(3)))
    var is_res = s.logical_and(
        s.ine(s.bit_and(res_flags, s.uint(1)), s.uint(0)),
        s.ine(res_bytes, s.uint(0)),
    )
    var pw_raw = s.push_word(5)
    var page_words = s.select_u(s.ine(pw_raw, s.uint(0)), s.umax(s.uint(64), pw_raw), s.uint(4096))
    var p_base = s.imul(page_slot, page_words)
    var f_unp = emit_unpack_flvm_page_vertex(s, b_flvm_pool, p_base, corner_idx)
    s.store(lpx_v, s.select_f(is_res, f_unp[0], s.float(0.0)))
    s.store(lpy_v, s.select_f(is_res, f_unp[1], s.float(0.0)))
    s.store(lpz_v, s.select_f(is_res, f_unp[2], s.float(0.0)))
    var res_mat = s.shr(res_flags, s.uint(16))
    s.store(mat_v, s.select_u(s.ieq(mat_ov16, s.uint(0xFFFF)), res_mat, mat_ov16))
    # Store `page_slot` in VisBuffer0 so `emit_visbuffer_shade_preamble` decodes the resident FLVM page directly!
    s.store(vis_ml_v, page_slot)
    s.begin_else()
    var unpacked = emit_unpack_packed_meshlet_vertex(
        s, b_packed_meta, b_packed_verts, b_packed_micro, ml_id, corner_idx
    )
    s.store(lpx_v, unpacked[0])
    s.store(lpy_v, unpacked[1])
    s.store(lpz_v, unpacked[2])
    s.end_if()

    var final_mat = s.load_u(mat_v)
    var final_ml = s.load_u(vis_ml_v)
    var wp = emit_mat4_mul_point(s, b_instances, inst_base, s.load_f(lpx_v), s.load_f(lpy_v), s.load_f(lpz_v))
    var vp_off = s.push_word(0)
    var clip = emit_mat4_mul_point(s, b_globals, vp_off, wp[0], wp[1], wp[2])

    var jx = s.push_float(1)
    var jy = s.push_float(2)
    s.write_clip_position(s.fma(jx, clip[3], clip[0]), s.fma(jy, clip[3], clip[1]), clip[2], clip[3])

    var pay0 = s.bit_or(
        s.shl(s.bit_and(inst_id, s.uint(0x3FF)), s.uint(22)),
        s.umin(s.iadd(final_ml, s.uint(1)), s.uint(0x3FFFFF)),
    )
    var pay1_base = s.bit_or(
        s.shl(final_mat, s.uint(16)),
        s.shl(s.bit_and(s.shr(inst_id, s.uint(10)), s.uint(0xFF)), s.uint(8)),
    )
    emit(s.code, OP_STORE, out_vis[1], s.uvec2(pay0, pay1_base))
    return s.finish()


# ============================================================================
# 6. Compute Sub-Pixel Micro-Triangle `atomicMax` Software Rasterizer (Nanite SW)
# ============================================================================

def visbuffer_sw_micro_tri_raster_shader() -> List[UInt32]:
    """Compute sub-pixel micro-triangle `atomicMax` VisBuffer64 rasterizer for sub-pixel clusters.
    Dispatch `(cluster_count, 1, 1)` with workgroup `(128, 1, 1)` (1 thread per triangle <= 124).
    Push constants:
      [0] = render_w, [1] = render_h, [2] = cluster_count, [3] = draw_pairs_base,
      [4] = jx_clip (f32), [5] = jy_clip (f32), [6] = vp_off (word offset in b_globals, 0=main).
    Output SSBO (`BIND_AAA_POST_SCRATCH`): stride 3 UInt32 words per pixel `[depth_u32, pay0, pay1]`
    updated atomically via Reverse-Z `OpAtomicUMax` on `depth_u32` (nearer = larger Reverse-Z!)."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=128, group_height=1, push_words=AAA_PUSH_WORDS)
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_meshlets = s.buffer(BIND_AAA_MESHLETS)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_draw_pairs = s.buffer(BIND_AAA_DRAW_PAIRS)
    var b_sw_vis = s.buffer(BIND_AAA_POST_SCRATCH)
    var b_flvm_pool = s.buffer(BIND_AAA_FLVM_PAGE_POOL)
    var b_flvm_res = s.buffer(BIND_AAA_FLVM_RESIDENCY)
    var hw_depth_tex = s.sampled_image_2d(BIND_AAA_DEPTH_TEX)

    var cluster_idx = s.workgroup_axis(0)
    var tri_local = s.local_axis(0)
    var render_w = s.push_word(0)
    var render_h = s.push_word(1)
    var cluster_cnt = s.push_word(2)
    var dp_base = s.push_word(3)
    var jx_clip = s.push_float(4)
    var jy_clip = s.push_float(5)
    var vp_off = s.push_word(6)
    var test_hw_depth = s.ine(s.push_word(7), s.uint(0))
    var packed_mode = s.ine(s.push_word(8), s.uint(0))
    var flvm_pw_raw = s.push_word(9)
    var flvm_page_words = s.select_u(s.ine(flvm_pw_raw, s.uint(0)), s.umax(s.uint(64), flvm_pw_raw), s.uint(4096))

    s.return_if(s.uge(cluster_idx, cluster_cnt))

    var dp_off = s.imul(s.iadd(dp_base, cluster_idx), s.uint(2))
    var inst_id = s.load_word(b_draw_pairs, dp_off)
    var ml_id = s.load_word(b_draw_pairs, s.iadd(dp_off, s.uint(1)))

    var inst_base = s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var mat_override = s.load_word(b_instances, s.iadd(inst_base, s.uint(34)))
    var mat_ov16 = s.bit_and(mat_override, s.uint(0xFFFF))
    var inst_w39 = s.load_word(b_instances, s.iadd(inst_base, s.uint(39)))
    var is_flvm = s.ine(s.bit_and(inst_w39, s.uint(AAA_INSTANCE_FLVM_PAGE_BIT)), s.uint(0))

    var tri_count_v = s.uvar(s.uint(0))
    var ml_mat_v = s.uvar(s.uint(0))
    var p0x_v = s.fvar(s.float(0.0)); var p0y_v = s.fvar(s.float(0.0)); var p0z_v = s.fvar(s.float(0.0))
    var p1x_v = s.fvar(s.float(0.0)); var p1y_v = s.fvar(s.float(0.0)); var p1z_v = s.fvar(s.float(0.0))
    var p2x_v = s.fvar(s.float(0.0)); var p2y_v = s.fvar(s.float(0.0)); var p2z_v = s.fvar(s.float(0.0))

    s.begin_if(is_flvm)
    # Dedicated non-aliased `FLVM` page-pool micro-triangle decode (#003/#065)
    var f_slot = s.bit_and(ml_id, s.uint(0xFFFF))
    var f_res_base = s.imul(f_slot, s.uint(UInt32(AAA_FLVM_RESIDENCY_WORDS)))
    var f_w1 = s.load_word(b_flvm_res, s.iadd(f_res_base, s.uint(1)))
    var f_bytes = s.load_word(b_flvm_res, s.iadd(f_res_base, s.uint(2)))
    var f_flags = s.load_word(b_flvm_res, s.iadd(f_res_base, s.uint(3)))
    var f_res = s.logical_and(s.ine(s.bit_and(f_flags, s.uint(1)), s.uint(0)), s.ine(f_bytes, s.uint(0)))
    var f_tc = s.select_u(f_res, s.bit_and(f_w1, s.uint(0xFFFF)), s.uint(0))
    s.store(tri_count_v, f_tc)
    s.store(ml_mat_v, s.shr(f_flags, s.uint(16)))
    s.begin_if(s.ult(tri_local, f_tc))
    var f_pbase = s.imul(f_slot, flvm_page_words)
    var fc0_idx = s.imul(tri_local, s.uint(3))
    var fu0 = emit_unpack_flvm_page_vertex(s, b_flvm_pool, f_pbase, fc0_idx)
    var fu1 = emit_unpack_flvm_page_vertex(s, b_flvm_pool, f_pbase, s.iadd(fc0_idx, s.uint(1)))
    var fu2 = emit_unpack_flvm_page_vertex(s, b_flvm_pool, f_pbase, s.iadd(fc0_idx, s.uint(2)))
    s.store(p0x_v, fu0[0]); s.store(p0y_v, fu0[1]); s.store(p0z_v, fu0[2])
    s.store(p1x_v, fu1[0]); s.store(p1y_v, fu1[1]); s.store(p1z_v, fu1[2])
    s.store(p2x_v, fu2[0]); s.store(p2y_v, fu2[1]); s.store(p2z_v, fu2[2])
    s.end_if()
    s.begin_else()
    s.begin_if(packed_mode)
    var pm_base = s.imul(ml_id, s.uint(8))
    var pm_tc = s.bit_and(s.load_word(b_meshlets, s.iadd(pm_base, s.uint(7))), s.uint(0xFF))
    s.store(tri_count_v, pm_tc)
    s.store(ml_mat_v, s.bit_and(inst_w39, s.uint(0xFFFF)))
    s.begin_if(s.ult(tri_local, pm_tc))
    var c0_idx = s.imul(tri_local, s.uint(3))
    var u0 = emit_unpack_packed_meshlet_vertex(s, b_meshlets, b_verts, b_indices, ml_id, c0_idx)
    var u1 = emit_unpack_packed_meshlet_vertex(s, b_meshlets, b_verts, b_indices, ml_id, s.iadd(c0_idx, s.uint(1)))
    var u2 = emit_unpack_packed_meshlet_vertex(s, b_meshlets, b_verts, b_indices, ml_id, s.iadd(c0_idx, s.uint(2)))
    s.store(p0x_v, u0[0]); s.store(p0y_v, u0[1]); s.store(p0z_v, u0[2])
    s.store(p1x_v, u1[0]); s.store(p1y_v, u1[1]); s.store(p1z_v, u1[2])
    s.store(p2x_v, u2[0]); s.store(p2y_v, u2[1]); s.store(p2z_v, u2[2])
    s.end_if()
    s.begin_else()
    var ml_base = s.imul(ml_id, s.uint(12))
    var first_tri = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(8)))
    var std_tc = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(9)))
    s.store(tri_count_v, std_tc)
    s.store(ml_mat_v, s.load_word(b_meshlets, s.iadd(ml_base, s.uint(11))))
    s.begin_if(s.ult(tri_local, std_tc))
    var tri_idx_base = s.imul(s.iadd(first_tri, tri_local), s.uint(3))
    var i0 = s.load_word(b_indices, tri_idx_base)
    var i1 = s.load_word(b_indices, s.iadd(tri_idx_base, s.uint(1)))
    var i2 = s.load_word(b_indices, s.iadd(tri_idx_base, s.uint(2)))
    var v0b = s.imul(i0, s.uint(12))
    var v1b = s.imul(i1, s.uint(12))
    var v2b = s.imul(i2, s.uint(12))
    s.store(p0x_v, s.load_float(b_verts, v0b)); s.store(p0y_v, s.load_float(b_verts, s.iadd(v0b, s.uint(1)))); s.store(p0z_v, s.load_float(b_verts, s.iadd(v0b, s.uint(2))))
    s.store(p1x_v, s.load_float(b_verts, v1b)); s.store(p1y_v, s.load_float(b_verts, s.iadd(v1b, s.uint(1)))); s.store(p1z_v, s.load_float(b_verts, s.iadd(v1b, s.uint(2))))
    s.store(p2x_v, s.load_float(b_verts, v2b)); s.store(p2y_v, s.load_float(b_verts, s.iadd(v2b, s.uint(1)))); s.store(p2z_v, s.load_float(b_verts, s.iadd(v2b, s.uint(2))))
    s.end_if()
    s.end_if()
    s.end_if()

    var tri_count = s.load_u(tri_count_v)
    s.return_if(s.uge(tri_local, tri_count))
    var final_mat = s.select_u(s.ieq(mat_ov16, s.uint(0xFFFF)), s.load_u(ml_mat_v), mat_ov16)

    var w0 = emit_mat4_mul_point(s, b_instances, inst_base, s.load_f(p0x_v), s.load_f(p0y_v), s.load_f(p0z_v))
    var w1 = emit_mat4_mul_point(s, b_instances, inst_base, s.load_f(p1x_v), s.load_f(p1y_v), s.load_f(p1z_v))
    var w2 = emit_mat4_mul_point(s, b_instances, inst_base, s.load_f(p2x_v), s.load_f(p2y_v), s.load_f(p2z_v))

    var c0 = emit_mat4_mul_point(s, b_globals, vp_off, w0[0], w0[1], w0[2])
    var c1 = emit_mat4_mul_point(s, b_globals, vp_off, w1[0], w1[1], w1[2])
    var c2 = emit_mat4_mul_point(s, b_globals, vp_off, w2[0], w2[1], w2[2])

    # Reject triangles touching or behind the near plane (w <= 1e-4)
    var eps_w = s.float(1e-4)
    var behind = s.logical_or(s.fle(c0[3], eps_w), s.logical_or(s.fle(c1[3], eps_w), s.fle(c2[3], eps_w)))
    s.return_if(behind)

    var wf = s.float_from_uint(render_w)
    var hf = s.float_from_uint(render_h)
    var half_f = s.float(0.5)
    var one_f = s.float(1.0)
    var zero_f = s.float(0.0)

    var iw0 = s.fdiv(one_f, c0[3])
    var iw1 = s.fdiv(one_f, c1[3])
    var iw2 = s.fdiv(one_f, c2[3])
    var sx0 = s.fmul(s.fma(s.fmul(s.fma(jx_clip, c0[3], c0[0]), iw0), half_f, half_f), wf)
    var sy0 = s.fmul(s.fsub(half_f, s.fmul(s.fmul(s.fma(jy_clip, c0[3], c0[1]), iw0), half_f)), hf)
    var sz0 = s.fmul(c0[2], iw0)

    var sx1 = s.fmul(s.fma(s.fmul(s.fma(jx_clip, c1[3], c1[0]), iw1), half_f, half_f), wf)
    var sy1 = s.fmul(s.fsub(half_f, s.fmul(s.fmul(s.fma(jy_clip, c1[3], c1[1]), iw1), half_f)), hf)
    var sz1 = s.fmul(c1[2], iw1)

    var sx2 = s.fmul(s.fma(s.fmul(s.fma(jx_clip, c2[3], c2[0]), iw2), half_f, half_f), wf)
    var sy2 = s.fmul(s.fsub(half_f, s.fmul(s.fmul(s.fma(jy_clip, c2[3], c2[1]), iw2), half_f)), hf)
    var sz2 = s.fmul(c2[2], iw2)

    # Signed 2x triangle area (screen-space CCW); reject degenerate / back-facing micro-tris
    var e1x = s.fsub(sx1, sx0); var e1y = s.fsub(sy1, sy0)
    var e2x = s.fsub(sx2, sx0); var e2y = s.fsub(sy2, sy0)
    var area2 = s.fsub(s.fmul(e1x, e2y), s.fmul(e1y, e2x))
    s.return_if(s.fle(s.fabs(area2), s.float(1e-6)))
    var inv_area = s.fdiv(one_f, area2)

    # Tight clamped integer pixel bounding box (sub-pixel micro-triangle fast path <= 16x16 px)
    var max_wf = s.fsub(wf, one_f)
    var max_hf = s.fsub(hf, one_f)
    var bx0_f = s.nclamp(s.ffloor(s.nmin(sx0, s.nmin(sx1, sx2))), zero_f, max_wf)
    var by0_f = s.nclamp(s.ffloor(s.nmin(sy0, s.nmin(sy1, sy2))), zero_f, max_hf)
    var bx1_f = s.nclamp(s.ffloor(s.nmax(sx0, s.nmax(sx1, sx2))), zero_f, max_wf)
    var by1_f = s.nclamp(s.ffloor(s.nmax(sy0, s.nmax(sy1, sy2))), zero_f, max_hf)

    var min_x = s.uint_from_float(bx0_f)
    var min_y = s.uint_from_float(by0_f)
    var max_x = s.umin(s.uint_from_float(bx1_f), s.iadd(min_x, s.uint(15)))
    var max_y = s.umin(s.uint_from_float(by1_f), s.iadd(min_y, s.uint(15)))

    var pay0 = s.bit_or(
        s.shl(s.bit_and(inst_id, s.uint(0x3FF)), s.uint(22)),
        s.umin(s.iadd(ml_id, s.uint(1)), s.uint(0x3FFFFF)),
    )
    var pay1 = s.bit_or(
        s.shl(final_mat, s.uint(16)),
        s.bit_or(
            s.shl(s.bit_and(s.shr(inst_id, s.uint(10)), s.uint(0xFF)), s.uint(8)),
            s.bit_and(tri_local, s.uint(0xFF)),
        ),
    )

    var py_var = s.uvar(min_y)
    s.begin_loop()
    var py = s.load_u(py_var)
    s.break_if(s.ult(max_y, py))
    var py_c = s.fadd(s.float_from_uint(py), half_f)

    var px_var = s.uvar(min_x)
    s.begin_loop()
    var px = s.load_u(px_var)
    s.break_if(s.ult(max_x, px))
    var px_c = s.fadd(s.float_from_uint(px), half_f)

    # Edge barycentric weights for pixel center `(px + 0.5, py + 0.5)`
    var w0_e = s.fmul(s.fsub(s.fmul(s.fsub(sx2, sx1), s.fsub(py_c, sy1)), s.fmul(s.fsub(sy2, sy1), s.fsub(px_c, sx1))), inv_area)
    var w1_e = s.fmul(s.fsub(s.fmul(s.fsub(sx0, sx2), s.fsub(py_c, sy2)), s.fmul(s.fsub(sy0, sy2), s.fsub(px_c, sx2))), inv_area)
    var w2_e = s.fsub(one_f, s.fadd(w0_e, w1_e))
    var inside = s.logical_and(
        s.fge(w0_e, zero_f),
        s.logical_and(s.fge(w1_e, zero_f), s.fge(w2_e, zero_f)),
    )
    s.begin_if(inside)
    var z_interp = s.nclamp(s.fma(w0_e, sz0, s.fma(w1_e, sz1, s.fmul(w2_e, sz2))), zero_f, one_f)
    var pass_hw_z = s.uvar(s.uint(1))
    s.begin_if(test_hw_depth)
    var hw_z = s.extract_f(s.texel_fetch_f2d(hw_depth_tex, s.uvec2(px, py), s.uint(0)), 0)
    s.begin_if(s.flt(z_interp, hw_z))
    s.store(pass_hw_z, s.uint(0))
    s.end_if()
    s.end_if()
    s.begin_if(s.ine(s.load_u(pass_hw_z), s.uint(0)))
    var z_u32 = s.bitcast_uint(z_interp)
    var pix_base = s.imul(s.iadd(s.imul(py, render_w), px), s.uint(3))
    var prev_z = s.atomic_umax_word(b_sw_vis, pix_base, z_u32)
    s.begin_if(s.ult(prev_z, z_u32))
    s.store_word(b_sw_vis, s.iadd(pix_base, s.uint(1)), pay0)
    s.store_word(b_sw_vis, s.iadd(pix_base, s.uint(2)), pay1)
    s.end_if()
    s.end_if()
    s.end_if()

    s.store(px_var, s.iadd(px, s.uint(1)))
    s.end_loop()

    s.store(py_var, s.iadd(py, s.uint(1)))
    s.end_loop()
    return s.finish()


def visbuffer_sw_micro_tri_merge_fragment_shader() -> List[UInt32]:
    """Fullscreen fragment merge pass copying winning SW micro-triangle VisBuffer64 payloads
    from `BIND_AAA_POST_SCRATCH` (`[z_u32, pay0, pay1]` per pixel) into `vis_img` (`R32G32_UINT`)
    AND writing Reverse-Z `gl_FragDepth` (`BuiltInFragDepth`, `DepthReplacing`) into `depth_img`
    (`depth_test=True, depth_write=True, COMPARE_GREATER_OR_EQUAL`).
    Pixels with `z_u32 == 0` are discarded (`OpKill`) so HW VisBuffer64/depth pixels are preserved untouched.
    Push[0] = render_w, Push[1] = render_h."""
    var s = AaaSpirvModule(MODEL_FRAGMENT, push_words=AAA_PUSH_WORDS, early_depth=False)
    var b_sw_vis = s.buffer(BIND_AAA_POST_SCRATCH)
    var out_vis = s.add_stage_io(STORAGE_OUTPUT, s.type_uvec2, location=0, flat=False)
    # Declare `BuiltIn FragDepth` (`22`) output for hardware Reverse-Z depth merge
    var ptr_frag_depth = s.fresh()
    var frag_depth_var = s.fresh()
    emit(s.globals, OP_TYPE_POINTER, ptr_frag_depth, STORAGE_OUTPUT, s.type_float)
    emit(s.globals, OP_VARIABLE, ptr_frag_depth, frag_depth_var, STORAGE_OUTPUT)
    emit(s.decorations, OP_DECORATE, frag_depth_var, UInt32(11), UInt32(22))  # Decoration BuiltIn = 11, FragDepth = 22
    s.interface_vars.append(frag_depth_var)

    var fc = s.frag_coord()
    var px = s.saturate_uint(s.ffloor(s.extract_f(fc, 0)))
    var py = s.saturate_uint(s.ffloor(s.extract_f(fc, 1)))
    var render_w = s.push_word(0)
    var render_h = s.push_word(1)
    s.discard_if(s.logical_or(s.uge(px, render_w), s.uge(py, render_h)))
    var pix_base = s.imul(s.iadd(s.imul(py, render_w), px), s.uint(3))
    var z_u32 = s.load_word(b_sw_vis, pix_base)
    s.discard_if(s.ieq(z_u32, s.uint(0)))
    var pay0 = s.load_word(b_sw_vis, s.iadd(pix_base, s.uint(1)))
    var pay1 = s.load_word(b_sw_vis, s.iadd(pix_base, s.uint(2)))
    emit(s.code, OP_STORE, out_vis[1], s.uvec2(pay0, pay1))
    emit(s.code, OP_STORE, frag_depth_var, s.bitcast_float(z_u32))
    var raw = s.finish()
    # Inject `OpExecutionMode %main DepthReplacing` (opcode 16, mode 12) immediately after `OriginUpperLeft` (mode 7)
    var out = List[UInt32](capacity=len(raw) + 3)
    var injected = False
    var i = 0
    while i < len(raw):
        if i < 5:
            out.append(raw[i])
            i += 1
            continue
        var hdr = raw[i]
        var wc = Int(hdr >> UInt32(16))
        var op = hdr & UInt32(0xFFFF)
        for k in range(wc):
            if i + k < len(raw):
                out.append(raw[i + k])
        if (not injected) and op == UInt32(16) and wc == 3 and i + 2 < len(raw) and raw[i + 2] == UInt32(7):
            out.append((UInt32(3) << UInt32(16)) | UInt32(16))
            out.append(raw[i + 1])
            out.append(UInt32(12))  # ExecutionMode DepthReplacing = 12
            injected = True
        i += max(1, wc)
    return out^


comptime AAA_SDF_CHUNK_MAX_TRIS: Int = 255  # `visbuffer_fragment_shader` packs `gl_PrimitiveID & 0xFF` (0..254)


def forward_alpha_surface_vertex_shader() -> List[UInt32]:
    """Indexed vertex shader matching `SurfaceShader.compile_spirv_forward_alpha()` ABI (Flint v13 #016):
    reads `gl_VertexIndex` from 48-byte `BIND_AAA_VERTICES` and `gl_InstanceIndex` from `BIND_AAA_INSTANCES`,
    transforms by `BIND_AAA_GLOBALS[0..15]` (`view_proj`) + TAA jitter (`[101..102]`), and outputs
    `loc 0 = vec3 world_pos`, `loc 1 = vec3 world_normal`, `loc 2 = vec2 uv` without touching
    `push_word(0)` (`time`), `push_word(2)` (`mat_id`), or `push_word(9)` (`shader_slot`)."""
    var s = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var out_wp = s.add_stage_io(STORAGE_OUTPUT, s.type_vec3, location=0)
    var out_n = s.add_stage_io(STORAGE_OUTPUT, s.type_vec3, location=1)
    var out_uv = s.add_stage_io(STORAGE_OUTPUT, s.type_vec2, location=2)

    var vid = s.vertex_index()
    var inst = s.instance_index()
    var v_base = s.imul(vid, s.uint(12))
    var inst_base = s.imul(inst, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var wp = emit_mat4_mul_point(
        s,
        b_instances,
        inst_base,
        s.load_float(b_verts, v_base),
        s.load_float(b_verts, s.iadd(v_base, s.uint(1))),
        s.load_float(b_verts, s.iadd(v_base, s.uint(2))),
    )
    var wn = emit_mat4_mul_dir(
        s,
        b_instances,
        inst_base,
        s.load_float(b_verts, s.iadd(v_base, s.uint(3))),
        s.load_float(b_verts, s.iadd(v_base, s.uint(4))),
        s.load_float(b_verts, s.iadd(v_base, s.uint(5))),
    )
    var clip = emit_mat4_mul_point(s, b_globals, s.uint(0), wp[0], wp[1], wp[2])
    var jx = s.load_float(b_globals, s.uint(101))
    var jy = s.load_float(b_globals, s.uint(102))
    s.write_clip_position(s.fma(jx, clip[3], clip[0]), s.fma(jy, clip[3], clip[1]), clip[2], clip[3])
    emit(s.code, OP_STORE, out_wp[1], s.vec3(wp[0], wp[1], wp[2]))
    emit(s.code, OP_STORE, out_n[1], s.vec3(wn[0], wn[1], wn[2]))
    emit(
        s.code,
        OP_STORE,
        out_uv[1],
        s.vec2(s.load_float(b_verts, s.iadd(v_base, s.uint(9))), s.load_float(b_verts, s.iadd(v_base, s.uint(10)))),
    )
    return s.finish()


def aaa_sdf_chunk_indirect_shader() -> List[UInt32]:
    """Zero-readback GPU indirect draw chunker for Dual-Contouring SDF sculpts (Flint v13 #075).
    Reads GPU-written `[total_idx_cnt, inst_cnt]` from `BIND_AAA_POST_SCRATCH[src_word..+2]` and emits
    `num_chunks` `VkDrawIndexedIndirectCommand` records (5 UInt32 each) at `BIND_AAA_POST_SCRATCH[dst_word + ci*5]`,
    each capped to `<= 255` triangles (`765` indices) so `visbuffer_fragment_shader`'s `gl_PrimitiveID & 0xFF`
    never wraps or corrupts >256-triangle sculpts!
    Push[0]=num_chunks, Push[1]=src_word, Push[2]=dst_word, Push[3]=base_first_index,
    Push[4]=vertex_offset, Push[5]=first_instance, Push[6]=max_chunk_indices (765)."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=AAA_PUSH_WORDS)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)

    var ci = s.invocation_axis(0)
    var num_chunks = s.push_word(0)
    s.return_if(s.uge(ci, num_chunks))

    var src_w = s.push_word(1)
    var dst_w = s.push_word(2)
    var base_first_idx = s.push_word(3)
    var vtx_off = s.push_word(4)
    var first_inst = s.push_word(5)
    var chunk_cap_in = s.push_word(6)
    var chunk_cap = s.select_u(s.ine(chunk_cap_in, s.uint(0)), chunk_cap_in, s.uint(UInt32(AAA_SDF_CHUNK_MAX_TRIS * 3)))

    var total_idx = s.load_word(b_post, src_w)
    var inst_cnt = s.load_word(b_post, s.iadd(src_w, s.uint(1)))
    var chunk_start = s.imul(ci, chunk_cap)
    var has_rem = s.ult(chunk_start, total_idx)
    var rem = s.select_u(has_rem, s.isub(total_idx, chunk_start), s.uint(0))
    var c_idx_cnt = s.umin(rem, chunk_cap)
    var c_inst_cnt = s.select_u(s.uge(c_idx_cnt, s.uint(3)), inst_cnt, s.uint(0))

    var out_w = s.iadd(dst_w, s.imul(ci, s.uint(5)))
    s.store_word(b_post, out_w, c_idx_cnt)
    s.store_word(b_post, s.iadd(out_w, s.uint(1)), c_inst_cnt)
    s.store_word(b_post, s.iadd(out_w, s.uint(2)), s.iadd(base_first_idx, chunk_start))
    s.store_word(b_post, s.iadd(out_w, s.uint(3)), vtx_off)
    s.store_word(b_post, s.iadd(out_w, s.uint(4)), first_inst)
    return s.finish()
