"""Native Relightable 2D Gaussian Surfel Splatting (`flint.render.aaa_2dgs`).

Pure-Mojo 1.2 + Vulkan 1.3 SPIR-V compute pipeline for first-class relightable 2D Gaussian
Surfels (Huang et al. 2024) unified with Flint's VisBuffer / HDR G-buffer, 16K VSM shadows,
CloudShadowMap, SH9 / ReSTIR / TC-NRC GI, Froxel fog, and `.flook` stylized lookdev:
  1. `SurfelGpu` (64-byte / 16-word aligned): world position, opacity, tangent-frame unit
     quaternion `(U, V, N)`, elliptical radii `(scale_u, scale_v)`, roughness, metallic,
     linear PBR albedo, and emission. Includes pure-Mojo `.flgs` binary pack/unpack and
     ASCII `.ply` parser.
  2. `surfel_2dgs_project_shader()`: frustum-culls surfels, projects to view depth, and
     emits sortable 32-bit front-to-back `(depth_key, surfel_idx)` pairs.
  3. Stable 2-level GPU Subgroup 4-Bit Radix Sort (`surfel_2dgs_radix_hist_shader` with
     `subgroup_add_u32` + `subgroup_elect`, `surfel_2dgs_radix_scan_shader`, and
     `surfel_2dgs_radix_scatter_shader`) sorting visible surfels in `BIND_AAA_HISTORY`
     with zero CPU round-trips and 100% stability.
  4. `surfel_2dgs_raster_shader()`: exact ray-plane ellipse intersection depth-interleaved
     against existing VisBuffer linear depth (`b_hdr[+3]`), writing relit PBR radiance
     (GGX + Lambert + VSM + CloudShadowMap + SH9), linear depth, and signed disk-inscribed
     octahedral normals (`b_hdr[+6..7]`) so downstream SVGF/Froxel/TSR/`.flook` treat
     2DGS surfels as native scene geometry.
"""

from std.collections import List
from std.math import abs, cos, exp, floor, max, min, sin, sqrt
from std.memory import bitcast
from flint.core.math import Vec3
from flint.core.transform import Quat
from flint.render.spirv import AaaSpirvModule, MODEL_GL_COMPUTE
from flint.render.shader_dsl import (
    BufferRef,
    GpuBool,
    GpuF32,
    GpuU32,
    GpuVec3,
    ShaderDsl,
    abs_f,
    clamp_f,
    dot,
    exp2_f,
    floor_f,
    max_f,
    min_f,
    normalize,
    select_f,
    select_u,
    sqrt_f,
)
from flint.render.gpu_tile_sort import (
    TILE_SORT_BLOCK_SIZE,
    TILE_SORT_TILE_SIZE,
    pack_tile_depth_key,
    quantize_depth_u16,
    tile_binned_radix_sort_cpu,
)
from flint.render.aaa_visbuffer import (
    AAA_ORTHO_HEIGHT_WORD,
    AAA_PUSH_WORDS,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_VSM_TABLE,
    BIND_AAA_VSM_TEX,
    emit_camera_ray,
)
from flint.render.aaa_visbuffer_shade import AAA_FLAG_VSM
from flint.render.aaa_vsm import emit_vsm_pcss_shadow
from flint.render.aaa_ibl import emit_eval_sh9_irradiance
from flint.render.aaa_sky_atmosphere import (
    AAA_GLOBALS_CLOUD_SHADOW_META_WORD,
    emit_oct_encode_normal_spv,
    emit_sample_cloud_shadow_spv,
    oct_encode_normal_cpu,
)

# ---------------------------------------------------------------------------
# Constants & Layout (`BIND_AAA_GLOBALS[3016..3023]`, `BIND_AAA_HISTORY`)
# ---------------------------------------------------------------------------

comptime SURFEL_GPU_WORDS: Int = 16  # 64 bytes per SurfelGpu
comptime SURFEL_RADIX_BLOCK: Int = 64
comptime SURFEL_RADIX_BUCKETS: Int = 16
comptime SURFEL_DEFAULT_MAX_COUNT: Int = 4096
comptime SURFEL_META_WORDS: Int = 64  # [0]=vis_count, [1..16]=global_hist, [17..32]=global_prefix
comptime SURFEL_TILE_MAX_KEYS_MULT: Int = 4
comptime SURFEL_TILE_MAX_TILES: Int = 32768  # Covers up to 4K (240x135 = 32,400) 16x16 tiles

# Free reserved globals slot in `BIND_AAA_GLOBALS` ([3016..3783] is free)
comptime AAA_GLOBALS_2DGS_WORD: Int = 3016  # 8 words: [0]=enabled, [1]=count, [2]=surfel_off, [3..7]=sort/meta offs

comptime _FLGS_MAGIC: UInt32 = 0x53474C46  # "FLGS"
comptime _FLGS_VERSION: UInt32 = 1


# ---------------------------------------------------------------------------
# 64-Byte Aligned Relightable 2D Gaussian Surfel Representation
# ---------------------------------------------------------------------------

@fieldwise_init
struct SurfelGpu(Copyable, ImplicitlyCopyable, Movable):
    """64-byte aligned relightable 2D Gaussian surfel (`16 x Float32`)."""

    var pos: Vec3
    var opacity: Float32
    var rot: Quat
    var scale_u: Float32
    var scale_v: Float32
    var roughness: Float32
    var metallic: Float32
    var albedo: Vec3
    var emission: Float32

    def __init__(out self):
        self.pos = Vec3(0.0, 0.0, 0.0)
        self.opacity = Float32(0.95)
        self.rot = Quat()
        self.scale_u = Float32(0.15)
        self.scale_v = Float32(0.15)
        self.roughness = Float32(0.45)
        self.metallic = Float32(0.0)
        self.albedo = Vec3(0.75, 0.72, 0.68)
        self.emission = Float32(0.0)

    def tangent_frame(self) -> Tuple[Vec3, Vec3, Vec3]:
        """Extract orthonormal `(tangent_u, tangent_v, normal)` from unit quaternion `rot`."""
        var q = self.rot.normalized()
        var xx = q.x * q.x
        var yy = q.y * q.y
        var zz = q.z * q.z
        var xy = q.x * q.y
        var xz = q.x * q.z
        var yz = q.y * q.z
        var wx = q.w * q.x
        var wy = q.w * q.y
        var wz = q.w * q.z
        var tu = Vec3(Float32(1.0) - Float32(2.0) * (yy + zz), Float32(2.0) * (xy + wz), Float32(2.0) * (xz - wy))
        var tv = Vec3(Float32(2.0) * (xy - wz), Float32(1.0) - Float32(2.0) * (xx + zz), Float32(2.0) * (yz + wx))
        var n = Vec3(Float32(2.0) * (xz + wy), Float32(2.0) * (yz - wx), Float32(1.0) - Float32(2.0) * (xx + yy))
        return (tu.normalized(), tv.normalized(), n.normalized())

    def pack_into(self, mut dst: List[Float32]):
        """Append 16 Float32 words matching GPU SSBO layout."""
        var q = self.rot.normalized()
        dst.append(self.pos.x)
        dst.append(self.pos.y)
        dst.append(self.pos.z)
        dst.append(max(Float32(0.0), min(Float32(1.0), self.opacity)))
        dst.append(q.x)
        dst.append(q.y)
        dst.append(q.z)
        dst.append(q.w)
        dst.append(max(Float32(1.0e-4), self.scale_u))
        dst.append(max(Float32(1.0e-4), self.scale_v))
        dst.append(max(Float32(0.04), min(Float32(1.0), self.roughness)))
        dst.append(max(Float32(0.0), min(Float32(1.0), self.metallic)))
        dst.append(max(Float32(0.0), min(Float32(1.0), self.albedo.x)))
        dst.append(max(Float32(0.0), min(Float32(1.0), self.albedo.y)))
        dst.append(max(Float32(0.0), min(Float32(1.0), self.albedo.z)))
        dst.append(max(Float32(0.0), self.emission))

    @staticmethod
    def unpack_from(src: List[Float32], word_offset: Int) -> SurfelGpu:
        var s = SurfelGpu()
        if word_offset + SURFEL_GPU_WORDS > len(src):
            return s
        s.pos = Vec3(src[word_offset + 0], src[word_offset + 1], src[word_offset + 2])
        s.opacity = src[word_offset + 3]
        s.rot = Quat(src[word_offset + 4], src[word_offset + 5], src[word_offset + 6], src[word_offset + 7]).normalized()
        s.scale_u = max(Float32(1.0e-4), src[word_offset + 8])
        s.scale_v = max(Float32(1.0e-4), src[word_offset + 9])
        s.roughness = max(Float32(0.04), min(Float32(1.0), src[word_offset + 10]))
        s.metallic = max(Float32(0.0), min(Float32(1.0), src[word_offset + 11]))
        s.albedo = Vec3(src[word_offset + 12], src[word_offset + 13], src[word_offset + 14])
        s.emission = src[word_offset + 15]
        return s


def surfel_2dgs_num_radix_blocks(max_surfels: Int) -> Int:
    return max(1, (max(1, max_surfels) + SURFEL_RADIX_BLOCK - 1) // SURFEL_RADIX_BLOCK)


def surfel_2dgs_history_words(max_surfels: Int, max_tiles: Int = SURFEL_TILE_MAX_TILES) -> Int:
    """Total `UInt32`/`Float32` words needed in `BIND_AAA_HISTORY` for 2DGS buffers + tile-binned radix sort scratch."""
    var cap = max(64, max_surfels)
    var key_cap = cap * SURFEL_TILE_MAX_KEYS_MULT
    var n_blk = surfel_2dgs_num_radix_blocks(key_cap)
    # surfels (cap*16) + keys_a/vals_a/keys_b/vals_b (key_cap*4) + meta (64) + block_hist/off (n_blk*32) + tile_ranges (max_tiles*2)
    return cap * SURFEL_GPU_WORDS + key_cap * 4 + SURFEL_META_WORDS + n_blk * SURFEL_RADIX_BUCKETS * 2 + max(1, max_tiles) * 2


def pack_surfels_flat(surfels: List[SurfelGpu]) -> List[Float32]:
    var out = List[Float32](capacity=len(surfels) * SURFEL_GPU_WORDS)
    for i in range(len(surfels)):
        surfels[i].pack_into(out)
    return out^


# ---------------------------------------------------------------------------
# Pure-Mojo `.flgs` Binary Pack/Unpack & ASCII `.ply` Loader
# ---------------------------------------------------------------------------

def _append_u32_le(mut dst: List[UInt8], v: UInt32):
    dst.append(UInt8(v & UInt32(0xFF)))
    dst.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    dst.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    dst.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


def _read_u32_le(src: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(src[off])
        | (UInt32(src[off + 1]) << UInt32(8))
        | (UInt32(src[off + 2]) << UInt32(16))
        | (UInt32(src[off + 3]) << UInt32(24))
    )


def pack_flgs(surfels: List[SurfelGpu]) -> List[UInt8]:
    """Serialize relightable 2DGS surfels to compact `.flgs` binary bytes."""
    var n = len(surfels)
    var out = List[UInt8](capacity=12 + n * SURFEL_GPU_WORDS * 4)
    _append_u32_le(out, _FLGS_MAGIC)
    _append_u32_le(out, _FLGS_VERSION)
    _append_u32_le(out, UInt32(n))
    var flat = pack_surfels_flat(surfels)
    for i in range(len(flat)):
        _append_u32_le(out, bitcast[DType.uint32](flat[i]))
    return out^


def unpack_flgs(data: List[UInt8]) -> List[SurfelGpu]:
    """Deserialize `.flgs` binary bytes into `List[SurfelGpu]`."""
    var out = List[SurfelGpu]()
    if len(data) < 12:
        return out^
    if _read_u32_le(data, 0) != _FLGS_MAGIC:
        return out^
    var ver = _read_u32_le(data, 4)
    if ver != _FLGS_VERSION:
        return out^
    var n = Int(_read_u32_le(data, 8))
    if 12 + n * SURFEL_GPU_WORDS * 4 > len(data):
        return out^
    var flat = List[Float32](capacity=n * SURFEL_GPU_WORDS)
    var pos = 12
    for _ in range(n * SURFEL_GPU_WORDS):
        flat.append(bitcast[DType.float32](_read_u32_le(data, pos)))
        pos += 4
    for i in range(n):
        out.append(SurfelGpu.unpack_from(flat, i * SURFEL_GPU_WORDS))
    return out^


def _quat_from_normal(n_in: Vec3) -> Quat:
    """Construct unit quaternion whose local `+Z` axis aligns with `n_in`."""
    var n = n_in.normalized()
    var z = Vec3(0.0, 0.0, 1.0)
    var d = z.dot(n)
    if d > Float32(0.9999):
        return Quat(0.0, 0.0, 0.0, 1.0)
    if d < Float32(-0.9999):
        return Quat(0.0, 1.0, 0.0, 0.0)
    var c = z.cross(n)
    var q = Quat(c.x, c.y, c.z, Float32(1.0) + d)
    return q.normalized()


def make_surfel_sphere(
    center: Vec3,
    radius: Float32,
    albedo: Vec3,
    roughness: Float32 = 0.35,
    metallic: Float32 = 0.05,
    rings: Int = 10,
    segments: Int = 16,
    emission: Float32 = 0.0,
) -> List[SurfelGpu]:
    """Generate a watertight relightable 2DGS surfel sphere for live testing & scenes."""
    var out = List[SurfelGpu]()
    var pi: Float32 = 3.14159265
    var two_pi: Float32 = 6.28318530
    var nr = max(3, rings)
    var ns = max(6, segments)
    var arc_r = radius * pi / Float32(nr)
    for ri in range(nr):
        var theta = (Float32(ri) + Float32(0.5)) * pi / Float32(nr)
        var st = sin(theta)
        var ct = cos(theta)
        var ring_circ = max(Float32(0.15), st) * two_pi * radius / Float32(ns)
        for si in range(ns):
            var phi = Float32(si) * two_pi / Float32(ns)
            var n = Vec3(st * cos(phi), ct, st * sin(phi)).normalized()
            var p = Vec3(center.x + n.x * radius, center.y + n.y * radius, center.z + n.z * radius)
            var sf = SurfelGpu(
                p,
                Float32(0.96),
                _quat_from_normal(n),
                max(Float32(0.05), ring_circ * Float32(0.85)),
                max(Float32(0.05), arc_r * Float32(0.85)),
                roughness,
                metallic,
                albedo,
                emission,
            )
            out.append(sf)
    return out^


def parse_ply_2dgs(ply_ascii: String) -> List[SurfelGpu]:
    """Parse simple ASCII `.ply` surfel records (`x y z nx ny nz r g b [su sv op rough met]`)."""
    var out = List[SurfelGpu]()
    var lines = ply_ascii.split("\n")
    var in_data = False
    for li in range(len(lines)):
        var raw = String(lines[li]).strip()
        if raw.byte_length() == 0:
            continue
        if not in_data:
            if raw == "end_header":
                in_data = True
            continue
        var cols = raw.split(" ")
        var vals = List[Float32]()
        for ci in range(len(cols)):
            var tok = String(cols[ci]).strip()
            if tok.byte_length() == 0:
                continue
            try:
                vals.append(Float32(Float64(tok)))
            except:
                pass
        if len(vals) >= 9:
            var pos = Vec3(vals[0], vals[1], vals[2])
            var nrm = Vec3(vals[3], vals[4], vals[5]).normalized()
            var r = vals[6] / Float32(255.0) if vals[6] > Float32(1.0) else vals[6]
            var g = vals[7] / Float32(255.0) if vals[7] > Float32(1.0) else vals[7]
            var b = vals[8] / Float32(255.0) if vals[8] > Float32(1.0) else vals[8]
            var su = vals[9] if len(vals) > 9 else Float32(0.12)
            var sv = vals[10] if len(vals) > 10 else su
            var op = vals[11] if len(vals) > 11 else Float32(0.95)
            var rough = vals[12] if len(vals) > 12 else Float32(0.45)
            var met = vals[13] if len(vals) > 13 else Float32(0.0)
            out.append(SurfelGpu(pos, op, _quat_from_normal(nrm), su, sv, rough, met, Vec3(r, g, b), Float32(0.0)))
    return out^


# ---------------------------------------------------------------------------
# Pure-Mojo SPIR-V Compute Shaders (Subgroup Radix Sort + VisBuffer Raster)
# ---------------------------------------------------------------------------

def _emit_quat_basis(
    mut dsl: ShaderDsl,
    qx: GpuF32,
    qy: GpuF32,
    qz: GpuF32,
    qw: GpuF32,
) -> Tuple[GpuVec3, GpuVec3, GpuVec3]:
    """Emit orthonormal `(tangent_u, tangent_v, normal)` from unit quaternion `(qx, qy, qz, qw)`."""
    var xx = qx * qx
    var yy = qy * qy
    var zz = qz * qz
    var xy = qx * qy
    var xz = qx * qz
    var yz = qy * qz
    var wx = qw * qx
    var wy = qw * qy
    var wz = qw * qz
    var one = dsl.f32(1.0)
    var two = dsl.f32(2.0)
    var tu = normalize(GpuVec3(one - two * (yy + zz), two * (xy + wz), two * (xz - wy)))
    var tv = normalize(GpuVec3(two * (xy - wz), one - two * (xx + zz), two * (yz + wx)))
    var n = normalize(GpuVec3(two * (xz + wy), two * (yz - wx), one - two * (xx + yy)))
    return (tu, tv, n)


def surfel_2dgs_project_shader() -> List[UInt32]:
    """GPU Compute Shader (`group=64x1`, subgroups): frustum-cull 2DGS surfels and emit
    sortable 32-bit front-to-back `(tile_id << 16 | depth16, surfel_idx)` pairs into `BIND_AAA_HISTORY`
    when `Push[5] > 0` (`gpu_tile_sort` mode), or global 16-bit depth keys when `Push[5] == 0`.

    Push[0]=surfel_count, Push[1]=surfel_off, Push[2]=keys_a_off, Push[3]=vals_a_off, Push[4]=meta_off,
    Push[5]=render_w (0=legacy global sort), Push[6]=render_h, Push[7]=tiles_x, Push[8]=max_keys.
    """
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=SURFEL_RADIX_BLOCK,
        group_height=1,
        push_words=AAA_PUSH_WORDS,
        enable_subgroups=True,
    )
    var b_globals = dsl.buffer(BIND_AAA_GLOBALS)
    var b_hist = dsl.buffer(BIND_AAA_HISTORY)

    var surfel_count = dsl.push_u32(0)
    var surfel_off = dsl.push_u32(1)
    var keys_a_off = dsl.push_u32(2)
    var vals_a_off = dsl.push_u32(3)
    var meta_off = dsl.push_u32(4)
    var render_w = dsl.push_u32(5)
    var render_h = dsl.push_u32(6)
    var tiles_x = dsl.push_u32(7)
    var max_keys = dsl.push_u32(8)

    var gid = dsl.global_id_x()
    dsl.return_if(gid.ge(surfel_count))

    var sbase = surfel_off + gid * UInt32(SURFEL_GPU_WORDS)
    var spos = GpuVec3(
        b_hist.load_f32(sbase + UInt32(0)),
        b_hist.load_f32(sbase + UInt32(1)),
        b_hist.load_f32(sbase + UInt32(2)),
    )
    var op = b_hist.load_f32(sbase + UInt32(3))
    var su = max_f(b_hist.load_f32(sbase + UInt32(8)), Float32(1.0e-4))
    var sv = max_f(b_hist.load_f32(sbase + UInt32(9)), Float32(1.0e-4))
    # Conservative 2.5-sigma world bounding sphere (`r2 < 6.25` => `r < 2.5`)
    var r_bound = max_f(su, sv) * dsl.f32(2.51) + dsl.f32(1.0e-3)

    # Camera-space radius-aware frustum culling (perspective + orthographic)
    var is_ortho = b_globals.load_f32(dsl.u32(UInt32(AAA_ORTHO_HEIGHT_WORD))).gt(Float32(0.0))
    var cam_eye = GpuVec3(
        b_globals.load_f32(dsl.u32(32)),
        b_globals.load_f32(dsl.u32(33)),
        b_globals.load_f32(dsl.u32(34)),
    )
    var cam_fwd = GpuVec3(
        b_globals.load_f32(dsl.u32(36)),
        b_globals.load_f32(dsl.u32(37)),
        b_globals.load_f32(dsl.u32(38)),
    )
    var tan_hx = max_f(abs_f(b_globals.load_f32(dsl.u32(39))), Float32(1.0e-4))
    var cam_right = GpuVec3(
        b_globals.load_f32(dsl.u32(40)),
        b_globals.load_f32(dsl.u32(41)),
        b_globals.load_f32(dsl.u32(42)),
    )
    var tan_hy = max_f(abs_f(b_globals.load_f32(dsl.u32(43))), Float32(1.0e-4))
    var cam_up = GpuVec3(
        b_globals.load_f32(dsl.u32(44)),
        b_globals.load_f32(dsl.u32(45)),
        b_globals.load_f32(dsl.u32(46)),
    )
    var rel_cam = spos - cam_eye
    var z_lin = dot(rel_cam, cam_fwd)
    var x_cam = dot(rel_cam, cam_right)
    var y_cam = dot(rel_cam, cam_up)
    var z_scale = select_f(is_ortho, dsl.f32(1.0), max_f(z_lin, Float32(0.05)))
    var sec_x = select_f(is_ortho, dsl.f32(1.0), sqrt_f(dsl.f32(1.0) + tan_hx * tan_hx))
    var sec_y = select_f(is_ortho, dsl.f32(1.0), sqrt_f(dsl.f32(1.0) + tan_hy * tan_hy))

    var visible = (
        op.gt(Float32(0.01))
        & (z_lin + r_bound).gt(Float32(0.05))
        & abs_f(x_cam).le(z_scale * tan_hx + r_bound * sec_x)
        & abs_f(y_cam).le(z_scale * tan_hy + r_bound * sec_y)
    )

    dsl.if_then(visible)
    # Map depth `[0.05 .. 1024.0]` m -> sortable 16-bit depth key in `[0 .. 65535]` (front-to-back!)
    var z_scaled = clamp_f(z_lin * dsl.f32(64.0), Float32(0.0), Float32(65535.0))
    var d16_u = GpuU32(dsl.mod_addr, dsl.raw_module()[].uint_from_float(z_scaled.id)) & UInt32(0xFFFF)

    dsl.if_then(render_w.ne(UInt32(0)) & render_h.ne(UInt32(0)) & tiles_x.ne(UInt32(0)))
    # `gpu_tile_sort` 16x16 screen-tile expansion: emit `(tile_id << 16 | depth16, surfel_idx)` per covered tile
    var wf = render_w.to_f32()
    var hf = render_h.to_f32()
    var inv_zx = dsl.f32(1.0) / max_f(z_scale * tan_hx, Float32(1.0e-4))
    var inv_zy = dsl.f32(1.0) / max_f(z_scale * tan_hy, Float32(1.0e-4))
    var ndc_cx = x_cam * inv_zx
    var ndc_cy = y_cam * inv_zy
    var rad_nx = r_bound * sec_x * inv_zx
    var rad_ny = r_bound * sec_y * inv_zy
    var px0_f = clamp_f((ndc_cx - rad_nx + dsl.f32(1.0)) * dsl.f32(0.5) * wf, dsl.f32(0.0), wf - dsl.f32(1.0))
    var px1_f = clamp_f((ndc_cx + rad_nx + dsl.f32(1.0)) * dsl.f32(0.5) * wf, dsl.f32(0.0), wf - dsl.f32(1.0))
    var py0_f = clamp_f((dsl.f32(1.0) - (ndc_cy + rad_ny)) * dsl.f32(0.5) * hf, dsl.f32(0.0), hf - dsl.f32(1.0))
    var py1_f = clamp_f((dsl.f32(1.0) - (ndc_cy - rad_ny)) * dsl.f32(0.5) * hf, dsl.f32(0.0), hf - dsl.f32(1.0))
    var mod = dsl.raw_module()
    var min_tx = GpuU32(dsl.mod_addr, mod[].uint_from_float(floor_f(px0_f).id)) >> UInt32(4)
    var max_tx = GpuU32(dsl.mod_addr, mod[].uint_from_float(floor_f(px1_f).id)) >> UInt32(4)
    var min_ty = GpuU32(dsl.mod_addr, mod[].uint_from_float(floor_f(py0_f).id)) >> UInt32(4)
    var max_ty = GpuU32(dsl.mod_addr, mod[].uint_from_float(floor_f(py1_f).id)) >> UInt32(4)

    var ty_v = dsl.var_u32(min_ty)
    dsl.begin_loop()
    var ty_c = ty_v.get()
    dsl.break_if(max_ty.lt(ty_c))
    var tx_v = dsl.var_u32(min_tx)
    dsl.begin_loop()
    var tx_c = tx_v.get()
    dsl.break_if(max_tx.lt(tx_c))
    var t_slot = b_hist.atomic_add(meta_off, dsl.u32(1))
    dsl.if_then(t_slot.lt(max_keys))
    var tid = ty_c * tiles_x + tx_c
    var tkey = ((tid & UInt32(0xFFFF)) << UInt32(16)) | d16_u
    b_hist.store_u32(keys_a_off + t_slot, tkey)
    b_hist.store_u32(vals_a_off + t_slot, gid)
    dsl.end_if()
    tx_v.set(tx_c + UInt32(1))
    dsl.end_loop()
    ty_v.set(ty_c + UInt32(1))
    dsl.end_loop()
    dsl.else_branch()
    var slot = b_hist.atomic_add(meta_off, dsl.u32(1))
    b_hist.store_u32(keys_a_off + slot, d16_u)
    b_hist.store_u32(vals_a_off + slot, gid)
    dsl.end_if()
    dsl.end_if()

    return dsl.finish()


def surfel_2dgs_tile_ranges_shader() -> List[UInt32]:
    """`gpu_tile_sort`-compatible 16x16 per-tile `[start, end)` range extractor in `BIND_AAA_HISTORY`.
    Push[0]=keys_off, Push[1]=meta_off, Push[2]=num_tiles, Push[3]=ranges_off, Push[4]=max_keys."""
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=TILE_SORT_BLOCK_SIZE, group_height=1, push_words=AAA_PUSH_WORDS)
    var b_hist = dsl.buffer(BIND_AAA_HISTORY)
    var keys_off = dsl.push_u32(0)
    var meta_off = dsl.push_u32(1)
    var num_tiles = dsl.push_u32(2)
    var ranges_off = dsl.push_u32(3)
    var max_keys = dsl.push_u32(4)

    var gid = dsl.global_id_x()
    var raw_n = b_hist.load_u32(meta_off)
    var n = select_u(raw_n.lt(max_keys), raw_n, max_keys)
    dsl.return_if(gid.ge(n))

    var cur_tile = b_hist.load_u32(keys_off + gid) >> UInt32(16)
    dsl.return_if(cur_tile.ge(num_tiles))

    dsl.if_then(gid.eq(UInt32(0)))
    b_hist.store_u32(ranges_off + cur_tile * UInt32(2), dsl.u32(0))
    dsl.else_branch()
    var prev_tile = b_hist.load_u32(keys_off + (gid - UInt32(1))) >> UInt32(16)
    dsl.if_then(prev_tile.ne(cur_tile))
    b_hist.store_u32(ranges_off + cur_tile * UInt32(2), gid)
    dsl.if_then(prev_tile.lt(num_tiles))
    b_hist.store_u32(ranges_off + prev_tile * UInt32(2) + UInt32(1), gid)
    dsl.end_if()
    dsl.end_if()
    dsl.end_if()

    dsl.if_then((gid + UInt32(1)).eq(n))
    b_hist.store_u32(ranges_off + cur_tile * UInt32(2) + UInt32(1), n)
    dsl.end_if()
    return dsl.finish()


def surfel_2dgs_radix_hist_shader() -> List[UInt32]:
    """GPU Compute Shader (`group=64x1`, hardware subgroups): Pass 1 of stable 2-level 4-bit radix sort.

    Uses `subgroup_add_u32` + `subgroup_elect` to accumulate per-workgroup 16-bucket digit counts
    into `block_hist[wg_id * 16 + digit]` in `BIND_AAA_HISTORY`.
    Push[0]=keys_in_off, Push[1]=meta_off, Push[2]=block_hist_off, Push[3]=bit_shift (0,4,8,12).
    """
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=SURFEL_RADIX_BLOCK,
        group_height=1,
        push_words=AAA_PUSH_WORDS,
        enable_subgroups=True,
    )
    var b_hist = dsl.buffer(BIND_AAA_HISTORY)
    var keys_in_off = dsl.push_u32(0)
    var meta_off = dsl.push_u32(1)
    var block_hist_off = dsl.push_u32(2)
    var bit_shift = dsl.push_u32(3)
    var max_keys_h = dsl.push_u32(4)

    var m = dsl.raw_module()
    var gid = dsl.global_id_x()
    var lid = GpuU32(dsl.mod_addr, m[].local_axis(0))
    var wgid = GpuU32(dsl.mod_addr, m[].workgroup_axis(0))

    var sh_hist = dsl.shared_array_u32[SURFEL_RADIX_BUCKETS]()
    dsl.if_then(lid.lt(UInt32(SURFEL_RADIX_BUCKETS)))
    sh_hist.store(lid, dsl.u32(0))
    dsl.end_if()
    dsl.workgroup_barrier()

    var raw_vis_n = b_hist.load_u32(meta_off)
    var vis_n = select_u(max_keys_h.ne(UInt32(0)) & max_keys_h.lt(raw_vis_n), max_keys_h, raw_vis_n)
    var active = gid.lt(vis_n)
    var key = select_u(active, b_hist.load_u32(keys_in_off + select_u(active, gid, dsl.u32(0))), dsl.u32(0))
    var digit = (key >> bit_shift) & UInt32(0xF)

    # Hardware subgroup reduction per radix bucket (0..15): 1 shared atomic per subgroup per bucket!
    var elected = dsl.subgroup_elect()
    for b_idx in range(SURFEL_RADIX_BUCKETS):
        var match_b = active & digit.eq(UInt32(b_idx))
        var sub_cnt = dsl.subgroup_add_u32(select_u(match_b, dsl.u32(1), dsl.u32(0)))
        dsl.if_then(elected & sub_cnt.ne(UInt32(0)))
        _ = sh_hist.atomic_add(dsl.u32(UInt32(b_idx)), sub_cnt)
        dsl.end_if()

    dsl.workgroup_barrier()
    dsl.if_then(lid.lt(UInt32(SURFEL_RADIX_BUCKETS)))
    var dst_idx = block_hist_off + wgid * UInt32(SURFEL_RADIX_BUCKETS) + lid
    b_hist.store_u32(dst_idx, sh_hist.load(lid))
    dsl.end_if()

    return dsl.finish()


def surfel_2dgs_radix_scan_shader() -> List[UInt32]:
    """GPU Compute Shader (`group=16x1`, 1 thread per radix digit): Pass 2 of stable 4-bit radix sort.

    Computes bucket-major exclusive prefix sums across all workgroups into `block_off[wg * 16 + digit]`.
    Push[0]=meta_off, Push[1]=block_hist_off, Push[2]=block_off_base, Push[3]=max_blocks.
    """
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=SURFEL_RADIX_BUCKETS,
        group_height=1,
        push_words=AAA_PUSH_WORDS,
        enable_subgroups=True,
    )
    var b_hist = dsl.buffer(BIND_AAA_HISTORY)
    var meta_off = dsl.push_u32(0)
    var block_hist_off = dsl.push_u32(1)
    var block_off_base = dsl.push_u32(2)
    var max_blocks = dsl.push_u32(3)

    var m = dsl.raw_module()
    var d = GpuU32(dsl.mod_addr, m[].local_axis(0))
    dsl.return_if(d.ge(UInt32(SURFEL_RADIX_BUCKETS)))

    var vis_n = b_hist.load_u32(meta_off)
    var raw_blocks = (vis_n + UInt32(SURFEL_RADIX_BLOCK - 1)) // UInt32(SURFEL_RADIX_BLOCK)
    var n_blocks = select_u(raw_blocks.lt(max_blocks), raw_blocks, max_blocks)

    var sh_totals = dsl.shared_array_u32[SURFEL_RADIX_BUCKETS]()
    var sh_prefix = dsl.shared_array_u32[SURFEL_RADIX_BUCKETS]()

    # Step 1: Each digit thread sums its bucket across workgroups and stores per-block local prefix
    var running = dsl.var_u32(dsl.u32(0))
    var wg = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var wcur = wg.get()
    dsl.break_if(wcur.ge(n_blocks))
    var idx = wcur * UInt32(SURFEL_RADIX_BUCKETS) + d
    var cnt = b_hist.load_u32(block_hist_off + idx)
    var rcur = running.get()
    b_hist.store_u32(block_off_base + idx, rcur)
    running.set(rcur + cnt)
    wg.set(wcur + UInt32(1))
    dsl.end_loop()

    sh_totals.store(d, running.get())
    dsl.workgroup_barrier()

    # Step 2: Exclusive prefix sum across the 16 digit totals
    var base_acc = dsl.var_u32(dsl.u32(0))
    var j = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var jcur = j.get()
    dsl.break_if(jcur.ge(d))
    base_acc.set(base_acc.get() + sh_totals.load(jcur))
    j.set(jcur + UInt32(1))
    dsl.end_loop()
    sh_prefix.store(d, base_acc.get())
    dsl.workgroup_barrier()

    # Step 3: Add global digit base offset into every workgroup's bucket offset
    var dig_base = sh_prefix.load(d)
    var wg2 = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var wcur2 = wg2.get()
    dsl.break_if(wcur2.ge(n_blocks))
    var idx2 = wcur2 * UInt32(SURFEL_RADIX_BUCKETS) + d
    var loc_off = b_hist.load_u32(block_off_base + idx2)
    b_hist.store_u32(block_off_base + idx2, dig_base + loc_off)
    wg2.set(wcur2 + UInt32(1))
    dsl.end_loop()

    return dsl.finish()


def surfel_2dgs_radix_scatter_shader() -> List[UInt32]:
    """GPU Compute Shader (`group=64x1`): Pass 3 of stable 2-level 4-bit radix sort.

    Computes exact deterministic local rank in shared memory `sh_digits[64]` and scatters
    `(key, val)` to `block_off[wg * 16 + digit] + local_rank` with zero global atomics.
    Push[0]=keys_in, Push[1]=vals_in, Push[2]=keys_out, Push[3]=vals_out,
    Push[4]=meta_off, Push[5]=block_off_base, Push[6]=bit_shift.
    """
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=SURFEL_RADIX_BLOCK,
        group_height=1,
        push_words=AAA_PUSH_WORDS,
        enable_subgroups=True,
    )
    var b_hist = dsl.buffer(BIND_AAA_HISTORY)
    var keys_in = dsl.push_u32(0)
    var vals_in = dsl.push_u32(1)
    var keys_out = dsl.push_u32(2)
    var vals_out = dsl.push_u32(3)
    var meta_off = dsl.push_u32(4)
    var block_off_base = dsl.push_u32(5)
    var bit_shift = dsl.push_u32(6)
    var max_keys_s = dsl.push_u32(7)

    var m = dsl.raw_module()
    var gid = dsl.global_id_x()
    var lid = GpuU32(dsl.mod_addr, m[].local_axis(0))
    var wgid = GpuU32(dsl.mod_addr, m[].workgroup_axis(0))

    var sh_digits = dsl.shared_array_u32[SURFEL_RADIX_BLOCK]()
    var raw_vis_n = b_hist.load_u32(meta_off)
    var vis_n = select_u(max_keys_s.ne(UInt32(0)) & max_keys_s.lt(raw_vis_n), max_keys_s, raw_vis_n)
    var active = gid.lt(vis_n)
    var safe_gid = select_u(active, gid, dsl.u32(0))
    var key = select_u(active, b_hist.load_u32(keys_in + safe_gid), dsl.u32(0))
    var val = select_u(active, b_hist.load_u32(vals_in + safe_gid), dsl.u32(0))
    var digit = select_u(active, (key >> bit_shift) & UInt32(0xF), dsl.u32(255))

    sh_digits.store(lid, digit)
    dsl.workgroup_barrier()

    dsl.if_then(active)
    var rank = dsl.var_u32(dsl.u32(0))
    var k = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var kcur = k.get()
    dsl.break_if(kcur.ge(lid))
    var eq_d = sh_digits.load(kcur).eq(digit)
    rank.set(rank.get() + select_u(eq_d, dsl.u32(1), dsl.u32(0)))
    k.set(kcur + UInt32(1))
    dsl.end_loop()

    var dst = b_hist.load_u32(block_off_base + wgid * UInt32(SURFEL_RADIX_BUCKETS) + digit) + rank.get()
    b_hist.store_u32(keys_out + dst, key)
    b_hist.store_u32(vals_out + dst, val)
    dsl.end_if()

    return dsl.finish()


def surfel_2dgs_raster_shader() -> List[UInt32]:
    """GPU Compute Shader (`group=8x8`): Relightable 2DGS elliptical surfel rasterizer
    depth-interleaved with VisBuffer depth (`b_hdr[+3]`), writing relit PBR radiance
    (GGX + Lambert + 16K VSM + CloudShadowMap + SH9), linear depth, and signed octahedral
    normals (`b_hdr[+6..7]`) into `BIND_AAA_HDR_OUT`.

    Push[0]=render_w, Push[1]=render_h, Push[2]=surfel_off, Push[3]=vals_sorted_off, Push[4]=meta_off.
    """
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
    )
    var b_globals = dsl.buffer(BIND_AAA_GLOBALS)
    var b_hdr = dsl.buffer(BIND_AAA_HDR_OUT)
    var b_hist = dsl.buffer(BIND_AAA_HISTORY)
    var b_vsm_table = dsl.buffer(BIND_AAA_VSM_TABLE)
    var vsm_tex = dsl.sampled_tex2d(BIND_AAA_VSM_TEX)

    var w = dsl.push_u32(0)
    var h = dsl.push_u32(1)
    var surfel_off = dsl.push_u32(2)
    var vals_off = dsl.push_u32(3)
    var meta_off = dsl.push_u32(4)
    var tiles_x = dsl.push_u32(5)
    var ranges_off = dsl.push_u32(6)

    var gx = dsl.global_id_x()
    var gy = dsl.global_id_y()
    dsl.return_if(gx.ge(w) | gy.ge(h))

    var vis_n = b_hist.load_u32(meta_off)
    dsl.return_if(vis_n.eq(UInt32(0)))

    var r_start_v = dsl.var_u32(dsl.u32(0))
    var r_end_v = dsl.var_u32(vis_n)
    dsl.if_then(tiles_x.ne(UInt32(0)) & ranges_off.ne(UInt32(0)))
    var tid = (gy >> UInt32(4)) * tiles_x + (gx >> UInt32(4))
    r_start_v.set(b_hist.load_u32(ranges_off + tid * UInt32(2)))
    r_end_v.set(b_hist.load_u32(ranges_off + tid * UInt32(2) + UInt32(1)))
    dsl.end_if()
    var r_start = r_start_v.get()
    var r_end = r_end_v.get()
    dsl.return_if(r_start.ge(r_end))

    var pix = gy * w + gx
    var hdr_base = pix * UInt32(8)

    # Read existing opaque VisBuffer HDR & linear depth
    var bg_r = b_hdr.load_f32(hdr_base + UInt32(0))
    var bg_g = b_hdr.load_f32(hdr_base + UInt32(1))
    var bg_b = b_hdr.load_f32(hdr_base + UInt32(2))
    var z_scene = b_hdr.load_f32(hdr_base + UInt32(3))
    var has_scene_z = z_scene.gt(Float32(0.001)) & z_scene.lt(Float32(5000.0))

    # Construct world camera ray
    var m = dsl.raw_module()
    var w_f = w.to_f32()
    var h_f = h.to_f32()
    var ndc_x = ((gx.to_f32() + dsl.f32(0.5)) / w_f) * dsl.f32(2.0) - dsl.f32(1.0)
    var ndc_y = dsl.f32(1.0) - ((gy.to_f32() + dsl.f32(0.5)) / h_f) * dsl.f32(2.0)
    var cam_ray = emit_camera_ray(m[], b_globals.buf_id, ndc_x.id, ndc_y.id)
    var ro = GpuVec3(
        GpuF32(dsl.mod_addr, cam_ray.origin[0]),
        GpuF32(dsl.mod_addr, cam_ray.origin[1]),
        GpuF32(dsl.mod_addr, cam_ray.origin[2]),
    )
    var rd = GpuVec3(
        GpuF32(dsl.mod_addr, cam_ray.direction[0]),
        GpuF32(dsl.mod_addr, cam_ray.direction[1]),
        GpuF32(dsl.mod_addr, cam_ray.direction[2]),
    )

    # Preload camera basis & per-pixel screen-plane constants once for early AABB rejection
    var is_ortho = b_globals.load_f32(dsl.u32(UInt32(AAA_ORTHO_HEIGHT_WORD))).gt(Float32(0.0))
    var cam_eye = GpuVec3(
        b_globals.load_f32(dsl.u32(32)),
        b_globals.load_f32(dsl.u32(33)),
        b_globals.load_f32(dsl.u32(34)),
    )
    var cam_fwd = GpuVec3(
        b_globals.load_f32(dsl.u32(36)),
        b_globals.load_f32(dsl.u32(37)),
        b_globals.load_f32(dsl.u32(38)),
    )
    var tan_hx = b_globals.load_f32(dsl.u32(39))
    var cam_right = GpuVec3(
        b_globals.load_f32(dsl.u32(40)),
        b_globals.load_f32(dsl.u32(41)),
        b_globals.load_f32(dsl.u32(42)),
    )
    var tan_hy = b_globals.load_f32(dsl.u32(43))
    var cam_up = GpuVec3(
        b_globals.load_f32(dsl.u32(44)),
        b_globals.load_f32(dsl.u32(45)),
        b_globals.load_f32(dsl.u32(46)),
    )
    var ray_px = ndc_x * tan_hx
    var ray_py = ndc_y * tan_hy
    var sec_x = select_f(is_ortho, dsl.f32(1.0), sqrt_f(dsl.f32(1.0) + ray_px * ray_px))
    var sec_y = select_f(is_ortho, dsl.f32(1.0), sqrt_f(dsl.f32(1.0) + ray_py * ray_py))

    # Accumulators for front-to-back 2DGS G-buffer resolve
    var trans = dsl.var_f32_const(1.0)
    var acc_w = dsl.var_f32_const(0.0)
    var acc_ar = dsl.var_f32_const(0.0)
    var acc_ag = dsl.var_f32_const(0.0)
    var acc_ab = dsl.var_f32_const(0.0)
    var acc_rough = dsl.var_f32_const(0.0)
    var acc_metal = dsl.var_f32_const(0.0)
    var acc_emis = dsl.var_f32_const(0.0)
    var acc_nx = dsl.var_f32_const(0.0)
    var acc_ny = dsl.var_f32_const(0.0)
    var acc_nz = dsl.var_f32_const(0.0)
    var acc_z = dsl.var_f32_const(0.0)

    var idx = dsl.var_u32(r_start)
    dsl.begin_loop()
    var icur = idx.get()
    var t_cur = trans.get()
    dsl.break_if(icur.ge(r_end) | t_cur.lt(Float32(0.01)))

    var sid = b_hist.load_u32(vals_off + icur)
    var sbase = surfel_off + sid * UInt32(SURFEL_GPU_WORDS)
    var spos = GpuVec3(
        b_hist.load_f32(sbase + UInt32(0)),
        b_hist.load_f32(sbase + UInt32(1)),
        b_hist.load_f32(sbase + UInt32(2)),
    )
    var su = max_f(b_hist.load_f32(sbase + UInt32(8)), Float32(1.0e-4))
    var sv = max_f(b_hist.load_f32(sbase + UInt32(9)), Float32(1.0e-4))

    # Early screen-space AABB / frustum + depth rejection before loading quaternion
    # or evaluating tangent-frame / covariance math (`r2 < 6.25` => `r < 2.5`).
    var r_bound = max_f(su, sv) * dsl.f32(2.51) + dsl.f32(1.0e-3)
    var rel_cam = spos - cam_eye
    var cz = dot(rel_cam, cam_fwd)
    var cx_cam = dot(rel_cam, cam_right)
    var cy_cam = dot(rel_cam, cam_up)
    var z_scale = select_f(is_ortho, dsl.f32(1.0), cz)
    var in_screen_aabb = (
        (cz + r_bound).gt(Float32(0.0))
        & (~has_scene_z | (cz - r_bound).lt(z_scene))
        & abs_f(cx_cam - z_scale * ray_px).le(r_bound * sec_x)
        & abs_f(cy_cam - z_scale * ray_py).le(r_bound * sec_y)
    )

    dsl.if_then(in_screen_aabb)
    var sop = b_hist.load_f32(sbase + UInt32(3))
    var qx = b_hist.load_f32(sbase + UInt32(4))
    var qy = b_hist.load_f32(sbase + UInt32(5))
    var qz = b_hist.load_f32(sbase + UInt32(6))
    var qw = b_hist.load_f32(sbase + UInt32(7))

    var basis = _emit_quat_basis(dsl, qx, qy, qz, qw)
    var tu = basis[0]
    var tv = basis[1]
    var sn = basis[2]

    var denom = dot(rd, sn)
    var valid_plane = abs_f(denom).gt(Float32(1.0e-5))
    var safe_denom = select_f(valid_plane, denom, dsl.f32(1.0))
    var t_hit = dot(spos - ro, sn) / safe_denom

    # Interleave against opaque VisBuffer depth `z_scene`!
    var in_front = t_hit.gt(Float32(0.05)) & (~has_scene_z | t_hit.lt(z_scene))
    dsl.if_then(valid_plane & in_front)
    var hp = ro + rd * t_hit
    var dp = hp - spos
    var lu = dot(dp, tu) / su
    var lv = dot(dp, tv) / sv
    var r2 = lu * lu + lv * lv
    dsl.if_then(r2.lt(Float32(6.25)))
    # exp(-0.5 * r2) = exp2(-0.72134752 * r2)
    var gauss = exp2_f(r2 * dsl.f32(-0.72134752))
    var alpha = clamp_f(sop * gauss, Float32(0.0), Float32(0.99))
    dsl.if_then(alpha.gt(Float32(0.004)))
    var wt = t_cur * alpha
    var s_rough = b_hist.load_f32(sbase + UInt32(10))
    var s_metal = b_hist.load_f32(sbase + UInt32(11))
    var s_ar = b_hist.load_f32(sbase + UInt32(12))
    var s_ag = b_hist.load_f32(sbase + UInt32(13))
    var s_ab = b_hist.load_f32(sbase + UInt32(14))
    var s_em = b_hist.load_f32(sbase + UInt32(15))

    # Orient surfel normal toward camera ray (`dot(sn, -rd) >= 0`)
    var flip_n = denom.gt(Float32(0.0))
    var fnx = select_f(flip_n, -sn.x(), sn.x())
    var fny = select_f(flip_n, -sn.y(), sn.y())
    var fnz = select_f(flip_n, -sn.z(), sn.z())

    acc_w.set(acc_w.get() + wt)
    acc_ar.set(acc_ar.get() + s_ar * wt)
    acc_ag.set(acc_ag.get() + s_ag * wt)
    acc_ab.set(acc_ab.get() + s_ab * wt)
    acc_rough.set(acc_rough.get() + s_rough * wt)
    acc_metal.set(acc_metal.get() + s_metal * wt)
    acc_emis.set(acc_emis.get() + s_em * wt)
    acc_nx.set(acc_nx.get() + fnx * wt)
    acc_ny.set(acc_ny.get() + fny * wt)
    acc_nz.set(acc_nz.get() + fnz * wt)
    acc_z.set(acc_z.get() + t_hit * wt)
    trans.set(t_cur * (dsl.f32(1.0) - alpha))
    dsl.end_if()
    dsl.end_if()
    dsl.end_if()
    dsl.end_if()  # in_screen_aabb

    idx.set(icur + UInt32(1))
    dsl.end_loop()

    var cov = dsl.f32(1.0) - trans.get()
    dsl.if_then(cov.gt(Float32(0.005)))
    var inv_w = dsl.f32(1.0) / max_f(acc_w.get(), Float32(1.0e-5))
    var alb_r = acc_ar.get() * inv_w
    var alb_g = acc_ag.get() * inv_w
    var alb_b = acc_ab.get() * inv_w
    var rough = clamp_f(acc_rough.get() * inv_w, Float32(0.04), Float32(1.0))
    var metal = clamp_f(acc_metal.get() * inv_w, Float32(0.0), Float32(1.0))
    var emis = acc_emis.get() * inv_w
    var z_s = acc_z.get() * inv_w
    var wp = ro + rd * z_s

    var n_dir = normalize(GpuVec3(acc_nx.get(), acc_ny.get(), acc_nz.get()))
    var v_dir = GpuVec3(-rd.x(), -rd.y(), -rd.z())

    # Full AAA Relighting: Sun GGX+Lambert + VSM Shadow + CloudShadowMap + SH9 IBL!
    var sun_dir = normalize(
        GpuVec3(
            b_globals.load_f32(dsl.u32(48)),
            b_globals.load_f32(dsl.u32(49)),
            b_globals.load_f32(dsl.u32(50)),
        )
    )
    var sun_r = b_globals.load_f32(dsl.u32(52))
    var sun_g = b_globals.load_f32(dsl.u32(53))
    var sun_b = b_globals.load_f32(dsl.u32(54))
    var ibl_int = b_globals.load_f32(dsl.u32(55))
    var r_flags = b_globals.load_u32(dsl.u32(99))

    # 16K VSM Shadow reception when enabled
    var sun_vis_v = dsl.var_f32_const(1.0)
    dsl.if_then((r_flags & UInt32(AAA_FLAG_VSM)).ne(UInt32(0)))
    var sun_rad_uv = b_globals.load_f32(dsl.u32(51))
    var vsm_sh = emit_vsm_pcss_shadow(
        m[],
        b_globals.buf_id,
        b_vsm_table.buf_id,
        (vsm_tex.samp_type, vsm_tex.var_id),
        wp.x().id,
        wp.y().id,
        wp.z().id,
        n_dir.x().id,
        n_dir.y().id,
        n_dir.z().id,
        sun_rad_uv.id,
    )
    sun_vis_v.set(GpuF32(dsl.mod_addr, vsm_sh))
    dsl.end_if()

    # Coupled CloudShadowMap transmittance reception
    var cs_off = b_globals.load_u32(dsl.u32(UInt32(AAA_GLOBALS_CLOUD_SHADOW_META_WORD + 0)))
    var cs_dim = b_globals.load_u32(dsl.u32(UInt32(AAA_GLOBALS_CLOUD_SHADOW_META_WORD + 1)))
    var cloud_tr_id = emit_sample_cloud_shadow_spv(
        m[],
        b_globals.buf_id,
        b_hist.buf_id,
        cs_off.id,
        cs_dim.id,
        wp.x().id,
        wp.y().id,
        wp.z().id,
    )
    var sun_vis = sun_vis_v.get() * GpuF32(dsl.mod_addr, cloud_tr_id)

    # GGX specular + Lambert diffuse direct lighting
    var ndotl = max_f(dot(n_dir, sun_dir), Float32(0.0))
    var ndotv = max_f(dot(n_dir, v_dir), Float32(1.0e-4))
    var h_vec = normalize(sun_dir + v_dir)
    var ndoth = max_f(dot(n_dir, h_vec), Float32(0.0))
    var vdoth = max_f(dot(v_dir, h_vec), Float32(0.0))

    var a_r = rough * rough
    var a2 = max_f(a_r * a_r, Float32(1.0e-4))
    var d_den = ndoth * ndoth * (a2 - dsl.f32(1.0)) + dsl.f32(1.0)
    var d_ggx = a2 / max_f(dsl.f32(3.14159265) * d_den * d_den, Float32(1.0e-5))
    var k_g = (rough + dsl.f32(1.0)) * (rough + dsl.f32(1.0)) * dsl.f32(0.125)
    var g_v = ndotv / (ndotv * (dsl.f32(1.0) - k_g) + k_g)
    var g_l = ndotl / (ndotl * (dsl.f32(1.0) - k_g) + k_g)
    var g_vis = (g_v * g_l) / max_f(dsl.f32(4.0) * ndotv * max_f(ndotl, Float32(1.0e-4)), Float32(1.0e-4))

    var om_v = clamp_f(dsl.f32(1.0) - vdoth, Float32(0.0), Float32(1.0))
    var om2 = om_v * om_v
    var schlick = om2 * om2 * om_v
    var f0_r = dsl.f32(0.04) * (dsl.f32(1.0) - metal) + alb_r * metal
    var f0_g = dsl.f32(0.04) * (dsl.f32(1.0) - metal) + alb_g * metal
    var f0_b = dsl.f32(0.04) * (dsl.f32(1.0) - metal) + alb_b * metal
    var fr_r = f0_r + (dsl.f32(1.0) - f0_r) * schlick
    var fr_g = f0_g + (dsl.f32(1.0) - f0_g) * schlick
    var fr_b = f0_b + (dsl.f32(1.0) - f0_b) * schlick

    var kd_r = (dsl.f32(1.0) - fr_r) * (dsl.f32(1.0) - metal) * dsl.f32(0.318309886)
    var kd_g = (dsl.f32(1.0) - fr_g) * (dsl.f32(1.0) - metal) * dsl.f32(0.318309886)
    var kd_b = (dsl.f32(1.0) - fr_b) * (dsl.f32(1.0) - metal) * dsl.f32(0.318309886)
    var spec_scale = d_ggx * g_vis

    var dir_r = (kd_r * alb_r + fr_r * spec_scale) * sun_r * ndotl * sun_vis
    var dir_g = (kd_g * alb_g + fr_g * spec_scale) * sun_g * ndotl * sun_vis
    var dir_b = (kd_b * alb_b + fr_b * spec_scale) * sun_b * ndotl * sun_vis

    # SH9 Ambient Diffuse Irradiance (`BIND_AAA_GLOBALS[72..98]`)
    var sh9 = emit_eval_sh9_irradiance(m[], b_globals.buf_id, 72, n_dir.x().id, n_dir.y().id, n_dir.z().id)
    var amb_r = GpuF32(dsl.mod_addr, sh9[0]) * alb_r * (dsl.f32(1.0) - metal * dsl.f32(0.5)) * ibl_int * dsl.f32(0.318309886)
    var amb_g = GpuF32(dsl.mod_addr, sh9[1]) * alb_g * (dsl.f32(1.0) - metal * dsl.f32(0.5)) * ibl_int * dsl.f32(0.318309886)
    var amb_b = GpuF32(dsl.mod_addr, sh9[2]) * alb_b * (dsl.f32(1.0) - metal * dsl.f32(0.5)) * ibl_int * dsl.f32(0.318309886)

    var lit_r = dir_r + amb_r + alb_r * emis
    var lit_g = dir_g + amb_g + alb_g * emis
    var lit_b = dir_b + amb_b + alb_b * emis

    var out_r = lit_r * cov + bg_r * (dsl.f32(1.0) - cov)
    var out_g = lit_g * cov + bg_g * (dsl.f32(1.0) - cov)
    var out_b = lit_b * cov + bg_b * (dsl.f32(1.0) - cov)

    b_hdr.store_f32(hdr_base + UInt32(0), out_r)
    b_hdr.store_f32(hdr_base + UInt32(1), out_g)
    b_hdr.store_f32(hdr_base + UInt32(2), out_b)

    # Update VisBuffer depth & signed disk-inscribed octahedral normal so Froxels/SVGF/TSR/.flook see 2DGS!
    dsl.if_then(cov.ge(Float32(0.35)))
    var oct_n = emit_oct_encode_normal_spv(m[], n_dir.x().id, n_dir.y().id, n_dir.z().id)
    b_hdr.store_f32(hdr_base + UInt32(3), z_s)
    b_hdr.store_f32(hdr_base + UInt32(6), GpuF32(dsl.mod_addr, oct_n[0]))
    b_hdr.store_f32(hdr_base + UInt32(7), GpuF32(dsl.mod_addr, oct_n[1]))
    dsl.end_if()
    dsl.end_if()

    return dsl.finish()


# ---------------------------------------------------------------------------
# CPU Analytical Reference Rasterizer (Parity & Unit Verification)
# ---------------------------------------------------------------------------

def rasterize_2dgs_cpu(
    surfels: List[SurfelGpu],
    cam_pos: Vec3,
    cam_fwd: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    tan_hx: Float32,
    tan_hy: Float32,
    sun_dir: Vec3,
    sun_rgb: Vec3,
    w: Int,
    h: Int,
) -> Tuple[List[Float32], List[Float32], List[Float32]]:
    """CPU reference 2DGS ray-plane rasterizer returning `(rgb_3x, depth_1x, oct_norm_2x)`."""
    var npix = w * h
    var rgb = List[Float32](length=npix * 3, fill=Float32(0.0))
    var depth = List[Float32](length=npix, fill=Float32(0.0))
    var oct_n = List[Float32](length=npix * 2, fill=Float32(0.0))

    # Frustum-cull & sort front-to-back by view depth, recording screen-space pixel AABBs
    var order = List[Int](capacity=len(surfels))
    var zs = List[Float32](capacity=len(surfels))
    var box_x0 = List[Int](capacity=len(surfels))
    var box_x1 = List[Int](capacity=len(surfels))
    var box_y0 = List[Int](capacity=len(surfels))
    var box_y1 = List[Int](capacity=len(surfels))
    var safe_thx = max(Float32(1.0e-4), abs(tan_hx))
    var safe_thy = max(Float32(1.0e-4), abs(tan_hy))
    var sec_fx = sqrt(Float32(1.0) + safe_thx * safe_thx)
    var sec_fy = sqrt(Float32(1.0) + safe_thy * safe_thy)
    for i in range(len(surfels)):
        ref sf = surfels[i]
        if sf.opacity <= Float32(0.01):
            continue
        var rel = sf.pos - cam_pos
        var dz = rel.dot(cam_fwd)
        var r_bound = max(max(Float32(1.0e-4), sf.scale_u), max(Float32(1.0e-4), sf.scale_v)) * Float32(2.51) + Float32(1.0e-3)
        if dz + r_bound <= Float32(0.05):
            continue
        var cx_cam = rel.dot(cam_right)
        var cy_cam = rel.dot(cam_up)
        var z_sc = max(dz, Float32(0.05))
        if abs(cx_cam) > z_sc * safe_thx + r_bound * sec_fx or abs(cy_cam) > z_sc * safe_thy + r_bound * sec_fy:
            continue
        var min_px = 0
        var max_px = w - 1
        var min_py = 0
        var max_py = h - 1
        if dz > r_bound:
            var min_rx = (cx_cam - r_bound) / (dz - r_bound) if (cx_cam - r_bound) < Float32(0.0) else (cx_cam - r_bound) / (dz + r_bound)
            var max_rx = (cx_cam + r_bound) / (dz - r_bound) if (cx_cam + r_bound) > Float32(0.0) else (cx_cam + r_bound) / (dz + r_bound)
            var min_ry = (cy_cam - r_bound) / (dz - r_bound) if (cy_cam - r_bound) < Float32(0.0) else (cy_cam - r_bound) / (dz + r_bound)
            var max_ry = (cy_cam + r_bound) / (dz - r_bound) if (cy_cam + r_bound) > Float32(0.0) else (cy_cam + r_bound) / (dz + r_bound)
            var ndc_x0 = min_rx / safe_thx
            var ndc_x1 = max_rx / safe_thx
            var ndc_y0 = min_ry / safe_thy
            var ndc_y1 = max_ry / safe_thy
            min_px = max(0, Int(floor((ndc_x0 + Float32(1.0)) * Float32(0.5) * Float32(w))) - 1)
            max_px = min(w - 1, Int(floor((ndc_x1 + Float32(1.0)) * Float32(0.5) * Float32(w))) + 1)
            min_py = max(0, Int(floor((Float32(1.0) - ndc_y1) * Float32(0.5) * Float32(h))) - 1)
            max_py = min(h - 1, Int(floor((Float32(1.0) - ndc_y0) * Float32(0.5) * Float32(h))) + 1)
            if min_px > max_px or min_py > max_py:
                continue
        order.append(i)
        zs.append(dz)
        box_x0.append(min_px)
        box_x1.append(max_px)
        box_y0.append(min_py)
        box_y1.append(max_py)
    for i in range(1, len(order)):
        var oi = order[i]
        var zi = zs[i]
        var x0i = box_x0[i]
        var x1i = box_x1[i]
        var y0i = box_y0[i]
        var y1i = box_y1[i]
        var j = i - 1
        while j >= 0 and zs[j] > zi:
            order[j + 1] = order[j]
            zs[j + 1] = zs[j]
            box_x0[j + 1] = box_x0[j]
            box_x1[j + 1] = box_x1[j]
            box_y0[j + 1] = box_y0[j]
            box_y1[j + 1] = box_y1[j]
            j -= 1
        order[j + 1] = oi
        zs[j + 1] = zi
        box_x0[j + 1] = x0i
        box_x1[j + 1] = x1i
        box_y0[j + 1] = y0i
        box_y1[j + 1] = y1i

    var sd = sun_dir.normalized()
    for py in range(h):
        var sy = Float32(1.0) - Float32(2.0) * (Float32(py) + Float32(0.5)) / Float32(h)
        for px in range(w):
            var sx = Float32(2.0) * (Float32(px) + Float32(0.5)) / Float32(w) - Float32(1.0)
            var rd = (cam_fwd + cam_right * (sx * tan_hx) + cam_up * (sy * tan_hy)).normalized()
            var T: Float32 = 1.0
            var aw: Float32 = 0.0
            var ar: Float32 = 0.0
            var ag: Float32 = 0.0
            var ab: Float32 = 0.0
            var anx: Float32 = 0.0
            var any: Float32 = 0.0
            var anz: Float32 = 0.0
            var az: Float32 = 0.0
            for k in range(len(order)):
                if T < Float32(0.01):
                    break
                if px < box_x0[k] or px > box_x1[k] or py < box_y0[k] or py > box_y1[k]:
                    continue
                var sf = surfels[order[k]]
                var basis = sf.tangent_frame()
                var tu = basis[0]
                var tv = basis[1]
                var sn = basis[2]
                var denom = rd.dot(sn)
                if abs(denom) < Float32(1.0e-5):
                    continue
                var t_hit = (sf.pos - cam_pos).dot(sn) / denom
                if t_hit <= Float32(0.05):
                    continue
                var dp = (cam_pos + rd * t_hit) - sf.pos
                var lu = dp.dot(tu) / max(Float32(1.0e-4), sf.scale_u)
                var lv = dp.dot(tv) / max(Float32(1.0e-4), sf.scale_v)
                var r2 = lu * lu + lv * lv
                if r2 >= Float32(6.25):
                    continue
                var a = max(Float32(0.0), min(Float32(0.99), sf.opacity * exp(Float32(-0.5) * r2)))
                if a <= Float32(0.004):
                    continue
                var wt = T * a
                var f_nrm = Vec3(-sn.x, -sn.y, -sn.z) if denom > Float32(0.0) else sn
                aw += wt
                ar += sf.albedo.x * wt
                ag += sf.albedo.y * wt
                ab += sf.albedo.z * wt
                anx += f_nrm.x * wt
                any += f_nrm.y * wt
                anz += f_nrm.z * wt
                az += t_hit * wt
                T *= Float32(1.0) - a
            var cov = Float32(1.0) - T
            if cov > Float32(0.005) and aw > Float32(1.0e-5):
                var inv_w = Float32(1.0) / aw
                var nrm = Vec3(anx, any, anz).normalized()
                var ndotl = max(Float32(0.0), nrm.dot(sd))
                var idx = py * w + px
                rgb[idx * 3 + 0] = (ar * inv_w) * (sun_rgb.x * ndotl * Float32(0.318309886) + Float32(0.12)) * cov
                rgb[idx * 3 + 1] = (ag * inv_w) * (sun_rgb.y * ndotl * Float32(0.318309886) + Float32(0.12)) * cov
                rgb[idx * 3 + 2] = (ab * inv_w) * (sun_rgb.z * ndotl * Float32(0.318309886) + Float32(0.12)) * cov
                depth[idx] = az * inv_w
                var oct = oct_encode_normal_cpu(nrm)
                oct_n[idx * 2 + 0] = oct[0]
                oct_n[idx * 2 + 1] = oct[1]
    return (rgb^, depth^, oct_n^)
