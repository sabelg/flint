"""Milestone 4 (`V15`) & Phase 4 (`V19`):
  - Physical Camera (`EV100`, 64-Bin Log-Luminance Histogram Auto-Exposure)
  - Energy-Conserving 5-Mip Dual-Kawase HDR Bloom (`ShaderDsl`)
  - Thin-Lens Circle-of-Confusion Polygonal Diaphragm Bokeh Depth-of-Field (`ShaderDsl`)
  - Natural `cos^4(theta)` Optical Vignette, Disocclusion-Reactive `FlintTSR v2`,
    Physical Display Output (`AgX Rec.709`, `HDR10 PQ`, `IEC sRGB`) & `CIEDE2000` (`ΔE2000`).
"""
from std.math import atan2, cos, exp, isfinite, log, log2, max, min, sin, sqrt
from flint.camera.physical import CameraOpticsPacket
from flint.core.math import Vec3
from flint.render.spirv import (
    AaaSpirvModule,
    DECORATION_NON_WRITABLE,
    IMAGE_FORMAT_R11F_G11F_B10F,
    IMAGE_FORMAT_RGBA16F,
    IMAGE_FORMAT_UNKNOWN,
    MODEL_FRAGMENT,
    MODEL_GL_COMPUTE,
    MODEL_VERTEX,
    OP_DECORATE,
    OP_STORE,
    STORAGE_OUTPUT,
    emit,
)
from flint.render.shader_dsl import (
    BINDLESS_MAX_SLOTS,
    GpuF32,
    GpuU32,
    GpuVec2,
    GpuVec3,
    ShaderDsl,
    abs_f,
    clamp_f,
    cos_f,
    dot,
    exp2_f,
    floor_f,
    fma_f,
    log2_f,
    max_f,
    min_f,
    min_u,
    mix_vec3,
    pow_f,
    select_f,
    sin_f,
)
from flint.render.aaa_visbuffer import (
    AAA_MAX_BINDLESS,
    AAA_ORTHO_HEIGHT_WORD,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_POST_SCRATCH,
    BIND_AAA_SWAPCHAIN_IMG,
)
from flint.render.aaa_oit_volumetrics import AAA_OIT_REACTIVE_BASE_WORDS
from flint.render.sota_camera_exposure import (
    SotaAutoExposure,
    ev100_from_nits_cpu,
    photopic_weight_cpu,
    sota_ae_adapt_cpu,
    sota_ae_target_ev_cpu,
)

comptime AAA_DISPLAY_AGX_REC709: UInt32 = 0
comptime AAA_DISPLAY_HDR10_PQ: UInt32 = 1
comptime AAA_DISPLAY_LINEAR_SRGB: UInt32 = 2
comptime AAA_DISPLAY_EXTENDED_SCRGB_FP16: UInt32 = 3

# `BIND_AAA_POST_SCRATCH` word layout:
comptime AAA_POST_HIST_BINS: Int = 64
comptime AAA_POST_ADAPTED_EXP_WORD: Int = 64
comptime AAA_POST_AVG_LUMA_WORD: Int = 65
comptime AAA_POST_BLOOM_MIPS: Int = 5
comptime AAA_POST_BLOOM_BASE: Int = 1024

# Local Vulkan format constant & descriptor bindings for hardware-TMU R11G11B10F (`4 B/px`) image bloom
comptime _FORMAT_B10G11R11_UFLOAT_PACK32: UInt32 = 122
comptime FORMAT_B10G11R11_UFLOAT_PACK32: UInt32 = _FORMAT_B10G11R11_UFLOAT_PACK32
comptime BIND_BLOOM_IMG_SRC_TEX: Int = 0
comptime BIND_BLOOM_IMG_DST_IMG: Int = 1
comptime BIND_BLOOM_IMG_HDR_BUF: Int = 2

# Canonical descriptor bindings for Fused `RCAS + DisplayTonemap + sRGB OETF` single compute pass
# (compatible with `vk.create_aaa_layouts(3, 1, 0, False, AAA_PUSH_BYTES, storage_image_count=1)`).
comptime FUSED_RCAS_TM_STORAGE_COUNT: Int = 3
comptime FUSED_RCAS_TM_SAMPLER_COUNT: Int = 1
comptime FUSED_RCAS_TM_STORAGE_IMG_COUNT: Int = 1
comptime BIND_FUSED_RCAS_GLOBALS: Int = 0
comptime BIND_FUSED_RCAS_POST: Int = 1
comptime BIND_FUSED_RCAS_OUT_LDR: Int = 2
comptime BIND_FUSED_RCAS_SRC_TEX: Int = 3
comptime BIND_FUSED_RCAS_SWAP_IMG: Int = 4


@always_inline
def _buffer_readonly(mut s: AaaSpirvModule, binding: Int, set: Int = 0) -> UInt32:
    """Declares a `NonWritable` (`readonly`) storage buffer so Vulkan drivers enable read-only
    L1/texture-cache paths and skip write-coherency stalls."""
    var id = s.buffer(binding, set)
    emit(s.decorations, OP_DECORATE, id, DECORATION_NON_WRITABLE)
    return id


struct AaaPhysicalCamera(Copyable, Movable):
    """Physical cinema camera model (`EV100`, thin-lens Circle of Confusion, polygonal iris & optical vignette)."""
    var aperture_fstop: Float32      # e.g. f/1.8 .. f/16.0
    var shutter_seconds: Float32     # e.g. 1/125 s = 0.008
    var iso: Float32                 # e.g. 100.0
    var focal_length_mm: Float32     # e.g. 50.0 mm
    var sensor_height_mm: Float32    # Super35 / Full-Frame 24.0 mm
    var focus_distance_m: Float32    # Plane of sharp focus in meters
    var max_coc_px: Float32          # Maximum bokeh radius in pixels
    var diaphragm_blades: Int        # 6 = hexagonal, 8 = octagonal
    var vignette_strength: Float32   # 0.0 = off (metrology), 1.0 = natural cos^4(theta)

    def __init__(
        out self,
        aperture_fstop: Float32 = 8.0,
        shutter_seconds: Float32 = 1.0 / 125.0,
        iso: Float32 = 100.0,
        focal_length_mm: Float32 = 50.0,
        focus_distance_m: Float32 = 5.0,
        diaphragm_blades: Int = 6,
        vignette_strength: Float32 = 0.0,
    ):
        self.aperture_fstop = max(Float32(0.7), aperture_fstop)
        self.shutter_seconds = max(Float32(1e-5), shutter_seconds)
        self.iso = max(Float32(10.0), iso)
        self.focal_length_mm = max(Float32(8.0), focal_length_mm)
        self.sensor_height_mm = Float32(24.0)
        self.focus_distance_m = max(Float32(0.15), focus_distance_m)
        self.max_coc_px = Float32(8.0)
        self.diaphragm_blades = max(5, min(12, diaphragm_blades))
        self.vignette_strength = max(Float32(0.0), min(Float32(1.0), vignette_strength))

    def compute_ev100(self) -> Float32:
        """ISO 2720 standard exposure value `EV100 = log2((N^2 / t) * (100 / ISO))`."""
        var n2_t = (self.aperture_fstop * self.aperture_fstop) / self.shutter_seconds
        return log2(max(Float32(1e-6), n2_t * (Float32(100.0) / self.iso)))

    def compute_manual_exposure(self) -> Float32:
        """Lagarde / Sébastien Hillaire saturation-based exposure scale `1 / (1.2 * 2^EV100)`."""
        var ev100 = self.compute_ev100()
        return Float32(1.0) / max(Float32(1e-6), Float32(1.2) * exp(ev100 * Float32(0.69314718)))

    def compute_coc_scale_px(self, render_h: Int) -> Float32:
        """Thin-lens Circle-of-Confusion radius scale (pixels at infinity for focus plane `focus_distance_m`)."""
        var f_m = self.focal_length_mm * Float32(0.001)
        var sensor_m = self.sensor_height_mm * Float32(0.001)
        var denom = max(Float32(0.02), self.aperture_fstop * max(Float32(0.05), self.focus_distance_m - f_m))
        var coc_sensor_m = (f_m * f_m) / denom
        return (coc_sensor_m / sensor_m) * Float32(render_h) * Float32(0.5)


def camera_optics_coc_scale_px(opt: CameraOpticsPacket, render_h: Int) -> Float32:
    """Thin-lens Circle-of-Confusion radius scale directly from canonical `CameraOpticsPacket` (#096)."""
    var f_m = max(Float32(0.008), opt.focal_length_mm * Float32(0.001))
    var sensor_m = max(Float32(0.001), opt.sensor_height_mm * Float32(0.001))
    var fstop = max(Float32(0.7), opt.aperture_fstop)
    var focus_m = max(Float32(0.1), opt.focus_distance_m)
    var denom = max(Float32(0.02), fstop * max(Float32(0.05), focus_m - f_m))
    var coc_sensor_m = (f_m * f_m) / denom
    return (coc_sensor_m / sensor_m) * Float32(render_h) * Float32(0.5)


def bloom_mip_word_offset(max_pix: Int, mip: Int) -> Int:
    """Word offset inside `BIND_AAA_POST_SCRATCH` for Dual-Kawase bloom mip `0 .. 4` (`4` floats/texel)."""
    var off = AAA_POST_BLOOM_BASE
    var cur_cap = max(16, max_pix // 4)
    for _ in range(mip):
        off += cur_cap * 4
        cur_cap = max(16, cur_cap // 4)
    return off


def dof_scratch_word_offset(max_pix: Int) -> Int:
    return AAA_POST_BLOOM_BASE + max_pix * 2


@always_inline
def _radical_inverse_base(idx: Int, base: Int) -> Float32:
    var val = Float32(0.0)
    var inv_b = Float32(1.0) / Float32(base)
    var f = inv_b
    var n = idx
    while n > 0:
        val += Float32(n % base) * f
        n = n // base
        f *= inv_b
    return val


def halton_2_3_jitter_px(frame_index: Int) -> Tuple[Float32, Float32]:
    """True 16-phase radical-inverse Halton `(2, 3)` sub-pixel jitter sequence in `[-0.5, +0.5)` render pixels.
    Shifted by `+0.5 mod 1.0 - 0.5` so `phase == 0` (`frame_index == 0`) is exact `(0.0, 0.0)` while
    phases `0..15` cover the full 16-sample low-discrepancy sub-pixel unit square at all `tsr_scale` values!
    """
    var phase = frame_index & 15
    var rx = _radical_inverse_base(phase, 2) + Float32(0.5)
    if rx >= Float32(1.0):
        rx -= Float32(1.0)
    var ry = _radical_inverse_base(phase, 3) + Float32(0.5)
    if ry >= Float32(1.0):
        ry -= Float32(1.0)
    return (rx - Float32(0.5), ry - Float32(0.5))


# ============================================================================
# 1. GPU 64-Bin Log-Luminance Histogram & Temporal Auto-Exposure (`ShaderDsl`)
# ============================================================================

def aaa_luminance_histogram_shader(bind_hdr: Int, bind_post: Int) -> List[UInt32]:
    """Accumulates `64`-bin log2 scene luminance (`[-10 EV .. +14 EV]`) across `render_w x render_h`
    using a `64`-bin `shared_array_u32` LDS workgroup histogram (8x-64x fewer global atomics!)."""
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS, ir_only=False)
    var b_hdr = dsl.buffer[8](bind_hdr)
    var b_post = dsl.buffer[1](bind_post)
    var lds_hist = dsl.shared_array_u32[64]()

    var px = dsl.global_id_x()
    var py = dsl.global_id_y()
    var w_u = dsl.push_u32(0)
    var h_u = dsl.push_u32(1)
    var lx = px & UInt32(7)
    var ly = py & UInt32(7)
    var ltid = (ly << UInt32(3)) | lx

    # Phase 1: Uniform LDS clear across all 64 workgroup lanes
    lds_hist.store(ltid, dsl.u32(0))
    dsl.workgroup_barrier()

    # Phase 2: In-bounds pixels accumulate into fast on-chip LDS bins
    dsl.if_then(px.lt(w_u) & py.lt(h_u))
    var base = b_hdr.base_word(py * w_u + px)
    var rgb = b_hdr.load_vec3(base)
    var luma = dot(rgb, dsl.vec3_const(0.2126, 0.7152, 0.0722))
    var ev = log2_f(max_f(luma, 0.0009765625))  # >= -10.0 EV
    var norm = clamp_f((ev + Float32(10.0)) * Float32(1.0 / 24.0), 0.0, 1.0)
    var bin_u = min_u((norm * Float32(63.0) + Float32(0.5)).saturate_u32(), dsl.u32(63))
    _ = lds_hist.atomic_add(bin_u, dsl.u32(1))
    dsl.end_if()
    dsl.workgroup_barrier()

    # Phase 3: Flush only non-zero workgroup bins to global SSBO (eliminates empty-bin contention!)
    var bin_cnt = lds_hist.load(ltid)
    dsl.if_then(bin_cnt.ne(UInt32(0)))
    _ = b_post.atomic_add(ltid, bin_cnt)
    dsl.end_if()
    return dsl.finish()


def aaa_adapt_exposure_shader(bind_post: Int) -> List[UInt32]:
    """Outlier-trimmed (`5% .. 95%` = 95%-trimmed percentile) histogram reducer, bounded EV clamp
    & smooth asymmetric eye adaptation using a Wave32-aligned `64`-thread parallel prefix scan +
    tree reduction (`group = 64 x 1`, 2 Blackwell warps).
    Push[0] = total_pixels, Push[1] = adapt_lerp_bits (`0.0 .. 1.0`), Push[2] = key_value_bits (default `0.18`),
    Push[3] = ev_comp_scale_bits (`2^ev_bias`), Push[4] = min_auto_exposure (`0` -> `0.02`),
    Push[5] = max_auto_exposure (`0` -> `32.0`)."""
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=AAA_PUSH_WORDS)
    var b_post = dsl.buffer[1](bind_post)
    var lds_scan_a = dsl.shared_array_f32[64]()
    var lds_scan_b = dsl.shared_array_f32[64]()
    var lds_w = dsl.shared_array_f32[64]()
    var lds_ev = dsl.shared_array_f32[64]()

    var tid = dsl.global_id_x()
    var tot_px = max_f(dsl.push_u32(0).to_f32(), 1.0)
    var adapt_k = clamp_f(dsl.push_f32(1), 0.01, 1.0)
    var key_val = max_f(dsl.push_f32(2), 0.02)
    var ev_comp = max_f(dsl.push_f32(3), 0.01)
    var min_exp_in = dsl.push_f32(4)
    var max_exp_in = dsl.push_f32(5)
    var min_exp = select_f(min_exp_in.gt(0.0001), min_exp_in, dsl.f32(0.02))
    var max_exp = select_f(max_exp_in.gt(min_exp), max_exp_in, dsl.f32(32.0))

    # Coalesced 64-lane load + next-frame histogram clear
    var cnt_f = b_post.load_u32(tid).to_f32()
    b_post.store_u32(tid, dsl.u32(0))
    lds_scan_a.store(tid, cnt_f)
    dsl.workgroup_barrier()

    # 6-step parallel Hillis-Steele inclusive prefix sum across 64 bins (ping-pong lds_scan_a <-> lds_scan_b)
    # Stride 1: A -> B
    var v1 = lds_scan_a.load(tid)
    var s1 = dsl.var_f32(v1)
    dsl.if_then(tid.ge(UInt32(1)))
    s1.set(v1 + lds_scan_a.load(tid - UInt32(1)))
    dsl.end_if()
    lds_scan_b.store(tid, s1.get())
    dsl.workgroup_barrier()

    # Stride 2: B -> A
    var v2 = lds_scan_b.load(tid)
    var s2 = dsl.var_f32(v2)
    dsl.if_then(tid.ge(UInt32(2)))
    s2.set(v2 + lds_scan_b.load(tid - UInt32(2)))
    dsl.end_if()
    lds_scan_a.store(tid, s2.get())
    dsl.workgroup_barrier()

    # Stride 4: A -> B
    var v4 = lds_scan_a.load(tid)
    var s4 = dsl.var_f32(v4)
    dsl.if_then(tid.ge(UInt32(4)))
    s4.set(v4 + lds_scan_a.load(tid - UInt32(4)))
    dsl.end_if()
    lds_scan_b.store(tid, s4.get())
    dsl.workgroup_barrier()

    # Stride 8: B -> A
    var v8 = lds_scan_b.load(tid)
    var s8 = dsl.var_f32(v8)
    dsl.if_then(tid.ge(UInt32(8)))
    s8.set(v8 + lds_scan_b.load(tid - UInt32(8)))
    dsl.end_if()
    lds_scan_a.store(tid, s8.get())
    dsl.workgroup_barrier()

    # Stride 16: A -> B
    var v16 = lds_scan_a.load(tid)
    var s16 = dsl.var_f32(v16)
    dsl.if_then(tid.ge(UInt32(16)))
    s16.set(v16 + lds_scan_a.load(tid - UInt32(16)))
    dsl.end_if()
    lds_scan_b.store(tid, s16.get())
    dsl.workgroup_barrier()

    # Stride 32: B -> A
    var v32 = lds_scan_b.load(tid)
    var s32 = dsl.var_f32(v32)
    dsl.if_then(tid.ge(UInt32(32)))
    s32.set(v32 + lds_scan_b.load(tid - UInt32(32)))
    dsl.end_if()
    lds_scan_a.store(tid, s32.get())
    dsl.workgroup_barrier()

    # Exact 5%..95% trimmed bin contribution computed in parallel across all 64 lanes
    var lo_cut = tot_px * Float32(0.05)
    var hi_cut = tot_px * Float32(0.95)
    var r1 = lds_scan_a.load(tid)
    var r0 = r1 - cnt_f
    var seg_lo = max_f(r0, lo_cut)
    var seg_hi = min_f(r1, hi_cut)
    var w_bin = max_f(seg_hi - seg_lo, 0.0)
    var bin_ev = fma_f(tid.to_f32(), dsl.f32(24.0 / 63.0), dsl.f32(-10.0))
    lds_w.store(tid, w_bin)
    lds_ev.store(tid, w_bin * bin_ev)
    dsl.workgroup_barrier()

    # 6-step parallel tree reduction (32 -> 16 -> 8 -> 4 -> 2 -> 1)
    for step_shift in range(6):
        var stride = UInt32(32 >> step_shift)
        dsl.if_then(tid.lt(stride))
        lds_w.store(tid, lds_w.load(tid) + lds_w.load(tid + stride))
        lds_ev.store(tid, lds_ev.load(tid) + lds_ev.load(tid + stride))
        dsl.end_if()
        dsl.workgroup_barrier()

    # Lane 0 computes temporal eye adaptation and stores adapted exposure & avg luma
    dsl.if_then(tid.eq(UInt32(0)))
    var mean_ev = lds_ev.load(dsl.u32(0)) / max_f(lds_w.load(dsl.u32(0)), 1.0)
    var avg_luma = exp2_f(mean_ev)
    var target_exp = clamp_f((key_val / max_f(avg_luma, 0.001)) * ev_comp, min_exp, max_exp)

    var prev_exp = b_post.load_f32(dsl.u32(UInt32(AAA_POST_ADAPTED_EXP_WORD)))
    var has_prev = prev_exp.gt(0.0001)
    var next_exp = select_f(has_prev, prev_exp + (target_exp - prev_exp) * adapt_k, target_exp)

    b_post.store_f32(dsl.u32(UInt32(AAA_POST_ADAPTED_EXP_WORD)), next_exp)
    b_post.store_f32(dsl.u32(UInt32(AAA_POST_AVG_LUMA_WORD)), avg_luma)
    dsl.end_if()
    return dsl.finish()


# ============================================================================
# 2. Energy-Conserving 5-Mip Dual-Kawase HDR Bloom (`ShaderDsl` + TMU Image)
# ============================================================================

@always_inline
def _sample_bloom_bilinear_dsl_specialized[FROM_HDR: Bool](
    mut dsl: ShaderDsl,
    b_hdr_id: UInt32,
    b_post_id: UInt32,
    src_base: GpuU32,
    src_w: GpuU32,
    src_h: GpuU32,
    u_01: GpuF32,
    v_01: GpuF32,
) -> GpuVec3:
    """Specialized bilinear SSBO tap reading strictly ONE source buffer (`b_hdr` when `FROM_HDR=True`,
    `b_post` when `FROM_HDR=False`) — zero eager dual-buffer `OpSelect` loads!"""
    from flint.render.shader_dsl import BufferRef

    var f_sw = src_w.to_f32()
    var f_sh = src_h.to_f32()
    var fx = clamp_f(u_01 * f_sw - Float32(0.5), dsl.f32(0.0), max_f(f_sw - Float32(1.0), 0.0))
    var fy = clamp_f(v_01 * f_sh - Float32(0.5), dsl.f32(0.0), max_f(f_sh - Float32(1.0), 0.0))
    var ix0 = min_u(src_w - UInt32(1), floor_f(fx).saturate_u32())
    var iy0 = min_u(src_h - UInt32(1), floor_f(fy).saturate_u32())
    var ix1 = min_u(src_w - UInt32(1), ix0 + UInt32(1))
    var iy1 = min_u(src_h - UInt32(1), iy0 + UInt32(1))
    var tx = clamp_f(fx - ix0.to_f32(), 0.0, 1.0)
    var ty = clamp_f(fy - iy0.to_f32(), 0.0, 1.0)

    var idx00 = iy0 * src_w + ix0
    var idx10 = iy0 * src_w + ix1
    var idx01 = iy1 * src_w + ix0
    var idx11 = iy1 * src_w + ix1

    var c00: GpuVec3
    var c10: GpuVec3
    var c01: GpuVec3
    var c11: GpuVec3
    comptime if FROM_HDR:
        var b_hdr = BufferRef[8](dsl.mod_addr, b_hdr_id)
        c00 = b_hdr.load_vec3(b_hdr.base_word(idx00))
        c10 = b_hdr.load_vec3(b_hdr.base_word(idx10))
        c01 = b_hdr.load_vec3(b_hdr.base_word(idx01))
        c11 = b_hdr.load_vec3(b_hdr.base_word(idx11))
    else:
        var b_post = BufferRef[1](dsl.mod_addr, b_post_id)
        c00 = b_post.load_vec3(src_base + idx00 * UInt32(4))
        c10 = b_post.load_vec3(src_base + idx10 * UInt32(4))
        c01 = b_post.load_vec3(src_base + idx01 * UInt32(4))
        c11 = b_post.load_vec3(src_base + idx11 * UInt32(4))

    var top = c00 * (dsl.f32(1.0) - tx) + c10 * tx
    var bot = c01 * (dsl.f32(1.0) - tx) + c11 * tx
    return top * (dsl.f32(1.0) - ty) + bot * ty


@always_inline
def _emit_bloom_downsample_body[FROM_HDR: Bool](
    mut dsl: ShaderDsl,
    b_hdr_id: UInt32,
    b_post_id: UInt32,
    dx: GpuU32,
    dy: GpuU32,
    src_w: GpuU32,
    src_h: GpuU32,
    dst_w: GpuU32,
    dst_h: GpuU32,
    src_base: GpuU32,
    dst_base: GpuU32,
    thresh: GpuF32,
):
    from flint.render.shader_dsl import BufferRef

    var b_post = BufferRef[1](dsl.mod_addr, b_post_id)
    var inv_dw = dsl.f32(1.0) / dst_w.to_f32()
    var inv_dh = dsl.f32(1.0) / dst_h.to_f32()
    var u = (dx.to_f32() + Float32(0.5)) * inv_dw
    var v = (dy.to_f32() + Float32(0.5)) * inv_dh
    var du = dsl.f32(1.0) / max_f(src_w.to_f32(), 1.0)
    var dv = dsl.f32(1.0) / max_f(src_h.to_f32(), 1.0)

    var c_mid = _sample_bloom_bilinear_dsl_specialized[FROM_HDR](dsl, b_hdr_id, b_post_id, src_base, src_w, src_h, u, v)
    var c_tl = _sample_bloom_bilinear_dsl_specialized[FROM_HDR](dsl, b_hdr_id, b_post_id, src_base, src_w, src_h, u - du, v - dv)
    var c_tr = _sample_bloom_bilinear_dsl_specialized[FROM_HDR](dsl, b_hdr_id, b_post_id, src_base, src_w, src_h, u + du, v - dv)
    var c_bl = _sample_bloom_bilinear_dsl_specialized[FROM_HDR](dsl, b_hdr_id, b_post_id, src_base, src_w, src_h, u - du, v + dv)
    var c_br = _sample_bloom_bilinear_dsl_specialized[FROM_HDR](dsl, b_hdr_id, b_post_id, src_base, src_w, src_h, u + du, v + dv)

    var down_raw = c_mid * Float32(0.5) + (c_tl + c_tr + c_bl + c_br) * Float32(0.125)
    var down_out = dsl.var_vec3(down_raw)
    comptime if FROM_HDR:
        dsl.if_then(thresh.gt(0.001))
        var br = max_f(down_raw.x(), max_f(down_raw.y(), down_raw.z()))
        var knee = thresh * Float32(0.5)
        var soft = clamp_f(br - thresh + knee, dsl.f32(0.0), knee * Float32(2.0))
        var contrib = max_f((soft * soft) / max_f(knee * Float32(4.0), 1e-4), br - thresh)
        down_out.set(down_raw * (contrib / max_f(br, 1e-4)))
        dsl.end_if()

    var out_off = dst_base + (dy * dst_w + dx) * UInt32(4)
    b_post.store_vec3(out_off, down_out.get())
    b_post.store_f32(out_off + UInt32(3), dsl.f32(1.0))


def aaa_bloom_downsample_shader_specialized[FROM_HDR: Bool](bind_hdr: Int, bind_post: Int) -> List[UInt32]:
    """Compile-time specialized 5-Tap Energy-Conserving Dual-Kawase Downsample (`FROM_HDR=True` reads
    strictly `b_hdr` with soft-knee threshold; `FROM_HDR=False` reads strictly `b_post` mip chain —
    zero dual-buffer `OpSelect` loads!)."""
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hdr = dsl.buffer[8](bind_hdr)
    var b_post = dsl.buffer[1](bind_post)

    var dx = dsl.global_id_x()
    var dy = dsl.global_id_y()
    var src_w = dsl.push_u32(0)
    var src_h = dsl.push_u32(1)
    var dst_w = dsl.push_u32(2)
    var dst_h = dsl.push_u32(3)
    var src_base = dsl.push_u32(5)
    var dst_base = dsl.push_u32(6)
    var thresh = dsl.push_f32(7)
    dsl.return_if(dx.ge(dst_w) | dy.ge(dst_h))

    _emit_bloom_downsample_body[FROM_HDR](
        dsl, b_hdr.buf_id, b_post.buf_id, dx, dy, src_w, src_h, dst_w, dst_h, src_base, dst_base, thresh
    )
    return dsl.finish()


def aaa_bloom_downsample_from_hdr_shader(bind_hdr: Int, bind_post: Int) -> List[UInt32]:
    """Specialized mip-0 Dual-Kawase Bloom Downsample reading strictly `b_hdr`."""
    return aaa_bloom_downsample_shader_specialized[True](bind_hdr, bind_post)


def aaa_bloom_downsample_from_post_shader(bind_hdr: Int, bind_post: Int) -> List[UInt32]:
    """Specialized mip-1..4 Dual-Kawase Bloom Downsample reading strictly `b_post`."""
    return aaa_bloom_downsample_shader_specialized[False](bind_hdr, bind_post)


def aaa_bloom_downsample_shader(bind_hdr: Int, bind_post: Int) -> List[UInt32]:
    """5-Tap Energy-Conserving Dual-Kawase Downsample (`0.5 * center + 0.125 * 4 corners = 1.0000`!).
    Branches cleanly on `Push[4]` (`from_hdr`) into single-buffer paths so ZERO eager dual-buffer
    `OpSelect` loads ever execute.
    Push[0]=src_w, Push[1]=src_h, Push[2]=dst_w, Push[3]=dst_h,
    Push[4]=from_hdr (1 for mip0, 0 for mip1..4), Push[5]=src_base_words, Push[6]=dst_base_words."""
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hdr = dsl.buffer[8](bind_hdr)
    var b_post = dsl.buffer[1](bind_post)

    var dx = dsl.global_id_x()
    var dy = dsl.global_id_y()
    var src_w = dsl.push_u32(0)
    var src_h = dsl.push_u32(1)
    var dst_w = dsl.push_u32(2)
    var dst_h = dsl.push_u32(3)
    var from_hdr = dsl.push_u32(4)
    var src_base = dsl.push_u32(5)
    var dst_base = dsl.push_u32(6)
    var thresh = dsl.push_f32(7)
    dsl.return_if(dx.ge(dst_w) | dy.ge(dst_h))

    dsl.if_then(from_hdr.ne(0))
    _emit_bloom_downsample_body[True](
        dsl, b_hdr.buf_id, b_post.buf_id, dx, dy, src_w, src_h, dst_w, dst_h, src_base, dst_base, thresh
    )
    dsl.else_branch()
    _emit_bloom_downsample_body[False](
        dsl, b_hdr.buf_id, b_post.buf_id, dx, dy, src_w, src_h, dst_w, dst_h, src_base, dst_base, thresh
    )
    dsl.end_if()
    return dsl.finish()


def aaa_bloom_upsample_shader(bind_hdr: Int, bind_post: Int) -> List[UInt32]:
    """8-Tap Energy-Conserving Dual-Kawase Tent Upsample (`4*(1/12) + 4*(2/12) = 1.0000`!).
    Reads strictly `b_post` during bilinear sampling (zero eager `b_hdr` loads!).
    Push[0]=src_w, Push[1]=src_h, Push[2]=dst_w, Push[3]=dst_h,
    Push[4]=final_to_hdr (`1` = energy-conserving composite into `b_hdr`, `0` = blend into `dst_base`),
    Push[5]=src_base_words, Push[6]=dst_base_words, Push[7]=bloom_mix_bits (`0.0 .. 1.0`)."""
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hdr = dsl.buffer[8](bind_hdr)
    var b_post = dsl.buffer[1](bind_post)

    from flint.render.shader_dsl import select_vec3
    var dx = dsl.global_id_x()
    var dy = dsl.global_id_y()
    var src_w = dsl.push_u32(0)
    var src_h = dsl.push_u32(1)
    var dst_w = dsl.push_u32(2)
    var dst_h = dsl.push_u32(3)
    var to_hdr = dsl.push_u32(4).ne(0)
    var src_base = dsl.push_u32(5)
    var dst_base = dsl.push_u32(6)
    var b_mix = clamp_f(dsl.push_f32(7), 0.0, 1.0)
    var additive_hdr = dsl.push_u32(8).ne(0)
    var glare_str = clamp_f(dsl.push_f32(9), 0.0, 2.0)
    var mip_idx = dsl.push_u32(10)
    dsl.return_if(dx.ge(dst_w) | dy.ge(dst_h))

    var u = (dx.to_f32() + Float32(0.5)) / dst_w.to_f32()
    var v = (dy.to_f32() + Float32(0.5)) / dst_h.to_f32()
    var du = dsl.f32(1.0) / max_f(src_w.to_f32(), 1.0)
    var dv = dsl.f32(1.0) / max_f(src_h.to_f32(), 1.0)

    var c_n = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u, v - dv * Float32(2.0))
    var c_s = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u, v + dv * Float32(2.0))
    var c_w = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u - du * Float32(2.0), v)
    var c_e = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u + du * Float32(2.0), v)
    var c_nw = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u - du, v - dv)
    var c_ne = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u + du, v - dv)
    var c_sw = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u - du, v + dv)
    var c_se = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u + du, v + dv)

    var tent_base = (c_n + c_s + c_w + c_e) * Float32(1.0 / 12.0) + (c_nw + c_ne + c_sw + c_se) * Float32(2.0 / 12.0)
    var tent_var = dsl.var_vec3(tent_base)

    # Cinema Anamorphic Horizontal Flare + 6-Blade Starburst Diffraction Streaks on Mip 2 & Mip 3
    dsl.if_then(glare_str.gt(0.001) & (mip_idx.eq(2) | mip_idx.eq(3)))
    var a_l1 = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u - du * Float32(4.5), v)
    var a_r1 = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u + du * Float32(4.5), v)
    var a_l2 = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u - du * Float32(9.0), v)
    var a_r2 = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u + du * Float32(9.0), v)
    var s_d1 = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u - du * Float32(3.1), v - dv * Float32(1.8))
    var s_d2 = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u + du * Float32(3.1), v + dv * Float32(1.8))
    var s_d3 = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u - du * Float32(3.1), v + dv * Float32(1.8))
    var s_d4 = _sample_bloom_bilinear_dsl_specialized[False](dsl, b_hdr.buf_id, b_post.buf_id, src_base, src_w, src_h, u + du * Float32(3.1), v - dv * Float32(1.8))
    var anam = ((a_l1 + a_r1) * Float32(0.14) + (a_l2 + a_r2) * Float32(0.06)) * dsl.vec3_const(0.76, 0.90, 1.24)
    var star = (s_d1 + s_d2 + s_d3 + s_d4) * Float32(0.065) * dsl.vec3_const(1.10, 1.00, 0.90)
    tent_var.set(tent_base + (anam + star) * glare_str)
    dsl.end_if()

    var tent = tent_var.get()
    var pix_i = dy * dst_w + dx

    dsl.if_then(to_hdr)
    var h_off = b_hdr.base_word(pix_i)
    var cur_hdr = b_hdr.load_vec3(h_off)
    var hdr_comp = select_vec3(additive_hdr, cur_hdr + tent * b_mix, cur_hdr * (dsl.f32(1.0) - b_mix) + tent * b_mix)
    b_hdr.store_vec3(h_off, hdr_comp)
    dsl.else_branch()
    var d_off = dst_base + pix_i * UInt32(4)
    var finer_mip = b_post.load_vec3(d_off)
    b_post.store_vec3(d_off, finer_mip * Float32(0.5) + tent * Float32(0.5))
    dsl.end_if()
    return dsl.finish()


# ============================================================================
# 2B. Hardware-TMU `B10G11R11_UFLOAT_PACK32` (`4 B/px`) Image Bloom Shaders
# ============================================================================

def aaa_bloom_image_prefilter_shader(
    bind_hdr: Int = BIND_BLOOM_IMG_HDR_BUF,
    bind_dst_img: Int = BIND_BLOOM_IMG_DST_IMG,
) -> List[UInt32]:
    """Mip-0 Bloom Prefilter writing `B10G11R11_UFLOAT_PACK32` (`IMAGE_FORMAT_R11F_G11F_B10F`, `4 B/px`)
    via 2x2 Karis-weighted box downsample from `b_hdr` with soft-knee threshold (zero `vkCmdCopyBuffer`!).
    Push[0]=src_w, Push[1]=src_h, Push[2]=dst_w, Push[3]=dst_h, Push[4]=thresh_bits."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hdr = s.buffer(bind_hdr)
    var dst_img = s.storage_image_2d(bind_dst_img, format=IMAGE_FORMAT_R11F_G11F_B10F)

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var src_w = s.push_word(0)
    var src_h = s.push_word(1)
    var dst_w = s.push_word(2)
    var dst_h = s.push_word(3)
    var thresh = s.push_float(4)
    s.return_if(s.logical_or(s.uge(dx, dst_w), s.uge(dy, dst_h)))

    var sx0 = s.umin(s.isub(src_w, s.uint(1)), s.shl(dx, s.uint(1)))
    var sy0 = s.umin(s.isub(src_h, s.uint(1)), s.shl(dy, s.uint(1)))
    var sx1 = s.umin(s.isub(src_w, s.uint(1)), s.iadd(sx0, s.uint(1)))
    var sy1 = s.umin(s.isub(src_h, s.uint(1)), s.iadd(sy0, s.uint(1)))

    var ar = s.fvar(s.float(0.0))
    var ag = s.fvar(s.float(0.0))
    var ab = s.fvar(s.float(0.0))
    var aw = s.fvar(s.float(0.0))
    var coords_x = [sx0, sx1, sx0, sx1]
    var coords_y = [sy0, sy0, sy1, sy1]
    for k in range(4):
        var off = s.imul(s.iadd(s.imul(coords_y[k], src_w), coords_x[k]), s.uint(8))
        var r = s.nmax(s.float(0.0), s.load_float(b_hdr, off))
        var g = s.nmax(s.float(0.0), s.load_float(b_hdr, s.iadd(off, s.uint(1))))
        var b = s.nmax(s.float(0.0), s.load_float(b_hdr, s.iadd(off, s.uint(2))))
        var luma = s.fma(r, s.float(0.2126), s.fma(g, s.float(0.7152), s.fmul(b, s.float(0.0722))))
        var kw = s.fdiv(s.float(1.0), s.fadd(s.float(1.0), luma))
        s.store(ar, s.fma(r, kw, s.load_f(ar)))
        s.store(ag, s.fma(g, kw, s.load_f(ag)))
        s.store(ab, s.fma(b, kw, s.load_f(ab)))
        s.store(aw, s.fadd(s.load_f(aw), kw))

    var inv_w = s.fdiv(s.float(1.0), s.nmax(s.float(1e-5), s.load_f(aw)))
    var r_out = s.fvar(s.fmul(s.load_f(ar), inv_w))
    var g_out = s.fvar(s.fmul(s.load_f(ag), inv_w))
    var b_out = s.fvar(s.fmul(s.load_f(ab), inv_w))

    s.begin_if(s.fgt(thresh, s.float(0.001)))
    var rr = s.load_f(r_out)
    var gg = s.load_f(g_out)
    var bb = s.load_f(b_out)
    var br = s.nmax(rr, s.nmax(gg, bb))
    var knee = s.fmul(thresh, s.float(0.5))
    var soft = s.nclamp(s.fadd(s.fsub(br, thresh), knee), s.float(0.0), s.fmul(knee, s.float(2.0)))
    var contrib = s.nmax(s.fdiv(s.fmul(soft, soft), s.nmax(s.float(1e-4), s.fmul(knee, s.float(4.0)))), s.fsub(br, thresh))
    var sc = s.fdiv(contrib, s.nmax(s.float(1e-4), br))
    s.store(r_out, s.nmax(s.float(0.0), s.fmul(rr, sc)))
    s.store(g_out, s.nmax(s.float(0.0), s.fmul(gg, sc)))
    s.store(b_out, s.nmax(s.float(0.0), s.fmul(bb, sc)))
    s.end_if()

    var rgba = s.vec4(s.load_f(r_out), s.load_f(g_out), s.load_f(b_out), s.float(1.0))
    s.image_write(dst_img, s.uvec2(dx, dy), rgba)
    return s.finish()


def aaa_bloom_image_downsample_shader(
    bind_src_tex: Int = BIND_BLOOM_IMG_SRC_TEX,
    bind_dst_img: Int = BIND_BLOOM_IMG_DST_IMG,
) -> List[UInt32]:
    """Hardware-TMU 5-Tap Dual-Kawase Downsample (`OpImageSampleExplicitLod` + `VK_FILTER_LINEAR`)
    into `B10G11R11_UFLOAT_PACK32` (`4 B/px`) storage image mip chain — 5 TMU fetches vs 20 SSBO loads!
    Push[0]=src_w, Push[1]=src_h, Push[2]=dst_w, Push[3]=dst_h, Push[4]=src_lod_bits (usually 0.0)."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var src_tex = s.sampled_image_2d(bind_src_tex)
    var dst_img = s.storage_image_2d(bind_dst_img, format=IMAGE_FORMAT_R11F_G11F_B10F)

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var src_w = s.push_word(0)
    var src_h = s.push_word(1)
    var dst_w = s.push_word(2)
    var dst_h = s.push_word(3)
    var lod = s.push_float(4)
    s.return_if(s.logical_or(s.uge(dx, dst_w), s.uge(dy, dst_h)))

    var u = s.fdiv(s.fadd(s.float_from_uint(dx), s.float(0.5)), s.nmax(s.float(1.0), s.float_from_uint(dst_w)))
    var v = s.fdiv(s.fadd(s.float_from_uint(dy), s.float(0.5)), s.nmax(s.float(1.0), s.float_from_uint(dst_h)))
    var du = s.fdiv(s.float(1.0), s.nmax(s.float(1.0), s.float_from_uint(src_w)))
    var dv = s.fdiv(s.float(1.0), s.nmax(s.float(1.0), s.float_from_uint(src_h)))

    var c_mid = s.sample_2d_lod(src_tex, s.vec2(u, v), lod)
    var c_tl = s.sample_2d_lod(src_tex, s.vec2(s.fsub(u, du), s.fsub(v, dv)), lod)
    var c_tr = s.sample_2d_lod(src_tex, s.vec2(s.fadd(u, du), s.fsub(v, dv)), lod)
    var c_bl = s.sample_2d_lod(src_tex, s.vec2(s.fsub(u, du), s.fadd(v, dv)), lod)
    var c_br = s.sample_2d_lod(src_tex, s.vec2(s.fadd(u, du), s.fadd(v, dv)), lod)

    var out_c = List[UInt32](capacity=3)
    for ch in range(3):
        var corners = s.fadd(
            s.fadd(s.extract_f(c_tl, ch), s.extract_f(c_tr, ch)),
            s.fadd(s.extract_f(c_bl, ch), s.extract_f(c_br, ch)),
        )
        var val = s.fma(s.extract_f(c_mid, ch), s.float(0.5), s.fmul(corners, s.float(0.125)))
        out_c.append(s.nmax(s.float(0.0), val))

    s.image_write(dst_img, s.uvec2(dx, dy), s.vec4(out_c[0], out_c[1], out_c[2], s.float(1.0)))
    return s.finish()


def aaa_bloom_image_upsample_shader[TO_HDR: Bool = False](
    bind_src_tex: Int = BIND_BLOOM_IMG_SRC_TEX,
    bind_dst_img: Int = BIND_BLOOM_IMG_DST_IMG,
    bind_hdr: Int = BIND_BLOOM_IMG_HDR_BUF,
) -> List[UInt32]:
    """Hardware-TMU 8-Tap Dual-Kawase Tent Upsample (`OpImageSampleExplicitLod` + `VK_FILTER_LINEAR`)
    on `B10G11R11_UFLOAT_PACK32` (`4 B/px`) mip chain (+ optional anamorphic/starburst glare on mips 2..3).
    When `TO_HDR=False`, blends into `dst_img` (`IMAGE_FORMAT_R11F_G11F_B10F`); when `TO_HDR=True`,
    composites directly into `b_hdr`.
    Push[0]=src_w, Push[1]=src_h, Push[2]=dst_w, Push[3]=dst_h, Push[4]=src_lod_bits,
    Push[5]=bloom_mix_bits, Push[6]=additive_hdr, Push[7]=glare_str_bits, Push[8]=mip_idx."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var src_tex = s.sampled_image_2d(bind_src_tex)
    var dst_img: Tuple[UInt32, UInt32] = (UInt32(0), UInt32(0))
    var b_hdr: UInt32 = 0
    comptime if TO_HDR:
        b_hdr = s.buffer(bind_hdr)
    else:
        dst_img = s.storage_image_2d(bind_dst_img, format=IMAGE_FORMAT_R11F_G11F_B10F)

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var src_w = s.push_word(0)
    var src_h = s.push_word(1)
    var dst_w = s.push_word(2)
    var dst_h = s.push_word(3)
    var lod = s.push_float(4)
    var b_mix = s.nclamp(s.push_float(5), s.float(0.0), s.float(1.0))
    var additive_hdr = s.ine(s.push_word(6), s.uint(0))
    var glare_str = s.nclamp(s.push_float(7), s.float(0.0), s.float(2.0))
    var mip_idx = s.push_word(8)
    s.return_if(s.logical_or(s.uge(dx, dst_w), s.uge(dy, dst_h)))

    var u = s.fdiv(s.fadd(s.float_from_uint(dx), s.float(0.5)), s.nmax(s.float(1.0), s.float_from_uint(dst_w)))
    var v = s.fdiv(s.fadd(s.float_from_uint(dy), s.float(0.5)), s.nmax(s.float(1.0), s.float_from_uint(dst_h)))
    var du = s.fdiv(s.float(1.0), s.nmax(s.float(1.0), s.float_from_uint(src_w)))
    var dv = s.fdiv(s.float(1.0), s.nmax(s.float(1.0), s.float_from_uint(src_h)))
    var du2 = s.fmul(du, s.float(2.0))
    var dv2 = s.fmul(dv, s.float(2.0))

    var c_n = s.sample_2d_lod(src_tex, s.vec2(u, s.fsub(v, dv2)), lod)
    var c_s = s.sample_2d_lod(src_tex, s.vec2(u, s.fadd(v, dv2)), lod)
    var c_w = s.sample_2d_lod(src_tex, s.vec2(s.fsub(u, du2), v), lod)
    var c_e = s.sample_2d_lod(src_tex, s.vec2(s.fadd(u, du2), v), lod)
    var c_nw = s.sample_2d_lod(src_tex, s.vec2(s.fsub(u, du), s.fsub(v, dv)), lod)
    var c_ne = s.sample_2d_lod(src_tex, s.vec2(s.fadd(u, du), s.fsub(v, dv)), lod)
    var c_sw = s.sample_2d_lod(src_tex, s.vec2(s.fsub(u, du), s.fadd(v, dv)), lod)
    var c_se = s.sample_2d_lod(src_tex, s.vec2(s.fadd(u, du), s.fadd(v, dv)), lod)

    var tr = s.fvar(s.float(0.0))
    var tg = s.fvar(s.float(0.0))
    var tb = s.fvar(s.float(0.0))
    var t_vars = [tr, tg, tb]
    for ch in range(3):
        var card = s.fadd(
            s.fadd(s.extract_f(c_n, ch), s.extract_f(c_s, ch)),
            s.fadd(s.extract_f(c_w, ch), s.extract_f(c_e, ch)),
        )
        var diag = s.fadd(
            s.fadd(s.extract_f(c_nw, ch), s.extract_f(c_ne, ch)),
            s.fadd(s.extract_f(c_sw, ch), s.extract_f(c_se, ch)),
        )
        s.store(t_vars[ch], s.fma(card, s.float(1.0 / 12.0), s.fmul(diag, s.float(2.0 / 12.0))))

    var do_glare = s.logical_and(
        s.fgt(glare_str, s.float(0.001)),
        s.logical_or(s.ieq(mip_idx, s.uint(2)), s.ieq(mip_idx, s.uint(3))),
    )
    s.begin_if(do_glare)
    var du45 = s.fmul(du, s.float(4.5))
    var du90 = s.fmul(du, s.float(9.0))
    var du31 = s.fmul(du, s.float(3.1))
    var dv18 = s.fmul(dv, s.float(1.8))
    var a_l1 = s.sample_2d_lod(src_tex, s.vec2(s.fsub(u, du45), v), lod)
    var a_r1 = s.sample_2d_lod(src_tex, s.vec2(s.fadd(u, du45), v), lod)
    var a_l2 = s.sample_2d_lod(src_tex, s.vec2(s.fsub(u, du90), v), lod)
    var a_r2 = s.sample_2d_lod(src_tex, s.vec2(s.fadd(u, du90), v), lod)
    var s_d1 = s.sample_2d_lod(src_tex, s.vec2(s.fsub(u, du31), s.fsub(v, dv18)), lod)
    var s_d2 = s.sample_2d_lod(src_tex, s.vec2(s.fadd(u, du31), s.fadd(v, dv18)), lod)
    var s_d3 = s.sample_2d_lod(src_tex, s.vec2(s.fsub(u, du31), s.fadd(v, dv18)), lod)
    var s_d4 = s.sample_2d_lod(src_tex, s.vec2(s.fadd(u, du31), s.fsub(v, dv18)), lod)
    var anam_tint = [Float32(0.76), Float32(0.90), Float32(1.24)]
    var star_tint = [Float32(1.10), Float32(1.00), Float32(0.90)]
    for ch in range(3):
        var a1 = s.fadd(s.extract_f(a_l1, ch), s.extract_f(a_r1, ch))
        var a2 = s.fadd(s.extract_f(a_l2, ch), s.extract_f(a_r2, ch))
        var anam_c = s.fmul(s.fma(a1, s.float(0.14), s.fmul(a2, s.float(0.06))), s.float(anam_tint[ch]))
        var st_sum = s.fadd(
            s.fadd(s.extract_f(s_d1, ch), s.extract_f(s_d2, ch)),
            s.fadd(s.extract_f(s_d3, ch), s.extract_f(s_d4, ch)),
        )
        var star_c = s.fmul(s.fmul(st_sum, s.float(0.065)), s.float(star_tint[ch]))
        s.store(t_vars[ch], s.fma(s.fadd(anam_c, star_c), glare_str, s.load_f(t_vars[ch])))
    s.end_if()

    var tent_r = s.load_f(tr)
    var tent_g = s.load_f(tg)
    var tent_b = s.load_f(tb)
    comptime if TO_HDR:
        var h_off = s.imul(s.iadd(s.imul(dy, dst_w), dx), s.uint(8))
        var cur_r = s.load_float(b_hdr, h_off)
        var cur_g = s.load_float(b_hdr, s.iadd(h_off, s.uint(1)))
        var cur_b = s.load_float(b_hdr, s.iadd(h_off, s.uint(2)))
        var om_mix = s.fsub(s.float(1.0), b_mix)
        var out_r = s.select_f(additive_hdr, s.fma(tent_r, b_mix, cur_r), s.fma(tent_r, b_mix, s.fmul(cur_r, om_mix)))
        var out_g = s.select_f(additive_hdr, s.fma(tent_g, b_mix, cur_g), s.fma(tent_g, b_mix, s.fmul(cur_g, om_mix)))
        var out_b = s.select_f(additive_hdr, s.fma(tent_b, b_mix, cur_b), s.fma(tent_b, b_mix, s.fmul(cur_b, om_mix)))
        s.store_float(b_hdr, h_off, out_r)
        s.store_float(b_hdr, s.iadd(h_off, s.uint(1)), out_g)
        s.store_float(b_hdr, s.iadd(h_off, s.uint(2)), out_b)
    else:
        var ucoord = s.uvec2(dx, dy)
        var finer = s.image_read(dst_img, ucoord)
        var fr = s.nmax(s.float(0.0), s.fma(s.extract_f(finer, 0), s.float(0.5), s.fmul(tent_r, s.float(0.5))))
        var fg = s.nmax(s.float(0.0), s.fma(s.extract_f(finer, 1), s.float(0.5), s.fmul(tent_g, s.float(0.5))))
        var fb = s.nmax(s.float(0.0), s.fma(s.extract_f(finer, 2), s.float(0.5), s.fmul(tent_b, s.float(0.5))))
        s.image_write(dst_img, ucoord, s.vec4(fr, fg, fb, s.float(1.0)))
    return s.finish()


# ============================================================================
# 3. Thin-Lens Polygonal Diaphragm (`6..12`-Blade) Bokeh DoF (`ShaderDsl`)
# ============================================================================

def aaa_bokeh_dof_shader(bind_hdr: Int, bind_post: Int) -> List[UInt32]:
    """2-Subpass Thin-Lens Polygonal Bokeh Depth-of-Field (`ShaderDsl`)."""
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hdr = dsl.buffer[8](bind_hdr)
    var b_post = dsl.buffer[1](bind_post)

    var px = dsl.global_id_x()
    var py = dsl.global_id_y()
    var w_u = dsl.push_u32(0)
    var h_u = dsl.push_u32(1)
    var mode = dsl.push_u32(2)
    var dof_base = dsl.push_u32(3)
    var focus_z = max_f(dsl.push_f32(4), 0.05)
    var coc_scale = dsl.push_f32(5)
    var max_coc = max_f(dsl.push_f32(6), 1.0)
    var blades_f = max_f(dsl.push_f32(7), 5.0)
    dsl.return_if(px.ge(w_u) | py.ge(h_u))

    var pix_i = py * w_u + px
    var h_off = b_hdr.base_word(pix_i)
    var d_off = dof_base + pix_i * UInt32(4)

    dsl.if_then(mode.eq(0))
    var c_rgb = b_hdr.load_vec3(h_off)
    var z_lin = max_f(b_hdr.load_f32(h_off + UInt32(3)), 0.05)
    var z_eff = min_f(z_lin, 100.0)
    var scoc = clamp_f((z_eff - focus_z) / z_eff * coc_scale, -max_coc, max_coc)
    b_post.store_vec3(d_off, c_rgb)
    b_post.store_f32(d_off + UInt32(3), scoc)
    dsl.else_branch()
    var center_rgb = b_post.load_vec3(d_off)
    var center_scoc = b_post.load_f32(d_off + UInt32(3))
    var center_coc = abs_f(center_scoc)

    var acc_rgb = dsl.var_vec3(center_rgb)
    var acc_w = dsl.var_f32_const(1.0)
    var fw = w_u.to_f32()
    var fh = h_u.to_f32()
    var fpx = px.to_f32()
    var fpy = py.to_f32()
    var sector_ang = dsl.f32(6.283185307) / blades_f
    var half_sec = sector_ang * Float32(0.5)
    var poly_num = cos_f(half_sec)

    comptime TAPS: Int = 24
    for ti in range(TAPS):
        var r_norm = sqrt(Float32(ti + 1) / Float32(TAPS))
        var theta = Float32(ti) * Float32(2.39996323)
        var d_th = dsl.f32(theta)
        var k_sec = floor_f(d_th / sector_ang)
        var local_ang = d_th - k_sec * sector_ang - half_sec
        var poly_r = poly_num / max_f(cos_f(local_ang), 0.35)
        var rad = max_f(center_coc, 1.5) * poly_r * r_norm
        var ox = cos_f(d_th) * rad
        var oy = sin_f(d_th) * rad

        var sx = min_u(w_u - UInt32(1), clamp_f(fpx + ox + Float32(0.5), dsl.f32(0.0), fw - Float32(1.0)).saturate_u32())
        var sy = min_u(h_u - UInt32(1), clamp_f(fpy + oy + Float32(0.5), dsl.f32(0.0), fh - Float32(1.0)).saturate_u32())
        var s_off = dof_base + (sy * w_u + sx) * UInt32(4)
        var s_rgb = b_post.load_vec3(s_off)
        var s_scoc = b_post.load_f32(s_off + UInt32(3))
        var s_abs = abs_f(s_scoc)

        # Prevent far-background blur (`s_scoc > 0.5`) from leaking onto closer in-focus foreground subjects!
        var bg_occluded = s_scoc.gt(0.5) & center_scoc.lt(s_scoc - Float32(0.5))
        var eff_tap_coc = select_f(bg_occluded, center_coc, s_abs)
        var use_coc = max_f(center_coc, eff_tap_coc)
        var w_tap = clamp_f(use_coc - rad + Float32(1.0), 0.0, 1.0) * select_f(use_coc.gt(0.5), dsl.f32(1.0), dsl.f32(0.0))
        acc_rgb.set(acc_rgb.get() + s_rgb * w_tap)
        acc_w.set(acc_w.get() + w_tap)

    b_hdr.store_vec3(h_off, acc_rgb.get() * (dsl.f32(1.0) / max_f(acc_w.get(), 1e-4)))
    dsl.end_if()
    return dsl.finish()


def _emit_srgb_oetf(mut s: AaaSpirvModule, lin_c: UInt32) -> UInt32:
    """Fast IEC 61966-2-1 linear -> sRGB transfer curve using `exp2(log2(c) / 2.4)` + FMA."""
    var c = s.nclamp(lin_c, s.float(0.0), s.float(1.0))
    var lo = s.fmul(c, s.float(12.92))
    var hi = s.fma(
        s.float(1.055),
        s.exp2(s.fmul(s.log2(s.nmax(s.float(1e-7), c)), s.float(1.0 / 2.4))),
        s.float(-0.055),
    )
    return s.select_f(s.flt(c, s.float(0.0031308)), lo, hi)


def _emit_st2084_pq_oetf(mut s: AaaSpirvModule, lin_100nits: UInt32) -> UInt32:
    """SMPTE ST.2084 Perceptual Quantizer (`PQ`) OETF mapping `1.0 = 100 nits` into `[0..10000 nits]` `[0..1]`."""
    var y = s.nclamp(s.fmul(lin_100nits, s.float(100.0 / 10000.0)), s.float(0.0), s.float(1.0))
    var ym1 = s.fpow(s.nmax(s.float(1e-9), y), s.float(0.1593017578))
    var num = s.fma(s.float(18.8515625), ym1, s.float(0.8359375))
    var den = s.fma(s.float(18.6875), ym1, s.float(1.0))
    return s.nclamp(s.fpow(s.fdiv(num, den), s.float(78.84375)), s.float(0.0), s.float(1.0))


comptime AAA_HDR_TONEMAP_MAX: Float32 = 65504.0


@always_inline
def _clamp_hdr_f32(v: Float32, lo: Float32 = Float32(0.0)) -> Float32:
    """Clamps linear HDR radiance into `[lo, 65504.0]`, mapping `+Inf -> 65504.0` and `-Inf/NaN -> lo`."""
    if not isfinite(v):
        return AAA_HDR_TONEMAP_MAX if v > Float32(0.0) else lo
    return max(lo, min(AAA_HDR_TONEMAP_MAX, v))


def _emit_agx_tonemap_linear(
    mut s: AaaSpirvModule,
    in_r: UInt32,
    in_g: UInt32,
    in_b: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Troy Sobotka Full 3-Stage Cinema AgX Transform returning linear display-referred `[0..1]` RGB
    (`Purkinje Shadow Desat -> Inset -> +5.5 EV Log2 Sigmoid -> t0=0.018 Shadow Toe -> Outset -> Chroma`)."""
    var r_pos = s.nclamp(in_r, s.float(1e-6), s.float(AAA_HDR_TONEMAP_MAX))
    var g_pos = s.nclamp(in_g, s.float(1e-6), s.float(AAA_HDR_TONEMAP_MAX))
    var b_pos = s.nclamp(in_b, s.float(1e-6), s.float(AAA_HDR_TONEMAP_MAX))

    # 0. Purkinje physiological scotopic/mesopic dark-shadow desaturation (`y_lin < 0.035`)
    # Eliminates oversaturated milky indigo/violet night shadows while preserving midtones & highlights!
    var y_lin = s.fma(r_pos, s.float(0.2126), s.fma(g_pos, s.float(0.7152), s.fmul(b_pos, s.float(0.0722))))
    var purk_t = s.nclamp(s.fmul(y_lin, s.float(1.0 / 0.035)), s.float(0.0), s.float(1.0))
    var purk_sm = s.fmul(purk_t, s.fmul(purk_t, s.fma(s.float(-2.0), purk_t, s.float(3.0))))
    var purk_sat = s.fma(s.float(0.62), purk_sm, s.float(0.38))
    var r0 = s.nmax(s.float(1e-6), s.fma(s.fsub(r_pos, y_lin), purk_sat, y_lin))
    var g0 = s.nmax(s.float(1e-6), s.fma(s.fsub(g_pos, y_lin), purk_sat, y_lin))
    var b0 = s.nmax(s.float(1e-6), s.fma(s.fsub(b_pos, y_lin), purk_sat, y_lin))

    # 1. AgX 3x3 inset matrix preventing pure-channel electric-blue / neon clipping
    var ir = s.fma(r0, s.float(0.84247906), s.fma(g0, s.float(0.07843360), s.fmul(b0, s.float(0.07922375))))
    var ig = s.fma(r0, s.float(0.04232824), s.fma(g0, s.float(0.87846864), s.fmul(b0, s.float(0.07916613))))
    var ib = s.fma(r0, s.float(0.04237565), s.fma(g0, s.float(0.07843360), s.fmul(b0, s.float(0.87914297))))

    # 2. Extended Log2 encoding [-12.47393 .. +5.52607 EV] (`18.0 EV` span = `+5.5 EV` white shoulder!)
    #    + 6-FMA Horner S-curve + CDL Power (`exp2(2.816 * log2)`) + Filmic Shadow Toe Crush (`t0 = 0.018`)
    var inv_18 = s.float(1.0 / 18.0)
    var bias_18 = s.float(12.47393 / 18.0)
    var lin_ch = List[UInt32]()
    for ch in [ir, ig, ib]:
        var lg = s.nclamp(
            s.fma(s.log2(s.nmax(s.float(1e-6), ch)), inv_18, bias_18),
            s.float(0.0),
            s.float(1.0),
        )
        var poly = s.fma(
            lg,
            s.fma(
                lg,
                s.fma(
                    lg,
                    s.fma(
                        lg,
                        s.fma(
                            lg,
                            s.fma(lg, s.float(15.5), s.float(-40.14)),
                            s.float(31.96),
                        ),
                        s.float(-6.868),
                    ),
                    s.float(0.4298),
                ),
                s.float(0.1191),
            ),
            s.float(-0.00232),
        )
        var sig = s.nclamp(poly, s.float(1e-6), s.float(1.0))
        var cdl_c = s.exp2(s.fmul(s.log2(sig), s.float(2.816)))
        # Smooth C2 rational toe: preserves dark gunmetal micro-gradient while holding deep cinema blacks
        var toe_num = s.fmul(cdl_c, s.fma(cdl_c, s.float(1.0093), s.float(0.0012 * 1.0093)))
        var toe_den = s.fadd(cdl_c, s.float(0.0105))
        var toe_c = s.fdiv(toe_num, toe_den)
        lin_ch.append(toe_c)

    # 3. Exact Inverse AgX 3x3 Outset Matrix (unit row sums preserve neutral D65 grey!) + Punchy Chroma Boost (1.24x)
    var lr = lin_ch[0]
    var lg_c = lin_ch[1]
    var lb = lin_ch[2]
    var or_c = s.fma(lr, s.float(1.1968790), s.fma(lg_c, s.float(-0.0980209), s.fmul(lb, s.float(-0.0988581))))
    var og_c = s.fma(lr, s.float(-0.0528969), s.fma(lg_c, s.float(1.1519031), s.fmul(lb, s.float(-0.0990062))))
    var ob_c = s.fma(lr, s.float(-0.0529716), s.fma(lg_c, s.float(-0.0980435), s.fmul(lb, s.float(1.1510151))))

    var luma = s.fma(or_c, s.float(0.2126), s.fma(og_c, s.float(0.7152), s.fmul(ob_c, s.float(0.0722))))
    var sat = s.fma(s.float(0.24), purk_sm, s.float(1.00))
    var sr = s.nclamp(s.fma(s.fsub(or_c, luma), sat, luma), s.float(0.0), s.float(1.0))
    var sg = s.nclamp(s.fma(s.fsub(og_c, luma), sat, luma), s.float(0.0), s.float(1.0))
    var sb = s.nclamp(s.fma(s.fsub(ob_c, luma), sat, luma), s.float(0.0), s.float(1.0))
    return (sr, sg, sb)


comptime AAA_TONEMAP_AGX: Int = 0
comptime AAA_TONEMAP_ACES: Int = 1
comptime AAA_TONEMAP_KHRONOS_PBR_NEUTRAL: Int = 2
comptime AAA_TONEMAP_LINEAR: Int = 3

comptime AAA_COLORBLIND_OFF: Int = 0
comptime AAA_COLORBLIND_PROTANOPIA: Int = 1
comptime AAA_COLORBLIND_DEUTERANOPIA: Int = 2
comptime AAA_COLORBLIND_TRITANOPIA: Int = 3

comptime AAA_GLOBALS_VFX_FLASH_WORD: Int = 3835
comptime AAA_GLOBALS_VFX_CHROMATIC_WORD: Int = 3836
comptime AAA_GLOBALS_VFX_RADIAL_BLUR_WORD: Int = 3837
comptime AAA_GLOBALS_VFX_SHOCKWAVE_WORD: Int = 3838


struct VfxPostFxParams(Copyable, ImplicitlyCopyable, Movable):
    """Per-frame post-process screen-FX & display accessibility parameters driven by VFX / settings."""
    var camera_shake: Float32
    var camera_punch: Float32
    var flash: Float32
    var vignette: Float32
    var chromatic: Float32
    var radial_blur: Float32
    var shockwave: Float32
    var tonemap_mode: Int
    var colorblind_mode: Int
    var colorblind_strength: Float32

    def __init__(out self):
        self.camera_shake = Float32(0.0)
        self.camera_punch = Float32(0.0)
        self.flash = Float32(0.0)
        self.vignette = Float32(0.0)
        self.chromatic = Float32(0.0)
        self.radial_blur = Float32(0.0)
        self.shockwave = Float32(0.0)
        self.tonemap_mode = AAA_TONEMAP_AGX
        self.colorblind_mode = AAA_COLORBLIND_OFF
        self.colorblind_strength = Float32(1.0)


def _emit_aces_tonemap_linear(
    mut s: AaaSpirvModule,
    in_r: UInt32,
    in_g: UInt32,
    in_b: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Stephen Hill fitted ACES AP1 RRT + ODT transform returning linear display-referred `[0..1]` RGB
    (clamps HDR input to `[0, 65504.0]` to prevent `+Inf / +Inf -> NaN`)."""
    var r0 = s.nclamp(in_r, s.float(0.0), s.float(AAA_HDR_TONEMAP_MAX))
    var g0 = s.nclamp(in_g, s.float(0.0), s.float(AAA_HDR_TONEMAP_MAX))
    var b0 = s.nclamp(in_b, s.float(0.0), s.float(AAA_HDR_TONEMAP_MAX))
    # sRGB (Rec.709) -> AP1 input matrix
    var ar = s.fma(r0, s.float(0.59719), s.fma(g0, s.float(0.35458), s.fmul(b0, s.float(0.04823))))
    var ag = s.fma(r0, s.float(0.07600), s.fma(g0, s.float(0.90834), s.fmul(b0, s.float(0.01566))))
    var ab = s.fma(r0, s.float(0.02840), s.fma(g0, s.float(0.13383), s.fmul(b0, s.float(0.83777))))
    var fit = List[UInt32]()
    for v in [ar, ag, ab]:
        var num = s.fsub(s.fmul(v, s.fadd(v, s.float(0.0245786))), s.float(0.000090537))
        var den = s.fadd(s.fmul(v, s.fma(v, s.float(0.983729), s.float(0.4329510))), s.float(0.238081))
        fit.append(s.fdiv(num, den))
    # AP1 -> linear Rec.709 output matrix
    var or_c = s.nclamp(
        s.fma(fit[0], s.float(1.60475), s.fma(fit[1], s.float(-0.53108), s.fmul(fit[2], s.float(-0.07367)))),
        s.float(0.0),
        s.float(1.0),
    )
    var og_c = s.nclamp(
        s.fma(fit[0], s.float(-0.10208), s.fma(fit[1], s.float(1.10813), s.fmul(fit[2], s.float(-0.00605)))),
        s.float(0.0),
        s.float(1.0),
    )
    var ob_c = s.nclamp(
        s.fma(fit[0], s.float(-0.00327), s.fma(fit[1], s.float(-0.07276), s.fmul(fit[2], s.float(1.07602)))),
        s.float(0.0),
        s.float(1.0),
    )
    return (or_c, og_c, ob_c)


def eval_aces_tonemap_cpu(rgb: Vec3) -> Vec3:
    """CPU reference for Stephen Hill ACES AP1 RRT+ODT tonemapper (clamps HDR inputs to `[0, 65504.0]`)."""
    var r0 = _clamp_hdr_f32(rgb.x)
    var g0 = _clamp_hdr_f32(rgb.y)
    var b0 = _clamp_hdr_f32(rgb.z)
    var ar = r0 * Float32(0.59719) + g0 * Float32(0.35458) + b0 * Float32(0.04823)
    var ag = r0 * Float32(0.07600) + g0 * Float32(0.90834) + b0 * Float32(0.01566)
    var ab = r0 * Float32(0.02840) + g0 * Float32(0.13383) + b0 * Float32(0.83777)
    var ap = [ar, ag, ab]
    var fit = Array[Float32, 3](fill=0.0)
    for k in range(3):
        var v = ap[k]
        fit[k] = (v * (v + Float32(0.0245786)) - Float32(0.000090537)) / (
            v * (Float32(0.983729) * v + Float32(0.4329510)) + Float32(0.238081)
        )
    var outs = [
        max(Float32(0.0), min(Float32(1.0), fit[0] * Float32(1.60475) - fit[1] * Float32(0.53108) - fit[2] * Float32(0.07367))),
        max(Float32(0.0), min(Float32(1.0), -fit[0] * Float32(0.10208) + fit[1] * Float32(1.10813) - fit[2] * Float32(0.00605))),
        max(Float32(0.0), min(Float32(1.0), -fit[0] * Float32(0.00327) - fit[1] * Float32(0.07276) + fit[2] * Float32(1.07602))),
    ]
    var out = Array[Float32, 3](fill=0.0)
    for k in range(3):
        var c = outs[k]
        out[k] = c * Float32(12.92) if c < Float32(0.0031308) else (Float32(1.055) * exp(log(c) / Float32(2.4)) - Float32(0.055))
    return Vec3(out[0], out[1], out[2])


def _emit_khronos_pbr_neutral_tonemap_linear(
    mut s: AaaSpirvModule,
    in_r: UInt32,
    in_g: UInt32,
    in_b: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Khronos glTF PBR Neutral hue-preserving tonemapper (`startCompression=0.76, desaturation=0.15`)
    returning linear display-referred `[0..1]` RGB (clamps HDR input to `[0, 65504.0]` to prevent `+Inf * 0 -> NaN`)."""
    var r0 = s.nclamp(in_r, s.float(0.0), s.float(AAA_HDR_TONEMAP_MAX))
    var g0 = s.nclamp(in_g, s.float(0.0), s.float(AAA_HDR_TONEMAP_MAX))
    var b0 = s.nclamp(in_b, s.float(0.0), s.float(AAA_HDR_TONEMAP_MAX))
    var x = s.nmin(r0, s.nmin(g0, b0))
    var off_low = s.fsub(x, s.fmul(s.float(6.25), s.fmul(x, x)))
    var offset = s.select_f(s.flt(x, s.float(0.08)), off_low, s.float(0.04))
    var cr = s.fvar(s.nmax(s.float(0.0), s.fsub(r0, offset)))
    var cg = s.fvar(s.nmax(s.float(0.0), s.fsub(g0, offset)))
    var cb = s.fvar(s.nmax(s.float(0.0), s.fsub(b0, offset)))
    var peak = s.nmax(s.load_f(cr), s.nmax(s.load_f(cg), s.load_f(cb)))
    s.begin_if(s.fge(peak, s.float(0.76)))
    var d_val = s.float(0.24)
    var new_peak = s.fsub(s.float(1.0), s.fdiv(s.fmul(d_val, d_val), s.fsub(s.fadd(peak, d_val), s.float(0.76))))
    var scale = s.fdiv(new_peak, s.nmax(s.float(1e-6), peak))
    var sr = s.fmul(s.load_f(cr), scale)
    var sg = s.fmul(s.load_f(cg), scale)
    var sb = s.fmul(s.load_f(cb), scale)
    var g_desat = s.fsub(s.float(1.0), s.fdiv(s.float(1.0), s.fma(s.float(0.15), s.fsub(peak, new_peak), s.float(1.0))))
    s.store(cr, s.fma(s.fsub(new_peak, sr), g_desat, sr))
    s.store(cg, s.fma(s.fsub(new_peak, sg), g_desat, sg))
    s.store(cb, s.fma(s.fsub(new_peak, sb), g_desat, sb))
    s.end_if()
    return (
        s.nclamp(s.load_f(cr), s.float(0.0), s.float(1.0)),
        s.nclamp(s.load_f(cg), s.float(0.0), s.float(1.0)),
        s.nclamp(s.load_f(cb), s.float(0.0), s.float(1.0)),
    )


def eval_khronos_pbr_neutral_tonemap_cpu(rgb: Vec3) -> Vec3:
    """CPU reference for Khronos glTF PBR Neutral tonemapper (clamps HDR inputs to `[0, 65504.0]`)."""
    var r0 = _clamp_hdr_f32(rgb.x)
    var g0 = _clamp_hdr_f32(rgb.y)
    var b0 = _clamp_hdr_f32(rgb.z)
    var x = min(r0, min(g0, b0))
    var offset = (x - Float32(6.25) * x * x) if x < Float32(0.08) else Float32(0.04)
    var cr = max(Float32(0.0), r0 - offset)
    var cg = max(Float32(0.0), g0 - offset)
    var cb = max(Float32(0.0), b0 - offset)
    var peak = max(cr, max(cg, cb))
    if peak >= Float32(0.76):
        var d = Float32(0.24)
        var new_peak = Float32(1.0) - (d * d) / (peak + d - Float32(0.76))
        var sc = new_peak / max(Float32(1e-6), peak)
        cr *= sc
        cg *= sc
        cb *= sc
        var g = Float32(1.0) - Float32(1.0) / (Float32(0.15) * (peak - new_peak) + Float32(1.0))
        cr = cr + (new_peak - cr) * g
        cg = cg + (new_peak - cg) * g
        cb = cb + (new_peak - cb) * g
    var outs = [max(Float32(0.0), min(Float32(1.0), cr)), max(Float32(0.0), min(Float32(1.0), cg)), max(Float32(0.0), min(Float32(1.0), cb))]
    var out = Array[Float32, 3](fill=0.0)
    for k in range(3):
        var c = outs[k]
        out[k] = c * Float32(12.92) if c < Float32(0.0031308) else (Float32(1.055) * exp(log(c) / Float32(2.4)) - Float32(0.055))
    return Vec3(out[0], out[1], out[2])


def _emit_selected_tonemap_linear(
    mut s: AaaSpirvModule,
    tm_mode: UInt32,
    in_r: UInt32,
    in_g: UInt32,
    in_b: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Dispatches selectable display tonemapper returning linear display-referred `[0..1]` RGB
    (so linear-light colorblind daltonization runs strictly BEFORE `_emit_srgb_oetf`):
    `0=AgX`, `1=ACES`, `2=KhronosPbrNeutral`, `3=Linear`."""
    var out_r = s.fvar(s.float(0.0))
    var out_g = s.fvar(s.float(0.0))
    var out_b = s.fvar(s.float(0.0))
    s.begin_if(s.ieq(tm_mode, s.uint(UInt32(AAA_TONEMAP_ACES))))
    var ac = _emit_aces_tonemap_linear(s, in_r, in_g, in_b)
    s.store(out_r, ac[0]); s.store(out_g, ac[1]); s.store(out_b, ac[2])
    s.begin_else()
    s.begin_if(s.ieq(tm_mode, s.uint(UInt32(AAA_TONEMAP_KHRONOS_PBR_NEUTRAL))))
    var kn = _emit_khronos_pbr_neutral_tonemap_linear(s, in_r, in_g, in_b)
    s.store(out_r, kn[0]); s.store(out_g, kn[1]); s.store(out_b, kn[2])
    s.begin_else()
    s.begin_if(s.ieq(tm_mode, s.uint(UInt32(AAA_TONEMAP_LINEAR))))
    s.store(out_r, s.nclamp(in_r, s.float(0.0), s.float(1.0)))
    s.store(out_g, s.nclamp(in_g, s.float(0.0), s.float(1.0)))
    s.store(out_b, s.nclamp(in_b, s.float(0.0), s.float(1.0)))
    s.begin_else()
    var agx = _emit_agx_tonemap_linear(s, in_r, in_g, in_b)
    s.store(out_r, agx[0]); s.store(out_g, agx[1]); s.store(out_b, agx[2])
    s.end_if()
    s.end_if()
    s.end_if()
    return (s.load_f(out_r), s.load_f(out_g), s.load_f(out_b))


def _emit_colorblind_daltonize(
    mut s: AaaSpirvModule,
    cb_mode: UInt32,
    cb_strength: UInt32,
    in_r: UInt32,
    in_g: UInt32,
    in_b: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """GPU linear-light LMS Daltonization (`0=Off, 1=Protanopia, 2=Deuteranopia, 3=Tritanopia`).
    Operates strictly in linear Rec.709 light BEFORE `_emit_srgb_oetf`, matching `eval_colorblind_daltonize_cpu`.
    Complete no-op when `cb_mode == 0` or `cb_strength <= 0.0001`."""
    var out_r = s.fvar(in_r)
    var out_g = s.fvar(in_g)
    var out_b = s.fvar(in_b)
    var eff_str = s.nclamp(cb_strength, s.float(0.0), s.float(1.0))
    var active_cb = s.logical_and(s.ine(cb_mode, s.uint(UInt32(AAA_COLORBLIND_OFF))), s.fgt(eff_str, s.float(0.0001)))
    s.begin_if(active_cb)
    # Normalized Hunt-Pointer-Estevez linear Rec.709 RGB -> LMS
    var l_v = s.fma(in_r, s.float(0.31399022), s.fma(in_g, s.float(0.63951294), s.fmul(in_b, s.float(0.04649755))))
    var m_v = s.fma(in_r, s.float(0.15537241), s.fma(in_g, s.float(0.75789446), s.fmul(in_b, s.float(0.08670142))))
    var s_v = s.fma(in_r, s.float(0.01775239), s.fma(in_g, s.float(0.10944209), s.fmul(in_b, s.float(0.87256922))))

    var sim_l = s.fvar(l_v)
    var sim_m = s.fvar(m_v)
    var sim_s = s.fvar(s_v)
    var is_protan = s.ieq(cb_mode, s.uint(UInt32(AAA_COLORBLIND_PROTANOPIA)))
    var is_deutan = s.ieq(cb_mode, s.uint(UInt32(AAA_COLORBLIND_DEUTERANOPIA)))
    s.begin_if(is_protan)
    s.store(sim_l, s.fma(m_v, s.float(1.05118294), s.fmul(s_v, s.float(-0.05116099))))
    s.begin_else()
    s.begin_if(is_deutan)
    s.store(sim_m, s.fma(l_v, s.float(0.9513092), s.fmul(s_v, s.float(0.04866992))))
    s.begin_else()
    # Tritanopia (`mode == 3`)
    s.store(sim_s, s.fma(l_v, s.float(-0.86744736), s.fmul(m_v, s.float(1.86727089))))
    s.end_if()
    s.end_if()

    var sl = s.load_f(sim_l); var sm = s.load_f(sim_m); var ss = s.load_f(sim_s)
    # Inverse LMS -> linear Rec.709 RGB
    var sr = s.fma(sl, s.float(5.47221206), s.fma(sm, s.float(-4.64196010), s.fmul(ss, s.float(0.16963708))))
    var sg = s.fma(sl, s.float(-1.12524190), s.fma(sm, s.float(2.29317094), s.fmul(ss, s.float(-0.16789520))))
    var sb = s.fma(sl, s.float(0.02980165), s.fma(sm, s.float(-0.19318073), s.fmul(ss, s.float(1.16364789))))

    var err_r = s.fsub(in_r, sr)
    var err_g = s.fsub(in_g, sg)
    var err_b = s.fsub(in_b, sb)

    var is_tritan = s.ieq(cb_mode, s.uint(UInt32(AAA_COLORBLIND_TRITANOPIA)))
    var corr_r = s.select_f(is_tritan, s.fma(err_b, s.float(0.7), err_r), s.float(0.0))
    var corr_g = s.select_f(is_tritan, s.fma(err_b, s.float(0.7), err_g), s.fma(err_r, s.float(0.7), err_g))
    var corr_b = s.select_f(is_tritan, s.float(0.0), s.fma(err_r, s.float(0.7), err_b))

    s.store(out_r, s.nclamp(s.fma(corr_r, eff_str, in_r), s.float(0.0), s.float(1.0)))
    s.store(out_g, s.nclamp(s.fma(corr_g, eff_str, in_g), s.float(0.0), s.float(1.0)))
    s.store(out_b, s.nclamp(s.fma(corr_b, eff_str, in_b), s.float(0.0), s.float(1.0)))
    s.end_if()
    return (s.load_f(out_r), s.load_f(out_g), s.load_f(out_b))


def eval_colorblind_daltonize_cpu(rgb: Vec3, mode: Int, strength: Float32 = Float32(1.0)) -> Vec3:
    """CPU reference for linear-light LMS Daltonization (`0=Off, 1=Protanopia, 2=Deuteranopia, 3=Tritanopia`).
    Input and output are linear Rec.709 RGB `[0..1]`, matching GPU `_emit_colorblind_daltonize` before `_emit_srgb_oetf`."""
    var eff = max(Float32(0.0), min(Float32(1.0), strength))
    if mode == AAA_COLORBLIND_OFF or eff <= Float32(0.0001):
        return rgb
    var r_in = max(Float32(0.0), min(Float32(1.0), rgb.x))
    var g_in = max(Float32(0.0), min(Float32(1.0), rgb.y))
    var b_in = max(Float32(0.0), min(Float32(1.0), rgb.z))
    var l_v = r_in * Float32(0.31399022) + g_in * Float32(0.63951294) + b_in * Float32(0.04649755)
    var m_v = r_in * Float32(0.15537241) + g_in * Float32(0.75789446) + b_in * Float32(0.08670142)
    var s_v = r_in * Float32(0.01775239) + g_in * Float32(0.10944209) + b_in * Float32(0.87256922)
    var sl = l_v
    var sm = m_v
    var ss = s_v
    if mode == AAA_COLORBLIND_PROTANOPIA:
        sl = m_v * Float32(1.05118294) - s_v * Float32(0.05116099)
    elif mode == AAA_COLORBLIND_DEUTERANOPIA:
        sm = l_v * Float32(0.9513092) + s_v * Float32(0.04866992)
    else:
        ss = -l_v * Float32(0.86744736) + m_v * Float32(1.86727089)
    var sr = sl * Float32(5.47221206) - sm * Float32(4.64196010) + ss * Float32(0.16963708)
    var sg = -sl * Float32(1.12524190) + sm * Float32(2.29317094) - ss * Float32(0.16789520)
    var sb = sl * Float32(0.02980165) - sm * Float32(0.19318073) + ss * Float32(1.16364789)
    var er = r_in - sr
    var eg = g_in - sg
    var eb = b_in - sb
    var cr = (er + eb * Float32(0.7)) if mode == AAA_COLORBLIND_TRITANOPIA else Float32(0.0)
    var cg = (eg + eb * Float32(0.7)) if mode == AAA_COLORBLIND_TRITANOPIA else (eg + er * Float32(0.7))
    var cb = Float32(0.0) if mode == AAA_COLORBLIND_TRITANOPIA else (eb + er * Float32(0.7))
    return Vec3(
        max(Float32(0.0), min(Float32(1.0), r_in + cr * eff)),
        max(Float32(0.0), min(Float32(1.0), g_in + cg * eff)),
        max(Float32(0.0), min(Float32(1.0), b_in + cb * eff)),
    )


def _emit_vfx_screen_fx(
    mut s: AaaSpirvModule,
    b_globals: UInt32,
    b_hdr: UInt32,
    dst_w: UInt32,
    dst_h: UInt32,
    uv_u: UInt32,
    uv_v: UInt32,
    base_r: UInt32,
    base_g: UInt32,
    base_b: UInt32,
    fin_r: UInt32,
    fin_g: UInt32,
    fin_b: UInt32,
):
    """Applies live `VfxScreenStateResource` impulses (`flash`, `chromatic`, `radial_blur`, `shockwave`)
    from `b_globals[3835..3838]` while preserving any upstream bloom/bokeh delta (`fin - base`).
    Completely skipped (zero extra memory reads) when all impulses are 0."""
    var vfx_flash = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_VFX_FLASH_WORD)))
    var vfx_chrom = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_VFX_CHROMATIC_WORD)))
    var vfx_rblur = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_VFX_RADIAL_BLUR_WORD)))
    var vfx_shock = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_VFX_SHOCKWAVE_WORD)))
    var any_warp = s.fgt(s.nmax(vfx_chrom, s.nmax(vfx_rblur, vfx_shock)), s.float(0.0005))
    s.begin_if(any_warp)
    # Preserve upstream bloom / raindrop bokeh delta (`fin - base`) across warp/chromatic/radial-blur!
    var delta_r = s.fsub(s.load_f(fin_r), base_r)
    var delta_g = s.fsub(s.load_f(fin_g), base_g)
    var delta_b = s.fsub(s.load_f(fin_b), base_b)
    var f_dw = s.float_from_uint(dst_w)
    var f_dh = s.float_from_uint(dst_h)
    var dx_c = s.fsub(uv_u, s.float(0.5))
    var dy_c = s.fsub(uv_v, s.float(0.5))
    var dist = s.fsqrt(s.nmax(s.float(1e-6), s.fma(dx_c, dx_c, s.fmul(dy_c, dy_c))))
    var inv_d = s.fdiv(s.float(1.0), dist)
    var dir_x = s.fmul(dx_c, inv_d)
    var dir_y = s.fmul(dy_c, inv_d)
    var time_v = s.load_float(b_globals, s.uint(123))
    var sw_amp = s.fmul(
        s.fmul(s.fsin(s.fsub(s.fmul(dist, s.float(30.0)), s.fmul(time_v, s.float(14.0)))), vfx_shock),
        s.fmul(s.float(0.014), s.exp2(s.fmul(dist, s.float(-4.328)))),
    )
    var ca_amp = s.fmul(vfx_chrom, s.fmul(dist, s.float(0.012)))
    var rb_amp = s.fmul(vfx_rblur, s.fmul(dist, s.float(0.020)))

    var ur = s.nclamp(s.fma(dir_x, s.fadd(sw_amp, ca_amp), uv_u), s.float(0.0), s.float(0.9999))
    var vr = s.nclamp(s.fma(dir_y, s.fadd(sw_amp, ca_amp), uv_v), s.float(0.0), s.float(0.9999))
    var ug = s.nclamp(s.fma(dir_x, sw_amp, uv_u), s.float(0.0), s.float(0.9999))
    var vg = s.nclamp(s.fma(dir_y, sw_amp, uv_v), s.float(0.0), s.float(0.9999))
    var ub = s.nclamp(s.fma(dir_x, s.fsub(sw_amp, ca_amp), uv_u), s.float(0.0), s.float(0.9999))
    var vb = s.nclamp(s.fma(dir_y, s.fsub(sw_amp, ca_amp), uv_v), s.float(0.0), s.float(0.9999))

    var rx_u = s.umin(s.isub(dst_w, s.uint(1)), s.saturate_uint(s.fmul(ur, f_dw)))
    var ry_u = s.umin(s.isub(dst_h, s.uint(1)), s.saturate_uint(s.fmul(vr, f_dh)))
    var gx_u = s.umin(s.isub(dst_w, s.uint(1)), s.saturate_uint(s.fmul(ug, f_dw)))
    var gy_u = s.umin(s.isub(dst_h, s.uint(1)), s.saturate_uint(s.fmul(vg, f_dh)))
    var bx_u = s.umin(s.isub(dst_w, s.uint(1)), s.saturate_uint(s.fmul(ub, f_dw)))
    var by_u = s.umin(s.isub(dst_h, s.uint(1)), s.saturate_uint(s.fmul(vb, f_dh)))

    var pr_i = s.imul(s.iadd(s.imul(ry_u, dst_w), rx_u), s.uint(8))
    var pg_i = s.imul(s.iadd(s.imul(gy_u, dst_w), gx_u), s.uint(8))
    var pb_i = s.imul(s.iadd(s.imul(by_u, dst_w), bx_u), s.uint(8))
    var sr = s.load_float(b_hdr, pr_i)
    var sg = s.load_float(b_hdr, s.iadd(pg_i, s.uint(1)))
    var sb = s.load_float(b_hdr, s.iadd(pb_i, s.uint(2)))

    s.begin_if(s.fgt(vfx_rblur, s.float(0.0005)))
    var u_in = s.nclamp(s.fsub(uv_u, s.fmul(dir_x, rb_amp)), s.float(0.0), s.float(0.9999))
    var v_in = s.nclamp(s.fsub(uv_v, s.fmul(dir_y, rb_amp)), s.float(0.0), s.float(0.9999))
    var ix_u = s.umin(s.isub(dst_w, s.uint(1)), s.saturate_uint(s.fmul(u_in, f_dw)))
    var iy_u = s.umin(s.isub(dst_h, s.uint(1)), s.saturate_uint(s.fmul(v_in, f_dh)))
    var pi_i = s.imul(s.iadd(s.imul(iy_u, dst_w), ix_u), s.uint(8))
    var rb_w = s.nclamp(s.fmul(vfx_rblur, s.float(0.55)), s.float(0.0), s.float(0.65))
    var br = s.fma(s.fsub(s.load_float(b_hdr, pi_i), sr), rb_w, sr)
    var bg = s.fma(s.fsub(s.load_float(b_hdr, s.iadd(pi_i, s.uint(1))), sg), rb_w, sg)
    var bb = s.fma(s.fsub(s.load_float(b_hdr, s.iadd(pi_i, s.uint(2))), sb), rb_w, sb)
    s.store(fin_r, s.nmax(s.float(0.0), s.fadd(br, delta_r)))
    s.store(fin_g, s.nmax(s.float(0.0), s.fadd(bg, delta_g)))
    s.store(fin_b, s.nmax(s.float(0.0), s.fadd(bb, delta_b)))
    s.begin_else()
    s.store(fin_r, s.nmax(s.float(0.0), s.fadd(sr, delta_r)))
    s.store(fin_g, s.nmax(s.float(0.0), s.fadd(sg, delta_g)))
    s.store(fin_b, s.nmax(s.float(0.0), s.fadd(sb, delta_b)))
    s.end_if()
    s.end_if()

    s.begin_if(s.fgt(vfx_flash, s.float(0.0005)))
    var fl_add = s.fmul(vfx_flash, s.float(1.65))
    s.store(fin_r, s.fadd(s.load_f(fin_r), fl_add))
    s.store(fin_g, s.fadd(s.load_f(fin_g), fl_add))
    s.store(fin_b, s.fadd(s.load_f(fin_b), fl_add))
    s.end_if()


def eval_agx_tonemap_cpu(rgb: Vec3) -> Vec3:
    """CPU reference for Cinema AgX (`Purkinje Desat -> Inset -> +5.5 EV Shoulder -> t0=0.018 Toe -> Outset -> sRGB`)."""
    var rp = _clamp_hdr_f32(rgb.x, Float32(1e-6))
    var gp = _clamp_hdr_f32(rgb.y, Float32(1e-6))
    var bp = _clamp_hdr_f32(rgb.z, Float32(1e-6))
    var y_lin = rp * Float32(0.2126) + gp * Float32(0.7152) + bp * Float32(0.0722)
    var pt = max(Float32(0.0), min(Float32(1.0), y_lin / Float32(0.035)))
    var psm = pt * pt * (Float32(3.0) - Float32(2.0) * pt)
    var psat = Float32(0.38) + Float32(0.62) * psm
    var r0 = max(Float32(1e-6), y_lin + (rp - y_lin) * psat)
    var g0 = max(Float32(1e-6), y_lin + (gp - y_lin) * psat)
    var b0 = max(Float32(1e-6), y_lin + (bp - y_lin) * psat)

    var ir = r0 * Float32(0.84247906) + g0 * Float32(0.07843360) + b0 * Float32(0.07922375)
    var ig = r0 * Float32(0.04232824) + g0 * Float32(0.87846864) + b0 * Float32(0.07916613)
    var ib = r0 * Float32(0.04237565) + g0 * Float32(0.07843360) + b0 * Float32(0.87914297)

    var lin = Array[Float32, 3](fill=0.0)
    var ins = [ir, ig, ib]
    for k in range(3):
        var lg = max(Float32(0.0), min(Float32(1.0), (log2(max(Float32(1e-6), ins[k])) + Float32(12.47393)) / Float32(18.0)))
        var x2 = lg * lg
        var x4 = x2 * x2
        var poly = (
            Float32(15.5) * x4 * x2
            - Float32(40.14) * x4 * lg
            + Float32(31.96) * x4
            - Float32(6.868) * x2 * lg
            + Float32(0.4298) * x2
            + Float32(0.1191) * lg
            - Float32(0.00232)
        )
        var sig = max(Float32(1e-6), min(Float32(1.0), poly))
        var cdl_c = exp(log(sig) * Float32(2.816))
        lin[k] = ((cdl_c * (cdl_c + Float32(0.0012))) / (cdl_c + Float32(0.0105))) * Float32(1.0093)

    var or_c = lin[0] * Float32(1.1968790) + lin[1] * Float32(-0.0980209) + lin[2] * Float32(-0.0988581)
    var og_c = lin[0] * Float32(-0.0528969) + lin[1] * Float32(1.1519031) + lin[2] * Float32(-0.0990062)
    var ob_c = lin[0] * Float32(-0.0529716) + lin[1] * Float32(-0.0980435) + lin[2] * Float32(1.1510151)
    var luma = or_c * Float32(0.2126) + og_c * Float32(0.7152) + ob_c * Float32(0.0722)
    var sat = Float32(1.00) + Float32(0.24) * psm
    var out = Array[Float32, 3](fill=0.0)
    var outs = [luma + (or_c - luma) * sat, luma + (og_c - luma) * sat, luma + (ob_c - luma) * sat]
    for k in range(3):
        var c = max(Float32(0.0), min(Float32(1.0), outs[k]))
        out[k] = c * Float32(12.92) if c < Float32(0.0031308) else (Float32(1.055) * exp(log(c) / Float32(2.4)) - Float32(0.055))
    return Vec3(out[0], out[1], out[2])



def _emit_display_grade(
    mut s: AaaSpirvModule, r: UInt32, g: UInt32, b: UInt32, sat_delta: UInt32, contrast_delta: UInt32
) -> Tuple[UInt32, UInt32, UInt32]:
    """GPU twin of `eval_display_grade_cpu`: saturation then contrast on display-encoded [0, 1] color.

    The deltas are (amount - 1), so an all-zero push block is the identity grade.
    """
    var sat = s.nmax(s.float(0.0), s.fadd(s.float(1.0), sat_delta))
    var con = s.nmax(s.float(0.0), s.fadd(s.float(1.0), contrast_delta))
    var luma = s.fma(r, s.float(0.2126), s.fma(g, s.float(0.7152), s.fmul(b, s.float(0.0722))))
    var out = List[UInt32]()
    for ch in [r, g, b]:
        var sc = s.fma(s.fsub(ch, luma), sat, luma)
        out.append(s.nclamp(s.fma(s.fsub(sc, s.float(0.5)), con, s.float(0.5)), s.float(0.0), s.float(1.0)))
    return (out[0], out[1], out[2])


def eval_display_grade_cpu(rgb: Vec3, saturation: Float32, contrast: Float32) -> Vec3:
    """The display grade on display-encoded [0, 1] color: saturation around Rec.709 luma, then
    contrast around mid-grey 0.5; 1.0 and 1.0 leave the color unchanged."""
    if not (
        isfinite(rgb.x)
        and isfinite(rgb.y)
        and isfinite(rgb.z)
        and isfinite(saturation)
        and isfinite(contrast)
    ):
        return Vec3(0.0, 0.0, 0.0)
    var sat = max(Float32(0.0), saturation)
    var con = max(Float32(0.0), contrast)
    var luma = rgb.x * Float32(0.2126) + rgb.y * Float32(0.7152) + rgb.z * Float32(0.0722)
    var ch = [rgb.x, rgb.y, rgb.z]
    for k in range(3):
        var sc = luma + (ch[k] - luma) * sat
        ch[k] = max(Float32(0.0), min(Float32(1.0), Float32(0.5) + (sc - Float32(0.5)) * con))
    return Vec3(ch[0], ch[1], ch[2])


# ============================================================================
# 4. `180°` Tile-Max Shutter Motion Blur & Cinema Display Grading
# ============================================================================


def aaa_motion_blur_shader() -> List[UInt32]:
    """Tile-Max `180°` Rotary-Shutter Camera & Per-Object Motion Blur (`group = 8 x 8` = 2 Blackwell warps).
      - `8 x 8` LDS `atomic_umax_workgroup_u32` Tile-Max `< 0.75 px` uniform early-out
      - 9-Tap Jimenez Soft-Z Bilateral Gather preserving razor-sharp foreground player vehicles!
    Push[0]=out_w, Push[1]=out_h, Push[2]=src_copy_off (in `b_post`, 8 words/px),
    Push[3]=shutter_scale (`0.5` = `180°`), Push[4]=max_blur_px (`24.0`).
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)
    var lds_vmax = s.workgroup_array_u32(1)

    var lx = s.local_axis(0)
    var ly = s.local_axis(1)
    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var src_copy_off = s.push_word(2)
    var shutter_scale = s.nclamp(s.push_float(3), s.float(0.0), s.float(2.0))
    var max_blur_px = s.nmax(s.float(1.0), s.push_float(4))

    s.begin_if(s.logical_and(s.ieq(lx, s.uint(0)), s.ieq(ly, s.uint(0))))
    s.store_workgroup_u32(lds_vmax[0], lds_vmax[1], s.uint(0), s.uint(0))
    s.end_if()
    s.workgroup_barrier()

    var in_bounds = s.logical_and(s.ult(px, w_u), s.ult(py, h_u))
    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var c_vx = s.fvar(s.float(0.0))
    var c_vy = s.fvar(s.float(0.0))
    var c_vlen = s.fvar(s.float(0.0))
    var c_z_var = s.fvar(s.float(1000.0))
    var c_r_var = s.fvar(s.float(0.0))
    var c_g_var = s.fvar(s.float(0.0))
    var c_b_var = s.fvar(s.float(0.0))

    s.begin_if(in_bounds)
    var c_base = s.iadd(src_copy_off, s.imul(s.iadd(s.imul(py, w_u), px), s.uint(8)))
    s.store(c_r_var, s.load_float(b_post, c_base))
    s.store(c_g_var, s.load_float(b_post, s.iadd(c_base, s.uint(1))))
    s.store(c_b_var, s.load_float(b_post, s.iadd(c_base, s.uint(2))))
    s.store(c_z_var, s.load_float(b_post, s.iadd(c_base, s.uint(3))))
    var vu = s.load_float(b_post, s.iadd(c_base, s.uint(4)))
    var vv = s.load_float(b_post, s.iadd(c_base, s.uint(5)))
    var vx_raw = s.fmul(s.fmul(vu, fw), shutter_scale)
    var vy_raw = s.fmul(s.fmul(vv, fh), shutter_scale)
    var vl_raw = s.fsqrt(s.fma(vx_raw, vx_raw, s.fmul(vy_raw, vy_raw)))
    var vl_clamped = s.nmin(max_blur_px, vl_raw)
    var v_scale = s.fdiv(vl_clamped, s.nmax(s.float(1e-4), vl_raw))
    s.store(c_vx, s.fmul(vx_raw, v_scale))
    s.store(c_vy, s.fmul(vy_raw, v_scale))
    s.store(c_vlen, vl_clamped)
    _ = s.atomic_umax_workgroup_u32(lds_vmax[0], lds_vmax[1], s.uint(0), s.bitcast_uint(vl_clamped))
    s.end_if()
    s.workgroup_barrier()

    var tile_max_vel = s.bitcast_float(s.load_workgroup_u32(lds_vmax[0], lds_vmax[1], s.uint(0)))
    s.return_if(s.logical_or(s.logical_not(in_bounds), s.flt(tile_max_vel, s.float(0.75))))

    var dom_vx = s.fvar(s.load_f(c_vx))
    var dom_vy = s.fvar(s.load_f(c_vy))
    var dom_vl = s.fvar(s.load_f(c_vlen))
    var fpx = s.float_from_uint(px)
    var fpy = s.float_from_uint(py)

    # 4-way dominant neighbor velocity probe (`±4 px`) for smooth moving-silhouette spread
    for d_pair in [(-4, 0), (4, 0), (0, -4), (0, 4)]:
        var nx_u = s.umin(s.isub(w_u, s.uint(1)), s.saturate_uint(s.nmax(s.float(0.0), s.fadd(fpx, s.float(Float32(d_pair[0]))))))
        var ny_u = s.umin(s.isub(h_u, s.uint(1)), s.saturate_uint(s.nmax(s.float(0.0), s.fadd(fpy, s.float(Float32(d_pair[1]))))))
        var nb_off = s.iadd(src_copy_off, s.imul(s.iadd(s.imul(ny_u, w_u), nx_u), s.uint(8)))
        var nvu = s.load_float(b_post, s.iadd(nb_off, s.uint(4)))
        var nvv = s.load_float(b_post, s.iadd(nb_off, s.uint(5)))
        var nvx_r = s.fmul(s.fmul(nvu, fw), shutter_scale)
        var nvy_r = s.fmul(s.fmul(nvv, fh), shutter_scale)
        var nvl_r = s.fsqrt(s.fma(nvx_r, nvx_r, s.fmul(nvy_r, nvy_r)))
        var nvl_c = s.nmin(max_blur_px, nvl_r)
        s.begin_if(s.fgt(nvl_c, s.load_f(dom_vl)))
        var n_sc = s.fdiv(nvl_c, s.nmax(s.float(1e-4), nvl_r))
        s.store(dom_vl, nvl_c)
        s.store(dom_vx, s.fmul(nvx_r, n_sc))
        s.store(dom_vy, s.fmul(nvy_r, n_sc))
        s.end_if()

    var dv_len = s.load_f(dom_vl)
    s.return_if(s.flt(dv_len, s.float(0.75)))

    var dv_x = s.load_f(dom_vx)
    var dv_y = s.load_f(dom_vy)
    var center_vl = s.load_f(c_vlen)
    var center_z = s.nmax(s.float(0.05), s.load_f(c_z_var))
    var acc_r = s.fvar(s.load_f(c_r_var))
    var acc_g = s.fvar(s.load_f(c_g_var))
    var acc_b = s.fvar(s.load_f(c_b_var))
    var acc_w = s.fvar(s.float(1.0))

    # 9-Tap IGN-Stratified Bilinear Jimenez Soft-Z Gather (`t in -4..4`, zero discrete 9-copy ghost banding!)
    var frame_mb = s.float_from_uint(s.bit_and(s.load_word(b_globals, s.uint(100)), s.uint(63)))
    var ign_mb = s.fract(
        s.fmul(
            s.float(52.9829189),
            s.fract(s.fma(fpx, s.float(0.06711056), s.fma(fpy, s.float(0.00583715), s.fmul(frame_mb, s.float(0.38196601))))),
        )
    )
    var jit_mb = s.fmul(s.fsub(ign_mb, s.float(0.5)), s.float(0.85))
    var max_fx = s.nmax(s.float(0.0), s.fsub(fw, s.float(1.0)))
    var max_fy = s.nmax(s.float(0.0), s.fsub(fh, s.float(1.0)))

    for tap_i in [-4, -3, -2, -1, 1, 2, 3, 4]:
        var frac_v = s.fmul(s.fadd(s.float(Float32(tap_i)), jit_mb), s.float(0.11111111))
        var abs_frac_v = s.fabs(frac_v)
        var sx_f = s.nclamp(s.fma(dv_x, frac_v, fpx), s.float(0.0), max_fx)
        var sy_f = s.nclamp(s.fma(dv_y, frac_v, fpy), s.float(0.0), max_fy)

        # Bilinear RGB fetch at `(sx_f, sy_f)` + nearest depth/velocity Soft-Z classification
        var bx0 = s.umin(s.isub(w_u, s.uint(1)), s.saturate_uint(s.ffloor(sx_f)))
        var by0 = s.umin(s.isub(h_u, s.uint(1)), s.saturate_uint(s.ffloor(sy_f)))
        var bx1 = s.umin(s.isub(w_u, s.uint(1)), s.iadd(bx0, s.uint(1)))
        var by1 = s.umin(s.isub(h_u, s.uint(1)), s.iadd(by0, s.uint(1)))
        var btx = s.nclamp(s.fsub(sx_f, s.float_from_uint(bx0)), s.float(0.0), s.float(1.0))
        var bty = s.nclamp(s.fsub(sy_f, s.float_from_uint(by0)), s.float(0.0), s.float(1.0))
        var bomx = s.fsub(s.float(1.0), btx)
        var bomy = s.fsub(s.float(1.0), bty)
        var bw00 = s.fmul(bomx, bomy); var bw10 = s.fmul(btx, bomy)
        var bw01 = s.fmul(bomx, bty); var bw11 = s.fmul(btx, bty)

        var o00 = s.iadd(src_copy_off, s.imul(s.iadd(s.imul(by0, w_u), bx0), s.uint(8)))
        var o10 = s.iadd(src_copy_off, s.imul(s.iadd(s.imul(by0, w_u), bx1), s.uint(8)))
        var o01 = s.iadd(src_copy_off, s.imul(s.iadd(s.imul(by1, w_u), bx0), s.uint(8)))
        var o11 = s.iadd(src_copy_off, s.imul(s.iadd(s.imul(by1, w_u), bx1), s.uint(8)))

        var s_r = s.fma(s.load_float(b_post, o00), bw00, s.fma(s.load_float(b_post, o10), bw10, s.fma(s.load_float(b_post, o01), bw01, s.fmul(s.load_float(b_post, o11), bw11))))
        var s_g = s.fma(s.load_float(b_post, s.iadd(o00, s.uint(1))), bw00, s.fma(s.load_float(b_post, s.iadd(o10, s.uint(1))), bw10, s.fma(s.load_float(b_post, s.iadd(o01, s.uint(1))), bw01, s.fmul(s.load_float(b_post, s.iadd(o11, s.uint(1))), bw11))))
        var s_b = s.fma(s.load_float(b_post, s.iadd(o00, s.uint(2))), bw00, s.fma(s.load_float(b_post, s.iadd(o10, s.uint(2))), bw10, s.fma(s.load_float(b_post, s.iadd(o01, s.uint(2))), bw01, s.fmul(s.load_float(b_post, s.iadd(o11, s.uint(2))), bw11))))

        var sx_u = s.umin(s.isub(w_u, s.uint(1)), s.saturate_uint(s.fadd(sx_f, s.float(0.5))))
        var sy_u = s.umin(s.isub(h_u, s.uint(1)), s.saturate_uint(s.fadd(sy_f, s.float(0.5))))
        var s_off = s.iadd(src_copy_off, s.imul(s.iadd(s.imul(sy_u, w_u), sx_u), s.uint(8)))
        var s_z = s.nmax(s.float(0.05), s.load_float(b_post, s.iadd(s_off, s.uint(3))))
        var s_vu = s.load_float(b_post, s.iadd(s_off, s.uint(4)))
        var s_vv = s.load_float(b_post, s.iadd(s_off, s.uint(5)))
        var s_vx = s.fmul(s.fmul(s_vu, fw), shutter_scale)
        var s_vy = s.fmul(s.fmul(s_vv, fh), shutter_scale)
        var s_vl = s.nmin(max_blur_px, s.fsqrt(s.fma(s_vx, s_vx, s.fmul(s_vy, s_vy))))

        var dist_px = s.nmax(s.float(0.25), s.fmul(dv_len, abs_frac_v))
        var spread_c = s.nclamp(s.fadd(s.fsub(center_vl, dist_px), s.float(1.0)), s.float(0.0), s.float(1.0))
        var spread_s = s.nclamp(s.fadd(s.fsub(s_vl, dist_px), s.float(1.0)), s.float(0.0), s.float(1.0))

        var z_scale = s.fdiv(s.float(2.0), s.nmax(s.float(0.20), s.nmin(center_z, s.nmin(s_z, s.float(80.0)))))
        var fg = s.nclamp(s.fma(s.fsub(center_z, s_z), z_scale, s.float(1.0)), s.float(0.0), s.float(1.0))
        var bg = s.nclamp(s.fma(s.fsub(s_z, center_z), z_scale, s.float(1.0)), s.float(0.0), s.float(1.0))
        var same_z = s.nclamp(s.fsub(s.float(1.0), s.fmul(s.fabs(s.fsub(s_z, center_z)), z_scale)), s.float(0.0), s.float(1.0))

        var w_tap = s.nclamp(
            s.fma(fg, spread_s, s.fma(bg, spread_c, s.fmul(same_z, s.nmax(spread_c, spread_s)))),
            s.float(0.0),
            s.float(1.0),
        )
        s.store(acc_r, s.fma(s_r, w_tap, s.load_f(acc_r)))
        s.store(acc_g, s.fma(s_g, w_tap, s.load_f(acc_g)))
        s.store(acc_b, s.fma(s_b, w_tap, s.load_f(acc_b)))
        s.store(acc_w, s.fadd(s.load_f(acc_w), w_tap))

    var inv_w = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), s.load_f(acc_w)))
    var h_out = s.imul(s.iadd(s.imul(py, w_u), px), s.uint(8))
    s.store_float(b_hdr, h_out, s.fmul(s.load_f(acc_r), inv_w))
    s.store_float(b_hdr, s.iadd(h_out, s.uint(1)), s.fmul(s.load_f(acc_g), inv_w))
    s.store_float(b_hdr, s.iadd(h_out, s.uint(2)), s.fmul(s.load_f(acc_b), inv_w))
    return s.finish()


def aaa_display_tonemap_shader() -> List[UInt32]:
    """Final Cinema Display Output Pass (`group = 8 x 8` at native `output_w x output_h`):
      - Optional Cockpit Windshield Refractive Raindrops (`b_globals[126] > 0.001`)
      - Physical `EV100` / Bounded Auto-Exposure + `cos^4(theta)` Lens Vignette
      - `AgX Rec.709` (`+5.5 EV` shoulder + `t0=0.018` shadow toe + Purkinje desat) | `HDR10 PQ` | `Linear sRGB`
      - Opt-in post-OETF `32^3` `.cube` 3D LUT lookup (`b_globals[3832..3834]`, bypassed when flags == 0)
    Push[0]=out_w, Push[1]=out_h, Push[2]=out_ldr_off, Push[3]=display_mode,
    Push[4..7]=bloom mip, Push[8]=saturation - 1, Push[9]=contrast - 1 (display grade, SDR only).
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
    )
    var b_globals = _buffer_readonly(s, BIND_AAA_GLOBALS)
    var b_hdr = _buffer_readonly(s, BIND_AAA_HDR_OUT)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var b_post = _buffer_readonly(s, BIND_AAA_POST_SCRATCH)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var dst_w = s.push_word(0)
    var dst_h = s.push_word(1)
    var out_ldr_off = s.push_word(2)
    var disp_mode = s.push_word(3)
    var has_bloom_mip = s.ine(s.push_word(4), s.uint(0))
    var bm_w = s.push_word(5)
    var bm_h = s.push_word(6)
    var bm_off = s.push_word(7)
    var grade_sat = s.push_float(8)
    var grade_con = s.push_float(9)
    var tm_mode = s.push_word(13)
    var cb_mode = s.push_word(14)
    var cb_strength = s.push_float(15)
    s.return_if(s.logical_or(s.uge(dx, dst_w), s.uge(dy, dst_h)))

    var f_dw = s.float_from_uint(dst_w)
    var f_dh = s.float_from_uint(dst_h)
    var uv_u = s.fdiv(s.fadd(s.float_from_uint(dx), s.float(0.5)), f_dw)
    var uv_v = s.fdiv(s.fadd(s.float_from_uint(dy), s.float(0.5)), f_dh)

    var dst_pix = s.iadd(s.imul(dy, dst_w), dx)
    var h_base = s.imul(dst_pix, s.uint(8))
    var base_r = s.load_float(b_hdr, h_base)
    var base_g = s.load_float(b_hdr, s.iadd(h_base, s.uint(1)))
    var base_b = s.load_float(b_hdr, s.iadd(h_base, s.uint(2)))
    var fin_r = s.fvar(base_r)
    var fin_g = s.fvar(base_g)
    var fin_b = s.fvar(base_b)

    # Cockpit POV Windshield Bokeh Raindrops (`b_globals[126]`), gated BEFORE loading `cur_z` so
    # zero-rain frames skip the `b_hdr[h_base + 3]` depth load and hood-mask ALU completely!
    var ws_rain_raw = s.load_float(b_globals, s.uint(126))
    s.begin_if(s.fgt(ws_rain_raw, s.float(0.001)))
    var cur_z = s.load_float(b_hdr, s.iadd(h_base, s.uint(3)))
    var ht_m = s.nclamp(s.fmul(s.fsub(cur_z, s.float(2.6)), s.float(1.0 / 1.2)), s.float(0.0), s.float(1.0))
    var hood_mask = s.fmul(s.fmul(ht_m, ht_m), s.fma(ht_m, s.float(-2.0), s.float(3.0)))
    var ws_rain = s.fmul(ws_rain_raw, hood_mask)
    s.begin_if(s.fgt(ws_rain, s.float(0.001)))
    var time_s = s.load_float(b_globals, s.uint(123))
    var ref_dx = s.fvar(s.float(0.0))
    var ref_dy = s.fvar(s.float(0.0))
    var drop_top_hl = s.fvar(s.float(0.0))
    for layer_i in range(2):
        var gx_s = Float32(22.0) if layer_i == 0 else Float32(37.0)
        var gy_s = Float32(13.0) if layer_i == 0 else Float32(21.0)
        var spd = Float32(0.42) if layer_i == 0 else Float32(0.68)
        var su = s.fmul(uv_u, s.float(gx_s))
        var sv = s.fsub(s.fmul(uv_v, s.float(gy_s)), s.fmul(time_s, s.float(spd)))
        var cx_f = s.ffloor(su)
        var cy_f = s.ffloor(sv)
        var lx_d = s.fsub(s.fsub(su, cx_f), s.float(0.5))
        var ly_d = s.fsub(s.fsub(sv, cy_f), s.float(0.5))
        var h_seed = s.fadd(s.fmul(cx_f, s.float(127.1)), s.fma(cy_f, s.float(311.7), s.float(Float32(layer_i) * 74.7)))
        var rnd0 = s.fract(s.fmul(s.fsin(h_seed), s.float(43758.5453)))
        var rnd1 = s.fract(s.fmul(s.fsin(s.fadd(h_seed, s.float(19.31))), s.float(24634.6345)))
        var wob = s.fmul(s.fsin(s.fma(uv_v, s.float(18.0), s.fmul(rnd0, s.float(6.2831853)))), s.float(0.14))
        var dx_d = s.fsub(lx_d, s.fma(s.fsub(rnd1, s.float(0.5)), s.float(0.32), wob))
        var dy_d = s.fmul(ly_d, s.float(0.72))  # Teardrop vertical elongation
        var r2_d = s.fma(dx_d, dx_d, s.fmul(dy_d, dy_d))
        var drop_r = s.fmul(s.float(0.24), s.nclamp(ws_rain, s.float(0.2), s.float(1.0)))
        var drop_r2 = s.fmul(drop_r, drop_r)
        var active_d = s.logical_and(s.flt(rnd0, s.fmul(ws_rain, s.float(0.62))), s.flt(r2_d, drop_r2))
        s.begin_if(active_d)
        var nz_d = s.fsqrt(s.nmax(s.float(1e-4), s.fsub(drop_r2, r2_d)))
        var inv_dr = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), drop_r))
        var n_dx = s.fmul(dx_d, inv_dr)
        var n_dy = s.fmul(dy_d, inv_dr)
        var rim_d = s.fsub(s.float(1.0), s.fmul(nz_d, inv_dr))
        var top_cresc = s.fmul(s.nmax(s.float(0.0), s.fneg(n_dy)), s.fmul(rim_d, rim_d))
        s.store(ref_dx, s.fma(n_dx, s.float(-0.026), s.load_f(ref_dx)))
        s.store(ref_dy, s.fma(n_dy, s.float(-0.026), s.load_f(ref_dy)))
        s.store(drop_top_hl, s.fadd(top_cresc, s.load_f(drop_top_hl)))
        s.end_if()

    var rdx = s.load_f(ref_dx)
    var rdy = s.load_f(ref_dy)
    s.begin_if(s.fgt(s.fadd(s.fabs(rdx), s.fabs(rdy)), s.float(1e-5)))
    var ru = s.nclamp(s.fadd(uv_u, rdx), s.float(0.0), s.float(0.9999))
    var rv = s.nclamp(s.fadd(uv_v, rdy), s.float(0.0), s.float(0.9999))

    # Bilinear fetch of refracted `b_hdr`
    var hfx = s.nclamp(s.fsub(s.fmul(ru, f_dw), s.float(0.5)), s.float(0.0), s.nmax(s.float(0.0), s.fsub(f_dw, s.float(1.0))))
    var hfy = s.nclamp(s.fsub(s.fmul(rv, f_dh), s.float(0.5)), s.float(0.0), s.nmax(s.float(0.0), s.fsub(f_dh, s.float(1.0))))
    var hx0 = s.umin(s.isub(dst_w, s.uint(1)), s.saturate_uint(s.ffloor(hfx)))
    var hy0 = s.umin(s.isub(dst_h, s.uint(1)), s.saturate_uint(s.ffloor(hfy)))
    var hx1 = s.umin(s.isub(dst_w, s.uint(1)), s.iadd(hx0, s.uint(1)))
    var hy1 = s.umin(s.isub(dst_h, s.uint(1)), s.iadd(hy0, s.uint(1)))
    var htx = s.nclamp(s.fsub(hfx, s.float_from_uint(hx0)), s.float(0.0), s.float(1.0))
    var hty = s.nclamp(s.fsub(hfy, s.float_from_uint(hy0)), s.float(0.0), s.float(1.0))
    var homx = s.fsub(s.float(1.0), htx); var homy = s.fsub(s.float(1.0), hty)
    var hw00 = s.fmul(homx, homy); var hw10 = s.fmul(htx, homy)
    var hw01 = s.fmul(homx, hty); var hw11 = s.fmul(htx, hty)
    var p00 = s.imul(s.iadd(s.imul(hy0, dst_w), hx0), s.uint(8))
    var p10 = s.imul(s.iadd(s.imul(hy0, dst_w), hx1), s.uint(8))
    var p01 = s.imul(s.iadd(s.imul(hy1, dst_w), hx0), s.uint(8))
    var p11 = s.imul(s.iadd(s.imul(hy1, dst_w), hx1), s.uint(8))

    var rf_r = s.fvar(s.fma(s.load_float(b_hdr, p00), hw00, s.fma(s.load_float(b_hdr, p10), hw10, s.fma(s.load_float(b_hdr, p01), hw01, s.fmul(s.load_float(b_hdr, p11), hw11)))))
    var rf_g = s.fvar(s.fma(s.load_float(b_hdr, s.iadd(p00, s.uint(1))), hw00, s.fma(s.load_float(b_hdr, s.iadd(p10, s.uint(1))), hw10, s.fma(s.load_float(b_hdr, s.iadd(p01, s.uint(1))), hw01, s.fmul(s.load_float(b_hdr, s.iadd(p11, s.uint(1))), hw11)))))
    var rf_b = s.fvar(s.fma(s.load_float(b_hdr, s.iadd(p00, s.uint(2))), hw00, s.fma(s.load_float(b_hdr, s.iadd(p10, s.uint(2))), hw10, s.fma(s.load_float(b_hdr, s.iadd(p01, s.uint(2))), hw01, s.fmul(s.load_float(b_hdr, s.iadd(p11, s.uint(2))), hw11)))))

    # Blend with defocused `Bloom Mip 1` (`55%`) so droplets act as true wide-angle optical bokeh micro-lenses!
    s.begin_if(s.logical_and(has_bloom_mip, s.logical_and(s.ine(bm_w, s.uint(0)), s.ine(bm_h, s.uint(0)))))
    var f_bw = s.float_from_uint(bm_w)
    var f_bh = s.float_from_uint(bm_h)
    var bfx = s.nclamp(s.fsub(s.fmul(ru, f_bw), s.float(0.5)), s.float(0.0), s.nmax(s.float(0.0), s.fsub(f_bw, s.float(1.0))))
    var bfy = s.nclamp(s.fsub(s.fmul(rv, f_bh), s.float(0.5)), s.float(0.0), s.nmax(s.float(0.0), s.fsub(f_bh, s.float(1.0))))
    var bx0 = s.umin(s.isub(bm_w, s.uint(1)), s.saturate_uint(s.ffloor(bfx)))
    var by0 = s.umin(s.isub(bm_h, s.uint(1)), s.saturate_uint(s.ffloor(bfy)))
    var bx1 = s.umin(s.isub(bm_w, s.uint(1)), s.iadd(bx0, s.uint(1)))
    var by1 = s.umin(s.isub(bm_h, s.uint(1)), s.iadd(by0, s.uint(1)))
    var btx = s.nclamp(s.fsub(bfx, s.float_from_uint(bx0)), s.float(0.0), s.float(1.0))
    var bty = s.nclamp(s.fsub(bfy, s.float_from_uint(by0)), s.float(0.0), s.float(1.0))
    var bomx = s.fsub(s.float(1.0), btx); var bomy = s.fsub(s.float(1.0), bty)
    var bw00 = s.fmul(bomx, bomy); var bw10 = s.fmul(btx, bomy)
    var bw01 = s.fmul(bomx, bty); var bw11 = s.fmul(btx, bty)
    var bp00 = s.iadd(bm_off, s.imul(s.iadd(s.imul(by0, bm_w), bx0), s.uint(4)))
    var bp10 = s.iadd(bm_off, s.imul(s.iadd(s.imul(by0, bm_w), bx1), s.uint(4)))
    var bp01 = s.iadd(bm_off, s.imul(s.iadd(s.imul(by1, bm_w), bx0), s.uint(4)))
    var bp11 = s.iadd(bm_off, s.imul(s.iadd(s.imul(by1, bm_w), bx1), s.uint(4)))
    var bl_r = s.fma(s.load_float(b_post, bp00), bw00, s.fma(s.load_float(b_post, bp10), bw10, s.fma(s.load_float(b_post, bp01), bw01, s.fmul(s.load_float(b_post, bp11), bw11))))
    var bl_g = s.fma(s.load_float(b_post, s.iadd(bp00, s.uint(1))), bw00, s.fma(s.load_float(b_post, s.iadd(bp10, s.uint(1))), bw10, s.fma(s.load_float(b_post, s.iadd(bp01, s.uint(1))), bw01, s.fmul(s.load_float(b_post, s.iadd(bp11, s.uint(1))), bw11))))
    var bl_b = s.fma(s.load_float(b_post, s.iadd(bp00, s.uint(2))), bw00, s.fma(s.load_float(b_post, s.iadd(bp10, s.uint(2))), bw10, s.fma(s.load_float(b_post, s.iadd(bp01, s.uint(2))), bw01, s.fmul(s.load_float(b_post, s.iadd(bp11, s.uint(2))), bw11))))
    s.store(rf_r, s.fma(s.fsub(bl_r, s.load_f(rf_r)), s.float(0.55), s.load_f(rf_r)))
    s.store(rf_g, s.fma(s.fsub(bl_g, s.load_f(rf_g)), s.float(0.55), s.load_f(rf_g)))
    s.store(rf_b, s.fma(s.fsub(bl_b, s.load_f(rf_b)), s.float(0.55), s.load_f(rf_b)))
    s.end_if()

    var loc_lum = s.fma(base_r, s.float(0.2126), s.fma(base_g, s.float(0.7152), s.fmul(base_b, s.float(0.0722))))
    var d_sp = s.fmul(s.load_f(drop_top_hl), s.fma(s.nmin(s.float(4.0), loc_lum), s.float(0.30), s.float(0.030)))
    s.store(fin_r, s.fadd(s.nmax(s.load_f(rf_r), s.fmul(base_r, s.float(0.38))), d_sp))
    s.store(fin_g, s.fadd(s.nmax(s.load_f(rf_g), s.fmul(base_g, s.float(0.38))), d_sp))
    s.store(fin_b, s.fadd(s.nmax(s.load_f(rf_b), s.fmul(base_b, s.float(0.38))), s.fmul(d_sp, s.float(1.12))))
    s.end_if()
    s.end_if()
    s.end_if()

    _emit_vfx_screen_fx(s, b_globals, b_hdr, dst_w, dst_h, uv_u, uv_v, base_r, base_g, base_b, fin_r, fin_g, fin_b)

    var base_exp = s.load_float(b_globals, s.uint(47))
    var auto_exp_on = s.ine(s.load_word(b_globals, s.uint(119)), s.uint(0))
    var adapt_exp = s.load_float(b_post, s.uint(UInt32(AAA_POST_ADAPTED_EXP_WORD)))
    var eff_exp = s.select_f(auto_exp_on, s.fmul(base_exp, adapt_exp), base_exp)

    var vig_str = s.load_float(b_globals, s.uint(115))
    var tan_x_v = s.load_float(b_globals, s.uint(39))
    var tan_y_v = s.load_float(b_globals, s.uint(43))
    var nx_v = s.fmul(s.fma(uv_u, s.float(2.0), s.float(-1.0)), tan_x_v)
    var ny_v = s.fmul(s.fma(uv_v, s.float(2.0), s.float(-1.0)), tan_y_v)
    var cos2_th = s.select_f(s.fgt(s.load_float(b_globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0)), s.float(1.0), s.fdiv(s.float(1.0), s.fadd(s.float(1.0), s.fma(nx_v, nx_v, s.fmul(ny_v, ny_v)))))
    var cos4_th = s.fmul(cos2_th, cos2_th)
    var vig_mul = s.fma(s.fsub(cos4_th, s.float(1.0)), vig_str, s.float(1.0))
    var exposure = s.fmul(eff_exp, vig_mul)

    var exp_r = s.fmul(s.load_f(fin_r), exposure)
    var exp_g = s.fmul(s.load_f(fin_g), exposure)
    var exp_b = s.fmul(s.load_f(fin_b), exposure)

    var raw_peak_nits = s.push_float(11)
    var raw_pw_nits = s.push_float(12)
    var peak_nits = s.select_f(s.fgt(raw_peak_nits, s.float(1.0)), raw_peak_nits, s.float(1000.0))
    var pw_nits = s.select_f(s.fgt(raw_pw_nits, s.float(1.0)), raw_pw_nits, s.float(203.0))

    var packed_px = s.uvar(s.uint(0xFF000000))
    s.begin_if(s.ieq(disp_mode, s.uint(AAA_DISPLAY_HDR10_PQ)))
    # Closed-loop HDR10 PQ: display-peak-aware linear tonemap -> linear-light LMS daltonize -> sRGB OETF -> grade -> opt-in 3D LUT -> Rec.2020 -> ST.2084 PQ
    var hdr_peak_scale = s.nmax(s.float(1.0), s.fdiv(peak_nits, pw_nits))
    var hdr_inv_peak = s.fdiv(s.float(1.0), hdr_peak_scale)
    var tm_hdr_lin = _emit_selected_tonemap_linear(
        s,
        tm_mode,
        s.fmul(exp_r, hdr_inv_peak),
        s.fmul(exp_g, hdr_inv_peak),
        s.fmul(exp_b, hdr_inv_peak),
    )
    var cb_hdr_lin = _emit_colorblind_daltonize(s, cb_mode, cb_strength, tm_hdr_lin[0], tm_hdr_lin[1], tm_hdr_lin[2])
    var gr_hdr = _emit_display_grade(
        s,
        _emit_srgb_oetf(s, cb_hdr_lin[0]),
        _emit_srgb_oetf(s, cb_hdr_lin[1]),
        _emit_srgb_oetf(s, cb_hdr_lin[2]),
        grade_sat,
        grade_con,
    )
    var hr = s.fvar(s.nclamp(gr_hdr[0], s.float(0.0), s.float(1.0)))
    var hg = s.fvar(s.nclamp(gr_hdr[1], s.float(0.0), s.float(1.0)))
    var hb = s.fvar(s.nclamp(gr_hdr[2], s.float(0.0), s.float(1.0)))
    var lut_flags_h = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_FLAGS_WORD)))
    var lut_slot_h = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_SLOT_WORD)))
    var lut_int_h = s.nclamp(s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_INTENSITY_WORD))), s.float(0.0), s.float(1.0))
    var do_lut_h = s.logical_and(
        s.ine(s.bit_and(lut_flags_h, s.uint(UInt32(LUT3D_FLAG_ENABLE))), s.uint(0)),
        s.logical_and(s.ult(lut_slot_h, s.uint(UInt32(AAA_MAX_BINDLESS))), s.fgt(lut_int_h, s.float(0.0001))),
    )
    s.begin_if(do_lut_h)
    var hcr = s.load_f(hr); var hcg = s.load_f(hg); var hcb = s.load_f(hb)
    var hlut = emit_sample_lut3d_32_spv(s, bindless_arr, lut_slot_h, hcr, hcg, hcb)
    s.store(hr, s.nclamp(s.fma(s.fsub(hlut[0], hcr), lut_int_h, hcr), s.float(0.0), s.float(1.0)))
    s.store(hg, s.nclamp(s.fma(s.fsub(hlut[1], hcg), lut_int_h, hcg), s.float(0.0), s.float(1.0)))
    s.store(hb, s.nclamp(s.fma(s.fsub(hlut[2], hcb), lut_int_h, hcb), s.float(0.0), s.float(1.0)))
    s.end_if()
    var lr_h = s.fmul(s.fpow(s.nmax(s.float(0.0), s.load_f(hr)), s.float(2.2)), hdr_peak_scale)
    var lg_h = s.fmul(s.fpow(s.nmax(s.float(0.0), s.load_f(hg)), s.float(2.2)), hdr_peak_scale)
    var lb_h = s.fmul(s.fpow(s.nmax(s.float(0.0), s.load_f(hb)), s.float(2.2)), hdr_peak_scale)
    var r2020 = s.fma(lr_h, s.float(0.627404), s.fma(lg_h, s.float(0.329283), s.fmul(lb_h, s.float(0.043313))))
    var g2020 = s.fma(lr_h, s.float(0.069097), s.fma(lg_h, s.float(0.919540), s.fmul(lb_h, s.float(0.011362))))
    var b2020 = s.fma(lr_h, s.float(0.016391), s.fma(lg_h, s.float(0.088013), s.fmul(lb_h, s.float(0.895595))))
    var pqr = s.saturate_uint(s.fma(_emit_st2084_pq_oetf(s, r2020), s.float(1023.0), s.float(0.5)))
    var pqg = s.saturate_uint(s.fma(_emit_st2084_pq_oetf(s, g2020), s.float(1023.0), s.float(0.5)))
    var pqb = s.saturate_uint(s.fma(_emit_st2084_pq_oetf(s, b2020), s.float(1023.0), s.float(0.5)))
    s.store(packed_px, s.bit_or(s.uint(0xC0000000), s.bit_or(s.shl(pqb, s.uint(20)), s.bit_or(s.shl(pqg, s.uint(10)), pqr))))
    s.begin_else()
    var lin_r = s.fvar(s.float(0.0))
    var lin_g = s.fvar(s.float(0.0))
    var lin_b = s.fvar(s.float(0.0))
    s.begin_if(s.ieq(disp_mode, s.uint(AAA_DISPLAY_LINEAR_SRGB)))
    s.store(lin_r, s.nclamp(exp_r, s.float(0.0), s.float(1.0)))
    s.store(lin_g, s.nclamp(exp_g, s.float(0.0), s.float(1.0)))
    s.store(lin_b, s.nclamp(exp_b, s.float(0.0), s.float(1.0)))
    s.begin_else()
    var tm_c = _emit_selected_tonemap_linear(s, tm_mode, exp_r, exp_g, exp_b)
    s.store(lin_r, tm_c[0]); s.store(lin_g, tm_c[1]); s.store(lin_b, tm_c[2])
    s.end_if()
    var cb_s = _emit_colorblind_daltonize(s, cb_mode, cb_strength, s.load_f(lin_r), s.load_f(lin_g), s.load_f(lin_b))
    var dr = s.fvar(_emit_srgb_oetf(s, cb_s[0]))
    var dg = s.fvar(_emit_srgb_oetf(s, cb_s[1]))
    var db = s.fvar(_emit_srgb_oetf(s, cb_s[2]))
    var graded = _emit_display_grade(s, s.load_f(dr), s.load_f(dg), s.load_f(db), grade_sat, grade_con)
    s.store(dr, graded[0]); s.store(dg, graded[1]); s.store(db, graded[2])
    # Opt-in Post-OETF 32^3 .cube 3D LUT (b_globals[3832..3834]); untouched when flags == 0
    var lut_flags = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_FLAGS_WORD)))
    var lut_slot = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_SLOT_WORD)))
    var lut_int = s.nclamp(s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_INTENSITY_WORD))), s.float(0.0), s.float(1.0))
    var do_lut = s.logical_and(
        s.ine(s.bit_and(lut_flags, s.uint(UInt32(LUT3D_FLAG_ENABLE))), s.uint(0)),
        s.logical_and(s.ult(lut_slot, s.uint(UInt32(AAA_MAX_BINDLESS))), s.fgt(lut_int, s.float(0.0001))),
    )
    s.begin_if(do_lut)
    var cur_r = s.load_f(dr); var cur_g = s.load_f(dg); var cur_b = s.load_f(db)
    var lut_c = emit_sample_lut3d_32_spv(s, bindless_arr, lut_slot, cur_r, cur_g, cur_b)
    s.store(dr, s.nclamp(s.fma(s.fsub(lut_c[0], cur_r), lut_int, cur_r), s.float(0.0), s.float(1.0)))
    s.store(dg, s.nclamp(s.fma(s.fsub(lut_c[1], cur_g), lut_int, cur_g), s.float(0.0), s.float(1.0)))
    s.store(db, s.nclamp(s.fma(s.fsub(lut_c[2], cur_b), lut_int, cur_b), s.float(0.0), s.float(1.0)))
    s.end_if()
    var ur = s.umin(s.uint(255), s.saturate_uint(s.fma(s.load_f(dr), s.float(255.0), s.float(0.5))))
    var ug = s.umin(s.uint(255), s.saturate_uint(s.fma(s.load_f(dg), s.float(255.0), s.float(0.5))))
    var ub = s.umin(s.uint(255), s.saturate_uint(s.fma(s.load_f(db), s.float(255.0), s.float(0.5))))
    s.store(packed_px, s.bit_or(s.uint(0xFF000000), s.bit_or(s.shl(ur, s.uint(16)), s.bit_or(s.shl(ug, s.uint(8)), ub))))
    s.end_if()

    s.store_word(b_hist, s.iadd(out_ldr_off, dst_pix), s.load_u(packed_px))
    return s.finish()


def aaa_display_tonemap_direct_shader(swapchain_binding: Int = BIND_AAA_SWAPCHAIN_IMG) -> List[UInt32]:
    """Direct-to-Swapchain Compute Display Output (`group = 8 x 8` writing `storage image2D` directly,
    bypassing `buf_history[out_ldr_off..]` + `copy_to_image`). Push[2] is unused (`0`)."""
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        enable_storage_image_without_format=True,
    )
    var b_globals = _buffer_readonly(s, BIND_AAA_GLOBALS)
    var b_hdr = _buffer_readonly(s, BIND_AAA_HDR_OUT)
    var b_post = _buffer_readonly(s, BIND_AAA_POST_SCRATCH)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var swap_img = s.storage_image_2d(swapchain_binding, format=IMAGE_FORMAT_UNKNOWN)

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var dst_w = s.push_word(0)
    var dst_h = s.push_word(1)
    var disp_mode = s.push_word(3)
    var has_bloom_mip = s.ine(s.push_word(4), s.uint(0))
    var bm_w = s.push_word(5)
    var bm_h = s.push_word(6)
    var bm_off = s.push_word(7)
    var grade_sat = s.push_float(8)
    var grade_con = s.push_float(9)
    s.return_if(s.logical_or(s.uge(dx, dst_w), s.uge(dy, dst_h)))

    var f_dw = s.float_from_uint(dst_w)
    var f_dh = s.float_from_uint(dst_h)
    var uv_u = s.fdiv(s.fadd(s.float_from_uint(dx), s.float(0.5)), f_dw)
    var uv_v = s.fdiv(s.fadd(s.float_from_uint(dy), s.float(0.5)), f_dh)

    var dst_pix = s.iadd(s.imul(dy, dst_w), dx)
    var h_base = s.imul(dst_pix, s.uint(8))
    var base_r = s.load_float(b_hdr, h_base)
    var base_g = s.load_float(b_hdr, s.iadd(h_base, s.uint(1)))
    var base_b = s.load_float(b_hdr, s.iadd(h_base, s.uint(2)))
    var fin_r = s.fvar(base_r)
    var fin_g = s.fvar(base_g)
    var fin_b = s.fvar(base_b)
    _ = has_bloom_mip
    _ = bm_w
    _ = bm_h
    _ = bm_off
    _emit_vfx_screen_fx(s, b_globals, b_hdr, dst_w, dst_h, uv_u, uv_v, base_r, base_g, base_b, fin_r, fin_g, fin_b)
    var tm_mode_d = s.push_word(13)
    var cb_mode_d = s.push_word(14)
    var cb_str_d = s.push_float(15)

    var base_exp = s.load_float(b_globals, s.uint(47))
    var auto_exp_on = s.ine(s.load_word(b_globals, s.uint(119)), s.uint(0))
    var adapt_exp = s.load_float(b_post, s.uint(UInt32(AAA_POST_ADAPTED_EXP_WORD)))
    var eff_exp = s.select_f(auto_exp_on, s.fmul(base_exp, adapt_exp), base_exp)

    var vig_str = s.load_float(b_globals, s.uint(115))
    var tan_x_v = s.load_float(b_globals, s.uint(39))
    var tan_y_v = s.load_float(b_globals, s.uint(43))
    var nx_v = s.fmul(s.fma(uv_u, s.float(2.0), s.float(-1.0)), tan_x_v)
    var ny_v = s.fmul(s.fma(uv_v, s.float(2.0), s.float(-1.0)), tan_y_v)
    var cos2_th = s.select_f(s.fgt(s.load_float(b_globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0)), s.float(1.0), s.fdiv(s.float(1.0), s.fadd(s.float(1.0), s.fma(nx_v, nx_v, s.fmul(ny_v, ny_v)))))
    var cos4_th = s.fmul(cos2_th, cos2_th)
    var vig_mul = s.fma(s.fsub(cos4_th, s.float(1.0)), vig_str, s.float(1.0))
    var exposure = s.fmul(eff_exp, vig_mul)

    var exp_r = s.fmul(s.load_f(fin_r), exposure)
    var exp_g = s.fmul(s.load_f(fin_g), exposure)
    var exp_b = s.fmul(s.load_f(fin_b), exposure)

    var raw_peak_nits_d = s.push_float(11)
    var raw_pw_nits_d = s.push_float(12)
    var peak_nits_d = s.select_f(s.fgt(raw_peak_nits_d, s.float(1.0)), raw_peak_nits_d, s.float(1000.0))
    var pw_nits_d = s.select_f(s.fgt(raw_pw_nits_d, s.float(1.0)), raw_pw_nits_d, s.float(203.0))

    var out_r = s.fvar(s.float(0.0))
    var out_g = s.fvar(s.float(0.0))
    var out_b = s.fvar(s.float(0.0))
    var is_hdr_mode = s.logical_or(
        s.ieq(disp_mode, s.uint(AAA_DISPLAY_HDR10_PQ)),
        s.ieq(disp_mode, s.uint(AAA_DISPLAY_EXTENDED_SCRGB_FP16)),
    )
    s.begin_if(is_hdr_mode)
    # Unified HDR10 PQ + Extended Linear scRGB FP16: linear tonemap -> linear-light LMS daltonize -> sRGB OETF -> Grade -> 3D LUT -> Output OETF/Scale
    var hdr_peak_scale = s.nmax(s.float(1.0), s.fdiv(peak_nits_d, pw_nits_d))
    var hdr_inv_peak = s.fdiv(s.float(1.0), hdr_peak_scale)
    var tm_dh_lin = _emit_selected_tonemap_linear(
        s,
        tm_mode_d,
        s.fmul(exp_r, hdr_inv_peak),
        s.fmul(exp_g, hdr_inv_peak),
        s.fmul(exp_b, hdr_inv_peak),
    )
    var cb_dh_lin = _emit_colorblind_daltonize(s, cb_mode_d, cb_str_d, tm_dh_lin[0], tm_dh_lin[1], tm_dh_lin[2])
    var gr_d = _emit_display_grade(
        s,
        _emit_srgb_oetf(s, cb_dh_lin[0]),
        _emit_srgb_oetf(s, cb_dh_lin[1]),
        _emit_srgb_oetf(s, cb_dh_lin[2]),
        grade_sat,
        grade_con,
    )
    var hr_d = s.fvar(s.nclamp(gr_d[0], s.float(0.0), s.float(1.0)))
    var hg_d = s.fvar(s.nclamp(gr_d[1], s.float(0.0), s.float(1.0)))
    var hb_d = s.fvar(s.nclamp(gr_d[2], s.float(0.0), s.float(1.0)))
    var lut_flags_d = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_FLAGS_WORD)))
    var lut_slot_d = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_SLOT_WORD)))
    var lut_int_d = s.nclamp(s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_INTENSITY_WORD))), s.float(0.0), s.float(1.0))
    var do_lut_d = s.logical_and(
        s.ine(s.bit_and(lut_flags_d, s.uint(UInt32(LUT3D_FLAG_ENABLE))), s.uint(0)),
        s.logical_and(s.ult(lut_slot_d, s.uint(UInt32(AAA_MAX_BINDLESS))), s.fgt(lut_int_d, s.float(0.0001))),
    )
    s.begin_if(do_lut_d)
    var dcr = s.load_f(hr_d); var dcg = s.load_f(hg_d); var dcb = s.load_f(hb_d)
    var dlut = emit_sample_lut3d_32_spv(s, bindless_arr, lut_slot_d, dcr, dcg, dcb)
    s.store(hr_d, s.nclamp(s.fma(s.fsub(dlut[0], dcr), lut_int_d, dcr), s.float(0.0), s.float(1.0)))
    s.store(hg_d, s.nclamp(s.fma(s.fsub(dlut[1], dcg), lut_int_d, dcg), s.float(0.0), s.float(1.0)))
    s.store(hb_d, s.nclamp(s.fma(s.fsub(dlut[2], dcb), lut_int_d, dcb), s.float(0.0), s.float(1.0)))
    s.end_if()
    var lr_d = s.fmul(s.fpow(s.nmax(s.float(0.0), s.load_f(hr_d)), s.float(2.2)), hdr_peak_scale)
    var lg_d = s.fmul(s.fpow(s.nmax(s.float(0.0), s.load_f(hg_d)), s.float(2.2)), hdr_peak_scale)
    var lb_d = s.fmul(s.fpow(s.nmax(s.float(0.0), s.load_f(hb_d)), s.float(2.2)), hdr_peak_scale)
    s.begin_if(s.ieq(disp_mode, s.uint(AAA_DISPLAY_HDR10_PQ)))
    var r2020 = s.fma(lr_d, s.float(0.627404), s.fma(lg_d, s.float(0.329283), s.fmul(lb_d, s.float(0.043313))))
    var g2020 = s.fma(lr_d, s.float(0.069097), s.fma(lg_d, s.float(0.919540), s.fmul(lb_d, s.float(0.011362))))
    var b2020 = s.fma(lr_d, s.float(0.016391), s.fma(lg_d, s.float(0.088013), s.fmul(lb_d, s.float(0.895595))))
    s.store(out_r, _emit_st2084_pq_oetf(s, r2020))
    s.store(out_g, _emit_st2084_pq_oetf(s, g2020))
    s.store(out_b, _emit_st2084_pq_oetf(s, b2020))
    s.begin_else()
    # Extended Linear scRGB FP16: 1.0 == 80 nits, paper_white == pw_nits / 80.0
    var scrgb_pw = s.fdiv(pw_nits_d, s.float(80.0))
    s.store(out_r, s.fmul(lr_d, scrgb_pw))
    s.store(out_g, s.fmul(lg_d, scrgb_pw))
    s.store(out_b, s.fmul(lb_d, scrgb_pw))
    s.end_if()
    s.begin_else()
    var lin_r = s.fvar(s.float(0.0))
    var lin_g = s.fvar(s.float(0.0))
    var lin_b = s.fvar(s.float(0.0))
    s.begin_if(s.ieq(disp_mode, s.uint(AAA_DISPLAY_LINEAR_SRGB)))
    s.store(lin_r, s.nclamp(exp_r, s.float(0.0), s.float(1.0)))
    s.store(lin_g, s.nclamp(exp_g, s.float(0.0), s.float(1.0)))
    s.store(lin_b, s.nclamp(exp_b, s.float(0.0), s.float(1.0)))
    s.begin_else()
    var tm_d = _emit_selected_tonemap_linear(s, tm_mode_d, exp_r, exp_g, exp_b)
    s.store(lin_r, tm_d[0]); s.store(lin_g, tm_d[1]); s.store(lin_b, tm_d[2])
    s.end_if()
    var cb_ds = _emit_colorblind_daltonize(s, cb_mode_d, cb_str_d, s.load_f(lin_r), s.load_f(lin_g), s.load_f(lin_b))
    var dr = s.fvar(_emit_srgb_oetf(s, cb_ds[0]))
    var dg = s.fvar(_emit_srgb_oetf(s, cb_ds[1]))
    var db = s.fvar(_emit_srgb_oetf(s, cb_ds[2]))
    var graded = _emit_display_grade(s, s.load_f(dr), s.load_f(dg), s.load_f(db), grade_sat, grade_con)
    s.store(dr, s.nclamp(graded[0], s.float(0.0), s.float(1.0)))
    s.store(dg, s.nclamp(graded[1], s.float(0.0), s.float(1.0)))
    s.store(db, s.nclamp(graded[2], s.float(0.0), s.float(1.0)))
    # Opt-in Post-OETF 32^3 .cube 3D LUT (b_globals[3832..3834]); untouched when flags == 0
    var lut_flags = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_FLAGS_WORD)))
    var lut_slot = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_SLOT_WORD)))
    var lut_int = s.nclamp(s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_INTENSITY_WORD))), s.float(0.0), s.float(1.0))
    var do_lut = s.logical_and(
        s.ine(s.bit_and(lut_flags, s.uint(UInt32(LUT3D_FLAG_ENABLE))), s.uint(0)),
        s.logical_and(s.ult(lut_slot, s.uint(UInt32(AAA_MAX_BINDLESS))), s.fgt(lut_int, s.float(0.0001))),
    )
    s.begin_if(do_lut)
    var cur_r = s.load_f(dr); var cur_g = s.load_f(dg); var cur_b = s.load_f(db)
    var lut_c = emit_sample_lut3d_32_spv(s, bindless_arr, lut_slot, cur_r, cur_g, cur_b)
    s.store(dr, s.nclamp(s.fma(s.fsub(lut_c[0], cur_r), lut_int, cur_r), s.float(0.0), s.float(1.0)))
    s.store(dg, s.nclamp(s.fma(s.fsub(lut_c[1], cur_g), lut_int, cur_g), s.float(0.0), s.float(1.0)))
    s.store(db, s.nclamp(s.fma(s.fsub(lut_c[2], cur_b), lut_int, cur_b), s.float(0.0), s.float(1.0)))
    s.end_if()
    s.store(out_r, s.load_f(dr))
    s.store(out_g, s.load_f(dg))
    s.store(out_b, s.load_f(db))
    s.end_if()

    s.image_write(swap_img, s.uvec2(dx, dy), s.vec4(s.load_f(out_r), s.load_f(out_g), s.load_f(out_b), s.float(1.0)))
    return s.finish()


def _emit_rcas_5tap_rgb(
    mut s: AaaSpirvModule,
    r_c: UInt32,
    g_c: UInt32,
    b_c: UInt32,
    lr: UInt32,
    lg: UInt32,
    lb: UInt32,
    rr: UInt32,
    rg: UInt32,
    rb: UInt32,
    tr: UInt32,
    tg: UInt32,
    tb: UInt32,
    br: UInt32,
    bg: UInt32,
    bb: UInt32,
    rcas_sharp: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Contrast-adaptive 5-tap RCAS sharpening kernel `(C, L, R, T, B)` with local min/max anti-ringing clamp."""
    var r_mn = s.nmin(r_c, s.nmin(s.nmin(lr, rr), s.nmin(tr, br)))
    var r_mx = s.nmax(r_c, s.nmax(s.nmax(lr, rr), s.nmax(tr, br)))
    var g_mn = s.nmin(g_c, s.nmin(s.nmin(lg, rg), s.nmin(tg, bg)))
    var g_mx = s.nmax(g_c, s.nmax(s.nmax(lg, rg), s.nmax(tg, bg)))
    var b_mn = s.nmin(b_c, s.nmin(s.nmin(lb, rb), s.nmin(tb, bb)))
    var b_mx = s.nmax(b_c, s.nmax(s.nmax(lb, rb), s.nmax(tb, bb)))
    var l_mn = s.fma(r_mn, s.float(0.25), s.fma(g_mn, s.float(0.5), s.fmul(b_mn, s.float(0.25))))
    var l_mx = s.fma(r_mx, s.float(0.25), s.fma(g_mx, s.float(0.5), s.fmul(b_mx, s.float(0.25))))
    var hit_lo = s.fdiv(l_mn, s.nmax(s.float(1e-4), s.fmul(l_mx, s.float(4.0))))
    var peak_w = s.fmul(s.nclamp(hit_lo, s.float(0.0), s.float(0.25)), rcas_sharp)
    var w_neg = s.fneg(peak_w)
    var inv_w_rcas = s.fdiv(s.float(1.0), s.nmax(s.float(0.1), s.fma(w_neg, s.float(4.0), s.float(1.0))))
    var sum_nr = s.fadd(s.fadd(lr, rr), s.fadd(tr, br))
    var sum_ng = s.fadd(s.fadd(lg, rg), s.fadd(tg, bg))
    var sum_nb = s.fadd(s.fadd(lb, rb), s.fadd(tb, bb))
    var out_r = s.nclamp(s.fmul(s.fma(sum_nr, w_neg, r_c), inv_w_rcas), r_mn, r_mx)
    var out_g = s.nclamp(s.fmul(s.fma(sum_ng, w_neg, g_c), inv_w_rcas), g_mn, g_mx)
    var out_b = s.nclamp(s.fmul(s.fma(sum_nb, w_neg, b_c), inv_w_rcas), b_mn, b_mx)
    return (out_r, out_g, out_b)


def _emit_fast_tonemap_and_srgb_oetf[TONEMAP_MODE: Int = 0](
    mut s: AaaSpirvModule,
    exp_r: UInt32,
    exp_g: UInt32,
    exp_b: UInt32,
    tm_mode: UInt32,
    disp_mode: UInt32,
    grade_sat: UInt32,
    grade_con: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Fast-path inline tonemapper (`TONEMAP_MODE`: `0=AgX`, `1=ACES`, `2=Khronos`, `3=Linear`,
    `-1=runtime Push`) + fast `exp2(log2/2.4)` sRGB OETF + guarded display grade (zero overhead when neutral)."""
    var lin_r: UInt32
    var lin_g: UInt32
    var lin_b: UInt32
    comptime if TONEMAP_MODE == AAA_TONEMAP_AGX:
        var agx = _emit_agx_tonemap_linear(s, exp_r, exp_g, exp_b)
        lin_r = agx[0]; lin_g = agx[1]; lin_b = agx[2]
    elif TONEMAP_MODE == AAA_TONEMAP_ACES:
        var ac = _emit_aces_tonemap_linear(s, exp_r, exp_g, exp_b)
        lin_r = ac[0]; lin_g = ac[1]; lin_b = ac[2]
    elif TONEMAP_MODE == AAA_TONEMAP_KHRONOS_PBR_NEUTRAL:
        var kn = _emit_khronos_pbr_neutral_tonemap_linear(s, exp_r, exp_g, exp_b)
        lin_r = kn[0]; lin_g = kn[1]; lin_b = kn[2]
    elif TONEMAP_MODE == AAA_TONEMAP_LINEAR:
        lin_r = s.nclamp(exp_r, s.float(0.0), s.float(1.0))
        lin_g = s.nclamp(exp_g, s.float(0.0), s.float(1.0))
        lin_b = s.nclamp(exp_b, s.float(0.0), s.float(1.0))
    else:
        var lr_v = s.fvar(s.float(0.0))
        var lg_v = s.fvar(s.float(0.0))
        var lb_v = s.fvar(s.float(0.0))
        s.begin_if(s.ieq(disp_mode, s.uint(AAA_DISPLAY_LINEAR_SRGB)))
        s.store(lr_v, s.nclamp(exp_r, s.float(0.0), s.float(1.0)))
        s.store(lg_v, s.nclamp(exp_g, s.float(0.0), s.float(1.0)))
        s.store(lb_v, s.nclamp(exp_b, s.float(0.0), s.float(1.0)))
        s.begin_else()
        var sel = _emit_selected_tonemap_linear(s, tm_mode, exp_r, exp_g, exp_b)
        s.store(lr_v, sel[0]); s.store(lg_v, sel[1]); s.store(lb_v, sel[2])
        s.end_if()
        lin_r = s.load_f(lr_v); lin_g = s.load_f(lg_v); lin_b = s.load_f(lb_v)

    var dr_v = s.fvar(_emit_srgb_oetf(s, lin_r))
    var dg_v = s.fvar(_emit_srgb_oetf(s, lin_g))
    var db_v = s.fvar(_emit_srgb_oetf(s, lin_b))
    var has_grade = s.fgt(s.fadd(s.fabs(grade_sat), s.fabs(grade_con)), s.float(0.0001))
    s.begin_if(has_grade)
    var gr = _emit_display_grade(s, s.load_f(dr_v), s.load_f(dg_v), s.load_f(db_v), grade_sat, grade_con)
    s.store(dr_v, gr[0]); s.store(dg_v, gr[1]); s.store(db_v, gr[2])
    s.end_if()
    return (s.load_f(dr_v), s.load_f(dg_v), s.load_f(db_v))


def aaa_display_tonemap_fast_shader[
    DIRECT_SWAPCHAIN: Bool = False,
    TONEMAP_MODE: Int = 0,
](
    bind_hdr: Int = BIND_AAA_HDR_OUT,
    bind_ldr_out: Int = BIND_AAA_HISTORY,
    bind_globals: Int = BIND_AAA_GLOBALS,
    bind_post: Int = BIND_AAA_POST_SCRATCH,
    bind_swap_img: Int = BIND_AAA_SWAPCHAIN_IMG,
) -> List[UInt32]:
    """Lean Fast-Path Display Tonemap Shader (`group = 16 x 8`, `< 40 us` on GB10 for non-TSR / Matched-PBR):
      - Zero rain/VFX/3D-LUT/colorblind/HDR10 duplication, zero dead `cur_z` depth load
      - `NonWritable` read-only SSBO decorations on `b_globals`, `b_hdr`, `b_post`
      - Fast inline 6-FMA Horner AgX (`*(1/18)`, `exp2(2.816*log2)`) + fast `exp2` sRGB OETF
      - Push layout 100% compatible with `populate_display_tonemap_push` (`Push[0..3, 8..9, 13]`)."""
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=16,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_storage_image_without_format=DIRECT_SWAPCHAIN,
    )
    var b_globals = _buffer_readonly(s, bind_globals)
    var b_hdr = _buffer_readonly(s, bind_hdr)
    var b_post = _buffer_readonly(s, bind_post)
    var b_ldr_out = UInt32(0)
    var swap_img = Tuple[UInt32, UInt32](UInt32(0), UInt32(0))
    comptime if DIRECT_SWAPCHAIN:
        swap_img = s.storage_image_2d(bind_swap_img, format=IMAGE_FORMAT_UNKNOWN)
    else:
        b_ldr_out = s.buffer(bind_ldr_out)

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var dst_w = s.push_word(0)
    var dst_h = s.push_word(1)
    var out_ldr_off = s.push_word(2)
    var disp_mode = s.push_word(3)
    var grade_sat = s.push_float(8)
    var grade_con = s.push_float(9)
    var tm_mode = s.push_word(13)
    s.return_if(s.logical_or(s.uge(dx, dst_w), s.uge(dy, dst_h)))

    var dst_pix = s.iadd(s.imul(dy, dst_w), dx)
    var h_base = s.imul(dst_pix, s.uint(8))
    var base_r = s.load_float(b_hdr, h_base)
    var base_g = s.load_float(b_hdr, s.iadd(h_base, s.uint(1)))
    var base_b = s.load_float(b_hdr, s.iadd(h_base, s.uint(2)))

    var base_exp = s.load_float(b_globals, s.uint(47))
    var auto_exp_on = s.ine(s.load_word(b_globals, s.uint(119)), s.uint(0))
    var adapt_exp = s.load_float(b_post, s.uint(UInt32(AAA_POST_ADAPTED_EXP_WORD)))
    var eff_exp = s.select_f(auto_exp_on, s.fmul(base_exp, adapt_exp), base_exp)

    var exp_v = s.fvar(eff_exp)
    var vig_str = s.load_float(b_globals, s.uint(115))
    s.begin_if(s.fgt(vig_str, s.float(0.0001)))
    var uv_u = s.fdiv(s.fadd(s.float_from_uint(dx), s.float(0.5)), s.float_from_uint(dst_w))
    var uv_v = s.fdiv(s.fadd(s.float_from_uint(dy), s.float(0.5)), s.float_from_uint(dst_h))
    var tan_x_v = s.load_float(b_globals, s.uint(39))
    var tan_y_v = s.load_float(b_globals, s.uint(43))
    var nx_v = s.fmul(s.fma(uv_u, s.float(2.0), s.float(-1.0)), tan_x_v)
    var ny_v = s.fmul(s.fma(uv_v, s.float(2.0), s.float(-1.0)), tan_y_v)
    var cos2_th = s.select_f(
        s.fgt(s.load_float(b_globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0)),
        s.float(1.0),
        s.fdiv(s.float(1.0), s.fadd(s.float(1.0), s.fma(nx_v, nx_v, s.fmul(ny_v, ny_v)))),
    )
    var cos4_th = s.fmul(cos2_th, cos2_th)
    var vig_mul = s.fma(s.fsub(cos4_th, s.float(1.0)), vig_str, s.float(1.0))
    s.store(exp_v, s.fmul(eff_exp, vig_mul))
    s.end_if()

    var exposure = s.load_f(exp_v)
    var out_srgb = _emit_fast_tonemap_and_srgb_oetf[TONEMAP_MODE](
        s,
        s.fmul(base_r, exposure),
        s.fmul(base_g, exposure),
        s.fmul(base_b, exposure),
        tm_mode,
        disp_mode,
        grade_sat,
        grade_con,
    )
    comptime if DIRECT_SWAPCHAIN:
        s.image_write(swap_img, s.uvec2(dx, dy), s.vec4(out_srgb[0], out_srgb[1], out_srgb[2], s.float(1.0)))
    else:
        var ur = s.umin(s.uint(255), s.saturate_uint(s.fma(out_srgb[0], s.float(255.0), s.float(0.5))))
        var ug = s.umin(s.uint(255), s.saturate_uint(s.fma(out_srgb[1], s.float(255.0), s.float(0.5))))
        var ub = s.umin(s.uint(255), s.saturate_uint(s.fma(out_srgb[2], s.float(255.0), s.float(0.5))))
        var packed = s.bit_or(s.uint(0xFF000000), s.bit_or(s.shl(ur, s.uint(16)), s.bit_or(s.shl(ug, s.uint(8)), ub)))
        s.store_word(b_ldr_out, s.iadd(out_ldr_off, dst_pix), packed)
    return s.finish()


def aaa_fused_rcas_display_tonemap_shader[
    DIRECT_SWAPCHAIN: Bool = False,
    DO_RCAS: Bool = True,
    TONEMAP_MODE: Int = 0,
](
    bind_globals: Int = BIND_FUSED_RCAS_GLOBALS,
    bind_post: Int = BIND_FUSED_RCAS_POST,
    bind_out_ldr: Int = BIND_FUSED_RCAS_OUT_LDR,
    bind_src_tex: Int = BIND_FUSED_RCAS_SRC_TEX,
    bind_swap_img: Int = BIND_FUSED_RCAS_SWAP_IMG,
) -> List[UInt32]:
    """Fused `RCAS + DisplayTonemap + sRGB OETF` Single Compute Pass (`group = 16 x 8`).

    Replaces BOTH `FlintTsrV4RcasPass` (`59 MB` partial-cacheline RFO) AND `CinemaDisplayTonemap`
    (`33 MB` SSBO read) with ONE `16 x 8` workgroup pass reading `tsr4_hist` (`B10G11R11`, `4 B/px`)
    as a `sampler2D` in `LAYOUT_SHADER_READ_ONLY`:
      - Cooperatively loads an `18 x 10` halo tile (`180` texels / `128` threads = `1.41` fetches/px)
        into packed FP16x2 + FP32 LDS (`1,440 B`/WG, lossless for `B10G11R11` & `RGBA16F`)
      - Runs 5-tap RCAS (`C, L, R, T, B`) 100% from LDS gated by `DO_RCAS` comptime + `Push[3] > 0.001`
      - Applies exposure (plus guarded `cos^4(theta)` vignette), fast inline 6-FMA Horner AgX
        (or selected `TONEMAP_MODE`), and fast `exp2` sRGB OETF
      - Packs `0xFFRRGGBB` directly into `buf_history[out_ldr_off + dst_pix]` (headless) OR writes
        swapchain `storage image2D` directly (`DIRECT_SWAPCHAIN = True`).

    Push[0]=out_w, Push[1]=out_h, Push[2]=out_ldr_off, Push[3]=rcas_sharp_bits,
    Push[4]=grade_sat_delta_bits, Push[5]=grade_con_delta_bits, Push[6]=tm_mode,
    Push[7]=disp_mode, Push[8]=skip_rcas_u32 (0 = allow RCAS when sharp > 0.001).
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=16,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_storage_image_without_format=DIRECT_SWAPCHAIN,
    )
    var b_globals = _buffer_readonly(s, bind_globals)
    var b_post = _buffer_readonly(s, bind_post)
    var b_out_ldr = UInt32(0)
    var swap_img = Tuple[UInt32, UInt32](UInt32(0), UInt32(0))
    comptime if not DIRECT_SWAPCHAIN:
        b_out_ldr = s.buffer(bind_out_ldr)
    var tex_src = s.sampled_image_2d(bind_src_tex)
    comptime if DIRECT_SWAPCHAIN:
        swap_img = s.storage_image_2d(bind_swap_img, format=IMAGE_FORMAT_UNKNOWN)

    var out_w = s.push_word(0)
    var out_h = s.push_word(1)
    var out_ldr_off = s.push_word(2)
    var rcas_sharp = s.nclamp(s.push_float(3), s.float(0.0), s.float(1.0))
    var grade_sat = s.push_float(4)
    var grade_con = s.push_float(5)
    var tm_mode = s.push_word(6)
    var disp_mode = s.push_word(7)
    var skip_rcas = s.ine(s.push_word(8), s.uint(0))

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var fin_r_v = s.fvar(s.float(0.0))
    var fin_g_v = s.fvar(s.float(0.0))
    var fin_b_v = s.fvar(s.float(0.0))

    comptime if DO_RCAS:
        # 18 x 10 cooperative LDS tile (`180` texels): `lds_rg` packs `(R, G)` in FP16x2 (lossless for B10G11R11)
        var lds_rg = s.workgroup_array_u32(180)
        var lds_b = s.workgroup_array_f32(180)

        var wg_x = s.workgroup_axis(0)
        var wg_y = s.workgroup_axis(1)
        var lx = s.local_axis(0)
        var ly = s.local_axis(1)
        var tid = s.iadd(s.shl(ly, s.uint(4)), lx)
        var base_x = s.shl(wg_x, s.uint(4))
        var base_y = s.shl(wg_y, s.uint(3))
        var max_x = s.isub(s.umax(s.uint(1), out_w), s.uint(1))
        var max_y = s.isub(s.umax(s.uint(1), out_h), s.uint(1))

        # Pass 0: all 128 threads load tile indices 0..127 (zero branch divergence)
        var ty0 = s.udiv(tid, s.uint(18))
        var tx0 = s.isub(tid, s.imul(ty0, s.uint(18)))
        var rx0 = s.iadd(base_x, tx0)
        var ry0 = s.iadd(base_y, ty0)
        var cx0 = s.umin(max_x, s.select_u(s.ine(rx0, s.uint(0)), s.isub(rx0, s.uint(1)), s.uint(0)))
        var cy0 = s.umin(max_y, s.select_u(s.ine(ry0, s.uint(0)), s.isub(ry0, s.uint(1)), s.uint(0)))
        var t0 = s.texel_fetch_f2d(tex_src, s.uvec2(cx0, cy0), s.uint(0))
        var t0_r = s.nmax(s.float(0.0), s.extract_f(t0, 0))
        var t0_g = s.nmax(s.float(0.0), s.extract_f(t0, 1))
        var t0_b = s.nmax(s.float(0.0), s.extract_f(t0, 2))
        s.store_workgroup_u32(lds_rg[0], lds_rg[1], tid, s.pack_f16x2(t0_r, t0_g))
        s.store_workgroup_f32(lds_b[0], lds_b[1], tid, t0_b)

        # Pass 1: threads 0..51 load remaining 52 halo texels (indices 128..179)
        var idx1 = s.iadd(tid, s.uint(128))
        s.begin_if(s.ult(idx1, s.uint(180)))
        var ty1 = s.udiv(idx1, s.uint(18))
        var tx1 = s.isub(idx1, s.imul(ty1, s.uint(18)))
        var rx1 = s.iadd(base_x, tx1)
        var ry1 = s.iadd(base_y, ty1)
        var cx1 = s.umin(max_x, s.select_u(s.ine(rx1, s.uint(0)), s.isub(rx1, s.uint(1)), s.uint(0)))
        var cy1 = s.umin(max_y, s.select_u(s.ine(ry1, s.uint(0)), s.isub(ry1, s.uint(1)), s.uint(0)))
        var t1 = s.texel_fetch_f2d(tex_src, s.uvec2(cx1, cy1), s.uint(0))
        var t1_r = s.nmax(s.float(0.0), s.extract_f(t1, 0))
        var t1_g = s.nmax(s.float(0.0), s.extract_f(t1, 1))
        var t1_b = s.nmax(s.float(0.0), s.extract_f(t1, 2))
        s.store_workgroup_u32(lds_rg[0], lds_rg[1], idx1, s.pack_f16x2(t1_r, t1_g))
        s.store_workgroup_f32(lds_b[0], lds_b[1], idx1, t1_b)
        s.end_if()

        # Uniform workgroup barrier BEFORE any out-of-bounds early return!
        s.workgroup_barrier()
        s.return_if(s.logical_or(s.uge(dx, out_w), s.uge(dy, out_h)))

        var c_idx = s.iadd(s.imul(s.iadd(ly, s.uint(1)), s.uint(18)), s.iadd(lx, s.uint(1)))
        var c_rg = s.unpack_f16x2(s.load_workgroup_u32(lds_rg[0], lds_rg[1], c_idx))
        var r_c = c_rg[0]
        var g_c = c_rg[1]
        var b_c = s.load_workgroup_f32(lds_b[0], lds_b[1], c_idx)
        s.store(fin_r_v, r_c)
        s.store(fin_g_v, g_c)
        s.store(fin_b_v, b_c)

        var do_rcas = s.logical_and(s.fgt(rcas_sharp, s.float(0.001)), s.logical_not(skip_rcas))
        s.begin_if(do_rcas)
        var l_idx = s.isub(c_idx, s.uint(1))
        var r_idx = s.iadd(c_idx, s.uint(1))
        var t_idx = s.isub(c_idx, s.uint(18))
        var b_idx = s.iadd(c_idx, s.uint(18))
        var l_rg = s.unpack_f16x2(s.load_workgroup_u32(lds_rg[0], lds_rg[1], l_idx))
        var r_rg = s.unpack_f16x2(s.load_workgroup_u32(lds_rg[0], lds_rg[1], r_idx))
        var t_rg = s.unpack_f16x2(s.load_workgroup_u32(lds_rg[0], lds_rg[1], t_idx))
        var b_rg = s.unpack_f16x2(s.load_workgroup_u32(lds_rg[0], lds_rg[1], b_idx))
        var lb = s.load_workgroup_f32(lds_b[0], lds_b[1], l_idx)
        var rb = s.load_workgroup_f32(lds_b[0], lds_b[1], r_idx)
        var tb = s.load_workgroup_f32(lds_b[0], lds_b[1], t_idx)
        var bb = s.load_workgroup_f32(lds_b[0], lds_b[1], b_idx)
        var sh = _emit_rcas_5tap_rgb(
            s, r_c, g_c, b_c,
            l_rg[0], l_rg[1], lb,
            r_rg[0], r_rg[1], rb,
            t_rg[0], t_rg[1], tb,
            b_rg[0], b_rg[1], bb,
            rcas_sharp,
        )
        s.store(fin_r_v, sh[0])
        s.store(fin_g_v, sh[1])
        s.store(fin_b_v, sh[2])
        s.end_if()
    else:
        _ = rcas_sharp
        _ = skip_rcas
        s.return_if(s.logical_or(s.uge(dx, out_w), s.uge(dy, out_h)))
        var t_c = s.texel_fetch_f2d(tex_src, s.uvec2(dx, dy), s.uint(0))
        s.store(fin_r_v, s.nmax(s.float(0.0), s.extract_f(t_c, 0)))
        s.store(fin_g_v, s.nmax(s.float(0.0), s.extract_f(t_c, 1)))
        s.store(fin_b_v, s.nmax(s.float(0.0), s.extract_f(t_c, 2)))

    # Exposure + guarded cos^4(theta) lens vignette (0 overhead when vignette == 0)
    var base_exp = s.load_float(b_globals, s.uint(47))
    var auto_exp_on = s.ine(s.load_word(b_globals, s.uint(119)), s.uint(0))
    var adapt_exp = s.load_float(b_post, s.uint(UInt32(AAA_POST_ADAPTED_EXP_WORD)))
    var eff_exp = s.select_f(auto_exp_on, s.fmul(base_exp, adapt_exp), base_exp)

    var exp_v = s.fvar(eff_exp)
    var vig_str = s.load_float(b_globals, s.uint(115))
    s.begin_if(s.fgt(vig_str, s.float(0.0001)))
    var uv_u = s.fdiv(s.fadd(s.float_from_uint(dx), s.float(0.5)), s.float_from_uint(out_w))
    var uv_v = s.fdiv(s.fadd(s.float_from_uint(dy), s.float(0.5)), s.float_from_uint(out_h))
    var tan_x_v = s.load_float(b_globals, s.uint(39))
    var tan_y_v = s.load_float(b_globals, s.uint(43))
    var nx_v = s.fmul(s.fma(uv_u, s.float(2.0), s.float(-1.0)), tan_x_v)
    var ny_v = s.fmul(s.fma(uv_v, s.float(2.0), s.float(-1.0)), tan_y_v)
    var cos2_th = s.select_f(
        s.fgt(s.load_float(b_globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0)),
        s.float(1.0),
        s.fdiv(s.float(1.0), s.fadd(s.float(1.0), s.fma(nx_v, nx_v, s.fmul(ny_v, ny_v)))),
    )
    var cos4_th = s.fmul(cos2_th, cos2_th)
    var vig_mul = s.fma(s.fsub(cos4_th, s.float(1.0)), vig_str, s.float(1.0))
    s.store(exp_v, s.fmul(eff_exp, vig_mul))
    s.end_if()

    var exposure = s.load_f(exp_v)
    var out_srgb = _emit_fast_tonemap_and_srgb_oetf[TONEMAP_MODE](
        s,
        s.fmul(s.load_f(fin_r_v), exposure),
        s.fmul(s.load_f(fin_g_v), exposure),
        s.fmul(s.load_f(fin_b_v), exposure),
        tm_mode,
        disp_mode,
        grade_sat,
        grade_con,
    )
    comptime if DIRECT_SWAPCHAIN:
        s.image_write(swap_img, s.uvec2(dx, dy), s.vec4(out_srgb[0], out_srgb[1], out_srgb[2], s.float(1.0)))
    else:
        var dst_pix = s.iadd(s.imul(dy, out_w), dx)
        var ur = s.umin(s.uint(255), s.saturate_uint(s.fma(out_srgb[0], s.float(255.0), s.float(0.5))))
        var ug = s.umin(s.uint(255), s.saturate_uint(s.fma(out_srgb[1], s.float(255.0), s.float(0.5))))
        var ub = s.umin(s.uint(255), s.saturate_uint(s.fma(out_srgb[2], s.float(255.0), s.float(0.5))))
        var packed = s.bit_or(s.uint(0xFF000000), s.bit_or(s.shl(ur, s.uint(16)), s.bit_or(s.shl(ug, s.uint(8)), ub)))
        s.store_word(b_out_ldr, s.iadd(out_ldr_off, dst_pix), packed)
    return s.finish()


def aaa_display_present_vertex_shader() -> List[UInt32]:
    """Fullscreen triangle vertex shader (`draw(3, 1)`) for direct `VK_KHR_dynamic_rendering` swapchain present."""
    var s = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
    var vid = s.vertex_index()
    var is_v1 = s.ieq(vid, s.uint(1))
    var is_v2 = s.ieq(vid, s.uint(2))
    var cx = s.select_f(is_v1, s.float(3.0), s.float(-1.0))
    var cy = s.select_f(is_v2, s.float(3.0), s.float(-1.0))
    s.write_clip_position(cx, cy, s.float(0.0), s.float(1.0))
    return s.finish()


def aaa_display_present_fragment_shader() -> List[UInt32]:
    """Fullscreen `VK_KHR_dynamic_rendering` fragment tonemapper directly into swapchain color attachment."""
    var s = AaaSpirvModule(MODEL_FRAGMENT, push_words=AAA_PUSH_WORDS, enable_bindless=True, early_depth=False)
    var b_globals = _buffer_readonly(s, BIND_AAA_GLOBALS)
    var b_hdr = _buffer_readonly(s, BIND_AAA_HDR_OUT)
    var b_post = _buffer_readonly(s, BIND_AAA_POST_SCRATCH)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var out_col = s.add_stage_io(STORAGE_OUTPUT, s.type_vec4, location=0, flat=False)

    var fc = s.frag_coord()
    var dst_w = s.push_word(0)
    var dst_h = s.push_word(1)
    var disp_mode = s.push_word(3)
    var grade_sat = s.push_float(8)
    var grade_con = s.push_float(9)
    var is_srgb_rt = s.ine(s.push_word(10), s.uint(0))
    var tm_mode_f = s.push_word(13)
    var cb_mode_f = s.push_word(14)
    var cb_str_f = s.push_float(15)

    var dx = s.umin(s.isub(dst_w, s.uint(1)), s.saturate_uint(s.ffloor(s.extract_f(fc, 0))))
    var dy = s.umin(s.isub(dst_h, s.uint(1)), s.saturate_uint(s.ffloor(s.extract_f(fc, 1))))
    var uv_u = s.fdiv(s.fadd(s.float_from_uint(dx), s.float(0.5)), s.float_from_uint(dst_w))
    var uv_v = s.fdiv(s.fadd(s.float_from_uint(dy), s.float(0.5)), s.float_from_uint(dst_h))

    var dst_pix = s.iadd(s.imul(dy, dst_w), dx)
    var h_base = s.imul(dst_pix, s.uint(8))
    var base_r = s.load_float(b_hdr, h_base)
    var base_g = s.load_float(b_hdr, s.iadd(h_base, s.uint(1)))
    var base_b = s.load_float(b_hdr, s.iadd(h_base, s.uint(2)))
    var fin_r_f = s.fvar(base_r)
    var fin_g_f = s.fvar(base_g)
    var fin_b_f = s.fvar(base_b)
    _emit_vfx_screen_fx(s, b_globals, b_hdr, dst_w, dst_h, uv_u, uv_v, base_r, base_g, base_b, fin_r_f, fin_g_f, fin_b_f)

    var base_exp = s.load_float(b_globals, s.uint(47))
    var auto_exp_on = s.ine(s.load_word(b_globals, s.uint(119)), s.uint(0))
    var adapt_exp = s.load_float(b_post, s.uint(UInt32(AAA_POST_ADAPTED_EXP_WORD)))
    var eff_exp = s.select_f(auto_exp_on, s.fmul(base_exp, adapt_exp), base_exp)

    var vig_str = s.load_float(b_globals, s.uint(115))
    var tan_x_v = s.load_float(b_globals, s.uint(39))
    var tan_y_v = s.load_float(b_globals, s.uint(43))
    var nx_v = s.fmul(s.fma(uv_u, s.float(2.0), s.float(-1.0)), tan_x_v)
    var ny_v = s.fmul(s.fma(uv_v, s.float(2.0), s.float(-1.0)), tan_y_v)
    var cos2_th = s.select_f(s.fgt(s.load_float(b_globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0)), s.float(1.0), s.fdiv(s.float(1.0), s.fadd(s.float(1.0), s.fma(nx_v, nx_v, s.fmul(ny_v, ny_v)))))
    var cos4_th = s.fmul(cos2_th, cos2_th)
    var vig_mul = s.fma(s.fsub(cos4_th, s.float(1.0)), vig_str, s.float(1.0))
    var exposure = s.fmul(eff_exp, vig_mul)

    var exp_r = s.fmul(s.load_f(fin_r_f), exposure)
    var exp_g = s.fmul(s.load_f(fin_g_f), exposure)
    var exp_b = s.fmul(s.load_f(fin_b_f), exposure)

    var raw_peak_nits_d = s.push_float(11)
    var raw_pw_nits_d = s.push_float(12)
    var peak_nits_d = s.select_f(s.fgt(raw_peak_nits_d, s.float(1.0)), raw_peak_nits_d, s.float(1000.0))
    var pw_nits_d = s.select_f(s.fgt(raw_pw_nits_d, s.float(1.0)), raw_pw_nits_d, s.float(203.0))

    var out_r = s.fvar(s.float(0.0))
    var out_g = s.fvar(s.float(0.0))
    var out_b = s.fvar(s.float(0.0))
    var is_hdr_mode = s.logical_or(
        s.ieq(disp_mode, s.uint(AAA_DISPLAY_HDR10_PQ)),
        s.ieq(disp_mode, s.uint(AAA_DISPLAY_EXTENDED_SCRGB_FP16)),
    )
    s.begin_if(is_hdr_mode)
    # Unified HDR10 PQ + Extended Linear scRGB FP16: linear tonemap -> linear-light LMS daltonize -> sRGB OETF -> Grade -> 3D LUT -> Output OETF/Scale
    var hdr_peak_scale = s.nmax(s.float(1.0), s.fdiv(peak_nits_d, pw_nits_d))
    var hdr_inv_peak = s.fdiv(s.float(1.0), hdr_peak_scale)
    var tm_fh_lin = _emit_selected_tonemap_linear(
        s,
        tm_mode_f,
        s.fmul(exp_r, hdr_inv_peak),
        s.fmul(exp_g, hdr_inv_peak),
        s.fmul(exp_b, hdr_inv_peak),
    )
    var cb_fh_lin = _emit_colorblind_daltonize(s, cb_mode_f, cb_str_f, tm_fh_lin[0], tm_fh_lin[1], tm_fh_lin[2])
    var gr_d = _emit_display_grade(
        s,
        _emit_srgb_oetf(s, cb_fh_lin[0]),
        _emit_srgb_oetf(s, cb_fh_lin[1]),
        _emit_srgb_oetf(s, cb_fh_lin[2]),
        grade_sat,
        grade_con,
    )
    var hr_d = s.fvar(s.nclamp(gr_d[0], s.float(0.0), s.float(1.0)))
    var hg_d = s.fvar(s.nclamp(gr_d[1], s.float(0.0), s.float(1.0)))
    var hb_d = s.fvar(s.nclamp(gr_d[2], s.float(0.0), s.float(1.0)))
    var lut_flags_d = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_FLAGS_WORD)))
    var lut_slot_d = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_SLOT_WORD)))
    var lut_int_d = s.nclamp(s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_LUT3D_INTENSITY_WORD))), s.float(0.0), s.float(1.0))
    var do_lut_d = s.logical_and(
        s.ine(s.bit_and(lut_flags_d, s.uint(UInt32(LUT3D_FLAG_ENABLE))), s.uint(0)),
        s.logical_and(s.ult(lut_slot_d, s.uint(UInt32(AAA_MAX_BINDLESS))), s.fgt(lut_int_d, s.float(0.0001))),
    )
    s.begin_if(do_lut_d)
    var dcr = s.load_f(hr_d); var dcg = s.load_f(hg_d); var dcb = s.load_f(hb_d)
    var dlut = emit_sample_lut3d_32_spv(s, bindless_arr, lut_slot_d, dcr, dcg, dcb)
    s.store(hr_d, s.nclamp(s.fma(s.fsub(dlut[0], dcr), lut_int_d, dcr), s.float(0.0), s.float(1.0)))
    s.store(hg_d, s.nclamp(s.fma(s.fsub(dlut[1], dcg), lut_int_d, dcg), s.float(0.0), s.float(1.0)))
    s.store(hb_d, s.nclamp(s.fma(s.fsub(dlut[2], dcb), lut_int_d, dcb), s.float(0.0), s.float(1.0)))
    s.end_if()
    var lr_d = s.fmul(s.fpow(s.nmax(s.float(0.0), s.load_f(hr_d)), s.float(2.2)), hdr_peak_scale)
    var lg_d = s.fmul(s.fpow(s.nmax(s.float(0.0), s.load_f(hg_d)), s.float(2.2)), hdr_peak_scale)
    var lb_d = s.fmul(s.fpow(s.nmax(s.float(0.0), s.load_f(hb_d)), s.float(2.2)), hdr_peak_scale)
    s.begin_if(s.ieq(disp_mode, s.uint(AAA_DISPLAY_HDR10_PQ)))
    var r2020 = s.fma(lr_d, s.float(0.627404), s.fma(lg_d, s.float(0.329283), s.fmul(lb_d, s.float(0.043313))))
    var g2020 = s.fma(lr_d, s.float(0.069097), s.fma(lg_d, s.float(0.919540), s.fmul(lb_d, s.float(0.011362))))
    var b2020 = s.fma(lr_d, s.float(0.016391), s.fma(lg_d, s.float(0.088013), s.fmul(lb_d, s.float(0.895595))))
    s.store(out_r, _emit_st2084_pq_oetf(s, r2020))
    s.store(out_g, _emit_st2084_pq_oetf(s, g2020))
    s.store(out_b, _emit_st2084_pq_oetf(s, b2020))
    s.begin_else()
    # Extended Linear scRGB FP16: 1.0 == 80 nits, paper_white == pw_nits / 80.0
    var scrgb_pw = s.fdiv(pw_nits_d, s.float(80.0))
    s.store(out_r, s.fmul(lr_d, scrgb_pw))
    s.store(out_g, s.fmul(lg_d, scrgb_pw))
    s.store(out_b, s.fmul(lb_d, scrgb_pw))
    s.end_if()
    s.begin_else()
    var lin_r = s.fvar(s.float(0.0))
    var lin_g = s.fvar(s.float(0.0))
    var lin_b = s.fvar(s.float(0.0))
    s.begin_if(s.ieq(disp_mode, s.uint(AAA_DISPLAY_LINEAR_SRGB)))
    s.store(lin_r, s.nclamp(exp_r, s.float(0.0), s.float(1.0)))
    s.store(lin_g, s.nclamp(exp_g, s.float(0.0), s.float(1.0)))
    s.store(lin_b, s.nclamp(exp_b, s.float(0.0), s.float(1.0)))
    s.begin_else()
    var tm_f = _emit_selected_tonemap_linear(s, tm_mode_f, exp_r, exp_g, exp_b)
    s.store(lin_r, tm_f[0]); s.store(lin_g, tm_f[1]); s.store(lin_b, tm_f[2])
    s.end_if()
    var cb_fs = _emit_colorblind_daltonize(s, cb_mode_f, cb_str_f, s.load_f(lin_r), s.load_f(lin_g), s.load_f(lin_b))
    var graded = _emit_display_grade(
        s,
        _emit_srgb_oetf(s, cb_fs[0]),
        _emit_srgb_oetf(s, cb_fs[1]),
        _emit_srgb_oetf(s, cb_fs[2]),
        grade_sat,
        grade_con,
    )
    var cr = s.nclamp(graded[0], s.float(0.0), s.float(1.0))
    var cg = s.nclamp(graded[1], s.float(0.0), s.float(1.0))
    var cb = s.nclamp(graded[2], s.float(0.0), s.float(1.0))
    s.store(out_r, s.select_f(is_srgb_rt, s.fpow(s.nmax(cr, s.float(1e-6)), s.float(2.2)), cr))
    s.store(out_g, s.select_f(is_srgb_rt, s.fpow(s.nmax(cg, s.float(1e-6)), s.float(2.2)), cg))
    s.store(out_b, s.select_f(is_srgb_rt, s.fpow(s.nmax(cb, s.float(1e-6)), s.float(2.2)), cb))
    s.end_if()

    emit(s.code, OP_STORE, out_col[1], s.vec4(s.load_f(out_r), s.load_f(out_g), s.load_f(out_b), s.float(1.0)))
    return s.finish()


# ============================================================================
# AAA Color Science Metrology: 24-Patch Macbeth ColorChecker & CIEDE2000 (ΔE00)
# ============================================================================

@always_inline
def srgb_u8_to_linear(c8: Int) -> Float32:
    var s = Float32(max(0, min(255, c8))) / Float32(255.0)
    if s <= Float32(0.04045):
        return s / Float32(12.92)
    return exp(log((s + Float32(0.055)) / Float32(1.055)) * Float32(2.4))


def linear_rgb_to_cielab_d65(rgb: Vec3) -> Vec3:
    """Converts linear `Rec.709` `(R, G, B)` under D65 white (`1.0, 1.0, 1.0`) to `CIELAB (L*, a*, b*)`."""
    var x = (rgb.x * Float32(0.4124564) + rgb.y * Float32(0.3575761) + rgb.z * Float32(0.1804375)) / Float32(0.95047)
    var y = (rgb.x * Float32(0.2126729) + rgb.y * Float32(0.7151522) + rgb.z * Float32(0.0721750)) / Float32(1.00000)
    var z = (rgb.x * Float32(0.0193339) + rgb.y * Float32(0.1191920) + rgb.z * Float32(0.9503041)) / Float32(1.08883)

    var vals = [x, y, z]
    var f = Array[Float32, 3](fill=0.0)
    for k in range(3):
        var t = max(Float32(0.0), vals[k])
        if t > Float32(0.008856):
            f[k] = exp(log(t) / Float32(3.0))
        else:
            f[k] = Float32(7.787) * t + Float32(16.0 / 116.0)

    var l_star = Float32(116.0) * f[1] - Float32(16.0)
    var a_star = Float32(500.0) * (f[0] - f[1])
    var b_star = Float32(200.0) * (f[1] - f[2])
    return Vec3(l_star, a_star, b_star)


def ciede2000_delta_e(lab1: Vec3, lab2: Vec3) -> Float32:
    """Official CIE 2000 (`CIEDE2000` / `ΔE00`) perceptual color difference metric."""
    var l1 = Float64(lab1.x); var a1 = Float64(lab1.y); var b1 = Float64(lab1.z)
    var l2 = Float64(lab2.x); var a2 = Float64(lab2.y); var b2 = Float64(lab2.z)

    var c1 = sqrt(a1 * a1 + b1 * b1)
    var c2 = sqrt(a2 * a2 + b2 * b2)
    var c_bar = (c1 + c2) * 0.5
    var c_bar7 = c_bar * c_bar * c_bar * c_bar * c_bar * c_bar * c_bar
    var p25_7 = 6103515625.0  # 25^7
    var g = 0.5 * (1.0 - sqrt(c_bar7 / (c_bar7 + p25_7)))

    var a1p = (1.0 + g) * a1
    var a2p = (1.0 + g) * a2
    var c1p = sqrt(a1p * a1p + b1 * b1)
    var c2p = sqrt(a2p * a2p + b2 * b2)

    var deg2rad = 3.141592653589793 / 180.0
    var rad2deg = 180.0 / 3.141592653589793
    var h1p = atan2(b1, a1p) * rad2deg
    if h1p < 0.0: h1p += 360.0
    var h2p = atan2(b2, a2p) * rad2deg
    if h2p < 0.0: h2p += 360.0

    var dlp = l2 - l1
    var dcp = c2p - c1p
    var dhp_deg = 0.0
    if c1p * c2p > 1e-10:
        if abs(h2p - h1p) <= 180.0:
            dhp_deg = h2p - h1p
        elif h2p - h1p > 180.0:
            dhp_deg = h2p - h1p - 360.0
        else:
            dhp_deg = h2p - h1p + 360.0
    var d_hp = 2.0 * sqrt(c1p * c2p) * sin(dhp_deg * 0.5 * deg2rad)

    var l_bar = (l1 + l2) * 0.5
    var cp_bar = (c1p + c2p) * 0.5
    var hp_bar = h1p + h2p
    if c1p * c2p > 1e-10:
        if abs(h1p - h2p) <= 180.0:
            hp_bar = (h1p + h2p) * 0.5
        elif h1p + h2p < 360.0:
            hp_bar = (h1p + h2p + 360.0) * 0.5
        else:
            hp_bar = (h1p + h2p - 360.0) * 0.5

    var t_big = (
        1.0
        - 0.17 * cos((hp_bar - 30.0) * deg2rad)
        + 0.24 * cos((2.0 * hp_bar) * deg2rad)
        + 0.32 * cos((3.0 * hp_bar + 6.0) * deg2rad)
        - 0.20 * cos((4.0 * hp_bar - 63.0) * deg2rad)
    )
    var d_theta = 30.0 * exp(-(((hp_bar - 275.0) / 25.0) * ((hp_bar - 275.0) / 25.0)))
    var cp_bar7 = cp_bar * cp_bar * cp_bar * cp_bar * cp_bar * cp_bar * cp_bar
    var r_c = 2.0 * sqrt(cp_bar7 / (cp_bar7 + p25_7))
    var lm50_2 = (l_bar - 50.0) * (l_bar - 50.0)
    var s_l = 1.0 + (0.015 * lm50_2) / sqrt(20.0 + lm50_2)
    var s_c = 1.0 + 0.045 * cp_bar
    var s_h = 1.0 + 0.015 * cp_bar * t_big
    var r_t = -sin(2.0 * d_theta * deg2rad) * r_c

    var nl = dlp / s_l
    var nc = dcp / s_c
    var nh = d_hp / s_h
    return Float32(sqrt(max(0.0, nl * nl + nc * nc + nh * nh + r_t * nc * nh)))


def macbeth_colorchecker_24_srgb() -> List[UInt32]:
    """Standard 24-Patch X-Rite / GretagMacbeth ColorChecker D65 sRGB values (`0xFFRRGGBB`)."""
    var p = List[UInt32]()
    p.append(0xFF735244); p.append(0xFFC29682); p.append(0xFF627A9D); p.append(0xFF576C43)
    p.append(0xFF8580B1); p.append(0xFF67BDAA); p.append(0xFFD67E2C); p.append(0xFF505BA6)
    p.append(0xFFC15A63); p.append(0xFF5E3C6C); p.append(0xFF9DBC40); p.append(0xFFE0A32E)
    p.append(0xFF383D96); p.append(0xFF469449); p.append(0xFFAF363C); p.append(0xFFE7C71F)
    p.append(0xFFBB5695); p.append(0xFF0885A1); p.append(0xFFF3F3F2); p.append(0xFFC8C8C8)
    p.append(0xFFA0A0A0); p.append(0xFF7A7A79); p.append(0xFF555555); p.append(0xFF343434)
    return p^


# ============================================================================
# 5. Pure-Mojo Adobe `.cube` 3D LUT Parser, `32^3` Trilinear/Tetrahedral
#    Sampler, Upload Descriptor, Built-In Artistic LUTs & Opt-In GPU Pass
# ============================================================================

comptime LUT3D_DEFAULT_SIZE: Int = 32
comptime LUT3D_ATLAS_WIDTH: Int = 1024  # 32 * 32 horizontal B-slice strip
comptime LUT3D_ATLAS_HEIGHT: Int = 32
comptime AAA_GLOBALS_LUT_GRADE_WORD: Int = 3824
comptime LUT3D_FLAG_ENABLE: UInt32 = 1
comptime LUT3D_FLAG_CDL_ENABLE: UInt32 = 2
comptime AAA_GLOBALS_LUT3D_FLAGS_WORD: Int = 3832
comptime AAA_GLOBALS_LUT3D_SLOT_WORD: Int = 3833
comptime AAA_GLOBALS_LUT3D_INTENSITY_WORD: Int = 3834


@always_inline
def _clamp01_lut(v: Float32) -> Float32:
    if not isfinite(v):
        return Float32(0.0)
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _lut_u8(v: Float32) -> UInt8:
    return UInt8(max(0, min(255, Int(_clamp01_lut(v) * Float32(255.0) + Float32(0.5)))))


struct Lut3DUploadDesc(Copyable, Movable):
    """GPU upload descriptor for a `size^3` 3D LUT packed as a `(size*size) x size` 2D strip
    for zero-new-binding upload into `BIND_AAA_BINDLESS_TEX` (e.g. `1024x32` RGBA8 / RGBA16F)."""
    var size: Int
    var atlas_width: Int
    var atlas_height: Int
    var rgba8_pixels: List[UInt8]
    var rgba32f_pixels: List[Float32]

    def __init__(out self, size: Int = LUT3D_DEFAULT_SIZE):
        var s = max(2, size)
        self.size = s
        self.atlas_width = s * s
        self.atlas_height = s
        self.rgba8_pixels = List[UInt8]()
        self.rgba32f_pixels = List[Float32]()


struct CubeLut3D(Copyable, Movable):
    """Pure-Mojo Adobe `.cube` 3D LUT (`R`-fastest, `G`-middle, `B`-slowest ordering)."""
    var title: String
    var size: Int
    var domain_min: Vec3
    var domain_max: Vec3
    var entries: List[Vec3]
    var valid: Bool
    var error: String

    def __init__(out self, title: String = "Identity", size: Int = LUT3D_DEFAULT_SIZE):
        self.title = title
        self.size = size
        self.domain_min = Vec3(0.0, 0.0, 0.0)
        self.domain_max = Vec3(1.0, 1.0, 1.0)
        self.entries = List[Vec3]()
        self.valid = False
        self.error = String("")

    @always_inline
    def at(self, r: Int, g: Int, b: Int) -> Vec3:
        if not self.valid or self.size <= 0:
            return Vec3(0.0, 0.0, 0.0)
        var s = self.size
        var cr = max(0, min(s - 1, r))
        var cg = max(0, min(s - 1, g))
        var cb = max(0, min(s - 1, b))
        return self.entries[cr + cg * s + cb * s * s]

    def _norm_domain(self, rgb: Vec3) -> Vec3:
        var span_r = max(Float32(1e-6), self.domain_max.x - self.domain_min.x)
        var span_g = max(Float32(1e-6), self.domain_max.y - self.domain_min.y)
        var span_b = max(Float32(1e-6), self.domain_max.z - self.domain_min.z)
        return Vec3(
            _clamp01_lut((rgb.x - self.domain_min.x) / span_r),
            _clamp01_lut((rgb.y - self.domain_min.y) / span_g),
            _clamp01_lut((rgb.z - self.domain_min.z) / span_b),
        )

    def sample_trilinear(self, rgb: Vec3) -> Vec3:
        """Exact 8-corner trilinear interpolation over the 3D LUT lattice."""
        if not self.valid or self.size < 2 or len(self.entries) != self.size * self.size * self.size:
            return Vec3(_clamp01_lut(rgb.x), _clamp01_lut(rgb.y), _clamp01_lut(rgb.z))
        var uvw = self._norm_domain(rgb)
        var scale = Float32(self.size - 1)
        var fx = uvw.x * scale
        var fy = uvw.y * scale
        var fz = uvw.z * scale
        var x0 = max(0, min(self.size - 1, Int(fx)))
        var y0 = max(0, min(self.size - 1, Int(fy)))
        var z0 = max(0, min(self.size - 1, Int(fz)))
        var x1 = min(self.size - 1, x0 + 1)
        var y1 = min(self.size - 1, y0 + 1)
        var z1 = min(self.size - 1, z0 + 1)
        var tx = max(Float32(0.0), min(Float32(1.0), fx - Float32(x0)))
        var ty = max(Float32(0.0), min(Float32(1.0), fy - Float32(y0)))
        var tz = max(Float32(0.0), min(Float32(1.0), fz - Float32(z0)))

        var c000 = self.at(x0, y0, z0)
        var c100 = self.at(x1, y0, z0)
        var c010 = self.at(x0, y1, z0)
        var c110 = self.at(x1, y1, z0)
        var c001 = self.at(x0, y0, z1)
        var c101 = self.at(x1, y0, z1)
        var c011 = self.at(x0, y1, z1)
        var c111 = self.at(x1, y1, z1)

        var c00 = c000 + (c100 - c000) * tx
        var c10 = c010 + (c110 - c010) * tx
        var c01 = c001 + (c101 - c001) * tx
        var c11 = c011 + (c111 - c011) * tx
        var c0 = c00 + (c10 - c00) * ty
        var c1 = c01 + (c11 - c01) * ty
        return c0 + (c1 - c0) * tz

    def sample_tetrahedral(self, rgb: Vec3) -> Vec3:
        """Exact 6-simplex tetrahedral interpolation (zero diagonal banding artifacts)."""
        if not self.valid or self.size < 2 or len(self.entries) != self.size * self.size * self.size:
            return Vec3(_clamp01_lut(rgb.x), _clamp01_lut(rgb.y), _clamp01_lut(rgb.z))
        var uvw = self._norm_domain(rgb)
        var scale = Float32(self.size - 1)
        var fx = uvw.x * scale
        var fy = uvw.y * scale
        var fz = uvw.z * scale
        var x0 = max(0, min(self.size - 1, Int(fx)))
        var y0 = max(0, min(self.size - 1, Int(fy)))
        var z0 = max(0, min(self.size - 1, Int(fz)))
        var x1 = min(self.size - 1, x0 + 1)
        var y1 = min(self.size - 1, y0 + 1)
        var z1 = min(self.size - 1, z0 + 1)
        var dx = max(Float32(0.0), min(Float32(1.0), fx - Float32(x0)))
        var dy = max(Float32(0.0), min(Float32(1.0), fy - Float32(y0)))
        var dz = max(Float32(0.0), min(Float32(1.0), fz - Float32(z0)))

        var c000 = self.at(x0, y0, z0)
        var c111 = self.at(x1, y1, z1)
        if dx >= dy:
            if dy >= dz:
                var c100 = self.at(x1, y0, z0)
                var c110 = self.at(x1, y1, z0)
                return c000 + (c100 - c000) * dx + (c110 - c100) * dy + (c111 - c110) * dz
            elif dx >= dz:
                var c100 = self.at(x1, y0, z0)
                var c101 = self.at(x1, y0, z1)
                return c000 + (c100 - c000) * dx + (c111 - c101) * dy + (c101 - c100) * dz
            else:
                var c001 = self.at(x0, y0, z1)
                var c101 = self.at(x1, y0, z1)
                return c000 + (c101 - c001) * dx + (c111 - c101) * dy + (c001 - c000) * dz
        else:
            if dz >= dy:
                var c001 = self.at(x0, y0, z1)
                var c011 = self.at(x0, y1, z1)
                return c000 + (c111 - c011) * dx + (c011 - c001) * dy + (c001 - c000) * dz
            elif dz >= dx:
                var c010 = self.at(x0, y1, z0)
                var c011 = self.at(x0, y1, z1)
                return c000 + (c111 - c011) * dx + (c010 - c000) * dy + (c011 - c010) * dz
            else:
                var c010 = self.at(x0, y1, z0)
                var c110 = self.at(x1, y1, z0)
                return c000 + (c110 - c010) * dx + (c010 - c000) * dy + (c111 - c110) * dz

    def resample(self, target_size: Int = LUT3D_DEFAULT_SIZE) -> CubeLut3D:
        """Resamples any valid `N^3` `.cube` LUT into an exact `target_size^3` lattice (e.g. `32^3`)."""
        var ts = max(2, min(64, target_size))
        var out = CubeLut3D(self.title, ts)
        if not self.valid:
            out.error = self.error
            return out^
        var inv = Float32(1.0) / Float32(ts - 1)
        out.entries = List[Vec3](capacity=ts * ts * ts)
        for b in range(ts):
            var fb = Float32(b) * inv
            for g in range(ts):
                var fg = Float32(g) * inv
                for r in range(ts):
                    var fr = Float32(r) * inv
                    var dom_rgb = Vec3(
                        self.domain_min.x + (self.domain_max.x - self.domain_min.x) * fr,
                        self.domain_min.y + (self.domain_max.y - self.domain_min.y) * fg,
                        self.domain_min.z + (self.domain_max.z - self.domain_min.z) * fb,
                    )
                    out.entries.append(self.sample_trilinear(dom_rgb))
        out.valid = True
        return out^

    def build_upload_desc_32(self) -> Lut3DUploadDesc:
        """Builds a `1024x32` (`32^3` B-slice horizontal strip) GPU upload descriptor."""
        var lut32 = self.copy() if (self.valid and self.size == LUT3D_DEFAULT_SIZE) else self.resample(LUT3D_DEFAULT_SIZE)
        var desc = Lut3DUploadDesc(LUT3D_DEFAULT_SIZE)
        var w = desc.atlas_width
        var h = desc.atlas_height
        desc.rgba8_pixels = List[UInt8](length=w * h * 4, fill=0)
        desc.rgba32f_pixels = List[Float32](length=w * h * 4, fill=Float32(0.0))
        if not lut32.valid:
            return desc^
        for y in range(h):
            for b in range(LUT3D_DEFAULT_SIZE):
                for r in range(LUT3D_DEFAULT_SIZE):
                    var x = b * LUT3D_DEFAULT_SIZE + r
                    var c = lut32.at(r, y, b)
                    var off = (y * w + x) * 4
                    desc.rgba8_pixels[off] = _lut_u8(c.x)
                    desc.rgba8_pixels[off + 1] = _lut_u8(c.y)
                    desc.rgba8_pixels[off + 2] = _lut_u8(c.z)
                    desc.rgba8_pixels[off + 3] = UInt8(255)
                    desc.rgba32f_pixels[off] = _clamp01_lut(c.x)
                    desc.rgba32f_pixels[off + 1] = _clamp01_lut(c.y)
                    desc.rgba32f_pixels[off + 2] = _clamp01_lut(c.z)
                    desc.rgba32f_pixels[off + 3] = Float32(1.0)
        return desc^


def _split_ws_tokens(line: String) -> List[String]:
    var out = List[String]()
    var b = line.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        while i < n and (b[i] == 32 or b[i] == 9 or b[i] == 13):
            i += 1
        var start = i
        while i < n and b[i] != 32 and b[i] != 9 and b[i] != 13:
            i += 1
        if i > start:
            out.append(String(line[byte=start:i]))
    return out^


def parse_cube_lut_3d(text: String) -> CubeLut3D:
    """Pure-Mojo Adobe `.cube` 3D LUT parser (`TITLE`, `LUT_3D_SIZE`, `DOMAIN_MIN`/`MAX`, RGB triples)."""
    var lut = CubeLut3D("Untitled", 0)
    var expected_count = 0
    for raw_line in text.split("\n"):
        var line = String(String(raw_line).strip())
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        var hash_pos = line.find("#").or_else(-1)
        if hash_pos >= 0:
            line = String(String(line[byte=0:hash_pos]).strip())
            if line.byte_length() == 0:
                continue
        if line.startswith("TITLE"):
            var rest = String(String(line[byte=5:]).strip())
            if rest.byte_length() >= 2 and rest.startswith('"') and rest.endswith('"'):
                var unquoted = String(rest[byte = 1 : rest.byte_length() - 1])
                rest = unquoted^
            lut.title = rest
            continue
        var toks = _split_ws_tokens(line)
        if len(toks) == 0:
            continue
        var kw = toks[0]
        if kw == "LUT_1D_SIZE":
            lut.error = String("1D .cube LUTs are not supported; expected LUT_3D_SIZE")
            return lut^
        if kw == "LUT_3D_SIZE":
            if len(toks) < 2:
                lut.error = String("LUT_3D_SIZE missing integer dimension")
                return lut^
            try:
                var sz = Int(toks[1])
                if sz < 2 or sz > 129:
                    lut.error = String("LUT_3D_SIZE out of range [2..129]")
                    return lut^
                lut.size = sz
                expected_count = sz * sz * sz
                lut.entries = List[Vec3](capacity=expected_count)
            except:
                lut.error = String("invalid LUT_3D_SIZE integer")
                return lut^
            continue
        if kw == "DOMAIN_MIN":
            if len(toks) < 4:
                lut.error = String("DOMAIN_MIN requires 3 floats")
                return lut^
            try:
                lut.domain_min = Vec3(Float32(Float64(toks[1])), Float32(Float64(toks[2])), Float32(Float64(toks[3])))
            except:
                lut.error = String("invalid DOMAIN_MIN float")
                return lut^
            continue
        if kw == "DOMAIN_MAX":
            if len(toks) < 4:
                lut.error = String("DOMAIN_MAX requires 3 floats")
                return lut^
            try:
                lut.domain_max = Vec3(Float32(Float64(toks[1])), Float32(Float64(toks[2])), Float32(Float64(toks[3])))
            except:
                lut.error = String("invalid DOMAIN_MAX float")
                return lut^
            continue
        if len(toks) >= 3:
            try:
                var r = Float32(Float64(toks[0]))
                var g = Float32(Float64(toks[1]))
                var b = Float32(Float64(toks[2]))
                if not (isfinite(r) and isfinite(g) and isfinite(b)):
                    lut.error = String("non-finite RGB entry in .cube LUT")
                    return lut^
                lut.entries.append(Vec3(r, g, b))
            except:
                lut.error = String("malformed line in .cube LUT: ") + line
                return lut^
        else:
            lut.error = String("malformed line in .cube LUT: ") + line
            return lut^

    if lut.size < 2:
        lut.error = String("missing LUT_3D_SIZE header")
        return lut^
    if len(lut.entries) != expected_count:
        lut.error = (
            String("entry count mismatch: expected ")
            + String(expected_count)
            + ", got "
            + String(len(lut.entries))
        )
        return lut^
    if (
        lut.domain_max.x <= lut.domain_min.x
        or lut.domain_max.y <= lut.domain_min.y
        or lut.domain_max.z <= lut.domain_min.z
    ):
        lut.error = String("DOMAIN_MAX must exceed DOMAIN_MIN on all axes")
        return lut^
    lut.valid = True
    return lut^


def serialize_cube_lut_3d(lut: CubeLut3D) -> String:
    """Serializes a `CubeLut3D` to standard Adobe `.cube` text format."""
    var out = String('TITLE "') + lut.title + '"\n'
    out += "LUT_3D_SIZE " + String(lut.size) + "\n"
    out += (
        "DOMAIN_MIN "
        + String(Float64(lut.domain_min.x))
        + " "
        + String(Float64(lut.domain_min.y))
        + " "
        + String(Float64(lut.domain_min.z))
        + "\n"
    )
    out += (
        "DOMAIN_MAX "
        + String(Float64(lut.domain_max.x))
        + " "
        + String(Float64(lut.domain_max.y))
        + " "
        + String(Float64(lut.domain_max.z))
        + "\n"
    )
    for i in range(len(lut.entries)):
        ref e = lut.entries[i]
        out += String(Float64(e.x)) + " " + String(Float64(e.y)) + " " + String(Float64(e.z)) + "\n"
    return out^


@always_inline
def _smoothstep_cpu(e0: Float32, e1: Float32, x: Float32) -> Float32:
    var t = _clamp01_lut((x - e0) / max(Float32(1e-6), e1 - e0))
    return t * t * (Float32(3.0) - Float32(2.0) * t)


def make_lut3d_identity(size: Int = LUT3D_DEFAULT_SIZE) -> CubeLut3D:
    """Zero-asset exact identity `size^3` 3D LUT."""
    var s = max(2, min(64, size))
    var lut = CubeLut3D("Flint Identity", s)
    var inv = Float32(1.0) / Float32(s - 1)
    lut.entries = List[Vec3](capacity=s * s * s)
    for b in range(s):
        var fb = Float32(b) * inv
        for g in range(s):
            var fg = Float32(g) * inv
            for r in range(s):
                lut.entries.append(Vec3(Float32(r) * inv, fg, fb))
    lut.valid = True
    return lut^


def make_lut3d_cinematic_teal_orange(size: Int = LUT3D_DEFAULT_SIZE) -> CubeLut3D:
    """Zero-asset blockbuster teal-shadow / warm-amber-highlight cinematic `32^3` 3D LUT."""
    var s = max(2, min(64, size))
    var lut = CubeLut3D("Flint Cinematic Teal-Orange", s)
    var inv = Float32(1.0) / Float32(s - 1)
    lut.entries = List[Vec3](capacity=s * s * s)
    for b in range(s):
        var fb = Float32(b) * inv
        for g in range(s):
            var fg = Float32(g) * inv
            for r in range(s):
                var fr = Float32(r) * inv
                var luma = fr * Float32(0.2126) + fg * Float32(0.7152) + fb * Float32(0.0722)
                var shadow_w = Float32(1.0) - _smoothstep_cpu(Float32(0.05), Float32(0.55), luma)
                var hi_w = _smoothstep_cpu(Float32(0.35), Float32(0.95), luma)
                # Subtle S-curve contrast around 0.5
                var cr = _clamp01_lut(fr + (fr - Float32(0.5)) * Float32(0.14) - shadow_w * Float32(0.09) + hi_w * Float32(0.10))
                var cg = _clamp01_lut(fg + (fg - Float32(0.5)) * Float32(0.10) + shadow_w * Float32(0.03) + hi_w * Float32(0.03))
                var cb = _clamp01_lut(fb + (fb - Float32(0.5)) * Float32(0.12) + shadow_w * Float32(0.11) - hi_w * Float32(0.10))
                lut.entries.append(Vec3(cr, cg, cb))
    lut.valid = True
    return lut^


def make_lut3d_warm_filmic(size: Int = LUT3D_DEFAULT_SIZE) -> CubeLut3D:
    """Zero-asset Kodak 2383-inspired warm filmic print `32^3` 3D LUT."""
    var s = max(2, min(64, size))
    var lut = CubeLut3D("Flint Warm Filmic", s)
    var inv = Float32(1.0) / Float32(s - 1)
    lut.entries = List[Vec3](capacity=s * s * s)
    for b in range(s):
        var fb = Float32(b) * inv
        for g in range(s):
            var fg = Float32(g) * inv
            for r in range(s):
                var fr = Float32(r) * inv
                var luma = fr * Float32(0.2126) + fg * Float32(0.7152) + fb * Float32(0.0722)
                var toe_lift = Float32(0.025) * (Float32(1.0) - luma) * (Float32(1.0) - luma)
                var warm = _smoothstep_cpu(Float32(0.20), Float32(0.90), luma)
                var sr = _clamp01_lut(fr * Float32(1.04) + toe_lift + warm * Float32(0.05))
                var sg = _clamp01_lut(fg * Float32(1.00) + toe_lift * Float32(0.95) + warm * Float32(0.015))
                var sb = _clamp01_lut(fb * Float32(0.92) + toe_lift * Float32(0.85) - warm * Float32(0.045))
                lut.entries.append(Vec3(sr, sg, sb))
    lut.valid = True
    return lut^


def make_lut3d_anime_pastel(size: Int = LUT3D_DEFAULT_SIZE) -> CubeLut3D:
    """Zero-asset airy pastel anime / Ghibli look `32^3` 3D LUT."""
    var s = max(2, min(64, size))
    var lut = CubeLut3D("Flint Anime Pastel", s)
    var inv = Float32(1.0) / Float32(s - 1)
    lut.entries = List[Vec3](capacity=s * s * s)
    for b in range(s):
        var fb = Float32(b) * inv
        for g in range(s):
            var fg = Float32(g) * inv
            for r in range(s):
                var fr = Float32(r) * inv
                var luma = fr * Float32(0.2126) + fg * Float32(0.7152) + fb * Float32(0.0722)
                var lift = Float32(0.06) * (Float32(1.0) - luma)
                # Gentle pastel chroma boost + luminous sky-cyan lift
                var sat = Float32(1.12)
                var pr = _clamp01_lut(luma + (fr - luma) * sat + lift * Float32(1.05))
                var pg = _clamp01_lut(luma + (fg - luma) * sat + lift * Float32(1.02))
                var pb = _clamp01_lut(luma + (fb - luma) * sat + lift * Float32(1.12) + _smoothstep_cpu(Float32(0.55), Float32(1.0), luma) * Float32(0.04))
                lut.entries.append(Vec3(pr, pg, pb))
    lut.valid = True
    return lut^


def make_lut3d_preset(name: String, size: Int = LUT3D_DEFAULT_SIZE) -> CubeLut3D:
    """Creates a built-in zero-asset `32^3` 3D LUT by preset name."""
    if name == "teal_orange" or name == "cinematic_teal_orange":
        return make_lut3d_cinematic_teal_orange(size)
    if name == "warm_filmic" or name == "kodak_2383":
        return make_lut3d_warm_filmic(size)
    if name == "anime_pastel" or name == "ghibli_pastel":
        return make_lut3d_anime_pastel(size)
    return make_lut3d_identity(size)


def emit_sample_lut3d_32_spv(
    mut s: AaaSpirvModule,
    bindless_arr: Tuple[UInt32, UInt32],
    lut_slot: UInt32,
    r: UInt32,
    g: UInt32,
    b: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """SPIR-V trilinear `32^3` 3D LUT lookup on a `1024x32` 2D strip in `BIND_AAA_BINDLESS_TEX`."""
    var cr = s.nclamp(r, s.float(0.0), s.float(1.0))
    var cg = s.nclamp(g, s.float(0.0), s.float(1.0))
    var cb = s.nclamp(b, s.float(0.0), s.float(1.0))

    var b_scaled = s.fmul(cb, s.float(31.0))
    var slice0 = s.ffloor(b_scaled)
    var slice1 = s.nmin(s.float(31.0), s.fadd(slice0, s.float(1.0)))
    var b_frac = s.nclamp(s.fsub(b_scaled, slice0), s.float(0.0), s.float(1.0))

    var u_in_slice = s.fma(cr, s.float(31.0), s.float(0.5))
    var u0 = s.fmul(s.fma(slice0, s.float(32.0), u_in_slice), s.float(1.0 / 1024.0))
    var u1 = s.fmul(s.fma(slice1, s.float(32.0), u_in_slice), s.float(1.0 / 1024.0))
    var v_coord = s.fmul(s.fma(cg, s.float(31.0), s.float(0.5)), s.float(1.0 / 32.0))

    var t0 = s.sample_bindless_lod(bindless_arr, lut_slot, s.vec2(u0, v_coord), s.float(0.0))
    var t1 = s.sample_bindless_lod(bindless_arr, lut_slot, s.vec2(u1, v_coord), s.float(0.0))

    var r0 = s.extract_f(t0, 0); var g0 = s.extract_f(t0, 1); var b0 = s.extract_f(t0, 2)
    var r1 = s.extract_f(t1, 0); var g1 = s.extract_f(t1, 1); var b1 = s.extract_f(t1, 2)
    var out_r = s.fma(s.fsub(r1, r0), b_frac, r0)
    var out_g = s.fma(s.fsub(g1, g0), b_frac, g0)
    var out_b = s.fma(s.fsub(b1, b0), b_frac, b0)
    return (out_r, out_g, out_b)


def aaa_lut3d_grade_shader() -> List[UInt32]:
    """Opt-in GPU `32^3` `.cube` 3D LUT + ASC-CDL (Slope/Offset/Power) Lookdev Grading Compute Pass.
    Strictly opt-in: early-outs untouched when `Push[2] == 0` so default golden renders are bit-exact!
    Push[0]=w, Push[1]=h, Push[2]=flags (bit0=LUT3D, bit1=ASC-CDL), Push[3]=lut_bindless_slot (16-bit),
    Push[4]=lut_intensity (0..1), Push[5..7]=cdl_slope_rgb, Push[8..10]=cdl_offset_rgb, Push[11..13]=cdl_power_rgb."""
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        ir_only=False,
    )
    var b_hdr = dsl.buffer[8](BIND_AAA_HDR_OUT)
    var bindless = dsl.bindless_tex2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)

    var px = dsl.global_id_x()
    var py = dsl.global_id_y()
    var w_u = dsl.push_u32(0)
    var h_u = dsl.push_u32(1)
    var flags = dsl.push_u32(2)
    dsl.return_if(flags.eq(UInt32(0)) | px.ge(w_u) | py.ge(h_u))

    var lut_slot = dsl.push_u32(3)
    var lut_intensity = clamp_f(dsl.push_f32(4), Float32(0.0), Float32(1.0))

    var base = b_hdr.base_word(py * w_u + px)
    var rgb_var = dsl.var_vec3(b_hdr.load_vec3(base))

    # Optional ASC-CDL primary grade (Slope / Offset / Power)
    dsl.if_then((flags & LUT3D_FLAG_CDL_ENABLE).ne(UInt32(0)))
    var c0 = rgb_var.get()
    var sl = dsl.vec3(max_f(dsl.push_f32(5), Float32(0.0)), max_f(dsl.push_f32(6), Float32(0.0)), max_f(dsl.push_f32(7), Float32(0.0)))
    var of = dsl.vec3(dsl.push_f32(8), dsl.push_f32(9), dsl.push_f32(10))
    var pw = dsl.vec3(max_f(dsl.push_f32(11), Float32(0.05)), max_f(dsl.push_f32(12), Float32(0.05)), max_f(dsl.push_f32(13), Float32(0.05)))
    var gr = pow_f(max_f(c0.x() * sl.x() + of.x(), Float32(1e-6)), pw.x())
    var gg = pow_f(max_f(c0.y() * sl.y() + of.y(), Float32(1e-6)), pw.y())
    var gb = pow_f(max_f(c0.z() * sl.z() + of.z(), Float32(1e-6)), pw.z())
    rgb_var.set(dsl.vec3(gr, gg, gb))
    dsl.end_if()

    # Optional 32^3 Trilinear 3D LUT via 16-bit bindless 1024x32 strip
    dsl.if_then((flags & LUT3D_FLAG_ENABLE).ne(UInt32(0)) & lut_slot.lt(BINDLESS_MAX_SLOTS) & lut_intensity.gt(Float32(0.0001)))
    var c1 = rgb_var.get()
    # Reinhard soft-compress HDR into [0,1] LUT domain, then restore highlight energy cleanly
    var max_c = max_f(c1.x(), max_f(c1.y(), max_f(c1.z(), Float32(1e-5))))
    var comp = Float32(1.0) / (Float32(1.0) + max_c)
    var lut_in = c1 * comp
    var m = dsl.raw_module()
    var sampled = emit_sample_lut3d_32_spv(
        m[],
        (bindless.elem_ptr_type, bindless.array_var_id),
        lut_slot.id,
        lut_in.x().id,
        lut_in.y().id,
        lut_in.z().id,
    )
    var graded_c = GpuVec3(dsl.mod_addr, sampled[0], sampled[1], sampled[2]) * (Float32(1.0) / max_f(comp, Float32(1e-4)))
    rgb_var.set(mix_vec3(c1, graded_c, lut_intensity))
    dsl.end_if()

    b_hdr.store_vec3(base, rgb_var.get())
    return dsl.finish()


# ============================================================================
# Flint v6: Image-Backed `FlintTSR v4`, Dynamic Mip Bias, FXAA Fallback & HDR Reference
# ============================================================================

@always_inline
def tsr_v4_mip_bias(tsr_scale: Float32, extra_bias: Float32 = Float32(0.0)) -> Float32:
    """Computes physically exact texture LOD mip bias `log2(tsr_scale) + extra_bias`
    so sub-native TSR upscaling (e.g. `0.5 -> -1.0`, `0.67 -> -0.578`) preserves native
    output texel sharpness while gating `extra_bias` strictly to `tsr_scale < 1.0` so
    native 1.0x rendering always uses `0.0` mip bias (#007)."""
    var s = max(Float32(0.25), min(Float32(1.0), tsr_scale))
    var eff_extra = extra_bias if s < Float32(0.999) else Float32(0.0)
    return log2(s) + eff_extra


comptime TSR4_STORAGE_COUNT: Int = 3
comptime TSR4_SAMPLER_COUNT: Int = 4
comptime TSR4_STORAGE_IMG_COUNT: Int = 2
comptime TSR4_PUSH_WORDS: Int = 16
comptime BIND_TSR4_HDR: Int = 0
comptime BIND_TSR4_POST: Int = 1
comptime BIND_TSR4_OIT: Int = 2
comptime BIND_TSR4_CUR_TEX: Int = 3
comptime BIND_TSR4_HIST_TEX: Int = 4
comptime BIND_TSR4_META_TEX: Int = 5
comptime BIND_TSR4_LOCK_TEX: Int = 6
comptime BIND_TSR4_OUT_IMG: Int = 7
comptime BIND_TSR4_LOCK_IMG: Int = 8
# Immutable render-res `(oct_nx, oct_ny)` staging inside `BIND_TSR4_POST` (`b_post[1024 + pix * 8 + 4..5]`),
# written by `aaa_tsr_v4_pack_inputs_shader` and read by TSR4 / ML-Upscale / FXAA resolves so NO resolve pass
# ever reads `b_hdr` while concurrently writing `b_hdr[out_hb + 0..7]` (#007)!
comptime TSR4_POST_NORMAL_BASE_WORD: Int = AAA_POST_BLOOM_BASE
comptime TSR4_POST_NORMAL_STRIDE_WORDS: Int = 8
comptime TSR4_POST_NORMAL_NX_OFFSET: Int = 4
comptime TSR4_POST_NORMAL_NY_OFFSET: Int = 5


def aaa_tsr_v4_pack_inputs_shader(use_r11g11b10: Bool = True) -> List[UInt32]:
    """Packs render-res `b_hdr` color, depth and velocity plus the `b_oit` reactive mask into hardware-bilinear
    `VkImage`s (`img_out` = `cur_color_img` `B10G11R11`/`RGBA16F`, `img_lock` = `cur_meta_img` `RGBA16F`)
    and stages immutable render-res `(oct_nx, oct_ny)` into `b_post[pb + 4..5]` on the unified `BIND_TSR4_*`
    layout (`TSR4_STORAGE_COUNT = 3`, #007).
    Push[0]=render_w, Push[1]=render_h, Push[2]=vel_base_word_off (default 1024)."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=TSR4_PUSH_WORDS)
    var b_hdr = _buffer_readonly(s, BIND_TSR4_HDR)
    var b_post = s.buffer(BIND_TSR4_POST)
    var b_oit = _buffer_readonly(s, BIND_TSR4_OIT)
    var color_fmt = IMAGE_FORMAT_R11F_G11F_B10F if use_r11g11b10 else IMAGE_FORMAT_RGBA16F
    var img_cur = s.storage_image_2d(BIND_TSR4_OUT_IMG, format=color_fmt)
    var img_meta = s.storage_image_2d(BIND_TSR4_LOCK_IMG, format=IMAGE_FORMAT_RGBA16F)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var rw = s.push_word(0)
    var rh = s.push_word(1)
    var vel_base_in = s.push_word(2)
    var vel_base = s.select_u(
        s.ine(vel_base_in, s.uint(0)),
        vel_base_in,
        s.uint(UInt32(TSR4_POST_NORMAL_BASE_WORD)),
    )
    s.return_if(s.logical_or(s.uge(px, rw), s.uge(py, rh)))

    var pix = s.iadd(s.imul(py, rw), px)
    var hb = s.imul(pix, s.uint(8))
    var cr = s.load_float(b_hdr, hb)
    var cg = s.load_float(b_hdr, s.iadd(hb, s.uint(1)))
    var cb = s.load_float(b_hdr, s.iadd(hb, s.uint(2)))
    var cz = s.load_float(b_hdr, s.iadd(hb, s.uint(3)))
    var oit_react = s.load_float(b_oit, s.iadd(s.uint(UInt32(AAA_OIT_REACTIVE_BASE_WORDS)), pix))
    var reactive = s.nclamp(s.nmax(s.float(0.0), oit_react), s.float(0.0), s.float(1.0))
    var oct_nx = s.load_float(b_hdr, s.iadd(hb, s.uint(6)))
    var oct_ny = s.load_float(b_hdr, s.iadd(hb, s.uint(7)))

    var pb = s.iadd(vel_base, s.imul(pix, s.uint(UInt32(TSR4_POST_NORMAL_STRIDE_WORDS))))
    # Match the fused native-resolution pass. Non-demodulated shading no
    # longer duplicates velocity into the GI scratch buffer.
    var vx = s.load_float(b_hdr, s.iadd(hb, s.uint(4)))
    var vy = s.load_float(b_hdr, s.iadd(hb, s.uint(5)))

    # Stage immutable render-res octahedral normals into `b_post[pb + 4..5]` before resolve overwrites `b_hdr` (#007)
    s.store_float(b_post, s.iadd(pb, s.uint(UInt32(TSR4_POST_NORMAL_NX_OFFSET))), oct_nx)
    s.store_float(b_post, s.iadd(pb, s.uint(UInt32(TSR4_POST_NORMAL_NY_OFFSET))), oct_ny)

    var coord = s.uvec2(px, py)
    s.image_write(img_cur, coord, s.vec4(cr, cg, cb, oct_nx))
    s.image_write(img_meta, coord, s.vec4(vx, vy, cz, reactive))
    return s.finish()


def emit_tsr_dilate_velocity_3x3_spv(
    mut s: AaaSpirvModule,
    tex_meta: Tuple[UInt32, UInt32],
    u_cur: UInt32,
    v_cur: UInt32,
    step_u: UInt32,
    step_v: UInt32,
    u_min: UInt32 = 0,
    u_max: UInt32 = 0,
    v_min: UInt32 = 0,
    v_max: UInt32 = 0,
) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    """Shared 3x3 closest-depth velocity dilation helper across TSR4 and `SotaMlUpscaler` (#007):
    samples `tex_meta` (`vel_x, vel_y, linear_z, reactive`) across the 3x3 neighborhood around
    `(u_cur, v_cur)` clamped to `[u_min..u_max] x [v_min..v_max]` (for zero-stall DRS full-capacity
    `tsr4_meta_img`), returning `(best_vx, best_vy, best_z, max_reactive)`."""
    var lo_u = u_min if u_min != 0 else s.float(0.0)
    var hi_u = u_max if u_max != 0 else s.float(1.0)
    var lo_v = v_min if v_min != 0 else s.float(0.0)
    var hi_v = v_max if v_max != 0 else s.float(1.0)
    var m_mid = s.sample_2d_lod(tex_meta, s.vec2(u_cur, v_cur), s.float(0.0))
    var best_vx = s.fvar(s.extract_f(m_mid, 0))
    var best_vy = s.fvar(s.extract_f(m_mid, 1))
    var best_z = s.fvar(s.extract_f(m_mid, 2))
    var max_react = s.fvar(s.nclamp(s.extract_f(m_mid, 3), s.float(0.0), s.float(1.0)))
    for dy_i in range(-1, 2):
        for dx_i in range(-1, 2):
            if dx_i == 0 and dy_i == 0:
                continue
            var su = s.nclamp(s.fma(s.float(Float32(dx_i)), step_u, u_cur), lo_u, hi_u)
            var sv = s.nclamp(s.fma(s.float(Float32(dy_i)), step_v, v_cur), lo_v, hi_v)
            var mt = s.sample_2d_lod(tex_meta, s.vec2(su, sv), s.float(0.0))
            var tz = s.extract_f(mt, 2)
            var closer = s.flt(tz, s.load_f(best_z))
            s.store(best_vx, s.select_f(closer, s.extract_f(mt, 0), s.load_f(best_vx)))
            s.store(best_vy, s.select_f(closer, s.extract_f(mt, 1), s.load_f(best_vy)))
            s.store(best_z, s.select_f(closer, tz, s.load_f(best_z)))
            var tr = s.nclamp(s.extract_f(mt, 3), s.float(0.0), s.float(1.0))
            s.store(max_react, s.nmax(s.load_f(max_react), tr))
    return (s.load_f(best_vx), s.load_f(best_vy), s.load_f(best_z), s.load_f(max_react))


def emit_tsr4_drs_uv_and_cur_3x3_spv(
    mut s: AaaSpirvModule,
    tex_cur: Tuple[UInt32, UInt32],
    u: UInt32,
    v: UInt32,
    jit_x_px: UInt32,
    jit_y_px: UInt32,
    frw: UInt32,
    frh: UInt32,
    inv_ow: UInt32,
    inv_oh: UInt32,
    inv_rw: UInt32,
    inv_rh: UInt32,
) -> Tuple[
    UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
    List[UInt32],
    UInt32, UInt32, UInt32, UInt32,
]:
    """Shared `BIND_TSR4_*` unjittered DRS subrect UV + 3x3 `tex_cur` neighborhood + sub-pixel
    Blackman-Harris 5-tap reconstruction helper (`aaa_tsr_v4_image_resolve_shader` & `sota_ml_upscale_shader`, #007).
    Returns `(u_cur, v_cur, u_lo, u_hi, v_lo, v_hi, taps_9, cur_r, cur_g, cur_b, sub_d2)`."""
    # Sub-pixel unjittered coordinate relative to nearest render texel center
    var fx_raw = s.fsub(s.fadd(s.fmul(u, frw), jit_x_px), s.float(0.5))
    var fy_raw = s.fsub(s.fsub(s.fmul(v, frh), jit_y_px), s.float(0.5))
    var near_x = s.ffloor(s.fadd(fx_raw, s.float(0.5)))
    var near_y = s.ffloor(s.fadd(fy_raw, s.float(0.5)))
    var sdx = s.fsub(fx_raw, near_x)
    var sdy = s.fsub(fy_raw, near_y)
    var sub_d2 = s.nmin(s.float(1.0), s.fma(sdx, sdx, s.fmul(sdy, sdy)))

    var u_norm = s.nclamp(s.fma(jit_x_px, inv_rw, u), s.float(0.0), s.float(1.0))
    var v_norm = s.nclamp(s.fma(s.fneg(jit_y_px), inv_rh, v), s.float(0.0), s.float(1.0))
    var drs_sx = s.fmul(frw, inv_ow)
    var drs_sy = s.fmul(frh, inv_oh)
    var u_lo = s.fmul(s.float(0.5), inv_ow)
    var v_lo = s.fmul(s.float(0.5), inv_oh)
    var u_hi = s.nmax(u_lo, s.fmul(s.fsub(frw, s.float(0.5)), inv_ow))
    var v_hi = s.nmax(v_lo, s.fmul(s.fsub(frh, s.float(0.5)), inv_oh))
    var u_cur = s.nclamp(s.fmul(u_norm, drs_sx), u_lo, u_hi)
    var v_cur = s.nclamp(s.fmul(v_norm, drs_sy), v_lo, v_hi)
    var uv_cur = s.vec2(u_cur, v_cur)
    var u_l = s.nclamp(s.fsub(u_cur, inv_ow), u_lo, u_hi)
    var u_r = s.nclamp(s.fadd(u_cur, inv_ow), u_lo, u_hi)
    var v_t = s.nclamp(s.fsub(v_cur, inv_oh), v_lo, v_hi)
    var v_b = s.nclamp(s.fadd(v_cur, inv_oh), v_lo, v_hi)

    var c_mid = s.sample_2d_lod(tex_cur, uv_cur, s.float(0.0))
    var c_l = s.sample_2d_lod(tex_cur, s.vec2(u_l, v_cur), s.float(0.0))
    var c_r = s.sample_2d_lod(tex_cur, s.vec2(u_r, v_cur), s.float(0.0))
    var c_t = s.sample_2d_lod(tex_cur, s.vec2(u_cur, v_t), s.float(0.0))
    var c_b = s.sample_2d_lod(tex_cur, s.vec2(u_cur, v_b), s.float(0.0))
    var c_tl = s.sample_2d_lod(tex_cur, s.vec2(u_l, v_t), s.float(0.0))
    var c_tr = s.sample_2d_lod(tex_cur, s.vec2(u_r, v_t), s.float(0.0))
    var c_bl = s.sample_2d_lod(tex_cur, s.vec2(u_l, v_b), s.float(0.0))
    var c_br = s.sample_2d_lod(tex_cur, s.vec2(u_r, v_b), s.float(0.0))

    var cr = s.extract_f(c_mid, 0); var cg = s.extract_f(c_mid, 1); var cb = s.extract_f(c_mid, 2)
    var lr = s.extract_f(c_l, 0); var lg = s.extract_f(c_l, 1); var lb = s.extract_f(c_l, 2)
    var rr = s.extract_f(c_r, 0); var rg = s.extract_f(c_r, 1); var rb = s.extract_f(c_r, 2)
    var tr = s.extract_f(c_t, 0); var tg = s.extract_f(c_t, 1); var tb = s.extract_f(c_t, 2)
    var br = s.extract_f(c_b, 0); var bg = s.extract_f(c_b, 1); var bb = s.extract_f(c_b, 2)

    # Fast polynomial Blackman-Harris proximity weights: `max(0, 1 - 0.44 * d^2)^4` (~exp(-2.29 * d^2), 0 exp2 SFU!)
    var bh_k = s.float(-0.44)
    var t0_bh = s.nmax(s.float(0.0), s.fma(bh_k, sub_d2, s.float(1.0)))
    var t0_2 = s.fmul(t0_bh, t0_bh)
    var w0 = s.fmul(t0_2, t0_2)
    var dxl = s.fadd(sdx, s.float(1.0))
    var dxr = s.fsub(sdx, s.float(1.0))
    var dyt = s.fadd(sdy, s.float(1.0))
    var dyb = s.fsub(sdy, s.float(1.0))
    var sdx2 = s.fmul(sdx, sdx)
    var sdy2 = s.fmul(sdy, sdy)
    var tl_bh = s.nmax(s.float(0.0), s.fma(bh_k, s.fma(dxl, dxl, sdy2), s.float(1.0)))
    var tl_2 = s.fmul(tl_bh, tl_bh)
    var wl = s.fmul(tl_2, tl_2)
    var tr_bh = s.nmax(s.float(0.0), s.fma(bh_k, s.fma(dxr, dxr, sdy2), s.float(1.0)))
    var tr_2 = s.fmul(tr_bh, tr_bh)
    var wr = s.fmul(tr_2, tr_2)
    var tt_bh = s.nmax(s.float(0.0), s.fma(bh_k, s.fma(dyt, dyt, sdx2), s.float(1.0)))
    var tt_2 = s.fmul(tt_bh, tt_bh)
    var wt = s.fmul(tt_2, tt_2)
    var tb_bh = s.nmax(s.float(0.0), s.fma(bh_k, s.fma(dyb, dyb, sdx2), s.float(1.0)))
    var tb_2 = s.fmul(tb_bh, tb_bh)
    var wb = s.fmul(tb_2, tb_2)
    var inv_bh = s.fdiv(s.float(1.0), s.nmax(s.float(1e-5), s.fadd(w0, s.fadd(s.fadd(wl, wr), s.fadd(wt, wb)))))

    var cur_r = s.fmul(s.fma(cr, w0, s.fma(lr, wl, s.fma(rr, wr, s.fma(tr, wt, s.fmul(br, wb))))), inv_bh)
    var cur_g = s.fmul(s.fma(cg, w0, s.fma(lg, wl, s.fma(rg, wr, s.fma(tg, wt, s.fmul(bg, wb))))), inv_bh)
    var cur_b = s.fmul(s.fma(cb, w0, s.fma(lb, wl, s.fma(rb, wr, s.fma(tb, wt, s.fmul(bb, wb))))), inv_bh)
    var taps = List[UInt32](capacity=9)
    taps.append(c_mid); taps.append(c_l); taps.append(c_r)
    taps.append(c_t); taps.append(c_b); taps.append(c_tl)
    taps.append(c_tr); taps.append(c_bl); taps.append(c_br)
    return (u_cur, v_cur, u_lo, u_hi, v_lo, v_hi, taps^, cur_r, cur_g, cur_b, sub_d2)


def emit_tsr4_catmull_rom_hist_spv(
    mut s: AaaSpirvModule,
    tex_hist: Tuple[UInt32, UInt32],
    hist_u: UInt32,
    hist_v: UInt32,
    fow: UInt32,
    foh: UInt32,
    inv_ow: UInt32,
    inv_oh: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Shared `BIND_TSR4_*` 5-tap Jimenez Catmull-Rom bicubic history sampler on hardware bilinear `tex_hist` (#007)."""
    var h_pos_x = s.fsub(s.fmul(hist_u, fow), s.float(0.5))
    var h_pos_y = s.fsub(s.fmul(hist_v, foh), s.float(0.5))
    var tc_x = s.fadd(s.ffloor(h_pos_x), s.float(0.5))
    var tc_y = s.fadd(s.ffloor(h_pos_y), s.float(0.5))
    var fx = s.fsub(h_pos_x, s.ffloor(h_pos_x))
    var fy = s.fsub(h_pos_y, s.ffloor(h_pos_y))
    var fx2 = s.fmul(fx, fx)
    var fy2 = s.fmul(fy, fy)

    var w0x = s.fmul(fx, s.fma(fx, s.fsub(s.float(1.0), s.fmul(fx, s.float(0.5))), s.float(-0.5)))
    var w1x = s.fma(fx2, s.fma(fx, s.float(1.5), s.float(-2.5)), s.float(1.0))
    var w2x = s.fmul(fx, s.fma(fx, s.fma(fx, s.float(-1.5), s.float(2.0)), s.float(0.5)))
    var w3x = s.fmul(fx2, s.fma(fx, s.float(0.5), s.float(-0.5)))
    var w12x = s.fadd(w1x, w2x)
    var off12x = s.fdiv(w2x, s.nmax(s.float(1e-4), w12x))

    var w0y = s.fmul(fy, s.fma(fy, s.fsub(s.float(1.0), s.fmul(fy, s.float(0.5))), s.float(-0.5)))
    var w1y = s.fma(fy2, s.fma(fy, s.float(1.5), s.float(-2.5)), s.float(1.0))
    var w2y = s.fmul(fy, s.fma(fy, s.fma(fy, s.float(-1.5), s.float(2.0)), s.float(0.5)))
    var w3y = s.fmul(fy2, s.fma(fy, s.float(0.5), s.float(-0.5)))
    var w12y = s.fadd(w1y, w2y)
    var off12y = s.fdiv(w2y, s.nmax(s.float(1e-4), w12y))

    var u0 = s.fmul(s.fsub(tc_x, s.float(1.0)), inv_ow)
    var u12 = s.fmul(s.fadd(tc_x, off12x), inv_ow)
    var u3 = s.fmul(s.fadd(tc_x, s.float(2.0)), inv_ow)
    var v0 = s.fmul(s.fsub(tc_y, s.float(1.0)), inv_oh)
    var v12 = s.fmul(s.fadd(tc_y, off12y), inv_oh)
    var v3 = s.fmul(s.fadd(tc_y, s.float(2.0)), inv_oh)

    var s0 = s.sample_2d_lod(tex_hist, s.vec2(u12, v0), s.float(0.0))
    var s1 = s.sample_2d_lod(tex_hist, s.vec2(u0, v12), s.float(0.0))
    var s2 = s.sample_2d_lod(tex_hist, s.vec2(u12, v12), s.float(0.0))
    var s3 = s.sample_2d_lod(tex_hist, s.vec2(u3, v12), s.float(0.0))
    var s4 = s.sample_2d_lod(tex_hist, s.vec2(u12, v3), s.float(0.0))

    var k0 = s.fmul(w12x, w0y)
    var k1 = s.fmul(w0x, w12y)
    var k2 = s.fmul(w12x, w12y)
    var k3 = s.fmul(w3x, w12y)
    var k4 = s.fmul(w12x, w3y)
    var k_sum = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), s.fadd(s.fadd(k0, k1), s.fadd(k2, s.fadd(k3, k4)))))

    var hr = s.nmax(s.float(0.0), s.fmul(s.fma(s.extract_f(s0, 0), k0, s.fma(s.extract_f(s1, 0), k1, s.fma(s.extract_f(s2, 0), k2, s.fma(s.extract_f(s3, 0), k3, s.fmul(s.extract_f(s4, 0), k4))))), k_sum))
    var hg = s.nmax(s.float(0.0), s.fmul(s.fma(s.extract_f(s0, 1), k0, s.fma(s.extract_f(s1, 1), k1, s.fma(s.extract_f(s2, 1), k2, s.fma(s.extract_f(s3, 1), k3, s.fmul(s.extract_f(s4, 1), k4))))), k_sum))
    var hb = s.nmax(s.float(0.0), s.fmul(s.fma(s.extract_f(s0, 2), k0, s.fma(s.extract_f(s1, 2), k1, s.fma(s.extract_f(s2, 2), k2, s.fma(s.extract_f(s3, 2), k3, s.fmul(s.extract_f(s4, 2), k4))))), k_sum))
    return (hr, hg, hb)


def _emit_tsr4_lock_validate_2x2_spv(
    mut s: AaaSpirvModule,
    tex_lock: Tuple[UInt32, UInt32],
    hist_u: UInt32,
    hist_v: UInt32,
    fow: UInt32,
    foh: UInt32,
    cur_nx: UInt32,
    cur_ny: UInt32,
    cur_z: UInt32,
    out_w: UInt32,
    out_h: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    """Fetches 2x2 discrete output texels surrounding `(hist_u, hist_v)` from `tex_lock` via `texel_fetch_f2d`
    and selects the texel minimizing `|cur_z - z_i| + 0.25 * (|cur_nx - nx_i| + |cur_ny - ny_i|)`.
    Returns `(prev_conf, prev_nx, prev_ny, prev_z)`."""
    var max_ox = s.isub(out_w, s.uint(1))
    var max_oy = s.isub(out_h, s.uint(1))
    var hx_f = s.nclamp(s.fsub(s.fmul(hist_u, fow), s.float(0.5)), s.float(0.0), s.fsub(fow, s.float(1.0)))
    var hy_f = s.nclamp(s.fsub(s.fmul(hist_v, foh), s.float(0.5)), s.float(0.0), s.fsub(foh, s.float(1.0)))
    var x0 = s.umin(max_ox, s.uint_from_float(s.ffloor(hx_f)))
    var y0 = s.umin(max_oy, s.uint_from_float(s.ffloor(hy_f)))
    var x1 = s.umin(max_ox, s.iadd(x0, s.uint(1)))
    var y1 = s.umin(max_oy, s.iadd(y0, s.uint(1)))

    var lk0 = s.texel_fetch_f2d(tex_lock, s.uvec2(x0, y0), s.uint(0))
    var lk1 = s.texel_fetch_f2d(tex_lock, s.uvec2(x1, y0), s.uint(0))
    var lk2 = s.texel_fetch_f2d(tex_lock, s.uvec2(x0, y1), s.uint(0))
    var lk3 = s.texel_fetch_f2d(tex_lock, s.uvec2(x1, y1), s.uint(0))
    var lks = [lk0, lk1, lk2, lk3]

    var best_score = s.fvar(s.float(1.0e30))
    var best_conf = s.fvar(s.float(0.0))
    var best_nx = s.fvar(s.float(0.0))
    var best_ny = s.fvar(s.float(0.0))
    var best_z = s.fvar(s.float(0.0))

    for ti in range(4):
        var t_conf = s.nclamp(s.extract_f(lks[ti], 0), s.float(0.0), s.float(16.0))
        var t_nx = s.extract_f(lks[ti], 1)
        var t_ny = s.extract_f(lks[ti], 2)
        var t_z = s.extract_f(lks[ti], 3)
        var t_dz = s.fabs(s.fsub(cur_z, t_z))
        var t_dn = s.fadd(s.fabs(s.fsub(cur_nx, t_nx)), s.fabs(s.fsub(cur_ny, t_ny)))
        var sc = s.fma(t_dn, s.float(0.25), t_dz)
        var better = s.flt(sc, s.load_f(best_score))
        s.store(best_score, s.select_f(better, sc, s.load_f(best_score)))
        s.store(best_conf, s.select_f(better, t_conf, s.load_f(best_conf)))
        s.store(best_nx, s.select_f(better, t_nx, s.load_f(best_nx)))
        s.store(best_ny, s.select_f(better, t_ny, s.load_f(best_ny)))
        s.store(best_z, s.select_f(better, t_z, s.load_f(best_z)))

    return (s.load_f(best_conf), s.load_f(best_nx), s.load_f(best_ny), s.load_f(best_z))


def emit_tsr4_normal_lock_spv(
    mut s: AaaSpirvModule,
    b_post: UInt32,
    tex_lock: Tuple[UInt32, UInt32],
    hist_u: UInt32,
    hist_v: UInt32,
    u_cur: UInt32,
    v_cur: UInt32,
    fow: UInt32,
    foh: UInt32,
    ren_w: UInt32,
    ren_h: UInt32,
    norm_thresh: UInt32,
    cur_z: UInt32,
    out_w: UInt32,
    out_h: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32]:
    """Shared `BIND_TSR4_*` 2x2 nearest/min-depth-normal validation of `tex_lock` (#007).
    Reads immutable render-res `(cur_nx, cur_ny)` staged in `b_post` by `aaa_tsr_v4_pack_inputs_shader`
    (eliminating the concurrent `b_hdr[6..7]` read/write data race during upscaling!), fetches all 4
    discrete output texels surrounding `(hist_u, hist_v)` via `texel_fetch_f2d`, and selects the texel
    minimizing `|cur_z - z_i| + 0.25 * (|cur_nx - nx_i| + |cur_ny - ny_i|)`.
    Returns `(prev_conf, prev_z, cur_nx, cur_ny, n_ok)`."""
    var sx_n = s.umin(s.isub(ren_w, s.uint(1)), s.uint_from_float(s.fmul(u_cur, fow)))
    var sy_n = s.umin(s.isub(ren_h, s.uint(1)), s.uint_from_float(s.fmul(v_cur, foh)))
    var src_pb = s.iadd(
        s.uint(UInt32(TSR4_POST_NORMAL_BASE_WORD)),
        s.imul(s.iadd(s.imul(sy_n, ren_w), sx_n), s.uint(UInt32(TSR4_POST_NORMAL_STRIDE_WORDS))),
    )
    var cur_nx = s.load_float(b_post, s.iadd(src_pb, s.uint(UInt32(TSR4_POST_NORMAL_NX_OFFSET))))
    var cur_ny = s.load_float(b_post, s.iadd(src_pb, s.uint(UInt32(TSR4_POST_NORMAL_NY_OFFSET))))

    var lk = _emit_tsr4_lock_validate_2x2_spv(
        s, tex_lock, hist_u, hist_v, fow, foh, cur_nx, cur_ny, cur_z, out_w, out_h
    )
    var prev_conf = lk[0]
    var prev_nx = lk[1]
    var prev_ny = lk[2]
    var prev_z = lk[3]
    var n_err = s.fadd(s.fabs(s.fsub(cur_nx, prev_nx)), s.fabs(s.fsub(cur_ny, prev_ny)))
    var n_ok = s.fge(s.fsub(s.float(1.0), s.fmul(n_err, s.float(0.5))), norm_thresh)
    return (prev_conf, prev_z, cur_nx, cur_ny, n_ok)


def emit_tsr4_spatial_disocclusion_3x3_spv(
    mut s: AaaSpirvModule,
    taps: List[UInt32],
) -> Tuple[UInt32, UInt32, UInt32]:
    """Karis-weighted 3x3 Gaussian spatial fallback for newly disoccluded TSR4 pixels (#007)."""
    var g_ws = [
        Float32(0.25), Float32(0.125), Float32(0.125), Float32(0.125), Float32(0.125),
        Float32(0.0625), Float32(0.0625), Float32(0.0625), Float32(0.0625),
    ]
    var sr = s.fvar(s.float(0.0))
    var sg = s.fvar(s.float(0.0))
    var sb = s.fvar(s.float(0.0))
    var sw = s.fvar(s.float(0.0))
    for ti in range(9):
        var r = s.nmax(s.float(0.0), s.extract_f(taps[ti], 0))
        var g = s.nmax(s.float(0.0), s.extract_f(taps[ti], 1))
        var b = s.nmax(s.float(0.0), s.extract_f(taps[ti], 2))
        var lum = s.fma(r, s.float(0.2126), s.fma(g, s.float(0.7152), s.fmul(b, s.float(0.0722))))
        var w = s.fdiv(s.float(g_ws[ti]), s.fadd(s.float(1.0), lum))
        s.store(sr, s.fma(r, w, s.load_f(sr)))
        s.store(sg, s.fma(g, w, s.load_f(sg)))
        s.store(sb, s.fma(b, w, s.load_f(sb)))
        s.store(sw, s.fadd(s.load_f(sw), w))
    var inv_w = s.fdiv(s.float(1.0), s.nmax(s.float(1e-5), s.load_f(sw)))
    return (s.fmul(s.load_f(sr), inv_w), s.fmul(s.load_f(sg), inv_w), s.fmul(s.load_f(sb), inv_w))


def emit_tsr4_karis_rcas_store_spv(
    mut s: AaaSpirvModule,
    b_hdr: UInt32,
    img_out: Tuple[UInt32, UInt32],
    img_lock: Tuple[UInt32, UInt32],
    dx: UInt32,
    dy: UInt32,
    out_w: UInt32,
    cur_r: UInt32,
    cur_g: UInt32,
    cur_b: UInt32,
    chr: UInt32,
    chg: UInt32,
    chb: UInt32,
    blend_a: UInt32,
    eff_conf: UInt32,
    cur_nx: UInt32,
    cur_ny: UInt32,
    cur_z: UInt32,
    cur_vx: UInt32 = 0,
    cur_vy: UInt32 = 0,
    write_hdr_ssbo: Bool = True,
):
    """Shared `BIND_TSR4_*` Karis-tonemapped temporal blend and unsharpened `img_out`/`img_lock`
    plus optional 8-word `b_hdr[0..7]` writeback (`write_hdr_ssbo = False` skips the entire 29.49 MB
    scalar SSBO writeback when `FusedRcasDisplayTonemap` reads `tsr4_hist` directly!)."""
    var cur_l = s.fma(cur_r, s.float(0.2126), s.fma(cur_g, s.float(0.7152), s.fmul(cur_b, s.float(0.0722))))
    var hist_l = s.fma(chr, s.float(0.2126), s.fma(chg, s.float(0.7152), s.fmul(chb, s.float(0.0722))))
    var kc = s.fdiv(s.float(1.0), s.fadd(s.float(1.0), s.nmax(s.float(0.0), cur_l)))
    var kh = s.fdiv(s.float(1.0), s.fadd(s.float(1.0), s.nmax(s.float(0.0), hist_l)))
    var om_a = s.fsub(s.float(1.0), blend_a)
    var tr_k = s.fma(s.fmul(cur_r, kc), blend_a, s.fmul(s.fmul(chr, kh), om_a))
    var tg_k = s.fma(s.fmul(cur_g, kc), blend_a, s.fmul(s.fmul(chg, kh), om_a))
    var tb_k = s.fma(s.fmul(cur_b, kc), blend_a, s.fmul(s.fmul(chb, kh), om_a))
    var out_lk = s.fma(tr_k, s.float(0.2126), s.fma(tg_k, s.float(0.7152), s.fmul(tb_k, s.float(0.0722))))
    var inv_k = s.fdiv(s.float(1.0), s.nmax(s.float(0.01), s.fsub(s.float(1.0), out_lk)))

    var fin_r = s.fmul(tr_k, inv_k)
    var fin_g = s.fmul(tg_k, inv_k)
    var fin_b = s.fmul(tb_k, inv_k)
    var coord = s.uvec2(dx, dy)
    s.image_write(img_out, coord, s.vec4(fin_r, fin_g, fin_b, eff_conf))
    s.image_write(img_lock, coord, s.vec4(eff_conf, cur_nx, cur_ny, cur_z))
    if write_hdr_ssbo and b_hdr != 0:
        var out_vx = cur_vx if cur_vx != 0 else s.float(0.0)
        var out_vy = cur_vy if cur_vy != 0 else s.float(0.0)
        var out_hb = s.imul(s.iadd(s.imul(dy, out_w), dx), s.uint(8))
        s.store_float(b_hdr, out_hb, fin_r)
        s.store_float(b_hdr, s.iadd(out_hb, s.uint(1)), fin_g)
        s.store_float(b_hdr, s.iadd(out_hb, s.uint(2)), fin_b)
        s.store_float(b_hdr, s.iadd(out_hb, s.uint(3)), cur_z)
        s.store_float(b_hdr, s.iadd(out_hb, s.uint(4)), out_vx)
        s.store_float(b_hdr, s.iadd(out_hb, s.uint(5)), out_vy)
        s.store_float(b_hdr, s.iadd(out_hb, s.uint(6)), cur_nx)
        s.store_float(b_hdr, s.iadd(out_hb, s.uint(7)), cur_ny)


def aaa_tsr_v4_rcas_pass_shader(use_r11g11b10: Bool = True) -> List[UInt32]:
    """Dedicated Output-Res Post-Resolve RCAS Sharpening Compute Shader (`group = 8 x 8`, #007).

    Runs immediately after `aaa_tsr_v4_image_resolve_shader` or `sota_ml_upscale_shader`
    when `rcas_sharp > 0.001`. Reads the 5 converged output-res neighbors `(C, L, R, T, B)`
    from `BIND_TSR4_OUT_IMG` (`tsr4_hist` `B10G11R11`/`RGBA16F` in `LAYOUT_GENERAL`, leaving temporal
    history unsharpened with zero frame-over-frame feedback ringing) and writes contrast-adaptive
    sharpened RGB to `b_hdr[0..2]` (`BIND_TSR4_HDR`), preserving `b_hdr[3..7]` untouched.

    Push[0]=out_w, Push[1]=out_h, Push[2]=rcas_sharp_bits.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=TSR4_PUSH_WORDS)
    var b_hdr = s.buffer(BIND_TSR4_HDR)
    var color_fmt = IMAGE_FORMAT_R11F_G11F_B10F if use_r11g11b10 else IMAGE_FORMAT_RGBA16F
    var img_hist = s.storage_image_2d(BIND_TSR4_OUT_IMG, format=color_fmt)

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var out_w = s.push_word(0)
    var out_h = s.push_word(1)
    var rcas_sharp = s.nclamp(s.push_float(2), s.float(0.0), s.float(1.0))
    s.return_if(s.logical_or(s.uge(dx, out_w), s.uge(dy, out_h)))

    var max_x = s.isub(s.umax(s.uint(1), out_w), s.uint(1))
    var max_y = s.isub(s.umax(s.uint(1), out_h), s.uint(1))
    var xm = s.select_u(s.ine(dx, s.uint(0)), s.isub(dx, s.uint(1)), s.uint(0))
    var xp = s.umin(s.iadd(dx, s.uint(1)), max_x)
    var ym = s.select_u(s.ine(dy, s.uint(0)), s.isub(dy, s.uint(1)), s.uint(0))
    var yp = s.umin(s.iadd(dy, s.uint(1)), max_y)

    var c_c = s.image_read(img_hist, s.uvec2(dx, dy))
    var c_l = s.image_read(img_hist, s.uvec2(xm, dy))
    var c_r = s.image_read(img_hist, s.uvec2(xp, dy))
    var c_t = s.image_read(img_hist, s.uvec2(dx, ym))
    var c_b = s.image_read(img_hist, s.uvec2(dx, yp))

    var r_c = s.nmax(s.float(0.0), s.extract_f(c_c, 0))
    var g_c = s.nmax(s.float(0.0), s.extract_f(c_c, 1))
    var b_c = s.nmax(s.float(0.0), s.extract_f(c_c, 2))
    var lr = s.nmax(s.float(0.0), s.extract_f(c_l, 0))
    var lg = s.nmax(s.float(0.0), s.extract_f(c_l, 1))
    var lb = s.nmax(s.float(0.0), s.extract_f(c_l, 2))
    var rr = s.nmax(s.float(0.0), s.extract_f(c_r, 0))
    var rg = s.nmax(s.float(0.0), s.extract_f(c_r, 1))
    var rb = s.nmax(s.float(0.0), s.extract_f(c_r, 2))
    var tr = s.nmax(s.float(0.0), s.extract_f(c_t, 0))
    var tg = s.nmax(s.float(0.0), s.extract_f(c_t, 1))
    var tb = s.nmax(s.float(0.0), s.extract_f(c_t, 2))
    var br = s.nmax(s.float(0.0), s.extract_f(c_b, 0))
    var bg = s.nmax(s.float(0.0), s.extract_f(c_b, 1))
    var bb = s.nmax(s.float(0.0), s.extract_f(c_b, 2))

    var fin_r_v = s.fvar(r_c)
    var fin_g_v = s.fvar(g_c)
    var fin_b_v = s.fvar(b_c)

    s.begin_if(s.fgt(rcas_sharp, s.float(0.001)))
    var sh = _emit_rcas_5tap_rgb(
        s, r_c, g_c, b_c, lr, lg, lb, rr, rg, rb, tr, tg, tb, br, bg, bb, rcas_sharp
    )
    s.store(fin_r_v, sh[0])
    s.store(fin_g_v, sh[1])
    s.store(fin_b_v, sh[2])
    s.end_if()

    var out_hb = s.imul(s.iadd(s.imul(dy, out_w), dx), s.uint(8))
    s.store_float(b_hdr, out_hb, s.load_f(fin_r_v))
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(1)), s.load_f(fin_g_v))
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(2)), s.load_f(fin_b_v))
    return s.finish()


def aaa_tsr_v4_image_resolve_shader_ex[
    WRITE_HDR_SSBO: Bool = True,
    USE_R11G11B10: Bool = True,
]() -> List[UInt32]:
    """Specialized `FlintTSR v4` Image-Backed Resolve Compute Shader (`group = 8 x 8`):
      - `USE_R11G11B10 = True`: declares `img_out` as `IMAGE_FORMAT_R11F_G11F_B10F` (matching
        `FORMAT_B10G11R11_UFLOAT_PACK32`, fixing `VUID-vkCmdDispatch-OpTypeImage-07028`) while
        preserving 4-channel `IMAGE_FORMAT_RGBA16F` on `img_lock` `(conf, nx, ny, z)`.
      - `WRITE_HDR_SSBO = False`: skips the entire `29.49 MB` `b_hdr[0..7]` scalar writeback when
        `FusedRcasDisplayTonemap` reads `tsr4_hist` directly!
      - Static/integer-pixel fast path (`|vx|+|vy| < 1e-6` or subpixel `< 1e-3`): 1 `texel_fetch_f2d(tex_hist)`
        + 1 `texel_fetch_f2d(tex_lock)` instead of 5+4 taps!
      - Disocclusion fallback (`emit_tsr4_spatial_disocclusion_3x3_spv`) wrapped in `if (!valid_h)`
        (saves 10 FP32 `fdiv`s + 45 ALU ops on >95% of warps!) and zero duplicate `bh_prox` `exp2`s.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=TSR4_PUSH_WORDS)
    var b_hdr = UInt32(0)
    comptime if WRITE_HDR_SSBO:
        b_hdr = s.buffer(BIND_TSR4_HDR)
    var b_post = _buffer_readonly(s, BIND_TSR4_POST)
    var tex_cur = s.sampled_image_2d(BIND_TSR4_CUR_TEX)
    var tex_hist = s.sampled_image_2d(BIND_TSR4_HIST_TEX)
    var tex_meta = s.sampled_image_2d(BIND_TSR4_META_TEX)
    var tex_lock = s.sampled_image_2d(BIND_TSR4_LOCK_TEX)
    comptime COLOR_FMT: UInt32 = IMAGE_FORMAT_R11F_G11F_B10F if USE_R11G11B10 else IMAGE_FORMAT_RGBA16F
    var img_out = s.storage_image_2d(BIND_TSR4_OUT_IMG, format=COLOR_FMT)
    var img_lock = s.storage_image_2d(BIND_TSR4_LOCK_IMG, format=IMAGE_FORMAT_RGBA16F)

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var out_w = s.push_word(0)
    var out_h = s.push_word(1)
    var ren_w = s.umax(s.uint(1), s.push_word(2))
    var ren_h = s.umax(s.uint(1), s.push_word(3))
    var reset_h = s.ine(s.push_word(4), s.uint(0))
    var base_alpha = s.nclamp(s.push_float(5), s.float(0.03), s.float(1.0))
    var norm_thresh = s.nclamp(s.push_float(6), s.float(0.0), s.float(1.0))
    var jit_x_px = s.push_float(7)
    var jit_y_px = s.push_float(8)
    var raw_gamma = s.push_float(9)
    var var_gamma = s.select_f(s.fgt(raw_gamma, s.float(0.01)), s.nclamp(raw_gamma, s.float(0.5), s.float(2.5)), s.float(1.0))
    s.return_if(s.logical_or(s.uge(dx, out_w), s.uge(dy, out_h)))

    var fow = s.float_from_uint(out_w)
    var foh = s.float_from_uint(out_h)
    var frw = s.float_from_uint(ren_w)
    var frh = s.float_from_uint(ren_h)
    var inv_ow = s.fdiv(s.float(1.0), fow)
    var inv_oh = s.fdiv(s.float(1.0), foh)
    var inv_rw = s.fdiv(s.float(1.0), frw)
    var inv_rh = s.fdiv(s.float(1.0), frh)

    var u = s.fmul(s.fadd(s.float_from_uint(dx), s.float(0.5)), inv_ow)
    var v = s.fmul(s.fadd(s.float_from_uint(dy), s.float(0.5)), inv_oh)

    var cur_pkg = emit_tsr4_drs_uv_and_cur_3x3_spv(
        s, tex_cur, u, v, jit_x_px, jit_y_px, frw, frh, inv_ow, inv_oh, inv_rw, inv_rh
    )
    var u_cur = cur_pkg[0]
    var v_cur = cur_pkg[1]
    var u_lo = cur_pkg[2]
    var u_hi = cur_pkg[3]
    var v_lo = cur_pkg[4]
    var v_hi = cur_pkg[5]
    var taps = cur_pkg[6].copy()
    var cur_r = cur_pkg[7]
    var cur_g = cur_pkg[8]
    var cur_b = cur_pkg[9]
    var sub_d2 = cur_pkg[10]

    # 3x3 YCoCg first & second moments (`m1`, `m2`) for variance-guided AABB clipping
    var m1_y = s.fvar(s.float(0.0)); var m1_co = s.fvar(s.float(0.0)); var m1_cg = s.fvar(s.float(0.0))
    var m2_y = s.fvar(s.float(0.0)); var m2_co = s.fvar(s.float(0.0)); var m2_cg = s.fvar(s.float(0.0))
    for ti in range(9):
        var t_r = s.extract_f(taps[ti], 0)
        var t_g = s.extract_f(taps[ti], 1)
        var t_b = s.extract_f(taps[ti], 2)
        var ty_c = s.fma(t_r, s.float(0.25), s.fma(t_g, s.float(0.5), s.fmul(t_b, s.float(0.25))))
        var tco_c = s.fsub(s.fmul(t_r, s.float(0.5)), s.fmul(t_b, s.float(0.5)))
        var tcg_c = s.fsub(s.fmul(t_g, s.float(0.5)), s.fma(t_r, s.float(0.25), s.fmul(t_b, s.float(0.25))))
        s.store(m1_y, s.fadd(s.load_f(m1_y), ty_c))
        s.store(m1_co, s.fadd(s.load_f(m1_co), tco_c))
        s.store(m1_cg, s.fadd(s.load_f(m1_cg), tcg_c))
        s.store(m2_y, s.fma(ty_c, ty_c, s.load_f(m2_y)))
        s.store(m2_co, s.fma(tco_c, tco_c, s.load_f(m2_co)))
        s.store(m2_cg, s.fma(tcg_c, tcg_c, s.load_f(m2_cg)))
    var inv9 = s.float(1.0 / 9.0)
    var mu_y = s.fmul(s.load_f(m1_y), inv9)
    var mu_co = s.fmul(s.load_f(m1_co), inv9)
    var mu_cg = s.fmul(s.load_f(m1_cg), inv9)
    var sig_y = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.fmul(s.load_f(m2_y), inv9), s.fmul(mu_y, mu_y))))
    var sig_co = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.fmul(s.load_f(m2_co), inv9), s.fmul(mu_co, mu_co))))
    var sig_cg = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.fmul(s.load_f(m2_cg), inv9), s.fmul(mu_cg, mu_cg))))

    # Shared 3x3 closest-depth velocity dilation (`emit_tsr_dilate_velocity_3x3_spv`, #007)
    var dil_meta = emit_tsr_dilate_velocity_3x3_spv(s, tex_meta, u_cur, v_cur, inv_ow, inv_oh, u_lo, u_hi, v_lo, v_hi)
    var vx = dil_meta[0]
    var vy = dil_meta[1]
    var cur_z = dil_meta[2]
    var reactive = dil_meta[3]

    # Read immutable render-res octahedral normals staged in `b_post` by `aaa_tsr_v4_pack_inputs_shader`
    var sx_n = s.umin(s.isub(ren_w, s.uint(1)), s.uint_from_float(s.fmul(u_cur, fow)))
    var sy_n = s.umin(s.isub(ren_h, s.uint(1)), s.uint_from_float(s.fmul(v_cur, foh)))
    var src_pb = s.iadd(
        s.uint(UInt32(TSR4_POST_NORMAL_BASE_WORD)),
        s.imul(s.iadd(s.imul(sy_n, ren_w), sx_n), s.uint(UInt32(TSR4_POST_NORMAL_STRIDE_WORDS))),
    )
    var cur_nx = s.load_float(b_post, s.iadd(src_pb, s.uint(UInt32(TSR4_POST_NORMAL_NX_OFFSET))))
    var cur_ny = s.load_float(b_post, s.iadd(src_pb, s.uint(UInt32(TSR4_POST_NORMAL_NY_OFFSET))))

    var hist_u = s.fsub(u, vx)
    var hist_v = s.fsub(v, vy)
    var in_hist = s.logical_and(
        s.logical_and(s.fge(hist_u, s.float(0.0)), s.flt(hist_u, s.float(1.0))),
        s.logical_and(s.fge(hist_v, s.float(0.0)), s.flt(hist_v, s.float(1.0))),
    )

    # Static / integer-pixel fast path: 1 texel_fetch_f2d(tex_hist) + 1 texel_fetch_f2d(tex_lock) instead of 5+4 taps!
    var h_pos_x = s.fsub(s.fmul(hist_u, fow), s.float(0.5))
    var h_pos_y = s.fsub(s.fmul(hist_v, foh), s.float(0.5))
    var near_hx_f = s.ffloor(s.fadd(h_pos_x, s.float(0.5)))
    var near_hy_f = s.ffloor(s.fadd(h_pos_y, s.float(0.5)))
    var sub_h_max = s.nmax(s.fabs(s.fsub(h_pos_x, near_hx_f)), s.fabs(s.fsub(h_pos_y, near_hy_f)))
    var static_aligned = s.logical_or(
        s.flt(s.fadd(s.fabs(vx), s.fabs(vy)), s.float(1e-6)),
        s.flt(sub_h_max, s.float(1e-3)),
    )

    var hr_v = s.fvar(cur_r)
    var hg_v = s.fvar(cur_g)
    var hb_v = s.fvar(cur_b)
    var prev_conf_v = s.fvar(s.float(0.0))
    var prev_nx_v = s.fvar(cur_nx)
    var prev_ny_v = s.fvar(cur_ny)
    var prev_z_v = s.fvar(cur_z)

    var can_sample_hist = s.logical_and(s.logical_not(reset_h), in_hist)
    s.begin_if(can_sample_hist)
    s.begin_if(static_aligned)
    var shx = s.umin(s.isub(out_w, s.uint(1)), s.uint_from_float(s.nclamp(near_hx_f, s.float(0.0), s.fsub(fow, s.float(1.0)))))
    var shy = s.umin(s.isub(out_h, s.uint(1)), s.uint_from_float(s.nclamp(near_hy_f, s.float(0.0), s.fsub(foh, s.float(1.0)))))
    var s_coord = s.uvec2(shx, shy)
    var h_fast = s.texel_fetch_f2d(tex_hist, s_coord, s.uint(0))
    var lk_fast = s.texel_fetch_f2d(tex_lock, s_coord, s.uint(0))
    s.store(hr_v, s.nmax(s.float(0.0), s.extract_f(h_fast, 0)))
    s.store(hg_v, s.nmax(s.float(0.0), s.extract_f(h_fast, 1)))
    s.store(hb_v, s.nmax(s.float(0.0), s.extract_f(h_fast, 2)))
    s.store(prev_conf_v, s.nclamp(s.extract_f(lk_fast, 0), s.float(0.0), s.float(16.0)))
    s.store(prev_nx_v, s.extract_f(lk_fast, 1))
    s.store(prev_ny_v, s.extract_f(lk_fast, 2))
    s.store(prev_z_v, s.extract_f(lk_fast, 3))
    s.begin_else()
    var hist_rgb = emit_tsr4_catmull_rom_hist_spv(s, tex_hist, hist_u, hist_v, fow, foh, inv_ow, inv_oh)
    s.store(hr_v, hist_rgb[0])
    s.store(hg_v, hist_rgb[1])
    s.store(hb_v, hist_rgb[2])
    var lk_2x2 = _emit_tsr4_lock_validate_2x2_spv(
        s, tex_lock, hist_u, hist_v, fow, foh, cur_nx, cur_ny, cur_z, out_w, out_h
    )
    s.store(prev_conf_v, lk_2x2[0])
    s.store(prev_nx_v, lk_2x2[1])
    s.store(prev_ny_v, lk_2x2[2])
    s.store(prev_z_v, lk_2x2[3])
    s.end_if()
    s.end_if()

    var hr = s.load_f(hr_v)
    var hg = s.load_f(hg_v)
    var hb = s.load_f(hb_v)
    var prev_conf = s.load_f(prev_conf_v)
    var prev_nx = s.load_f(prev_nx_v)
    var prev_ny = s.load_f(prev_ny_v)
    var prev_z = s.load_f(prev_z_v)

    var n_err = s.fadd(s.fabs(s.fsub(cur_nx, prev_nx)), s.fabs(s.fsub(cur_ny, prev_ny)))
    var n_ok = s.fge(s.fsub(s.float(1.0), s.fmul(n_err, s.float(0.5))), norm_thresh)
    var z_diff = s.fabs(s.fsub(cur_z, prev_z))
    var z_ok = s.flt(z_diff, s.fma(s.fabs(cur_z), s.float(0.08), s.float(0.05)))
    var valid_h = s.logical_and(can_sample_hist, s.logical_and(z_ok, n_ok))

    # Velocity-adaptive YCoCg variance tightening for shimmer/ghosting suppression (#007)
    var vpx_x = s.fmul(vx, fow)
    var vpx_y = s.fmul(vy, foh)
    var vel_px = s.fsqrt(s.fma(vpx_x, vpx_x, s.fmul(vpx_y, vpx_y)))
    var eff_gamma = s.nmax(
        s.float(0.65),
        s.fdiv(var_gamma, s.fma(s.nmin(vel_px, s.float(8.0)), s.float(0.18), s.float(1.0))),
    )

    # 3x3 Ray-to-AABB YCoCg variance clipping from neighborhood mean `mu` toward history `h` (#007)
    var hy_c = s.fma(hr, s.float(0.25), s.fma(hg, s.float(0.5), s.fmul(hb, s.float(0.25))))
    var hco_c = s.fsub(s.fmul(hr, s.float(0.5)), s.fmul(hb, s.float(0.5)))
    var hcg_c = s.fsub(s.fmul(hg, s.float(0.5)), s.fma(hr, s.float(0.25), s.fmul(hb, s.float(0.25))))
    var ext_y = s.nmax(s.float(1e-4), s.fmul(eff_gamma, sig_y))
    var ext_co = s.nmax(s.float(1e-4), s.fmul(eff_gamma, sig_co))
    var ext_cg = s.nmax(s.float(1e-4), s.fmul(eff_gamma, sig_cg))
    var dy_h = s.fsub(hy_c, mu_y)
    var dco_h = s.fsub(hco_c, mu_co)
    var dcg_h = s.fsub(hcg_c, mu_cg)
    var r_box = s.nmax(
        s.fdiv(s.fabs(dy_h), ext_y),
        s.nmax(s.fdiv(s.fabs(dco_h), ext_co), s.fdiv(s.fabs(dcg_h), ext_cg)),
    )
    var clip_t = s.fdiv(s.float(1.0), s.nmax(s.float(1.0), r_box))
    var cy_c = s.fma(dy_h, clip_t, mu_y)
    var cco_c = s.fma(dco_h, clip_t, mu_co)
    var ccg_c = s.fma(dcg_h, clip_t, mu_cg)
    var chr_v = s.fvar(s.nmax(s.float(0.0), s.fsub(s.fadd(cy_c, cco_c), ccg_c)))
    var chg_v = s.fvar(s.nmax(s.float(0.0), s.fadd(cy_c, ccg_c)))
    var chb_v = s.fvar(s.nmax(s.float(0.0), s.fsub(s.fsub(cy_c, cco_c), ccg_c)))

    # 3x3 Karis spatial disocclusion fallback wrapped in `if (!valid_h)` (saves 10 FP32 fdivs on >95% of warps!)
    s.begin_if(s.logical_not(valid_h))
    var dis_rgb = emit_tsr4_spatial_disocclusion_3x3_spv(s, taps)
    s.store(chr_v, dis_rgb[0])
    s.store(chg_v, dis_rgb[1])
    s.store(chb_v, dis_rgb[2])
    s.end_if()
    var chr = s.load_f(chr_v)
    var chg = s.load_f(chg_v)
    var chb = s.load_f(chb_v)

    # Fast Blackman-Harris proximity weight (0 exp2 SFU) + velocity/reactive confidence decay (#007)
    var bh_t = s.nmax(s.float(0.0), s.fma(s.float(-0.44), sub_d2, s.float(1.0)))
    var bh_t2 = s.fmul(bh_t, bh_t)
    var bh_prox = s.fmul(bh_t2, bh_t2)
    var vel_decay = s.nclamp(s.fsub(s.float(1.0), s.fmul(s.nmin(vel_px, s.float(8.0)), s.float(0.06))), s.float(0.50), s.float(1.0))
    var react_decay = s.nclamp(s.fsub(s.float(1.0), s.fmul(reactive, s.float(0.75))), s.float(0.25), s.float(1.0))
    var decayed_conf = s.fmul(prev_conf, s.fmul(vel_decay, react_decay))
    var eff_conf = s.select_f(valid_h, s.nmin(s.float(16.0), s.fadd(decayed_conf, bh_prox)), s.float(1.0))
    var conf_alpha = s.fdiv(bh_prox, s.nmax(s.float(1.0), eff_conf))
    var bh_base = s.fmul(base_alpha, s.fma(bh_prox, s.float(0.55), s.float(0.45)))
    var dis_alpha = s.select_f(reset_h, s.float(1.0), s.float(0.65))
    var blend_a = s.select_f(
        valid_h,
        s.nclamp(s.nmax(s.nmax(bh_base, conf_alpha), reactive), s.float(0.03), s.float(1.0)),
        dis_alpha,
    )

    emit_tsr4_karis_rcas_store_spv(
        s, b_hdr, img_out, img_lock, dx, dy, out_w,
        cur_r, cur_g, cur_b, chr, chg, chb, blend_a,
        eff_conf, cur_nx, cur_ny, cur_z,
        vx, vy,
        write_hdr_ssbo=WRITE_HDR_SSBO,
    )
    return s.finish()


def aaa_tsr_v4_image_resolve_shader(use_r11g11b10: Bool = True) -> List[UInt32]:
    """FlintTSR v4 Image-Backed Resolve Compute Shader (`group = 8 x 8`, backwards-compatible entry point).
    Delegates to `aaa_tsr_v4_image_resolve_shader_ex[WRITE_HDR_SSBO=True, USE_R11G11B10]`."""
    if use_r11g11b10:
        return aaa_tsr_v4_image_resolve_shader_ex[True, True]()
    return aaa_tsr_v4_image_resolve_shader_ex[True, False]()


def aaa_tsr_v4_resolve_native1x_shader[
    USE_R11G11B10: Bool = True,
    WRITE_HDR_SSBO: Bool = False,
    READ_OIT_REACTIVE: Bool = False,
]() -> List[UInt32]:
    """Native-1x Direct-LDS `FlintTSR v4` Resolve Compute Shader (`group = 16 x 8`).

    When `render_w == output_w && render_h == output_h` and no OIT/pre-TSR post passes run,
    eliminates `FlintTsrV4PackInputs` (`103 MB` traffic!) completely:
      - `16 x 8` WG cooperatively loads an `18 x 10` halo tile (`180` pixels / `128` threads = `1.41` loads/px)
        directly from read-only `b_hdr[0..5]` (`rgb, z, vel_xy`) into compact LDS (`3,600 B`/WG)
      - Computes 5-tap sub-pixel Blackman-Harris reconstruction, 3x3 YCoCg moments, and 5-tap
        closest-depth velocity dilation **100% from LDS** (0 texture fetches for current frame!)
      - Uses static/integer-pixel 1-tap `texel_fetch_f2d` fast path vs 5-tap Catmull-Rom + 2x2 lock
      - Wraps 3x3 Karis spatial disocclusion fallback in `if (!valid_h)` (100% from LDS)
      - Writes `img_out` (`B10G11R11`/`RGBA16F`) + `img_lock` (`RGBA16F`) directly, skipping
        `b_hdr` writeback by default (`WRITE_HDR_SSBO = False`).

    Shares the exact `BIND_TSR4_*` descriptor layout & `Push[0..9]` ABI with `aaa_tsr_v4_image_resolve_shader`.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=16, group_height=8, push_words=TSR4_PUSH_WORDS)
    var b_hdr: UInt32
    comptime if WRITE_HDR_SSBO:
        b_hdr = s.buffer(BIND_TSR4_HDR)
    else:
        b_hdr = _buffer_readonly(s, BIND_TSR4_HDR)
    var b_oit = UInt32(0)
    comptime if READ_OIT_REACTIVE:
        b_oit = _buffer_readonly(s, BIND_TSR4_OIT)
    var tex_hist = s.sampled_image_2d(BIND_TSR4_HIST_TEX)
    var tex_lock = s.sampled_image_2d(BIND_TSR4_LOCK_TEX)
    comptime COLOR_FMT: UInt32 = IMAGE_FORMAT_R11F_G11F_B10F if USE_R11G11B10 else IMAGE_FORMAT_RGBA16F
    var img_out = s.storage_image_2d(BIND_TSR4_OUT_IMG, format=COLOR_FMT)
    var img_lock = s.storage_image_2d(BIND_TSR4_LOCK_IMG, format=IMAGE_FORMAT_RGBA16F)

    # 18 x 10 cooperative LDS tile (`180` texels): 3,600 B/WG total (lossless FP16x2 RG + FP32 B/Z/VX/VY)
    var lds_rg = s.workgroup_array_u32(180)
    var lds_b = s.workgroup_array_f32(180)
    var lds_z = s.workgroup_array_f32(180)
    var lds_vx = s.workgroup_array_f32(180)
    var lds_vy = s.workgroup_array_f32(180)

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var out_w = s.push_word(0)
    var out_h = s.push_word(1)
    var reset_h = s.ine(s.push_word(4), s.uint(0))
    var base_alpha = s.nclamp(s.push_float(5), s.float(0.03), s.float(1.0))
    var norm_thresh = s.nclamp(s.push_float(6), s.float(0.0), s.float(1.0))
    var jit_x_px = s.push_float(7)
    var jit_y_px = s.push_float(8)
    var raw_gamma = s.push_float(9)
    var var_gamma = s.select_f(s.fgt(raw_gamma, s.float(0.01)), s.nclamp(raw_gamma, s.float(0.5), s.float(2.5)), s.float(1.0))

    var wg_x = s.workgroup_axis(0)
    var wg_y = s.workgroup_axis(1)
    var lx = s.local_axis(0)
    var ly = s.local_axis(1)
    var tid = s.iadd(s.shl(ly, s.uint(4)), lx)
    var base_x = s.shl(wg_x, s.uint(4))
    var base_y = s.shl(wg_y, s.uint(3))
    var max_x = s.isub(s.umax(s.uint(1), out_w), s.uint(1))
    var max_y = s.isub(s.umax(s.uint(1), out_h), s.uint(1))

    # Cooperative Load Pass 0: all 128 threads load tile indices 0..127 from contiguous `b_hdr[0..5]`
    var ty0 = s.udiv(tid, s.uint(18))
    var tx0 = s.isub(tid, s.imul(ty0, s.uint(18)))
    var rx0 = s.iadd(base_x, tx0)
    var ry0 = s.iadd(base_y, ty0)
    var cx0 = s.umin(max_x, s.select_u(s.ine(rx0, s.uint(0)), s.isub(rx0, s.uint(1)), s.uint(0)))
    var cy0 = s.umin(max_y, s.select_u(s.ine(ry0, s.uint(0)), s.isub(ry0, s.uint(1)), s.uint(0)))
    var hb0 = s.imul(s.iadd(s.imul(cy0, out_w), cx0), s.uint(8))
    var r0 = s.nmax(s.float(0.0), s.load_float(b_hdr, hb0))
    var g0 = s.nmax(s.float(0.0), s.load_float(b_hdr, s.iadd(hb0, s.uint(1))))
    var b0 = s.nmax(s.float(0.0), s.load_float(b_hdr, s.iadd(hb0, s.uint(2))))
    s.store_workgroup_u32(lds_rg[0], lds_rg[1], tid, s.pack_f16x2(r0, g0))
    s.store_workgroup_f32(lds_b[0], lds_b[1], tid, b0)
    s.store_workgroup_f32(lds_z[0], lds_z[1], tid, s.load_float(b_hdr, s.iadd(hb0, s.uint(3))))
    s.store_workgroup_f32(lds_vx[0], lds_vx[1], tid, s.load_float(b_hdr, s.iadd(hb0, s.uint(4))))
    s.store_workgroup_f32(lds_vy[0], lds_vy[1], tid, s.load_float(b_hdr, s.iadd(hb0, s.uint(5))))

    # Cooperative Load Pass 1: threads 0..51 load remaining 52 halo pixels (indices 128..179)
    var idx1 = s.iadd(tid, s.uint(128))
    s.begin_if(s.ult(idx1, s.uint(180)))
    var ty1 = s.udiv(idx1, s.uint(18))
    var tx1 = s.isub(idx1, s.imul(ty1, s.uint(18)))
    var rx1 = s.iadd(base_x, tx1)
    var ry1 = s.iadd(base_y, ty1)
    var cx1 = s.umin(max_x, s.select_u(s.ine(rx1, s.uint(0)), s.isub(rx1, s.uint(1)), s.uint(0)))
    var cy1 = s.umin(max_y, s.select_u(s.ine(ry1, s.uint(0)), s.isub(ry1, s.uint(1)), s.uint(0)))
    var hb1 = s.imul(s.iadd(s.imul(cy1, out_w), cx1), s.uint(8))
    var r1 = s.nmax(s.float(0.0), s.load_float(b_hdr, hb1))
    var g1 = s.nmax(s.float(0.0), s.load_float(b_hdr, s.iadd(hb1, s.uint(1))))
    var b1 = s.nmax(s.float(0.0), s.load_float(b_hdr, s.iadd(hb1, s.uint(2))))
    s.store_workgroup_u32(lds_rg[0], lds_rg[1], idx1, s.pack_f16x2(r1, g1))
    s.store_workgroup_f32(lds_b[0], lds_b[1], idx1, b1)
    s.store_workgroup_f32(lds_z[0], lds_z[1], idx1, s.load_float(b_hdr, s.iadd(hb1, s.uint(3))))
    s.store_workgroup_f32(lds_vx[0], lds_vx[1], idx1, s.load_float(b_hdr, s.iadd(hb1, s.uint(4))))
    s.store_workgroup_f32(lds_vy[0], lds_vy[1], idx1, s.load_float(b_hdr, s.iadd(hb1, s.uint(5))))
    s.end_if()

    # Uniform workgroup barrier BEFORE out-of-bounds early return!
    s.workgroup_barrier()
    s.return_if(s.logical_or(s.uge(dx, out_w), s.uge(dy, out_h)))

    var fow = s.float_from_uint(out_w)
    var foh = s.float_from_uint(out_h)
    var inv_ow = s.fdiv(s.float(1.0), fow)
    var inv_oh = s.fdiv(s.float(1.0), foh)
    var u = s.fmul(s.fadd(s.float_from_uint(dx), s.float(0.5)), inv_ow)
    var v = s.fmul(s.fadd(s.float_from_uint(dy), s.float(0.5)), inv_oh)

    # Own pixel octahedral normal `(oct_nx, oct_ny)` directly from L1-resident `b_hdr[own_hb + 6..7]`
    var own_pix = s.iadd(s.imul(dy, out_w), dx)
    var own_hb = s.imul(own_pix, s.uint(8))
    var cur_nx = s.load_float(b_hdr, s.iadd(own_hb, s.uint(6)))
    var cur_ny = s.load_float(b_hdr, s.iadd(own_hb, s.uint(7)))
    var reactive = s.float(0.0)
    comptime if READ_OIT_REACTIVE:
        var oit_r = s.load_float(b_oit, s.iadd(s.uint(UInt32(AAA_OIT_REACTIVE_BASE_WORDS)), own_pix))
        reactive = s.nclamp(s.nmax(s.float(0.0), oit_r), s.float(0.0), s.float(1.0))

    # Gather 3x3 neighborhood `(C, L, R, T, B, TL, TR, BL, BR)` 100% from LDS!
    var c_idx = s.iadd(s.imul(s.iadd(ly, s.uint(1)), s.uint(18)), s.iadd(lx, s.uint(1)))
    var l_idx = s.isub(c_idx, s.uint(1))
    var r_idx = s.iadd(c_idx, s.uint(1))
    var t_idx = s.isub(c_idx, s.uint(18))
    var b_idx = s.iadd(c_idx, s.uint(18))
    var tl_idx = s.isub(t_idx, s.uint(1))
    var tr_idx = s.iadd(t_idx, s.uint(1))
    var bl_idx = s.isub(b_idx, s.uint(1))
    var br_idx = s.iadd(b_idx, s.uint(1))
    var idxs9 = [c_idx, l_idx, r_idx, t_idx, b_idx, tl_idx, tr_idx, bl_idx, br_idx]

    var taps_r = List[UInt32](capacity=9)
    var taps_g = List[UInt32](capacity=9)
    var taps_b = List[UInt32](capacity=9)
    var m1_y = s.fvar(s.float(0.0)); var m1_co = s.fvar(s.float(0.0)); var m1_cg = s.fvar(s.float(0.0))
    var m2_y = s.fvar(s.float(0.0)); var m2_co = s.fvar(s.float(0.0)); var m2_cg = s.fvar(s.float(0.0))
    for ti in range(9):
        var ii = idxs9[ti]
        var rg = s.unpack_f16x2(s.load_workgroup_u32(lds_rg[0], lds_rg[1], ii))
        var t_r = rg[0]
        var t_g = rg[1]
        var t_b = s.load_workgroup_f32(lds_b[0], lds_b[1], ii)
        taps_r.append(t_r); taps_g.append(t_g); taps_b.append(t_b)
        var ty_c = s.fma(t_r, s.float(0.25), s.fma(t_g, s.float(0.5), s.fmul(t_b, s.float(0.25))))
        var tco_c = s.fsub(s.fmul(t_r, s.float(0.5)), s.fmul(t_b, s.float(0.5)))
        var tcg_c = s.fsub(s.fmul(t_g, s.float(0.5)), s.fma(t_r, s.float(0.25), s.fmul(t_b, s.float(0.25))))
        s.store(m1_y, s.fadd(s.load_f(m1_y), ty_c))
        s.store(m1_co, s.fadd(s.load_f(m1_co), tco_c))
        s.store(m1_cg, s.fadd(s.load_f(m1_cg), tcg_c))
        s.store(m2_y, s.fma(ty_c, ty_c, s.load_f(m2_y)))
        s.store(m2_co, s.fma(tco_c, tco_c, s.load_f(m2_co)))
        s.store(m2_cg, s.fma(tcg_c, tcg_c, s.load_f(m2_cg)))
    var inv9 = s.float(1.0 / 9.0)
    var mu_y = s.fmul(s.load_f(m1_y), inv9)
    var mu_co = s.fmul(s.load_f(m1_co), inv9)
    var mu_cg = s.fmul(s.load_f(m1_cg), inv9)
    var sig_y = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.fmul(s.load_f(m2_y), inv9), s.fmul(mu_y, mu_y))))
    var sig_co = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.fmul(s.load_f(m2_co), inv9), s.fmul(mu_co, mu_co))))
    var sig_cg = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.fmul(s.load_f(m2_cg), inv9), s.fmul(mu_cg, mu_cg))))

    # Native-1x sub-pixel unjittered 5-tap Blackman-Harris reconstruction from LDS `(C, L, R, T, B)` (0 exp2 SFU)
    var sdx = jit_x_px
    var sdy = s.fneg(jit_y_px)
    var sdx2 = s.fmul(sdx, sdx)
    var sdy2 = s.fmul(sdy, sdy)
    var sub_d2 = s.nmin(s.float(1.0), s.fadd(sdx2, sdy2))
    var bh_k = s.float(-0.44)
    var t0_bh = s.nmax(s.float(0.0), s.fma(bh_k, sub_d2, s.float(1.0)))
    var t0_2 = s.fmul(t0_bh, t0_bh)
    var bh_prox = s.fmul(t0_2, t0_2)
    var dxl = s.fadd(sdx, s.float(1.0))
    var dxr = s.fsub(sdx, s.float(1.0))
    var dyt = s.fadd(sdy, s.float(1.0))
    var dyb = s.fsub(sdy, s.float(1.0))
    var tl_bh = s.nmax(s.float(0.0), s.fma(bh_k, s.fma(dxl, dxl, sdy2), s.float(1.0)))
    var wl = s.fmul(s.fmul(tl_bh, tl_bh), s.fmul(tl_bh, tl_bh))
    var tr_bh = s.nmax(s.float(0.0), s.fma(bh_k, s.fma(dxr, dxr, sdy2), s.float(1.0)))
    var wr = s.fmul(s.fmul(tr_bh, tr_bh), s.fmul(tr_bh, tr_bh))
    var tt_bh = s.nmax(s.float(0.0), s.fma(bh_k, s.fma(dyt, dyt, sdx2), s.float(1.0)))
    var wt = s.fmul(s.fmul(tt_bh, tt_bh), s.fmul(tt_bh, tt_bh))
    var tb_bh = s.nmax(s.float(0.0), s.fma(bh_k, s.fma(dyb, dyb, sdx2), s.float(1.0)))
    var wb = s.fmul(s.fmul(tb_bh, tb_bh), s.fmul(tb_bh, tb_bh))
    var inv_bh = s.fdiv(s.float(1.0), s.nmax(s.float(1e-5), s.fadd(bh_prox, s.fadd(s.fadd(wl, wr), s.fadd(wt, wb)))))
    var cur_r = s.fmul(s.fma(taps_r[0], bh_prox, s.fma(taps_r[1], wl, s.fma(taps_r[2], wr, s.fma(taps_r[3], wt, s.fmul(taps_r[4], wb))))), inv_bh)
    var cur_g = s.fmul(s.fma(taps_g[0], bh_prox, s.fma(taps_g[1], wl, s.fma(taps_g[2], wr, s.fma(taps_g[3], wt, s.fmul(taps_g[4], wb))))), inv_bh)
    var cur_b = s.fmul(s.fma(taps_b[0], bh_prox, s.fma(taps_b[1], wl, s.fma(taps_b[2], wr, s.fma(taps_b[3], wt, s.fmul(taps_b[4], wb))))), inv_bh)

    # 5-tap closest-depth velocity dilation `(C, L, R, T, B)` 100% from LDS!
    var best_z_v = s.fvar(s.load_workgroup_f32(lds_z[0], lds_z[1], c_idx))
    var best_vx_v = s.fvar(s.load_workgroup_f32(lds_vx[0], lds_vx[1], c_idx))
    var best_vy_v = s.fvar(s.load_workgroup_f32(lds_vy[0], lds_vy[1], c_idx))
    for ni in range(1, 5):
        var nii = idxs9[ni]
        var nz = s.load_workgroup_f32(lds_z[0], lds_z[1], nii)
        var closer = s.flt(nz, s.load_f(best_z_v))
        s.store(best_z_v, s.select_f(closer, nz, s.load_f(best_z_v)))
        s.store(best_vx_v, s.select_f(closer, s.load_workgroup_f32(lds_vx[0], lds_vx[1], nii), s.load_f(best_vx_v)))
        s.store(best_vy_v, s.select_f(closer, s.load_workgroup_f32(lds_vy[0], lds_vy[1], nii), s.load_f(best_vy_v)))
    var vx = s.load_f(best_vx_v)
    var vy = s.load_f(best_vy_v)
    var cur_z = s.load_f(best_z_v)

    var hist_u = s.fsub(u, vx)
    var hist_v = s.fsub(v, vy)
    var in_hist = s.logical_and(
        s.logical_and(s.fge(hist_u, s.float(0.0)), s.flt(hist_u, s.float(1.0))),
        s.logical_and(s.fge(hist_v, s.float(0.0)), s.flt(hist_v, s.float(1.0))),
    )

    # Static / integer-pixel fast path: 1 texel_fetch_f2d(tex_hist) + 1 texel_fetch_f2d(tex_lock) instead of 5+4 taps!
    var h_pos_x = s.fsub(s.fmul(hist_u, fow), s.float(0.5))
    var h_pos_y = s.fsub(s.fmul(hist_v, foh), s.float(0.5))
    var near_hx_f = s.ffloor(s.fadd(h_pos_x, s.float(0.5)))
    var near_hy_f = s.ffloor(s.fadd(h_pos_y, s.float(0.5)))
    var sub_h_max = s.nmax(s.fabs(s.fsub(h_pos_x, near_hx_f)), s.fabs(s.fsub(h_pos_y, near_hy_f)))
    var static_aligned = s.logical_or(
        s.flt(s.fadd(s.fabs(vx), s.fabs(vy)), s.float(1e-6)),
        s.flt(sub_h_max, s.float(1e-3)),
    )

    var hr_v = s.fvar(cur_r)
    var hg_v = s.fvar(cur_g)
    var hb_v = s.fvar(cur_b)
    var prev_conf_v = s.fvar(s.float(0.0))
    var prev_nx_v = s.fvar(cur_nx)
    var prev_ny_v = s.fvar(cur_ny)
    var prev_z_v = s.fvar(cur_z)

    var can_sample_hist = s.logical_and(s.logical_not(reset_h), in_hist)
    s.begin_if(can_sample_hist)
    s.begin_if(static_aligned)
    var shx = s.umin(max_x, s.uint_from_float(s.nclamp(near_hx_f, s.float(0.0), s.fsub(fow, s.float(1.0)))))
    var shy = s.umin(max_y, s.uint_from_float(s.nclamp(near_hy_f, s.float(0.0), s.fsub(foh, s.float(1.0)))))
    var s_coord = s.uvec2(shx, shy)
    var h_fast = s.texel_fetch_f2d(tex_hist, s_coord, s.uint(0))
    var lk_fast = s.texel_fetch_f2d(tex_lock, s_coord, s.uint(0))
    s.store(hr_v, s.nmax(s.float(0.0), s.extract_f(h_fast, 0)))
    s.store(hg_v, s.nmax(s.float(0.0), s.extract_f(h_fast, 1)))
    s.store(hb_v, s.nmax(s.float(0.0), s.extract_f(h_fast, 2)))
    s.store(prev_conf_v, s.nclamp(s.extract_f(lk_fast, 0), s.float(0.0), s.float(16.0)))
    s.store(prev_nx_v, s.extract_f(lk_fast, 1))
    s.store(prev_ny_v, s.extract_f(lk_fast, 2))
    s.store(prev_z_v, s.extract_f(lk_fast, 3))
    s.begin_else()
    var hist_rgb = emit_tsr4_catmull_rom_hist_spv(s, tex_hist, hist_u, hist_v, fow, foh, inv_ow, inv_oh)
    s.store(hr_v, hist_rgb[0])
    s.store(hg_v, hist_rgb[1])
    s.store(hb_v, hist_rgb[2])
    var lk_2x2 = _emit_tsr4_lock_validate_2x2_spv(
        s, tex_lock, hist_u, hist_v, fow, foh, cur_nx, cur_ny, cur_z, out_w, out_h
    )
    s.store(prev_conf_v, lk_2x2[0])
    s.store(prev_nx_v, lk_2x2[1])
    s.store(prev_ny_v, lk_2x2[2])
    s.store(prev_z_v, lk_2x2[3])
    s.end_if()
    s.end_if()

    var hr = s.load_f(hr_v)
    var hg = s.load_f(hg_v)
    var hb = s.load_f(hb_v)
    var prev_conf = s.load_f(prev_conf_v)
    var prev_nx = s.load_f(prev_nx_v)
    var prev_ny = s.load_f(prev_ny_v)
    var prev_z = s.load_f(prev_z_v)

    var n_err = s.fadd(s.fabs(s.fsub(cur_nx, prev_nx)), s.fabs(s.fsub(cur_ny, prev_ny)))
    var n_ok = s.fge(s.fsub(s.float(1.0), s.fmul(n_err, s.float(0.5))), norm_thresh)
    var z_diff = s.fabs(s.fsub(cur_z, prev_z))
    var z_ok = s.flt(z_diff, s.fma(s.fabs(cur_z), s.float(0.08), s.float(0.05)))
    var valid_h = s.logical_and(can_sample_hist, s.logical_and(z_ok, n_ok))

    # Velocity-adaptive YCoCg variance tightening + Ray-to-AABB clipping
    var vpx_x = s.fmul(vx, fow)
    var vpx_y = s.fmul(vy, foh)
    var vel_px = s.fsqrt(s.fma(vpx_x, vpx_x, s.fmul(vpx_y, vpx_y)))
    var eff_gamma = s.nmax(
        s.float(0.65),
        s.fdiv(var_gamma, s.fma(s.nmin(vel_px, s.float(8.0)), s.float(0.18), s.float(1.0))),
    )
    var hy_c = s.fma(hr, s.float(0.25), s.fma(hg, s.float(0.5), s.fmul(hb, s.float(0.25))))
    var hco_c = s.fsub(s.fmul(hr, s.float(0.5)), s.fmul(hb, s.float(0.5)))
    var hcg_c = s.fsub(s.fmul(hg, s.float(0.5)), s.fma(hr, s.float(0.25), s.fmul(hb, s.float(0.25))))
    var ext_y = s.nmax(s.float(1e-4), s.fmul(eff_gamma, sig_y))
    var ext_co = s.nmax(s.float(1e-4), s.fmul(eff_gamma, sig_co))
    var ext_cg = s.nmax(s.float(1e-4), s.fmul(eff_gamma, sig_cg))
    var dy_h = s.fsub(hy_c, mu_y)
    var dco_h = s.fsub(hco_c, mu_co)
    var dcg_h = s.fsub(hcg_c, mu_cg)
    var r_box = s.nmax(
        s.fdiv(s.fabs(dy_h), ext_y),
        s.nmax(s.fdiv(s.fabs(dco_h), ext_co), s.fdiv(s.fabs(dcg_h), ext_cg)),
    )
    var clip_t = s.fdiv(s.float(1.0), s.nmax(s.float(1.0), r_box))
    var cy_c = s.fma(dy_h, clip_t, mu_y)
    var cco_c = s.fma(dco_h, clip_t, mu_co)
    var ccg_c = s.fma(dcg_h, clip_t, mu_cg)
    var chr_v = s.fvar(s.nmax(s.float(0.0), s.fsub(s.fadd(cy_c, cco_c), ccg_c)))
    var chg_v = s.fvar(s.nmax(s.float(0.0), s.fadd(cy_c, ccg_c)))
    var chb_v = s.fvar(s.nmax(s.float(0.0), s.fsub(s.fsub(cy_c, cco_c), ccg_c)))

    # Conditional 3x3 Karis spatial disocclusion fallback from LDS (skipped on >95% of warps!)
    s.begin_if(s.logical_not(valid_h))
    var g_ws = [
        Float32(0.25), Float32(0.125), Float32(0.125), Float32(0.125), Float32(0.125),
        Float32(0.0625), Float32(0.0625), Float32(0.0625), Float32(0.0625),
    ]
    var sr = s.fvar(s.float(0.0))
    var sg = s.fvar(s.float(0.0))
    var sb = s.fvar(s.float(0.0))
    var sw = s.fvar(s.float(0.0))
    for ti in range(9):
        var r = taps_r[ti]; var g = taps_g[ti]; var b = taps_b[ti]
        var lum = s.fma(r, s.float(0.2126), s.fma(g, s.float(0.7152), s.fmul(b, s.float(0.0722))))
        var w = s.fdiv(s.float(g_ws[ti]), s.fadd(s.float(1.0), lum))
        s.store(sr, s.fma(r, w, s.load_f(sr)))
        s.store(sg, s.fma(g, w, s.load_f(sg)))
        s.store(sb, s.fma(b, w, s.load_f(sb)))
        s.store(sw, s.fadd(s.load_f(sw), w))
    var inv_w = s.fdiv(s.float(1.0), s.nmax(s.float(1e-5), s.load_f(sw)))
    s.store(chr_v, s.fmul(s.load_f(sr), inv_w))
    s.store(chg_v, s.fmul(s.load_f(sg), inv_w))
    s.store(chb_v, s.fmul(s.load_f(sb), inv_w))
    s.end_if()

    var chr = s.load_f(chr_v)
    var chg = s.load_f(chg_v)
    var chb = s.load_f(chb_v)
    var vel_decay = s.nclamp(s.fsub(s.float(1.0), s.fmul(s.nmin(vel_px, s.float(8.0)), s.float(0.06))), s.float(0.50), s.float(1.0))
    var react_decay = s.nclamp(s.fsub(s.float(1.0), s.fmul(reactive, s.float(0.75))), s.float(0.25), s.float(1.0))
    var decayed_conf = s.fmul(prev_conf, s.fmul(vel_decay, react_decay))
    var eff_conf = s.select_f(valid_h, s.nmin(s.float(16.0), s.fadd(decayed_conf, bh_prox)), s.float(1.0))
    var conf_alpha = s.fdiv(bh_prox, s.nmax(s.float(1.0), eff_conf))
    var bh_base = s.fmul(base_alpha, s.fma(bh_prox, s.float(0.55), s.float(0.45)))
    var dis_alpha = s.select_f(reset_h, s.float(1.0), s.float(0.65))
    var blend_a = s.select_f(
        valid_h,
        s.nclamp(s.nmax(s.nmax(bh_base, conf_alpha), reactive), s.float(0.03), s.float(1.0)),
        dis_alpha,
    )

    emit_tsr4_karis_rcas_store_spv(
        s, b_hdr, img_out, img_lock, dx, dy, out_w,
        cur_r, cur_g, cur_b, chr, chg, chb, blend_a,
        eff_conf, cur_nx, cur_ny, cur_z,
        vx, vy,
        write_hdr_ssbo=WRITE_HDR_SSBO,
    )
    return s.finish()


def aaa_fxaa_upscale_spatial_fallback_shader(use_r11g11b10: Bool = True) -> List[UInt32]:
    """Full 3x3 FXAA 3.11 luma edge-detect spatial AA + bilinear upscale fallback when TSR history is disabled,
    running cleanly even when `tsr_scale < 1.0` (`render_w < output_w`).
    Samples all 9 taps (M, N, S, E, W, NW, NE, SW, SE), computes full 3x3 Sobel orientation + gradient side
    selection + 8-step edge endpoint span blend + FXAA 3.11 cubic smoothstep subpixel anti-aliasing.
    Shares `BIND_TSR4_*` layout (`b_hdr` at 0, `b_post` at 1, `tex_cur` at 3, `tex_meta` at 5, `img_out` at 7)
    and writes all 8 words of `b_hdr[0..7]`: RGB, true linear depth `tex_meta.z`, velocity `tex_meta.xy`, and
    immutable render-res octahedral normal `(oct_nx, oct_ny)` staged in `b_post` by `aaa_tsr_v4_pack_inputs_shader`
    (zero concurrent `b_hdr` read/write race during upscaling, #007).
    Push[0]=output_w, Push[1]=output_h, Push[2]=edge_threshold_bits, Push[3]=subpix_blend_bits,
    Push[4]=render_w (0 -> output_w), Push[5]=render_h (0 -> output_h)."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=TSR4_PUSH_WORDS)
    var b_hdr = s.buffer(BIND_TSR4_HDR)
    var b_post = _buffer_readonly(s, BIND_TSR4_POST)
    var tex_src = s.sampled_image_2d(BIND_TSR4_CUR_TEX)
    var tex_meta = s.sampled_image_2d(BIND_TSR4_META_TEX)
    var color_fmt = IMAGE_FORMAT_R11F_G11F_B10F if use_r11g11b10 else IMAGE_FORMAT_RGBA16F
    var img_dst = s.storage_image_2d(BIND_TSR4_OUT_IMG, format=color_fmt)

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var w = s.push_word(0)
    var h = s.push_word(1)
    var edge_th = s.nmax(s.float(0.02), s.push_float(2))
    var subpix = s.nclamp(s.push_float(3), s.float(0.0), s.float(1.0))
    var rw_in = s.push_word(4)
    var rh_in = s.push_word(5)
    var rw = s.select_u(s.ine(rw_in, s.uint(0)), rw_in, w)
    var rh = s.select_u(s.ine(rh_in, s.uint(0)), rh_in, h)
    s.return_if(s.logical_or(s.uge(dx, w), s.uge(dy, h)))

    var fow = s.float_from_uint(w)
    var foh = s.float_from_uint(h)
    var frw = s.float_from_uint(rw)
    var frh = s.float_from_uint(rh)
    var iw_out = s.fdiv(s.float(1.0), fow)
    var ih_out = s.fdiv(s.float(1.0), foh)
    var u_out = s.fmul(s.fadd(s.float_from_uint(dx), s.float(0.5)), iw_out)
    var v_out = s.fmul(s.fadd(s.float_from_uint(dy), s.float(0.5)), ih_out)
    # Map into active `[0..rw, 0..rh]` subrect of full-capacity `output_w x output_h` `tsr4_cur_img`/`tsr4_meta_img` (#007)
    var u_lo = s.fmul(s.float(0.5), iw_out)
    var v_lo = s.fmul(s.float(0.5), ih_out)
    var u_hi = s.nmax(u_lo, s.fmul(s.fsub(frw, s.float(0.5)), iw_out))
    var v_hi = s.nmax(v_lo, s.fmul(s.fsub(frh, s.float(0.5)), ih_out))
    var u = s.nclamp(s.fmul(u_out, s.fmul(frw, iw_out)), u_lo, u_hi)
    var v = s.nclamp(s.fmul(v_out, s.fmul(frh, ih_out)), v_lo, v_hi)
    var iw_src = iw_out
    var ih_src = ih_out
    var u_w = s.nclamp(s.fsub(u, iw_src), u_lo, u_hi)
    var u_e = s.nclamp(s.fadd(u, iw_src), u_lo, u_hi)
    var v_n = s.nclamp(s.fsub(v, ih_src), v_lo, v_hi)
    var v_s = s.nclamp(s.fadd(v, ih_src), v_lo, v_hi)

    # Full 3x3 neighborhood fetch (M, N, S, E, W, NW, NE, SW, SE)
    var cm = s.sample_2d_lod(tex_src, s.vec2(u, v), s.float(0.0))
    var cn = s.sample_2d_lod(tex_src, s.vec2(u, v_n), s.float(0.0))
    var cs = s.sample_2d_lod(tex_src, s.vec2(u, v_s), s.float(0.0))
    var ce = s.sample_2d_lod(tex_src, s.vec2(u_e, v), s.float(0.0))
    var cw = s.sample_2d_lod(tex_src, s.vec2(u_w, v), s.float(0.0))
    var cnw = s.sample_2d_lod(tex_src, s.vec2(u_w, v_n), s.float(0.0))
    var cne = s.sample_2d_lod(tex_src, s.vec2(u_e, v_n), s.float(0.0))
    var csw = s.sample_2d_lod(tex_src, s.vec2(u_w, v_s), s.float(0.0))
    var cse = s.sample_2d_lod(tex_src, s.vec2(u_e, v_s), s.float(0.0))

    # Nearest-sampled metadata (`vel_u`, `vel_v`, true `linear_z`) + discrete octahedral normal `(oct_nx, oct_ny)` (#007)
    var meta_c = s.sample_2d_lod(tex_meta, s.vec2(u, v), s.float(0.0))
    var vel_u = s.extract_f(meta_c, 0)
    var vel_v = s.extract_f(meta_c, 1)
    var lin_z = s.extract_f(meta_c, 2)
    var sx_n = s.umin(s.isub(rw, s.uint(1)), s.uint_from_float(s.fmul(u, fow)))
    var sy_n = s.umin(s.isub(rh, s.uint(1)), s.uint_from_float(s.fmul(v, foh)))
    var src_pb = s.iadd(
        s.uint(UInt32(TSR4_POST_NORMAL_BASE_WORD)),
        s.imul(s.iadd(s.imul(sy_n, rw), sx_n), s.uint(UInt32(TSR4_POST_NORMAL_STRIDE_WORDS))),
    )
    var oct_nx = s.load_float(b_post, s.iadd(src_pb, s.uint(UInt32(TSR4_POST_NORMAL_NX_OFFSET))))
    var oct_ny = s.load_float(b_post, s.iadd(src_pb, s.uint(UInt32(TSR4_POST_NORMAL_NY_OFFSET))))

    # Perceptual tone-compressed luma `l / (1 + l)` so HDR highlights don't overwhelm edge contrast
    var lm_r = s.fma(s.extract_f(cm, 0), s.float(0.299), s.fma(s.extract_f(cm, 1), s.float(0.587), s.fmul(s.extract_f(cm, 2), s.float(0.114))))
    var ln_r = s.fma(s.extract_f(cn, 0), s.float(0.299), s.fma(s.extract_f(cn, 1), s.float(0.587), s.fmul(s.extract_f(cn, 2), s.float(0.114))))
    var ls_r = s.fma(s.extract_f(cs, 0), s.float(0.299), s.fma(s.extract_f(cs, 1), s.float(0.587), s.fmul(s.extract_f(cs, 2), s.float(0.114))))
    var le_r = s.fma(s.extract_f(ce, 0), s.float(0.299), s.fma(s.extract_f(ce, 1), s.float(0.587), s.fmul(s.extract_f(ce, 2), s.float(0.114))))
    var lw_r = s.fma(s.extract_f(cw, 0), s.float(0.299), s.fma(s.extract_f(cw, 1), s.float(0.587), s.fmul(s.extract_f(cw, 2), s.float(0.114))))
    var lnw_r = s.fma(s.extract_f(cnw, 0), s.float(0.299), s.fma(s.extract_f(cnw, 1), s.float(0.587), s.fmul(s.extract_f(cnw, 2), s.float(0.114))))
    var lne_r = s.fma(s.extract_f(cne, 0), s.float(0.299), s.fma(s.extract_f(cne, 1), s.float(0.587), s.fmul(s.extract_f(cne, 2), s.float(0.114))))
    var lsw_r = s.fma(s.extract_f(csw, 0), s.float(0.299), s.fma(s.extract_f(csw, 1), s.float(0.587), s.fmul(s.extract_f(csw, 2), s.float(0.114))))
    var lse_r = s.fma(s.extract_f(cse, 0), s.float(0.299), s.fma(s.extract_f(cse, 1), s.float(0.587), s.fmul(s.extract_f(cse, 2), s.float(0.114))))

    var lm = s.fdiv(s.nmax(s.float(0.0), lm_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lm_r)))
    var ln = s.fdiv(s.nmax(s.float(0.0), ln_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), ln_r)))
    var ls = s.fdiv(s.nmax(s.float(0.0), ls_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), ls_r)))
    var le = s.fdiv(s.nmax(s.float(0.0), le_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), le_r)))
    var lw = s.fdiv(s.nmax(s.float(0.0), lw_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lw_r)))
    var lnw = s.fdiv(s.nmax(s.float(0.0), lnw_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lnw_r)))
    var lne = s.fdiv(s.nmax(s.float(0.0), lne_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lne_r)))
    var lsw = s.fdiv(s.nmax(s.float(0.0), lsw_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lsw_r)))
    var lse = s.fdiv(s.nmax(s.float(0.0), lse_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lse_r)))

    var lmin = s.nmin(lm, s.nmin(s.nmin(ln, ls), s.nmin(le, lw)))
    var lmax = s.nmax(lm, s.nmax(s.nmax(ln, ls), s.nmax(le, lw)))
    var lrange = s.fsub(lmax, lmin)
    var is_edge = s.fge(lrange, s.nmax(edge_th, s.fmul(lmax, s.float(0.125))))

    # FXAA 3.11 3x3 subpixel low-pass aliasing factor: `(3 - 2*t) * t^2 * subpix`
    var l_ns = s.fadd(ln, ls)
    var l_ew = s.fadd(le, lw)
    var l_corners = s.fadd(s.fadd(lnw, lne), s.fadd(lsw, lse))
    var l_avg3x3 = s.fmul(s.fma(s.fadd(l_ns, l_ew), s.float(2.0), l_corners), s.float(1.0 / 12.0))
    var sp_raw = s.nclamp(s.fdiv(s.fabs(s.fsub(l_avg3x3, lm)), s.nmax(s.float(1e-4), lrange)), s.float(0.0), s.float(1.0))
    var sp_smooth = s.fmul(s.fmul(sp_raw, sp_raw), s.fma(sp_raw, s.float(-2.0), s.float(3.0)))
    var subpix_blend = s.fmul(s.fmul(sp_smooth, sp_smooth), subpix)

    # Full 3x3 Sobel horizontal vs vertical edge orientation
    var two_lm = s.fmul(lm, s.float(2.0))
    var edge_h = s.fma(
        s.fabs(s.fsub(l_ns, two_lm)),
        s.float(2.0),
        s.fadd(
            s.fabs(s.fsub(s.fadd(lnw, lsw), s.fmul(lw, s.float(2.0)))),
            s.fabs(s.fsub(s.fadd(lne, lse), s.fmul(le, s.float(2.0)))),
        ),
    )
    var edge_v = s.fma(
        s.fabs(s.fsub(l_ew, two_lm)),
        s.float(2.0),
        s.fadd(
            s.fabs(s.fsub(s.fadd(lnw, lne), s.fmul(ln, s.float(2.0)))),
            s.fabs(s.fsub(s.fadd(lsw, lse), s.fmul(ls, s.float(2.0)))),
        ),
    )
    var is_horiz = s.fge(edge_h, edge_v)

    # Select perpendicular normal side with stronger local contrast (`grad_pos >= grad_neg`)
    var l_neg = s.select_f(is_horiz, ln, lw)
    var l_pos = s.select_f(is_horiz, ls, le)
    var grad_neg = s.fabs(s.fsub(l_neg, lm))
    var grad_pos = s.fabs(s.fsub(l_pos, lm))
    var step_sign = s.select_f(s.fge(grad_pos, grad_neg), s.float(1.0), s.float(-1.0))
    var grad_max = s.nmax(grad_neg, grad_pos)
    var l_edge_mid = s.fmul(s.fadd(lm, s.select_f(s.fge(grad_pos, grad_neg), l_pos, l_neg)), s.float(0.5))

    # 8-step bilateral edge endpoint search along the edge tangent (FXAA 3.11 High Quality)
    var step_perp_u = s.select_f(is_horiz, s.float(0.0), s.fmul(iw_src, step_sign))
    var step_perp_v = s.select_f(is_horiz, s.fmul(ih_src, step_sign), s.float(0.0))
    var tang_u = s.select_f(is_horiz, iw_src, s.float(0.0))
    var tang_v = s.select_f(is_horiz, s.float(0.0), ih_src)
    var base_u = s.fma(step_perp_u, s.float(0.5), u)
    var base_v = s.fma(step_perp_v, s.float(0.5), v)

    var end_th = s.fmul(grad_max, s.float(0.25))
    var d_pos_v = s.fvar(s.float(8.5))
    var d_neg_v = s.fvar(s.float(8.5))
    var done_p_v = s.uvar(s.uint(0))
    var done_n_v = s.uvar(s.uint(0))
    var step_idx_v = s.uvar(s.uint(1))
    s.begin_loop()
    var step_i = s.load_u(step_idx_v)
    s.break_if(s.uge(step_i, s.uint(9)))
    var both_done = s.logical_and(
        s.ine(s.load_u(done_p_v), s.uint(0)),
        s.ine(s.load_u(done_n_v), s.uint(0)),
    )
    s.break_if(both_done)
    var step_f = s.float_from_uint(step_i)
    s.begin_if(s.ieq(s.load_u(done_p_v), s.uint(0)))
    var sp = s.sample_2d_lod(
        tex_src, s.vec2(s.fma(tang_u, step_f, base_u), s.fma(tang_v, step_f, base_v)), s.float(0.0)
    )
    var lp_r = s.fma(s.extract_f(sp, 0), s.float(0.299), s.fma(s.extract_f(sp, 1), s.float(0.587), s.fmul(s.extract_f(sp, 2), s.float(0.114))))
    var lp = s.fdiv(s.nmax(s.float(0.0), lp_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lp_r)))
    s.begin_if(s.fge(s.fabs(s.fsub(lp, l_edge_mid)), end_th))
    s.store(d_pos_v, step_f)
    s.store(done_p_v, s.uint(1))
    s.end_if()
    s.end_if()
    s.begin_if(s.ieq(s.load_u(done_n_v), s.uint(0)))
    var sn = s.sample_2d_lod(
        tex_src, s.vec2(s.fsub(base_u, s.fmul(tang_u, step_f)), s.fsub(base_v, s.fmul(tang_v, step_f))), s.float(0.0)
    )
    var ln_st_r = s.fma(s.extract_f(sn, 0), s.float(0.299), s.fma(s.extract_f(sn, 1), s.float(0.587), s.fmul(s.extract_f(sn, 2), s.float(0.114))))
    var ln_st = s.fdiv(s.nmax(s.float(0.0), ln_st_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), ln_st_r)))
    s.begin_if(s.fge(s.fabs(s.fsub(ln_st, l_edge_mid)), end_th))
    s.store(d_neg_v, step_f)
    s.store(done_n_v, s.uint(1))
    s.end_if()
    s.end_if()
    s.store(step_idx_v, s.iadd(step_i, s.uint(1)))
    s.end_loop()

    var d_pos = s.load_f(d_pos_v)
    var d_neg = s.load_f(d_neg_v)
    var edge_blend = s.nmax(
        s.float(0.0),
        s.fsub(s.float(0.5), s.fdiv(s.nmin(d_pos, d_neg), s.fadd(d_pos, d_neg))),
    )
    var final_blend = s.select_f(is_edge, s.nmax(subpix_blend, edge_blend), s.float(0.0))
    var out_c = s.sample_2d_lod(
        tex_src,
        s.vec2(s.fma(step_perp_u, final_blend, u), s.fma(step_perp_v, final_blend, v)),
        s.float(0.0),
    )
    var out_r = s.extract_f(out_c, 0)
    var out_g = s.extract_f(out_c, 1)
    var out_b = s.extract_f(out_c, 2)
    s.image_write(img_dst, s.uvec2(dx, dy), s.vec4(out_r, out_g, out_b, s.float(1.0)))
    var out_hb = s.imul(s.iadd(s.imul(dy, w), dx), s.uint(8))
    s.store_float(b_hdr, out_hb, out_r)
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(1)), out_g)
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(2)), out_b)
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(3)), lin_z)
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(4)), vel_u)
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(5)), vel_v)
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(6)), oct_nx)
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(7)), oct_ny)
    return s.finish()


@fieldwise_init
struct HdrDisplayConfig(Copyable, ImplicitlyCopyable, Movable):
    """Closed-loop display color configuration shared by HDR10 PQ, scRGB FP16, and SDR AgX."""
    var display_mode: UInt32
    var peak_luminance_nits: Float32
    var paper_white_nits: Float32
    var saturation: Float32
    var contrast: Float32

    @staticmethod
    def hdr10(peak_nits: Float32 = 1000.0, paper_white_nits: Float32 = 203.0) -> Self:
        return Self(AAA_DISPLAY_HDR10_PQ, peak_nits, paper_white_nits, Float32(1.0), Float32(1.0))

    @staticmethod
    def scrgb(peak_nits: Float32 = 1000.0, paper_white_nits: Float32 = 203.0) -> Self:
        return Self(AAA_DISPLAY_EXTENDED_SCRGB_FP16, peak_nits, paper_white_nits, Float32(1.0), Float32(1.0))


def _pq_oetf_cpu(nits_norm_10k: Float32) -> Float32:
    var y = max(Float32(0.0), min(Float32(1.0), nits_norm_10k))
    var m1 = Float32(0.1593017578125)
    var m2 = Float32(78.84375)
    var c1 = Float32(0.8359375)
    var c2 = Float32(18.8515625)
    var c3 = Float32(18.6875)
    var ym1 = exp(log(max(Float32(1e-7), y)) * m1) if y > Float32(0.0) else Float32(0.0)
    var num = c1 + c2 * ym1
    var den = Float32(1.0) + c3 * ym1
    var frac = max(Float32(0.0), num / den)
    return exp(log(max(Float32(1e-7), frac)) * m2) if frac > Float32(0.0) else Float32(0.0)


def hdr_display_encode_cpu(linear_rgb: Vec3, cfg: HdrDisplayConfig) -> Vec3:
    """CPU reference for Flint v6 closed-loop HDR10 PQ & Extended Linear scRGB FP16 display encoding:
    runs peak-aware AgX tonemapping + saturation/contrast grading before Rec.2020 PQ or scRGB scaling."""
    var peak_ratio = max(Float32(1.0), cfg.peak_luminance_nits / max(Float32(80.0), cfg.paper_white_nits))
    var sr = max(Float32(0.0), linear_rgb.x / peak_ratio)
    var sg = max(Float32(0.0), linear_rgb.y / peak_ratio)
    var sb = max(Float32(0.0), linear_rgb.z / peak_ratio)
    # Peak-preserving smooth filmic rolloff (matching GPU AgX shoulder)
    var tr = sr / (sr + Float32(0.65))
    var tg = sg / (sg + Float32(0.65))
    var tb = sb / (sb + Float32(0.65))
    var luma = tr * Float32(0.2126) + tg * Float32(0.7152) + tb * Float32(0.0722)
    var gr = max(Float32(0.0), min(Float32(1.0), (luma + (tr - luma) * cfg.saturation - Float32(0.5)) * cfg.contrast + Float32(0.5)))
    var gg = max(Float32(0.0), min(Float32(1.0), (luma + (tg - luma) * cfg.saturation - Float32(0.5)) * cfg.contrast + Float32(0.5)))
    var gb = max(Float32(0.0), min(Float32(1.0), (luma + (tb - luma) * cfg.saturation - Float32(0.5)) * cfg.contrast + Float32(0.5)))

    var disp_r = gr * peak_ratio
    var disp_g = gg * peak_ratio
    var disp_b = gb * peak_ratio

    if cfg.display_mode == AAA_DISPLAY_HDR10_PQ:
        var nits_scale = cfg.paper_white_nits / Float32(10000.0)
        var r2020 = (disp_r * Float32(0.627404) + disp_g * Float32(0.329283) + disp_b * Float32(0.043313)) * nits_scale
        var g2020 = (disp_r * Float32(0.069097) + disp_g * Float32(0.919540) + disp_b * Float32(0.011362)) * nits_scale
        var b2020 = (disp_r * Float32(0.016391) + disp_g * Float32(0.088013) + disp_b * Float32(0.895595)) * nits_scale
        return Vec3(_pq_oetf_cpu(r2020), _pq_oetf_cpu(g2020), _pq_oetf_cpu(b2020))
    if cfg.display_mode == AAA_DISPLAY_EXTENDED_SCRGB_FP16:
        var sc_scale = cfg.paper_white_nits / Float32(80.0)
        return Vec3(disp_r * sc_scale, disp_g * sc_scale, disp_b * sc_scale)
    return Vec3(gr, gg, gb)


def hdr_composite_ui_paper_white_cpu(
    scene_encoded: Vec3,
    ui_srgb: Vec3,
    ui_alpha: Float32,
    cfg: HdrDisplayConfig,
) -> Vec3:
    """Composites SDR sRGB UI (`ui_srgb`, `ui_alpha`) at `cfg.paper_white_nits` directly over
    an HDR10 PQ or Extended Linear scRGB FP16 display surface."""
    var a = max(Float32(0.0), min(Float32(1.0), ui_alpha))
    var ur = max(Float32(0.0), min(Float32(1.0), ui_srgb.x))
    var ug = max(Float32(0.0), min(Float32(1.0), ui_srgb.y))
    var ub = max(Float32(0.0), min(Float32(1.0), ui_srgb.z))
    # Linearize UI sRGB (~gamma 2.2)
    var ul_r = ur * ur
    var ul_g = ug * ug
    var ul_b = ub * ub
    var ui_disp = Vec3(ur, ug, ub)
    if cfg.display_mode == AAA_DISPLAY_EXTENDED_SCRGB_FP16:
        var pw = cfg.paper_white_nits / Float32(80.0)
        ui_disp = Vec3(ul_r * pw, ul_g * pw, ul_b * pw)
    elif cfg.display_mode == AAA_DISPLAY_HDR10_PQ:
        var ns = cfg.paper_white_nits / Float32(10000.0)
        var r2020 = (ul_r * Float32(0.627404) + ul_g * Float32(0.329283) + ul_b * Float32(0.043313)) * ns
        var g2020 = (ul_r * Float32(0.069097) + ul_g * Float32(0.919540) + ul_b * Float32(0.011362)) * ns
        var b2020 = (ul_r * Float32(0.016391) + ul_g * Float32(0.088013) + ul_b * Float32(0.895595)) * ns
        ui_disp = Vec3(_pq_oetf_cpu(r2020), _pq_oetf_cpu(g2020), _pq_oetf_cpu(b2020))
    return scene_encoded * (Float32(1.0) - a) + ui_disp * a


def eval_physical_ev100_exposure_cpu(
    scene_radiance_luma: Float32,
    ae: SotaAutoExposure,
    prev_ev100: Float32 = Float32(10.0),
    dt_s: Float32 = Float32(1.0 / 60.0),
    user_comp_ev: Float32 = Float32(0.0),
    snap: Bool = False,
) -> Tuple[Float32, Float32, Float32]:
    """Bridges `sota_camera_exposure` physical EV100 metering & adaptation into post-processing.
    Returns `(metered_ev100, adapted_ev100, exposure_multiplier)`."""
    var safe_luma = max(Float32(1e-6), min(Float32(1e30), scene_radiance_luma)) if isfinite(scene_radiance_luma) else Float32(0.18)
    var safe_prev = max(Float32(-40.0), min(Float32(40.0), prev_ev100)) if isfinite(prev_ev100) else Float32(10.0)
    var safe_dt = max(Float32(0.0), dt_s) if isfinite(dt_s) else Float32(0.0)
    var safe_comp = max(Float32(-30.0), min(Float32(30.0), user_comp_ev)) if isfinite(user_comp_ev) else Float32(0.0)
    var safe_nits_per_unit = max(Float32(1e-6), ae.nits_per_unit) if isfinite(ae.nits_per_unit) else Float32(28444.444)
    var nits = safe_luma * safe_nits_per_unit
    if not isfinite(nits):
        nits = Float32(1e12)
    var metered_ev = ev100_from_nits_cpu(nits)
    var target_ev = sota_ae_target_ev_cpu(ae, metered_ev, safe_comp)
    var adapted_ev = target_ev if snap else sota_ae_adapt_cpu(ae, safe_prev, target_ev, safe_dt)
    var mult = ae.exposure_for_ev(adapted_ev)
    return (metered_ev, adapted_ev, mult)
