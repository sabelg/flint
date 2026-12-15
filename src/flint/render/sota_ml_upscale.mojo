"""Area C (`sota:ml`): learned temporal upscaler, a drop-in for the `FlintTSR v3` resolve.

The resolve keeps TSR v3's reconstruction (unjittered bilinear current sample with 3x3 Laplacian sharpening
and min/max clamp, closest-depth velocity dilation, 5-tap Catmull-Rom history, Karis-weighted 3x3 YCoCg
moments) and replaces its two hand-tuned decisions with a small MLP per output pixel:

- the variance clip box size `gamma` (TSR: `clamp(1.22 - 0.08 * vel_px, 0.85, 1.25)`), and
- the current-frame blend weight (TSR: Blackman-Harris proximity x velocity / reactive attenuation).

Features: squared distance to the nearest render sample, output-pixel velocity, relative depth change
against the history, history deviation outside the unit-sigma box (before clipping), local relative luma
contrast and the render/output scale. MLP `6 -> H (ReLU) -> 2`; `gamma = 0.5 + 1.5 sigmoid(o0)`,
`w_cur = 0.02 + 0.98 sigmoid(o1)`, reactive pixels still drop history as in TSR.

Trained only on Flint-rendered sequences (`~/flint-models/_train/render/train_up.py`, data from
`datagen_up.mojo`); the weights stay outside the repo. With no weights file the renderer keeps the
TSR v3 resolve. Output layout is identical to TSR v3 (history `rgb z` at `hist_out`, 8-word HDR record at
`AAA_POST_BLOOM_BASE`), so everything downstream is unchanged.

Weights `.flmlw` (little endian): magic `FLMLUP01`, u32 NF (= 6), u32 H, then f32 `w1[H][NF]`, `b1[H]`,
`w2[2][H]`, `b2[2]`.
"""
from std.math import exp, floor, max, min, sqrt
from std.memory import bitcast
from flint.platform.os import env_now, read_bytes
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vulkan import (
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    PIPELINE_COMPUTE,
    PIPELINE_TRANSFER,
    VulkanGpu,
)
from flint.render.spirv import AaaSpirvModule, IMAGE_FORMAT_RGBA16F, MODEL_GL_COMPUTE
from flint.render.aaa_post_tsr import emit_tsr_dilate_velocity_3x3_spv
from flint.render.aaa_post_tsr import (
    BIND_TSR4_CUR_TEX,
    BIND_TSR4_HDR,
    BIND_TSR4_HIST_TEX,
    BIND_TSR4_LOCK_IMG,
    BIND_TSR4_LOCK_TEX,
    BIND_TSR4_META_TEX,
    BIND_TSR4_OUT_IMG,
    BIND_TSR4_POST,
    TSR4_PUSH_WORDS,
)

comptime SOTA_ML_UP_NF: Int = 6
comptime SOTA_ML_UP_DEFAULT_WEIGHTS: String = "/flint-models/_train/render/weights/sota_ml_upscale_v1.flmlw"


struct SotaMlUpWeights(Copyable, Movable):
    var hidden: Int
    var data: List[Float32]  # w1[H][NF], b1[H], w2[2][H], b2[2]

    def __init__(out self):
        self.hidden = 0
        self.data = List[Float32]()

    def __init__(out self, hidden: Int):
        self.hidden = hidden
        self.data = List[Float32](length=hidden * SOTA_ML_UP_NF + hidden + 2 * hidden + 2, fill=0.0)

    def valid(self) -> Bool:
        return self.hidden > 0 and len(self.data) == self.hidden * (SOTA_ML_UP_NF + 3) + 2

    def w1(self, j: Int, f: Int) -> Float32:
        return self.data[j * SOTA_ML_UP_NF + f]

    def b1(self, j: Int) -> Float32:
        return self.data[self.hidden * SOTA_ML_UP_NF + j]

    def w2(self, o: Int, j: Int) -> Float32:
        return self.data[self.hidden * (SOTA_ML_UP_NF + 1) + o * self.hidden + j]

    def b2(self, o: Int) -> Float32:
        return self.data[self.hidden * (SOTA_ML_UP_NF + 3) + o]

    def set(mut self, index: Int, v: Float32):
        self.data[index] = v


def _u32_at(data: List[UInt8], at: Int) -> UInt32:
    return UInt32(data[at]) | (UInt32(data[at + 1]) << 8) | (UInt32(data[at + 2]) << 16) | (UInt32(data[at + 3]) << 24)


def sota_ml_up_parse_weights(data: List[UInt8]) -> SotaMlUpWeights:
    """Parses a `FLMLUP01` blob; returns an invalid (empty) set on any mismatch."""
    var magic = "FLMLUP01"
    if len(data) < 16:
        return SotaMlUpWeights()
    for i in range(8):
        if data[i] != magic.as_bytes()[i]:
            return SotaMlUpWeights()
    var nf = Int(_u32_at(data, 8))
    var hid = Int(_u32_at(data, 12))
    if nf != SOTA_ML_UP_NF or hid < 1 or hid > 64:
        return SotaMlUpWeights()
    var w = SotaMlUpWeights(hid)
    if len(data) != 16 + len(w.data) * 4:
        return SotaMlUpWeights()
    for i in range(len(w.data)):
        w.data[i] = bitcast[DType.float32](_u32_at(data, 16 + 4 * i))
    return w^


def sota_ml_up_serialize_weights(w: SotaMlUpWeights) -> List[UInt8]:
    var out = List[UInt8]()
    for b in "FLMLUP01".as_bytes():
        out.append(b)
    var hdr = [UInt32(SOTA_ML_UP_NF), UInt32(w.hidden)]
    for v in hdr:
        for s in range(4):
            out.append(UInt8((v >> UInt32(8 * s)) & 0xFF))
    for x in w.data:
        var u = bitcast[DType.uint32](x)
        for s in range(4):
            out.append(UInt8((u >> UInt32(8 * s)) & 0xFF))
    return out^


def sota_ml_up_default_weights_path() -> String:
    var p = env_now("FLINT_SOTA_ML_UPSCALE_WEIGHTS")
    if p != "":
        return p
    return env_now("HOME") + SOTA_ML_UP_DEFAULT_WEIGHTS


def sota_ml_up_load_weights(path: String) -> SotaMlUpWeights:
    return sota_ml_up_parse_weights(read_bytes(path))


def _sigmoid(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + exp(-x))


def sota_ml_up_mlp_cpu(w: SotaMlUpWeights, f: Array[Float32, 6]) -> Tuple[Float32, Float32]:
    """`(gamma, w_cur)` from the features (CPU reference of the baked-constant MLP)."""
    var o0 = w.b2(0)
    var o1 = w.b2(1)
    for j in range(w.hidden):
        var pre = w.b1(j)
        for q in range(SOTA_ML_UP_NF):
            pre += w.w1(j, q) * f[q]
        var hj = max(pre, Float32(0.0))
        o0 += w.w2(0, j) * hj
        o1 += w.w2(1, j) * hj
    return (Float32(0.5) + Float32(1.5) * _sigmoid(o0), Float32(0.02) + Float32(0.98) * _sigmoid(o1))


# ============================================================================
# SPIR-V
# ============================================================================


def sota_ml_upscale_shader(w: SotaMlUpWeights) -> List[UInt32]:
    """Learned TSR v4 Image-Backed Resolve (`BIND_TSR4_*` 8-binding layout, drop-in for `aaa_tsr_v4_image_resolve_shader`).

    Uses hardware-bilinear `RGBA16F` `VkImage` inputs/outputs (`tex_cur`, `tex_hist`, `tex_meta`, `tex_lock`,
    `img_out`, `img_lock`) + direct `b_hdr` writeback and replaces the hand-tuned variance box `gamma` and
    temporal blend weight `w_cur` with a baked-constant `6 -> H (ReLU) -> 2` MLP per output pixel!
    Push layout identical to `aaa_tsr_v4_image_resolve_shader`:
      0=out_w, 1=out_h, 2=render_w, 3=render_h, 4=reset_history, 5=base_blend_alpha_bits,
      6=normal_lock_thresh_bits, 7=jitter_x_px_bits, 8=jitter_y_px_bits, 9=ycocg_gamma_bits, 10=rcas_sharp_bits."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=TSR4_PUSH_WORDS)
    var b_hdr = s.buffer(BIND_TSR4_HDR)
    var b_post = s.buffer(BIND_TSR4_POST)
    _ = b_post
    var tex_cur = s.sampled_image_2d(BIND_TSR4_CUR_TEX)
    var tex_hist = s.sampled_image_2d(BIND_TSR4_HIST_TEX)
    var tex_meta = s.sampled_image_2d(BIND_TSR4_META_TEX)
    var tex_lock = s.sampled_image_2d(BIND_TSR4_LOCK_TEX)
    var img_out = s.storage_image_2d(BIND_TSR4_OUT_IMG, format=IMAGE_FORMAT_RGBA16F)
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
    _ = s.push_float(9)
    var rcas_sharp = s.nclamp(s.push_float(10), s.float(0.0), s.float(1.0))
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

    # Sub-pixel unjittered coordinate + squared distance to nearest render texel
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

    # 3x3 hardware-bilinear neighborhood around unjittered current pixel inside active DRS subrect (#007)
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

    var cur_r = s.fma(cr, s.float(0.52), s.fmul(s.fadd(s.fadd(lr, rr), s.fadd(tr, br)), s.float(0.12)))
    var cur_g = s.fma(cg, s.float(0.52), s.fmul(s.fadd(s.fadd(lg, rg), s.fadd(tg, bg)), s.float(0.12)))
    var cur_b = s.fma(cb, s.float(0.52), s.fmul(s.fadd(s.fadd(lb, rb), s.fadd(tb, bb)), s.float(0.12)))

    # Karis-weighted 3x3 YCoCg first & second moments (`m1`, `m2`)
    var sum_wk = s.fvar(s.float(0.0))
    var m1_y = s.fvar(s.float(0.0)); var m1_co = s.fvar(s.float(0.0)); var m1_cg = s.fvar(s.float(0.0))
    var m2_y = s.fvar(s.float(0.0)); var m2_co = s.fvar(s.float(0.0)); var m2_cg = s.fvar(s.float(0.0))
    var taps = [c_mid, c_l, c_r, c_t, c_b, c_tl, c_tr, c_bl, c_br]
    for ti in range(9):
        var t_r = s.extract_f(taps[ti], 0)
        var t_g = s.extract_f(taps[ti], 1)
        var t_b = s.extract_f(taps[ti], 2)
        var ty_c = s.fma(t_r, s.float(0.25), s.fma(t_g, s.float(0.5), s.fmul(t_b, s.float(0.25))))
        var tco_c = s.fmul(s.fsub(t_r, t_b), s.float(0.5))
        var tcg_c = s.fma(t_g, s.float(0.5), s.fmul(s.fadd(t_r, t_b), s.float(-0.25)))
        var wk = s.fdiv(s.float(1.0), s.fma(s.nmax(s.float(0.0), ty_c), s.float(0.25), s.float(1.0)))
        s.store(sum_wk, s.fadd(s.load_f(sum_wk), wk))
        s.store(m1_y, s.fma(ty_c, wk, s.load_f(m1_y)))
        s.store(m1_co, s.fma(tco_c, wk, s.load_f(m1_co)))
        s.store(m1_cg, s.fma(tcg_c, wk, s.load_f(m1_cg)))
        s.store(m2_y, s.fma(s.fmul(ty_c, ty_c), wk, s.load_f(m2_y)))
        s.store(m2_co, s.fma(s.fmul(tco_c, tco_c), wk, s.load_f(m2_co)))
        s.store(m2_cg, s.fma(s.fmul(tcg_c, tcg_c), wk, s.load_f(m2_cg)))
    var inv_swk = s.fdiv(s.float(1.0), s.nmax(s.float(1e-5), s.load_f(sum_wk)))
    var mu_y = s.fmul(s.load_f(m1_y), inv_swk)
    var mu_co = s.fmul(s.load_f(m1_co), inv_swk)
    var mu_cg = s.fmul(s.load_f(m1_cg), inv_swk)
    var sig_y = s.fsqrt(s.nmax(s.float(1e-7), s.fsub(s.fmul(s.load_f(m2_y), inv_swk), s.fmul(mu_y, mu_y))))
    var sig_co = s.fsqrt(s.nmax(s.float(1e-7), s.fsub(s.fmul(s.load_f(m2_co), inv_swk), s.fmul(mu_co, mu_co))))
    var sig_cg = s.fsqrt(s.nmax(s.float(1e-7), s.fsub(s.fmul(s.load_f(m2_cg), inv_swk), s.fmul(mu_cg, mu_cg))))

    # Shared 3x3 closest-depth velocity dilation (`emit_tsr_dilate_velocity_3x3_spv`, #007)
    var dil_meta = emit_tsr_dilate_velocity_3x3_spv(s, tex_meta, u_cur, v_cur, inv_ow, inv_oh, u_lo, u_hi, v_lo, v_hi)
    var vel_u = dil_meta[0]
    var vel_v = dil_meta[1]
    var cur_z = dil_meta[2]
    var reactive = dil_meta[3]

    var hist_u = s.fsub(u, vel_u)
    var hist_v = s.fsub(v, vel_v)
    var in_hist = s.logical_and(
        s.logical_and(s.fge(hist_u, s.float(0.0)), s.flt(hist_u, s.float(1.0))),
        s.logical_and(s.fge(hist_v, s.float(0.0)), s.flt(hist_v, s.float(1.0))),
    )

    # 5-tap Jimenez Catmull-Rom bicubic history on hardware bilinear `tex_hist`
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

    # Persistent lock & normal/depth consistency from `tex_lock` + `b_hdr`
    var prev_lock = s.sample_2d_lod(tex_lock, s.vec2(hist_u, hist_v), s.float(0.0))
    var prev_conf = s.nclamp(s.extract_f(prev_lock, 0), s.float(0.0), s.float(16.0))
    var prev_nx = s.extract_f(prev_lock, 1)
    var prev_ny = s.extract_f(prev_lock, 2)
    var prev_z = s.extract_f(prev_lock, 3)
    var rel_dz = s.fdiv(s.fabs(s.fsub(cur_z, prev_z)), s.nmax(s.float(0.1), cur_z))
    var z_ok = s.flt(rel_dz, s.float(0.10))

    var sx_n = s.umin(s.isub(ren_w, s.uint(1)), s.uint_from_float(s.fmul(u_cur, frw)))
    var sy_n = s.umin(s.isub(ren_h, s.uint(1)), s.uint_from_float(s.fmul(v_cur, frh)))
    var src_hb = s.imul(s.iadd(s.imul(sy_n, ren_w), sx_n), s.uint(8))
    var cur_nx = s.load_float(b_hdr, s.iadd(src_hb, s.uint(6)))
    var cur_ny = s.load_float(b_hdr, s.iadd(src_hb, s.uint(7)))
    var n_err = s.fadd(s.fabs(s.fsub(cur_nx, prev_nx)), s.fabs(s.fsub(cur_ny, prev_ny)))
    var n_ok = s.fge(s.fsub(s.float(1.0), s.fmul(n_err, s.float(0.5))), norm_thresh)
    var valid_h = s.logical_and(
        s.logical_not(reset_h),
        s.logical_and(in_hist, s.logical_and(z_ok, s.logical_and(n_ok, s.flt(reactive, s.float(0.55))))),
    )

    # Compute 6-feature vector and evaluate baked-constant MLP `6 -> H (ReLU) -> 2` -> `(gamma, w_cur)`
    var hy_raw = s.fma(hr, s.float(0.25), s.fma(hg, s.float(0.5), s.fmul(hb, s.float(0.25))))
    var hco_raw = s.fmul(s.fsub(hr, hb), s.float(0.5))
    var hcg_raw = s.fma(hg, s.float(0.5), s.fmul(s.fadd(hr, hb), s.float(-0.25)))
    var d_y = s.fsub(hy_raw, mu_y)
    var d_co = s.fsub(hco_raw, mu_co)
    var d_cg = s.fsub(hcg_raw, mu_cg)
    var r_unit = s.nmax(
        s.fdiv(s.fabs(d_y), s.nmax(s.float(1e-4), sig_y)),
        s.nmax(s.fdiv(s.fabs(d_co), s.nmax(s.float(1e-4), sig_co)), s.fdiv(s.fabs(d_cg), s.nmax(s.float(1e-4), sig_cg))),
    )
    var vpx_x = s.fmul(vel_u, fow)
    var vpx_y = s.fmul(vel_v, foh)
    var vel_px = s.fsqrt(s.fma(vpx_x, vpx_x, s.fmul(vpx_y, vpx_y)))
    var feats = List[UInt32]()
    feats.append(sub_d2)
    feats.append(s.nmin(s.fmul(vel_px, s.float(0.25)), s.float(4.0)))
    feats.append(s.nmin(s.fmul(rel_dz, s.float(10.0)), s.float(4.0)))
    feats.append(s.fmul(s.nmin(s.nmax(s.fsub(r_unit, s.float(1.0)), s.float(0.0)), s.float(8.0)), s.float(0.25)))
    feats.append(s.fmul(s.nmin(s.fdiv(sig_y, s.fadd(s.nmax(s.float(0.0), mu_y), s.float(0.02))), s.float(4.0)), s.float(0.5)))
    feats.append(s.fdiv(frw, fow))

    var o0 = s.float(w.b2(0))
    var o1 = s.float(w.b2(1))
    for j in range(w.hidden):
        var pre = s.float(w.b1(j))
        for q in range(SOTA_ML_UP_NF):
            pre = s.fma(feats[q], s.float(w.w1(j, q)), pre)
        var hj = s.nmax(pre, s.float(0.0))
        o0 = s.fma(hj, s.float(w.w2(0, j)), o0)
        o1 = s.fma(hj, s.float(w.w2(1, j)), o1)
    var sg0 = s.fdiv(s.float(1.0), s.fadd(s.float(1.0), s.exp2(s.fmul(o0, s.float(-1.442695)))))
    var sg1 = s.fdiv(s.float(1.0), s.fadd(s.float(1.0), s.exp2(s.fmul(o1, s.float(-1.442695)))))
    var gamma = s.fma(sg0, s.float(1.5), s.float(0.5))
    var w_cur = s.fma(sg1, s.float(0.98), s.float(0.02))

    var clip_s = s.fdiv(s.float(1.0), s.nmax(s.float(1.0), s.fdiv(r_unit, gamma)))
    var hy_c = s.fma(d_y, clip_s, mu_y)
    var hco = s.fma(d_co, clip_s, mu_co)
    var hcg = s.fma(d_cg, clip_s, mu_cg)
    var tmp_yc = s.fsub(hy_c, hcg)
    var chr = s.nmax(s.float(0.0), s.fadd(tmp_yc, hco))
    var chg = s.nmax(s.float(0.0), s.fadd(hy_c, hcg))
    var chb = s.nmax(s.float(0.0), s.fsub(tmp_yc, hco))

    var eff_conf = s.select_f(valid_h, s.nmin(s.float(16.0), s.fadd(prev_conf, s.float(1.0))), s.float(1.0))
    var react_atten = s.nclamp(s.fsub(s.float(1.0), s.fmul(reactive, s.float(1.85))), s.float(0.0), s.float(1.0))
    var hw_ml = s.fmul(s.fsub(s.float(1.0), s.nmax(w_cur, base_alpha)), react_atten)
    var blend_a = s.select_f(valid_h, s.nclamp(s.fsub(s.float(1.0), hw_ml), s.float(0.02), s.float(1.0)), s.float(1.0))

    # Karis-tonemapped temporal blend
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

    var fin_r_v = s.fvar(s.fmul(tr_k, inv_k))
    var fin_g_v = s.fvar(s.fmul(tg_k, inv_k))
    var fin_b_v = s.fvar(s.fmul(tb_k, inv_k))

    # RCAS sharpening clamped to 5-tap neighborhood
    s.begin_if(s.fgt(rcas_sharp, s.float(0.001)))
    var r_c = s.load_f(fin_r_v); var g_c = s.load_f(fin_g_v); var b_c = s.load_f(fin_b_v)
    var r_mn = s.nmin(r_c, s.nmin(s.nmin(lr, rr), s.nmin(tr, br)))
    var r_mx = s.nmax(r_c, s.nmax(s.nmax(lr, rr), s.nmax(tr, br)))
    var g_mn = s.nmin(g_c, s.nmin(s.nmin(lg, rg), s.nmin(tg, bg)))
    var g_mx = s.nmax(g_c, s.nmax(s.nmax(lg, rg), s.nmax(tg, bg)))
    var b_mn = s.nmin(b_c, s.nmin(s.nmin(lb, rb), s.nmin(tb, bb)))
    var b_mx = s.nmax(b_c, s.nmax(s.nmax(lb, rb), s.nmax(tb, bb)))
    var l_mn = s.fma(r_mn, s.float(0.25), s.fma(g_mn, s.float(0.5), s.fmul(b_mn, s.float(0.25))))
    var l_mx = s.fma(r_mx, s.float(0.25), s.fma(g_mx, s.float(0.5), s.fmul(b_mx, s.float(0.25))))
    var peak_w = s.fmul(s.nclamp(s.fdiv(l_mn, s.nmax(s.float(1e-4), s.fmul(l_mx, s.float(4.0)))), s.float(0.0), s.float(0.25)), rcas_sharp)
    var w_neg = s.fneg(peak_w)
    var inv_w_rcas = s.fdiv(s.float(1.0), s.nmax(s.float(0.1), s.fma(w_neg, s.float(4.0), s.float(1.0))))
    s.store(fin_r_v, s.nclamp(s.fmul(s.fma(s.fadd(s.fadd(lr, rr), s.fadd(tr, br)), w_neg, r_c), inv_w_rcas), r_mn, r_mx))
    s.store(fin_g_v, s.nclamp(s.fmul(s.fma(s.fadd(s.fadd(lg, rg), s.fadd(tg, bg)), w_neg, g_c), inv_w_rcas), g_mn, g_mx))
    s.store(fin_b_v, s.nclamp(s.fmul(s.fma(s.fadd(s.fadd(lb, rb), s.fadd(tb, bb)), w_neg, b_c), inv_w_rcas), b_mn, b_mx))
    s.end_if()

    var fin_r = s.load_f(fin_r_v)
    var fin_g = s.load_f(fin_g_v)
    var fin_b = s.load_f(fin_b_v)
    var coord = s.uvec2(dx, dy)
    s.image_write(img_out, coord, s.vec4(fin_r, fin_g, fin_b, eff_conf))
    s.image_write(img_lock, coord, s.vec4(eff_conf, cur_nx, cur_ny, cur_z))
    var out_hb = s.imul(s.iadd(s.imul(dy, out_w), dx), s.uint(8))
    s.store_float(b_hdr, out_hb, fin_r)
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(1)), fin_g)
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(2)), fin_b)
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(3)), cur_z)
    return s.finish()


# ============================================================================
# CPU reference (one output pixel; for the GPU parity test)
# ============================================================================


struct SotaMlUpFrame(Movable):
    """CPU copies of what one `BIND_TSR4_*` resolve reads: render-res `b_hdr` (8 words/px: rgb, depth,
    vel_x, vel_y, oct_nx, oct_ny), optional render-res `meta` (`vel_x, vel_y, depth, reactive`, 4 words/px),
    output-res `hist` (`rgb, conf`, 4 words/px), optional output-res `lock` (`conf, oct_nx, oct_ny, depth`,
    4 words/px), jitter, base_alpha, norm_thresh, RCAS sharpness, and history enable."""
    var src_w: Int
    var src_h: Int
    var dst_w: Int
    var dst_h: Int
    var hdr: List[Float32]
    var hist: List[Float32]
    var meta: List[Float32]
    var lock: List[Float32]
    var jx: Float32
    var jy: Float32
    var sharp: Float32
    var base_alpha: Float32
    var norm_thresh: Float32
    var hist_on: Bool

    def __init__(out self, src_w: Int, src_h: Int, dst_w: Int, dst_h: Int):
        self.src_w = src_w
        self.src_h = src_h
        self.dst_w = dst_w
        self.dst_h = dst_h
        self.hdr = List[Float32](length=src_w * src_h * 8, fill=0.0)
        self.hist = List[Float32](length=dst_w * dst_h * 4, fill=0.0)
        self.meta = List[Float32]()
        self.lock = List[Float32]()
        self.jx = 0.0
        self.jy = 0.0
        self.sharp = 0.0
        self.base_alpha = Float32(0.08)
        self.norm_thresh = Float32(0.05)
        self.hist_on = True


def _src_hdr_bilinear(fr: SotaMlUpFrame, u_in: Float32, v_in: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
    """Hardware-equivalent normalized UV bilinear fetch from render-res `fr.hdr` (`rgb, depth`)."""
    var u = max(Float32(0.0), min(Float32(1.0), u_in))
    var v = max(Float32(0.0), min(Float32(1.0), v_in))
    var sw = fr.src_w
    var sh = fr.src_h
    var fx = max(Float32(0.0), min(u * Float32(sw) - Float32(0.5), max(Float32(0.0), Float32(sw - 1))))
    var fy = max(Float32(0.0), min(v * Float32(sh) - Float32(0.5), max(Float32(0.0), Float32(sh - 1))))
    var x0 = min(sw - 1, Int(floor(fx)))
    var y0 = min(sh - 1, Int(floor(fy)))
    var x1 = min(sw - 1, x0 + 1)
    var y1 = min(sh - 1, y0 + 1)
    var tx = max(Float32(0.0), min(Float32(1.0), fx - Float32(x0)))
    var ty = max(Float32(0.0), min(Float32(1.0), fy - Float32(y0)))
    var ws = [(Float32(1.0) - tx) * (Float32(1.0) - ty), tx * (Float32(1.0) - ty), (Float32(1.0) - tx) * ty, tx * ty]
    var idx = [(y0 * sw + x0) * 8, (y0 * sw + x1) * 8, (y1 * sw + x0) * 8, (y1 * sw + x1) * 8]
    var o = Array[Float32, 4](fill=0.0)
    for c in range(4):
        for t in range(4):
            o[c] += fr.hdr[idx[t] + c] * ws[t]
    return (o[0], o[1], o[2], o[3])


def _src_meta_bilinear(fr: SotaMlUpFrame, u_in: Float32, v_in: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
    """Hardware-equivalent normalized UV bilinear fetch of `tex_meta` (`vel_x, vel_y, depth, reactive`)."""
    var u = max(Float32(0.0), min(Float32(1.0), u_in))
    var v = max(Float32(0.0), min(Float32(1.0), v_in))
    var sw = fr.src_w
    var sh = fr.src_h
    var fx = max(Float32(0.0), min(u * Float32(sw) - Float32(0.5), max(Float32(0.0), Float32(sw - 1))))
    var fy = max(Float32(0.0), min(v * Float32(sh) - Float32(0.5), max(Float32(0.0), Float32(sh - 1))))
    var x0 = min(sw - 1, Int(floor(fx)))
    var y0 = min(sh - 1, Int(floor(fy)))
    var x1 = min(sw - 1, x0 + 1)
    var y1 = min(sh - 1, y0 + 1)
    var tx = max(Float32(0.0), min(Float32(1.0), fx - Float32(x0)))
    var ty = max(Float32(0.0), min(Float32(1.0), fy - Float32(y0)))
    var ws = [(Float32(1.0) - tx) * (Float32(1.0) - ty), tx * (Float32(1.0) - ty), (Float32(1.0) - tx) * ty, tx * ty]
    var o = Array[Float32, 4](fill=0.0)
    if len(fr.meta) >= sw * sh * 4:
        var idx = [(y0 * sw + x0) * 4, (y0 * sw + x1) * 4, (y1 * sw + x0) * 4, (y1 * sw + x1) * 4]
        for c in range(4):
            for t in range(4):
                o[c] += fr.meta[idx[t] + c] * ws[t]
    else:
        # Derive `vel_x, vel_y, depth, reactive=0` directly from `fr.hdr` (`b_hdr[4, 5, 3]`)
        var idx = [(y0 * sw + x0) * 8, (y0 * sw + x1) * 8, (y1 * sw + x0) * 8, (y1 * sw + x1) * 8]
        for t in range(4):
            o[0] += fr.hdr[idx[t] + 4] * ws[t]
            o[1] += fr.hdr[idx[t] + 5] * ws[t]
            o[2] += fr.hdr[idx[t] + 3] * ws[t]
    return (o[0], o[1], o[2], o[3])


def _dst_lock_bilinear(fr: SotaMlUpFrame, u_in: Float32, v_in: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
    """Hardware-equivalent normalized UV bilinear fetch of `tex_lock` (`conf, oct_nx, oct_ny, prev_z`)."""
    var u = max(Float32(0.0), min(Float32(1.0), u_in))
    var v = max(Float32(0.0), min(Float32(1.0), v_in))
    var dw = fr.dst_w
    var dh = fr.dst_h
    var fx = max(Float32(0.0), min(u * Float32(dw) - Float32(0.5), max(Float32(0.0), Float32(dw - 1))))
    var fy = max(Float32(0.0), min(v * Float32(dh) - Float32(0.5), max(Float32(0.0), Float32(dh - 1))))
    var x0 = min(dw - 1, Int(floor(fx)))
    var y0 = min(dh - 1, Int(floor(fy)))
    var x1 = min(dw - 1, x0 + 1)
    var y1 = min(dh - 1, y0 + 1)
    var tx = max(Float32(0.0), min(Float32(1.0), fx - Float32(x0)))
    var ty = max(Float32(0.0), min(Float32(1.0), fy - Float32(y0)))
    var ws = [(Float32(1.0) - tx) * (Float32(1.0) - ty), tx * (Float32(1.0) - ty), (Float32(1.0) - tx) * ty, tx * ty]
    var o = Array[Float32, 4](fill=0.0)
    if len(fr.lock) >= dw * dh * 4:
        var idx = [(y0 * dw + x0) * 4, (y0 * dw + x1) * 4, (y1 * dw + x0) * 4, (y1 * dw + x1) * 4]
        for c in range(4):
            for t in range(4):
                o[c] += fr.lock[idx[t] + c] * ws[t]
        return (o[0], o[1], o[2], o[3])
    # Fallback when `fr.lock` is omitted: derive `prev_z` from `fr.hist[3]` and match current normal
    var h_b = _hist_bilinear(fr, u * Float32(dw), v * Float32(dh))
    return (Float32(1.0), Float32(0.0), Float32(0.0), h_b[3])


def _hist_bilinear(fr: SotaMlUpFrame, px_x: Float32, px_y: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
    var f_dw = Float32(fr.dst_w)
    var f_dh = Float32(fr.dst_h)
    var fx = max(Float32(0.0), min(px_x - Float32(0.5), max(Float32(0.0), f_dw - Float32(1.0))))
    var fy = max(Float32(0.0), min(px_y - Float32(0.5), max(Float32(0.0), f_dh - Float32(1.0))))
    var hx0 = min(fr.dst_w - 1, Int(floor(fx)))
    var hy0 = min(fr.dst_h - 1, Int(floor(fy)))
    var hx1 = min(fr.dst_w - 1, hx0 + 1)
    var hy1 = min(fr.dst_h - 1, hy0 + 1)
    var htx = max(Float32(0.0), min(Float32(1.0), fx - Float32(hx0)))
    var hty = max(Float32(0.0), min(Float32(1.0), fy - Float32(hy0)))
    var ws = [(Float32(1.0) - htx) * (Float32(1.0) - hty), htx * (Float32(1.0) - hty), (Float32(1.0) - htx) * hty, htx * hty]
    var idx = [(hy0 * fr.dst_w + hx0) * 4, (hy0 * fr.dst_w + hx1) * 4, (hy1 * fr.dst_w + hx0) * 4, (hy1 * fr.dst_w + hx1) * 4]
    var o = Array[Float32, 4](fill=0.0)
    for c in range(4):
        for t in range(4):
            o[c] += fr.hist[idx[t] + c] * ws[t]
    return (o[0], o[1], o[2], o[3])


def _catmull_rom_hist(fr: SotaMlUpFrame, prev_u: Float32, prev_v: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
    var sx = prev_u * Float32(fr.dst_w)
    var sy = prev_v * Float32(fr.dst_h)
    var tc1_x = floor(sx - Float32(0.5)) + Float32(0.5)
    var tc1_y = floor(sy - Float32(0.5)) + Float32(0.5)
    var fx = sx - tc1_x
    var fy = sy - tc1_y
    var fx2 = fx * fx
    var fy2 = fy * fy
    var w0_x = fx * (fx * (Float32(1.0) - fx * Float32(0.5)) - Float32(0.5))
    var w1_x = fx2 * (fx * Float32(1.5) - Float32(2.5)) + Float32(1.0)
    var w2_x = fx * (fx * (fx * Float32(-1.5) + Float32(2.0)) + Float32(0.5))
    var w3_x = fx2 * (fx * Float32(0.5) - Float32(0.5))
    var w0_y = fy * (fy * (Float32(1.0) - fy * Float32(0.5)) - Float32(0.5))
    var w1_y = fy2 * (fy * Float32(1.5) - Float32(2.5)) + Float32(1.0)
    var w2_y = fy * (fy * (fy * Float32(-1.5) + Float32(2.0)) + Float32(0.5))
    var w3_y = fy2 * (fy * Float32(0.5) - Float32(0.5))
    var w12_x = w1_x + w2_x
    var w12_y = w1_y + w2_y
    var tc12_x = tc1_x + w2_x / max(Float32(1e-4), w12_x)
    var tc12_y = tc1_y + w2_y / max(Float32(1e-4), w12_y)
    var t_n = _hist_bilinear(fr, tc12_x, tc1_y - Float32(1.0))
    var t_w = _hist_bilinear(fr, tc1_x - Float32(1.0), tc12_y)
    var t_c = _hist_bilinear(fr, tc12_x, tc12_y)
    var t_e = _hist_bilinear(fr, tc1_x + Float32(2.0), tc12_y)
    var t_s = _hist_bilinear(fr, tc12_x, tc1_y + Float32(2.0))
    var wn = w12_x * w0_y
    var ww = w0_x * w12_y
    var wc = w12_x * w12_y
    var we = w3_x * w12_y
    var wsv = w12_x * w3_y
    var inv_tw = Float32(1.0) / max(Float32(1e-4), wn + ww + wc + we + wsv)
    var r = max(Float32(0.0), (t_n[0] * wn + t_w[0] * ww + t_c[0] * wc + t_e[0] * we + t_s[0] * wsv) * inv_tw)
    var g = max(Float32(0.0), (t_n[1] * wn + t_w[1] * ww + t_c[1] * wc + t_e[1] * we + t_s[1] * wsv) * inv_tw)
    var b = max(Float32(0.0), (t_n[2] * wn + t_w[2] * ww + t_c[2] * wc + t_e[2] * we + t_s[2] * wsv) * inv_tw)
    return (r, g, b, t_c[3])


def sota_ml_upscale_cpu_pixel(w: SotaMlUpWeights, fr: SotaMlUpFrame, dx: Int, dy: Int) -> Tuple[Float32, Float32, Float32]:
    """Exact CPU twin of `sota_ml_upscale_shader` (`BIND_TSR4_*` 5-tap Blackman-Harris-like current kernel,
    3x3 Karis YCoCg moments, `tex_meta`/`tex_lock` normal+depth lock, baked MLP `(gamma, w_cur)`,
    Karis-tonemapped temporal blend, and 5-tap RCAS sharpening)."""
    var sw = max(1, fr.src_w)
    var sh = max(1, fr.src_h)
    var f_sw = Float32(sw)
    var f_sh = Float32(sh)
    var f_dw = Float32(max(1, fr.dst_w))
    var f_dh = Float32(max(1, fr.dst_h))
    var inv_rw = Float32(1.0) / f_sw
    var inv_rh = Float32(1.0) / f_sh
    var u = (Float32(dx) + Float32(0.5)) / f_dw
    var v = (Float32(dy) + Float32(0.5)) / f_dh

    var fx_raw = u * f_sw + fr.jx - Float32(0.5)
    var fy_raw = v * f_sh - fr.jy - Float32(0.5)
    var near_x = floor(fx_raw + Float32(0.5))
    var near_y = floor(fy_raw + Float32(0.5))
    var sdx = fx_raw - near_x
    var sdy = fy_raw - near_y
    var sub_d2 = min(Float32(1.0), sdx * sdx + sdy * sdy)

    var u_cur = max(Float32(0.0), min(Float32(1.0), fr.jx * inv_rw + u))
    var v_cur = max(Float32(0.0), min(Float32(1.0), -fr.jy * inv_rh + v))

    # 3x3 hardware-bilinear neighborhood around unjittered current pixel (exact match to `sota_ml_upscale_shader`)
    var c_mid = _src_hdr_bilinear(fr, u_cur, v_cur)
    var c_l = _src_hdr_bilinear(fr, u_cur - inv_rw, v_cur)
    var c_r = _src_hdr_bilinear(fr, u_cur + inv_rw, v_cur)
    var c_t = _src_hdr_bilinear(fr, u_cur, v_cur - inv_rh)
    var c_b = _src_hdr_bilinear(fr, u_cur, v_cur + inv_rh)
    var c_tl = _src_hdr_bilinear(fr, u_cur - inv_rw, v_cur - inv_rh)
    var c_tr = _src_hdr_bilinear(fr, u_cur + inv_rw, v_cur - inv_rh)
    var c_bl = _src_hdr_bilinear(fr, u_cur - inv_rw, v_cur + inv_rh)
    var c_br = _src_hdr_bilinear(fr, u_cur + inv_rw, v_cur + inv_rh)

    var cur_r = c_mid[0] * Float32(0.52) + (c_l[0] + c_r[0] + c_t[0] + c_b[0]) * Float32(0.12)
    var cur_g = c_mid[1] * Float32(0.52) + (c_l[1] + c_r[1] + c_t[1] + c_b[1]) * Float32(0.12)
    var cur_b = c_mid[2] * Float32(0.52) + (c_l[2] + c_r[2] + c_t[2] + c_b[2]) * Float32(0.12)

    # Karis-weighted 3x3 YCoCg moments
    var taps = [c_mid, c_l, c_r, c_t, c_b, c_tl, c_tr, c_bl, c_br]
    var sum_wk = Float32(0.0)
    var m1 = Array[Float32, 3](fill=0.0)
    var m2 = Array[Float32, 3](fill=0.0)
    for ti in range(9):
        var t_r = taps[ti][0]; var t_g = taps[ti][1]; var t_b = taps[ti][2]
        var ty_c = t_r * Float32(0.25) + t_g * Float32(0.5) + t_b * Float32(0.25)
        var tco_c = (t_r - t_b) * Float32(0.5)
        var tcg_c = t_g * Float32(0.5) - (t_r + t_b) * Float32(0.25)
        var wk = Float32(1.0) / (max(Float32(0.0), ty_c) * Float32(0.25) + Float32(1.0))
        sum_wk += wk
        m1[0] += ty_c * wk; m2[0] += ty_c * ty_c * wk
        m1[1] += tco_c * wk; m2[1] += tco_c * tco_c * wk
        m1[2] += tcg_c * wk; m2[2] += tcg_c * tcg_c * wk
    var inv_swk = Float32(1.0) / max(Float32(1e-5), sum_wk)
    var mu_y = m1[0] * inv_swk; var mu_co = m1[1] * inv_swk; var mu_cg = m1[2] * inv_swk
    var sig_y = sqrt(max(Float32(1e-7), m2[0] * inv_swk - mu_y * mu_y))
    var sig_co = sqrt(max(Float32(1e-7), m2[1] * inv_swk - mu_co * mu_co))
    var sig_cg = sqrt(max(Float32(1e-7), m2[2] * inv_swk - mu_cg * mu_cg))

    # Shared 3x3 closest-depth velocity dilation matching `emit_tsr_dilate_velocity_3x3_spv` (#007)
    var meta0 = _src_meta_bilinear(fr, u_cur, v_cur)
    var vel_u = meta0[0]
    var vel_v = meta0[1]
    var cur_z = meta0[2]
    var reactive = max(Float32(0.0), min(Float32(1.0), meta0[3]))
    for dy_i in range(-1, 2):
        for dx_i in range(-1, 2):
            if dx_i == 0 and dy_i == 0:
                continue
            var su = max(Float32(0.0), min(Float32(1.0), u_cur + Float32(dx_i) * inv_rw))
            var sv = max(Float32(0.0), min(Float32(1.0), v_cur + Float32(dy_i) * inv_rh))
            var mt = _src_meta_bilinear(fr, su, sv)
            if mt[2] < cur_z:
                vel_u = mt[0]
                vel_v = mt[1]
                cur_z = mt[2]
            reactive = max(reactive, max(Float32(0.0), min(Float32(1.0), mt[3])))

    var hist_u = u - vel_u
    var hist_v = v - vel_v
    var in_hist = hist_u >= Float32(0.0) and hist_u < Float32(1.0) and hist_v >= Float32(0.0) and hist_v < Float32(1.0)
    var h = _catmull_rom_hist(fr, hist_u, hist_v)

    var prev_lock = _dst_lock_bilinear(fr, hist_u, hist_v)
    var prev_nx = prev_lock[1]
    var prev_ny = prev_lock[2]
    var prev_z = prev_lock[3]
    var rel_dz = abs(cur_z - prev_z) / max(Float32(0.1), cur_z)
    var z_ok = rel_dz < Float32(0.10)

    var sx_n = min(sw - 1, max(0, Int(u_cur * f_sw)))
    var sy_n = min(sh - 1, max(0, Int(v_cur * f_sh)))
    var src_hb = (sy_n * sw + sx_n) * 8
    var cur_nx = fr.hdr[src_hb + 6]
    var cur_ny = fr.hdr[src_hb + 7]
    var n_err = abs(cur_nx - prev_nx) + abs(cur_ny - prev_ny)
    var n_ok = (Float32(1.0) - n_err * Float32(0.5)) >= max(Float32(0.0), min(Float32(1.0), fr.norm_thresh))
    if len(fr.lock) < fr.dst_w * fr.dst_h * 4:
        n_ok = True
    var valid_h = fr.hist_on and in_hist and z_ok and n_ok and reactive < Float32(0.55)

    var hy_raw = h[0] * Float32(0.25) + h[1] * Float32(0.5) + h[2] * Float32(0.25)
    var hco_raw = (h[0] - h[2]) * Float32(0.5)
    var hcg_raw = h[1] * Float32(0.5) - (h[0] + h[2]) * Float32(0.25)
    var d_y = hy_raw - mu_y
    var d_co = hco_raw - mu_co
    var d_cg = hcg_raw - mu_cg
    var r_unit = max(
        abs(d_y) / max(Float32(1e-4), sig_y),
        max(abs(d_co) / max(Float32(1e-4), sig_co), abs(d_cg) / max(Float32(1e-4), sig_cg)),
    )
    var vpx_x = vel_u * f_dw
    var vpx_y = vel_v * f_dh
    var vel_px = sqrt(vpx_x * vpx_x + vpx_y * vpx_y)
    var f = Array[Float32, 6](fill=0.0)
    f[0] = sub_d2
    f[1] = min(vel_px * Float32(0.25), Float32(4.0))
    f[2] = min(rel_dz * Float32(10.0), Float32(4.0))
    f[3] = min(max(r_unit - Float32(1.0), Float32(0.0)), Float32(8.0)) * Float32(0.25)
    f[4] = min(sig_y / (max(Float32(0.0), mu_y) + Float32(0.02)), Float32(4.0)) * Float32(0.5)
    f[5] = f_sw / f_dw
    var gw = sota_ml_up_mlp_cpu(w, f)
    var gamma = gw[0]
    var w_cur = gw[1]

    var clip_s = Float32(1.0) / max(Float32(1.0), r_unit / gamma)
    var hy_c = d_y * clip_s + mu_y
    var hco = d_co * clip_s + mu_co
    var hcg = d_cg * clip_s + mu_cg
    var tmp_yc = hy_c - hcg
    var chr = max(Float32(0.0), tmp_yc + hco)
    var chg = max(Float32(0.0), hy_c + hcg)
    var chb = max(Float32(0.0), tmp_yc - hco)

    var base_alpha = max(Float32(0.03), min(Float32(1.0), fr.base_alpha))
    var react_atten = max(Float32(0.0), min(Float32(1.0), Float32(1.0) - reactive * Float32(1.85)))
    var hw_ml = (Float32(1.0) - max(w_cur, base_alpha)) * react_atten
    var blend_a = max(Float32(0.02), min(Float32(1.0), Float32(1.0) - hw_ml)) if valid_h else Float32(1.0)

    # Karis-tonemapped temporal blend
    var cur_l = cur_r * Float32(0.2126) + cur_g * Float32(0.7152) + cur_b * Float32(0.0722)
    var hist_l = chr * Float32(0.2126) + chg * Float32(0.7152) + chb * Float32(0.0722)
    var kc = Float32(1.0) / (Float32(1.0) + max(Float32(0.0), cur_l))
    var kh = Float32(1.0) / (Float32(1.0) + max(Float32(0.0), hist_l))
    var om_a = Float32(1.0) - blend_a
    var tr_k = cur_r * kc * blend_a + chr * kh * om_a
    var tg_k = cur_g * kc * blend_a + chg * kh * om_a
    var tb_k = cur_b * kc * blend_a + chb * kh * om_a
    var out_lk = tr_k * Float32(0.2126) + tg_k * Float32(0.7152) + tb_k * Float32(0.0722)
    var inv_k = Float32(1.0) / max(Float32(0.01), Float32(1.0) - out_lk)
    var fin_r = tr_k * inv_k
    var fin_g = tg_k * inv_k
    var fin_b = tb_k * inv_k

    # RCAS sharpening clamped to 5-tap neighborhood
    var rcas_sharp = max(Float32(0.0), min(Float32(1.0), fr.sharp))
    if rcas_sharp > Float32(0.001):
        var r_mn = min(fin_r, min(min(c_l[0], c_r[0]), min(c_t[0], c_b[0])))
        var r_mx = max(fin_r, max(max(c_l[0], c_r[0]), max(c_t[0], c_b[0])))
        var g_mn = min(fin_g, min(min(c_l[1], c_r[1]), min(c_t[1], c_b[1])))
        var g_mx = max(fin_g, max(max(c_l[1], c_r[1]), max(c_t[1], c_b[1])))
        var b_mn = min(fin_b, min(min(c_l[2], c_r[2]), min(c_t[2], c_b[2])))
        var b_mx = max(fin_b, max(max(c_l[2], c_r[2]), max(c_t[2], c_b[2])))
        var l_mn = r_mn * Float32(0.25) + g_mn * Float32(0.5) + b_mn * Float32(0.25)
        var l_mx = r_mx * Float32(0.25) + g_mx * Float32(0.5) + b_mx * Float32(0.25)
        var peak_w = max(Float32(0.0), min(Float32(0.25), l_mn / max(Float32(1e-4), l_mx * Float32(4.0)))) * rcas_sharp
        var w_neg = -peak_w
        var inv_w_rcas = Float32(1.0) / max(Float32(0.1), w_neg * Float32(4.0) + Float32(1.0))
        fin_r = max(r_mn, min(r_mx, ((c_l[0] + c_r[0] + c_t[0] + c_b[0]) * w_neg + fin_r) * inv_w_rcas))
        fin_g = max(g_mn, min(g_mx, ((c_l[1] + c_r[1] + c_t[1] + c_b[1]) * w_neg + fin_g) * inv_w_rcas))
        fin_b = max(b_mn, min(b_mx, ((c_l[2] + c_r[2] + c_t[2] + c_b[2]) * w_neg + fin_b) * inv_w_rcas))
    return (fin_r, fin_g, fin_b)


# ============================================================================
# Runtime (owned by `FlintAaaVulkanRenderer.sota_ml_up`, driven from the `sota:ml` hook at the TSR resolve)
# ============================================================================


struct SotaMlUpscaler(Movable):
    """Renderer settings of the learned upscaler (`FlintAaaVulkanRenderer.sota_ml_up`).

    - `enabled` (default False, opt-in: the app sets it, or `FLINT_SOTA_ML_UPSCALE=1` at start): replace
      the TSR v3 resolve when weights load; otherwise TSR v3 runs unchanged. Weights on disk alone
      never change the image.
    - `only_upscaling` (default True): use it only when `render < output` (it is trained for 2x).
    - `weights_path`: `.flmlw` file (`FLMLUP01`; default from `sota_ml_up_default_weights_path()`).
    - `capture` (default False): copy the render-resolution HDR_OUT the resolve reads into `cap_buf`
      (8 words per pixel, CPU-readable after the frame) for training data and the parity test. It runs
      for the TSR v3 resolve too, so data does not depend on the upscaler.
    """
    var enabled: Bool
    var only_upscaling: Bool
    var weights_path: String
    var weights: SotaMlUpWeights
    var weights_tried: Bool
    var weights_version: Int
    var built_version: Int
    var pipe: Int
    var ran_last_frame: Bool
    var status: String
    var capture: Bool
    var cap_buf: GpuBuffer
    var post_cap_buf: GpuBuffer

    def __init__(out self):
        self.enabled = env_now("FLINT_SOTA_ML_UPSCALE") == "1"
        self.only_upscaling = True
        self.weights_path = sota_ml_up_default_weights_path()
        self.weights = SotaMlUpWeights()
        self.weights_tried = False
        self.weights_version = 0
        self.built_version = -1
        self.pipe = 0
        self.ran_last_frame = False
        self.status = String("idle")
        self.capture = False
        self.cap_buf = GpuBuffer()
        self.post_cap_buf = GpuBuffer()

    def record_capture(mut self, mut vk: VulkanGpu, slot: Int, hdr_out: GpuBuffer, max_pix: Int, w: Int, h: Int):
        """Copy the resolve's render-resolution input (when `capture`); before the TSR / learned resolve."""
        if not self.capture:
            return
        if self.cap_buf.size < max_pix * 8 * 4:
            vk.destroy_buffer(self.cap_buf)
            self.cap_buf = vk.create_buffer(max_pix * 8 * 4, local=False, cpu_reads=True)
        vk.memory_barrier2(slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ))
        vk.copy_buffer(slot, hdr_out, 0, self.cap_buf, 0, w * h * 8 * 4)
        vk.memory_barrier2(slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ), PIPELINE_TRANSFER | PIPELINE_COMPUTE, Int(ACCESS_TRANSFER_WRITE | ACCESS_SHADER_WRITE))

    def record_post_capture(mut self, mut vk: VulkanGpu, slot: Int, hdr_out: GpuBuffer, max_pix: Int, out_w: Int, out_h: Int):
        """Copy the resolve's output-resolution post-resolve HDR (when `capture`); right after TSR / learned resolve."""
        if not self.capture:
            return
        var need_bytes = max(max_pix, out_w * out_h) * 8 * 4
        if self.post_cap_buf.size < need_bytes:
            vk.destroy_buffer(self.post_cap_buf)
            self.post_cap_buf = vk.create_buffer(need_bytes, local=False, cpu_reads=True)
        vk.memory_barrier2(slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ))
        vk.copy_buffer(slot, hdr_out, 0, self.post_cap_buf, 0, out_w * out_h * 8 * 4)
        vk.memory_barrier2(slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ), PIPELINE_TRANSFER | PIPELINE_COMPUTE, Int(ACCESS_TRANSFER_WRITE | ACCESS_SHADER_WRITE))

    def set_weights(mut self, var w: SotaMlUpWeights):
        self.weights = w^
        self.weights_tried = True
        self.weights_version += 1

    def has_weights(self) -> Bool:
        return self.weights.valid()

    def ready(mut self, mut vk: VulkanGpu, pipe_layout: Int, upscaling: Bool) -> Bool:
        """True when this frame's resolve should be the learned one (pipeline built)."""
        self.ran_last_frame = False
        if not self.enabled or (self.only_upscaling and not upscaling):
            return False
        if not self.weights_tried:
            self.weights_tried = True
            var w = sota_ml_up_load_weights(self.weights_path)
            if w.valid():
                self.weights = w^
                self.weights_version += 1
                self.status = String("weights ") + self.weights_path
            else:
                self.status = String("no weights at ") + self.weights_path + " (TSR v3 fallback)"
        if not self.weights.valid():
            return False
        if self.built_version != self.weights_version:
            if self.pipe != 0:
                vk.destroy_pipeline(self.pipe)
            self.pipe = vk.create_aaa_compute_pipeline(pipe_layout, sota_ml_upscale_shader(self.weights))
            self.built_version = self.weights_version
            if self.pipe == 0:
                self.status = String("pipeline creation failed (TSR v3 fallback)")
                self.enabled = False
                return False
        self.ran_last_frame = True
        return True

    def destroy(mut self, mut vk: VulkanGpu):
        vk.destroy_buffer(self.cap_buf)
        self.cap_buf = GpuBuffer()
        vk.destroy_buffer(self.post_cap_buf)
        self.post_cap_buf = GpuBuffer()
        if self.pipe != 0:
            vk.destroy_pipeline(self.pipe)
            self.pipe = 0
