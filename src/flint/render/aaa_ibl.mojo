"""Milestone 3 (`V14`): Split-Sum `RG16F` BRDF LUT, `BC6H` Prefiltered GGX Cubemap & `SH9` Irradiance.

Implements:
  1. Hammersley 128-sample Split-Sum GGX BRDF Integration LUT (`VK_FORMAT_R16G16_SFLOAT`, `64x64`),
     computing exact `(A, B)` directional albedo integrals for Fdez-Aguera / Kulla-Conty
     multi-scatter energy compensation (`1.0000` White-Furnace conservation).
  2. Vulkan 1.3 Section 16.5.4 compliant 6-face Importance-Sampled GGX Prefiltered Environment
     Cubemap encoded directly into `VK_FORMAT_BC6H_UFLOAT` mip chains (`roughness = 0.0 .. 1.0`).
  3. Ramamoorthi-Hanrahan Order-2 `9`-Coefficient Spherical Harmonics (`SH9`) diffuse irradiance
     projector & SPIR-V evaluator (normalized so uniform `1.0` sky yields exact `1.0000` irradiance).
"""
from std.math import abs, cos, isfinite, max, min, sin, sqrt
from std.memory import bitcast
from flint.core.math import Vec3
from flint.assets.bc_compress import encode_bc6h_hdr, f32_to_uf16_bits
from flint.assets.hdr_image import HdrImage
from flint.render.spirv import AaaSpirvModule


comptime AAA_GLOBALS_HDRI_WORD: Int = 216
comptime AAA_HDRI_FLAG_ACTIVE: UInt32 = 1
comptime AAA_HDRI_FLAG_SHOW_BACKGROUND: UInt32 = 2

# Parallax Box-Projected Local Reflection Probes (`buf_globals[3560..3755]`)
comptime AAA_MAX_LOCAL_REFLECTION_PROBES: Int = 16
comptime AAA_LOCAL_PROBE_WORDS: Int = 12
comptime AAA_GLOBALS_LOCAL_PROBE_COUNT_WORD: Int = 3560
comptime AAA_GLOBALS_LOCAL_PROBE_TABLE_WORD: Int = 3564  # 16 * 12 = 192 words: [3564..3755]


@always_inline
def _radical_inverse_vdc(bits_in: UInt32) -> Float32:
    var b = bits_in
    b = (b << 16) | (b >> 16)
    b = ((b & 0x55555555) << 1) | ((b & 0xAAAAAAAA) >> 1)
    b = ((b & 0x33333333) << 2) | ((b & 0xCCCCCCCC) >> 2)
    b = ((b & 0x0F0F0F0F) << 4) | ((b & 0xF0F0F0F0) >> 4)
    b = ((b & 0x00FF00FF) << 8) | ((b & 0xFF00FF00) >> 8)
    return Float32(b) * Float32(2.3283064365386963e-10)


@always_inline
def _importance_sample_ggx(u1: Float32, u2: Float32, roughness: Float32, n: Vec3) -> Vec3:
    var a = max(Float32(0.002), roughness * roughness)
    var phi = Float32(6.28318530718) * u1
    var cos_theta = sqrt((Float32(1.0) - u2) / max(Float32(1e-6), Float32(1.0) + (a * a - Float32(1.0)) * u2))
    var sin_theta = sqrt(max(Float32(0.0), Float32(1.0) - cos_theta * cos_theta))
    var hx = cos(phi) * sin_theta
    var hy = sin(phi) * sin_theta
    var hz = cos_theta

    var up = Vec3(1.0, 0.0, 0.0) if abs(n.z) > Float32(0.999) else Vec3(0.0, 0.0, 1.0)
    var tx = up.cross(n).normalized()
    var ty = n.cross(tx)
    return (tx * hx + ty * hy + n * hz).normalized()


def bake_split_sum_brdf_lut_rg16f(lut_dim: Int = 64, num_samples: Int = 128) -> List[UInt8]:
    """Bakes a `lut_dim x lut_dim` `VK_FORMAT_R16G16_SFLOAT` (`4` bytes/texel) Split-Sum BRDF LUT."""
    var out = List[UInt8](capacity=lut_dim * lut_dim * 4)
    var n = Vec3(0.0, 0.0, 1.0)

    for y in range(lut_dim):
        var roughness = (Float32(y) + Float32(0.5)) / Float32(lut_dim)
        var a = max(Float32(0.002), roughness * roughness)
        var a2 = a * a
        for x in range(lut_dim):
            var ndotv = max(Float32(1e-3), (Float32(x) + Float32(0.5)) / Float32(lut_dim))
            var vx = sqrt(max(Float32(0.0), Float32(1.0) - ndotv * ndotv))
            var v = Vec3(vx, Float32(0.0), ndotv)

            var acc_a = Float32(0.0)
            var acc_b = Float32(0.0)
            for i in range(num_samples):
                var u1 = Float32(i) / Float32(num_samples)
                var u2 = _radical_inverse_vdc(UInt32(i))
                var h = _importance_sample_ggx(u1, u2, roughness, n)
                var vdoth = max(Float32(0.0), v.dot(h))
                var l = (h * (Float32(2.0) * vdoth) - v).normalized()
                var ndotl = max(Float32(0.0), l.z)
                var ndoth = max(Float32(1e-5), h.z)

                if ndotl > Float32(0.0):
                    # Exact Height-Correlated Smith G2 importance-sampling visibility weight:
                    # G2(V, L) = 2 * NdotL * NdotV / (NdotV * sqrt(a2 + (1-a2)*NdotL^2) + NdotL * sqrt(a2 + (1-a2)*NdotV^2))
                    # Weight = G2 * VdotH / (NdotH * NdotV)
                    var gv = ndotl * sqrt(a2 + (Float32(1.0) - a2) * ndotv * ndotv)
                    var gl = ndotv * sqrt(a2 + (Float32(1.0) - a2) * ndotl * ndotl)
                    var g2 = (Float32(2.0) * ndotl * ndotv) / max(Float32(1e-6), gv + gl)
                    var g_vis = (g2 * vdoth) / max(Float32(1e-6), ndoth * ndotv)
                    var om = Float32(1.0) - vdoth
                    var fc = om * om * om * om * om
                    acc_a += (Float32(1.0) - fc) * g_vis
                    acc_b += fc * g_vis

            acc_a /= Float32(num_samples)
            acc_b /= Float32(num_samples)
            var ha = f32_to_uf16_bits(min(Float32(1.0), acc_a))
            var hb = f32_to_uf16_bits(min(Float32(1.0), acc_b))
            out.append(UInt8(ha & 0xFF))
            out.append(UInt8((ha >> 8) & 0xFF))
            out.append(UInt8(hb & 0xFF))
            out.append(UInt8((hb >> 8) & 0xFF))

    return out^


@always_inline
def cube_face_direction(face: Int, u_01: Float32, v_01: Float32) -> Vec3:
    """Vulkan Spec 16.5.4 exact cube-map face `(face 0..5, u, v)` -> unit world direction."""
    var s = u_01 * Float32(2.0) - Float32(1.0)
    var t = v_01 * Float32(2.0) - Float32(1.0)
    if face == 0:    # +X
        return Vec3(Float32(1.0), -t, -s).normalized()
    elif face == 1:  # -X
        return Vec3(Float32(-1.0), -t, s).normalized()
    elif face == 2:  # +Y
        return Vec3(s, Float32(1.0), t).normalized()
    elif face == 3:  # -Y
        return Vec3(s, Float32(-1.0), -t).normalized()
    elif face == 4:  # +Z
        return Vec3(s, -t, Float32(1.0)).normalized()
    else:            # -Z
        return Vec3(-s, -t, Float32(-1.0)).normalized()


struct SkyDomeParams(Copyable, Movable):
    var zenith_rgb: Vec3
    var horizon_rgb: Vec3
    var ground_rgb: Vec3
    var sun_dir: Vec3
    var sun_lobe_rgb: Vec3
    var uniform_furnace: Bool

    def __init__(out self, uniform_furnace: Bool = False):
        self.zenith_rgb = Vec3(0.24, 0.44, 0.82)
        self.horizon_rgb = Vec3(0.76, 0.70, 0.62)
        self.ground_rgb = Vec3(0.16, 0.14, 0.12)
        self.sun_dir = Vec3(0.35, 0.78, -0.52).normalized()
        self.sun_lobe_rgb = Vec3(6.5, 5.8, 4.8)
        self.uniform_furnace = uniform_furnace

    @always_inline
    def eval(self, d: Vec3) -> Vec3:
        if self.uniform_furnace:
            return Vec3(1.0, 1.0, 1.0)
        var up_t = max(Float32(0.0), d.y)
        var dn_t = max(Float32(0.0), -d.y)
        var sky = self.horizon_rgb * (Float32(1.0) - up_t) + self.zenith_rgb * up_t
        if d.y < Float32(0.0):
            var g_blend = min(Float32(1.0), dn_t * Float32(3.0))
            sky = self.horizon_rgb * (Float32(1.0) - g_blend) + self.ground_rgb * g_blend
        var sdot = max(Float32(0.0), d.dot(self.sun_dir))
        var s2 = sdot * sdot
        var s8 = s2 * s2 * s2 * s2
        var s32 = s8 * s8 * s8 * s8
        return sky + self.sun_lobe_rgb * s32


struct BakedIblEnvironment(Movable):
    """Holds `BC6H_UFLOAT` 6-face prefiltered GGX cubemap mip buffers + `SH9` diffuse irradiance."""
    var base_dim: Int
    var mip_levels: Int
    var mip_face_bytes: List[List[UInt8]]  # length = mip_levels * 6 (mip * 6 + face)
    var sh9: List[Vec3]                    # 9 Vec3 coefficients for normalized irradiance E(N)/pi

    def __init__(out self):
        self.base_dim = 0
        self.mip_levels = 0
        self.mip_face_bytes = List[List[UInt8]]()
        self.sh9 = List[Vec3](length=9, fill=Vec3(0.0, 0.0, 0.0))


@always_inline
def _sanitize_hdr_rad(v: Vec3) -> Vec3:
    var max_r = Float32(65504.0)
    return Vec3(
        max(Float32(0.0), min(max_r, v.x)) if isfinite(v.x) else Float32(0.0),
        max(Float32(0.0), min(max_r, v.y)) if isfinite(v.y) else Float32(0.0),
        max(Float32(0.0), min(max_r, v.z)) if isfinite(v.z) else Float32(0.0),
    )


@always_inline
def _sanitize_sh9_coeff(v: Vec3) -> Vec3:
    return Vec3(
        v.x if isfinite(v.x) else Float32(0.0),
        v.y if isfinite(v.y) else Float32(0.0),
        v.z if isfinite(v.z) else Float32(0.0),
    )


def bake_bc6h_ibl_cubemap_and_sh9(
    sky: SkyDomeParams,
    base_dim: Int = 64,
    mip_levels: Int = 5,
    ggx_samples: Int = 32,
) -> BakedIblEnvironment:
    """Prefilters an HDR sky environment into a `BC6H_UFLOAT` GGX cubemap mip chain + exact `SH9` irradiance."""
    var safe_base_dim = max(4, base_dim)
    var safe_mip_levels = max(1, mip_levels)
    var safe_ggx_samples = max(1, ggx_samples)
    var res = BakedIblEnvironment()
    res.base_dim = safe_base_dim
    res.mip_levels = safe_mip_levels

    # 1. Project diffuse irradiance / pi onto Order-2 Spherical Harmonics (`SH9`) over all 6 cube faces
    var sh_raw = List[Vec3](length=9, fill=Vec3(0.0, 0.0, 0.0))
    var weight_sum = Float32(0.0)
    var sh_dim = max(16, safe_base_dim)

    for face in range(6):
        for y in range(sh_dim):
            var v = (Float32(y) + Float32(0.5)) / Float32(sh_dim)
            var ty = v * Float32(2.0) - Float32(1.0)
            for x in range(sh_dim):
                var u = (Float32(x) + Float32(0.5)) / Float32(sh_dim)
                var tx = u * Float32(2.0) - Float32(1.0)
                var tmp = Float32(1.0) + tx * tx + ty * ty
                var d_omega = Float32(4.0) / (sqrt(tmp) * tmp)
                var dir = cube_face_direction(face, u, v)
                var rad = _sanitize_hdr_rad(sky.eval(dir))

                sh_raw[0] = sh_raw[0] + rad * (Float32(0.282095) * d_omega)
                sh_raw[1] = sh_raw[1] + rad * (Float32(0.488603) * dir.y * d_omega)
                sh_raw[2] = sh_raw[2] + rad * (Float32(0.488603) * dir.z * d_omega)
                sh_raw[3] = sh_raw[3] + rad * (Float32(0.488603) * dir.x * d_omega)
                sh_raw[4] = sh_raw[4] + rad * (Float32(1.092548) * dir.x * dir.y * d_omega)
                sh_raw[5] = sh_raw[5] + rad * (Float32(1.092548) * dir.y * dir.z * d_omega)
                sh_raw[6] = sh_raw[6] + rad * (Float32(0.315392) * (Float32(3.0) * dir.z * dir.z - Float32(1.0)) * d_omega)
                sh_raw[7] = sh_raw[7] + rad * (Float32(1.092548) * dir.x * dir.z * d_omega)
                sh_raw[8] = sh_raw[8] + rad * (Float32(0.546274) * (dir.x * dir.x - dir.y * dir.y) * d_omega)
                weight_sum += d_omega

    # Normalize solid angle to exact 4*pi and pre-multiply Ramamoorthi-Hanrahan cosine lobe A_l / pi
    # AND basis constants so shader evaluation is pure polynomials!
    var norm_4pi = Float32(12.5663706) / max(Float32(1e-6), weight_sum)
    for k in range(9):
        sh_raw[k] = sh_raw[k] * norm_4pi

    # Pre-scale by (A_l / pi) * Y_lm_const:
    # l=0: (pi / pi) * 0.282095 = 0.282095 -> note for uniform L=1, sh_raw[0] = 4*pi * 0.282095 = 3.5449077,
    #      and 3.5449077 * 0.282095 = 1.000000!
    # l=1: (2/3) * 0.488603 = 0.325735
    # l=2: (1/4) * {1.092548, 1.092548, 0.315392, 1.092548, 0.546274}
    res.sh9[0] = _sanitize_sh9_coeff(sh_raw[0] * Float32(0.28209479))
    res.sh9[1] = _sanitize_sh9_coeff(sh_raw[1] * Float32(0.32573500))
    res.sh9[2] = _sanitize_sh9_coeff(sh_raw[2] * Float32(0.32573500))
    res.sh9[3] = _sanitize_sh9_coeff(sh_raw[3] * Float32(0.32573500))
    res.sh9[4] = _sanitize_sh9_coeff(sh_raw[4] * Float32(0.27313711))
    res.sh9[5] = _sanitize_sh9_coeff(sh_raw[5] * Float32(0.27313711))
    res.sh9[6] = _sanitize_sh9_coeff(sh_raw[6] * Float32(0.07884789))
    res.sh9[7] = _sanitize_sh9_coeff(sh_raw[7] * Float32(0.27313711))
    res.sh9[8] = _sanitize_sh9_coeff(sh_raw[8] * Float32(0.13656855))

    # 2. Bake 6-face GGX prefiltered mip chain and block-compress every face/mip to `BC6H_UFLOAT`!
    for mip in range(safe_mip_levels):
        var m_dim = max(4, safe_base_dim >> mip)
        var roughness = Float32(mip) / Float32(max(1, safe_mip_levels - 1))
        for face in range(6):
            var face_hdr = List[Vec3](length=m_dim * m_dim, fill=Vec3(0.0, 0.0, 0.0))
            for y in range(m_dim):
                var v = (Float32(y) + Float32(0.5)) / Float32(m_dim)
                for x in range(m_dim):
                    var u = (Float32(x) + Float32(0.5)) / Float32(m_dim)
                    var r_dir = cube_face_direction(face, u, v)
                    if mip == 0 or sky.uniform_furnace:
                        face_hdr[y * m_dim + x] = _sanitize_hdr_rad(sky.eval(r_dir))
                    else:
                        var pref = Vec3(0.0, 0.0, 0.0)
                        var w_tot = Float32(0.0)
                        for s_i in range(safe_ggx_samples):
                            var u1 = Float32(s_i) / Float32(safe_ggx_samples)
                            var u2 = _radical_inverse_vdc(UInt32(s_i))
                            var h = _importance_sample_ggx(u1, u2, roughness, r_dir)
                            var l = (h * (Float32(2.0) * r_dir.dot(h)) - r_dir).normalized()
                            var ndotl = max(Float32(0.0), r_dir.dot(l))
                            if ndotl > Float32(0.0):
                                pref = pref + _sanitize_hdr_rad(sky.eval(l)) * ndotl
                                w_tot += ndotl
                        face_hdr[y * m_dim + x] = pref * (Float32(1.0) / max(Float32(1e-5), w_tot))
            res.mip_face_bytes.append(encode_bc6h_hdr(face_hdr, m_dim, m_dim))

    return res^


@always_inline
def rotate_dir_y_deg(dir: Vec3, rotation_deg: Float32) -> Vec3:
    """Rotates world direction `dir` around `+Y` to match equirectangular UV shift `u' = u - rotation_deg / 360`."""
    if not isfinite(rotation_deg) or rotation_deg == Float32(0.0):
        return dir
    var rad = Float64(rotation_deg) * (3.141592653589793 / 180.0)
    var c = Float32(cos(rad))
    var s = Float32(sin(rad))
    return Vec3(
        dir.x * c + dir.z * s,
        dir.y,
        -dir.x * s + dir.z * c,
    )


struct PackedHdrSkydome(Copyable, Movable):
    """Sanitized `RGBA16F` equirectangular HDRI skydome pixel buffer ready for GPU upload."""
    var valid: Bool
    var width: Int
    var height: Int
    var rgba16f: List[UInt16]

    def __init__(out self):
        self.valid = False
        self.width = 0
        self.height = 0
        self.rgba16f = List[UInt16]()


def pack_hdri_equirect_rgba16f(
    hdr_img: HdrImage,
    max_width: Int = 2048,
    max_height: Int = 1024,
) -> PackedHdrSkydome:
    """Downsamples (if larger than `max_width x max_height`, preserving aspect ratio) and packs
    an `HdrImage` into finite FP16 `[0.0, 65504.0]` `RGBA16F` texels with `A = 1.0` (`0x3C00`)."""
    var out = PackedHdrSkydome()
    if (
        not hdr_img.valid
        or hdr_img.width <= 0
        or hdr_img.height <= 0
        or len(hdr_img.pixels) < hdr_img.width * hdr_img.height
    ):
        return out^

    var safe_max_w = max(1, max_width)
    var safe_max_h = max(1, max_height)
    var src_w = hdr_img.width
    var src_h = hdr_img.height
    var dst_w = src_w
    var dst_h = src_h
    if src_w > safe_max_w or src_h > safe_max_h:
        var sx = Float64(safe_max_w) / Float64(src_w)
        var sy = Float64(safe_max_h) / Float64(src_h)
        var sc = min(sx, sy)
        dst_w = max(1, min(safe_max_w, Int(Float64(src_w) * sc + 0.5)))
        dst_h = max(1, min(safe_max_h, Int(Float64(src_h) * sc + 0.5)))

    out.width = dst_w
    out.height = dst_h
    out.rgba16f = List[UInt16](capacity=dst_w * dst_h * 4)

    if dst_w == src_w and dst_h == src_h:
        for idx in range(dst_w * dst_h):
            var c = _sanitize_hdr_rad(hdr_img.pixels[idx])
            out.rgba16f.append(UInt16(f32_to_uf16_bits(c.x)))
            out.rgba16f.append(UInt16(f32_to_uf16_bits(c.y)))
            out.rgba16f.append(UInt16(f32_to_uf16_bits(c.z)))
            out.rgba16f.append(UInt16(0x3C00))
    else:
        for dy in range(dst_h):
            var y0 = (dy * src_h) // dst_h
            var y1 = min(src_h, max(y0 + 1, ((dy + 1) * src_h) // dst_h))
            for dx in range(dst_w):
                var x0 = (dx * src_w) // dst_w
                var x1 = min(src_w, max(x0 + 1, ((dx + 1) * src_w) // dst_w))
                var acc_r = Float64(0.0)
                var acc_g = Float64(0.0)
                var acc_b = Float64(0.0)
                var cnt = 0
                for sy_i in range(y0, y1):
                    var row_off = sy_i * src_w
                    for sx_i in range(x0, x1):
                        var c = _sanitize_hdr_rad(hdr_img.pixels[row_off + sx_i])
                        acc_r += Float64(c.x)
                        acc_g += Float64(c.y)
                        acc_b += Float64(c.z)
                        cnt += 1
                var inv_cnt = Float64(1.0) / Float64(max(1, cnt))
                var avg = _sanitize_hdr_rad(
                    Vec3(Float32(acc_r * inv_cnt), Float32(acc_g * inv_cnt), Float32(acc_b * inv_cnt))
                )
                out.rgba16f.append(UInt16(f32_to_uf16_bits(avg.x)))
                out.rgba16f.append(UInt16(f32_to_uf16_bits(avg.y)))
                out.rgba16f.append(UInt16(f32_to_uf16_bits(avg.z)))
                out.rgba16f.append(UInt16(0x3C00))

    out.valid = True
    return out^


def bake_hdr_image_ibl_cubemap_and_sh9(
    hdr_img: HdrImage,
    base_dim: Int = 64,
    mip_levels: Int = 5,
    ggx_samples: Int = 32,
    rotation_deg: Float32 = 0.0,
) -> BakedIblEnvironment:
    """Projects an equirectangular `.hdr`/`.exr` `HdrImage` panorama directly into a `BC6H_UFLOAT`
    6-face GGX prefiltered cubemap mip chain + exact Order-2 `SH9` diffuse irradiance!"""
    var safe_base_dim = max(4, base_dim)
    var safe_mip_levels = max(1, mip_levels)
    var safe_ggx_samples = max(1, ggx_samples)
    var res = BakedIblEnvironment()
    res.base_dim = safe_base_dim
    res.mip_levels = safe_mip_levels

    var sh_raw = List[Vec3](length=9, fill=Vec3(0.0, 0.0, 0.0))
    var weight_sum = Float32(0.0)
    var sh_dim = max(16, safe_base_dim)

    for face in range(6):
        for y in range(sh_dim):
            var v = (Float32(y) + Float32(0.5)) / Float32(sh_dim)
            var ty = v * Float32(2.0) - Float32(1.0)
            for x in range(sh_dim):
                var u = (Float32(x) + Float32(0.5)) / Float32(sh_dim)
                var tx = u * Float32(2.0) - Float32(1.0)
                var tmp = Float32(1.0) + tx * tx + ty * ty
                var d_omega = Float32(4.0) / (sqrt(tmp) * tmp)
                var dir = cube_face_direction(face, u, v)
                var rad = _sanitize_hdr_rad(hdr_img.sample_equirect(rotate_dir_y_deg(dir, rotation_deg)))

                sh_raw[0] = sh_raw[0] + rad * (Float32(0.282095) * d_omega)
                sh_raw[1] = sh_raw[1] + rad * (Float32(0.488603) * dir.y * d_omega)
                sh_raw[2] = sh_raw[2] + rad * (Float32(0.488603) * dir.z * d_omega)
                sh_raw[3] = sh_raw[3] + rad * (Float32(0.488603) * dir.x * d_omega)
                sh_raw[4] = sh_raw[4] + rad * (Float32(1.092548) * dir.x * dir.y * d_omega)
                sh_raw[5] = sh_raw[5] + rad * (Float32(1.092548) * dir.y * dir.z * d_omega)
                sh_raw[6] = sh_raw[6] + rad * (Float32(0.315392) * (Float32(3.0) * dir.z * dir.z - Float32(1.0)) * d_omega)
                sh_raw[7] = sh_raw[7] + rad * (Float32(1.092548) * dir.x * dir.z * d_omega)
                sh_raw[8] = sh_raw[8] + rad * (Float32(0.546274) * (dir.x * dir.x - dir.y * dir.y) * d_omega)
                weight_sum += d_omega

    var norm_4pi = Float32(12.5663706) / max(Float32(1e-6), weight_sum)
    for k in range(9):
        sh_raw[k] = sh_raw[k] * norm_4pi

    res.sh9[0] = _sanitize_sh9_coeff(sh_raw[0] * Float32(0.28209479))
    res.sh9[1] = _sanitize_sh9_coeff(sh_raw[1] * Float32(0.32573500))
    res.sh9[2] = _sanitize_sh9_coeff(sh_raw[2] * Float32(0.32573500))
    res.sh9[3] = _sanitize_sh9_coeff(sh_raw[3] * Float32(0.32573500))
    res.sh9[4] = _sanitize_sh9_coeff(sh_raw[4] * Float32(0.27313711))
    res.sh9[5] = _sanitize_sh9_coeff(sh_raw[5] * Float32(0.27313711))
    res.sh9[6] = _sanitize_sh9_coeff(sh_raw[6] * Float32(0.07884789))
    res.sh9[7] = _sanitize_sh9_coeff(sh_raw[7] * Float32(0.27313711))
    res.sh9[8] = _sanitize_sh9_coeff(sh_raw[8] * Float32(0.13656855))

    for mip in range(safe_mip_levels):
        var m_dim = max(4, safe_base_dim >> mip)
        var roughness = Float32(mip) / Float32(max(1, safe_mip_levels - 1))
        for face in range(6):
            var face_hdr = List[Vec3](length=m_dim * m_dim, fill=Vec3(0.0, 0.0, 0.0))
            for y in range(m_dim):
                var v = (Float32(y) + Float32(0.5)) / Float32(m_dim)
                for x in range(m_dim):
                    var u = (Float32(x) + Float32(0.5)) / Float32(m_dim)
                    var r_dir = cube_face_direction(face, u, v)
                    if mip == 0:
                        face_hdr[y * m_dim + x] = _sanitize_hdr_rad(
                            hdr_img.sample_equirect(rotate_dir_y_deg(r_dir, rotation_deg))
                        )
                    else:
                        var pref = Vec3(0.0, 0.0, 0.0)
                        var w_tot = Float32(0.0)
                        for s_i in range(safe_ggx_samples):
                            var u1 = Float32(s_i) / Float32(safe_ggx_samples)
                            var u2 = _radical_inverse_vdc(UInt32(s_i))
                            var h = _importance_sample_ggx(u1, u2, roughness, r_dir)
                            var l = (h * (Float32(2.0) * r_dir.dot(h)) - r_dir).normalized()
                            var ndotl = max(Float32(0.0), r_dir.dot(l))
                            if ndotl > Float32(0.0):
                                pref = pref + _sanitize_hdr_rad(
                                    hdr_img.sample_equirect(rotate_dir_y_deg(l, rotation_deg))
                                ) * ndotl
                                w_tot += ndotl
                        face_hdr[y * m_dim + x] = pref * (Float32(1.0) / max(Float32(1e-5), w_tot))
            res.mip_face_bytes.append(encode_bc6h_hdr(face_hdr, m_dim, m_dim))

    return res^


def emit_sample_hdri_equirect_spv(
    mut s: AaaSpirvModule,
    b_globals: UInt32,
    bindless_arr: Tuple[UInt32, UInt32],
    dx: UInt32,
    dy: UInt32,
    dz: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Samples the bindless `RGBA16F` equirectangular HDRI skydome scaled by `ibl_intensity` (`b_globals[55]`)."""
    var slot = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_HDRI_WORD + 1)))
    var rot_u = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_HDRI_WORD + 2)))
    var inv_h = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_HDRI_WORD + 4)))
    var ibl_int = s.load_float(b_globals, s.uint(55))

    var horiz_l2 = s.fma(dx, dx, s.fmul(dz, dz))
    var near_pole = s.flt(horiz_l2, s.float(1e-12))
    var safe_dx = s.select_f(near_pole, s.float(1e-6), dx)
    var safe_dy = s.select_f(s.logical_and(near_pole, s.flt(s.fabs(dy), s.float(1e-6))), s.float(1.0), dy)
    var phi = s.fatan2(dz, safe_dx)
    var u = s.fract(s.fma(phi, s.float(0.159154943), s.fsub(s.float(0.5), rot_u)))
    var theta = s.fatan2(s.fsqrt(s.nmax(s.float(0.0), horiz_l2)), safe_dy)
    var half_v = s.fmul(s.float(0.5), inv_h)
    var v = s.nclamp(s.fmul(theta, s.float(0.318309886)), half_v, s.fsub(s.float(1.0), half_v))

    var tex_v4 = s.sample_bindless_lod(bindless_arr, slot, s.vec2(u, v), s.float(0.0))
    return (
        s.fmul(s.extract_f(tex_v4, 0), ibl_int),
        s.fmul(s.extract_f(tex_v4, 1), ibl_int),
        s.fmul(s.extract_f(tex_v4, 2), ibl_int),
    )


def eval_sh9_cpu(sh9: List[Vec3], n: Vec3) -> Vec3:
    var out = sh9[0]
    out = out + sh9[1] * n.y + sh9[2] * n.z + sh9[3] * n.x
    out = out + sh9[4] * (n.x * n.y) + sh9[5] * (n.y * n.z)
    out = out + sh9[6] * (Float32(3.0) * n.z * n.z - Float32(1.0))
    out = out + sh9[7] * (n.x * n.z) + sh9[8] * (n.x * n.x - n.y * n.y)
    return Vec3(max(Float32(0.0), out.x), max(Float32(0.0), out.y), max(Float32(0.0), out.z))


def emit_eval_sh9_irradiance(
    mut s: AaaSpirvModule,
    b_globals: UInt32,
    sh_word_base: Int,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Evaluates pre-scaled `SH9` diffuse irradiance `E(N) / pi` in SPIR-V."""
    var b1 = ny
    var b2 = nz
    var b3 = nx
    var b4 = s.fmul(nx, ny)
    var b5 = s.fmul(ny, nz)
    var b6 = s.fma(s.float(3.0), s.fmul(nz, nz), s.float(-1.0))
    var b7 = s.fmul(nx, nz)
    var b8 = s.fsub(s.fmul(nx, nx), s.fmul(ny, ny))

    var basis = [s.float(1.0), b1, b2, b3, b4, b5, b6, b7, b8]
    var er = s.fvar(s.float(0.0))
    var eg = s.fvar(s.float(0.0))
    var eb = s.fvar(s.float(0.0))
    for k in range(9):
        var w_off = UInt32(sh_word_base + k * 3)
        var cr = s.load_float(b_globals, s.uint(w_off))
        var cg = s.load_float(b_globals, s.uint(w_off + 1))
        var cb = s.load_float(b_globals, s.uint(w_off + 2))
        var bk = basis[k]
        s.store(er, s.fma(cr, bk, s.load_f(er)))
        s.store(eg, s.fma(cg, bk, s.load_f(eg)))
        s.store(eb, s.fma(cb, bk, s.load_f(eb)))

    return (
        s.nmax(s.float(0.0), s.load_f(er)),
        s.nmax(s.float(0.0), s.load_f(eg)),
        s.nmax(s.float(0.0), s.load_f(eb)),
    )


def sample_heitz_bounded_vndf_cpu(
    u1: Float32,
    u2: Float32,
    roughness: Float32,
    v_local: Vec3,
) -> Tuple[Vec3, Float32]:
    """Samples visible normal H from Heitz 2018 Bounded VNDF distribution in local tangent space.
    Returns: (microfacet_normal_H, smith_g2_over_g1_weight).
    """
    var alpha = max(Float32(0.04), min(Float32(0.55), roughness * roughness))
    var v_h = Vec3(alpha * v_local.x, alpha * v_local.y, max(Float32(1e-4), v_local.z)).normalized()

    var lensq = v_h.x * v_h.x + v_h.y * v_h.y
    var t1 = Vec3(1.0, 0.0, 0.0)
    if lensq > Float32(1e-6):
        var inv_len = Float32(1.0) / sqrt(lensq)
        t1 = Vec3(-v_h.y * inv_len, v_h.x * inv_len, Float32(0.0))
    var t2 = v_h.cross(t1)

    var r = sqrt(u1)
    var phi = Float32(6.28318530718) * u2
    var p1 = r * cos(phi)
    var p2 = r * sin(phi)
    var s = Float32(0.5) * (Float32(1.0) + v_h.z)
    p2 = (Float32(1.0) - s) * sqrt(max(Float32(0.0), Float32(1.0) - p1 * p1)) + s * p2

    var p3 = sqrt(max(Float32(0.0), Float32(1.0) - p1 * p1 - p2 * p2))
    var n_h = (t1 * p1 + t2 * p2 + v_h * p3)
    var h = Vec3(alpha * n_h.x, alpha * n_h.y, max(Float32(0.0), n_h.z)).normalized()

    var vdoth = max(Float32(0.0), v_local.dot(h))
    var l = (h * (Float32(2.0) * vdoth) - v_local).normalized()

    var ndotv = max(Float32(1e-4), v_local.z)
    var ndotl = l.z
    if ndotl <= Float32(0.0):
        return (h, Float32(0.0))

    var a2 = alpha * alpha
    var g1_v = Float32(2.0) * ndotv / (ndotv + sqrt(a2 + (Float32(1.0) - a2) * ndotv * ndotv))
    var g2 = Float32(2.0) * ndotv * ndotl / (
        ndotl * sqrt(a2 + (Float32(1.0) - a2) * ndotv * ndotv) +
        ndotv * sqrt(a2 + (Float32(1.0) - a2) * ndotl * ndotl)
    )
    var weight = g2 / max(Float32(1e-4), g1_v)
    return (h, weight)


# ============================================================================
# Parallax Box-Projected Local Reflection Probes (`LocalReflectionProbe`)
# ============================================================================

struct LocalReflectionProbe(Copyable, ImplicitlyCopyable, Movable):
    """Box-bounded local reflection probe with Lagarde (2012) parallax correction & smooth edge fade."""
    var pos: Vec3
    var box_min: Vec3
    var box_max: Vec3
    var blend_distance: Float32
    var env_slot: UInt16
    var intensity: Float32
    var parallax_correct: Bool

    def __init__(
        out self,
        pos: Vec3 = Vec3(),
        box_min: Vec3 = Vec3(-5.0, -2.0, -5.0),
        box_max: Vec3 = Vec3(5.0, 4.0, 5.0),
        blend_distance: Float32 = Float32(1.0),
        env_slot: UInt16 = UInt16(0xFFFF),
        intensity: Float32 = Float32(1.0),
        parallax_correct: Bool = True,
    ):
        self.pos = pos
        self.box_min = Vec3(min(box_min.x, box_max.x), min(box_min.y, box_max.y), min(box_min.z, box_max.z))
        self.box_max = Vec3(max(box_min.x, box_max.x), max(box_min.y, box_max.y), max(box_min.z, box_max.z))
        self.blend_distance = max(Float32(1e-4), blend_distance)
        self.env_slot = env_slot
        self.intensity = max(Float32(0.0), intensity)
        self.parallax_correct = parallax_correct

    def pack_words(self) -> List[UInt32]:
        """Packs into `AAA_LOCAL_PROBE_WORDS` (12) UInt32 words for `BIND_AAA_GLOBALS`."""
        var out = List[UInt32](capacity=AAA_LOCAL_PROBE_WORDS)
        out.append(bitcast[DType.uint32](self.pos.x))
        out.append(bitcast[DType.uint32](self.pos.y))
        out.append(bitcast[DType.uint32](self.pos.z))
        out.append(bitcast[DType.uint32](max(Float32(1e-4), self.blend_distance)))
        out.append(bitcast[DType.uint32](self.box_min.x))
        out.append(bitcast[DType.uint32](self.box_min.y))
        out.append(bitcast[DType.uint32](self.box_min.z))
        out.append(bitcast[DType.uint32](max(Float32(0.0), self.intensity)))
        out.append(bitcast[DType.uint32](self.box_max.x))
        out.append(bitcast[DType.uint32](self.box_max.y))
        out.append(bitcast[DType.uint32](self.box_max.z))
        var packed = UInt32(self.env_slot) | ((UInt32(1) if self.parallax_correct else UInt32(0)) << UInt32(16))
        out.append(packed)
        return out^


def parallax_correct_ray_box(
    world_pos: Vec3,
    refl_dir: Vec3,
    probe_pos: Vec3,
    box_min: Vec3,
    box_max: Vec3,
) -> Vec3:
    """Lagarde (2012) parallax box-projection: intersects `world_pos + t * refl_dir` against the
    probe AABB `[box_min, box_max]` and returns the unit lookup vector from `probe_pos` to the hit."""
    var r = refl_dir.normalized()
    var tf_x = Float32(1e30)
    if abs(r.x) >= Float32(1e-6):
        var irx = Float32(1.0) / r.x
        tf_x = max((box_max.x - world_pos.x) * irx, (box_min.x - world_pos.x) * irx)
    var tf_y = Float32(1e30)
    if abs(r.y) >= Float32(1e-6):
        var iry = Float32(1.0) / r.y
        tf_y = max((box_max.y - world_pos.y) * iry, (box_min.y - world_pos.y) * iry)
    var tf_z = Float32(1e30)
    if abs(r.z) >= Float32(1e-6):
        var irz = Float32(1.0) / r.z
        tf_z = max((box_max.z - world_pos.z) * irz, (box_min.z - world_pos.z) * irz)
    var t_min = min(tf_x, min(tf_y, tf_z))
    var t_hit = max(Float32(0.0), t_min) if t_min < Float32(1e29) else Float32(0.0)
    var hit_pt = world_pos + r * t_hit
    var d = hit_pt - probe_pos
    var l2 = d.dot(d)
    if l2 <= Float32(1e-10):
        return r
    return d * (Float32(1.0) / sqrt(l2))


def eval_local_probe_blend_weight(
    world_pos: Vec3,
    box_min: Vec3,
    box_max: Vec3,
    blend_distance: Float32,
) -> Float32:
    """Smooth C1 box-interior blend weight in `[0, 1]` (`0` outside box, `1` >= `blend_distance` inside)."""
    var dx = min(world_pos.x - box_min.x, box_max.x - world_pos.x)
    var dy = min(world_pos.y - box_min.y, box_max.y - world_pos.y)
    var dz = min(world_pos.z - box_min.z, box_max.z - world_pos.z)
    var d_min = min(dx, min(dy, dz))
    if d_min <= Float32(0.0):
        return Float32(0.0)
    var t = max(Float32(0.0), min(Float32(1.0), d_min / max(Float32(1e-4), blend_distance)))
    return t * t * (Float32(3.0) - Float32(2.0) * t)


def blend_local_reflection_probes_cpu(
    world_pos: Vec3,
    refl_dir: Vec3,
    global_sky_rgb: Vec3,
    probes: List[LocalReflectionProbe],
    probe_colors: List[Vec3],
) -> Tuple[Vec3, Float32]:
    """Blends up to `AAA_MAX_LOCAL_REFLECTION_PROBES` local probes smoothly over `global_sky_rgb`.
    Returns `(blended_rgb, total_clamped_weight)`."""
    var n = min(AAA_MAX_LOCAL_REFLECTION_PROBES, min(len(probes), len(probe_colors)))
    var acc_rgb = Vec3(0.0, 0.0, 0.0)
    var acc_w = Float32(0.0)
    for i in range(n):
        var p = probes[i]
        var w = eval_local_probe_blend_weight(world_pos, p.box_min, p.box_max, p.blend_distance)
        if w > Float32(0.0):
            _ = parallax_correct_ray_box(world_pos, refl_dir, p.pos, p.box_min, p.box_max) if p.parallax_correct else refl_dir
            acc_rgb = acc_rgb + probe_colors[i] * (p.intensity * w)
            acc_w += w
    if acc_w <= Float32(1e-5):
        return (global_sky_rgb, Float32(0.0))
    var blend_w = min(Float32(1.0), acc_w)
    var local_avg = acc_rgb * (Float32(1.0) / acc_w)
    var out = global_sky_rgb * (Float32(1.0) - blend_w) + local_avg * blend_w
    return (out, blend_w)


def emit_parallax_correct_ray_box_spv(
    mut s: AaaSpirvModule,
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    rx: UInt32,
    ry: UInt32,
    rz: UInt32,
    px: UInt32,
    py: UInt32,
    pz: UInt32,
    bmin_x: UInt32,
    bmin_y: UInt32,
    bmin_z: UInt32,
    bmax_x: UInt32,
    bmax_y: UInt32,
    bmax_z: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """GPU SPIR-V Lagarde (2012) slab parallax box-projection helper returning unit `(dx, dy, dz)`."""
    var eps = s.float(1e-6)
    var big_t = s.float(1e30)
    var ok_x = s.fge(s.fabs(rx), eps)
    var ok_y = s.fge(s.fabs(ry), eps)
    var ok_z = s.fge(s.fabs(rz), eps)
    var srx = s.select_f(ok_x, rx, s.float(1.0))
    var sry = s.select_f(ok_y, ry, s.float(1.0))
    var srz = s.select_f(ok_z, rz, s.float(1.0))
    var irx = s.fdiv(s.float(1.0), srx)
    var iry = s.fdiv(s.float(1.0), sry)
    var irz = s.fdiv(s.float(1.0), srz)

    var tx_hi = s.fmul(s.fsub(bmax_x, wx), irx)
    var tx_lo = s.fmul(s.fsub(bmin_x, wx), irx)
    var ty_hi = s.fmul(s.fsub(bmax_y, wy), iry)
    var ty_lo = s.fmul(s.fsub(bmin_y, wy), iry)
    var tz_hi = s.fmul(s.fsub(bmax_z, wz), irz)
    var tz_lo = s.fmul(s.fsub(bmin_z, wz), irz)

    var tf_x = s.select_f(ok_x, s.nmax(tx_hi, tx_lo), big_t)
    var tf_y = s.select_f(ok_y, s.nmax(ty_hi, ty_lo), big_t)
    var tf_z = s.select_f(ok_z, s.nmax(tz_hi, tz_lo), big_t)
    var t_raw = s.nmin(tf_x, s.nmin(tf_y, tf_z))
    var t_hit = s.select_f(s.flt(t_raw, s.float(1e29)), s.nmax(s.float(0.0), t_raw), s.float(0.0))

    var dx = s.fsub(s.fma(rx, t_hit, wx), px)
    var dy = s.fsub(s.fma(ry, t_hit, wy), py)
    var dz = s.fsub(s.fma(rz, t_hit, wz), pz)
    var l2 = s.fma(dx, dx, s.fma(dy, dy, s.fmul(dz, dz)))
    var valid_d = s.fgt(l2, s.float(1e-8))
    var inv_l = s.inverse_sqrt(s.nmax(s.float(1e-8), l2))
    return (
        s.select_f(valid_d, s.fmul(dx, inv_l), rx),
        s.select_f(valid_d, s.fmul(dy, inv_l), ry),
        s.select_f(valid_d, s.fmul(dz, inv_l), rz),
    )


def emit_eval_local_reflection_probes_spv(
    mut s: AaaSpirvModule,
    b_globals: UInt32,
    env_cube: Tuple[UInt32, UInt32],
    bindless_arr: Tuple[UInt32, UInt32],
    max_bindless: Int,
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    rx: UInt32,
    ry: UInt32,
    rz: UInt32,
    spec_mip: UInt32,
    ibl_int: UInt32,
    env_occ: UInt32,
    is_furnace: UInt32,
    refl_r: UInt32,
    refl_g: UInt32,
    refl_b: UInt32,
):
    """Iterates up to `AAA_MAX_LOCAL_REFLECTION_PROBES` local box-projected probes from `b_globals`
    and smoothly blends parallax-corrected local reflections over global sky IBL `(refl_r, refl_g, refl_b)`."""
    var n_probes = s.umin(
        s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_LOCAL_PROBE_COUNT_WORD))),
        s.uint(UInt32(AAA_MAX_LOCAL_REFLECTION_PROBES)),
    )
    s.begin_if(s.logical_and(s.ine(n_probes, s.uint(0)), s.logical_not(is_furnace)))
    var acc_r = s.fvar(s.float(0.0))
    var acc_g = s.fvar(s.float(0.0))
    var acc_b = s.fvar(s.float(0.0))
    var acc_w = s.fvar(s.float(0.0))
    var pi_v = s.uvar(s.uint(0))

    s.begin_loop()
    var pi = s.load_u(pi_v)
    s.break_if(s.uge(pi, n_probes))
    var p_off = s.iadd(
        s.uint(UInt32(AAA_GLOBALS_LOCAL_PROBE_TABLE_WORD)),
        s.imul(pi, s.uint(UInt32(AAA_LOCAL_PROBE_WORDS))),
    )
    var bmin_x = s.load_float(b_globals, s.iadd(p_off, s.uint(4)))
    var bmin_y = s.load_float(b_globals, s.iadd(p_off, s.uint(5)))
    var bmin_z = s.load_float(b_globals, s.iadd(p_off, s.uint(6)))
    var bmax_x = s.load_float(b_globals, s.iadd(p_off, s.uint(8)))
    var bmax_y = s.load_float(b_globals, s.iadd(p_off, s.uint(9)))
    var bmax_z = s.load_float(b_globals, s.iadd(p_off, s.uint(10)))

    var dx_box = s.nmin(s.fsub(wx, bmin_x), s.fsub(bmax_x, wx))
    var dy_box = s.nmin(s.fsub(wy, bmin_y), s.fsub(bmax_y, wy))
    var dz_box = s.nmin(s.fsub(wz, bmin_z), s.fsub(bmax_z, wz))
    var d_min = s.nmin(dx_box, s.nmin(dy_box, dz_box))

    s.begin_if(s.fgt(d_min, s.float(0.0)))
    var p_pos_x = s.load_float(b_globals, p_off)
    var p_pos_y = s.load_float(b_globals, s.iadd(p_off, s.uint(1)))
    var p_pos_z = s.load_float(b_globals, s.iadd(p_off, s.uint(2)))
    var blend_d = s.nmax(s.float(1e-4), s.load_float(b_globals, s.iadd(p_off, s.uint(3))))
    var p_int = s.load_float(b_globals, s.iadd(p_off, s.uint(7)))
    var p_pack = s.load_word(b_globals, s.iadd(p_off, s.uint(11)))
    var env_slot = s.bit_and(p_pack, s.uint(0xFFFF))
    var do_parallax = s.ine(s.shr(p_pack, s.uint(16)), s.uint(0))

    var t_bw = s.nclamp(s.fdiv(d_min, blend_d), s.float(0.0), s.float(1.0))
    var w_box = s.fmul(s.fmul(t_bw, t_bw), s.fma(t_bw, s.float(-2.0), s.float(3.0)))

    var pc_dir = emit_parallax_correct_ray_box_spv(
        s, wx, wy, wz, rx, ry, rz,
        p_pos_x, p_pos_y, p_pos_z,
        bmin_x, bmin_y, bmin_z,
        bmax_x, bmax_y, bmax_z,
    )
    var dir_x = s.select_f(do_parallax, pc_dir[0], rx)
    var dir_y = s.select_f(do_parallax, pc_dir[1], ry)
    var dir_z = s.select_f(do_parallax, pc_dir[2], rz)

    var pr = s.fvar(s.float(0.0))
    var pg = s.fvar(s.float(0.0))
    var pb = s.fvar(s.float(0.0))
    s.begin_if(s.ult(env_slot, s.uint(UInt32(max_bindless))))
    # Octahedral 2D UV map for bindless local HDR probe texture
    var l1 = s.nmax(s.float(1e-6), s.fadd(s.fabs(dir_x), s.fadd(s.fabs(dir_y), s.fabs(dir_z))))
    var ox = s.fdiv(dir_x, l1)
    var oy = s.fdiv(dir_y, l1)
    var oz = s.fdiv(dir_z, l1)
    var neg_z = s.flt(oz, s.float(0.0))
    var sx_o = s.select_f(s.fge(ox, s.float(0.0)), s.float(1.0), s.float(-1.0))
    var sy_o = s.select_f(s.fge(oy, s.float(0.0)), s.float(1.0), s.float(-1.0))
    var fx_o = s.select_f(neg_z, s.fmul(s.fsub(s.float(1.0), s.fabs(oy)), sx_o), ox)
    var fy_o = s.select_f(neg_z, s.fmul(s.fsub(s.float(1.0), s.fabs(ox)), sy_o), oy)
    var oct_uv = s.vec2(s.fma(fx_o, s.float(0.5), s.float(0.5)), s.fma(fy_o, s.float(0.5), s.float(0.5)))
    var p_tex = s.sample_bindless_lod(bindless_arr, env_slot, oct_uv, spec_mip)
    s.store(pr, s.extract_f(p_tex, 0))
    s.store(pg, s.extract_f(p_tex, 1))
    s.store(pb, s.extract_f(p_tex, 2))
    s.begin_else()
    var p_cube = s.sample_cube_lod(env_cube, s.vec3(dir_x, dir_y, dir_z), spec_mip)
    s.store(pr, s.extract_f(p_cube, 0))
    s.store(pg, s.extract_f(p_cube, 1))
    s.store(pb, s.extract_f(p_cube, 2))
    s.end_if()

    var w_scale = s.fmul(w_box, s.fmul(p_int, s.fmul(ibl_int, env_occ)))
    s.store(acc_r, s.fma(s.load_f(pr), w_scale, s.load_f(acc_r)))
    s.store(acc_g, s.fma(s.load_f(pg), w_scale, s.load_f(acc_g)))
    s.store(acc_b, s.fma(s.load_f(pb), w_scale, s.load_f(acc_b)))
    s.store(acc_w, s.fadd(s.load_f(acc_w), w_box))
    s.end_if()

    s.store(pi_v, s.iadd(pi, s.uint(1)))
    s.end_loop()

    var tot_w = s.load_f(acc_w)
    s.begin_if(s.fgt(tot_w, s.float(1e-5)))
    var inv_tw = s.fdiv(s.float(1.0), tot_w)
    var blend_w = s.nclamp(tot_w, s.float(0.0), s.float(1.0))
    var om_bw = s.fsub(s.float(1.0), blend_w)
    s.store(refl_r, s.fma(s.fmul(s.load_f(acc_r), inv_tw), blend_w, s.fmul(s.load_f(refl_r), om_bw)))
    s.store(refl_g, s.fma(s.fmul(s.load_f(acc_g), inv_tw), blend_w, s.fmul(s.load_f(refl_g), om_bw)))
    s.store(refl_b, s.fma(s.fmul(s.load_f(acc_b), inv_tw), blend_w, s.fmul(s.load_f(refl_b), om_bw)))
    s.end_if()
    s.end_if()

