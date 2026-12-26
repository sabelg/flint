"""Ray-traced refractive glass (`aaa_glass.mojo`).

Glass materials are ordinary `AaaMaterial`s (shaded by the deferred pass as a smooth dielectric whose
base color is `tint * opacity`, which gives the Fresnel reflection, sun glints and any diffuse body),
plus an `AaaGlassParams` entry in a small table in `BIND_AAA_GLOBALS`. Instances drawn with a glass
material carry `AAA_INSTANCE_GLASS_BIT` in instance word 39 and TLAS mask `AAA_RT_MASK_GLASS`, so
shadow rays pass through them (`aaa_rt_shadow.mojo` dims the sun instead) and the VSM skips them.

After the opaque frame is shaded and denoised, `aaa_glass_refract_shader` runs on glass pixels:
  1. refract the camera ray into the surface (Snell, `IOR`),
  2. trace it against glass only (`SPV_KHR_ray_query`, mask `0x80`) to find where it leaves the body
     (no hit = a thin sheet: the ray goes straight through),
  3. shade an opaque inclusion before that exit, or refract out through the exit surface's
     interpolated normal (total internal reflection mirrors it),
  4. shade what it reaches with `emit_rt_textured_hit_shade` (or the sky cube on a miss),
  5. absorb along the path (Beer-Lambert from `tint` and `density`) and add
     `(1 - F) * (1 - opacity) * transmittance * background` to the pixel; `F` is Schlick's Fresnel.
The pixel's motion vector is replaced by that of a static world point, so TSR reprojects what is seen
through a spinning glass ball from the background, not from the ball's surface.

Without ray tracing (no hardware ray queries, or no RT feature enabled this frame) the pass does not run
and glass shows only its surface: reflections over a body of color `tint * opacity`.
Glass seen through glass shows only the nearer surface's refraction (the background ray skips glass).
"""
from std.math import exp, isfinite, log, max, min, sqrt
from std.memory import bitcast
from flint.core.math import Vec3
from flint.render.gpu_tile_sort import KBUF_LAYER_GLASS, KBUF_LAYER_WATER, KBuffer4Pixel, KBufferNode
from flint.render.aaa_oit_volumetrics import AAA_OIT_REACTIVE_BASE_WORDS
from flint.render.aaa_bsdf import AaaMaterial
from flint.render.spirv import AaaSpirvModule, MODEL_GL_COMPUTE
from flint.render.aaa_visbuffer import (
    AAA_INSTANCE_WORDS,
    AAA_MAX_BINDLESS,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_BRDF_LUT,
    BIND_AAA_CLUSTERS,
    BIND_AAA_DEPTH_TEX,
    BIND_AAA_ENV_CUBE,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_INDICES,
    BIND_AAA_INSTANCES,
    BIND_AAA_MATERIALS,
    BIND_AAA_MESHLETS,
    BIND_AAA_OIT_NODES,
    BIND_AAA_POST_SCRATCH,
    BIND_AAA_SURFCACHE,
    BIND_AAA_TLAS,
    BIND_AAA_VERTICES,
    BIND_AAA_VIS_TEX,
    BIND_AAA_VSM_TABLE,
    BIND_AAA_VSM_TEX,
    emit_camera_ray,
    emit_mat4_mul_dir,
    emit_mat4_mul_point,
    emit_vec3_dot,
    emit_vec3_normalize,
)
from flint.render.aaa_sky_atmosphere import emit_oct_decode_normal_spv
from flint.render.aaa_raytracing import (
    AAA_RT_MASK_GLASS,
    AAA_RT_MASK_OPAQUE,
    RAY_FLAG_NONE_KHR,
    RAY_FLAG_OPAQUE_KHR,
    _emit_rt_candidate_alpha_loop,
    emit_rt_shadow_query,
    emit_rt_textured_hit_shade,
)
from flint.render.aaa_ibl import AAA_GLOBALS_HDRI_WORD, AAA_HDRI_FLAG_ACTIVE
from flint.render.aaa_rt_shadow import emit_pixel_camera_ray, emit_visbuffer_surface
from flint.render.sota_atmo_clouds import emit_sota_sky_and_clouds_for_ray_spv

comptime AAA_MAX_GLASS_MATERIALS: Int = 32
comptime AAA_INSTANCE_GLASS_BIT: UInt32 = 0x00040000  # instance word 39, bit 18
comptime AAA_GLOBALS_GLASS_COUNT_WORD: Int = 258
comptime AAA_GLOBALS_GLASS_TABLE_WORD: Int = 264  # AAA_MAX_GLASS_MATERIALS entries of AAA_GLASS_ENTRY_WORDS
comptime AAA_GLASS_ENTRY_WORDS: Int = 8
comptime AAA_GLASS_MAX_DISPERSION: Float32 = 0.25  # entry word 0 = material id | dispersion_q16 << 16


struct AaaGlassParams(Copyable, Movable):
    """A transparent material's optics (the surface itself is the `AaaMaterial` at `material_id`).
    - `ior`: index of refraction (1.0 = no bending, 1.33 water, 1.5 window glass, 2.4 diamond)
    - `tint`: color the light keeps after crossing `1 / density` metres of the body (1, 1, 1 = clear)
    - `opacity`: 0 = fully transmissive .. 1 = an opaque body of color `tint`
    - `density`: absorption scale per metre of path (0 = only the surface tints, once)
    - `roughness`: surface roughness (frosted glass blurs reflections and the sky seen through it).
    - `dispersion`: index at 460 nm minus index at 650 nm (0 = none, 0.012 crown, 0.03 dense flint,
      0.04 diamond). Only the path tracer splits colors.
    - `scatter`: scattering events per metre inside the body (0 = clear). Path tracer only; `tint` and
      `density` color the light on the way. A body looks milky from about 5 events across. Above 30 the light
      runs out of path steps and the body turns too dark, so scale this with the size of the object.
    - `scatter_forward`: -0.95..0.95, where scattered light goes (0 = everywhere, 0.8 = mostly onward).
    From `roughness` 0.05 up the path tracer also blurs what is seen through the surface. Very rough glass loses
    light (1% at 0.3, 18% at 0.6)."""

    var material_id: Int
    var ior: Float32
    var tint: Vec3
    var opacity: Float32
    var density: Float32
    var roughness: Float32
    var dispersion: Float32
    var scatter: Float32
    var scatter_forward: Float32

    def __init__(
        out self,
        material_id: Int,
        ior: Float32 = 1.5,
        tint: Vec3 = Vec3(1.0, 1.0, 1.0),
        opacity: Float32 = 0.0,
        density: Float32 = 1.0,
        roughness: Float32 = 0.04,
        dispersion: Float32 = 0.0,
        scatter: Float32 = 0.0,
        scatter_forward: Float32 = 0.0,
    ):
        self.material_id = material_id
        var safe_ior = ior if isfinite(ior) else Float32(1.5)
        var safe_tx = tint.x if isfinite(tint.x) else Float32(1.0)
        var safe_ty = tint.y if isfinite(tint.y) else Float32(1.0)
        var safe_tz = tint.z if isfinite(tint.z) else Float32(1.0)
        var safe_op = opacity if isfinite(opacity) else Float32(0.0)
        var safe_den = density if isfinite(density) else Float32(1.0)
        var safe_rgh = roughness if isfinite(roughness) else Float32(0.04)
        self.ior = max(Float32(1.0), min(Float32(3.0), safe_ior))
        self.tint = Vec3(
            max(Float32(0.0), min(Float32(1.0), safe_tx)),
            max(Float32(0.0), min(Float32(1.0), safe_ty)),
            max(Float32(0.0), min(Float32(1.0), safe_tz)),
        )
        self.opacity = max(Float32(0.0), min(Float32(1.0), safe_op))
        self.density = max(Float32(0.0), safe_den)
        self.roughness = max(Float32(0.02), min(Float32(1.0), safe_rgh))
        self.scatter = max(Float32(0.0), min(Float32(1.0e5), scatter)) if isfinite(scatter) else Float32(0.0)
        self.scatter_forward = max(Float32(-0.95), min(Float32(0.95), scatter_forward)) if isfinite(scatter_forward) else Float32(0.0)
        self.dispersion = max(Float32(0.0), min(AAA_GLASS_MAX_DISPERSION, dispersion)) if isfinite(dispersion) else Float32(0.0)

    def surface_material(self, var mat: AaaMaterial) -> AaaMaterial:
        """Apply the dielectric interface while preserving painted surface detail and emission."""
        mat.base_color = self.tint * self.opacity
        mat.roughness = self.roughness
        mat.metallic = 0
        mat.specular_factor = 1
        mat.opacity = 1  # the refraction pass applies glass opacity
        return mat^

    def append_words(self, mut out: List[UInt32]):
        var spread = Int(self.dispersion / AAA_GLASS_MAX_DISPERSION * Float32(65535.0) + Float32(0.5))
        out.append(UInt32(self.material_id & 0xFFFF) | (UInt32(spread) << 16))
        out.append(bitcast[DType.uint32](self.ior))
        out.append(bitcast[DType.uint32](self.tint.x))
        out.append(bitcast[DType.uint32](self.tint.y))
        out.append(bitcast[DType.uint32](self.tint.z))
        out.append(bitcast[DType.uint32](self.opacity))
        out.append(bitcast[DType.uint32](self.density))
        out.append(bitcast[DType.uint32](self.roughness))

    def shadow_transmittance(self) -> Float32:
        """How much sunlight a shadow ray keeps through this glass: the clear fraction, the mean tint
        and two Fresnel crossings at normal incidence."""
        var f0 = glass_f0_cpu(self.ior)
        var t = (self.tint.x + self.tint.y + self.tint.z) / Float32(3.0)
        return (Float32(1.0) - self.opacity) * t * (Float32(1.0) - f0) * (Float32(1.0) - f0)



@always_inline
def glass_f0_cpu(ior: Float32) -> Float32:
    """Normal-incidence reflectance of a dielectric in air: `((n - 1) / (n + 1))^2`."""
    var r = (ior - Float32(1.0)) / (ior + Float32(1.0))
    return r * r


def glass_fresnel_cpu(cos_i: Float32, ior: Float32) -> Float32:
    """Schlick's Fresnel reflectance for light arriving from air at angle `acos(cos_i)`."""
    var f0 = glass_f0_cpu(ior)
    var m = Float32(1.0) - max(Float32(0.0), min(Float32(1.0), cos_i))
    return f0 + (Float32(1.0) - f0) * m * m * m * m * m


def glass_refract_cpu(d: Vec3, n: Vec3, eta: Float32) -> Tuple[Vec3, Bool]:
    """Snell refraction of unit `d` through a surface with unit normal `n` facing against `d`, for
    `eta = n_from / n_to`. Returns `(direction, ok)`; `ok == False` is total internal reflection (the
    returned direction is then the mirror reflection)."""
    var cos_i = -(d.x * n.x + d.y * n.y + d.z * n.z)
    var k = Float32(1.0) - eta * eta * (Float32(1.0) - cos_i * cos_i)
    if k < Float32(0.0):
        var two_c = Float32(2.0) * cos_i
        return (Vec3(d.x + n.x * two_c, d.y + n.y * two_c, d.z + n.z * two_c), False)
    var a = eta * cos_i - sqrt(k)
    return (Vec3(d.x * eta + n.x * a, d.y * eta + n.y * a, d.z * eta + n.z * a), True)


def glass_beer_lambert_cpu(tint: Vec3, density: Float32, path_m: Float32) -> Vec3:
    """Transmittance after `path_m` metres: `tint ^ (density * path)`; a zero-length path (a thin sheet)
    still passes through the tint once."""
    if path_m <= Float32(0.0) or density <= Float32(0.0):
        return tint.copy()
    var k = density * path_m
    return Vec3(
        exp(log(max(Float32(1e-3), tint.x)) * k),
        exp(log(max(Float32(1e-3), tint.y)) * k),
        exp(log(max(Float32(1e-3), tint.z)) * k),
    )


def _emit_refract(
    mut s: AaaSpirvModule, dx: UInt32, dy: UInt32, dz: UInt32, nx: UInt32, ny: UInt32, nz: UInt32, eta: UInt32
) -> Tuple[UInt32, UInt32, UInt32]:
    """SPIR-V twin of `glass_refract_cpu` (falls back to the mirror direction on total internal reflection)."""
    var cos_i = s.fneg(emit_vec3_dot(s, dx, dy, dz, nx, ny, nz))
    var k = s.fsub(s.float(1.0), s.fmul(s.fmul(eta, eta), s.fsub(s.float(1.0), s.fmul(cos_i, cos_i))))
    var tir = s.flt(k, s.float(0.0))
    var a = s.fsub(s.fmul(eta, cos_i), s.fsqrt(s.nmax(k, s.float(0.0))))
    var two_c = s.fmul(s.float(2.0), cos_i)
    var tx = s.select_f(tir, s.fma(nx, two_c, dx), s.fma(dx, eta, s.fmul(nx, a)))
    var ty = s.select_f(tir, s.fma(ny, two_c, dy), s.fma(dy, eta, s.fmul(ny, a)))
    var tz = s.select_f(tir, s.fma(nz, two_c, dz), s.fma(dz, eta, s.fmul(nz, a)))
    return emit_vec3_normalize(s, tx, ty, tz)


def aaa_glass_refract_shader() -> List[UInt32]:
    """Post-denoise refraction pass over glass pixels (`group = 8 x 8`). Push[0] = render_w, [1] = render_h."""
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        enable_ray_query=True,
    )
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_meshlets = s.buffer(BIND_AAA_MESHLETS)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var b_vsm = s.buffer(BIND_AAA_VSM_TABLE)
    var b_surfcache = s.buffer(BIND_AAA_SURFCACHE)
    var b_oit = s.buffer(BIND_AAA_OIT_NODES)
    var b_clusters = s.buffer(BIND_AAA_CLUSTERS)
    var vis_samp = s.sampled_image_2d(BIND_AAA_VIS_TEX, is_uint=True)
    var vsm_samp = s.sampled_image_2d(BIND_AAA_VSM_TEX)
    var env_cube = s.sampled_image_2d(BIND_AAA_ENV_CUBE, is_cube=True)
    var brdf_lut = s.sampled_image_2d(BIND_AAA_BRDF_LUT)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var tlas_var = s.acceleration_structure(BIND_AAA_TLAS)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    s.return_if(s.logical_or(s.uge(px, w_u), s.uge(py, h_u)))

    var vis_uv4 = s.texel_fetch_u2d(vis_samp, s.uvec2(px, py), s.uint(0))
    var vis0 = s.extract_u(vis_uv4, 0)
    var vis1 = s.extract_u(vis_uv4, 1)
    s.return_if(s.ieq(s.bit_and(vis0, s.uint(0x3FFFFF)), s.uint(0)))
    var inst_id = s.bit_or(
        s.shr(vis0, s.uint(22)),
        s.shl(s.bit_and(s.shr(vis1, s.uint(8)), s.uint(0xFF)), s.uint(10)),
    )
    var w39 = s.load_word(b_instances, s.iadd(s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS))), s.uint(39)))
    s.return_if(s.ieq(s.bit_and(w39, s.uint(AAA_INSTANCE_GLASS_BIT)), s.uint(0)))
    var mat_id = s.bit_and(w39, s.uint(0xFFFF))

    # Find this material's optics in the glass table
    var n_glass = s.umin(s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_GLASS_COUNT_WORD))), s.uint(UInt32(AAA_MAX_GLASS_MATERIALS)))
    var entry = s.uvar(s.uint(0xFFFFFFFF))
    var gi_v = s.uvar(s.uint(0))
    s.begin_loop()
    var gi = s.load_u(gi_v)
    s.break_if(s.uge(gi, n_glass))
    var e_off = s.iadd(s.uint(UInt32(AAA_GLOBALS_GLASS_TABLE_WORD)), s.imul(gi, s.uint(UInt32(AAA_GLASS_ENTRY_WORDS))))
    s.begin_if(s.ieq(s.bit_and(s.load_word(b_globals, e_off), s.uint(0xFFFF)), mat_id))
    s.store(entry, e_off)
    s.end_if()
    s.store(gi_v, s.iadd(gi, s.uint(1)))
    s.end_loop()
    var e_base = s.load_u(entry)
    s.return_if(s.ieq(e_base, s.uint(0xFFFFFFFF)))
    var ior = s.nmax(s.float(1.0), s.load_float(b_globals, s.iadd(e_base, s.uint(1))))
    var tint_r = s.load_float(b_globals, s.iadd(e_base, s.uint(2)))
    var tint_g = s.load_float(b_globals, s.iadd(e_base, s.uint(3)))
    var tint_b = s.load_float(b_globals, s.iadd(e_base, s.uint(4)))
    var opacity = s.load_float(b_globals, s.iadd(e_base, s.uint(5)))
    var density = s.load_float(b_globals, s.iadd(e_base, s.uint(6)))
    var rough = s.load_float(b_globals, s.iadd(e_base, s.uint(7)))

    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var cam = emit_pixel_camera_ray(s, b_globals, px, py, fw, fh)
    var dx = cam[3]
    var dy = cam[4]
    var dz = cam[5]
    var surf = emit_visbuffer_surface(s, b_verts, b_indices, b_meshlets, b_instances, vis0, vis1, cam[0], cam[1], cam[2], dx, dy, dz)
    var wx = surf[0]
    var wy = surf[1]
    var wz = surf[2]
    var nx = surf[3]
    var ny = surf[4]
    var nz = surf[5]

    # 1. Fresnel + refraction into the body
    var cos_i = s.nclamp(s.fneg(emit_vec3_dot(s, dx, dy, dz, nx, ny, nz)), s.float(0.0), s.float(1.0))
    var r0 = s.fdiv(s.fsub(ior, s.float(1.0)), s.fadd(ior, s.float(1.0)))
    var f0 = s.fmul(r0, r0)
    var om = s.fsub(s.float(1.0), cos_i)
    var om2 = s.fmul(om, om)
    var fres = s.fma(s.fsub(s.float(1.0), f0), s.fmul(s.fmul(om2, om2), om), f0)
    var inv_ior = s.fdiv(s.float(1.0), ior)
    var t1 = _emit_refract(s, dx, dy, dz, nx, ny, nz, inv_ior)

    var cam_d = s.fsqrt(s.fma(s.fsub(wx, cam[0]), s.fsub(wx, cam[0]), s.fma(s.fsub(wy, cam[1]), s.fsub(wy, cam[1]), s.fmul(s.fsub(wz, cam[2]), s.fsub(wz, cam[2])))))
    var eps = s.fma(cam_d, s.float(0.0004), s.float(0.0015))

    # 2. Where does the refracted ray leave the body? (glass-only trace from just inside the surface)
    var ex = s.fvar(s.fsub(wx, s.fmul(nx, eps)))
    var ey = s.fvar(s.fsub(wy, s.fmul(ny, eps)))
    var ez = s.fvar(s.fsub(wz, s.fmul(nz, eps)))
    var t2x = s.fvar(dx)
    var t2y = s.fvar(dy)
    var t2z = s.fvar(dz)
    var path_l = s.fvar(s.float(0.0))
    var exit_distance = s.fvar(s.float(0.0))
    var rq = s.ray_query_var()
    s.ray_query_init(rq, tlas_var, s.uint(RAY_FLAG_OPAQUE_KHR), s.uint(AAA_RT_MASK_GLASS), s.vec3(s.load_f(ex), s.load_f(ey), s.load_f(ez)), s.float(0.0005), s.vec3(t1[0], t1[1], t1[2]), s.float(50.0))
    s.begin_loop()
    s.break_if(s.logical_not(s.ray_query_proceed(rq)))
    s.end_loop()
    s.begin_if(s.ine(s.ray_query_committed_type(rq), s.uint(0)))
    var t_hit = s.ray_query_committed_t(rq)
    # An inclusion can interrupt the refracted ray before it reaches the back
    # surface. Honor alpha cutouts with the same candidate test as final shading.
    var interior = s.ray_query_var()
    s.ray_query_init(
        interior, tlas_var, s.uint(RAY_FLAG_NONE_KHR), s.uint(AAA_RT_MASK_OPAQUE),
        s.vec3(s.load_f(ex), s.load_f(ey), s.load_f(ez)), s.float(0.0005),
        s.vec3(t1[0], t1[1], t1[2]), t_hit,
    )
    _emit_rt_candidate_alpha_loop(s, interior, b_verts, b_indices, b_instances, b_materials, bindless_arr)
    s.begin_if(s.ine(s.ray_query_committed_type(interior), s.uint(0)))
    s.store(t2x, t1[0])
    s.store(t2y, t1[1])
    s.store(t2z, t1[2])
    s.store(path_l, s.ray_query_committed_t(interior))
    s.begin_else()
    var h_inst = s.ray_query_committed_instance_id(rq)
    var h_prim = s.ray_query_committed_prim_index(rq)
    var h_bary = s.ray_query_committed_barycentrics(rq)
    var hb1 = s.extract_f(h_bary, 0)
    var hb2 = s.extract_f(h_bary, 1)
    var hb0 = s.fsub(s.fsub(s.float(1.0), hb1), hb2)
    var h_ibase = s.imul(h_inst, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var h_ioff = s.iadd(s.load_word(b_instances, s.iadd(h_ibase, s.uint(38))), s.imul(h_prim, s.uint(3)))
    var hv0 = s.imul(s.load_word(b_indices, h_ioff), s.uint(12))
    var hv1 = s.imul(s.load_word(b_indices, s.iadd(h_ioff, s.uint(1))), s.uint(12))
    var hv2 = s.imul(s.load_word(b_indices, s.iadd(h_ioff, s.uint(2))), s.uint(12))
    var hlx = s.fma(s.load_float(b_verts, s.iadd(hv0, s.uint(3))), hb0, s.fma(s.load_float(b_verts, s.iadd(hv1, s.uint(3))), hb1, s.fmul(s.load_float(b_verts, s.iadd(hv2, s.uint(3))), hb2)))
    var hly = s.fma(s.load_float(b_verts, s.iadd(hv0, s.uint(4))), hb0, s.fma(s.load_float(b_verts, s.iadd(hv1, s.uint(4))), hb1, s.fmul(s.load_float(b_verts, s.iadd(hv2, s.uint(4))), hb2)))
    var hlz = s.fma(s.load_float(b_verts, s.iadd(hv0, s.uint(5))), hb0, s.fma(s.load_float(b_verts, s.iadd(hv1, s.uint(5))), hb1, s.fmul(s.load_float(b_verts, s.iadd(hv2, s.uint(5))), hb2)))
    var hn_raw = emit_mat4_mul_dir(s, b_instances, h_ibase, hlx, hly, hlz)
    var hn = emit_vec3_normalize(s, hn_raw[0], hn_raw[1], hn_raw[2])
    # Normal facing the ray (pointing back into the body)
    var hflip = s.select_f(s.fgt(emit_vec3_dot(s, hn[0], hn[1], hn[2], t1[0], t1[1], t1[2]), s.float(0.0)), s.float(-1.0), s.float(1.0))
    var inx = s.fmul(hn[0], hflip)
    var iny = s.fmul(hn[1], hflip)
    var inz = s.fmul(hn[2], hflip)
    var t2 = _emit_refract(s, t1[0], t1[1], t1[2], inx, iny, inz, ior)
    var hx = s.fma(t1[0], t_hit, s.load_f(ex))
    var hy = s.fma(t1[1], t_hit, s.load_f(ey))
    var hz = s.fma(t1[2], t_hit, s.load_f(ez))
    # Leave on the far side (opposite the inward-facing normal); a reflected ray stays inside, so step back in
    var out_side = s.select_f(s.flt(emit_vec3_dot(s, t2[0], t2[1], t2[2], inx, iny, inz), s.float(0.0)), s.float(-1.0), s.float(1.0))
    s.store(ex, s.fma(inx, s.fmul(eps, out_side), hx))
    s.store(ey, s.fma(iny, s.fmul(eps, out_side), hy))
    s.store(ez, s.fma(inz, s.fmul(eps, out_side), hz))
    s.store(t2x, t2[0])
    s.store(t2y, t2[1])
    s.store(t2z, t2[2])
    s.store(path_l, t_hit)
    s.store(exit_distance, t_hit)
    s.end_if()
    s.end_if()

    # 3. What the light that leaves the glass sees: RT-shaded scene, or the sky
    var bx = s.load_f(t2x)
    var by = s.load_f(t2y)
    var bz = s.load_f(t2z)
    var ibl_int = s.load_float(b_globals, s.uint(55))
    var max_env_mip = s.load_float(b_globals, s.uint(103))
    var env = s.sample_cube_lod(env_cube, s.vec3(bx, by, bz), s.fmul(s.nclamp(rough, s.float(0.0), s.float(1.0)), max_env_mip))
    var pref_bg_r = s.fmul(s.extract_f(env, 0), ibl_int)
    var pref_bg_g = s.fmul(s.extract_f(env, 1), ibl_int)
    var pref_bg_b = s.fmul(s.extract_f(env, 2), ibl_int)
    var bg = emit_rt_textured_hit_shade(
        s,
        tlas_var,
        b_verts,
        b_indices,
        b_instances,
        b_materials,
        b_globals,
        b_vsm,
        b_surfcache,
        b_clusters,
        vsm_samp,
        env_cube,
        bindless_arr,
        s.load_f(ex), s.load_f(ey), s.load_f(ez),
        bx, by, bz,
        s.float(0.0005), s.float(300.0),
        s.fadd(cam_d, s.load_f(exit_distance)), s.fmul(rough, rough),
        pref_bg_r, pref_bg_g, pref_bg_b,
        cull_mask=AAA_RT_MASK_OPAQUE,
        prefer_rt_sun_shadow=True,
    )
    var bg_r = s.fvar(bg[0])
    var bg_g = s.fvar(bg[1])
    var bg_b = s.fvar(bg[2])
    s.begin_if(s.ieq(bg[3], s.uint(0)))
    var bg_sky = emit_sota_sky_and_clouds_for_ray_spv(
        s,
        b_globals,
        b_hist,
        env_cube,
        bindless_arr,
        s.load_f(ex), s.load_f(ey), s.load_f(ez),
        bx, by, bz,
        fh,
        pref_bg_r, pref_bg_g, pref_bg_b,
        rough,
        cloud_steps=8,
    )
    s.store(bg_r, bg_sky[0])
    s.store(bg_g, bg_sky[1])
    s.store(bg_b, bg_sky[2])
    s.end_if()

    # 4. Beer-Lambert absorption along the inside path (a thin sheet tints once)
    var thick = s.fmul(s.load_f(path_l), density)
    var thin = s.fle(thick, s.float(1e-5))
    var tr_r = s.select_f(thin, tint_r, s.exp2(s.fmul(s.log2(s.nmax(tint_r, s.float(1e-3))), thick)))
    var tr_g = s.select_f(thin, tint_g, s.exp2(s.fmul(s.log2(s.nmax(tint_g, s.float(1e-3))), thick)))
    var tr_b = s.select_f(thin, tint_b, s.exp2(s.fmul(s.log2(s.nmax(tint_b, s.float(1e-3))), thick)))
    var k_t = s.fmul(s.fsub(s.float(1.0), fres), s.fsub(s.float(1.0), s.nclamp(opacity, s.float(0.0), s.float(1.0))))

    var pix = s.iadd(s.imul(py, w_u), px)
    var o = s.imul(pix, s.uint(8))
    var hdr_r = s.fvar(s.load_float(b_hdr, o))
    var hdr_g = s.fvar(s.load_float(b_hdr, s.iadd(o, s.uint(1))))
    var hdr_b = s.fvar(s.load_float(b_hdr, s.iadd(o, s.uint(2))))

    # 4b. Front-face Fresnel reflection miss upgrade: replace `env_cube * ibl_int` with live 3D clouds + HDRI
    var coverage = s.load_float(b_globals, s.uint(156))
    var hdri_flags_g = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_HDRI_WORD)))
    var hdri_active_g = s.ine(s.bit_and(hdri_flags_g, s.uint(AAA_HDRI_FLAG_ACTIVE)), s.uint(0))
    var vx = s.fneg(dx)
    var vy = s.fneg(dy)
    var vz = s.fneg(dz)
    var ndotv = s.nmax(s.float(1e-3), emit_vec3_dot(s, nx, ny, nz, vx, vy, vz))
    var two_nv = s.fmul(s.float(2.0), ndotv)
    var r_refl = emit_vec3_normalize(
        s,
        s.fsub(s.fmul(nx, two_nv), vx),
        s.fsub(s.fmul(ny, two_nv), vy),
        s.fsub(s.fmul(nz, two_nv), vz),
    )
    var want_front_refl = s.logical_and(
        s.logical_and(
            s.logical_or(s.fgt(coverage, s.float(0.01)), hdri_active_g),
            s.flt(rough, s.float(0.35)),
        ),
        s.logical_or(s.fgt(r_refl[1], s.float(0.005)), hdri_active_g),
    )
    s.begin_if(want_front_refl)
    var vis_refl = emit_rt_shadow_query(
        s,
        tlas_var,
        wx, wy, wz,
        nx, ny, nz,
        r_refl[0], r_refl[1], r_refl[2],
        s.float(260.0),
        b_verts, b_indices, b_instances, b_materials, bindless_arr,
    )
    s.begin_if(s.fgt(vis_refl, s.float(0.5)))
    var env_front = s.sample_cube_lod(
        env_cube,
        s.vec3(r_refl[0], r_refl[1], r_refl[2]),
        s.fmul(s.nclamp(rough, s.float(0.0), s.float(1.0)), max_env_mip),
    )
    var pref_fr_r = s.fmul(s.extract_f(env_front, 0), ibl_int)
    var pref_fr_g = s.fmul(s.extract_f(env_front, 1), ibl_int)
    var pref_fr_b = s.fmul(s.extract_f(env_front, 2), ibl_int)
    var live_refl = emit_sota_sky_and_clouds_for_ray_spv(
        s,
        b_globals,
        b_hist,
        env_cube,
        bindless_arr,
        wx, wy, wz,
        r_refl[0], r_refl[1], r_refl[2],
        fh,
        pref_fr_r, pref_fr_g, pref_fr_b,
        rough,
        cloud_steps=6,
    )
    var lut_uv = s.vec2(s.nclamp(ndotv, s.float(0.01), s.float(0.99)), s.nclamp(rough, s.float(0.01), s.float(0.99)))
    var lut_s = s.sample_2d_lod(brdf_lut, lut_uv, s.float(0.0))
    var lut_a = s.extract_f(lut_s, 0)
    var lut_b = s.extract_f(lut_s, 1)
    var e_ss = s.nclamp(s.fadd(lut_a, lut_b), s.float(0.02), s.float(1.0))
    var om_ess = s.fsub(s.float(1.0), e_ss)
    var f0_g = s.float(0.04)
    var fss = s.fma(f0_g, lut_a, lut_b)
    var favg = s.float(0.04 + (1.0 - 0.04) / 21.0)
    var spec_weight = s.fma(
        s.fdiv(s.fmul(fss, favg), s.nmax(s.float(1e-4), s.fsub(s.float(1.0), s.fmul(favg, om_ess)))),
        om_ess,
        fss,
    )
    s.store(hdr_r, s.nmax(s.float(0.0), s.fma(spec_weight, s.fsub(live_refl[0], pref_fr_r), s.load_f(hdr_r))))
    s.store(hdr_g, s.nmax(s.float(0.0), s.fma(spec_weight, s.fsub(live_refl[1], pref_fr_g), s.load_f(hdr_g))))
    s.store(hdr_b, s.nmax(s.float(0.0), s.fma(spec_weight, s.fsub(live_refl[2], pref_fr_b), s.load_f(hdr_b))))
    s.end_if()
    s.end_if()

    s.store_float(b_hdr, o, s.fma(s.fmul(s.load_f(bg_r), tr_r), k_t, s.load_f(hdr_r)))
    s.store_float(b_hdr, s.iadd(o, s.uint(1)), s.fma(s.fmul(s.load_f(bg_g), tr_g), k_t, s.load_f(hdr_g)))
    s.store_float(b_hdr, s.iadd(o, s.uint(2)), s.fma(s.fmul(s.load_f(bg_b), tr_b), k_t, s.load_f(hdr_b)))

    # Non-destructive monotonic `max` reactive mask merge for `FlintTSR v4` (#013)
    var rt_react_slot = s.iadd(s.uint(UInt32(AAA_OIT_REACTIVE_BASE_WORDS)), pix)
    var rt_react_w = s.nclamp(s.fma(s.fsub(s.float(1.0), opacity), s.float(0.45), s.fmul(fres, s.float(0.35))), s.float(0.15), s.float(0.75))
    var rt_prev_react = s.load_float(b_oit, rt_react_slot)
    s.store_float(b_oit, rt_react_slot, s.nmax(rt_prev_react, rt_react_w))

    # 5. Static-world motion vector: TSR reprojects the refracted background, not the (spinning) surface
    var jit_x = s.load_float(b_globals, s.uint(101))
    var jit_y = s.load_float(b_globals, s.uint(102))
    var cur_u = s.fdiv(s.fsub(s.fadd(s.float_from_uint(px), s.float(0.5)), s.fmul(jit_x, s.fmul(fw, s.float(0.5)))), fw)
    var cur_v = s.fdiv(s.fadd(s.fadd(s.float_from_uint(py), s.float(0.5)), s.fmul(jit_y, s.fmul(fh, s.float(0.5)))), fh)
    var p_clip = emit_mat4_mul_point(s, b_globals, s.uint(16), wx, wy, wz)
    var inv_pw = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), p_clip[3]))
    s.store_float(b_hdr, s.iadd(o, s.uint(4)), s.fsub(cur_u, s.fma(s.fmul(p_clip[0], inv_pw), s.float(0.5), s.float(0.5))))
    s.store_float(b_hdr, s.iadd(o, s.uint(5)), s.fsub(cur_v, s.fma(s.fneg(s.fmul(p_clip[1], inv_pw)), s.float(0.5), s.float(0.5))))
    return s.finish()


# ============================================================================
# Flint v6: HZB Screen-Space Refraction Fallback (Non-RT) & Multi-Layer Glass/Water
# ============================================================================

@fieldwise_init
struct AaaGlassLayerSample(Copyable, ImplicitlyCopyable, Movable):
    """One optical interface (glass or water) for multi-layer K-buffer refraction & absorption."""
    var depth: Float32
    var ior: Float32
    var tint: Vec3
    var reflection_rgb: Vec3
    var opacity: Float32
    var thickness: Float32
    var density: Float32
    var is_water: Bool


def compose_multi_layer_glass_water_cpu(
    layers: List[AaaGlassLayerSample],
    bg_rgb: Vec3,
    cos_theta: Float32 = 0.7,
) -> Tuple[Vec3, Float32]:
    """Composites arbitrary stacked glass/water layers (glass behind glass, glass over water)
    using Beer-Lambert optical absorption, Schlick Fresnel, and `KBuffer4Pixel` depth sorting."""
    var kb = KBuffer4Pixel()
    var c = max(Float32(0.0), min(Float32(1.0), cos_theta))
    var omc = Float32(1.0) - c
    var f_pow = omc * omc * omc * omc * omc
    for i in range(len(layers)):
        ref ly = layers[i]
        var f0_num = (ly.ior - Float32(1.0)) / max(Float32(1.0), ly.ior + Float32(1.0))
        var f0 = f0_num * f0_num
        var fresnel = f0 + (Float32(1.0) - f0) * f_pow
        var absorb = exp(-ly.density * max(Float32(0.0), ly.thickness))
        var eff_alpha = max(Float32(0.02), min(Float32(0.98), fresnel + (Float32(1.0) - fresnel) * (Float32(1.0) - absorb * (Float32(1.0) - ly.opacity))))
        var layer_r = ly.reflection_rgb.x * fresnel + ly.tint.x * (Float32(1.0) - fresnel) * (Float32(1.0) - absorb * Float32(0.5))
        var layer_g = ly.reflection_rgb.y * fresnel + ly.tint.y * (Float32(1.0) - fresnel) * (Float32(1.0) - absorb * Float32(0.5))
        var layer_b = ly.reflection_rgb.z * fresnel + ly.tint.z * (Float32(1.0) - fresnel) * (Float32(1.0) - absorb * Float32(0.5))
        var kind = KBUF_LAYER_WATER if ly.is_water else KBUF_LAYER_GLASS
        kb.insert(KBufferNode(ly.depth, layer_r, layer_g, layer_b, eff_alpha, ly.ior, kind))
    var comp = kb.composite_over_opaque(bg_rgb.x, bg_rgb.y, bg_rgb.z)
    return (Vec3(comp[0], comp[1], comp[2]), comp[3])


def aaa_glass_hzb_ssr_refract_shader() -> List[UInt32]:
    """Non-RT HZB mip-pyramid screen-space refraction + SSR reflection shader for glass on unified
    `BIND_AAA_*` / `AAA_PUSH_WORDS` descriptor layout.
    Decodes octahedral surface normals via `emit_oct_decode_normal_spv`, runs an 8-step hierarchical
    HZB mip-pyramid march (`BIND_AAA_DEPTH_TEX`, coarse mip 2 -> refined mip 0) along the Snell-refracted
    ray with foreground depth rejection, and blends Beer-Lambert tinted refraction + Schlick Fresnel SSR.
    Bindings:
      `BIND_AAA_HDR_OUT`      = hdr_in_out (`8` f32 words/pixel: `[0..2]=rgb, [3]=z_depth, [6..7]=oct_normal`)
      `BIND_AAA_POST_SCRATCH` = glass_mask at `push[3]` (`4` f32 words/pixel: `[0]=ior, [1]=opacity, [2]=tint, [3]=thickness`)
      `BIND_AAA_DEPTH_TEX`    = Reverse-Z Hi-Z mip pyramid (`sampler2D`)
    Push[0] = width, Push[1] = height, Push[2] = refract_px_scale_bits, Push[3] = mask_word_off,
    Push[4] = scene_copy_word_off (in `BIND_AAA_POST_SCRATCH`, 0 = fallback to `BIND_AAA_HDR_OUT`).
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_oit = s.buffer(BIND_AAA_OIT_NODES)
    var b_mask = s.buffer(BIND_AAA_POST_SCRATCH)
    var vis_samp = s.sampled_image_2d(BIND_AAA_VIS_TEX, is_uint=True)
    var hiz_tex = s.sampled_image_2d(BIND_AAA_DEPTH_TEX)
    var env_cube = s.sampled_image_2d(BIND_AAA_ENV_CUBE, is_cube=True)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w = s.push_word(0)
    var h = s.push_word(1)
    var px_scale = s.nmax(s.float(2.0), s.push_float(2))
    var mask_off = s.push_word(3)
    var scene_copy_off = s.push_word(4)
    var use_scene_copy = s.ine(scene_copy_off, s.uint(0))
    s.return_if(s.logical_or(s.uge(px, w), s.uge(py, h)))

    var pix = s.iadd(s.imul(py, w), px)
    var ior_v = s.fvar(s.float(0.0))
    var opacity_v = s.fvar(s.float(0.0))
    var tint_r_v = s.fvar(s.float(0.9))
    var tint_g_v = s.fvar(s.float(0.9))
    var tint_b_v = s.fvar(s.float(0.9))
    var thick_v = s.fvar(s.float(0.25))
    s.begin_if(s.ieq(mask_off, s.uint(0xFFFFFFFF)))
    # Live VisBuffer glass pixel identification via `BIND_AAA_VIS_TEX` + `b_globals` glass table
    var vis_uv4 = s.texel_fetch_u2d(vis_samp, s.uvec2(px, py), s.uint(0))
    var vis0 = s.extract_u(vis_uv4, 0)
    var vis1 = s.extract_u(vis_uv4, 1)
    s.begin_if(s.ine(s.bit_and(vis0, s.uint(0x3FFFFF)), s.uint(0)))
    var inst_id = s.bit_or(
        s.shr(vis0, s.uint(22)),
        s.shl(s.bit_and(s.shr(vis1, s.uint(8)), s.uint(0xFF)), s.uint(10)),
    )
    var w39 = s.load_word(b_instances, s.iadd(s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS))), s.uint(39)))
    s.begin_if(s.ine(s.bit_and(w39, s.uint(AAA_INSTANCE_GLASS_BIT)), s.uint(0)))
    var mat_id = s.bit_and(w39, s.uint(0xFFFF))
    var n_glass = s.umin(
        s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_GLASS_COUNT_WORD))),
        s.uint(UInt32(AAA_MAX_GLASS_MATERIALS)),
    )
    var gi_v = s.uvar(s.uint(0))
    s.begin_loop()
    var gi = s.load_u(gi_v)
    s.break_if(s.uge(gi, n_glass))
    var e_off = s.iadd(s.uint(UInt32(AAA_GLOBALS_GLASS_TABLE_WORD)), s.imul(gi, s.uint(UInt32(AAA_GLASS_ENTRY_WORDS))))
    s.begin_if(s.ieq(s.bit_and(s.load_word(b_globals, e_off), s.uint(0xFFFF)), mat_id))
    s.store(ior_v, s.nmax(s.float(1.01), s.load_float(b_globals, s.iadd(e_off, s.uint(1)))))
    s.store(tint_r_v, s.nclamp(s.load_float(b_globals, s.iadd(e_off, s.uint(2))), s.float(0.05), s.float(1.0)))
    s.store(tint_g_v, s.nclamp(s.load_float(b_globals, s.iadd(e_off, s.uint(3))), s.float(0.05), s.float(1.0)))
    s.store(tint_b_v, s.nclamp(s.load_float(b_globals, s.iadd(e_off, s.uint(4))), s.float(0.05), s.float(1.0)))
    s.store(opacity_v, s.nclamp(s.load_float(b_globals, s.iadd(e_off, s.uint(5))), s.float(0.0), s.float(1.0)))
    s.store(thick_v, s.nmax(s.float(0.05), s.load_float(b_globals, s.iadd(e_off, s.uint(6)))))
    s.end_if()
    s.store(gi_v, s.iadd(gi, s.uint(1)))
    s.end_loop()
    s.end_if()
    s.end_if()
    s.begin_else()
    var mb = s.iadd(mask_off, s.imul(pix, s.uint(4)))
    s.store(ior_v, s.load_float(b_mask, mb))
    s.store(opacity_v, s.nclamp(s.load_float(b_mask, s.iadd(mb, s.uint(1))), s.float(0.0), s.float(1.0)))
    var m_tint = s.nclamp(s.load_float(b_mask, s.iadd(mb, s.uint(2))), s.float(0.05), s.float(1.0))
    s.store(tint_r_v, m_tint)
    s.store(tint_g_v, m_tint)
    s.store(tint_b_v, m_tint)
    s.store(thick_v, s.nmax(s.float(0.05), s.load_float(b_mask, s.iadd(mb, s.uint(3)))))
    s.end_if()

    var ior = s.load_f(ior_v)
    s.return_if(s.flt(ior, s.float(1.01)))
    var opacity = s.load_f(opacity_v)
    var tint_r = s.load_f(tint_r_v)
    var tint_g = s.load_f(tint_g_v)
    var tint_b = s.load_f(tint_b_v)
    var thick = s.load_f(thick_v)
    var hb = s.imul(pix, s.uint(8))
    var z_glass = s.load_float(b_hdr, s.iadd(hb, s.uint(3)))
    var oct_x = s.load_float(b_hdr, s.iadd(hb, s.uint(6)))
    var oct_y = s.load_float(b_hdr, s.iadd(hb, s.uint(7)))
    var n_dec = emit_oct_decode_normal_spv(s, oct_x, oct_y)
    var wn_x = n_dec[0]
    var wn_y = n_dec[1]
    var wn_z = n_dec[2]

    # Transform world-space normal into camera view space for accurate screen-space refraction & SSR
    var fwd_x0 = s.load_float(b_globals, s.uint(36))
    var fwd_y0 = s.load_float(b_globals, s.uint(37))
    var fwd_z0 = s.load_float(b_globals, s.uint(38))
    var rgt_x0 = s.load_float(b_globals, s.uint(40))
    var rgt_y0 = s.load_float(b_globals, s.uint(41))
    var rgt_z0 = s.load_float(b_globals, s.uint(42))
    var up_x0 = s.load_float(b_globals, s.uint(44))
    var up_y0 = s.load_float(b_globals, s.uint(45))
    var up_z0 = s.load_float(b_globals, s.uint(46))
    var nx = emit_vec3_dot(s, wn_x, wn_y, wn_z, rgt_x0, rgt_y0, rgt_z0)
    var ny = s.fneg(emit_vec3_dot(s, wn_x, wn_y, wn_z, up_x0, up_y0, up_z0))
    var nz = s.nmax(s.float(0.05), s.fabs(emit_vec3_dot(s, wn_x, wn_y, wn_z, fwd_x0, fwd_y0, fwd_z0)))

    var fw = s.float_from_uint(w)
    var fh = s.float_from_uint(h)
    var inv_w = s.fdiv(s.float(1.0), fw)
    var inv_h = s.fdiv(s.float(1.0), fh)
    var u0 = s.fmul(s.fadd(s.float_from_uint(px), s.float(0.5)), inv_w)
    var v0 = s.fmul(s.fadd(s.float_from_uint(py), s.float(0.5)), inv_h)
    var z_rev_start = s.extract_f(s.sample_2d_lod(hiz_tex, s.vec2(u0, v0), s.float(0.0)), 0)

    # Hierarchical HZB mip-pyramid march along refracted direction (coarse mip 2 -> fine mip 0)
    var bend = s.fmul(s.fsub(s.float(1.0), s.fdiv(s.float(1.0), ior)), s.fmul(px_scale, thick))
    var du_step = s.fmul(s.fmul(nx, bend), s.fmul(inv_w, s.float(0.125)))
    var dv_step = s.fmul(s.fmul(ny, bend), s.fmul(inv_h, s.float(0.125)))
    var cur_u = s.fvar(u0)
    var cur_v = s.fvar(v0)
    var best_u = s.fvar(u0)
    var best_v = s.fvar(v0)
    var cur_mip = s.fvar(s.float(2.0))
    var found_bg = s.uvar(s.uint(0))
    var step_i = s.uvar(s.uint(0))
    s.begin_loop()
    var si = s.load_u(step_i)
    s.break_if(s.uge(si, s.uint(8)))
    var m_cur = s.load_f(cur_mip)
    var step_mul = s.exp2(m_cur)
    var nu = s.nclamp(s.fma(du_step, step_mul, s.load_f(cur_u)), s.float(0.001), s.float(0.999))
    var nv = s.nclamp(s.fma(dv_step, step_mul, s.load_f(cur_v)), s.float(0.001), s.float(0.999))
    var hiz_d = s.extract_f(s.sample_2d_lod(hiz_tex, s.vec2(nu, nv), m_cur), 0)
    # Reverse-Z: background behind glass has smaller depth value (`hiz_d <= z_rev_start`)
    var is_behind = s.fle(hiz_d, s.fadd(z_rev_start, s.float(1e-4)))
    s.begin_if(is_behind)
    s.store(best_u, nu)
    s.store(best_v, nv)
    s.store(found_bg, s.uint(1))
    s.store(cur_mip, s.nmax(s.float(0.0), s.fsub(m_cur, s.float(1.0))))
    s.begin_else()
    s.store(cur_mip, s.nmin(s.float(3.0), s.fadd(m_cur, s.float(0.5))))
    s.end_if()
    s.store(cur_u, nu)
    s.store(cur_v, nv)
    s.store(step_i, s.iadd(si, s.uint(1)))
    s.end_loop()

    var sx = s.umin(s.isub(w, s.uint(1)), s.uint_from_float(s.fmul(s.load_f(best_u), fw)))
    var sy = s.umin(s.isub(h, s.uint(1)), s.uint_from_float(s.fmul(s.load_f(best_v), fh)))
    var spix = s.iadd(s.imul(sy, w), sx)
    var shb = s.imul(spix, s.uint(8))
    var z_sample = s.fvar(s.float(0.0))
    var bg_r = s.fvar(s.float(0.0))
    var bg_g = s.fvar(s.float(0.0))
    var bg_b = s.fvar(s.float(0.0))
    var cur_r = s.fvar(s.float(0.0))
    var cur_g = s.fvar(s.float(0.0))
    var cur_b = s.fvar(s.float(0.0))

    s.begin_if(use_scene_copy)
    # Race-free reads from copied scene snapshot in `BIND_AAA_POST_SCRATCH[scene_copy_off]`
    var c_shb = s.iadd(scene_copy_off, shb)
    var c_hb = s.iadd(scene_copy_off, hb)
    var zs_c = s.load_float(b_mask, s.iadd(c_shb, s.uint(3)))
    var use_ref_c = s.logical_and(s.ine(s.load_u(found_bg), s.uint(0)), s.fge(zs_c, z_glass))
    var src_c = s.select_u(use_ref_c, c_shb, c_hb)
    s.store(z_sample, zs_c)
    s.store(bg_r, s.load_float(b_mask, src_c))
    s.store(bg_g, s.load_float(b_mask, s.iadd(src_c, s.uint(1))))
    s.store(bg_b, s.load_float(b_mask, s.iadd(src_c, s.uint(2))))
    s.store(cur_r, s.load_float(b_mask, c_hb))
    s.store(cur_g, s.load_float(b_mask, s.iadd(c_hb, s.uint(1))))
    s.store(cur_b, s.load_float(b_mask, s.iadd(c_hb, s.uint(2))))
    s.begin_else()
    var zs_h = s.load_float(b_hdr, s.iadd(shb, s.uint(3)))
    var use_ref_h = s.logical_and(s.ine(s.load_u(found_bg), s.uint(0)), s.fge(zs_h, z_glass))
    var src_h = s.select_u(use_ref_h, shb, hb)
    s.store(z_sample, zs_h)
    s.store(bg_r, s.load_float(b_hdr, src_h))
    s.store(bg_g, s.load_float(b_hdr, s.iadd(src_h, s.uint(1))))
    s.store(bg_b, s.load_float(b_hdr, s.iadd(src_h, s.uint(2))))
    s.store(cur_r, s.load_float(b_hdr, hb))
    s.store(cur_g, s.load_float(b_hdr, s.iadd(hb, s.uint(1))))
    s.store(cur_b, s.load_float(b_hdr, s.iadd(hb, s.uint(2))))
    s.end_if()
    _ = s.load_f(z_sample)

    # Schlick Fresnel + RGB Beer-Lambert path transmittance through glass thickness
    var f0_r = s.fdiv(s.fsub(ior, s.float(1.0)), s.fadd(ior, s.float(1.0)))
    var f0 = s.fmul(f0_r, f0_r)
    var om = s.fsub(s.float(1.0), nz)
    var om2 = s.fmul(om, om)
    var fres = s.fma(s.fsub(s.float(1.0), f0), s.fmul(s.fmul(om2, om2), om), f0)
    var neg_th = s.fneg(thick)
    var absorb_r = s.exp2(s.fmul(neg_th, s.fmul(s.fsub(s.float(1.0), tint_r), s.float(1.442695))))
    var absorb_g = s.exp2(s.fmul(neg_th, s.fmul(s.fsub(s.float(1.0), tint_g), s.float(1.442695))))
    var absorb_b = s.exp2(s.fmul(neg_th, s.fmul(s.fsub(s.float(1.0), tint_b), s.float(1.442695))))
    var tr_base = s.fmul(s.fsub(s.float(1.0), opacity), s.fsub(s.float(1.0), fres))
    var tr_r = s.fmul(tr_base, absorb_r)
    var tr_g = s.fmul(tr_base, absorb_g)
    var tr_b = s.fmul(tr_base, absorb_b)

    # 6-step HZB screen-space reflection (SSR) along mirror-reflected view-space tangent
    var ssr_du = s.fmul(s.fneg(nx), s.fmul(px_scale, s.fmul(inv_w, s.float(0.35))))
    var ssr_dv = s.fmul(s.fneg(ny), s.fmul(px_scale, s.fmul(inv_h, s.float(0.35))))
    var ssr_u = s.fvar(u0)
    var ssr_v = s.fvar(v0)
    var ssr_hit = s.uvar(s.uint(0))
    var ssr_i = s.uvar(s.uint(0))
    s.begin_loop()
    var r_si = s.load_u(ssr_i)
    s.break_if(s.uge(r_si, s.uint(6)))
    var r_t = s.fadd(s.float_from_uint(r_si), s.float(1.0))
    var ru = s.nclamp(s.fma(ssr_du, r_t, u0), s.float(0.002), s.float(0.998))
    var rv = s.nclamp(s.fma(ssr_dv, r_t, v0), s.float(0.002), s.float(0.998))
    var rd_hiz = s.extract_f(s.sample_2d_lod(hiz_tex, s.vec2(ru, rv), s.float(1.0)), 0)
    s.begin_if(s.logical_and(s.ieq(s.load_u(ssr_hit), s.uint(0)), s.fgt(rd_hiz, s.float(1e-5))))
    s.store(ssr_u, ru)
    s.store(ssr_v, rv)
    s.store(ssr_hit, s.uint(1))
    s.end_if()
    s.store(ssr_i, s.iadd(r_si, s.uint(1)))
    s.end_loop()

    var ssr_r = s.fvar(s.float(0.0))
    var ssr_g = s.fvar(s.float(0.0))
    var ssr_b = s.fvar(s.float(0.0))
    var ssr_cov = s.fvar(s.float(0.0))
    s.begin_if(s.logical_and(use_scene_copy, s.ine(s.load_u(ssr_hit), s.uint(0))))
    var rx_p = s.umin(s.isub(w, s.uint(1)), s.uint_from_float(s.fmul(s.load_f(ssr_u), fw)))
    var ry_p = s.umin(s.isub(h, s.uint(1)), s.uint_from_float(s.fmul(s.load_f(ssr_v), fh)))
    var r_off = s.iadd(scene_copy_off, s.imul(s.iadd(s.imul(ry_p, w), rx_p), s.uint(8)))
    var edge_u = s.nmin(s.load_f(ssr_u), s.fsub(s.float(1.0), s.load_f(ssr_u)))
    var edge_v = s.nmin(s.load_f(ssr_v), s.fsub(s.float(1.0), s.load_f(ssr_v)))
    var edge_fade = s.nclamp(s.fmul(s.nmin(edge_u, edge_v), s.float(10.0)), s.float(0.0), s.float(1.0))
    var ssr_fade = s.fmul(fres, edge_fade)
    s.store(ssr_cov, edge_fade)
    s.store(ssr_r, s.fmul(s.load_float(b_mask, r_off), ssr_fade))
    s.store(ssr_g, s.fmul(s.load_float(b_mask, s.iadd(r_off, s.uint(1))), ssr_fade))
    s.store(ssr_b, s.fmul(s.load_float(b_mask, s.iadd(r_off, s.uint(2))), ssr_fade))
    s.end_if()

    # Env-cube reflection miss fallback when SSR misses or fades near screen borders
    var env_miss_w = s.fmul(fres, s.fsub(s.float(1.0), s.load_f(ssr_cov)))
    var refl_ndc_x = s.fsub(s.fmul(u0, s.float(2.0)), s.float(1.0))
    var refl_ndc_y = s.fsub(s.float(1.0), s.fmul(v0, s.float(2.0)))
    var refl_cam = emit_camera_ray(s, b_globals, refl_ndc_x, refl_ndc_y)
    var rcd = refl_cam.direction
    var two_dn = s.fmul(s.float(2.0), emit_vec3_dot(s, rcd[0], rcd[1], rcd[2], wn_x, wn_y, wn_z))
    var rvec_x = s.fsub(rcd[0], s.fmul(two_dn, wn_x))
    var rvec_y = s.fsub(rcd[1], s.fmul(two_dn, wn_y))
    var rvec_z = s.fsub(rcd[2], s.fmul(two_dn, wn_z))
    var env_s = s.sample_cube_lod(env_cube, s.vec3(rvec_x, rvec_y, rvec_z), s.float(1.0))
    var fin_ssr_r = s.fma(s.extract_f(env_s, 0), env_miss_w, s.load_f(ssr_r))
    var fin_ssr_g = s.fma(s.extract_f(env_s, 1), env_miss_w, s.load_f(ssr_g))
    var fin_ssr_b = s.fma(s.extract_f(env_s, 2), env_miss_w, s.load_f(ssr_b))

    s.store_float(b_hdr, hb, s.fadd(s.fma(s.load_f(bg_r), tr_r, s.load_f(cur_r)), fin_ssr_r))
    s.store_float(b_hdr, s.iadd(hb, s.uint(1)), s.fadd(s.fma(s.load_f(bg_g), tr_g, s.load_f(cur_g)), fin_ssr_g))
    s.store_float(b_hdr, s.iadd(hb, s.uint(2)), s.fadd(s.fma(s.load_f(bg_b), tr_b, s.load_f(cur_b)), fin_ssr_b))

    # Non-destructive monotonic `max` reactive mask merge for `FlintTSR v4` (#013)
    var react_slot = s.iadd(s.uint(UInt32(AAA_OIT_REACTIVE_BASE_WORDS)), pix)
    var react_w = s.nclamp(s.fma(s.fsub(s.float(1.0), opacity), s.float(0.45), s.fmul(fres, s.float(0.35))), s.float(0.15), s.float(0.75))
    var prev_react = s.load_float(b_oit, react_slot)
    s.store_float(b_oit, react_slot, s.nmax(prev_react, react_w))

    # Reconstruct world position from `z_glass` and write static-world TSR motion vectors into `b_hdr[hb+4..5]`
    s.begin_if(s.logical_and(s.fgt(z_glass, s.float(1e-4)), s.flt(z_glass, s.float(50000.0))))
    var jit_x = s.load_float(b_globals, s.uint(101))
    var jit_y = s.load_float(b_globals, s.uint(102))
    var fx0 = s.fsub(s.fadd(s.float_from_uint(px), s.float(0.5)), s.fmul(jit_x, s.fmul(fw, s.float(0.5))))
    var fy0 = s.fadd(s.fadd(s.float_from_uint(py), s.float(0.5)), s.fmul(jit_y, s.fmul(fh, s.float(0.5))))
    var mv_cur_u = s.fmul(fx0, inv_w)
    var mv_cur_v = s.fmul(fy0, inv_h)
    var ndc_x = s.fsub(s.fmul(mv_cur_u, s.float(2.0)), s.float(1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(mv_cur_v, s.float(2.0)))
    var cam_ray = emit_camera_ray(s, b_globals, ndc_x, ndc_y)
    var rorg = cam_ray.origin
    var rdir = cam_ray.direction
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var cos_fwd = s.nmax(s.float(1e-4), emit_vec3_dot(s, rdir[0], rdir[1], rdir[2], fwd_x, fwd_y, fwd_z))
    var t_ray = s.fdiv(z_glass, cos_fwd)
    var wx = s.fma(rdir[0], t_ray, rorg[0])
    var wy = s.fma(rdir[1], t_ray, rorg[1])
    var wz = s.fma(rdir[2], t_ray, rorg[2])
    var p_clip = emit_mat4_mul_point(s, b_globals, s.uint(16), wx, wy, wz)
    var inv_pw = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), p_clip[3]))
    s.store_float(b_hdr, s.iadd(hb, s.uint(4)), s.fsub(mv_cur_u, s.fma(s.fmul(p_clip[0], inv_pw), s.float(0.5), s.float(0.5))))
    s.store_float(b_hdr, s.iadd(hb, s.uint(5)), s.fsub(mv_cur_v, s.fma(s.fneg(s.fmul(p_clip[1], inv_pw)), s.float(0.5), s.float(0.5))))
    s.end_if()
    return s.finish()
