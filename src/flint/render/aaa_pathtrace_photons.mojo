"""Caustics for the path tracer: sunlight focused by glass and polished metal (`flint.render.aaa_pathtrace_photons`).

A camera path cannot find the sun through a lens: the bent direction never points at it. This pass walks the
other way. Photons leave a disc in front of every refracting or mirroring object, follow the same glass code as
camera paths, and when they land on a rough surface the camera sees they are added to that pixel (light tracing).
There is no blur radius, so the estimate converges to the exact caustic with the samples of the picture.

While it runs, glass casts a full shadow on directly visible surfaces and the photons fill it in. Surfaces seen in
a mirror, through glass or after a bounce keep the straight, tinted sunlight of the main shader.
"""
from flint.render.aaa_bsdf import emit_bsdf_eval_spv, emit_bsdf_sample_spv, emit_ggx_stretched
from flint.render.aaa_glass import AAA_INSTANCE_GLASS_BIT
from flint.render.aaa_pathtrace import (
    AAA_GLOBALS_PT_FOCUS_DIST_WORD,
    AAA_GLOBALS_PT_LENS_RADIUS_WORD,
    PT_SPLAT_SCALE,
    PtSampler,
    _pt_brushed_frame,
    _pt_build_ortho_basis,
    _pt_extras,
    _pt_glass_entry,
    _pt_glass_interface,
    _pt_rand2,
    _pt_scatter_inside,
)
from flint.render.aaa_raytracing import emit_rt_shadow_query, emit_rt_trace_and_unpack_gbuffer_hit
from flint.render.aaa_visbuffer import (
    AAA_MAX_BINDLESS,
    AAA_ORTHO_HEIGHT_WORD,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_BRDF_LUT,
    BIND_AAA_GLOBALS,
    BIND_AAA_HISTORY,
    BIND_AAA_INDICES,
    BIND_AAA_INSTANCES,
    BIND_AAA_MATERIALS,
    BIND_AAA_TLAS,
    BIND_AAA_VERTICES,
    emit_vec3_dot,
    emit_vec3_normalize,
)
from flint.render.aaa_visbuffer_shade import emit_pcg_hash_f01
from flint.render.shader_dsl import ShaderDsl
from flint.render.spirv import MODEL_GL_COMPUTE

comptime PT_PHOTON_STEPS: Int = 96  # surfaces and scattering events a photon may meet


def aaa_pathtrace_photon_shader() -> List[UInt32]:
    """One photon per invocation, `group = 8 x 8` over a square of `Push[3]` photons a side.
    Push[0]=w, Push[1]=h, Push[2]=sample_idx, Push[4]=splats (3 u32 a pixel), Push[5]=material side table,
    Push[6]=restart number, Push[7..9]=center of the objects, Push[10]=their radius (floats),
    Push[11]=1 when polished metal reflects photons, 0 when camera paths sample the sun there."""
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS, enable_bindless=True, enable_ray_query=True, ir_only=False
    )
    ref s = dsl.raw_module()[]
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var brdf_lut = s.sampled_image_2d(BIND_AAA_BRDF_LUT)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var tlas_var = s.acceleration_structure(BIND_AAA_TLAS)

    var ix = s.invocation_axis(0)
    var iy = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var sample_idx = s.push_word(2)
    var dim = s.push_word(3)
    s.return_if(s.logical_or(s.uge(ix, dim), s.uge(iy, dim)))
    var seed_a = emit_pcg_hash_f01(s, s.bit_xor(ix, s.imul(s.push_word(6), s.uint(0x2545F491))))[0]
    var seed_b = emit_pcg_hash_f01(s, s.iadd(s.bit_xor(seed_a, s.uint(0x51ED270B)), s.imul(iy, s.uint(0x9E3779B9))))[0]
    var rnd = PtSampler(sample_idx, seed_b, s.uvar(s.uint(0)))

    # Start: a jittered grid on the disc that faces the sun, far outside the scene
    var sun = (s.load_float(b_globals, s.uint(48)), s.load_float(b_globals, s.uint(49)), s.load_float(b_globals, s.uint(50)))
    var b = _pt_build_ortho_basis(s, sun[0], sun[1], sun[2])
    var u_d = _pt_rand2(s, rnd, 0)
    var fdim = s.float_from_uint(dim)
    var radius = s.push_float(10)
    var gx = s.fma(s.fdiv(s.fadd(s.float_from_uint(ix), u_d[0]), fdim), s.float(2.0), s.float(-1.0))
    var gy = s.fma(s.fdiv(s.fadd(s.float_from_uint(iy), u_d[1]), fdim), s.float(2.0), s.float(-1.0))
    s.return_if(s.fgt(s.fma(gx, gx, s.fmul(gy, gy)), s.float(1.0)))
    var ax = s.fmul(gx, radius)
    var ay = s.fmul(gy, radius)
    var u_c = _pt_rand2(s, rnd, 1)
    var r_c = s.fmul(s.nclamp(s.load_float(b_globals, s.uint(51)), s.float(0.0), s.float(0.2)), s.fsqrt(u_c[0]))
    var ph = s.fmul(u_c[1], s.float(6.283185307))
    var cx = s.fmul(r_c, s.fcos(ph))
    var cy = s.fmul(r_c, s.fsin(ph))
    var to_sun = emit_vec3_normalize(
        s, s.fma(b[0], cx, s.fma(b[3], cy, sun[0])), s.fma(b[1], cx, s.fma(b[4], cy, sun[1])), s.fma(b[2], cx, s.fma(b[5], cy, sun[2]))
    )
    var far = s.fadd(radius, s.float(200.0))
    var ro_x = s.fvar(s.fma(to_sun[0], far, s.fma(b[0], ax, s.fma(b[3], ay, s.push_float(7)))))
    var ro_y = s.fvar(s.fma(to_sun[1], far, s.fma(b[1], ax, s.fma(b[4], ay, s.push_float(8)))))
    var ro_z = s.fvar(s.fma(to_sun[2], far, s.fma(b[2], ax, s.fma(b[5], ay, s.push_float(9)))))
    var rd_x = s.fvar(s.fneg(to_sun[0]))
    var rd_y = s.fvar(s.fneg(to_sun[1]))
    var rd_z = s.fvar(s.fneg(to_sun[2]))
    # Flux: irradiance times the area one grid cell stands for
    var cell = s.fdiv(s.fmul(s.float(2.0), radius), fdim)
    var flux = s.fmul(cell, cell)
    var tp_r = s.fvar(s.fmul(s.load_float(b_globals, s.uint(52)), flux))
    var tp_g = s.fvar(s.fmul(s.load_float(b_globals, s.uint(53)), flux))
    var tp_b = s.fvar(s.fmul(s.load_float(b_globals, s.uint(54)), flux))
    var band = s.uvar(s.uint(3))
    var bent = s.uvar(s.uint(0))
    var landed = s.uvar(s.uint(0))
    var step = s.uvar(s.uint(0))
    var turn = s.iadd(s.iadd(ix, s.imul(iy, s.uint(2))), sample_idx)

    s.begin_loop()
    var k = s.load_u(step)
    s.break_if(s.uge(k, s.uint(UInt32(PT_PHOTON_STEPS))))
    s.store(rnd.group, s.iadd(k, s.uint(1)))
    var o = (s.load_f(ro_x), s.load_f(ro_y), s.load_f(ro_z))
    var d = (s.load_f(rd_x), s.load_f(rd_y), s.load_f(rd_z))
    var gh = emit_rt_trace_and_unpack_gbuffer_hit(
        s, tlas_var, b_verts, b_indices, b_instances, b_materials, b_globals, bindless_arr,
        o[0], o[1], o[2], d[0], d[1], d[2], s.float(0.001), s.float(10000.0), s.float(0.0), s.float(0.0),
    )
    s.break_if(s.ieq(gh.hit, s.uint(0)))
    var p = (gh.px, gh.py, gh.pz)
    var n = (gh.nx, gh.ny, gh.nz)
    var gn = (gh.gnx, gh.gny, gh.gnz)
    var extra = _pt_extras(s, b_hist, s.push_word(5), gh.mat_id)
    var glass = s.ine(s.bit_and(gh.inst_w39, s.uint(AAA_INSTANCE_GLASS_BIT)), s.uint(0))
    var mirror = s.logical_and(s.fgt(gh.metal, s.float(0.5)), s.flt(gh.rough, s.float(0.25)))
    var moved = s.uvar(s.uint(0))
    var tp_v = (tp_r, tp_g, tp_b)
    var ro_v = (ro_x, ro_y, ro_z)
    var rd_v = (rd_x, rd_y, rd_z)
    s.begin_if(glass)
    var e = _pt_glass_entry(s, b_globals, gh.mat_id)
    s.begin_if(s.ine(e, s.uint(0xFFFFFFFF)))
    s.store(moved, s.uint(1))
    var inside = _pt_scatter_inside(s, b_globals, e, extra, rnd, o, d, gh.t_hit, gh.front_face, tp_v, ro_v, rd_v)
    s.begin_if(s.ieq(s.load_u(inside), s.uint(0)))
    _ = _pt_glass_interface(s, b_globals, e, turn, rnd, d, n, gn, p, gh.t_hit, gh.front_face, band, tp_v, ro_v, rd_v)
    s.end_if()
    s.end_if()
    s.begin_else()
    s.begin_if(s.logical_and(mirror, s.ine(s.push_word(11), s.uint(0))))
    # Polished metal: reflect about a visible microfacet, tinted by its color
    var v = (s.fneg(d[0]), s.fneg(d[1]), s.fneg(d[2]))
    var frame = _pt_brushed_frame(s, n, (gh.tan_x, gh.tan_y, gh.tan_z), extra[0], extra[1], gh.rough)
    var u = _pt_rand2(s, rnd, 9)
    var out = emit_bsdf_sample_spv(s, n[0], n[1], n[2], v[0], v[1], v[2], gh.rough, s.float(1.0), s.float(0.0), u[0], u[1], frame)
    var up = s.logical_and(
        s.fgt(emit_vec3_dot(s, out[0], out[1], out[2], n[0], n[1], n[2]), s.float(1.0e-4)),
        s.fgt(emit_vec3_dot(s, out[0], out[1], out[2], gn[0], gn[1], gn[2]), s.float(1.0e-4)),
    )
    s.begin_if(up)
    s.store(moved, s.uint(1))
    # weight f cos / pdf = F G2 / G1
    var g = emit_ggx_stretched(s, n, frame, v, (out[0], out[1], out[2]))
    var nv = s.nmax(s.float(1.0e-4), emit_vec3_dot(s, n[0], n[1], n[2], v[0], v[1], v[2]))
    var nl = emit_vec3_dot(s, n[0], n[1], n[2], out[0], out[1], out[2])
    var h = emit_vec3_normalize(s, s.fadd(v[0], out[0]), s.fadd(v[1], out[1]), s.fadd(v[2], out[2]))
    var m = s.fsub(s.float(1.0), s.nclamp(emit_vec3_dot(s, v[0], v[1], v[2], h[0], h[1], h[2]), s.float(0.0), s.float(1.0)))
    var m5 = s.fmul(s.fmul(s.fmul(m, m), s.fmul(m, m)), m)
    var shape = s.fdiv(s.fmul(s.fmul(s.float(4.0), g[1]), s.fmul(nv, nl)), s.nmax(s.float(1.0e-4), g[2]))
    s.store(tp_r, s.fmul(s.load_f(tp_r), s.fmul(shape, s.fma(s.fsub(s.float(1.0), gh.alb_r), m5, gh.alb_r))))
    s.store(tp_g, s.fmul(s.load_f(tp_g), s.fmul(shape, s.fma(s.fsub(s.float(1.0), gh.alb_g), m5, gh.alb_g))))
    s.store(tp_b, s.fmul(s.load_f(tp_b), s.fmul(shape, s.fma(s.fsub(s.float(1.0), gh.alb_b), m5, gh.alb_b))))
    s.store(ro_x, s.fma(gn[0], s.float(0.002), p[0]))
    s.store(ro_y, s.fma(gn[1], s.float(0.002), p[1]))
    s.store(ro_z, s.fma(gn[2], s.float(0.002), p[2]))
    s.store(rd_x, out[0]); s.store(rd_y, out[1]); s.store(rd_z, out[2])
    s.end_if()
    s.end_if()
    s.end_if()

    # Landed on a rough surface after at least one bend: connect to the lens
    s.begin_if(s.ieq(s.load_u(moved), s.uint(0)))
    s.begin_if(s.logical_and(s.ine(s.load_u(bent), s.uint(0)), s.logical_not(s.logical_or(glass, mirror))))
    var cam = (s.load_float(b_globals, s.uint(32)), s.load_float(b_globals, s.uint(33)), s.load_float(b_globals, s.uint(34)))
    var fwd = (s.load_float(b_globals, s.uint(36)), s.load_float(b_globals, s.uint(37)), s.load_float(b_globals, s.uint(38)))
    var rgt = (s.load_float(b_globals, s.uint(40)), s.load_float(b_globals, s.uint(41)), s.load_float(b_globals, s.uint(42)))
    var upv = (s.load_float(b_globals, s.uint(44)), s.load_float(b_globals, s.uint(45)), s.load_float(b_globals, s.uint(46)))
    var tan_x = s.load_float(b_globals, s.uint(39))
    var tan_y = s.load_float(b_globals, s.uint(43))
    var lens_r = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_PT_LENS_RADIUS_WORD)))
    var focus = s.nmax(s.float(0.05), s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_PT_FOCUS_DIST_WORD))))
    var u_l = _pt_rand2(s, rnd, 16)
    var l_r = s.fmul(s.nmax(s.float(0.0), lens_r), s.fsqrt(u_l[0]))
    var l_a = s.fmul(u_l[1], s.float(6.283185307))
    var lx = s.fmul(l_r, s.fcos(l_a))
    var ly = s.fmul(l_r, s.fsin(l_a))
    var eye = (
        s.fma(rgt[0], lx, s.fma(upv[0], ly, cam[0])), s.fma(rgt[1], lx, s.fma(upv[1], ly, cam[1])), s.fma(rgt[2], lx, s.fma(upv[2], ly, cam[2]))
    )
    var tx = s.fsub(eye[0], p[0]); var ty = s.fsub(eye[1], p[1]); var tz = s.fsub(eye[2], p[2])
    var d2 = s.nmax(s.float(1.0e-4), emit_vec3_dot(s, tx, ty, tz, tx, ty, tz))
    var dist = s.fsqrt(d2)
    var inv = s.fdiv(s.float(1.0), dist)
    var ve = (s.fmul(tx, inv), s.fmul(ty, inv), s.fmul(tz, inv))
    var cos_c = s.fneg(emit_vec3_dot(s, ve[0], ve[1], ve[2], fwd[0], fwd[1], fwd[2]))
    var nve = emit_vec3_dot(s, n[0], n[1], n[2], ve[0], ve[1], ve[2])
    var perspective = s.fle(s.load_float(b_globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0))
    s.begin_if(s.logical_and(s.logical_and(perspective, s.fgt(cos_c, s.float(0.01))), s.fgt(nve, s.float(1.0e-3))))
    # Where the ray from this lens point through `p` crosses the plane in focus, seen from the lens center
    var slope_x = s.fneg(s.fdiv(emit_vec3_dot(s, ve[0], ve[1], ve[2], rgt[0], rgt[1], rgt[2]), cos_c))
    var slope_y = s.fneg(s.fdiv(emit_vec3_dot(s, ve[0], ve[1], ve[2], upv[0], upv[1], upv[2]), cos_c))
    var ndx = s.fdiv(s.fadd(slope_x, s.fdiv(lx, focus)), tan_x)
    var ndy = s.fdiv(s.fadd(slope_y, s.fdiv(ly, focus)), tan_y)
    var fpx = s.fmul(s.fma(ndx, s.float(0.5), s.float(0.5)), s.float_from_uint(w_u))
    var fpy = s.fmul(s.fma(ndy, s.float(-0.5), s.float(0.5)), s.float_from_uint(h_u))
    var on_film = s.logical_and(
        s.logical_and(s.fge(fpx, s.float(0.0)), s.flt(fpx, s.float_from_uint(w_u))),
        s.logical_and(s.fge(fpy, s.float(0.0)), s.flt(fpy, s.float_from_uint(h_u))),
    )
    s.begin_if(on_film)
    var seen = emit_rt_shadow_query(
        s, tlas_var, p[0], p[1], p[2], gn[0], gn[1], gn[2], ve[0], ve[1], ve[2], s.nmax(s.float(0.01), s.fsub(dist, s.float(0.01))),
        b_verts=b_verts, b_indices=b_indices, b_instances=b_instances, b_materials=b_materials, bindless_arr=bindless_arr, cull_mask=0xFF,
    )
    s.begin_if(s.fgt(seen, s.float(0.5)))
    var l = (s.fneg(d[0]), s.fneg(d[1]), s.fneg(d[2]))
    var ndl = s.nmax(s.float(0.02), emit_vec3_dot(s, n[0], n[1], n[2], l[0], l[1], l[2]))
    var om = s.fsub(s.float(1.0), gh.metal)
    var f0 = (
        s.fma(s.float(0.04), om, s.fmul(gh.alb_r, gh.metal)), s.fma(s.float(0.04), om, s.fmul(gh.alb_g, gh.metal)),
        s.fma(s.float(0.04), om, s.fmul(gh.alb_b, gh.metal)),
    )
    var lut = s.sample_2d_lod(brdf_lut, s.vec2(s.nclamp(nve, s.float(0.01), s.float(0.99)), s.nclamp(gh.rough, s.float(0.01), s.float(0.99))), s.float(0.0))
    var fr2 = _pt_brushed_frame(s, n, (gh.tan_x, gh.tan_y, gh.tan_z), extra[0], extra[1], gh.rough)
    var wide = emit_ggx_stretched(s, n, fr2, ve, l)
    var f = emit_bsdf_eval_spv(
        s, n[0], n[1], n[2], ve[0], ve[1], ve[2], l[0], l[1], l[2], gh.alb_r, gh.alb_g, gh.alb_b, f0[0], f0[1], f0[2], s.float(1.0),
        gh.rough, gh.metal, gh.clearcoat, gh.clearcoat_rough, gh.sheen_r, gh.sheen_g, gh.sheen_b, gh.sheen_rough,
        gh.sss_r, gh.sss_g, gh.sss_b, s.extract_f(lut, 0), s.extract_f(lut, 1), stretched=wide,
    )
    # Pixel solid angle: film area at distance 1 times cos^3
    var film = s.fmul(s.fdiv(s.fmul(s.float(2.0), tan_x), s.float_from_uint(w_u)), s.fdiv(s.fmul(s.float(2.0), tan_y), s.float_from_uint(h_u)))
    var omega = s.fmul(film, s.fmul(cos_c, s.fmul(cos_c, cos_c)))
    var share = s.fmul(s.fdiv(nve, s.fmul(ndl, s.fmul(omega, d2))), s.float(PT_SPLAT_SCALE))
    var at = s.iadd(
        s.push_word(4), s.imul(s.iadd(s.imul(s.umin(s.saturate_uint(fpy), s.isub(h_u, s.uint(1))), w_u), s.umin(s.saturate_uint(fpx), s.isub(w_u, s.uint(1)))), s.uint(3))
    )
    var e_c = emit_pcg_hash_f01(s, s.bit_xor(seed_b, s.imul(sample_idx, s.uint(0x9E3779B9))))[1]
    var flows = [s.fmul(s.load_f(tp_r), f[0]), s.fmul(s.load_f(tp_g), f[1]), s.fmul(s.load_f(tp_b), f[2])]
    for c in range(3):
        var x = s.nclamp(s.fmul(flows[c], share), s.float(0.0), s.float(4.0e8))
        # Rounding up or down at random keeps faint photons on average
        _ = s.atomic_add_word(b_hist, s.iadd(at, s.uint(UInt32(c))), s.saturate_uint(s.fadd(x, e_c)))
    s.end_if()
    s.end_if()
    s.end_if()
    s.end_if()
    s.store(landed, s.uint(1))
    s.end_if()
    s.break_if(s.ine(s.load_u(landed), s.uint(0)))
    s.store(bent, s.uint(1))
    s.store(step, s.iadd(k, s.uint(1)))
    s.end_loop()
    return s.finish()
