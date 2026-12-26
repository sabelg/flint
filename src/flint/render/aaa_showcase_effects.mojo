"""Showcase-Specific SPIR-V Surface Effects (`aaa_showcase_effects.mojo`).

Separated from core VisBuffer PBR shading (`aaa_visbuffer_shade.mojo`) so demo-specific
architectural windowbox interiors and wet-asphalt road effects stay modular and optional:
  1. `emit_parallax_windowbox_spv`: Tangent-space 3D ray-box interior parallax mapping
     with full 16-bit bindless room-atlas indexing (`0..AAA_MAX_BINDLESS - 1`).
  2. `emit_forzatech_road_wetness_spv`: Physical wet asphalt darkening, puddle leveling,
     and animated raindrop ripple normals.
"""
from flint.render.spirv import AaaSpirvModule
from flint.render.aaa_visbuffer import (
    AAA_MAX_BINDLESS,
    emit_vec3_dot,
    emit_vec3_normalize,
)
from flint.render.aaa_raytracing import emit_window_suite_prng_spv


def _emit_pcg_hash_f01_fx(mut s: AaaSpirvModule, seed_in: UInt32) -> Tuple[UInt32, UInt32]:
    """Low-discrepancy PCG integer hash returning `(next_state_u32, float_0_1)`."""
    var st = s.iadd(s.imul(seed_in, s.uint(747796405)), s.uint(2891336453))
    var sh = s.iadd(s.shr(st, s.uint(28)), s.uint(4))
    var w = s.imul(s.bit_xor(s.shr(st, sh), st), s.uint(277803737))
    var h = s.bit_xor(s.shr(w, s.uint(22)), w)
    var f01 = s.fmul(s.float_from_uint(s.bit_and(h, s.uint(0x00FFFFFF))), s.float(5.96046448e-8))
    return (st, f01)


def emit_parallax_windowbox_spv(
    mut s: AaaSpirvModule,
    bindless_arr: Tuple[UInt32, UInt32],
    t_det: UInt32,
    inst_id: UInt32,
    uv_u: UInt32,
    uv_v: UInt32,
    cam_dist: UInt32,
    ray_dx: UInt32,
    ray_dy: UInt32,
    ray_dz: UInt32,
    wt_x: UInt32,
    wt_y: UInt32,
    wt_z: UInt32,
    wb_x: UInt32,
    wb_y: UInt32,
    wb_z: UInt32,
    nx_var: UInt32,
    ny_var: UInt32,
    nz_var: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """GPU Tangent-Space 3D Ray-Box Parallax Interior Mapping (16-bit bindless room atlas)."""
    var suite_prng = emit_window_suite_prng_spv(s, inst_id, uv_u, uv_v)
    var suite_occ = suite_prng[0]
    var suite_kelvin = suite_prng[1]
    var pane_h0 = suite_prng[2]
    var pane_h1 = suite_prng[3]
    var suite_hash = suite_prng[4]

    var pu = s.fract(uv_u)
    var pv = s.fract(uv_v)

    var wx_tilt = s.fma(s.fsub(pane_h0, s.float(0.5)), s.float(0.042), s.fmul(s.fsub(pu, s.float(0.5)), s.float(0.014)))
    var wy_tilt = s.fma(s.fsub(pane_h1, s.float(0.5)), s.float(0.042), s.fmul(s.fsub(pv, s.float(0.5)), s.float(0.014)))
    var cnx = s.load_f(nx_var); var cny = s.load_f(ny_var); var cnz = s.load_f(nz_var)
    var n_warb = emit_vec3_normalize(
        s,
        s.fma(wt_x, wx_tilt, s.fma(wb_x, wy_tilt, cnx)),
        s.fma(wt_y, wx_tilt, s.fma(wb_y, wy_tilt, cny)),
        s.fma(wt_z, wx_tilt, s.fma(wb_z, wy_tilt, cnz)),
    )
    s.store(nx_var, n_warb[0]); s.store(ny_var, n_warb[1]); s.store(nz_var, n_warb[2])

    var rdu = emit_vec3_dot(s, ray_dx, ray_dy, ray_dz, wt_x, wt_y, wt_z)
    var rdv = emit_vec3_dot(s, ray_dx, ray_dy, ray_dz, wb_x, wb_y, wb_z)
    var rdz = s.nmax(s.float(0.05), s.fneg(emit_vec3_dot(s, ray_dx, ray_dy, ray_dz, cnx, cny, cnz)))

    var d_room = s.fma(suite_kelvin, s.float(0.35), s.float(0.68))
    var safe_u = s.select_f(s.fge(rdu, s.float(0.0)), s.nmax(rdu, s.float(1e-4)), s.nmin(rdu, s.float(-1e-4)))
    var safe_v = s.select_f(s.fge(rdv, s.float(0.0)), s.nmax(rdv, s.float(1e-4)), s.nmin(rdv, s.float(-1e-4)))
    var target_u = s.select_f(s.fge(rdu, s.float(0.0)), s.float(1.0), s.float(0.0))
    var target_v = s.select_f(s.fge(rdv, s.float(0.0)), s.float(1.0), s.float(0.0))
    var tx = s.fdiv(s.fsub(target_u, pu), safe_u)
    var ty = s.fdiv(s.fsub(target_v, pv), safe_v)
    var tz = s.fdiv(d_room, rdz)
    var t_hit = s.nmin(s.nmin(tx, ty), tz)

    var hu = s.nclamp(s.fma(rdu, t_hit, pu), s.float(0.0), s.float(1.0))
    var hv = s.nclamp(s.fma(rdv, t_hit, pv), s.float(0.0), s.float(1.0))
    var hz = s.nclamp(s.fmul(rdz, t_hit), s.float(0.0), d_room)
    var z_norm = s.fdiv(hz, d_room)

    var hit_vert = s.logical_and(s.fle(ty, tx), s.fle(ty, tz))
    var up_sign_v = emit_vec3_dot(s, wb_x, wb_y, wb_z, s.float(0.0), s.float(1.0), s.float(0.0))
    var is_ceil = s.logical_and(hit_vert, s.fgt(s.fmul(rdv, up_sign_v), s.float(0.0)))
    var is_floor = s.logical_and(hit_vert, s.fle(s.fmul(rdv, up_sign_v), s.float(0.0)))
    var is_back_wall = s.logical_and(s.flt(tz, tx), s.flt(tz, ty))

    var wall_r = s.fvar(s.float(0.50))
    var wall_g = s.fvar(s.float(0.48))
    var wall_b = s.fvar(s.float(0.46))

    s.begin_if(is_ceil)
    var cg_u = s.fabs(s.fsub(s.fract(s.fmul(hu, s.float(4.0))), s.float(0.5)))
    var cg_z = s.fabs(s.fsub(s.fract(s.fmul(z_norm, s.float(4.0))), s.float(0.5)))
    var tile_seam = s.select_f(s.logical_or(s.fgt(cg_u, s.float(0.46)), s.fgt(cg_z, s.float(0.46))), s.float(0.38), s.float(0.60))
    s.store(wall_r, tile_seam)
    s.store(wall_g, s.fmul(tile_seam, s.float(0.99)))
    s.store(wall_b, s.fmul(tile_seam, s.float(0.96)))
    s.begin_else()
    s.begin_if(is_floor)
    var flr_tex = s.fma(s.float(0.03), s.fsin(s.fma(hu, s.float(18.0), s.fmul(z_norm, s.float(18.0)))), s.float(0.15))
    s.store(wall_r, flr_tex)
    s.store(wall_g, s.fmul(flr_tex, s.float(0.97)))
    s.store(wall_b, s.fmul(flr_tex, s.float(0.94)))
    s.begin_else()
    s.begin_if(s.logical_and(is_back_wall, s.ult(t_det, s.uint(UInt32(AAA_MAX_BINDLESS)))))
    var acol = s.float_from_uint(s.bit_and(suite_hash, s.uint(3)))
    var arow = s.float_from_uint(s.bit_and(s.shr(suite_hash, s.uint(2)), s.uint(3)))
    var up_hv = s.select_f(s.fgt(up_sign_v, s.float(0.0)), hv, s.fsub(s.float(1.0), hv))
    var au = s.fmul(s.fadd(acol, s.nclamp(hu, s.float(0.04), s.float(0.96))), s.float(0.25))
    var av = s.fmul(s.fadd(arow, s.nclamp(up_hv, s.float(0.04), s.float(0.96))), s.float(0.25))
    var s_at = s.sample_bindless_lod(bindless_arr, t_det, s.vec2(au, av), s.float(1.0))
    s.store(wall_r, s.extract_f(s_at, 0))
    s.store(wall_g, s.extract_f(s_at, 1))
    s.store(wall_b, s.extract_f(s_at, 2))
    s.begin_else()
    var p_coord = s.select_f(is_back_wall, hu, z_norm)
    var grid_u = s.fabs(s.fsub(s.fract(s.fmul(p_coord, s.float(3.0))), s.float(0.5)))
    var up_w = s.select_f(s.fgt(up_sign_v, s.float(0.0)), hv, s.fsub(s.float(1.0), hv))
    var wainscot = s.select_f(s.flt(up_w, s.float(0.28)), s.float(0.30), s.fma(s.float(0.14), grid_u, s.float(0.46)))
    s.store(wall_r, s.fmul(wainscot, s.float(1.05)))
    s.store(wall_g, wainscot)
    s.store(wall_b, s.fmul(wainscot, s.float(0.93)))
    s.end_if()
    s.end_if()
    s.end_if()

    var t_mid = s.fdiv(s.fmul(d_room, s.float(0.52)), rdz)
    s.begin_if(s.flt(t_mid, t_hit))
    var mu = s.fma(rdu, t_mid, pu)
    var mv = s.fma(rdv, t_mid, pv)
    var height_up = s.select_f(s.fgt(up_sign_v, s.float(0.0)), mv, s.fsub(s.float(1.0), mv))
    var desk_h = s.fma(pane_h0, s.float(0.16), s.float(0.22))
    var in_desk = s.logical_and(
        s.flt(height_up, desk_h),
        s.logical_and(s.fgt(mu, s.float(0.16)), s.flt(mu, s.float(0.84))),
    )
    s.begin_if(in_desk)
    s.store(wall_r, s.fmul(s.load_f(wall_r), s.float(0.28)))
    s.store(wall_g, s.fmul(s.load_f(wall_g), s.float(0.28)))
    s.store(wall_b, s.fmul(s.load_f(wall_b), s.float(0.32)))
    s.end_if()
    s.end_if()

    var troffer_boost = s.fvar(s.float(0.0))
    s.begin_if(is_ceil)
    var cu2 = s.fabs(s.fsub(s.fract(s.fmul(hu, s.float(2.0))), s.float(0.5)))
    var cv2 = s.fabs(s.fsub(s.fract(s.fmul(z_norm, s.float(2.0))), s.float(0.5)))
    var in_led = s.logical_and(s.flt(cu2, s.float(0.24)), s.flt(cv2, s.float(0.30)))
    s.store(troffer_boost, s.select_f(in_led, s.float(2.4), s.float(0.0)))
    s.end_if()

    var top_dist = s.select_f(s.fgt(up_sign_v, s.float(0.0)), s.fsub(s.float(1.0), pv), pv)
    var blind_drop = s.fmul(pane_h1, s.float(0.46))
    var slats = s.nclamp(s.fma(s.float(0.55), s.fsin(s.fmul(top_dist, s.float(155.0))), s.float(0.45)), s.float(0.20), s.float(0.86))
    var bt_d = s.nclamp(s.fmul(s.fsub(cam_dist, s.float(20.0)), s.float(1.0 / 25.0)), s.float(0.0), s.float(1.0))
    var b_fade = s.fmul(s.fmul(bt_d, bt_d), s.fma(bt_d, s.float(-2.0), s.float(3.0)))
    var slat_eff = s.fma(s.fsub(s.float(0.53), slats), b_fade, slats)
    var blind_vis = s.select_f(s.flt(top_dist, blind_drop), slat_eff, s.float(1.0))

    var edge_x = s.nmin(pu, s.fsub(s.float(1.0), pu))
    var edge_y = s.nmin(pv, s.fsub(s.float(1.0), pv))
    var frame_mask = s.nclamp(s.fmul(s.nmin(edge_x, edge_y), s.float(28.0)), s.float(0.0), s.float(1.0))
    var depth_ao = s.fma(s.float(-0.46), z_norm, s.float(1.0))

    var is_lit_room = s.flt(suite_occ, s.float(0.70))
    var pane_var = s.fma(pane_h0, s.float(0.24), s.float(0.88))
    var room_int = s.select_f(is_lit_room, s.fmul(s.fma(suite_kelvin, s.float(1.5), s.float(1.1)), pane_var), s.float(0.05))
    var kr = s.fma(s.float(-0.22), suite_kelvin, s.float(1.02))
    var kg = s.fma(s.float(0.14), suite_kelvin, s.float(0.78))
    var kb = s.fma(s.float(0.52), suite_kelvin, s.float(0.48))

    var ndotv_g = s.nclamp(s.fneg(emit_vec3_dot(s, ray_dx, ray_dy, ray_dz, n_warb[0], n_warb[1], n_warb[2])), s.float(0.0), s.float(1.0))
    var omg = s.fsub(s.float(1.0), ndotv_g)
    var omg2 = s.fmul(omg, omg)
    var f_glass = s.fma(s.float(0.96), s.fmul(s.fmul(omg2, omg2), omg), s.float(0.04))
    var trans_g = s.fmul(s.fsub(s.float(1.0), f_glass), s.fmul(frame_mask, blind_vis))

    var tot_scale = s.fmul(room_int, trans_g)
    var tb = s.load_f(troffer_boost)
    var out_ir = s.fmul(s.fma(s.load_f(wall_r), depth_ao, tb), s.fmul(kr, tot_scale))
    var out_ig = s.fmul(s.fma(s.load_f(wall_g), depth_ao, tb), s.fmul(kg, tot_scale))
    var out_ib = s.fmul(s.fma(s.load_f(wall_b), depth_ao, tb), s.fmul(kb, tot_scale))
    return (out_ir, out_ig, out_ib)


def emit_forzatech_road_wetness_spv(
    mut s: AaaSpirvModule,
    wetness: UInt32,
    rain_int: UInt32,
    time_s: UInt32,
    wx: UInt32,
    wz: UInt32,
    uv_u: UInt32,
    cam_dist: UInt32,
    road_paint_orm: UInt32,
    alb_r: UInt32,
    alb_g: UInt32,
    alb_b: UInt32,
    rough: UInt32,
    metal: UInt32,
    spec_fac_var: UInt32,
    nx_var: UInt32,
    ny_var: UInt32,
    nz_var: UInt32,
) -> UInt32:
    """ForzaTech Physical Wet Asphalt & Weathering."""
    var dry_r = s.load_f(alb_r)
    var dry_g = s.load_f(alb_g)
    var dry_b = s.load_f(alb_b)
    var cur_r = s.load_f(rough)
    var dry_luma = s.fma(dry_r, s.float(0.2126), s.fma(dry_g, s.float(0.7152), s.fmul(dry_b, s.float(0.0722))))

    var luma_paint = s.nclamp(s.fmul(s.fsub(dry_luma, s.float(0.38)), s.float(6.0)), s.float(0.0), s.float(1.0))
    var paint_mask = s.select_f(
        s.fge(road_paint_orm, s.float(0.0)),
        s.nclamp(road_paint_orm, s.float(0.0), s.float(1.0)),
        luma_paint,
    )

    var n1 = s.fmul(s.fsin(s.fma(wx, s.float(0.043), s.fmul(wz, s.float(0.037)))), s.fcos(s.fma(wx, s.float(-0.031), s.fmul(wz, s.float(0.059)))))
    var n2 = s.fmul(s.fsin(s.fma(wx, s.float(0.127), s.fmul(wz, s.float(-0.109)))), s.fcos(s.fma(wx, s.float(0.089), s.fmul(wz, s.float(0.149)))))
    var n3 = s.fmul(s.fsin(s.fma(wx, s.float(0.370), s.fmul(wz, s.float(0.310)))), s.float(0.35))
    var fbm = s.nclamp(s.fma(n1, s.float(0.34), s.fma(n2, s.float(0.22), s.fma(n3, s.float(0.14), s.float(0.46)))), s.float(0.04), s.float(0.88))

    var u_lane = s.fract(uv_u)
    var crown_d = s.fsub(u_lane, s.float(0.5))
    var crown = s.fma(s.float(-0.95), s.fmul(crown_d, crown_d), s.float(0.22))
    var rut1 = s.fsub(u_lane, s.float(0.28))
    var rut2 = s.fsub(u_lane, s.float(0.72))
    var rut_dip = s.fadd(
        s.exp2(s.fmul(s.fmul(rut1, rut1), s.float(-85.0))),
        s.exp2(s.fmul(s.fmul(rut2, rut2), s.float(-85.0))),
    )
    var h_road = s.nclamp(
        s.fadd(
            s.fma(fbm, s.float(0.72), s.fma(crown, s.float(0.28), s.fmul(rut_dip, s.float(-0.22)))),
            s.fma(paint_mask, s.float(0.09), s.fmul(cur_r, s.float(0.05))),
        ),
        s.float(0.03),
        s.float(0.92),
    )

    var water_lvl = s.fma(wetness, s.float(0.56), s.float(-0.14))
    var delta_h = s.fsub(water_lvl, h_road)

    var damp_t = s.nclamp(s.fma(wetness, s.float(1.25), s.fmul(h_road, s.float(-0.20))), s.float(0.0), s.float(1.0))
    var om_paint = s.fsub(s.float(1.0), paint_mask)
    var porous_w = s.fmul(damp_t, om_paint)
    var tir_r = s.nmax(s.fmul(dry_r, s.float(0.45)), s.fmul(s.float(0.35), s.fpow(s.nmax(s.float(1e-4), dry_r), s.float(1.50))))
    var tir_g = s.nmax(s.fmul(dry_g, s.float(0.45)), s.fmul(s.float(0.35), s.fpow(s.nmax(s.float(1e-4), dry_g), s.float(1.50))))
    var tir_b = s.nmax(s.fmul(dry_b, s.float(0.45)), s.fmul(s.float(0.35), s.fpow(s.nmax(s.float(1e-4), dry_b), s.float(1.50))))
    s.store(alb_r, s.fma(s.fsub(tir_r, dry_r), porous_w, dry_r))
    s.store(alb_g, s.fma(s.fsub(tir_g, dry_g), porous_w, dry_g))
    s.store(alb_b, s.fma(s.fsub(tir_b, dry_b), porous_w, dry_b))

    var r_damp = s.fma(s.fsub(s.nmin(cur_r, s.float(0.30)), cur_r), damp_t, cur_r)
    var film_lin = s.nclamp(s.fmul(s.fadd(delta_h, s.float(0.035)), s.float(8.5)), s.float(0.0), s.float(1.0))
    var film_s = s.fmul(film_lin, s.fmul(film_lin, s.fma(s.float(-2.0), film_lin, s.float(3.0))))
    var new_rough = s.fma(s.fsub(s.float(0.032), r_damp), film_s, r_damp)
    s.store(rough, s.nclamp(new_rough, s.float(0.032), s.float(1.0)))
    s.store(metal, s.fmul(s.load_f(metal), s.fsub(s.float(1.0), film_s)))

    var base_sf = s.load_f(spec_fac_var)
    var retro_sf = s.fma(paint_mask, s.float(0.75), base_sf)
    s.store(spec_fac_var, s.fma(s.fsub(s.float(0.50), retro_sf), film_s, retro_sf))

    var cnx = s.load_f(nx_var); var cny = s.load_f(ny_var); var cnz = s.load_f(nz_var)
    var fnx = s.fvar(s.fmul(cnx, s.fsub(s.float(1.0), film_s)))
    var fny = s.fvar(s.fma(s.fsub(s.float(1.0), cny), film_s, cny))
    var fnz = s.fvar(s.fmul(cnz, s.fsub(s.float(1.0), film_s)))

    s.begin_if(s.logical_and(s.logical_and(s.fgt(rain_int, s.float(0.01)), s.fgt(film_s, s.float(0.15))), s.flt(cam_dist, s.float(45.0))))
    var dist_fade = s.nclamp(s.fmul(s.fsub(s.float(45.0), cam_dist), s.float(1.0 / 25.0)), s.float(0.0), s.float(1.0))
    for layer_i in range(2):
        var sc = s.float(Float32(3.1) if layer_i == 0 else Float32(4.3))
        var off_l = s.float(Float32(layer_i) * Float32(13.7))
        var gx = s.fadd(s.fmul(wx, sc), off_l)
        var gz = s.fadd(s.fmul(wz, sc), off_l)
        var ix = s.saturate_uint(s.nmax(s.float(0.0), s.ffloor(s.fadd(gx, s.float(4096.0)))))
        var iz = s.saturate_uint(s.nmax(s.float(0.0), s.ffloor(s.fadd(gz, s.float(4096.0)))))
        var fx_g = s.fract(gx)
        var fz_g = s.fract(gz)
        var ch0 = _emit_pcg_hash_f01_fx(s, s.bit_xor(s.imul(ix, s.uint(73856093)), s.imul(iz, s.uint(19349663))))
        var t_cyc = s.fadd(s.fmul(time_s, s.float(2.4)), ch0[1])
        var cyc_id = s.saturate_uint(s.nmax(s.float(0.0), s.ffloor(t_cyc)))
        var age = s.fract(t_cyc)
        var ch1 = _emit_pcg_hash_f01_fx(s, s.iadd(ch0[0], s.imul(cyc_id, s.uint(2654435761))))
        var ch2 = _emit_pcg_hash_f01_fx(s, ch1[0])
        var dx_r = s.fsub(fx_g, s.fma(ch1[1], s.float(0.6), s.float(0.2)))
        var dz_r = s.fsub(fz_g, s.fma(ch2[1], s.float(0.6), s.float(0.2)))
        var rad_d = s.fsqrt(s.nmax(s.float(1e-6), s.fma(dx_r, dx_r, s.fmul(dz_r, dz_r))))
        var ring_r = s.fmul(age, s.float(0.42))
        var delta_r = s.fsub(rad_d, ring_r)
        var env_r = s.fmul(
            s.exp2(s.fmul(s.fabs(delta_r), s.float(-26.0))),
            s.fmul(s.fsub(s.float(1.0), age), s.fmul(rain_int, s.fmul(film_s, dist_fade))),
        )
        var wave_s = s.fmul(s.fsin(s.fmul(delta_r, s.float(56.0))), s.fmul(env_r, s.float(0.14)))
        var inv_rd = s.fdiv(wave_s, rad_d)
        s.store(fnx, s.fma(dx_r, inv_rd, s.load_f(fnx)))
        s.store(fnz, s.fma(dz_r, inv_rd, s.load_f(fnz)))
    s.end_if()

    var w_nrm = emit_vec3_normalize(s, s.load_f(fnx), s.load_f(fny), s.load_f(fnz))
    s.store(nx_var, w_nrm[0]); s.store(ny_var, w_nrm[1]); s.store(nz_var, w_nrm[2])
    return s.fmul(damp_t, s.fmul(s.fsub(s.float(1.0), film_s), om_paint))
