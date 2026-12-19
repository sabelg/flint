"""Area B shared ReSTIR GI & surface-history SPIR-V primitives (`sota_gi_restir.mojo`).

Flint v10 single-path cutover: superseded duplicate `emit_sota_restir_di_reuse` and
`emit_sota_restir_gi_reuse` were deleted in favor of the canonical spatio-temporal
`aaa_clustered_lights.mojo` (ReSTIR DI) and `aaa_gi_svgf.mojo` (ReSTIR GI + NRC + WRC)
pipelines. Shared primitives (`emit_sota_disk_offset`, `emit_sota_gi_jacobian`,
`emit_sota_gi_phat`, octahedral packing & surface-history helpers) remain here.
"""
from flint.render.spirv import AaaSpirvModule
from flint.render.aaa_visbuffer import emit_vec3_dot, emit_vec3_normalize
from flint.render.sota_gi_core import (
    SOTA_CTRL_CAM_X,
    SOTA_CTRL_HIST_CUR,
    SOTA_CTRL_HIST_PREV,
    SOTA_CTRL_RESTIR_FLAGS,
    SOTA_GI_HIST_WORDS,
    SOTA_RESTIR_HIST_WRITE,
    _ctrl,
    _ctrl_f,
)

comptime SOTA_RESTIR_NONE: UInt32 = 0xFFFFFFFF
comptime SOTA_RESTIR_MAX_SPATIAL: Int = 8


# ---------------------------------------------------------------------------------------------
# Shared Octahedral Packing, Surface History & Disk Sampling Helpers
# ---------------------------------------------------------------------------------------------
def emit_sota_oct_pack(mut s: AaaSpirvModule, nx: UInt32, ny: UInt32, nz: UInt32) -> UInt32:
    """Octahedral normal in two halves, offset by +2 so a valid entry is never the zero word."""
    var inv_l1 = s.fdiv(s.float(1.0), s.nmax(s.float(1e-8), s.fadd(s.fabs(nx), s.fadd(s.fabs(ny), s.fabs(nz)))))
    var ox = s.fmul(nx, inv_l1)
    var oy = s.fmul(ny, inv_l1)
    var neg = s.flt(nz, s.float(0.0))
    var sx = s.select_f(s.fge(ox, s.float(0.0)), s.float(1.0), s.float(-1.0))
    var sy = s.select_f(s.fge(oy, s.float(0.0)), s.float(1.0), s.float(-1.0))
    var fx = s.select_f(neg, s.fmul(s.fsub(s.float(1.0), s.fabs(oy)), sx), ox)
    var fy = s.select_f(neg, s.fmul(s.fsub(s.float(1.0), s.fabs(ox)), sy), oy)
    return s.pack_f16x2(s.fadd(fx, s.float(2.0)), s.fadd(fy, s.float(2.0)))


def emit_sota_oct_unpack(mut s: AaaSpirvModule, w: UInt32) -> Tuple[UInt32, UInt32, UInt32]:
    var uv = s.unpack_f16x2(w)
    var fx = s.fsub(uv[0], s.float(2.0))
    var fy = s.fsub(uv[1], s.float(2.0))
    var fz = s.fsub(s.fsub(s.float(1.0), s.fabs(fx)), s.fabs(fy))
    var t = s.nmax(s.fneg(fz), s.float(0.0))
    var ax = s.fsub(fx, s.select_f(s.fge(fx, s.float(0.0)), t, s.fneg(t)))
    var ay = s.fsub(fy, s.select_f(s.fge(fy, s.float(0.0)), t, s.fneg(t)))
    return emit_vec3_normalize(s, ax, ay, fz)


def _lum(mut s: AaaSpirvModule, r: UInt32, g: UInt32, b: UInt32) -> UInt32:
    return s.fma(r, s.float(0.2126), s.fma(g, s.float(0.7152), s.fmul(b, s.float(0.0722))))


def emit_sota_reproject(
    mut s: AaaSpirvModule, px: UInt32, py: UInt32, w_u: UInt32, h_u: UInt32, vel_u: UInt32, vel_v: UInt32
) -> Tuple[UInt32, UInt32, UInt32]:
    """Previous-frame pixel from the deferred shade's motion vector (`vel = uv_cur - uv_prev`).
    Returns `(on_screen_bool, prev_px, prev_py)`."""
    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var pu = s.fsub(s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw), vel_u)
    var pv = s.fsub(s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh), vel_v)
    var ok = s.logical_and(
        s.logical_and(s.fge(pu, s.float(0.0)), s.flt(pu, s.float(1.0))),
        s.logical_and(s.fge(pv, s.float(0.0)), s.flt(pv, s.float(1.0))),
    )
    var qx = s.uint_from_float(s.nclamp(s.fmul(pu, fw), s.float(0.0), s.fsub(fw, s.float(1.0))))
    var qy = s.uint_from_float(s.nclamp(s.fmul(pv, fh), s.float(0.0), s.fsub(fh, s.float(1.0))))
    return (ok, qx, qy)


def emit_sota_hist_similar(
    mut s: AaaSpirvModule,
    b_sc: UInt32,
    q_pix: UInt32,
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
    min_ndot: Float32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    """Is the previous-frame surface at pixel `q_pix` on the same surface as `(P, N)`? Plane distance
    relative to the camera distance plus a normal test. Returns `(similar_bool, prev_x, prev_y, prev_z)`."""
    var hb = s.iadd(_ctrl(s, b_sc, SOTA_CTRL_HIST_PREV), s.imul(q_pix, s.uint(UInt32(SOTA_GI_HIST_WORDS))))
    var hx = s.load_float(b_sc, hb)
    var hy = s.load_float(b_sc, s.iadd(hb, s.uint(1)))
    var hz = s.load_float(b_sc, s.iadd(hb, s.uint(2)))
    var hw = s.load_word(b_sc, s.iadd(hb, s.uint(3)))
    var hn = emit_sota_oct_unpack(s, hw)
    var cdx = s.fsub(wx, _ctrl_f(s, b_sc, SOTA_CTRL_CAM_X))
    var cdy = s.fsub(wy, _ctrl_f(s, b_sc, SOTA_CTRL_CAM_X + 1))
    var cdz = s.fsub(wz, _ctrl_f(s, b_sc, SOTA_CTRL_CAM_X + 2))
    var cam_d = s.fsqrt(s.nmax(s.float(1e-8), emit_vec3_dot(s, cdx, cdy, cdz, cdx, cdy, cdz)))
    var plane = s.fabs(emit_vec3_dot(s, nx, ny, nz, s.fsub(hx, wx), s.fsub(hy, wy), s.fsub(hz, wz)))
    var ndot = emit_vec3_dot(s, nx, ny, nz, hn[0], hn[1], hn[2])
    var ok = s.logical_and(
        s.ine(hw, s.uint(0)),
        s.logical_and(s.flt(plane, s.fmul(cam_d, s.float(0.015))), s.fgt(ndot, s.float(min_ndot))),
    )
    return (ok, hx, hy, hz)


def emit_sota_hist_write(
    mut s: AaaSpirvModule, b_sc: UInt32, pix: UInt32, wx: UInt32, wy: UInt32, wz: UInt32, nx: UInt32, ny: UInt32, nz: UInt32
):
    """Writes this frame's surface history entry (called from the deferred-shade G-buffer hook)."""
    var flags = _ctrl(s, b_sc, SOTA_CTRL_RESTIR_FLAGS)
    s.begin_if(s.ine(s.bit_and(flags, s.uint(SOTA_RESTIR_HIST_WRITE)), s.uint(0)))
    var hb = s.iadd(_ctrl(s, b_sc, SOTA_CTRL_HIST_CUR), s.imul(pix, s.uint(UInt32(SOTA_GI_HIST_WORDS))))
    s.store_float(b_sc, hb, wx)
    s.store_float(b_sc, s.iadd(hb, s.uint(1)), wy)
    s.store_float(b_sc, s.iadd(hb, s.uint(2)), wz)
    s.store_word(b_sc, s.iadd(hb, s.uint(3)), emit_sota_oct_pack(s, nx, ny, nz))
    s.end_if()


def emit_sota_disk_offset(
    mut s: AaaSpirvModule, cx: UInt32, cy: UInt32, w_u: UInt32, h_u: UInt32, radius: UInt32, u1: UInt32, u2: UInt32
) -> UInt32:
    """Neighbour pixel index in a disk of `radius` pixels around `(cx, cy)`, clamped to the screen."""
    var r = s.fmul(radius, s.fsqrt(u1))
    var phi = s.fmul(u2, s.float(6.283185307))
    var fx = s.fadd(s.fadd(s.float_from_uint(cx), s.float(0.5)), s.fmul(r, s.fcos(phi)))
    var fy = s.fadd(s.fadd(s.float_from_uint(cy), s.float(0.5)), s.fmul(r, s.fsin(phi)))
    var qx = s.uint_from_float(s.nclamp(fx, s.float(0.0), s.fsub(s.float_from_uint(w_u), s.float(1.0))))
    var qy = s.uint_from_float(s.nclamp(fy, s.float(0.0), s.fsub(s.float_from_uint(h_u), s.float(1.0))))
    return s.iadd(s.imul(qy, w_u), qx)


def emit_sota_gi_jacobian(
    mut s: AaaSpirvModule,
    vx: UInt32,
    vy: UInt32,
    vz: UInt32,
    ox: UInt32,
    oy: UInt32,
    oz: UInt32,
    sx: UInt32,
    sy: UInt32,
    sz: UInt32,
    snx: UInt32,
    sny: UInt32,
    snz: UInt32,
    dir_v_to_s_x: UInt32,
    dir_v_to_s_y: UInt32,
    dir_v_to_s_z: UInt32,
    dist_v_to_s: UInt32,
) -> Tuple[UInt32, UInt32]:
    """Unified ReSTIR GI solid-angle shift Jacobian `|J|` with `[0.1, 10.0]` clamping and validity guard.
    Computes `|cos phi_v| / |cos phi_o| * |x_o - x_s|^2 / |x_v - x_s|^2`.
    Returns `(jac_clamped, jac_valid_bool)`."""
    var ox_s = s.fsub(ox, sx)
    var oy_s = s.fsub(oy, sy)
    var oz_s = s.fsub(oz, sz)
    var d_o2 = s.nmax(s.float(1e-10), emit_vec3_dot(s, ox_s, oy_s, oz_s, ox_s, oy_s, oz_s))
    var cos_o = s.fdiv(s.fabs(emit_vec3_dot(s, snx, sny, snz, ox_s, oy_s, oz_s)), s.fsqrt(d_o2))
    var cos_v = s.fabs(emit_vec3_dot(s, snx, sny, snz, s.fneg(dir_v_to_s_x), s.fneg(dir_v_to_s_y), s.fneg(dir_v_to_s_z)))
    var d_v2 = s.nmax(s.float(1e-10), s.fmul(dist_v_to_s, dist_v_to_s))
    var jac_raw = s.fdiv(s.fmul(cos_v, d_o2), s.nmax(s.float(1e-10), s.fmul(cos_o, d_v2)))
    var jac_ok = s.logical_and(s.fgt(jac_raw, s.float(0.1)), s.flt(jac_raw, s.float(10.0)))
    var jac_clamped = s.nclamp(jac_raw, s.float(0.1), s.float(10.0))
    return (jac_clamped, jac_ok)


def emit_sota_gi_phat(
    mut s: AaaSpirvModule,
    vx: UInt32,
    vy: UInt32,
    vz: UInt32,
    vnx: UInt32,
    vny: UInt32,
    vnz: UInt32,
    sx: UInt32,
    sy: UInt32,
    sz: UInt32,
    lr: UInt32,
    lg: UInt32,
    lb: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32, UInt32]:
    """Target `luma(L) * cos` of sample point `x_s` seen from visible point `x_v`.
    Returns `(p_hat, cos_v, dir_x, dir_y, dir_z, dist)`."""
    var dx = s.fsub(sx, vx)
    var dy = s.fsub(sy, vy)
    var dz = s.fsub(sz, vz)
    var dist = s.fsqrt(s.nmax(s.float(1e-10), emit_vec3_dot(s, dx, dy, dz, dx, dy, dz)))
    var inv = s.fdiv(s.float(1.0), dist)
    var ux = s.fmul(dx, inv)
    var uy = s.fmul(dy, inv)
    var uz = s.fmul(dz, inv)
    var cv = s.nmax(s.float(0.0), emit_vec3_dot(s, vnx, vny, vnz, ux, uy, uz))
    return (s.fmul(_lum(s, lr, lg, lb), cv), cv, ux, uy, uz, dist)
