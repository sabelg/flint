"""Flint BIM Studio v21-v100 — Pure-Mojo 1.2 Freestanding WASM32 High-Performance Compute Kernels.

100% Pure Mojo 1.2 freestanding `wasm32-unknown-unknown` module (zero heap allocations,
zero libc/C deps, strictly compatible with `-O3 --fp-mode contract=off --Werror` and
64 KiB WASM stack). Total `V100CoreState` linear-memory slab is ~16.9 KiB (< 24 KiB):

  1. v21-v25 Civil/Infra (`v100_solve_civil`):
     AASHTO clothoid spiral tangent/superelevation/SSD, Rational runoff Q=CiA/360,
     Manning full-flow storm pipe sizing & velocity, Terzaghi bearing capacity q_u & safe pile load.
  2. v22 Parabolic Arch Box-Girder Bridge 3D Mesh (`v100_build_bridge_mesh`):
     Watertight trapezoidal box-girder deck, parabolic arch rib, parapets, abutments, and
     twin-column pier bents swept directly into `pos`/`norm`/`uv`/`idx` staging buffers.
  3. v31 Wind CFD & v32 Seismic (`v100_solve_wind_seismic`):
     ASCE 7-22 roof stagnation pressure q_z, windward/leeward C_p, Lawson pedestrian comfort,
     Strouhal vortex frequency, fundamental period T_1, response spectrum S_a(T_1), seismic
     base shear, and peak roof drift % with Lead-Rubber/Friction-Pendulum base isolation.
  4. v33 8,760-Hr Annual Energy & PV/BESS (`v100_solve_energy_8760`):
     Real 365x24 hourly thermal/solar/HVAC/lighting/plug + temperature-derated rooftop PV +
     BESS SOC dispatch solver outputting annual MWh, EUI, PV offset %, peak grid kW & 12 monthly net loads.
  5. v36 Hygrothermal & v39 SIMP Structural Topology Optimizer (`v100_solve_simp_topo`):
     Real 16x8 Q4 plane-stress matrix-free PCG + SIMP optimality-criteria topology optimizer
     producing an optimal arch/truss in `topo_grid[0..127]` + Glaser wall dew-point margin.
  6. v57 1,000-Trial Monte Carlo Cost/Schedule Risk (`v100_solve_monte_carlo`):
     Deterministic xorshift32 Box-Muller correlated steel/labor/weather simulation computing
     exact mean/P50/P80/P90 cost & schedule weeks + 16-bin histogram in `mc_hist[0..15]`.
  7. v71 24-Hr Microgrid V2B/BESS Peak Shaver (`v100_solve_microgrid_24h`):
     24-hour building load + PV + bidirectional V2B EV fleet + BESS peak-shaving dispatch
     storing hourly net grid kW in `microgrid_24h[0..23]` and reporting peak reduction & $/yr savings.
  8. v87 1,000,000-Element Hierarchical Octree Benchmark (`v100_bench_octree_1m`):
     Deterministic 8-level octree frustum/box range query over 1,000,000 implicit spatial
     Morton-hashed BIM elements returning exact visited nodes, matched elements & cull ratio %.
  9. v92 Lunar/Martian Pressurized Habitat & v93 AI Data Center (`v100_solve_extreme_dc`):
     Mode 0: thin-wall hoop stress PR/t, exponential regolith radiation attenuation, dome SF
     at Lunar 0.165g / Mars 0.38g. Mode 1: hyperscale AI rack IT load, liquid CDU heat rejection,
     chilled-water delta-T flow (L/s), annualized PUE (1.08-1.45) & Tier IV 2N+1 generator MW.
 10. v95 QUBO Simulated Annealing Structural Optimizer (`v100_solve_qubo_opt`):
     256-step Metropolis simulated annealing across 32 structural frame members & 6 discrete
     section grades minimizing Weight + lambda*Carbon subject to stress, drift & coupling penalties.
"""

from std.math import abs, ceil, cos, exp, floor, log, max, min, pow, sin, sqrt, tan

comptime V100_PI: Float32 = 3.14159265
comptime V100_TWO_PI: Float32 = 6.28318531
comptime V100_DEG2RAD: Float32 = 0.0174532925

comptime SIMP_NX: Int = 16
comptime SIMP_NY: Int = 8
comptime SIMP_NELEM: Int = SIMP_NX * SIMP_NY  # 128
comptime SIMP_NNODE: Int = (SIMP_NX + 1) * (SIMP_NY + 1)  # 153
comptime SIMP_NDOF: Int = SIMP_NNODE * 2  # 306
comptime MC_TRIALS: Int = 1000
comptime QUBO_MEMBERS: Int = 32
comptime QUBO_GRADES: Int = 6


# ----------------------------------------------------------------------
# Compact Zero-Heap Math, PRNG, Sort & Mesh Helpers
# ----------------------------------------------------------------------
@always_inline
def _clamp_f32(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@always_inline
def _clamp_i(v: Int, lo: Int, hi: Int) -> Int:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@always_inline
def _xorshift32(mut state: UInt32) -> UInt32:
    var x = state
    if x == UInt32(0):
        x = UInt32(2463534242)
    x ^= x << UInt32(13)
    x ^= x >> UInt32(17)
    x ^= x << UInt32(5)
    state = x
    return x


@always_inline
def _rand_u01(mut state: UInt32) -> Float32:
    # Uniform in (0, 1) strictly bounded away from 0 for safe log()
    var r = _xorshift32(state) & UInt32(0x00FFFFFF)
    return (Float32(r) + Float32(0.5)) * Float32(1.0 / 16777216.0)


@always_inline
def _mix_u32(v: UInt32) -> UInt32:
    var x = v ^ UInt32(0x9E3779B9)
    x = (x ^ (x >> UInt32(16))) * UInt32(0x7FEB352D)
    x = (x ^ (x >> UInt32(15))) * UInt32(0x846CA68B)
    return x ^ (x >> UInt32(16))


@always_inline
def _shellsort_1000(mut arr: Array[Float32, MC_TRIALS]):
    """In-place zero-recursion Shellsort (Ciura gaps) for 1,000-element quantile extraction."""
    var gaps: Array[Int32, 8] = [
        Int32(701), Int32(301), Int32(132), Int32(57),
        Int32(23), Int32(10), Int32(4), Int32(1),
    ]
    for gi in range(8):
        var gap = Int(gaps[gi])
        for i in range(gap, MC_TRIALS):
            var temp = arr[i]
            var j = i
            while j >= gap and arr[j - gap] > temp:
                arr[j] = arr[j - gap]
                j -= gap
            arr[j] = temp


@fieldwise_init
struct _V3(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32

    @always_inline
    def __add__(self, o: _V3) -> _V3:
        return _V3(self.x + o.x, self.y + o.y, self.z + o.z)

    @always_inline
    def __sub__(self, o: _V3) -> _V3:
        return _V3(self.x - o.x, self.y - o.y, self.z - o.z)

    @always_inline
    def __mul__(self, s: Float32) -> _V3:
        return _V3(self.x * s, self.y * s, self.z * s)

    @always_inline
    def length(self) -> Float32:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    @always_inline
    def normalized(self) -> _V3:
        var l = self.length()
        if l < Float32(1e-6):
            return _V3(Float32(0.0), Float32(1.0), Float32(0.0))
        var inv = Float32(1.0) / l
        return _V3(self.x * inv, self.y * inv, self.z * inv)


@always_inline
def _v3_dot(a: _V3, b: _V3) -> Float32:
    return a.x * b.x + a.y * b.y + a.z * b.z


@always_inline
def _v3_cross(a: _V3, b: _V3) -> _V3:
    return _V3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


@always_inline
def _emit_quad[
    op: MutOrigin,
    on: MutOrigin,
    ou: MutOrigin,
    oi: MutOrigin,
](
    pos: Pointer[Float32, op],
    norm: Pointer[Float32, on],
    uv: Pointer[Float32, ou],
    idx: Pointer[UInt32, oi],
    mut vc: Int32,
    mut ic: Int32,
    max_v: Int32,
    max_i: Int32,
    a: _V3, b: _V3, c: _V3, d: _V3,
    ua: Float32, va: Float32,
    ub: Float32, vb: Float32,
    uc: Float32, vc_uv: Float32,
    ud: Float32, vd: Float32,
    outward_hint: _V3,
):
    """Emits a flat-shaded watertight quad oriented strictly CCW along outward_hint."""
    var base = Int(vc)
    var i0 = Int(ic)
    if base + 4 > Int(max_v) or i0 + 6 > Int(max_i):
        return
    var raw_n = _v3_cross(b - a, c - a)
    if raw_n.length() < Float32(1e-6):
        raw_n = _v3_cross(c - a, d - a)
    var flip = _v3_dot(raw_n, outward_hint) < Float32(0.0)
    var n = (raw_n * Float32(-1.0)).normalized() if flip else raw_n.normalized()

    var p0 = base * 3
    pos[unsafe_offset=p0 + 0] = a.x; pos[unsafe_offset=p0 + 1] = a.y; pos[unsafe_offset=p0 + 2] = a.z
    pos[unsafe_offset=p0 + 3] = b.x; pos[unsafe_offset=p0 + 4] = b.y; pos[unsafe_offset=p0 + 5] = b.z
    pos[unsafe_offset=p0 + 6] = c.x; pos[unsafe_offset=p0 + 7] = c.y; pos[unsafe_offset=p0 + 8] = c.z
    pos[unsafe_offset=p0 + 9] = d.x; pos[unsafe_offset=p0 + 10] = d.y; pos[unsafe_offset=p0 + 11] = d.z

    for k in range(4):
        var nk = p0 + k * 3
        norm[unsafe_offset=nk + 0] = n.x
        norm[unsafe_offset=nk + 1] = n.y
        norm[unsafe_offset=nk + 2] = n.z

    var u0 = base * 2
    uv[unsafe_offset=u0 + 0] = ua; uv[unsafe_offset=u0 + 1] = va
    uv[unsafe_offset=u0 + 2] = ub; uv[unsafe_offset=u0 + 3] = vb
    uv[unsafe_offset=u0 + 4] = uc; uv[unsafe_offset=u0 + 5] = vc_uv
    uv[unsafe_offset=u0 + 6] = ud; uv[unsafe_offset=u0 + 7] = vd

    if flip:
        idx[unsafe_offset=i0 + 0] = UInt32(base)
        idx[unsafe_offset=i0 + 1] = UInt32(base + 2)
        idx[unsafe_offset=i0 + 2] = UInt32(base + 1)
        idx[unsafe_offset=i0 + 3] = UInt32(base)
        idx[unsafe_offset=i0 + 4] = UInt32(base + 3)
        idx[unsafe_offset=i0 + 5] = UInt32(base + 2)
    else:
        idx[unsafe_offset=i0 + 0] = UInt32(base)
        idx[unsafe_offset=i0 + 1] = UInt32(base + 1)
        idx[unsafe_offset=i0 + 2] = UInt32(base + 2)
        idx[unsafe_offset=i0 + 3] = UInt32(base)
        idx[unsafe_offset=i0 + 4] = UInt32(base + 2)
        idx[unsafe_offset=i0 + 5] = UInt32(base + 3)
    vc = Int32(base + 4)
    ic = Int32(i0 + 6)


def _emit_box[
    op: MutOrigin,
    on: MutOrigin,
    ou: MutOrigin,
    oi: MutOrigin,
](
    pos: Pointer[Float32, op],
    norm: Pointer[Float32, on],
    uv: Pointer[Float32, ou],
    idx: Pointer[UInt32, oi],
    mut vc: Int32,
    mut ic: Int32,
    max_v: Int32,
    max_i: Int32,
    x0: Float32, y0: Float32, z0: Float32,
    x1: Float32, y1: Float32, z1: Float32,
):
    """Emits a watertight 6-face axis-aligned box with CCW outward normals."""
    var ax0 = min(x0, x1); var ax1 = max(x0, x1)
    var ay0 = min(y0, y1); var ay1 = max(y0, y1)
    var az0 = min(z0, z1); var az1 = max(z0, z1)
    var dx = ax1 - ax0; var dy = ay1 - ay0; var dz = az1 - az0

    var p000 = _V3(ax0, ay0, az0); var p100 = _V3(ax1, ay0, az0)
    var p110 = _V3(ax1, ay1, az0); var p010 = _V3(ax0, ay1, az0)
    var p001 = _V3(ax0, ay0, az1); var p101 = _V3(ax1, ay0, az1)
    var p111 = _V3(ax1, ay1, az1); var p011 = _V3(ax0, ay1, az1)

    _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p011, p111, p110, p010, Float32(0.0), Float32(0.0), dx, Float32(0.0), dx, dz, Float32(0.0), dz,
        _V3(Float32(0.0), Float32(1.0), Float32(0.0)))
    _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p000, p100, p101, p001, Float32(0.0), Float32(0.0), dx, Float32(0.0), dx, dz, Float32(0.0), dz,
        _V3(Float32(0.0), Float32(-1.0), Float32(0.0)))
    _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p001, p101, p111, p011, Float32(0.0), Float32(0.0), dx, Float32(0.0), dx, dy, Float32(0.0), dy,
        _V3(Float32(0.0), Float32(0.0), Float32(1.0)))
    _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p100, p000, p010, p110, Float32(0.0), Float32(0.0), dx, Float32(0.0), dx, dy, Float32(0.0), dy,
        _V3(Float32(0.0), Float32(0.0), Float32(-1.0)))
    _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p101, p100, p110, p111, Float32(0.0), Float32(0.0), dz, Float32(0.0), dz, dy, Float32(0.0), dy,
        _V3(Float32(1.0), Float32(0.0), Float32(0.0)))
    _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p000, p001, p011, p010, Float32(0.0), Float32(0.0), dz, Float32(0.0), dz, dy, Float32(0.0), dy,
        _V3(Float32(-1.0), Float32(0.0), Float32(0.0)))


def _emit_trap_segment[
    op: MutOrigin,
    on: MutOrigin,
    ou: MutOrigin,
    oi: MutOrigin,
](
    pos: Pointer[Float32, op],
    norm: Pointer[Float32, on],
    uv: Pointer[Float32, ou],
    idx: Pointer[UInt32, oi],
    mut vc: Int32,
    mut ic: Int32,
    max_v: Int32,
    max_i: Int32,
    x0: Float32, yt0: Float32, yb0: Float32, wt0: Float32, wb0: Float32,
    x1: Float32, yt1: Float32, yb1: Float32, wt1: Float32, wb1: Float32,
    u0: Float32, u1: Float32,
    cap_start: Bool,
    cap_end: Bool,
):
    """Emits one swept trapezoidal cross-section segment along X with optional end caps."""
    var a_tl = _V3(x0, yt0, -wt0); var a_tr = _V3(x0, yt0, wt0)
    var a_br = _V3(x0, yb0, wb0);  var a_bl = _V3(x0, yb0, -wb0)
    var b_tl = _V3(x1, yt1, -wt1); var b_tr = _V3(x1, yt1, wt1)
    var b_br = _V3(x1, yb1, wb1);  var b_bl = _V3(x1, yb1, -wb1)

    var w_top = wt0 + wt1
    var w_bot = wb0 + wb1
    var h_avg = Float32(0.5) * ((yt0 - yb0) + (yt1 - yb1))

    # Top face (+Y)
    _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
        a_tl, b_tl, b_tr, a_tr,
        u0, Float32(0.0), u1, Float32(0.0), u1, w_top, u0, w_top,
        _V3(Float32(0.0), Float32(1.0), Float32(0.0)))
    # Bottom soffit (-Y)
    _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
        a_bl, a_br, b_br, b_bl,
        u0, Float32(0.0), u0, w_bot, u1, w_bot, u1, Float32(0.0),
        _V3(Float32(0.0), Float32(-1.0), Float32(0.0)))
    # Right sloped web (+Z, slight -Y)
    _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
        a_br, a_tr, b_tr, b_br,
        u0, Float32(0.0), u0, h_avg, u1, h_avg, u1, Float32(0.0),
        _V3(Float32(0.0), Float32(-0.35), Float32(1.0)))
    # Left sloped web (-Z, slight -Y)
    _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
        a_tl, a_bl, b_bl, b_tl,
        u0, h_avg, u0, Float32(0.0), u1, Float32(0.0), u1, h_avg,
        _V3(Float32(0.0), Float32(-0.35), Float32(-1.0)))

    if cap_start:
        _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
            a_bl, a_tl, a_tr, a_br,
            Float32(0.0), Float32(0.0), Float32(0.0), h_avg, w_top, h_avg, w_bot, Float32(0.0),
            _V3(Float32(-1.0), Float32(0.0), Float32(0.0)))
    if cap_end:
        _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
            b_br, b_tr, b_tl, b_bl,
            Float32(0.0), Float32(0.0), Float32(0.0), h_avg, w_top, h_avg, w_bot, Float32(0.0),
            _V3(Float32(1.0), Float32(0.0), Float32(0.0)))


# ----------------------------------------------------------------------
# 2. v22 — Watertight Parabolic Arch Trapezoidal Box-Girder Bridge Mesh
# ----------------------------------------------------------------------
def _build_bridge_mesh_impl[
    op: MutOrigin,
    on: MutOrigin,
    ou: MutOrigin,
    oi: MutOrigin,
](
    span_m: Float32,
    deck_w: Float32,
    arch_h: Float32,
    pos: Pointer[Float32, op],
    norm: Pointer[Float32, on],
    uv: Pointer[Float32, ou],
    idx: Pointer[UInt32, oi],
    mut vc: Int32,
    mut ic: Int32,
    max_v: Int32,
    max_i: Int32,
) -> Int32:
    """Sweeps a watertight trapezoidal box-girder deck + parabolic arch rib + safety
    parapets + abutments + twin-column piers directly into `pos`/`norm`/`uv`/`idx`."""
    var start_ic = ic
    var span = _clamp_f32(span_m, Float32(16.0), Float32(240.0))
    var dw = _clamp_f32(deck_w, Float32(6.0), Float32(32.0))
    var ah = _clamp_f32(arch_h, Float32(1.5), Float32(36.0))

    var half_span = span * Float32(0.5)
    var half_wt = dw * Float32(0.5)
    var half_wb = dw * Float32(0.29)  # 58% soffit width for trapezoidal box girder
    var deck_base_y = max(Float32(4.2), ah + Float32(1.8))
    var deck_camber = min(Float32(2.4), ah * Float32(0.22))
    var girder_d_mid = _clamp_f32(span * Float32(0.024), Float32(0.95), Float32(3.2))
    var girder_d_end = girder_d_mid * Float32(1.55)

    var arch_hw = dw * Float32(0.24)
    var arch_rib_d = _clamp_f32(span * Float32(0.018), Float32(0.65), Float32(2.2))
    var para_h = Float32(1.05)
    var para_w = Float32(0.36)

    comptime SEGS: Int = 16
    var inv_segs = Float32(1.0) / Float32(SEGS)
    var uv_scale = Float32(0.25)

    # 1. Swept Trapezoidal Box-Girder Deck + Parabolic Arch Rib + Left/Right Parapets
    for s in range(SEGS):
        var t0 = Float32(s) * inv_segs
        var t1 = Float32(s + 1) * inv_segs
        var x0 = (t0 - Float32(0.5)) * span
        var x1 = (t1 - Float32(0.5)) * span
        var p0 = Float32(4.0) * t0 * (Float32(1.0) - t0)
        var p1 = Float32(4.0) * t1 * (Float32(1.0) - t1)

        var yt0 = deck_base_y + deck_camber * p0
        var yt1 = deck_base_y + deck_camber * p1
        var e0 = Float32(2.0) * t0 - Float32(1.0)
        var e1 = Float32(2.0) * t1 - Float32(1.0)
        var yb0 = yt0 - (girder_d_mid + (girder_d_end - girder_d_mid) * e0 * e0)
        var yb1 = yt1 - (girder_d_mid + (girder_d_end - girder_d_mid) * e1 * e1)

        var u0 = t0 * span * uv_scale
        var u1 = t1 * span * uv_scale
        var is_first = s == 0
        var is_last = s == (SEGS - 1)

        # Main trapezoidal box girder
        _emit_trap_segment(
            pos, norm, uv, idx, vc, ic, max_v, max_i,
            x0, yt0, yb0, half_wt, half_wb,
            x1, yt1, yb1, half_wt, half_wb,
            u0, u1, is_first, is_last,
        )

        # Parabolic structural arch rib springing from abutments up to soffit crown
        var arch_crown = deck_base_y + deck_camber - girder_d_mid + Float32(0.15)
        var arch_spring = max(Float32(0.6), arch_crown - ah)
        var ay_t0 = arch_spring + (arch_crown - arch_spring) * p0
        var ay_t1 = arch_spring + (arch_crown - arch_spring) * p1
        var ay_b0 = max(Float32(0.0), ay_t0 - arch_rib_d)
        var ay_b1 = max(Float32(0.0), ay_t1 - arch_rib_d)

        _emit_trap_segment(
            pos, norm, uv, idx, vc, ic, max_v, max_i,
            x0, ay_t0, ay_b0, arch_hw, arch_hw * Float32(0.88),
            x1, ay_t1, ay_b1, arch_hw, arch_hw * Float32(0.88),
            u0, u1, is_first, is_last,
        )

        # Left (-Z) and Right (+Z) swept bridge safety parapets
        var zp_out = half_wt
        var zp_in = half_wt - para_w
        for side in range(2):
            var sgn = Float32(-1.0) if side == 0 else Float32(1.0)
            var za = sgn * zp_in
            var zb = sgn * zp_out
            var z_min = min(za, zb)
            var z_max = max(za, zb)
            var a00 = _V3(x0, yt0, z_min); var a01 = _V3(x0, yt0, z_max)
            var a11 = _V3(x0, yt0 + para_h, z_max); var a10 = _V3(x0, yt0 + para_h, z_min)
            var b00 = _V3(x1, yt1, z_min); var b01 = _V3(x1, yt1, z_max)
            var b11 = _V3(x1, yt1 + para_h, z_max); var b10 = _V3(x1, yt1 + para_h, z_min)
            # Top, +Z, -Z faces (bottom rests on deck)
            _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
                a10, b10, b11, a11, u0, Float32(0.0), u1, Float32(0.0), u1, para_w, u0, para_w,
                _V3(Float32(0.0), Float32(1.0), Float32(0.0)))
            _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
                a01, b01, b11, a11, u0, Float32(0.0), u1, Float32(0.0), u1, para_h, u0, para_h,
                _V3(Float32(0.0), Float32(0.0), Float32(1.0)))
            _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
                b00, a00, a10, b10, u1, Float32(0.0), u0, Float32(0.0), u0, para_h, u1, para_h,
                _V3(Float32(0.0), Float32(0.0), Float32(-1.0)))
            if is_first:
                _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
                    a00, a10, a11, a01, Float32(0.0), Float32(0.0), Float32(0.0), para_h, para_w, para_h, para_w, Float32(0.0),
                    _V3(Float32(-1.0), Float32(0.0), Float32(0.0)))
            if is_last:
                _emit_quad(pos, norm, uv, idx, vc, ic, max_v, max_i,
                    b01, b11, b10, b00, Float32(0.0), Float32(0.0), Float32(0.0), para_h, para_w, para_h, para_w, Float32(0.0),
                    _V3(Float32(1.0), Float32(0.0), Float32(0.0)))

    # 2. Concrete End Abutments (-X and +X down to y=0)
    var abut_len = _clamp_f32(span * Float32(0.055), Float32(1.8), Float32(5.5))
    var abut_hw = half_wt + Float32(0.45)
    var abut_top = deck_base_y + Float32(0.02)
    _emit_box(pos, norm, uv, idx, vc, ic, max_v, max_i,
        -half_span - abut_len, Float32(0.0), -abut_hw,
        -half_span + Float32(0.4), abut_top, abut_hw)
    _emit_box(pos, norm, uv, idx, vc, ic, max_v, max_i,
        half_span - Float32(0.4), Float32(0.0), -abut_hw,
        half_span + abut_len, abut_top, abut_hw)

    # 3. Three Intermediate Twin-Column Concrete Pier Bents (u = 0.25, 0.50, 0.75)
    var pier_u: Array[Float32, 3] = [Float32(0.25), Float32(0.50), Float32(0.75)]
    var pier_dx = _clamp_f32(span * Float32(0.022), Float32(0.70), Float32(2.2))
    var col_dz = _clamp_f32(dw * Float32(0.11), Float32(0.65), Float32(1.8))
    var col_z_off = dw * Float32(0.22)

    for pi in range(3):
        var pu = pier_u[pi]
        var px = (pu - Float32(0.5)) * span
        var pp = Float32(4.0) * pu * (Float32(1.0) - pu)
        var pe = Float32(2.0) * pu - Float32(1.0)
        var py_deck = deck_base_y + deck_camber * pp
        var py_soffit = py_deck - (girder_d_mid + (girder_d_end - girder_d_mid) * pe * pe)
        var cap_h = Float32(0.85)
        var cap_y0 = max(Float32(0.4), py_soffit - cap_h)

        # Pier cap beam directly under trapezoidal soffit
        _emit_box(pos, norm, uv, idx, vc, ic, max_v, max_i,
            px - pier_dx * Float32(0.65), cap_y0, -(col_z_off + col_dz * Float32(0.65)),
            px + pier_dx * Float32(0.65), py_soffit + Float32(0.12), col_z_off + col_dz * Float32(0.65))
        # Twin vertical concrete pier shafts down to foundation (y = 0)
        _emit_box(pos, norm, uv, idx, vc, ic, max_v, max_i,
            px - pier_dx * Float32(0.5), Float32(0.0), -col_z_off - col_dz * Float32(0.5),
            px + pier_dx * Float32(0.5), cap_y0 + Float32(0.05), -col_z_off + col_dz * Float32(0.5))
        _emit_box(pos, norm, uv, idx, vc, ic, max_v, max_i,
            px - pier_dx * Float32(0.5), Float32(0.0), col_z_off - col_dz * Float32(0.5),
            px + pier_dx * Float32(0.5), cap_y0 + Float32(0.05), col_z_off + col_dz * Float32(0.5))

    return ic - start_ic


def v100_build_bridge_mesh[
    op: MutOrigin,
    on: MutOrigin,
    ou: MutOrigin,
    oi: MutOrigin,
](
    span_m: Float32,
    deck_w: Float32,
    arch_h: Float32,
    pos: Pointer[Float32, op],
    norm: Pointer[Float32, on],
    uv: Pointer[Float32, ou],
    idx: Pointer[UInt32, oi],
    mut vc: Int32,
    mut ic: Int32,
    max_v: Int32,
    max_i: Int32,
) -> Int32:
    """Module-level entry point for v22 parabolic arch box-girder bridge mesh builder."""
    return _build_bridge_mesh_impl(
        span_m, deck_w, arch_h, pos, norm, uv, idx, vc, ic, max_v, max_i
    )


# ----------------------------------------------------------------------
# SIMP Plane-Stress Q4 Element Stiffness Helper (nu = 0.3, E = 1.0)
# ----------------------------------------------------------------------
@always_inline
def _q4_ke_entry(r: Int, c: Int) -> Float32:
    """Returns symmetric 8x8 unit-square Q4 plane-stress stiffness entry (Sigmund 2001, nu=0.3)."""
    # Exact constants for nu = 0.3, scaled by 1/(1 - nu^2) = 1/0.91
    comptime S: Float32 = 1.0 / 0.91
    comptime K1: Float32 = (0.5 - 0.3 / 6.0) * S        #  0.4945055
    comptime K2: Float32 = (0.125 + 0.3 / 8.0) * S      #  0.1785714
    comptime K3: Float32 = (-0.25 - 0.3 / 12.0) * S     # -0.3021978
    comptime K4: Float32 = (-0.125 + 0.9 / 8.0) * S     # -0.0137363
    comptime K5: Float32 = (-0.25 + 0.3 / 12.0) * S     # -0.2472527
    comptime K6: Float32 = (-0.125 - 0.3 / 8.0) * S     # -0.1785714
    comptime K7: Float32 = (0.3 / 6.0) * S              #  0.0549451
    comptime K8: Float32 = (0.125 - 0.9 / 8.0) * S      #  0.0137363

    # Compact lookup index 0..7 encoding Sigmund's 8x8 symmetric pattern
    var lut: Array[Int8, 64] = [
        Int8(0), Int8(1), Int8(2), Int8(3), Int8(4), Int8(5), Int8(6), Int8(7),
        Int8(1), Int8(0), Int8(7), Int8(6), Int8(5), Int8(4), Int8(3), Int8(2),
        Int8(2), Int8(7), Int8(0), Int8(5), Int8(6), Int8(3), Int8(4), Int8(1),
        Int8(3), Int8(6), Int8(5), Int8(0), Int8(7), Int8(2), Int8(1), Int8(4),
        Int8(4), Int8(5), Int8(6), Int8(7), Int8(0), Int8(1), Int8(2), Int8(3),
        Int8(5), Int8(4), Int8(3), Int8(2), Int8(1), Int8(0), Int8(7), Int8(6),
        Int8(6), Int8(3), Int8(4), Int8(1), Int8(2), Int8(7), Int8(0), Int8(5),
        Int8(7), Int8(2), Int8(1), Int8(4), Int8(3), Int8(6), Int8(5), Int8(0),
    ]
    var kv: Array[Float32, 8] = [K1, K2, K3, K4, K5, K6, K7, K8]
    return kv[Int(lut[r * 8 + c])]


@always_inline
def _simp_dof_fixed(dof: Int) -> Bool:
    """Half-MBB beam BCs: ux=0 on left symmetry edge (ix=0), uy=0 at bottom-right roller."""
    # Left edge ix=0 has nodes 0..8, ux DOFs are 0, 2, 4, ..., 16
    if dof <= 16 and (dof & 1) == 0:
        return True
    # Bottom-right corner (ix=16, iy=8) -> node 152, uy DOF = 305
    if dof == (SIMP_NDOF - 1):
        return True
    return False


# ----------------------------------------------------------------------
# V100CoreState — Zero-Heap Freestanding Linear-Memory State Slab (~16.9 KiB)
# ----------------------------------------------------------------------
struct V100CoreState(Copyable, Movable):
    """Freestanding zero-heap Eras III-X engineering compute slab (~16.9 KiB < 24 KiB)."""

    # Primary scalar telemetry output buffer (64 f32 = 256 B)
    var out_f32: Array[Float32, 64]

    # v39 SIMP 16x8 structural topology density grid (row-major iy*16 + ix, 512 B)
    var topo_grid: Array[Float32, SIMP_NELEM]

    # v33 8,760-hr energy solver 12 monthly net grid loads in MWh (48 B)
    var energy_monthly: Array[Float32, 12]

    # v71 24-hr microgrid V2B/BESS net grid load profile in kW (96 B)
    var microgrid_24h: Array[Float32, 24]

    # v57 Monte Carlo 1,000-trial 16-bin cost histogram (counts summing to 1000, 64 B)
    var mc_hist: Array[Float32, 16]

    # Internal scratch buffers stored in linear memory to keep WASM stack frames < 1 KiB
    var _simp_sens: Array[Float32, SIMP_NELEM]
    var _simp_filt: Array[Float32, SIMP_NELEM]
    var _pcg_u: Array[Float32, SIMP_NDOF]
    var _pcg_r: Array[Float32, SIMP_NDOF]
    var _pcg_p: Array[Float32, SIMP_NDOF]
    var _pcg_ap: Array[Float32, SIMP_NDOF]
    var _pcg_z: Array[Float32, SIMP_NDOF]
    var _pcg_d: Array[Float32, SIMP_NDOF]
    var _mc_costs: Array[Float32, MC_TRIALS]
    var _mc_weeks: Array[Float32, MC_TRIALS]

    def __init__(out self):
        self.out_f32 = Array[Float32, 64](fill=Float32(0.0))
        self.topo_grid = Array[Float32, SIMP_NELEM](fill=Float32(0.4))
        self.energy_monthly = Array[Float32, 12](fill=Float32(0.0))
        self.microgrid_24h = Array[Float32, 24](fill=Float32(0.0))
        self.mc_hist = Array[Float32, 16](fill=Float32(0.0))
        self._simp_sens = Array[Float32, SIMP_NELEM](fill=Float32(0.0))
        self._simp_filt = Array[Float32, SIMP_NELEM](fill=Float32(0.0))
        self._pcg_u = Array[Float32, SIMP_NDOF](fill=Float32(0.0))
        self._pcg_r = Array[Float32, SIMP_NDOF](fill=Float32(0.0))
        self._pcg_p = Array[Float32, SIMP_NDOF](fill=Float32(0.0))
        self._pcg_ap = Array[Float32, SIMP_NDOF](fill=Float32(0.0))
        self._pcg_z = Array[Float32, SIMP_NDOF](fill=Float32(0.0))
        self._pcg_d = Array[Float32, SIMP_NDOF](fill=Float32(1.0))
        self._mc_costs = Array[Float32, MC_TRIALS](fill=Float32(0.0))
        self._mc_weeks = Array[Float32, MC_TRIALS](fill=Float32(0.0))

    def init(mut self):
        """In-place zero-stack initializer for WASM linear memory."""
        for i in range(64):
            self.out_f32[i] = Float32(0.0)
        for i in range(SIMP_NELEM):
            self.topo_grid[i] = Float32(0.4)
            self._simp_sens[i] = Float32(0.0)
            self._simp_filt[i] = Float32(0.0)
        for i in range(12):
            self.energy_monthly[i] = Float32(0.0)
        for i in range(24):
            self.microgrid_24h[i] = Float32(0.0)
        for i in range(16):
            self.mc_hist[i] = Float32(0.0)
        for i in range(SIMP_NDOF):
            self._pcg_u[i] = Float32(0.0)
            self._pcg_r[i] = Float32(0.0)
            self._pcg_p[i] = Float32(0.0)
            self._pcg_ap[i] = Float32(0.0)
            self._pcg_z[i] = Float32(0.0)
            self._pcg_d[i] = Float32(1.0)
        for i in range(MC_TRIALS):
            self._mc_costs[i] = Float32(0.0)
            self._mc_weeks[i] = Float32(0.0)

    # ==========================================================================
    # 1. v21-v25 Civil / Highway / Stormwater / Geotechnical Solver
    # ==========================================================================
    def v100_solve_civil(
        mut self,
        len_m: Float32,
        curve_rad_m: Float32,
        grade_pct: Float32,
        catchment_ha: Float32,
        rain_mm_hr: Float32,
        soil_phi_deg: Float32,
        soil_c_kpa: Float32,
    ) -> Float32:
        """Computes AASHTO clothoid spiral tangent/superelevation/SSD, Rational runoff Q,
        Manning storm pipe diameter & velocity, and Terzaghi pile bearing capacity q_u & safe load.
        Writes 16 metrics into `out_f32[0..15]` and returns safe pile load (kN)."""
        var L = _clamp_f32(len_m, Float32(20.0), Float32(50000.0))
        var R = _clamp_f32(curve_rad_m, Float32(25.0), Float32(10000.0))
        var G = _clamp_f32(grade_pct, Float32(-12.0), Float32(12.0))
        var g = G * Float32(0.01)
        var A_ha = _clamp_f32(catchment_ha, Float32(0.05), Float32(5000.0))
        var i_rain = _clamp_f32(rain_mm_hr, Float32(5.0), Float32(300.0))
        var phi_deg = _clamp_f32(soil_phi_deg, Float32(0.0), Float32(45.0))
        var c_kpa = _clamp_f32(soil_c_kpa, Float32(0.0), Float32(200.0))

        # --- Highway Geometry (AASHTO Green Book) ---
        # Design speed inferred from radius with e_max=0.08, f_max=0.14
        var v_kmh = _clamp_f32(sqrt(Float32(127.0) * R * Float32(0.22)), Float32(30.0), Float32(120.0))
        var e_dec = _clamp_f32((v_kmh * v_kmh) / (Float32(127.0) * R) - Float32(0.10), Float32(0.02), Float32(0.08))
        var e_pct = e_dec * Float32(100.0)

        # Clothoid Euler spiral length Ls (comfort rate C_j = 0.6 m/s^3)
        var ls_raw = (Float32(0.0214) * v_kmh * v_kmh * v_kmh) / (R * Float32(0.6))
        var ls_m = _clamp_f32(ls_raw, Float32(30.0), L * Float32(0.45))
        var p_shift = (ls_m * ls_m) / (Float32(24.0) * R)
        var k_off = ls_m * Float32(0.5) - (ls_m * ls_m * ls_m) / (Float32(240.0) * R * R)
        var delta_rad = _clamp_f32(L / R, Float32(0.15), Float32(1.5708))
        var spiral_tan_m = (R + p_shift) * tan(delta_rad * Float32(0.5)) + k_off

        # AASHTO Stopping Sight Distance (t_pr = 2.5 s, a = 3.4 m/s^2, g_0 = 9.81 m/s^2)
        var decel_term = max(Float32(0.05), Float32(3.4 / 9.81) + g)
        var ssd_m = Float32(0.278) * v_kmh * Float32(2.5) + (v_kmh * v_kmh) / (Float32(254.0) * decel_term)
        var earthwork_m3 = L * Float32(12.0) * (Float32(0.45) + abs(G) * Float32(0.18))

        # --- Rational Runoff & Manning Storm Pipe Sizing ---
        var c_runoff = Float32(0.65)
        var runoff_q = (c_runoff * i_rain * A_ha) / Float32(360.0)  # m^3/s
        var n_manning = Float32(0.013)
        var s_pipe = max(Float32(0.005), abs(g))
        # Full circular pipe: Q = (0.311686 / n) * D^(8/3) * sqrt(S)
        var d_req_m = pow((runoff_q * n_manning) / (Float32(0.311686) * sqrt(s_pipe)), Float32(0.375))
        var d_req_mm = d_req_m * Float32(1000.0)

        var std_pipes: Array[Float32, 15] = [
            Float32(300.0), Float32(375.0), Float32(450.0), Float32(525.0), Float32(600.0),
            Float32(750.0), Float32(900.0), Float32(1050.0), Float32(1200.0), Float32(1350.0),
            Float32(1500.0), Float32(1800.0), Float32(2100.0), Float32(2400.0), Float32(3000.0),
        ]
        var pipe_dia_mm = Float32(3000.0)
        var matched = False
        for k in range(15):
            if std_pipes[k] >= d_req_mm:
                pipe_dia_mm = std_pipes[k]
                matched = True
                break
        if not matched:
            pipe_dia_mm = ceil(d_req_mm / Float32(300.0)) * Float32(300.0)

        var pipe_d_m = pipe_dia_mm * Float32(0.001)
        var pipe_area = Float32(0.25) * V100_PI * pipe_d_m * pipe_d_m
        var pipe_vel_ms = runoff_q / max(Float32(1e-4), pipe_area)

        # --- Terzaghi / Vesic Foundation & Drilled Pile Bearing Capacity ---
        var phi = phi_deg * V100_DEG2RAD
        var tan_phi = tan(phi)
        var nq = exp(V100_PI * tan_phi) * pow(tan(V100_PI * Float32(0.25) + phi * Float32(0.5)), Float32(2.0))
        var nc = Float32(5.14)
        if phi_deg > Float32(0.5):
            nc = (nq - Float32(1.0)) / max(Float32(1e-4), tan_phi)
        var ng = Float32(2.0) * (nq + Float32(1.0)) * tan_phi

        var gamma_soil = Float32(19.0)  # kN/m^3
        var df_m = Float32(2.5)         # embedment depth m
        var pile_b_m = Float32(1.2)     # drilled shaft diameter m
        var pile_l_m = Float32(12.0)    # pile length m

        # Circular footing / pile base bearing capacity q_u (kPa)
        var qu_kpa = Float32(1.3) * c_kpa * nc + gamma_soil * df_m * nq + Float32(0.3) * gamma_soil * pile_b_m * ng
        var qa_kpa = qu_kpa / Float32(3.0)

        var base_area = Float32(0.25) * V100_PI * pile_b_m * pile_b_m
        var shaft_area = V100_PI * pile_b_m * pile_l_m
        var unit_skin = Float32(0.55) * c_kpa + Float32(0.5) * gamma_soil * (pile_l_m * Float32(0.5)) * tan(Float32(0.75) * phi)
        var pile_safe_kn = (qu_kpa * base_area + shaft_area * unit_skin) / Float32(3.0)

        self.out_f32[0] = v_kmh
        self.out_f32[1] = e_pct
        self.out_f32[2] = ls_m
        self.out_f32[3] = spiral_tan_m
        self.out_f32[4] = p_shift
        self.out_f32[5] = ssd_m
        self.out_f32[6] = runoff_q
        self.out_f32[7] = pipe_dia_mm
        self.out_f32[8] = pipe_vel_ms
        self.out_f32[9] = nc
        self.out_f32[10] = nq
        self.out_f32[11] = ng
        self.out_f32[12] = qu_kpa
        self.out_f32[13] = qa_kpa
        self.out_f32[14] = pile_safe_kn
        self.out_f32[15] = earthwork_m3
        return pile_safe_kn

    # ==========================================================================
    # 2. v22 — Bridge 3D Mesh Method Wrapper
    # ==========================================================================
    def v100_build_bridge_mesh[
        op: MutOrigin,
        on: MutOrigin,
        ou: MutOrigin,
        oi: MutOrigin,
    ](
        mut self,
        span_m: Float32,
        deck_w: Float32,
        arch_h: Float32,
        pos: Pointer[Float32, op],
        norm: Pointer[Float32, on],
        uv: Pointer[Float32, ou],
        idx: Pointer[UInt32, oi],
        mut vc: Int32,
        mut ic: Int32,
        max_v: Int32,
        max_i: Int32,
    ) -> Int32:
        """Builds the parabolic arched box-girder bridge mesh and stores mesh metrics in `out_f32[0..5]`."""
        var v_start = vc
        var emitted_idx = _build_bridge_mesh_impl(
            span_m, deck_w, arch_h, pos, norm, uv, idx, vc, ic, max_v, max_i
        )
        var span = _clamp_f32(span_m, Float32(16.0), Float32(240.0))
        var dw = _clamp_f32(deck_w, Float32(6.0), Float32(32.0))
        var ah = _clamp_f32(arch_h, Float32(1.5), Float32(36.0))
        var conc_vol_m3 = span * dw * Float32(0.82) + span * ah * Float32(0.45)
        self.out_f32[0] = span
        self.out_f32[1] = dw
        self.out_f32[2] = ah
        self.out_f32[3] = Float32(vc - v_start)
        self.out_f32[4] = Float32(emitted_idx) / Float32(3.0)
        self.out_f32[5] = conc_vol_m3
        return emitted_idx

    # ==========================================================================
    # 3. v31 Wind CFD & v32 Seismic Response Spectrum / Base Isolation Solver
    # ==========================================================================
    def v100_solve_wind_seismic(
        mut self,
        bldg_h: Float32,
        bldg_w: Float32,
        bldg_d: Float32,
        wind_ms: Float32,
        sds_g: Float32,
        sd1_g: Float32,
        damping_ratio: Float32,
        base_isolated: Int32,
    ) -> Float32:
        """Computes ASCE 7-22 wind stagnation pressure, C_p, Lawson pedestrian comfort,
        fundamental period T_1, response spectrum S_a(T_1), seismic base shear, and peak roof drift %.
        Writes 16 metrics into `out_f32[0..15]` and returns peak roof drift %."""
        var H = _clamp_f32(bldg_h, Float32(4.0), Float32(600.0))
        var W = _clamp_f32(bldg_w, Float32(6.0), Float32(200.0))
        var D = _clamp_f32(bldg_d, Float32(6.0), Float32(200.0))
        var V = _clamp_f32(wind_ms, Float32(5.0), Float32(100.0))
        var sds = _clamp_f32(sds_g, Float32(0.05), Float32(3.0))
        var sd1 = _clamp_f32(sd1_g, Float32(0.02), Float32(2.0))
        var zeta = _clamp_f32(damping_ratio, Float32(0.01), Float32(0.35))
        var iso = base_isolated != Int32(0)

        # --- v31 Wind Aerodynamics (ASCE 7-22 Exposure C) ---
        var kz = Float32(2.01) * pow(max(Float32(4.6), H) / Float32(274.32), Float32(2.0 / 9.5))
        var qz_kpa = Float32(0.5) * Float32(1.225) * kz * Float32(0.85) * V * V * Float32(0.001)
        var cp_wind = Float32(0.80)
        var dw_ratio = D / W
        var cp_lee = Float32(-0.50)
        if dw_ratio >= Float32(4.0):
            cp_lee = Float32(-0.20)
        elif dw_ratio >= Float32(2.0):
            cp_lee = Float32(-0.30) + Float32(0.05) * (dw_ratio - Float32(2.0))
        elif dw_ratio > Float32(1.0):
            cp_lee = Float32(-0.50) + Float32(0.20) * (dw_ratio - Float32(1.0))

        var gf = Float32(0.85) + Float32(0.08) * min(Float32(1.5), H / Float32(100.0))
        var wind_shear_kn = qz_kpa * gf * (cp_wind - cp_lee) * W * H
        var vortex_hz = Float32(0.12) * V / W

        # Lawson pedestrian comfort wind speed (serviceability mean wind + downwash/corner speedup)
        var ped_wind_ms = Float32(0.16) * V * (
            Float32(1.0) + Float32(0.28) * log(Float32(1.0) + H / Float32(25.0))
        ) * (Float32(1.0) + Float32(0.12) * min(Float32(2.0), W / D))
        var lawson_grade = Float32(0.0)
        if ped_wind_ms >= Float32(10.0):
            lawson_grade = Float32(4.0)
        elif ped_wind_ms >= Float32(8.0):
            lawson_grade = Float32(3.0)
        elif ped_wind_ms >= Float32(6.0):
            lawson_grade = Float32(2.0)
        elif ped_wind_ms >= Float32(4.0):
            lawson_grade = Float32(1.0)

        # --- v32 Seismic Response Spectrum & Base Isolation (ASCE 7-22 Ch. 12 & 17) ---
        var t1_fix = Float32(0.0724) * pow(H, Float32(0.80))
        var t1 = t1_fix
        var zeta_eff = zeta
        if iso:
            t1 = max(Float32(2.2), Float32(2.5) * t1_fix)
            zeta_eff = max(zeta, Float32(0.18))

        var bd = pow(zeta_eff / Float32(0.05), Float32(0.30))
        var ts = sd1 / max(Float32(0.01), sds)
        var t0 = Float32(0.2) * ts
        var tl = Float32(8.0)

        var sa_raw: Float32
        if t1 < t0:
            sa_raw = sds * (Float32(0.4) + Float32(0.6) * (t1 / max(Float32(1e-4), t0)))
        elif t1 <= ts:
            sa_raw = sds
        elif t1 <= tl:
            sa_raw = sd1 / t1
        else:
            sa_raw = (sd1 * tl) / (t1 * t1)
        var sa_g = sa_raw / max(Float32(0.65), bd)

        var num_floors = max(Float32(1.0), H / Float32(3.8))
        var seis_weight_kn = num_floors * W * D * Float32(7.8)
        # Consistent design base shear scaling so base isolation directly shows seismic force drop
        var base_shear_kn = (sa_g / Float32(4.0)) * seis_weight_kn

        # Spectral displacement and superstructure peak roof drift %
        var omega_inv = t1 / V100_TWO_PI
        var sd_m = sa_g * Float32(9.81) * omega_inv * omega_inv
        var roof_drift_pct: Float32
        var iso_disp_mm = Float32(0.0)
        if iso:
            # Base isolators absorb ~82% of spectral displacement; superstructure deforms at T1_fix
            iso_disp_mm = Float32(0.82) * sd_m * Float32(1000.0)
            var om_fix_inv = t1_fix / V100_TWO_PI
            var super_disp_m = Float32(1.30) * sa_g * Float32(9.81) * om_fix_inv * om_fix_inv
            roof_drift_pct = (super_disp_m / H) * Float32(100.0)
        else:
            roof_drift_pct = (Float32(1.30) * sd_m / H) * Float32(100.0)

        var drift_pass = Float32(1.0) if roof_drift_pct <= Float32(2.0) else Float32(0.0)

        self.out_f32[0] = qz_kpa
        self.out_f32[1] = cp_wind
        self.out_f32[2] = cp_lee
        self.out_f32[3] = wind_shear_kn
        self.out_f32[4] = ped_wind_ms
        self.out_f32[5] = lawson_grade
        self.out_f32[6] = vortex_hz
        self.out_f32[7] = t1
        self.out_f32[8] = sa_g
        self.out_f32[9] = base_shear_kn
        self.out_f32[10] = roof_drift_pct
        self.out_f32[11] = iso_disp_mm
        self.out_f32[12] = seis_weight_kn
        self.out_f32[13] = zeta_eff
        self.out_f32[14] = drift_pass
        self.out_f32[15] = Float32(1.0) if iso else Float32(0.0)
        return roof_drift_pct

    # ==========================================================================
    # 4. v33 — 8,760-Hr Annual Building Energy + PV + BESS Dispatch Solver
    # ==========================================================================
    def v100_solve_energy_8760(
        mut self,
        floor_area_m2: Float32,
        u_wall: Float32,
        wwr: Float32,
        pv_kw: Float32,
        bess_kwh: Float32,
        latitude_deg: Float32,
    ) -> Float32:
        """Runs a full 8,760-hour (365x24) hourly building thermal, solar, PV & BESS simulation.
        Stores 12 monthly net loads (MWh) in `energy_monthly[0..11]`, 16 annual KPIs in
        `out_f32[0..15]`, and returns gross EUI (kWh/m2/yr)."""
        var area = _clamp_f32(floor_area_m2, Float32(50.0), Float32(500000.0))
        var u_w = _clamp_f32(u_wall, Float32(0.10), Float32(3.50))
        var wwr_c = _clamp_f32(wwr, Float32(0.05), Float32(0.85))
        var pv_cap = _clamp_f32(pv_kw, Float32(0.0), Float32(20000.0))
        var bess_cap = _clamp_f32(bess_kwh, Float32(0.0), Float32(50000.0))
        var lat_deg = _clamp_f32(latitude_deg, Float32(-60.0), Float32(60.0))
        var lat_rad = lat_deg * V100_DEG2RAD
        var sin_lat = sin(lat_rad)
        var cos_lat = cos(lat_rad)
        var abs_lat = abs(lat_deg)
        var hemi = Float32(1.0) if lat_deg >= Float32(0.0) else Float32(-1.0)

        # 4-story commercial thermal envelope geometry
        var footprint = area * Float32(0.25)
        var perim = Float32(4.0) * sqrt(footprint)
        var a_fac = perim * Float32(14.4)
        var a_win = a_fac * wwr_c
        var a_opaq = a_fac * (Float32(1.0) - wwr_c)
        var ua_wk = a_opaq * u_w + a_win * Float32(1.65) + footprint * (u_w * Float32(0.65)) + Float32(0.49) * area
        var shgc = Float32(0.38)

        var month_days: Array[Int32, 12] = [
            Int32(31), Int32(28), Int32(31), Int32(30), Int32(31), Int32(30),
            Int32(31), Int32(31), Int32(30), Int32(31), Int32(30), Int32(31),
        ]
        for m in range(12):
            self.energy_monthly[m] = Float32(0.0)

        var soc = bess_cap * Float32(0.50)
        var soc_min = bess_cap * Float32(0.10)
        var soc_max = bess_cap * Float32(0.95)
        var p_bess_max = bess_cap * Float32(0.50)
        var eta_c = Float32(0.95)
        var eta_d = Float32(0.95)
        var peak_shave_kw = area * Float32(0.022)  # ~22 W/m2 dispatch threshold

        var ann_load_kwh = Float32(0.0)
        var ann_pv_kwh = Float32(0.0)
        var ann_heat_kwh = Float32(0.0)
        var ann_cool_kwh = Float32(0.0)
        var ann_light_kwh = Float32(0.0)
        var ann_plug_kwh = Float32(0.0)
        var ann_imp_kwh = Float32(0.0)
        var ann_exp_kwh = Float32(0.0)
        var ann_bess_dis = Float32(0.0)
        var peak_grid_kw = Float32(0.0)
        var peak_no_bess_kw = Float32(0.0)

        var t_ann_mean = Float32(24.0) - Float32(0.34) * abs_lat
        var t_seas_amp = Float32(4.0) + Float32(0.22) * abs_lat

        var day_idx = Int(0)
        for m in range(12):
            var mdays = Int(month_days[m])
            var m_net_kwh = Float32(0.0)
            for _ in range(mdays):
                var d_f = Float32(day_idx)
                var decl = Float32(23.45) * V100_DEG2RAD * sin(V100_TWO_PI * (Float32(284.0) + d_f) / Float32(365.0))
                var sin_dec = sin(decl)
                var cos_dec = cos(decl)
                var t_day_mean = t_ann_mean - hemi * t_seas_amp * cos(V100_TWO_PI * (d_f - Float32(15.0)) / Float32(365.0))
                var cloud = Float32(0.80) + Float32(0.20) * sin(d_f * Float32(0.47)) * cos(d_f * Float32(0.19))
                var is_wknd = (day_idx % 7) >= 5

                for h in range(24):
                    var h_f = Float32(h)
                    var ha = (h_f - Float32(12.0)) * Float32(15.0) * V100_DEG2RAD
                    var sin_el = sin_lat * sin_dec + cos_lat * cos_dec * cos(ha)
                    var ghi = max(Float32(0.0), Float32(1020.0) * sin_el * cloud)
                    var t_amb = t_day_mean + Float32(5.5) * sin(V100_TWO_PI * (h_f - Float32(9.0)) / Float32(24.0))

                    var occ = Float32(0.12)
                    if not is_wknd:
                        if h >= 8 and h <= 17:
                            occ = Float32(0.92)
                        elif (h >= 6 and h <= 7) or (h >= 18 and h <= 20):
                            occ = Float32(0.35)

                    var lpd = Float32(7.5) * occ
                    var epd = Float32(8.5) * (Float32(0.25) + Float32(0.75) * occ)
                    var p_light = lpd * area * Float32(0.001)
                    var p_plug = epd * area * Float32(0.001)

                    var q_int_w = (lpd + epd + Float32(4.0) * occ) * area
                    var q_sol_w = ghi * Float32(0.55) * a_win * shgc

                    var t_hsp = Float32(20.5) if occ > Float32(0.3) else Float32(16.0)
                    var t_csp = Float32(24.0) if occ > Float32(0.3) else Float32(28.0)

                    var p_heat = Float32(0.0)
                    var p_cool = Float32(0.0)
                    var q_h_req = ua_wk * (t_hsp - t_amb) - q_int_w - q_sol_w
                    if q_h_req > Float32(0.0):
                        p_heat = (q_h_req * Float32(0.001)) / Float32(3.2)  # Heat pump COP 3.2
                    else:
                        var q_c_req = ua_wk * (t_amb - t_csp) + q_int_w + q_sol_w
                        if q_c_req > Float32(0.0):
                            p_cool = (q_c_req * Float32(0.001)) / Float32(3.8)  # Chiller COP 3.8

                    var p_load = p_heat + p_cool + p_light + p_plug

                    # Temperature-derated rooftop PV
                    var t_cell = t_amb + Float32(0.025) * ghi
                    var temp_derate = max(Float32(0.70), Float32(1.0) - Float32(0.004) * (t_cell - Float32(25.0)))
                    var p_pv = pv_cap * (ghi * Float32(0.001)) * Float32(0.84) * temp_derate

                    var net0 = p_load - p_pv
                    if net0 > peak_no_bess_kw:
                        peak_no_bess_kw = net0

                    # BESS SOC dispatch
                    var p_chg = Float32(0.0)
                    var p_dis = Float32(0.0)
                    if bess_cap > Float32(0.1):
                        if net0 < Float32(0.0):
                            var room = max(Float32(0.0), soc_max - soc)
                            p_chg = min(-net0, min(p_bess_max, room / eta_c))
                            soc += p_chg * eta_c
                        elif (h >= 16 and h <= 21) or net0 > peak_shave_kw:
                            var avail = max(Float32(0.0), soc - soc_min)
                            var want = net0 if (h >= 16 and h <= 21) else (net0 - peak_shave_kw)
                            p_dis = min(max(Float32(0.0), want), min(p_bess_max, avail * eta_d))
                            soc -= p_dis / eta_d
                            ann_bess_dis += p_dis

                    var p_grid = net0 + p_chg - p_dis
                    ann_load_kwh += p_load
                    ann_pv_kwh += p_pv
                    ann_heat_kwh += p_heat
                    ann_cool_kwh += p_cool
                    ann_light_kwh += p_light
                    ann_plug_kwh += p_plug
                    m_net_kwh += p_grid
                    if p_grid > Float32(0.0):
                        ann_imp_kwh += p_grid
                        if p_grid > peak_grid_kw:
                            peak_grid_kw = p_grid
                    else:
                        ann_exp_kwh += -p_grid
                day_idx += 1
            self.energy_monthly[m] = m_net_kwh * Float32(0.001)  # MWh

        var ann_total_mwh = ann_load_kwh * Float32(0.001)
        var eui = ann_load_kwh / area
        var net_eui = (ann_imp_kwh - ann_exp_kwh) / area
        var pv_gen_mwh = ann_pv_kwh * Float32(0.001)
        var pv_offset_pct = min(Float32(100.0), (ann_pv_kwh / max(Float32(1.0), ann_load_kwh)) * Float32(100.0))
        var bess_cycles = ann_bess_dis / max(Float32(1.0), bess_cap * Float32(0.85)) if bess_cap > Float32(0.1) else Float32(0.0)
        var ann_co2_t = ann_imp_kwh * Float32(0.00038)  # 0.38 kgCO2/kWh grid factor -> metric tons

        self.out_f32[0] = ann_total_mwh
        self.out_f32[1] = eui
        self.out_f32[2] = net_eui
        self.out_f32[3] = pv_gen_mwh
        self.out_f32[4] = pv_offset_pct
        self.out_f32[5] = peak_grid_kw
        self.out_f32[6] = peak_no_bess_kw
        self.out_f32[7] = ann_imp_kwh * Float32(0.001)
        self.out_f32[8] = ann_exp_kwh * Float32(0.001)
        self.out_f32[9] = ann_heat_kwh * Float32(0.001)
        self.out_f32[10] = ann_cool_kwh * Float32(0.001)
        self.out_f32[11] = ann_light_kwh * Float32(0.001)
        self.out_f32[12] = ann_plug_kwh * Float32(0.001)
        self.out_f32[13] = bess_cycles
        self.out_f32[14] = ann_co2_t
        self.out_f32[15] = Float32(8760.0)
        return eui

    # ==========================================================================
    # 5. v36 Hygrothermal Glaser & v39 Real Q4-FEA SIMP Topology Optimizer
    # ==========================================================================
    def _simp_apply_k(mut self, penal: Float32, e_min: Float32):
        """Matrix-free K(x) * p -> _pcg_ap over 16x8 Q4 elements (306 DOFs)."""
        for i in range(SIMP_NDOF):
            self._pcg_ap[i] = Float32(0.0)
        var de = Float32(1.0) - e_min

        for ey in range(SIMP_NY):
            for ex in range(SIMP_NX):
                var rho = self.topo_grid[ey * SIMP_NX + ex]
                var ee = e_min + pow(rho, penal) * de
                var n0 = ex * (SIMP_NY + 1) + ey
                var n1 = (ex + 1) * (SIMP_NY + 1) + ey
                var n2 = n1 + 1
                var n3 = n0 + 1
                var dofs: Array[Int32, 8] = [
                    Int32(2 * n0), Int32(2 * n0 + 1),
                    Int32(2 * n1), Int32(2 * n1 + 1),
                    Int32(2 * n2), Int32(2 * n2 + 1),
                    Int32(2 * n3), Int32(2 * n3 + 1),
                ]
                var pe: Array[Float32, 8] = [
                    self._pcg_p[Int(dofs[0])], self._pcg_p[Int(dofs[1])],
                    self._pcg_p[Int(dofs[2])], self._pcg_p[Int(dofs[3])],
                    self._pcg_p[Int(dofs[4])], self._pcg_p[Int(dofs[5])],
                    self._pcg_p[Int(dofs[6])], self._pcg_p[Int(dofs[7])],
                ]
                for r in range(8):
                    var rd = Int(dofs[r])
                    if _simp_dof_fixed(rd):
                        continue
                    var acc = Float32(0.0)
                    for c in range(8):
                        acc += _q4_ke_entry(r, c) * pe[c]
                    self._pcg_ap[rd] += ee * acc

    def _simp_solve_fea(mut self, penal: Float32, e_min: Float32) -> Float32:
        """Solves K(x) u = f via Jacobi-preconditioned Conjugate Gradient, returning compliance."""
        var de = Float32(1.0) - e_min
        var ke_diag = _q4_ke_entry(0, 0)

        # Assemble diagonal Jacobi preconditioner
        for i in range(SIMP_NDOF):
            self._pcg_d[i] = Float32(0.0)
        for ey in range(SIMP_NY):
            for ex in range(SIMP_NX):
                var ee = e_min + pow(self.topo_grid[ey * SIMP_NX + ex], penal) * de
                var diag_e = ee * ke_diag
                var n0 = ex * (SIMP_NY + 1) + ey
                var n1 = (ex + 1) * (SIMP_NY + 1) + ey
                var n2 = n1 + 1
                var n3 = n0 + 1
                self._pcg_d[2 * n0] += diag_e;     self._pcg_d[2 * n0 + 1] += diag_e
                self._pcg_d[2 * n1] += diag_e;     self._pcg_d[2 * n1 + 1] += diag_e
                self._pcg_d[2 * n2] += diag_e;     self._pcg_d[2 * n2 + 1] += diag_e
                self._pcg_d[2 * n3] += diag_e;     self._pcg_d[2 * n3 + 1] += diag_e

        for i in range(SIMP_NDOF):
            if _simp_dof_fixed(i) or self._pcg_d[i] < Float32(1e-9):
                self._pcg_d[i] = Float32(0.0)
                self._pcg_u[i] = Float32(0.0)
            else:
                self._pcg_d[i] = Float32(1.0) / self._pcg_d[i]

        # Warm-start residual: r = f - K*u (load f[1] = 1.0 downward at top-left crown)
        for i in range(SIMP_NDOF):
            self._pcg_p[i] = self._pcg_u[i]
        self._simp_apply_k(penal, e_min)

        var rz_old = Float32(0.0)
        for i in range(SIMP_NDOF):
            var fi = Float32(1.0) if i == 1 else Float32(0.0)
            var ri = Float32(0.0) if _simp_dof_fixed(i) else (fi - self._pcg_ap[i])
            self._pcg_r[i] = ri
            var zi = ri * self._pcg_d[i]
            self._pcg_z[i] = zi
            self._pcg_p[i] = zi
            rz_old += ri * zi

        # 70 Jacobi-PCG iterations (converges 306 DOFs to < 1e-5 residual)
        for _ in range(70):
            if rz_old < Float32(1e-10):
                break
            self._simp_apply_k(penal, e_min)
            var pap = Float32(0.0)
            for i in range(SIMP_NDOF):
                pap += self._pcg_p[i] * self._pcg_ap[i]
            if pap <= Float32(1e-12):
                break
            var alpha = rz_old / pap
            var rz_new = Float32(0.0)
            for i in range(SIMP_NDOF):
                self._pcg_u[i] += alpha * self._pcg_p[i]
                var ri = self._pcg_r[i] - alpha * self._pcg_ap[i]
                self._pcg_r[i] = ri
                var zi = ri * self._pcg_d[i]
                self._pcg_z[i] = zi
                rz_new += ri * zi
            var beta = rz_new / max(Float32(1e-12), rz_old)
            for i in range(SIMP_NDOF):
                self._pcg_p[i] = self._pcg_z[i] + beta * self._pcg_p[i]
            rz_old = rz_new

        return max(Float32(1e-6), self._pcg_u[1])

    def v100_solve_simp_topo(
        mut self,
        vol_frac: Float32,
        iters: Int32,
        t_in_c: Float32,
        rh_in_pct: Float32,
        t_out_c: Float32,
        wall_r_val: Float32,
    ) -> Float32:
        """Runs iterative Q4-FEA SIMP optimality-criteria topology optimization on a 16x8
        MBB arch/truss domain (`topo_grid[0..127]` in `[0.05, 1.0]`) + Glaser hygrothermal
        wall dew-point margin analysis. Writes 16 metrics to `out_f32[0..15]`, returns compliance."""
        var vf = _clamp_f32(vol_frac, Float32(0.18), Float32(0.85))
        var n_iters = _clamp_i(Int(iters), 1, 40)
        var penal = Float32(3.0)
        var e_min = Float32(1e-3)
        var de = Float32(1.0) - e_min
        var r_min = Float32(1.5)
        var rho_min = Float32(0.05)

        for i in range(SIMP_NELEM):
            self.topo_grid[i] = vf
        for i in range(SIMP_NDOF):
            self._pcg_u[i] = Float32(0.0)

        var init_comp = Float32(0.0)

        for it in range(n_iters):
            var comp = self._simp_solve_fea(penal, e_min)
            if it == 0:
                init_comp = comp

            # Compute exact element compliance sensitivities: dc/dx_e = -p * x^(p-1) * de * u_e^T K_e u_e
            for ey in range(SIMP_NY):
                for ex in range(SIMP_NX):
                    var eid = ey * SIMP_NX + ex
                    var rho = self.topo_grid[eid]
                    var n0 = ex * (SIMP_NY + 1) + ey
                    var n1 = (ex + 1) * (SIMP_NY + 1) + ey
                    var n2 = n1 + 1
                    var n3 = n0 + 1
                    var ue: Array[Float32, 8] = [
                        self._pcg_u[2 * n0], self._pcg_u[2 * n0 + 1],
                        self._pcg_u[2 * n1], self._pcg_u[2 * n1 + 1],
                        self._pcg_u[2 * n2], self._pcg_u[2 * n2 + 1],
                        self._pcg_u[2 * n3], self._pcg_u[2 * n3 + 1],
                    ]
                    var ce = Float32(0.0)
                    for r in range(8):
                        var row_dot = Float32(0.0)
                        for c in range(8):
                            row_dot += _q4_ke_entry(r, c) * ue[c]
                        ce += ue[r] * row_dot
                    self._simp_sens[eid] = -penal * pow(rho, penal - Float32(1.0)) * de * max(Float32(0.0), ce)

            # Mesh-independency cone sensitivity filter (radius r_min = 1.5)
            for ey in range(SIMP_NY):
                for ex in range(SIMP_NX):
                    var eid = ey * SIMP_NX + ex
                    var sum_w = Float32(0.0)
                    var sum_val = Float32(0.0)
                    var y0 = max(0, ey - 1)
                    var y1 = min(SIMP_NY - 1, ey + 1)
                    var x0 = max(0, ex - 1)
                    var x1 = min(SIMP_NX - 1, ex + 1)
                    for jy in range(y0, y1 + 1):
                        for jx in range(x0, x1 + 1):
                            var dx = Float32(ex - jx)
                            var dy = Float32(ey - jy)
                            var w = max(Float32(0.0), r_min - sqrt(dx * dx + dy * dy))
                            var jid = jy * SIMP_NX + jx
                            sum_w += w
                            sum_val += w * self.topo_grid[jid] * self._simp_sens[jid]
                    self._simp_filt[eid] = sum_val / max(Float32(1e-6), self.topo_grid[eid] * sum_w)

            # Optimality Criteria (OC) update with bisection on Lagrange multiplier lmid
            var l1 = Float32(1e-6)
            var l2 = Float32(1e5)
            var move = Float32(0.20)
            var target_sum = vf * Float32(SIMP_NELEM)
            for _ in range(28):
                var lmid = Float32(0.5) * (l1 + l2)
                var vol_sum = Float32(0.0)
                for i in range(SIMP_NELEM):
                    var xi = self.topo_grid[i]
                    var be = max(Float32(1e-6), -self._simp_filt[i] / max(Float32(1e-9), lmid))
                    var x_cand = xi * sqrt(be)
                    var x_lo = max(rho_min, xi - move)
                    var x_hi = min(Float32(1.0), xi + move)
                    vol_sum += _clamp_f32(x_cand, x_lo, x_hi)
                if vol_sum > target_sum:
                    l1 = lmid
                else:
                    l2 = lmid

            var l_opt = Float32(0.5) * (l1 + l2)
            for i in range(SIMP_NELEM):
                var xi = self.topo_grid[i]
                var be = max(Float32(1e-6), -self._simp_filt[i] / max(Float32(1e-9), l_opt))
                var x_lo = max(rho_min, xi - move)
                var x_hi = min(Float32(1.0), xi + move)
                self.topo_grid[i] = _clamp_f32(xi * sqrt(be), x_lo, x_hi)

        # Evaluate final compliance on converged densities
        var final_comp = self._simp_solve_fea(penal, e_min)

        var mean_rho = Float32(0.0)
        var solid_cells = Int(0)
        var void_cells = Int(0)
        for i in range(SIMP_NELEM):
            var rv = self.topo_grid[i]
            mean_rho += rv
            if rv > Float32(0.50):
                solid_cells += 1
            elif rv < Float32(0.15):
                void_cells += 1
        mean_rho /= Float32(SIMP_NELEM)

        var max_disp = Float32(0.0)
        for i in range(SIMP_NDOF):
            var av = abs(self._pcg_u[i])
            if av > max_disp:
                max_disp = av
        var stiff_gain_pct = ((init_comp - final_comp) / max(Float32(1e-6), init_comp)) * Float32(100.0)

        # --- v36 Hygrothermal Glaser Wall Dew-Point Margin ---
        var tin = _clamp_f32(t_in_c, Float32(5.0), Float32(35.0))
        var rhin = _clamp_f32(rh_in_pct, Float32(10.0), Float32(98.0))
        var tout = _clamp_f32(t_out_c, Float32(-45.0), Float32(45.0))
        var r_tot = max(Float32(0.5), wall_r_val) + Float32(0.17)  # + R_si(0.13) + R_se(0.04)

        var psat_in = Float32(610.78) * exp((Float32(17.27) * tin) / (tin + Float32(237.3)))
        var pv_in = (rhin * Float32(0.01)) * psat_in
        var alpha_in = log(max(Float32(1e-4), pv_in / Float32(610.78)))
        var dew_in = (Float32(237.3) * alpha_in) / max(Float32(0.1), Float32(17.27) - alpha_in)

        var t_si = tin - (tin - tout) * (Float32(0.13) / r_tot)
        var surf_dew_margin = t_si - dew_in

        # Interstitial sheathing interface (25% exterior continuous insulation + Class II vapor retarder)
        var r_ext_ci = Float32(0.04) + Float32(0.25) * max(Float32(0.5), wall_r_val)
        var t_iface = tout + (tin - tout) * (r_ext_ci / r_tot)
        var psat_out = Float32(610.78) * exp((Float32(17.27) * tout) / (tout + Float32(237.3)))
        var pv_out = Float32(0.75) * psat_out
        var pv_iface = pv_out + Float32(0.10) * (pv_in - pv_out)
        var alpha_if = log(max(Float32(1e-4), pv_iface / Float32(610.78)))
        var dew_iface = (Float32(237.3) * alpha_if) / max(Float32(0.1), Float32(17.27) - alpha_if)
        var glaser_margin = t_iface - dew_iface

        var mold_risk = _clamp_f32((Float32(3.0) - min(surf_dew_margin, glaser_margin)) / Float32(6.0), Float32(0.0), Float32(1.0))
        var glaser_pass = Float32(1.0) if (surf_dew_margin > Float32(1.5) and glaser_margin > Float32(0.0)) else Float32(0.0)

        self.out_f32[0] = final_comp
        self.out_f32[1] = init_comp
        self.out_f32[2] = stiff_gain_pct
        self.out_f32[3] = mean_rho
        self.out_f32[4] = Float32(solid_cells)
        self.out_f32[5] = Float32(void_cells)
        self.out_f32[6] = Float32(n_iters)
        self.out_f32[7] = max_disp
        self.out_f32[8] = dew_in
        self.out_f32[9] = t_si
        self.out_f32[10] = surf_dew_margin
        self.out_f32[11] = t_iface
        self.out_f32[12] = glaser_margin
        self.out_f32[13] = pv_in
        self.out_f32[14] = mold_risk
        self.out_f32[15] = glaser_pass
        return final_comp

    # ==========================================================================
    # 6. v57 — 1,000-Trial Deterministic Monte Carlo Cost & Schedule Risk
    # ==========================================================================
    def v100_solve_monte_carlo(
        mut self,
        base_cost_usd: Float32,
        base_weeks: Float32,
        steel_sigma: Float32,
        labor_sigma: Float32,
        weather_sigma: Float32,
        seed: Int32,
    ) -> Float32:
        """Runs 1,000 deterministic xorshift32 Box-Muller correlated risk trials.
        Stores 16-bin cost histogram in `mc_hist[0..15]`, exact mean/P50/P80/P90 cost
        and weeks in `out_f32[0..15]`, and returns P80 cost ($)."""
        var c0 = max(Float32(1000.0), base_cost_usd)
        var w0 = max(Float32(1.0), base_weeks)
        var s_st = _clamp_f32(steel_sigma, Float32(0.0), Float32(0.50))
        var s_lb = _clamp_f32(labor_sigma, Float32(0.0), Float32(0.50))
        var s_wx = _clamp_f32(weather_sigma, Float32(0.0), Float32(0.50))

        var rng = UInt32(seed) ^ UInt32(0x9E3779B9)
        if rng == UInt32(0):
            rng = UInt32(0x13579BDF)

        var sum_c = Float32(0.0)
        var sum_w = Float32(0.0)
        var on_budget = Int(0)
        var on_time = Int(0)

        for t in range(MC_TRIALS):
            # Generate 4 standard normal draws via 2 Box-Muller pairs
            var u1 = _rand_u01(rng)
            var u2 = _rand_u01(rng)
            var r1 = sqrt(Float32(-2.0) * log(u1))
            var a1 = V100_TWO_PI * u2
            var z0 = r1 * cos(a1)
            var z1 = r1 * sin(a1)

            var u3 = _rand_u01(rng)
            var u4 = _rand_u01(rng)
            var z2 = sqrt(Float32(-2.0) * log(u3)) * cos(V100_TWO_PI * u4)

            # Cholesky-correlated steel / labor / weather risk shocks
            var e_steel = z0
            var e_labor = Float32(0.45) * z0 + Float32(0.89302855) * z1
            var e_weather = Float32(0.35) * e_labor + Float32(0.9367497) * z2

            var w_tr = w0 * exp(
                Float32(0.45) * s_lb * e_labor
                + Float32(0.65) * s_wx * e_weather
                + Float32(0.20) * s_st * e_steel
                + Float32(0.02)
            )
            var prolong = max(Float32(0.0), (w_tr - w0) / w0)
            var c_tr = c0 * (
                Float32(0.32) * exp(s_st * e_steel)
                + Float32(0.42) * exp(s_lb * e_labor)
                + Float32(0.26) * (Float32(1.0) + Float32(0.60) * prolong + Float32(0.25) * s_wx * max(Float32(0.0), e_weather))
            )

            self._mc_costs[t] = c_tr
            self._mc_weeks[t] = w_tr
            sum_c += c_tr
            sum_w += w_tr
            if c_tr <= c0:
                on_budget += 1
            if w_tr <= w0:
                on_time += 1

        var mean_c = sum_c / Float32(MC_TRIALS)
        var mean_w = sum_w / Float32(MC_TRIALS)

        var var_c = Float32(0.0)
        var var_w = Float32(0.0)
        for t in range(MC_TRIALS):
            var dc = self._mc_costs[t] - mean_c
            var dw = self._mc_weeks[t] - mean_w
            var_c += dc * dc
            var_w += dw * dw
        var std_c = sqrt(var_c / Float32(MC_TRIALS))
        var std_w = sqrt(var_w / Float32(MC_TRIALS))

        # Exact quantiles via in-place zero-recursion Shellsort
        _shellsort_1000(self._mc_costs)
        _shellsort_1000(self._mc_weeks)

        var c_min = self._mc_costs[0]
        var c_max = self._mc_costs[MC_TRIALS - 1]
        var c_p50 = Float32(0.5) * (self._mc_costs[499] + self._mc_costs[500])
        var c_p80 = self._mc_costs[799]
        var c_p90 = self._mc_costs[899]

        var w_p50 = Float32(0.5) * (self._mc_weeks[499] + self._mc_weeks[500])
        var w_p80 = self._mc_weeks[799]
        var w_p90 = self._mc_weeks[899]

        for b in range(16):
            self.mc_hist[b] = Float32(0.0)
        var span_c = max(Float32(1.0), c_max - c_min)
        for t in range(MC_TRIALS):
            var frac = (self._mc_costs[t] - c_min) / span_c
            var bi = _clamp_i(Int(floor(frac * Float32(16.0))), 0, 15)
            self.mc_hist[bi] += Float32(1.0)

        var cont_p80_pct = ((c_p80 - c0) / c0) * Float32(100.0)

        self.out_f32[0] = mean_c
        self.out_f32[1] = c_p50
        self.out_f32[2] = c_p80
        self.out_f32[3] = c_p90
        self.out_f32[4] = std_c
        self.out_f32[5] = c_min
        self.out_f32[6] = c_max
        self.out_f32[7] = cont_p80_pct
        self.out_f32[8] = mean_w
        self.out_f32[9] = w_p50
        self.out_f32[10] = w_p80
        self.out_f32[11] = w_p90
        self.out_f32[12] = std_w
        self.out_f32[13] = Float32(on_budget) * Float32(0.1)  # % of 1000 trials
        self.out_f32[14] = Float32(on_time) * Float32(0.1)
        self.out_f32[15] = Float32(MC_TRIALS)
        return c_p80

    # ==========================================================================
    # 7. v71 — 24-Hr Microgrid V2B / BESS Peak-Shaving Dispatch Solver
    # ==========================================================================
    def v100_solve_microgrid_24h(
        mut self,
        peak_load_kw: Float32,
        pv_kw: Float32,
        bess_kwh: Float32,
        v2b_evs: Int32,
        tariff_peak_usd: Float32,
        demand_charge_kw: Float32,
    ) -> Float32:
        """Simulates 24 hourly steps of commercial load + PV + bidirectional V2B EVs + BESS
        peak shaving. Writes net grid kW per hour to `microgrid_24h[0..23]`, 16 KPIs to
        `out_f32[0..15]`, and returns peak demand reduction %."""
        var p_pk = _clamp_f32(peak_load_kw, Float32(20.0), Float32(20000.0))
        var pv_cap = _clamp_f32(pv_kw, Float32(0.0), Float32(20000.0))
        var bess_cap = _clamp_f32(bess_kwh, Float32(0.0), Float32(50000.0))
        var n_evs = _clamp_i(Int(v2b_evs), 0, 500)
        var tou_peak = _clamp_f32(tariff_peak_usd, Float32(0.05), Float32(1.50))
        var tou_off = tou_peak * Float32(0.42)
        var dem_chg = _clamp_f32(demand_charge_kw, Float32(0.0), Float32(80.0))

        # Normalized 24-hour commercial building load profile
        var shape: Array[Float32, 24] = [
            Float32(0.34), Float32(0.32), Float32(0.31), Float32(0.31), Float32(0.33), Float32(0.38),
            Float32(0.48), Float32(0.64), Float32(0.80), Float32(0.88), Float32(0.93), Float32(0.96),
            Float32(0.97), Float32(0.99), Float32(1.00), Float32(0.99), Float32(0.96), Float32(0.89),
            Float32(0.78), Float32(0.68), Float32(0.58), Float32(0.50), Float32(0.44), Float32(0.38),
        ]

        var loads: Array[Float32, 24] = Array[Float32, 24](fill=Float32(0.0))
        var pvs: Array[Float32, 24] = Array[Float32, 24](fill=Float32(0.0))
        var net0: Array[Float32, 24] = Array[Float32, 24](fill=Float32(0.0))

        var base_peak = Float32(0.0)
        var daily_load = Float32(0.0)
        var daily_pv = Float32(0.0)
        var base_tou_day = Float32(0.0)

        for h in range(24):
            var ld = p_pk * shape[h]
            var pv = Float32(0.0)
            if h >= 6 and h <= 18:
                pv = pv_cap * Float32(0.86) * max(Float32(0.0), sin(V100_PI * (Float32(h) - Float32(6.0)) / Float32(12.0)))
            loads[h] = ld
            pvs[h] = pv
            net0[h] = ld - pv
            daily_load += ld
            daily_pv += pv
            if ld > base_peak:
                base_peak = ld
            var rate = tou_peak if (h >= 12 and h <= 20) else tou_off
            base_tou_day += ld * rate

        # Optimal peak-shaving threshold via 14-step bisection matching usable BESS + V2B budget
        var bess_usable = bess_cap * Float32(0.80)
        var bess_pmax = bess_cap * Float32(0.50)
        var v2b_usable = Float32(n_evs) * Float32(18.0)  # 18 kWh/EV usable V2B window
        var v2b_pmax = Float32(n_evs) * Float32(7.2)     # 7.2 kW Level-2 bidirectional charger
        var total_dis_budget = bess_usable + v2b_usable

        var lo_t = Float32(0.0)
        var hi_t = base_peak
        for _ in range(14):
            var mid = Float32(0.5) * (lo_t + hi_t)
            var req_e = Float32(0.0)
            for h in range(24):
                if net0[h] > mid:
                    var cap_h = bess_pmax + (v2b_pmax if (h >= 8 and h <= 18) else Float32(0.0))
                    req_e += min(net0[h] - mid, cap_h)
            if req_e > total_dis_budget:
                lo_t = mid
            else:
                hi_t = mid
        var p_target = hi_t

        # Simulate 24-hour dispatch
        var soc = bess_cap * Float32(0.75)  # Overnight pre-charged state
        var soc_min = bess_cap * Float32(0.10)
        var soc_max = bess_cap * Float32(0.95)
        var v2b_rem = v2b_usable
        var eta_c = Float32(0.95)
        var eta_d = Float32(0.95)

        var shaved_peak = Float32(0.0)
        var daily_bess_dis = Float32(0.0)
        var daily_v2b_dis = Float32(0.0)
        var daily_imp = Float32(0.0)
        var daily_exp = Float32(0.0)
        var mit_tou_day = Float32(0.0)

        for h in range(24):
            var n0 = net0[h]
            var p_chg = Float32(0.0)
            var p_b_dis = Float32(0.0)
            var p_v_dis = Float32(0.0)

            if n0 < Float32(0.0) and bess_cap > Float32(0.1):
                # Absorb surplus midday solar into BESS
                var room = max(Float32(0.0), soc_max - soc)
                p_chg = min(-n0, min(bess_pmax, room / eta_c))
                soc += p_chg * eta_c
            elif h <= 5 and bess_cap > Float32(0.1) and soc < soc_max * Float32(0.92):
                # Off-peak overnight top-up staying safely under p_target
                var headroom = max(Float32(0.0), p_target - n0)
                var room = max(Float32(0.0), soc_max * Float32(0.92) - soc)
                p_chg = min(headroom, min(bess_pmax * Float32(0.5), room / eta_c))
                soc += p_chg * eta_c
            elif n0 > p_target:
                var need = n0 - p_target
                # Dispatch parked V2B EV fleet first during commuter peak (8:00-18:00)
                if h >= 8 and h <= 18 and v2b_rem > Float32(0.01):
                    p_v_dis = min(need, min(v2b_pmax, v2b_rem))
                    v2b_rem -= p_v_dis
                    need -= p_v_dis
                    daily_v2b_dis += p_v_dis
                # Dispatch stationary BESS for remaining peak shaving
                if need > Float32(0.01) and bess_cap > Float32(0.1):
                    var avail = max(Float32(0.0), soc - soc_min)
                    p_b_dis = min(need, min(bess_pmax, avail * eta_d))
                    soc -= p_b_dis / eta_d
                    daily_bess_dis += p_b_dis

            var p_grid = n0 + p_chg - p_b_dis - p_v_dis
            self.microgrid_24h[h] = p_grid
            if p_grid > shaved_peak:
                shaved_peak = p_grid

            var rate = tou_peak if (h >= 12 and h <= 20) else tou_off
            if p_grid > Float32(0.0):
                daily_imp += p_grid
                mit_tou_day += p_grid * rate
            else:
                daily_exp += -p_grid
                mit_tou_day -= (-p_grid) * (tou_off * Float32(0.55))  # Export credit

        var peak_red_pct = ((base_peak - shaved_peak) / max(Float32(1.0), base_peak)) * Float32(100.0)
        var demand_sav_yr = Float32(12.0) * dem_chg * max(Float32(0.0), base_peak - shaved_peak)
        var energy_sav_yr = Float32(365.0) * (base_tou_day - mit_tou_day)
        var total_sav_yr = demand_sav_yr + energy_sav_yr
        var final_soc_pct = (soc / max(Float32(1.0), bess_cap)) * Float32(100.0) if bess_cap > Float32(0.1) else Float32(0.0)
        var self_cons_pct = ((daily_pv - daily_exp) / max(Float32(1.0), daily_pv)) * Float32(100.0) if daily_pv > Float32(0.1) else Float32(0.0)

        self.out_f32[0] = base_peak
        self.out_f32[1] = shaved_peak
        self.out_f32[2] = peak_red_pct
        self.out_f32[3] = total_sav_yr
        self.out_f32[4] = demand_sav_yr
        self.out_f32[5] = energy_sav_yr
        self.out_f32[6] = daily_load
        self.out_f32[7] = daily_pv
        self.out_f32[8] = daily_bess_dis
        self.out_f32[9] = daily_v2b_dis
        self.out_f32[10] = daily_imp
        self.out_f32[11] = daily_exp
        self.out_f32[12] = p_target
        self.out_f32[13] = v2b_pmax
        self.out_f32[14] = final_soc_pct
        self.out_f32[15] = self_cons_pct
        return peak_red_pct

    # ==========================================================================
    # 8. v87 — 1,000,000-Element 8-Level Hierarchical Morton Octree Benchmark
    # ==========================================================================
    def v100_bench_octree_1m(
        mut self,
        qmin_x: Float32,
        qmin_y: Float32,
        qmin_z: Float32,
        qmax_x: Float32,
        qmax_y: Float32,
        qmax_z: Float32,
    ) -> Int32:
        """Executes a deterministic frustum/box range query over 1,000,000 implicit spatial
        Morton-hashed BIM elements across an 8-level octree (world: [-250,250]x[0,250]x[-250,250] m).
        Writes 16 telemetry metrics into `out_f32[0..15]` and returns exact `matched_elems`."""
        var bx0 = min(qmin_x, qmax_x); var bx1 = max(qmin_x, qmax_x)
        var by0 = min(qmin_y, qmax_y); var by1 = max(qmin_y, qmax_y)
        var bz0 = min(qmin_z, qmax_z); var bz1 = max(qmin_z, qmax_z)

        comptime N_TOTAL: Int32 = 1000000
        comptime MAX_DEPTH: Int32 = 7  # Levels 0..7 = 8-level octree (128^3 = 2,097,152 leaf cells)
        comptime WX0: Float32 = -250.0
        comptime WY0: Float32 = 0.0
        comptime WZ0: Float32 = -250.0
        comptime WDX: Float32 = 500.0
        comptime WDY: Float32 = 250.0
        comptime WDZ: Float32 = 500.0

        # Explicit iterative DFS stack (max depth 7 * 8 children = 56 < 80 slots; ~1.6 KiB stack)
        var st_depth: Array[Int32, 80] = Array[Int32, 80](fill=Int32(0))
        var st_ix: Array[Int32, 80] = Array[Int32, 80](fill=Int32(0))
        var st_iy: Array[Int32, 80] = Array[Int32, 80](fill=Int32(0))
        var st_iz: Array[Int32, 80] = Array[Int32, 80](fill=Int32(0))
        var st_morton: Array[UInt32, 80] = Array[UInt32, 80](fill=UInt32(0))
        var st_cnt: Array[Int32, 80] = Array[Int32, 80](fill=Int32(0))

        st_depth[0] = Int32(0)
        st_ix[0] = Int32(0); st_iy[0] = Int32(0); st_iz[0] = Int32(0)
        st_morton[0] = UInt32(1)
        st_cnt[0] = N_TOTAL
        var sp = Int(1)

        var visited_nodes = Int32(0)
        var culled_nodes = Int32(0)
        var accepted_nodes = Int32(0)
        var matched_elems = Int32(0)
        var leaf_tests = Int32(0)
        var max_depth_hit = Int32(0)
        var checksum = UInt32(0)

        while sp > 0:
            sp -= 1
            var dep = st_depth[sp]
            var ix = st_ix[sp]
            var iy = st_iy[sp]
            var iz = st_iz[sp]
            var morton = st_morton[sp]
            var cnt = st_cnt[sp]
            if cnt <= Int32(0):
                continue

            visited_nodes += Int32(1)
            if dep > max_depth_hit:
                max_depth_hit = dep

            var inv_div = Float32(1.0) / Float32(Int(1) << Int(dep))
            var nx0 = WX0 + Float32(ix) * WDX * inv_div
            var nx1 = nx0 + WDX * inv_div
            var ny0 = WY0 + Float32(iy) * WDY * inv_div
            var ny1 = ny0 + WDY * inv_div
            var nz0 = WZ0 + Float32(iz) * WDZ * inv_div
            var nz1 = nz0 + WDZ * inv_div

            # Disjoint AABB -> cull entire subtree
            if nx1 < bx0 or nx0 > bx1 or ny1 < by0 or ny0 > by1 or nz1 < bz0 or nz0 > bz1:
                culled_nodes += Int32(1)
                continue

            # Fully contained AABB -> O(1) bulk accept
            if nx0 >= bx0 and nx1 <= bx1 and ny0 >= by0 and ny1 <= by1 and nz0 >= bz0 and nz1 <= bz1:
                accepted_nodes += Int32(1)
                matched_elems += cnt
                checksum ^= _mix_u32(morton ^ UInt32(cnt))
                continue

            # Leaf node (depth 7) -> test individual implicit Morton-hashed BIM elements
            if dep >= MAX_DEPTH:
                var cell_dx = nx1 - nx0
                var cell_dy = ny1 - ny0
                var cell_dz = nz1 - nz0
                for k in range(Int(cnt)):
                    leaf_tests += Int32(1)
                    var h = _mix_u32((morton * UInt32(2654435761)) ^ UInt32(k))
                    var fx = Float32(h & UInt32(0x3FF)) * Float32(1.0 / 1024.0)
                    var fy = Float32((h >> UInt32(10)) & UInt32(0x3FF)) * Float32(1.0 / 1024.0)
                    var fz = Float32((h >> UInt32(20)) & UInt32(0x3FF)) * Float32(1.0 / 1024.0)
                    var ex = nx0 + fx * cell_dx
                    var ey = ny0 + fy * cell_dy
                    var ez = nz0 + fz * cell_dz
                    if ex >= bx0 and ex <= bx1 and ey >= by0 and ey <= by1 and ez >= bz0 and ez <= bz1:
                        matched_elems += Int32(1)
                        checksum ^= h
                continue

            # Subdivide into 8 Morton octants with exact parent-count conservation
            var weights: Array[Int32, 8] = Array[Int32, 8](fill=Int32(0))
            var w_sum = Int32(0)
            for oct in range(8):
                var oy = (oct >> 1) & 1
                var h = _mix_u32((morton << UInt32(3)) | UInt32(oct))
                # Architectural gravity bias: lower half slightly denser (podium/core)
                var w = Int32(48 + Int(h & UInt32(63))) + (Int32(28) if oy == 0 else Int32(0))
                weights[oct] = w
                w_sum += w

            var assigned = Int32(0)
            var child_cnt: Array[Int32, 8] = Array[Int32, 8](fill=Int32(0))
            for oct in range(8):
                var c = Int32((Int64(cnt) * Int64(weights[oct])) // Int64(w_sum))
                child_cnt[oct] = c
                assigned += c
            # Distribute integer remainder deterministically across octants 0..7
            var rem = cnt - assigned
            for oct in range(8):
                if rem <= Int32(0):
                    break
                child_cnt[oct] += Int32(1)
                rem -= Int32(1)

            for oct in range(8):
                var cc = child_cnt[oct]
                if cc <= Int32(0) or sp >= 80:
                    continue
                st_depth[sp] = dep + Int32(1)
                st_ix[sp] = (ix << Int32(1)) | Int32(oct & 1)
                st_iy[sp] = (iy << Int32(1)) | Int32((oct >> 1) & 1)
                st_iz[sp] = (iz << Int32(1)) | Int32((oct >> 2) & 1)
                st_morton[sp] = (morton << UInt32(3)) | UInt32(oct)
                st_cnt[sp] = cc
                sp += 1

        var culled_elems = N_TOTAL - matched_elems
        var cull_ratio_pct = (Float32(culled_elems) / Float32(N_TOTAL)) * Float32(100.0)
        var q_vol = max(Float32(0.0), (bx1 - bx0) * (by1 - by0) * (bz1 - bz0))
        var w_vol = WDX * WDY * WDZ
        var vol_frac_pct = min(Float32(100.0), (q_vol / w_vol) * Float32(100.0))
        var speedup = Float32(N_TOTAL) / max(Float32(1.0), Float32(visited_nodes + leaf_tests))

        self.out_f32[0] = Float32(N_TOTAL)
        self.out_f32[1] = Float32(visited_nodes)
        self.out_f32[2] = Float32(matched_elems)
        self.out_f32[3] = Float32(culled_elems)
        self.out_f32[4] = cull_ratio_pct
        self.out_f32[5] = Float32(8.0)
        self.out_f32[6] = Float32(culled_nodes)
        self.out_f32[7] = Float32(accepted_nodes)
        self.out_f32[8] = Float32(leaf_tests)
        self.out_f32[9] = q_vol
        self.out_f32[10] = w_vol
        self.out_f32[11] = vol_frac_pct
        self.out_f32[12] = speedup
        self.out_f32[13] = Float32(checksum & UInt32(0x00FFFFFF))
        self.out_f32[14] = Float32(max_depth_hit)
        self.out_f32[15] = Float32(1.0)
        return matched_elems

    # ==========================================================================
    # 9. v92 Lunar/Martian Pressurized Habitat & v93 Hyperscale AI Data Center
    # ==========================================================================
    def v100_solve_extreme_dc(
        mut self,
        mode: Int32,
        param0: Float32,
        param1: Float32,
        param2: Float32,
        param3: Float32,
    ) -> Float32:
        """Dual extreme-environment engineering solver:
        - `mode == 0` (v92 Lunar/Martian Habitat): `param0=dome_radius_m`, `param1=shell_thk_mm`,
          `param2=regolith_depth_m`, `param3=gravity_g` (0.165 Lunar / 0.38 Mars). Returns dome SF.
        - `mode == 1` (v93 Hyperscale AI Data Center): `param0=rack_count`, `param1=kw_per_rack`,
          `param2=liquid_frac` (0..0.95), `param3=ambient_c`. Returns annualized PUE (1.08-1.45)."""
        if mode == Int32(0):
            # --- v92 Lunar / Martian Pressurized Habitat ---
            var r_m = _clamp_f32(param0, Float32(2.0), Float32(50.0))
            var thk_mm = _clamp_f32(param1, Float32(2.0), Float32(500.0))
            var reg_d = _clamp_f32(param2, Float32(0.0), Float32(10.0))
            var grav_g = Float32(0.165) if param3 <= Float32(0.0) else _clamp_f32(param3, Float32(0.05), Float32(2.0))

            var p_int_kpa = Float32(101.325)
            var rho_reg = Float32(1850.0)  # kg/m^3 sintered regolith
            var g_loc = grav_g * Float32(9.81)
            var p_over_kpa = (rho_reg * g_loc * reg_d) * Float32(0.001)
            var p_net_kpa = max(Float32(10.0), p_int_kpa - Float32(0.65) * p_over_kpa)

            var thk_m = thk_mm * Float32(0.001)
            # Thin-wall pressure vessel hoop stress sigma_h = P*R/t (MPa)
            var sigma_hoop_mpa = (p_int_kpa * Float32(0.001) * r_m) / thk_m
            # Hemispherical dome membrane stress with regolith overburden compression relief
            var sigma_dome_mpa = (p_net_kpa * Float32(0.001) * r_m) / (Float32(2.0) * thk_m)

            # Exponential GCR/SPE radiation attenuation: I/I0 = exp(-mu * rho * d)
            # mu = 0.0082 cm^2/g, areal density = rho(kg/m^3) * d(m) * 0.1 (g/cm^2)
            var areal_gcm2 = rho_reg * reg_d * Float32(0.1)
            var atten = exp(Float32(-0.0082) * areal_gcm2)
            var rad_shield_pct = (Float32(1.0) - atten) * Float32(100.0)
            var dose_free = Float32(450.0) if grav_g < Float32(0.25) else Float32(260.0)  # mSv/yr
            var dose_in = dose_free * atten

            # Al-Li 2195 aerospace pressure shell yield strength = 480 MPa
            var sy_mpa = Float32(480.0)
            var sf_dome = sy_mpa / max(Float32(0.1), sigma_dome_mpa)
            var sf_hoop = sy_mpa / max(Float32(0.1), sigma_hoop_mpa)

            var hab_vol = (Float32(2.0 / 3.0)) * V100_PI * r_m * r_m * r_m
            var reg_vol = (Float32(2.0 / 3.0)) * V100_PI * (pow(r_m + reg_d, Float32(3.0)) - r_m * r_m * r_m)
            var reg_mass_t = (reg_vol * rho_reg) * Float32(0.001)
            var crew_cap = max(Float32(2.0), floor(hab_vol / Float32(65.0)))
            var rad_pass = Float32(1.0) if dose_in <= Float32(50.0) else Float32(0.0)
            var struct_pass = Float32(1.0) if (sf_dome >= Float32(2.0) and sf_hoop >= Float32(1.5)) else Float32(0.0)

            self.out_f32[0] = sigma_hoop_mpa
            self.out_f32[1] = sigma_dome_mpa
            self.out_f32[2] = atten
            self.out_f32[3] = rad_shield_pct
            self.out_f32[4] = dose_in
            self.out_f32[5] = sf_dome
            self.out_f32[6] = sf_hoop
            self.out_f32[7] = p_over_kpa
            self.out_f32[8] = p_net_kpa
            self.out_f32[9] = areal_gcm2
            self.out_f32[10] = hab_vol
            self.out_f32[11] = reg_mass_t
            self.out_f32[12] = grav_g
            self.out_f32[13] = crew_cap
            self.out_f32[14] = rad_pass
            self.out_f32[15] = struct_pass
            return sf_dome

        # --- v93 Hyperscale AI Data Center (Direct-to-Chip Liquid CDU + Tier IV 2N+1) ---
        var racks = _clamp_f32(param0, Float32(4.0), Float32(50000.0))
        var kw_rack = _clamp_f32(param1, Float32(2.0), Float32(250.0))
        var liq_frac = (Float32(0.80) if kw_rack >= Float32(30.0) else Float32(0.20)) if param2 <= Float32(0.0) else _clamp_f32(param2, Float32(0.0), Float32(0.95))
        var amb_c = _clamp_f32(param3, Float32(-10.0), Float32(50.0))

        var it_kw = racks * kw_rack
        var it_mw = it_kw * Float32(0.001)
        var cdu_kw = it_kw * liq_frac
        var air_kw = it_kw * (Float32(1.0) - liq_frac)

        # Chilled/facility water flow (L/s): Q_dot = m_dot * 4.186 * deltaT (10 C liquid, 6 C air)
        var chw_lps = (cdu_kw / Float32(41.86)) + (air_kw / Float32(25.116))

        # Annualized PUE strictly calibrated to [1.08, 1.45]
        var liq_oh = (Float32(0.035) + Float32(0.0022) * max(Float32(0.0), amb_c - Float32(12.0))) * liq_frac
        var air_oh = (Float32(0.22) + Float32(0.0065) * max(Float32(0.0), amb_c - Float32(10.0))) * (Float32(1.0) - liq_frac)
        var pue = _clamp_f32(Float32(1.0) + Float32(0.045) + liq_oh + air_oh, Float32(1.08), Float32(1.45))

        var total_mw = it_mw * pue
        var cool_mw = it_mw * (liq_oh + air_oh)
        # Tier IV 2N+1 standby generation using 3.0 MW modular prime-rated gensets
        var n_active_gen = max(Float32(1.0), ceil(total_mw / Float32(3.0)))
        var genset_cnt = Float32(2.0) * n_active_gen + Float32(1.0)
        var tier4_gen_mw = genset_cnt * Float32(3.0)
        var cdu_units = ceil(cdu_kw / Float32(1200.0)) if cdu_kw > Float32(0.0) else Float32(0.0)
        var ann_gwh = total_mw * Float32(8.76)
        var wue = Float32(0.15) + Float32(0.45) * (Float32(1.0) - liq_frac) * max(Float32(0.2), amb_c / Float32(30.0))
        var tier4_pass = Float32(1.0) if pue <= Float32(1.30) else Float32(0.0)

        self.out_f32[0] = it_mw
        self.out_f32[1] = cdu_kw * Float32(0.001)
        self.out_f32[2] = air_kw * Float32(0.001)
        self.out_f32[3] = chw_lps
        self.out_f32[4] = pue
        self.out_f32[5] = total_mw
        self.out_f32[6] = tier4_gen_mw
        self.out_f32[7] = genset_cnt
        self.out_f32[8] = cdu_units
        self.out_f32[9] = racks
        self.out_f32[10] = kw_rack
        self.out_f32[11] = liq_frac
        self.out_f32[12] = ann_gwh
        self.out_f32[13] = wue
        self.out_f32[14] = cool_mw
        self.out_f32[15] = tier4_pass
        return pue

    # ==========================================================================
    # 10. v95 — QUBO Simulated Annealing Structural Section Optimizer (256 steps)
    # ==========================================================================
    def v100_solve_qubo_opt(
        mut self,
        lambda_carbon: Float32,
        load_factor: Float32,
        max_drift_ratio: Float32,
        seed: Int32,
    ) -> Float32:
        """Runs 256-step Metropolis simulated annealing across 32 structural frame members
        and 6 discrete section grades minimizing Weight + lambda*Carbon subject to stress,
        drift & QUBO pairwise splice-compatibility penalties. Writes 16 KPIs to `out_f32[0..15]`
        and returns embodied carbon % reduction."""
        var lam = _clamp_f32(lambda_carbon, Float32(0.0), Float32(10.0))
        var lf = _clamp_f32(load_factor, Float32(0.4), Float32(2.5))
        var drift_lim = _clamp_f32(max_drift_ratio, Float32(0.001), Float32(0.02))

        # 6 Discrete Structural Section Grades:
        # 0: W10x33 EAF, 1: W12x50 EAF, 2: W14x74 BOF, 3: W16x100 BOF, 4: W18x130 A992, 5: GLT-Steel Hybrid
        var kg_per_m: Array[Float32, QUBO_GRADES] = [
            Float32(49.0), Float32(74.0), Float32(110.0), Float32(149.0), Float32(193.0), Float32(62.0),
        ]
        var co2_per_kg: Array[Float32, QUBO_GRADES] = [
            Float32(0.85), Float32(0.85), Float32(1.85), Float32(1.85), Float32(1.45), Float32(0.32),
        ]
        var cap_grade: Array[Float32, QUBO_GRADES] = [
            Float32(1.00), Float32(1.55), Float32(2.35), Float32(3.25), Float32(4.40), Float32(1.85),
        ]
        var stiff_grade: Array[Float32, QUBO_GRADES] = [
            Float32(1.00), Float32(1.70), Float32(2.75), Float32(4.10), Float32(5.90), Float32(1.45),
        ]
        var usd_per_kg: Array[Float32, QUBO_GRADES] = [
            Float32(2.15), Float32(2.20), Float32(2.35), Float32(2.45), Float32(2.65), Float32(2.30),
        ]

        # 32 Frame Members: 0..15 Columns (4 stories x 4 bays, L=3.8m), 16..31 Beams (4 stories x 4 bays, L=6.5m)
        var m_len: Array[Float32, QUBO_MEMBERS] = Array[Float32, QUBO_MEMBERS](fill=Float32(3.8))
        var m_dem: Array[Float32, QUBO_MEMBERS] = Array[Float32, QUBO_MEMBERS](fill=Float32(1.0))
        var x_cur: Array[Int32, QUBO_MEMBERS] = Array[Int32, QUBO_MEMBERS](fill=Int32(2))
        var x_best: Array[Int32, QUBO_MEMBERS] = Array[Int32, QUBO_MEMBERS](fill=Int32(2))

        for i in range(QUBO_MEMBERS):
            var is_col = i < 16
            var loc = i if is_col else (i - 16)
            var story = loc // 4  # 0=ground .. 3=roof
            var bay = loc % 4
            m_len[i] = Float32(3.8) if is_col else Float32(6.5)
            # Accumulated gravity + lateral demand: heavier at ground/interior bays
            var interior = Float32(1.18) if (bay == 1 or bay == 2) else Float32(0.88)
            var story_mult = Float32(4 - story) * Float32(0.58) if is_col else (Float32(1.45) - Float32(story) * Float32(0.20))
            m_dem[i] = lf * interior * story_mult
            # Conventional conservative BOF baseline: grade 3 lower, grade 2 upper
            var base_g = Int32(3) if story <= 1 else Int32(2)
            x_cur[i] = base_g
            x_best[i] = base_g

        # Helper closure-free inline evaluation
        var base_kg = Float32(0.0)
        var base_co2_kg = Float32(0.0)
        var base_cost = Float32(0.0)
        var base_stiff = Float32(0.0)
        var base_pen = Float32(0.0)
        for i in range(QUBO_MEMBERS):
            var g = Int(x_cur[i])
            var mk = m_len[i] * kg_per_m[g]
            base_kg += mk
            base_co2_kg += mk * co2_per_kg[g]
            base_cost += mk * usd_per_kg[g]
            base_stiff += stiff_grade[g]
            var util = m_dem[i] / cap_grade[g]
            if util > Float32(0.95):
                var ex = util - Float32(0.95)
                base_pen += Float32(250000.0) * ex * ex
            if util > Float32(1.0):
                base_pen += Float32(50000.0)
        var base_drift = (Float32(0.18) * lf) / max(Float32(1.0), base_stiff)
        if base_drift > drift_lim:
            var ed = (base_drift - drift_lim) / drift_lim
            base_pen += Float32(150000.0) * ed * ed + Float32(50000.0)
        var base_energy = base_kg + lam * base_co2_kg + base_pen

        var cur_energy = base_energy
        var best_energy = base_energy

        var rng = UInt32(seed) ^ UInt32(0xA5A55A5A)
        if rng == UInt32(0):
            rng = UInt32(0x2468ACE1)

        var accepted = Int(0)
        var t_init = Float32(2600.0)
        var t_end = Float32(4.0)
        var cool_ratio = pow(t_end / t_init, Float32(1.0 / 255.0))
        var temp = t_init

        # 256-step Metropolis Simulated Annealing
        for _ in range(256):
            # Propose discrete section change on one randomly selected frame member
            var midx = Int(_xorshift32(rng) % UInt32(QUBO_MEMBERS))
            var old_g = x_cur[midx]
            var new_g = Int32(_xorshift32(rng) % UInt32(QUBO_GRADES))
            if new_g == old_g:
                new_g = (old_g + Int32(1)) % Int32(QUBO_GRADES)

            x_cur[midx] = new_g

            # Evaluate full QUBO Hamiltonian: Weight + lambda*Carbon + Stress/Drift/Coupling penalties
            var kg_sum = Float32(0.0)
            var co2_sum = Float32(0.0)
            var stiff_sum = Float32(0.0)
            var pen_sum = Float32(0.0)

            for i in range(QUBO_MEMBERS):
                var g = Int(x_cur[i])
                var mk = m_len[i] * kg_per_m[g]
                kg_sum += mk
                co2_sum += mk * co2_per_kg[g]
                stiff_sum += stiff_grade[g]
                var util = m_dem[i] / cap_grade[g]
                if util > Float32(0.95):
                    var ex = util - Float32(0.95)
                    pen_sum += Float32(250000.0) * ex * ex
                if util > Float32(1.0):
                    pen_sum += Float32(50000.0)

            # Pairwise QUBO coupling across adjacent column tiers (splicing compatibility)
            for bay in range(4):
                for st in range(3):
                    var g_lo = Int(x_cur[st * 4 + bay])
                    var g_hi = Int(x_cur[(st + 1) * 4 + bay])
                    var c_diff = cap_grade[g_hi] - cap_grade[g_lo]
                    if c_diff > Float32(0.5):
                        pen_sum += Float32(280.0) * c_diff * c_diff

            var dr = (Float32(0.18) * lf) / max(Float32(1.0), stiff_sum)
            if dr > drift_lim:
                var ed = (dr - drift_lim) / drift_lim
                pen_sum += Float32(150000.0) * ed * ed + Float32(50000.0)

            var cand_energy = kg_sum + lam * co2_sum + pen_sum
            var dE = cand_energy - cur_energy
            var accept = dE <= Float32(0.0)
            if not accept:
                var prob = exp(-dE / max(Float32(1e-3), temp))
                if _rand_u01(rng) < prob:
                    accept = True

            if accept:
                cur_energy = cand_energy
                accepted += 1
                if cand_energy < best_energy:
                    best_energy = cand_energy
                    for i in range(QUBO_MEMBERS):
                        x_best[i] = x_cur[i]
            else:
                x_cur[midx] = old_g

            temp *= cool_ratio

        # Compute final telemetry on best configuration
        var opt_kg = Float32(0.0)
        var opt_co2_kg = Float32(0.0)
        var opt_cost = Float32(0.0)
        var opt_stiff = Float32(0.0)
        var max_util = Float32(0.0)
        var hybrid_cnt = Int(0)
        var feas_cnt = Int(0)

        for i in range(QUBO_MEMBERS):
            var g = Int(x_best[i])
            var mk = m_len[i] * kg_per_m[g]
            opt_kg += mk
            opt_co2_kg += mk * co2_per_kg[g]
            opt_cost += mk * usd_per_kg[g]
            opt_stiff += stiff_grade[g]
            var util = m_dem[i] / cap_grade[g]
            if util > max_util:
                max_util = util
            if util <= Float32(1.0):
                feas_cnt += 1
            if g == 0 or g == 1 or g == 5:
                hybrid_cnt += 1

        var opt_drift = (Float32(0.18) * lf) / max(Float32(1.0), opt_stiff)
        var base_co2_t = base_co2_kg * Float32(0.001)
        var opt_co2_t = opt_co2_kg * Float32(0.001)
        var wt_red_pct = ((base_kg - opt_kg) / max(Float32(1.0), base_kg)) * Float32(100.0)
        var co2_red_pct = ((base_co2_t - opt_co2_t) / max(Float32(0.001), base_co2_t)) * Float32(100.0)
        var cost_sav_usd = base_cost - opt_cost
        var qubo_feas = Float32(1.0) if (feas_cnt == QUBO_MEMBERS and opt_drift <= drift_lim) else Float32(0.0)

        self.out_f32[0] = base_kg
        self.out_f32[1] = opt_kg
        self.out_f32[2] = wt_red_pct
        self.out_f32[3] = base_co2_t
        self.out_f32[4] = opt_co2_t
        self.out_f32[5] = co2_red_pct
        self.out_f32[6] = base_energy
        self.out_f32[7] = best_energy
        self.out_f32[8] = max_util
        self.out_f32[9] = opt_drift
        self.out_f32[10] = Float32(256.0)
        self.out_f32[11] = Float32(accepted)
        self.out_f32[12] = Float32(hybrid_cnt)
        self.out_f32[13] = Float32(feas_cnt)
        self.out_f32[14] = cost_sav_usd
        self.out_f32[15] = qubo_feas
        return co2_red_pct
