"""Flint BIM Studio v7-v20 — Pure-Mojo 1.2 Freestanding WASM32 Pro Revit Engineering Kernels.

100% Pure Mojo 1.2 freestanding `wasm32-unknown-unknown` module (zero heap allocations,
zero libc/C deps, strictly compatible with `-O3 --fp-mode contract=off --Werror` and
64 KiB WASM stack):

  - v7 Compound Wall Assembly Evaluator (`revit_compound_wall_eval`):
    Up to 8 layers with ISO 6946 surface film resistances (`R_si=0.13`, `R_se=0.04`),
    total thickness (`mm`), R-value (`m²K/W`), U-value (`W/m²K`), ASTM E90 mass-law +
    decoupled cavity STC acoustic rating, 5D cost (`$/m²`), and 6D embodied carbon (`kgCO2e/m²`).
  - v7 Watertight Parametric Sloped Roof Generator (`revit_build_sloped_roof`):
    Generates Gable (`0`), Hip (`1`), and Mono-slope (`2`) 3D roofs with overhang,
    pitched slopes, gable ends, perimeter fascia, and soffit underside directly into
    `pos`/`norm`/`uv`/`idx` staging buffers.
  - v8 IBC 2021 Multi-Flight Parametric Stair Generator (`revit_build_stair_flight`):
    Generates Straight (`0`) and U-Turn w/ Mid-Landing (`1`) stair assemblies with
    individual treads, risers, sloped stringers, and `1.07 m` tubular handrail posts &
    rails, plus exact Blondel (`2R+T`) & IBC compliance telemetry (`stair_out`).
  - v8 Toposolid Site Grading & Cut/Fill Solver (`revit_solve_toposolid`,
    `revit_build_toposolid_mesh`):
    Evaluates a `24x24` undulating topographic terrain grid (`-36 m..+36 m`), grades a
    building pad with daylighting cut/fill tie-in slopes, integrates exact analytical
    linear-triangle Cut/Fill volumes (`m³`), Net Balance, `12 m³` Haul Trucks, and
    Earthwork Cost (`$`), and builds a watertight `24x24` terrain solid mesh.
  - v11 MEP HVAC Equal-Friction & Hydronic Hazen-Williams Solver (`revit_solve_mep_sizing`):
    ASHRAE Fundamentals Ch. 21 equal-friction round & Huebscher rectangular duct sizing
    (Altshul-Tsal Darcy-Weisbach friction, `Pa/m`, total `Pa`, fan `kW`) + Hazen-Williams
    (`C=130`) chilled-water DN pipe sizing (velocity `m/s`, head loss `m`, pump `kW`).
  - v11 3-Phase Electrical Panel LPT Balancer (`revit_solve_elec_panel`):
    Balances up to 24 circuits across phases `A/B/C` via greedy LPT (Longest Processing
    Time) assignment, computes NEC Article 220 demand kVA, NEMA MG-1 phase imbalance `%`,
    exact 3-phase vector neutral current, main line amps, and NEC 240.6 standard breaker.
  - v12 ACI 318 / Eurocode 2 Structural Rebar Cage Solver (`revit_solve_rebar_cage`):
    Designs longitudinal reinforcement & seismic ties/stirrups for Columns, Beams,
    Footings, Slabs, and Walls (`long_bar_count`, `long_bar_dia_mm`, `stirrup_dia_mm`,
    `stirrup_spacing_mm`, `stirrup_count`, `steel_ratio_pct`, `total_rebar_kg`,
    `rebar_cost_usd`, `rebar_co2_kg`, `aci_pass`).
"""

from std.math import abs, atan2, ceil, cos, log10, max, min, pow, sin, sqrt, tan

comptime REVIT_PI: Float32 = 3.14159265
comptime REVIT_TWO_PI: Float32 = 6.28318531
comptime REVIT_DEG2RAD: Float32 = 0.0174532925
comptime REVIT_RAD2DEG: Float32 = 57.2957795

comptime MAX_WALL_LAYERS: Int = 8
comptime TOPO_GRID_N: Int = 24
comptime TOPO_GRID_VERTS: Int = TOPO_GRID_N * TOPO_GRID_N  # 576
comptime TOPO_HALF_EXTENT: Float32 = 36.0
comptime MAX_ELEC_CIRCUITS: Int = 24

# IFC Classes (matching flint_bim_wasm.mojo)
comptime REVIT_CLS_WALL: Int32 = 0
comptime REVIT_CLS_SLAB: Int32 = 1
comptime REVIT_CLS_COLUMN: Int32 = 2
comptime REVIT_CLS_BEAM: Int32 = 3
comptime REVIT_CLS_FOOTING: Int32 = 11


# ----------------------------------------------------------------------
# Compact Zero-Heap Math & Geometry Helpers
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


@fieldwise_init
struct _RV3(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32

    @always_inline
    def __add__(self, o: _RV3) -> _RV3:
        return _RV3(self.x + o.x, self.y + o.y, self.z + o.z)

    @always_inline
    def __sub__(self, o: _RV3) -> _RV3:
        return _RV3(self.x - o.x, self.y - o.y, self.z - o.z)

    @always_inline
    def __mul__(self, s: Float32) -> _RV3:
        return _RV3(self.x * s, self.y * s, self.z * s)

    @always_inline
    def length(self) -> Float32:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    @always_inline
    def normalized(self) -> _RV3:
        var l = self.length()
        if l < Float32(1e-6):
            return _RV3(Float32(0.0), Float32(1.0), Float32(0.0))
        var inv = Float32(1.0) / l
        return _RV3(self.x * inv, self.y * inv, self.z * inv)


@always_inline
def _rv3_dot(a: _RV3, b: _RV3) -> Float32:
    return a.x * b.x + a.y * b.y + a.z * b.z


@always_inline
def _rv3_cross(a: _RV3, b: _RV3) -> _RV3:
    return _RV3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


@always_inline
def _emit_tri_n[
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
    a: _RV3, b: _RV3, c: _RV3,
    ua: Float32, va: Float32,
    ub: Float32, vb: Float32,
    uc: Float32, vc_uv: Float32,
    outward_hint: _RV3,
):
    """Emits a single flat-shaded triangle oriented strictly CCW along outward_hint."""
    var base = Int(vc)
    var i0 = Int(ic)
    if base + 3 > Int(max_v) or i0 + 3 > Int(max_i):
        return
    var raw_n = _rv3_cross(b - a, c - a)
    var flip = _rv3_dot(raw_n, outward_hint) < Float32(0.0)
    var n = (raw_n * Float32(-1.0)).normalized() if flip else raw_n.normalized()

    var p0 = base * 3
    var u0 = base * 2
    pos[unsafe_offset=p0 + 0] = a.x; pos[unsafe_offset=p0 + 1] = a.y; pos[unsafe_offset=p0 + 2] = a.z
    uv[unsafe_offset=u0 + 0] = ua; uv[unsafe_offset=u0 + 1] = va
    if flip:
        pos[unsafe_offset=p0 + 3] = c.x; pos[unsafe_offset=p0 + 4] = c.y; pos[unsafe_offset=p0 + 5] = c.z
        pos[unsafe_offset=p0 + 6] = b.x; pos[unsafe_offset=p0 + 7] = b.y; pos[unsafe_offset=p0 + 8] = b.z
        uv[unsafe_offset=u0 + 2] = uc; uv[unsafe_offset=u0 + 3] = vc_uv
        uv[unsafe_offset=u0 + 4] = ub; uv[unsafe_offset=u0 + 5] = vb
    else:
        pos[unsafe_offset=p0 + 3] = b.x; pos[unsafe_offset=p0 + 4] = b.y; pos[unsafe_offset=p0 + 5] = b.z
        pos[unsafe_offset=p0 + 6] = c.x; pos[unsafe_offset=p0 + 7] = c.y; pos[unsafe_offset=p0 + 8] = c.z
        uv[unsafe_offset=u0 + 2] = ub; uv[unsafe_offset=u0 + 3] = vb
        uv[unsafe_offset=u0 + 4] = uc; uv[unsafe_offset=u0 + 5] = vc_uv

    for k in range(3):
        var nk = p0 + k * 3
        norm[unsafe_offset=nk + 0] = n.x
        norm[unsafe_offset=nk + 1] = n.y
        norm[unsafe_offset=nk + 2] = n.z

    idx[unsafe_offset=i0 + 0] = UInt32(base)
    idx[unsafe_offset=i0 + 1] = UInt32(base + 1)
    idx[unsafe_offset=i0 + 2] = UInt32(base + 2)
    vc = Int32(base + 3)
    ic = Int32(i0 + 3)


@always_inline
def _emit_quad_n[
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
    a: _RV3, b: _RV3, c: _RV3, d: _RV3,
    ua: Float32, va: Float32,
    ub: Float32, vb: Float32,
    uc: Float32, vc_uv: Float32,
    ud: Float32, vd: Float32,
    outward_hint: _RV3,
):
    """Emits a flat-shaded quad `(a, b, c, d)` oriented strictly CCW along outward_hint."""
    var base = Int(vc)
    var i0 = Int(ic)
    if base + 4 > Int(max_v) or i0 + 6 > Int(max_i):
        return
    var raw_n = _rv3_cross(b - a, c - a)
    if raw_n.length() < Float32(1e-6):
        raw_n = _rv3_cross(c - a, d - a)
    var flip = _rv3_dot(raw_n, outward_hint) < Float32(0.0)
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


def _emit_aabb_box[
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
    """Emits a watertight 6-face axis-aligned box with outward CCW normals."""
    var ax0 = min(x0, x1); var ax1 = max(x0, x1)
    var ay0 = min(y0, y1); var ay1 = max(y0, y1)
    var az0 = min(z0, z1); var az1 = max(z0, z1)
    var dx = ax1 - ax0; var dy = ay1 - ay0; var dz = az1 - az0

    var p000 = _RV3(ax0, ay0, az0); var p100 = _RV3(ax1, ay0, az0)
    var p110 = _RV3(ax1, ay1, az0); var p010 = _RV3(ax0, ay1, az0)
    var p001 = _RV3(ax0, ay0, az1); var p101 = _RV3(ax1, ay0, az1)
    var p111 = _RV3(ax1, ay1, az1); var p011 = _RV3(ax0, ay1, az1)

    # +Y top
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p011, p111, p110, p010, Float32(0.0), Float32(0.0), dx, Float32(0.0), dx, dz, Float32(0.0), dz,
        _RV3(Float32(0.0), Float32(1.0), Float32(0.0)))
    # -Y bottom
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p000, p100, p101, p001, Float32(0.0), Float32(0.0), dx, Float32(0.0), dx, dz, Float32(0.0), dz,
        _RV3(Float32(0.0), Float32(-1.0), Float32(0.0)))
    # +Z front
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p001, p101, p111, p011, Float32(0.0), Float32(0.0), dx, Float32(0.0), dx, dy, Float32(0.0), dy,
        _RV3(Float32(0.0), Float32(0.0), Float32(1.0)))
    # -Z back
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p100, p000, p010, p110, Float32(0.0), Float32(0.0), dx, Float32(0.0), dx, dy, Float32(0.0), dy,
        _RV3(Float32(0.0), Float32(0.0), Float32(-1.0)))
    # +X right
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p101, p100, p110, p111, Float32(0.0), Float32(0.0), dz, Float32(0.0), dz, dy, Float32(0.0), dy,
        _RV3(Float32(1.0), Float32(0.0), Float32(0.0)))
    # -X left
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p000, p001, p011, p010, Float32(0.0), Float32(0.0), dz, Float32(0.0), dz, dy, Float32(0.0), dy,
        _RV3(Float32(-1.0), Float32(0.0), Float32(0.0)))


def _emit_sloped_stringer[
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
    x0: Float32, x1: Float32,
    z_start: Float32, y_start: Float32,
    z_end: Float32, y_end: Float32,
    depth: Float32,
):
    """Emits a watertight sloped stair stringer beam spanning X in [x0, x1]."""
    var p00 = _RV3(x0, y_start - depth, z_start)
    var p01 = _RV3(x0, y_start, z_start)
    var p02 = _RV3(x0, y_end, z_end)
    var p03 = _RV3(x0, y_end - depth, z_end)

    var p10 = _RV3(x1, y_start - depth, z_start)
    var p11 = _RV3(x1, y_start, z_start)
    var p12 = _RV3(x1, y_end, z_end)
    var p13 = _RV3(x1, y_end - depth, z_end)

    var run_l = sqrt((z_end - z_start) * (z_end - z_start) + (y_end - y_start) * (y_end - y_start))
    var sgn_z = Float32(1.0) if z_end >= z_start else Float32(-1.0)
    var w = abs(x1 - x0)

    # Left (-X) & Right (+X) faces
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p00, p03, p02, p01, Float32(0.0), Float32(0.0), run_l, Float32(0.0), run_l, depth, Float32(0.0), depth,
        _RV3(Float32(-1.0), Float32(0.0), Float32(0.0)))
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p10, p11, p12, p13, Float32(0.0), Float32(0.0), Float32(0.0), depth, run_l, depth, run_l, Float32(0.0),
        _RV3(Float32(1.0), Float32(0.0), Float32(0.0)))
    # Top sloped face (+Y outward)
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p01, p02, p12, p11, Float32(0.0), Float32(0.0), run_l, Float32(0.0), run_l, w, Float32(0.0), w,
        _RV3(Float32(0.0), Float32(1.0), Float32(0.0)))
    # Bottom soffit face (-Y outward)
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p00, p10, p13, p03, Float32(0.0), Float32(0.0), w, Float32(0.0), w, run_l, Float32(0.0), run_l,
        _RV3(Float32(0.0), Float32(-1.0), Float32(0.0)))
    # Start & End vertical caps
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p00, p01, p11, p10, Float32(0.0), Float32(0.0), Float32(0.0), depth, w, depth, w, Float32(0.0),
        _RV3(Float32(0.0), Float32(0.0), -sgn_z))
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        p03, p13, p12, p02, Float32(0.0), Float32(0.0), w, Float32(0.0), w, depth, Float32(0.0), depth,
        _RV3(Float32(0.0), Float32(0.0), sgn_z))


def _emit_tube[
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
    p0: _RV3,
    p1: _RV3,
    radius: Float32,
):
    """Emits a watertight 6-sided tubular cylinder (handrail posts & continuous rails)."""
    var axis = p1 - p0
    var seg_len = axis.length()
    if seg_len < Float32(1e-4):
        return
    var t = axis * (Float32(1.0) / seg_len)
    var up_ref = _RV3(Float32(0.0), Float32(1.0), Float32(0.0))
    if abs(_rv3_dot(t, up_ref)) > Float32(0.92):
        up_ref = _RV3(Float32(1.0), Float32(0.0), Float32(0.0))
    var u_ax = _rv3_cross(up_ref, t).normalized()
    var v_ax = _rv3_cross(t, u_ax).normalized()

    comptime SIDES: Int = 6
    var step_ang = REVIT_TWO_PI / Float32(SIDES)
    for s in range(SIDES):
        var a0 = Float32(s) * step_ang
        var a1 = Float32((s + 1) % SIDES) * step_ang
        var c0 = cos(a0); var s0 = sin(a0)
        var c1 = cos(a1); var s1 = sin(a1)
        var r0 = u_ax * (c0 * radius) + v_ax * (s0 * radius)
        var r1 = u_ax * (c1 * radius) + v_ax * (s1 * radius)
        var q0 = p0 + r0
        var q1 = p0 + r1
        var q2 = p1 + r1
        var q3 = p1 + r0
        var out_hint = (r0 + r1).normalized()
        var fu0 = Float32(s) / Float32(SIDES)
        var fu1 = Float32(s + 1) / Float32(SIDES)
        _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
            q0, q1, q2, q3, fu0, Float32(0.0), fu1, Float32(0.0), fu1, seg_len, fu0, seg_len,
            out_hint)
        # End caps for watertightness
        _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
            p0, q1, q0, Float32(0.5), Float32(0.5), fu1, Float32(0.0), fu0, Float32(0.0),
            t * Float32(-1.0))
        _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
            p1, q3, q2, Float32(0.5), Float32(0.5), fu0, Float32(1.0), fu1, Float32(1.0),
            t)


# ----------------------------------------------------------------------
# v7 — Watertight Parametric Sloped Roof Mesh Builder (Gable / Hip / Mono)
# ----------------------------------------------------------------------
def revit_build_sloped_roof[
    op: MutOrigin,
    on: MutOrigin,
    ou: MutOrigin,
    oi: MutOrigin,
](
    x0: Float32, z0: Float32, x1: Float32, z1: Float32,
    eave_y: Float32, pitch_deg: Float32, overhang: Float32, style: Int32,
    pos: Pointer[Float32, op],
    norm: Pointer[Float32, on],
    uv: Pointer[Float32, ou],
    idx: Pointer[UInt32, oi],
    mut vc: Int32,
    mut ic: Int32,
    max_v: Int32,
    max_i: Int32,
) -> Int32:
    """Generates a watertight 3D sloped roof mesh (`style: 0=Gable, 1=Hip, 2=Mono-slope`)
    with overhang, pitched roof slopes, gable end triangles, fascia trim, and soffit
    underside directly into `pos`/`norm`/`uv`/`idx`. Returns newly emitted index count."""
    var start_ic = ic
    var ov = max(Float32(0.0), overhang)
    var rx0 = min(x0, x1) - ov
    var rx1 = max(x0, x1) + ov
    var rz0 = min(z0, z1) - ov
    var rz1 = max(z0, z1) + ov
    var span_x = max(Float32(0.25), rx1 - rx0)
    var span_z = max(Float32(0.25), rz1 - rz0)
    var p_deg = _clamp_f32(pitch_deg, Float32(3.0), Float32(60.0))
    var tan_p = tan(p_deg * REVIT_DEG2RAD)

    var fascia_h = Float32(0.18)
    var y_bot = eave_y
    var y_top = eave_y + fascia_h
    var inv_t = Float32(0.5)  # 2.0 m tile scale

    # Bottom eave corners (soffit plane) and top eave corners (fascia top)
    var b00 = _RV3(rx0, y_bot, rz0); var b10 = _RV3(rx1, y_bot, rz0)
    var b11 = _RV3(rx1, y_bot, rz1); var b01 = _RV3(rx0, y_bot, rz1)
    var e00 = _RV3(rx0, y_top, rz0); var e10 = _RV3(rx1, y_top, rz0)
    var e11 = _RV3(rx1, y_top, rz1); var e01 = _RV3(rx0, y_top, rz1)

    var sx_u = span_x * inv_t
    var sz_u = span_z * inv_t
    var fh_u = fascia_h * inv_t

    # Watertight soffit underside (-Y outward normal) shared by all 3 roof styles
    _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
        b00, b10, b11, b01,
        Float32(0.0), Float32(0.0), sx_u, Float32(0.0), sx_u, sz_u, Float32(0.0), sz_u,
        _RV3(Float32(0.0), Float32(-1.0), Float32(0.0)))

    var ridge_along_x = span_x >= span_z

    if style == Int32(0):
        # ------------------------------------------------------------------
        # Style 0: Gable Roof (2 slopes + 2 gable triangles + 4 fascia edges)
        # ------------------------------------------------------------------
        # Perimeter fascia skirt (4 edges from y_bot to y_top)
        _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
            b00, e00, e10, b10, Float32(0.0), Float32(0.0), Float32(0.0), fh_u, sx_u, fh_u, sx_u, Float32(0.0),
            _RV3(Float32(0.0), Float32(0.0), Float32(-1.0)))
        _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
            b01, b11, e11, e01, Float32(0.0), Float32(0.0), sx_u, Float32(0.0), sx_u, fh_u, Float32(0.0), fh_u,
            _RV3(Float32(0.0), Float32(0.0), Float32(1.0)))
        _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
            b00, b01, e01, e00, Float32(0.0), Float32(0.0), sz_u, Float32(0.0), sz_u, fh_u, Float32(0.0), fh_u,
            _RV3(Float32(-1.0), Float32(0.0), Float32(0.0)))
        _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
            b10, e10, e11, b11, Float32(0.0), Float32(0.0), Float32(0.0), fh_u, sz_u, fh_u, sz_u, Float32(0.0),
            _RV3(Float32(1.0), Float32(0.0), Float32(0.0)))

        if ridge_along_x:
            var zc = Float32(0.5) * (rz0 + rz1)
            var hs = Float32(0.5) * span_z
            var ridge_h = hs * tan_p
            var yr = y_top + ridge_h
            var ra = _RV3(rx0, yr, zc)
            var rb = _RV3(rx1, yr, zc)
            var sl_u = sqrt(hs * hs + ridge_h * ridge_h) * inv_t

            # -Z slope & +Z slope
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e00, ra, rb, e10,
                Float32(0.0), Float32(0.0), Float32(0.0), sl_u, sx_u, sl_u, sx_u, Float32(0.0),
                _RV3(Float32(0.0), Float32(1.0), -tan_p))
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e01, e11, rb, ra,
                Float32(0.0), Float32(0.0), sx_u, Float32(0.0), sx_u, sl_u, Float32(0.0), sl_u,
                _RV3(Float32(0.0), Float32(1.0), tan_p))
            # Gable end triangles (-X and +X)
            var rh_u = ridge_h * inv_t
            _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e00, e01, ra,
                Float32(0.0), Float32(0.0), sz_u, Float32(0.0), Float32(0.5) * sz_u, rh_u,
                _RV3(Float32(-1.0), Float32(0.0), Float32(0.0)))
            _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e11, e10, rb,
                Float32(0.0), Float32(0.0), sz_u, Float32(0.0), Float32(0.5) * sz_u, rh_u,
                _RV3(Float32(1.0), Float32(0.0), Float32(0.0)))
        else:
            var xc = Float32(0.5) * (rx0 + rx1)
            var hs = Float32(0.5) * span_x
            var ridge_h = hs * tan_p
            var yr = y_top + ridge_h
            var ra = _RV3(xc, yr, rz0)
            var rb = _RV3(xc, yr, rz1)
            var sl_u = sqrt(hs * hs + ridge_h * ridge_h) * inv_t

            # -X slope & +X slope
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e00, e01, rb, ra,
                Float32(0.0), Float32(0.0), sz_u, Float32(0.0), sz_u, sl_u, Float32(0.0), sl_u,
                _RV3(-tan_p, Float32(1.0), Float32(0.0)))
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e10, ra, rb, e11,
                Float32(0.0), Float32(0.0), Float32(0.0), sl_u, sz_u, sl_u, sz_u, Float32(0.0),
                _RV3(tan_p, Float32(1.0), Float32(0.0)))
            # Gable end triangles (-Z and +Z)
            var rh_u = ridge_h * inv_t
            _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e10, e00, ra,
                Float32(0.0), Float32(0.0), sx_u, Float32(0.0), Float32(0.5) * sx_u, rh_u,
                _RV3(Float32(0.0), Float32(0.0), Float32(-1.0)))
            _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e01, e11, rb,
                Float32(0.0), Float32(0.0), sx_u, Float32(0.0), Float32(0.5) * sx_u, rh_u,
                _RV3(Float32(0.0), Float32(0.0), Float32(1.0)))

    elif style == Int32(1):
        # ------------------------------------------------------------------
        # Style 1: Hip Roof (4 equal-pitch slopes + 4 perimeter fascia edges)
        # ------------------------------------------------------------------
        _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
            b00, e00, e10, b10, Float32(0.0), Float32(0.0), Float32(0.0), fh_u, sx_u, fh_u, sx_u, Float32(0.0),
            _RV3(Float32(0.0), Float32(0.0), Float32(-1.0)))
        _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
            b01, b11, e11, e01, Float32(0.0), Float32(0.0), sx_u, Float32(0.0), sx_u, fh_u, Float32(0.0), fh_u,
            _RV3(Float32(0.0), Float32(0.0), Float32(1.0)))
        _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
            b00, b01, e01, e00, Float32(0.0), Float32(0.0), sz_u, Float32(0.0), sz_u, fh_u, Float32(0.0), fh_u,
            _RV3(Float32(-1.0), Float32(0.0), Float32(0.0)))
        _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
            b10, e10, e11, b11, Float32(0.0), Float32(0.0), Float32(0.0), fh_u, sz_u, fh_u, sz_u, Float32(0.0),
            _RV3(Float32(1.0), Float32(0.0), Float32(0.0)))

        var hs = Float32(0.5) * min(span_x, span_z)
        var ridge_h = hs * tan_p
        var yr = y_top + ridge_h
        var sl_u = sqrt(hs * hs + ridge_h * ridge_h) * inv_t
        var hs_u = hs * inv_t

        if abs(span_x - span_z) < Float32(0.05):
            # Square pyramid hip
            var apex = _RV3(Float32(0.5) * (rx0 + rx1), yr, Float32(0.5) * (rz0 + rz1))
            _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e10, e00, apex, Float32(0.0), Float32(0.0), sx_u, Float32(0.0), Float32(0.5) * sx_u, sl_u,
                _RV3(Float32(0.0), Float32(1.0), -tan_p))
            _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e01, e11, apex, Float32(0.0), Float32(0.0), sx_u, Float32(0.0), Float32(0.5) * sx_u, sl_u,
                _RV3(Float32(0.0), Float32(1.0), tan_p))
            _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e00, e01, apex, Float32(0.0), Float32(0.0), sz_u, Float32(0.0), Float32(0.5) * sz_u, sl_u,
                _RV3(-tan_p, Float32(1.0), Float32(0.0)))
            _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e11, e10, apex, Float32(0.0), Float32(0.0), sz_u, Float32(0.0), Float32(0.5) * sz_u, sl_u,
                _RV3(tan_p, Float32(1.0), Float32(0.0)))
        elif ridge_along_x:
            var zc = Float32(0.5) * (rz0 + rz1)
            var ra = _RV3(rx0 + hs, yr, zc)
            var rb = _RV3(rx1 - hs, yr, zc)
            # 2 trapezoidal long slopes (-Z, +Z) + 2 triangular hip ends (-X, +X)
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e00, ra, rb, e10,
                Float32(0.0), Float32(0.0), hs_u, sl_u, sx_u - hs_u, sl_u, sx_u, Float32(0.0),
                _RV3(Float32(0.0), Float32(1.0), -tan_p))
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e01, e11, rb, ra,
                Float32(0.0), Float32(0.0), sx_u, Float32(0.0), sx_u - hs_u, sl_u, hs_u, sl_u,
                _RV3(Float32(0.0), Float32(1.0), tan_p))
            _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e00, e01, ra,
                Float32(0.0), Float32(0.0), sz_u, Float32(0.0), Float32(0.5) * sz_u, sl_u,
                _RV3(-tan_p, Float32(1.0), Float32(0.0)))
            _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e11, e10, rb,
                Float32(0.0), Float32(0.0), sz_u, Float32(0.0), Float32(0.5) * sz_u, sl_u,
                _RV3(tan_p, Float32(1.0), Float32(0.0)))
        else:
            var xc = Float32(0.5) * (rx0 + rx1)
            var ra = _RV3(xc, yr, rz0 + hs)
            var rb = _RV3(xc, yr, rz1 - hs)
            # 2 trapezoidal long slopes (-X, +X) + 2 triangular hip ends (-Z, +Z)
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e00, e01, rb, ra,
                Float32(0.0), Float32(0.0), sz_u, Float32(0.0), sz_u - hs_u, sl_u, hs_u, sl_u,
                _RV3(-tan_p, Float32(1.0), Float32(0.0)))
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e10, ra, rb, e11,
                Float32(0.0), Float32(0.0), hs_u, sl_u, sz_u - hs_u, sl_u, sz_u, Float32(0.0),
                _RV3(tan_p, Float32(1.0), Float32(0.0)))
            _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e10, e00, ra,
                Float32(0.0), Float32(0.0), sx_u, Float32(0.0), Float32(0.5) * sx_u, sl_u,
                _RV3(Float32(0.0), Float32(1.0), -tan_p))
            _emit_tri_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e01, e11, rb,
                Float32(0.0), Float32(0.0), sx_u, Float32(0.0), Float32(0.5) * sx_u, sl_u,
                _RV3(Float32(0.0), Float32(1.0), tan_p))

    else:
        # ------------------------------------------------------------------
        # Style 2: Mono-Slope (Shed) Roof ascending across the shorter span
        # ------------------------------------------------------------------
        if ridge_along_x:
            var rise_h = span_z * tan_p
            var yh = y_top + rise_h
            var h01 = _RV3(rx0, yh, rz1)
            var h11 = _RV3(rx1, yh, rz1)
            var sl_u = sqrt(span_z * span_z + rise_h * rise_h) * inv_t
            var hi_u = (fascia_h + rise_h) * inv_t

            # Sloped roof deck
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e00, h01, h11, e10,
                Float32(0.0), Float32(0.0), Float32(0.0), sl_u, sx_u, sl_u, sx_u, Float32(0.0),
                _RV3(Float32(0.0), Float32(1.0), -tan_p))
            # Low fascia (-Z) & High wall (+Z)
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                b00, e00, e10, b10, Float32(0.0), Float32(0.0), Float32(0.0), fh_u, sx_u, fh_u, sx_u, Float32(0.0),
                _RV3(Float32(0.0), Float32(0.0), Float32(-1.0)))
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                b01, b11, h11, h01, Float32(0.0), Float32(0.0), sx_u, Float32(0.0), sx_u, hi_u, Float32(0.0), hi_u,
                _RV3(Float32(0.0), Float32(0.0), Float32(1.0)))
            # Side trapezoidal walls (-X, +X)
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                b00, b01, h01, e00, Float32(0.0), Float32(0.0), sz_u, Float32(0.0), sz_u, hi_u, Float32(0.0), fh_u,
                _RV3(Float32(-1.0), Float32(0.0), Float32(0.0)))
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                b10, e10, h11, b11, Float32(0.0), Float32(0.0), Float32(0.0), fh_u, sz_u, hi_u, sz_u, Float32(0.0),
                _RV3(Float32(1.0), Float32(0.0), Float32(0.0)))
        else:
            var rise_h = span_x * tan_p
            var yh = y_top + rise_h
            var h10 = _RV3(rx1, yh, rz0)
            var h11 = _RV3(rx1, yh, rz1)
            var sl_u = sqrt(span_x * span_x + rise_h * rise_h) * inv_t
            var hi_u = (fascia_h + rise_h) * inv_t

            # Sloped roof deck
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                e00, e01, h11, h10,
                Float32(0.0), Float32(0.0), sz_u, Float32(0.0), sz_u, sl_u, Float32(0.0), sl_u,
                _RV3(-tan_p, Float32(1.0), Float32(0.0)))
            # Low fascia (-X) & High wall (+X)
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                b00, b01, e01, e00, Float32(0.0), Float32(0.0), sz_u, Float32(0.0), sz_u, fh_u, Float32(0.0), fh_u,
                _RV3(Float32(-1.0), Float32(0.0), Float32(0.0)))
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                b10, h10, h11, b11, Float32(0.0), Float32(0.0), Float32(0.0), hi_u, sz_u, hi_u, sz_u, Float32(0.0),
                _RV3(Float32(1.0), Float32(0.0), Float32(0.0)))
            # Side trapezoidal walls (-Z, +Z)
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                b00, e00, h10, b10, Float32(0.0), Float32(0.0), Float32(0.0), fh_u, sx_u, hi_u, sx_u, Float32(0.0),
                _RV3(Float32(0.0), Float32(0.0), Float32(-1.0)))
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                b01, b11, h11, e01, Float32(0.0), Float32(0.0), sx_u, Float32(0.0), sx_u, hi_u, Float32(0.0), fh_u,
                _RV3(Float32(0.0), Float32(0.0), Float32(1.0)))

    return ic - start_ic


# ----------------------------------------------------------------------
# v8 — IBC 2021 Parametric Multi-Flight Stair Generator
# ----------------------------------------------------------------------
def _emit_flight_run[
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
    fx0: Float32, fy0: Float32, fz0: Float32,
    width: Float32,
    num_steps: Int,
    riser_m: Float32,
    tread_m: Float32,
    dir_z: Float32,  # +1.0 ascending along +Z, -1.0 ascending along -Z
):
    """Emits one stair flight: individual steps, dual sloped stringers, and 1.07 m tubular handrails."""
    var str_w = Float32(0.075)
    var str_depth = Float32(0.24)
    var nosing = Float32(0.025)
    var rail_h = Float32(1.07)   # IBC 1015.3 42-inch guardrail / handrail height
    var mid_h = Float32(0.55)
    var post_r = Float32(0.020)
    var rail_r = Float32(0.024)

    var tread_x0 = fx0 + str_w
    var tread_x1 = fx0 + width - str_w
    var fz_end = fz0 + dir_z * Float32(num_steps) * tread_m
    var fy_end = fy0 + Float32(num_steps) * riser_m

    # 1. Individual solid treads & risers (with 25 mm architectural nosing)
    for i in range(num_steps):
        var y_bot = fy0 + Float32(i) * riser_m
        var y_top = fy0 + Float32(i + 1) * riser_m
        var za = fz0 + dir_z * Float32(i) * tread_m
        var zb = fz0 + dir_z * (Float32(i + 1) * tread_m + nosing)
        _emit_aabb_box(pos, norm, uv, idx, vc, ic, max_v, max_i,
            tread_x0, y_bot, min(za, zb),
            tread_x1, y_top, max(za, zb))

    # 2. Dual sloped structural stringers (left & right)
    _emit_sloped_stringer(pos, norm, uv, idx, vc, ic, max_v, max_i,
        fx0, fx0 + str_w, fz0, fy0 + riser_m * Float32(0.5),
        fz_end, fy_end + riser_m * Float32(0.25), str_depth)
    _emit_sloped_stringer(pos, norm, uv, idx, vc, ic, max_v, max_i,
        fx0 + width - str_w, fx0 + width, fz0, fy0 + riser_m * Float32(0.5),
        fz_end, fy_end + riser_m * Float32(0.25), str_depth)

    # 3. Tubular 1.07 m handrail posts + continuous top rail & mid-rail on both sides
    var run_m = Float32(num_steps) * tread_m
    var post_segs = _clamp_i(Int(ceil(run_m / Float32(1.15))), 2, 4)
    for side in range(2):
        var rx = (fx0 + str_w * Float32(0.5)) if side == 0 else (fx0 + width - str_w * Float32(0.5))
        for k in range(post_segs + 1):
            var frac = Float32(k) / Float32(post_segs)
            var pz = fz0 + dir_z * run_m * frac
            var py = fy0 + Float32(num_steps) * riser_m * frac
            _emit_tube(pos, norm, uv, idx, vc, ic, max_v, max_i,
                _RV3(rx, py, pz),
                _RV3(rx, py + rail_h, pz),
                post_r)
        # Continuous top handrail (1.07 m)
        _emit_tube(pos, norm, uv, idx, vc, ic, max_v, max_i,
            _RV3(rx, fy0 + rail_h, fz0),
            _RV3(rx, fy_end + rail_h, fz_end),
            rail_r)
        # Continuous mid safety rail (0.55 m)
        _emit_tube(pos, norm, uv, idx, vc, ic, max_v, max_i,
            _RV3(rx, fy0 + mid_h, fz0),
            _RV3(rx, fy_end + mid_h, fz_end),
            Float32(0.015))


def revit_build_stair_flight[
    op: MutOrigin,
    on: MutOrigin,
    ou: MutOrigin,
    oi: MutOrigin,
    om: MutOrigin,
](
    x0: Float32, y0: Float32, z0: Float32,
    width: Float32, rise_total: Float32, style: Int32,
    pos: Pointer[Float32, op],
    norm: Pointer[Float32, on],
    uv: Pointer[Float32, ou],
    idx: Pointer[UInt32, oi],
    mut vc: Int32,
    mut ic: Int32,
    max_v: Int32,
    max_i: Int32,
    out_meta: Pointer[Float32, om],
) -> Int32:
    """Generates IBC 2021 parametric stair geometry (`style: 0=Straight, 1=U-Turn w/ Mid-Landing`)
    with individual treads, risers, sloped stringers, and `1.07 m` tubular handrail posts & rails.
    Writes `[num_risers, riser_mm, tread_mm, blondel_2r_t, ibc_pass, total_run_m, slope_deg, rail_h_m]`
    into `out_meta[0..7]` and returns newly emitted index count."""
    var start_ic = ic
    var w = _clamp_f32(width, Float32(0.90), Float32(3.60))
    var rise = _clamp_f32(rise_total, Float32(0.50), Float32(6.50))

    # IBC 1011.5.2: max riser 178 mm (7 in), target ~172-175 mm
    var num_risers = _clamp_i(Int(ceil(rise / Float32(0.175))), 3, 40)
    if style == Int32(1) and num_risers < 4:
        num_risers = 4
    var riser_m = rise / Float32(num_risers)
    var riser_mm = riser_m * Float32(1000.0)

    # Blondel optimal tread depth (2R + T = 630 mm target, IBC min 279 mm)
    var tread_mm = _clamp_f32(Float32(630.0) - Float32(2.0) * riser_mm, Float32(280.0), Float32(340.0))
    var tread_m = tread_mm * Float32(0.001)
    var blondel = Float32(2.0) * riser_mm + tread_mm
    var ibc_ok = (
        blondel >= Float32(600.0)
        and blondel <= Float32(650.0)
        and riser_mm <= Float32(178.0)
        and tread_mm >= Float32(279.0)
        and w >= Float32(0.91)
    )
    var ibc_pass = Float32(1.0) if ibc_ok else Float32(0.0)
    var slope_deg = atan2(riser_m, tread_m) * REVIT_RAD2DEG
    var total_run_m = Float32(num_risers) * tread_m

    if style == Int32(0):
        # Straight flight ascending along +Z
        _emit_flight_run(pos, norm, uv, idx, vc, ic, max_v, max_i,
            x0, y0, z0, w, num_risers, riser_m, tread_m, Float32(1.0))
    else:
        # Style 1: U-Turn (Dog-leg) w/ Mid-Landing
        var n1 = num_risers // 2
        var n2 = num_risers - n1
        var gap = Float32(0.16)
        var land_d = max(w, Float32(1.20))
        var y_mid = y0 + Float32(n1) * riser_m
        var z_land0 = z0 + Float32(n1) * tread_m
        var z_land1 = z_land0 + land_d
        var x_far = x0 + Float32(2.0) * w + gap
        total_run_m = Float32(max(n1, n2)) * tread_m + land_d

        # Flight 1 (+Z)
        _emit_flight_run(pos, norm, uv, idx, vc, ic, max_v, max_i,
            x0, y0, z0, w, n1, riser_m, tread_m, Float32(1.0))

        # Mid-Landing structural slab (200 mm thick)
        _emit_aabb_box(pos, norm, uv, idx, vc, ic, max_v, max_i,
            x0, y_mid - Float32(0.20), z_land0,
            x_far, y_mid, z_land1)

        # Mid-Landing perimeter 1.07 m tubular guardrail (back edge + 2 side edges)
        var rail_h = Float32(1.07)
        var post_r = Float32(0.020)
        var rail_r = Float32(0.024)
        var lx0 = x0 + Float32(0.04)
        var lx1 = x_far - Float32(0.04)
        var lxm = Float32(0.5) * (lx0 + lx1)
        var lz1 = z_land1 - Float32(0.04)
        # Corner + mid landing posts
        _emit_tube(pos, norm, uv, idx, vc, ic, max_v, max_i,
            _RV3(lx0, y_mid, lz1), _RV3(lx0, y_mid + rail_h, lz1), post_r)
        _emit_tube(pos, norm, uv, idx, vc, ic, max_v, max_i,
            _RV3(lxm, y_mid, lz1), _RV3(lxm, y_mid + rail_h, lz1), post_r)
        _emit_tube(pos, norm, uv, idx, vc, ic, max_v, max_i,
            _RV3(lx1, y_mid, lz1), _RV3(lx1, y_mid + rail_h, lz1), post_r)
        # Landing top rails (left side, back, right side)
        _emit_tube(pos, norm, uv, idx, vc, ic, max_v, max_i,
            _RV3(lx0, y_mid + rail_h, z_land0), _RV3(lx0, y_mid + rail_h, lz1), rail_r)
        _emit_tube(pos, norm, uv, idx, vc, ic, max_v, max_i,
            _RV3(lx0, y_mid + rail_h, lz1), _RV3(lx1, y_mid + rail_h, lz1), rail_r)
        _emit_tube(pos, norm, uv, idx, vc, ic, max_v, max_i,
            _RV3(lx1, y_mid + rail_h, lz1), _RV3(lx1, y_mid + rail_h, z_land0), rail_r)

        # Flight 2 (-Z return leg)
        _emit_flight_run(pos, norm, uv, idx, vc, ic, max_v, max_i,
            x0 + w + gap, y_mid, z_land0, w, n2, riser_m, tread_m, Float32(-1.0))

    out_meta[unsafe_offset=0] = Float32(num_risers)
    out_meta[unsafe_offset=1] = riser_mm
    out_meta[unsafe_offset=2] = tread_mm
    out_meta[unsafe_offset=3] = blondel
    out_meta[unsafe_offset=4] = ibc_pass
    out_meta[unsafe_offset=5] = total_run_m
    out_meta[unsafe_offset=6] = slope_deg
    out_meta[unsafe_offset=7] = Float32(1.07)
    return ic - start_ic


# ----------------------------------------------------------------------
# Toposolid Internal Analytical Helpers
# ----------------------------------------------------------------------
@always_inline
def _site_orig_elev(x: Float32, z: Float32) -> Float32:
    """Smooth undulating architectural site topography over [-36 m .. +36 m]."""
    return (
        Float32(0.45)
        + Float32(0.038) * x
        - Float32(0.032) * z
        + Float32(0.85) * sin(x * Float32(0.085)) * cos(z * Float32(0.075))
        + Float32(0.42) * cos((x + z) * Float32(0.065))
    )


@always_inline
def _tri_cut_fill_exact(
    a: Float32, b: Float32, c: Float32, tri_area: Float32,
    mut cut_acc: Float32, mut fill_acc: Float32,
):
    """Exact analytical positive (fill) & negative (cut) volume of linear delta over a triangle."""
    var v0 = a; var v1 = b; var v2 = c
    if v0 > v1:
        var t = v0; v0 = v1; v1 = t
    if v1 > v2:
        var t = v1; v1 = v2; v2 = t
    if v0 > v1:
        var t = v0; v0 = v1; v1 = t

    var signed_vol = tri_area * (v0 + v1 + v2) * Float32(1.0 / 3.0)
    if v0 >= Float32(0.0):
        fill_acc += signed_vol
    elif v2 <= Float32(0.0):
        cut_acc -= signed_vol
    elif v1 <= Float32(0.0):
        # One positive vertex (v2), two non-positive (v0, v1)
        var d0 = max(Float32(1e-6), v2 - v0)
        var d1 = max(Float32(1e-6), v2 - v1)
        var pos_frac = (v2 / d0) * (v2 / d1)
        var fill_tri = tri_area * pos_frac * v2 * Float32(1.0 / 3.0)
        fill_acc += fill_tri
        cut_acc += max(Float32(0.0), fill_tri - signed_vol)
    else:
        # One negative vertex (v0), two positive (v1, v2)
        var d1 = max(Float32(1e-6), v1 - v0)
        var d2 = max(Float32(1e-6), v2 - v0)
        var neg_frac = (-v0 / d1) * (-v0 / d2)
        var cut_tri = tri_area * neg_frac * (-v0) * Float32(1.0 / 3.0)
        cut_acc += cut_tri
        fill_acc += max(Float32(0.0), signed_vol + cut_tri)


# ----------------------------------------------------------------------
# RevitProState — Zero-Heap Freestanding Linear-Memory State Slab (~7.3 KiB)
# ----------------------------------------------------------------------
struct RevitProState(Copyable, Movable):
    """Freestanding zero-heap Revit Pro engineering solver state slab (~7.3 KiB)."""

    # v7 Compound Wall Assembly output:
    # [total_thk_mm, r_total_m2KW, u_value_Wm2K, stc_db, cost_usd_m2, co2_kg_m2, mass_kg_m2, u_pass]
    var wall_out: Array[Float32, 8]

    # v8 Parametric Stair output:
    # [num_risers, riser_mm, tread_mm, blondel_2r_t, ibc_pass, total_run_m, slope_deg, rail_h_m]
    var stair_out: Array[Float32, 8]

    # v8 Toposolid Cut/Fill output:
    # [cut_m3, fill_m3, net_balance_m3, haul_trucks_12m3, earthwork_cost_usd, min_y_m, max_y_m, grid_n]
    var topo_out: Array[Float32, 8]

    # v11 MEP Equal-Friction Duct & Hazen-Williams Pipe output:
    # [equiv_dia_mm, rect_w_mm, rect_h_mm, velocity_ms, dp_pa_per_m, total_dp_pa, fan_kw,
    #  pipe_dia_mm, water_vel_ms, head_loss_m, pump_kw, pipe_dp_pa_per_m,
    #  airflow_m3s, water_lps, total_mep_kw, ashrae_pass]
    var mep_out: Array[Float32, 16]

    # v11 Electrical 3-Phase Panel LPT Balancing output:
    # [phase_a_kva, phase_b_kva, phase_c_kva, total_kva, demand_kva, imbalance_pct,
    #  main_amps, rec_breaker_amps, demand_factor, neutral_amps, volts_ll, circuit_count,
    #  nec_pass, breaker_util_pct, max_phase_kva, min_phase_kva]
    var elec_out: Array[Float32, 16]
    # Assigned phase per circuit (0=Phase A, 1=Phase B, 2=Phase C, -1=unused)
    var elec_assign: Array[Int32, MAX_ELEC_CIRCUITS]

    # v12 ACI 318 / Eurocode 2 Structural Rebar Cage output:
    # [long_bar_count, long_bar_dia_mm, stirrup_dia_mm, stirrup_spacing_mm, stirrup_count,
    #  steel_ratio_pct, total_rebar_kg, rebar_cost_usd, rebar_co2_kg, aci_pass,
    #  capacity_kn_or_knm, util_ratio, ast_prov_mm2, kg_per_m3, cover_mm, concrete_vol_m3]
    var rebar_out: Array[Float32, 16]

    # v8 Toposolid 24x24 elevation & cut/fill grid (stored in linear memory, zero stack bloat)
    var topo_orig_y: Array[Float32, TOPO_GRID_VERTS]
    var topo_graded_y: Array[Float32, TOPO_GRID_VERTS]
    var topo_delta_y: Array[Float32, TOPO_GRID_VERTS]
    var topo_pad_x0: Float32
    var topo_pad_z0: Float32
    var topo_pad_x1: Float32
    var topo_pad_z1: Float32
    var topo_pad_elev: Float32
    var topo_slope_grade: Float32
    var topo_solved: Int32

    def __init__(out self):
        self.wall_out = Array[Float32, 8](fill=Float32(0.0))
        self.stair_out = Array[Float32, 8](fill=Float32(0.0))
        self.topo_out = Array[Float32, 8](fill=Float32(0.0))
        self.mep_out = Array[Float32, 16](fill=Float32(0.0))
        self.elec_out = Array[Float32, 16](fill=Float32(0.0))
        self.elec_assign = Array[Int32, MAX_ELEC_CIRCUITS](fill=Int32(-1))
        self.rebar_out = Array[Float32, 16](fill=Float32(0.0))
        self.topo_orig_y = Array[Float32, TOPO_GRID_VERTS](fill=Float32(0.0))
        self.topo_graded_y = Array[Float32, TOPO_GRID_VERTS](fill=Float32(0.0))
        self.topo_delta_y = Array[Float32, TOPO_GRID_VERTS](fill=Float32(0.0))
        self.topo_pad_x0 = Float32(-12.0)
        self.topo_pad_z0 = Float32(-9.0)
        self.topo_pad_x1 = Float32(12.0)
        self.topo_pad_z1 = Float32(9.0)
        self.topo_pad_elev = Float32(0.0)
        self.topo_slope_grade = Float32(0.333)
        self.topo_solved = Int32(0)

    def init(mut self):
        """Zero-initializes all Revit Pro output buffers in WASM linear memory."""
        for i in range(8):
            self.wall_out[i] = Float32(0.0)
            self.stair_out[i] = Float32(0.0)
            self.topo_out[i] = Float32(0.0)
        for i in range(16):
            self.mep_out[i] = Float32(0.0)
            self.elec_out[i] = Float32(0.0)
            self.rebar_out[i] = Float32(0.0)
        for i in range(MAX_ELEC_CIRCUITS):
            self.elec_assign[i] = Int32(-1)
        for i in range(TOPO_GRID_VERTS):
            self.topo_orig_y[i] = Float32(0.0)
            self.topo_graded_y[i] = Float32(0.0)
            self.topo_delta_y[i] = Float32(0.0)
        self.topo_pad_x0 = Float32(-12.0)
        self.topo_pad_z0 = Float32(-9.0)
        self.topo_pad_x1 = Float32(12.0)
        self.topo_pad_z1 = Float32(9.0)
        self.topo_pad_elev = Float32(0.0)
        self.topo_slope_grade = Float32(0.333)
        self.topo_solved = Int32(0)

    # ==========================================================================
    # 1. v7 — Compound Wall Assembly Thermal, Acoustic, 5D Cost & 6D Carbon Eval
    # ==========================================================================
    def revit_compound_wall_eval[
        ot: Origin, ok: Origin, oc: Origin, oe: Origin,
    ](
        mut self,
        layer_count: Int32,
        thk_mm_ptr: Pointer[Float32, ot],
        k_val_ptr: Pointer[Float32, ok],
        cost_m2_ptr: Pointer[Float32, oc],
        co2_m2_ptr: Pointer[Float32, oe],
    ) -> Float32:
        """Evaluates up to 8 layers of a compound wall assembly per ISO 6946 & ASTM E90.
        Writes `[total_thk_mm, r_total, u_value, stc_db, total_cost_m2, total_co2_m2,
        est_mass_kg_m2, u_pass]` into `self.wall_out[0..7]` and returns `u_value`."""
        var n = _clamp_i(Int(layer_count), 0, MAX_WALL_LAYERS)
        var total_thk_mm = Float32(0.0)
        var r_layers = Float32(0.0)
        var total_cost = Float32(0.0)
        var total_co2 = Float32(0.0)
        var est_mass = Float32(0.0)
        var insul_thk_mm = Float32(0.0)
        var rigid_leaves = Int(0)

        for i in range(n):
            var thk_mm = max(Float32(0.0), thk_mm_ptr[unsafe_offset=i])
            var k_val = max(Float32(0.005), k_val_ptr[unsafe_offset=i])
            var cost_i = max(Float32(0.0), cost_m2_ptr[unsafe_offset=i])
            var co2_i = max(Float32(0.0), co2_m2_ptr[unsafe_offset=i])

            total_thk_mm += thk_mm
            r_layers += (thk_mm * Float32(0.001)) / k_val
            total_cost += cost_i
            total_co2 += co2_i

            # Infer areal surface mass & cavity decoupling from layer conductivity
            var est_rho: Float32
            if k_val < Float32(0.08):
                est_rho = Float32(45.0)
                insul_thk_mm += thk_mm
            elif k_val < Float32(0.35):
                est_rho = Float32(720.0)
                if thk_mm >= Float32(10.0):
                    rigid_leaves += 1
            elif k_val < Float32(1.20):
                est_rho = Float32(1750.0)
                if thk_mm >= Float32(20.0):
                    rigid_leaves += 1
            else:
                est_rho = Float32(2350.0)
                if thk_mm >= Float32(25.0):
                    rigid_leaves += 1
            est_mass += (thk_mm * Float32(0.001)) * est_rho

        # ISO 6946 horizontal heat-flow surface resistances: R_si = 0.13, R_se = 0.04 m²K/W
        var r_total = Float32(0.13) + Float32(0.04) + r_layers
        var u_value = Float32(1.0) / max(Float32(0.17), r_total)

        # ASTM E90 empirical mass-law STC + fibrous cavity decoupling + impedance bonus
        var stc_mass = Float32(14.5) * log10(max(Float32(5.0), est_mass)) + Float32(14.0)
        var cavity_bonus = Float32(0.0)
        if insul_thk_mm > Float32(0.0):
            var decouple = Float32(1.0) if rigid_leaves >= 2 else Float32(0.45)
            cavity_bonus = min(Float32(11.0), insul_thk_mm * Float32(0.075)) * decouple
        var layer_bonus = min(Float32(5.0), Float32(max(0, n - 1)) * Float32(0.85))
        var stc = _clamp_f32(stc_mass + cavity_bonus + layer_bonus, Float32(25.0), Float32(72.0))
        var u_pass = Float32(1.0) if u_value <= Float32(0.36) else Float32(0.0)

        self.wall_out[0] = total_thk_mm
        self.wall_out[1] = r_total
        self.wall_out[2] = u_value
        self.wall_out[3] = stc
        self.wall_out[4] = total_cost
        self.wall_out[5] = total_co2
        self.wall_out[6] = est_mass
        self.wall_out[7] = u_pass
        return u_value

    # ==========================================================================
    # 3. v8 — Convenience Method Wrapper for Parametric Stair Flight -> self.stair_out
    # ==========================================================================
    def revit_build_stair_flight[
        op: MutOrigin,
        on: MutOrigin,
        ou: MutOrigin,
        oi: MutOrigin,
    ](
        mut self,
        x0: Float32, y0: Float32, z0: Float32,
        width: Float32, rise_total: Float32, style: Int32,
        pos: Pointer[Float32, op],
        norm: Pointer[Float32, on],
        uv: Pointer[Float32, ou],
        idx: Pointer[UInt32, oi],
        mut vc: Int32,
        mut ic: Int32,
        max_v: Int32,
        max_i: Int32,
    ) -> Int32:
        """Builds parametric stair geometry and stores IBC metadata in `self.stair_out`."""
        return revit_build_stair_flight(
            x0, y0, z0, width, rise_total, style,
            pos, norm, uv, idx, vc, ic, max_v, max_i,
            self.stair_out.unsafe_ptr(),
        )

    # ==========================================================================
    # 4. v8 — Toposolid 24x24 Site Grading, Cut/Fill Balance & Mesh Builder
    # ==========================================================================
    def revit_solve_toposolid(
        mut self,
        pad_x0: Float32, pad_z0: Float32,
        pad_x1: Float32, pad_z1: Float32,
        pad_elev: Float32, slope_grade: Float32,
    ) -> Float32:
        """Evaluates 24x24 topographic site grid (-36 m..+36 m), grades building pad with
        cut/fill tie-in slopes, and computes exact Cut, Fill, Net Balance, Haul Trucks
        (12 m³/truck), and Earthwork Cost ($) into `self.topo_out[0..7]`."""
        var px0 = min(pad_x0, pad_x1)
        var px1 = max(pad_x0, pad_x1)
        var pz0 = min(pad_z0, pad_z1)
        var pz1 = max(pad_z0, pad_z1)
        var sg = _clamp_f32(slope_grade, Float32(0.05), Float32(2.0))

        self.topo_pad_x0 = px0
        self.topo_pad_z0 = pz0
        self.topo_pad_x1 = px1
        self.topo_pad_z1 = pz1
        self.topo_pad_elev = pad_elev
        self.topo_slope_grade = sg

        var step = (Float32(2.0) * TOPO_HALF_EXTENT) / Float32(TOPO_GRID_N - 1)
        var min_y = Float32(1e6)
        var max_y = Float32(-1e6)

        for iz in range(TOPO_GRID_N):
            var z = -TOPO_HALF_EXTENT + Float32(iz) * step
            var row = iz * TOPO_GRID_N
            for ix in range(TOPO_GRID_N):
                var x = -TOPO_HALF_EXTENT + Float32(ix) * step
                var y_orig = _site_orig_elev(x, z)

                var dx = max(Float32(0.0), max(px0 - x, x - px1))
                var dz = max(Float32(0.0), max(pz0 - z, z - pz1))
                var dist = sqrt(dx * dx + dz * dz)

                var y_gr = pad_elev
                if dist > Float32(1e-4):
                    if y_orig >= pad_elev:
                        y_gr = min(y_orig, pad_elev + dist * sg)
                    else:
                        y_gr = max(y_orig, pad_elev - dist * sg)

                var k = row + ix
                self.topo_orig_y[k] = y_orig
                self.topo_graded_y[k] = y_gr
                self.topo_delta_y[k] = y_gr - y_orig
                if y_gr < min_y:
                    min_y = y_gr
                if y_gr > max_y:
                    max_y = y_gr

        # Exact linear-triangle integration across all 23x23x2 terrain triangles
        var tri_area = Float32(0.5) * step * step
        var cut_vol = Float32(0.0)
        var fill_vol = Float32(0.0)

        for iz in range(TOPO_GRID_N - 1):
            var r0 = iz * TOPO_GRID_N
            var r1 = (iz + 1) * TOPO_GRID_N
            for ix in range(TOPO_GRID_N - 1):
                var d00 = self.topo_delta_y[r0 + ix]
                var d10 = self.topo_delta_y[r0 + ix + 1]
                var d01 = self.topo_delta_y[r1 + ix]
                var d11 = self.topo_delta_y[r1 + ix + 1]
                _tri_cut_fill_exact(d00, d01, d11, tri_area, cut_vol, fill_vol)
                _tri_cut_fill_exact(d00, d11, d10, tri_area, cut_vol, fill_vol)

        var net_balance = fill_vol - cut_vol
        var haul_trucks = ceil(abs(net_balance) / Float32(12.0))
        # RSMeans earthwork unit rates: $22.50/m³ cut, $28.00/m³ compacted fill, $14.50/m³ net haul
        var earthwork_cost = (
            cut_vol * Float32(22.50)
            + fill_vol * Float32(28.00)
            + abs(net_balance) * Float32(14.50)
        )

        self.topo_out[0] = cut_vol
        self.topo_out[1] = fill_vol
        self.topo_out[2] = net_balance
        self.topo_out[3] = haul_trucks
        self.topo_out[4] = earthwork_cost
        self.topo_out[5] = min_y
        self.topo_out[6] = max_y
        self.topo_out[7] = Float32(TOPO_GRID_N)
        self.topo_solved = Int32(1)
        return net_balance

    def revit_build_toposolid_mesh[
        op: MutOrigin,
        on: MutOrigin,
        ou: MutOrigin,
        oi: MutOrigin,
    ](
        self,
        pos: Pointer[Float32, op],
        norm: Pointer[Float32, on],
        uv: Pointer[Float32, ou],
        idx: Pointer[UInt32, oi],
        mut vc: Int32,
        mut ic: Int32,
        max_v: Int32,
        max_i: Int32,
    ) -> Int32:
        """Emits the watertight 24x24 graded Toposolid terrain mesh (smooth surface + perimeter
        earth-cut skirt + base cap; 948 verts, 3732 indices) into staging buffers."""
        var start_ic = ic
        var base = Int(vc)
        var i0 = Int(ic)
        var top_tris_idx = (TOPO_GRID_N - 1) * (TOPO_GRID_N - 1) * 6
        if base + TOPO_GRID_VERTS > Int(max_v) or i0 + top_tris_idx > Int(max_i):
            return Int32(0)

        var step = (Float32(2.0) * TOPO_HALF_EXTENT) / Float32(TOPO_GRID_N - 1)
        var inv_2step = Float32(1.0) / (Float32(2.0) * step)
        var min_y = self.topo_out[5] if self.topo_solved != Int32(0) else Float32(-2.0)

        # 1. Emit 24x24 smooth top surface vertices with central-difference normals
        for iz in range(TOPO_GRID_N):
            var z = -TOPO_HALF_EXTENT + Float32(iz) * step
            var row = iz * TOPO_GRID_N
            var iz_m = max(0, iz - 1)
            var iz_p = min(TOPO_GRID_N - 1, iz + 1)
            var dz_span = Float32(iz_p - iz_m) * step
            for ix in range(TOPO_GRID_N):
                var x = -TOPO_HALF_EXTENT + Float32(ix) * step
                var k = row + ix
                var y = self.topo_graded_y[k] if self.topo_solved != Int32(0) else _site_orig_elev(x, z)

                var ix_m = max(0, ix - 1)
                var ix_p = min(TOPO_GRID_N - 1, ix + 1)
                var dx_span = Float32(ix_p - ix_m) * step

                var y_xm = self.topo_graded_y[row + ix_m] if self.topo_solved != Int32(0) else _site_orig_elev(-TOPO_HALF_EXTENT + Float32(ix_m) * step, z)
                var y_xp = self.topo_graded_y[row + ix_p] if self.topo_solved != Int32(0) else _site_orig_elev(-TOPO_HALF_EXTENT + Float32(ix_p) * step, z)
                var y_zm = self.topo_graded_y[iz_m * TOPO_GRID_N + ix] if self.topo_solved != Int32(0) else _site_orig_elev(x, -TOPO_HALF_EXTENT + Float32(iz_m) * step)
                var y_zp = self.topo_graded_y[iz_p * TOPO_GRID_N + ix] if self.topo_solved != Int32(0) else _site_orig_elev(x, -TOPO_HALF_EXTENT + Float32(iz_p) * step)

                var dydx = (y_xp - y_xm) / max(Float32(1e-4), dx_span)
                var dydz = (y_zp - y_zm) / max(Float32(1e-4), dz_span)
                var n = _RV3(-dydx, Float32(1.0), -dydz).normalized()
                # Suppress unused helper warning via clean scale usage
                var u_coord = (x + TOPO_HALF_EXTENT) * inv_2step
                var v_coord = (z + TOPO_HALF_EXTENT) * inv_2step

                var vi = base + k
                var p0 = vi * 3
                pos[unsafe_offset=p0 + 0] = x
                pos[unsafe_offset=p0 + 1] = y
                pos[unsafe_offset=p0 + 2] = z
                norm[unsafe_offset=p0 + 0] = n.x
                norm[unsafe_offset=p0 + 1] = n.y
                norm[unsafe_offset=p0 + 2] = n.z
                var u0 = vi * 2
                uv[unsafe_offset=u0 + 0] = u_coord
                uv[unsafe_offset=u0 + 1] = v_coord

        vc = Int32(base + TOPO_GRID_VERTS)

        # 2. Emit 23x23x2 CCW (+Y outward) top surface triangles
        var cur_i = i0
        for iz in range(TOPO_GRID_N - 1):
            var r0 = base + iz * TOPO_GRID_N
            var r1 = base + (iz + 1) * TOPO_GRID_N
            for ix in range(TOPO_GRID_N - 1):
                var v00 = UInt32(r0 + ix)
                var v10 = UInt32(r0 + ix + 1)
                var v01 = UInt32(r1 + ix)
                var v11 = UInt32(r1 + ix + 1)
                idx[unsafe_offset=cur_i + 0] = v00
                idx[unsafe_offset=cur_i + 1] = v01
                idx[unsafe_offset=cur_i + 2] = v11
                idx[unsafe_offset=cur_i + 3] = v00
                idx[unsafe_offset=cur_i + 4] = v11
                idx[unsafe_offset=cur_i + 5] = v10
                cur_i += 6
        ic = Int32(cur_i)

        # 3. Watertight earth-block perimeter skirts down to base_y = min_y - 2.0 m
        var base_y = min_y - Float32(2.0)
        var last = TOPO_GRID_N - 1
        var e_min = -TOPO_HALF_EXTENT
        var e_max = TOPO_HALF_EXTENT

        for k in range(TOPO_GRID_N - 1):
            var c0 = e_min + Float32(k) * step
            var c1 = e_min + Float32(k + 1) * step
            # -Z edge (iz = 0)
            var y_nz0 = self.topo_graded_y[k] if self.topo_solved != Int32(0) else _site_orig_elev(c0, e_min)
            var y_nz1 = self.topo_graded_y[k + 1] if self.topo_solved != Int32(0) else _site_orig_elev(c1, e_min)
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                _RV3(c0, base_y, e_min), _RV3(c0, y_nz0, e_min),
                _RV3(c1, y_nz1, e_min), _RV3(c1, base_y, e_min),
                Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0), Float32(1.0), Float32(1.0), Float32(1.0), Float32(0.0),
                _RV3(Float32(0.0), Float32(0.0), Float32(-1.0)))

            # +Z edge (iz = last)
            var y_pz0 = self.topo_graded_y[last * TOPO_GRID_N + k] if self.topo_solved != Int32(0) else _site_orig_elev(c0, e_max)
            var y_pz1 = self.topo_graded_y[last * TOPO_GRID_N + k + 1] if self.topo_solved != Int32(0) else _site_orig_elev(c1, e_max)
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                _RV3(c0, base_y, e_max), _RV3(c1, base_y, e_max),
                _RV3(c1, y_pz1, e_max), _RV3(c0, y_pz0, e_max),
                Float32(0.0), Float32(0.0), Float32(1.0), Float32(0.0), Float32(1.0), Float32(1.0), Float32(0.0), Float32(1.0),
                _RV3(Float32(0.0), Float32(0.0), Float32(1.0)))

            # -X edge (ix = 0)
            var y_nx0 = self.topo_graded_y[k * TOPO_GRID_N] if self.topo_solved != Int32(0) else _site_orig_elev(e_min, c0)
            var y_nx1 = self.topo_graded_y[(k + 1) * TOPO_GRID_N] if self.topo_solved != Int32(0) else _site_orig_elev(e_min, c1)
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                _RV3(e_min, base_y, c0), _RV3(e_min, base_y, c1),
                _RV3(e_min, y_nx1, c1), _RV3(e_min, y_nx0, c0),
                Float32(0.0), Float32(0.0), Float32(1.0), Float32(0.0), Float32(1.0), Float32(1.0), Float32(0.0), Float32(1.0),
                _RV3(Float32(-1.0), Float32(0.0), Float32(0.0)))

            # +X edge (ix = last)
            var y_px0 = self.topo_graded_y[k * TOPO_GRID_N + last] if self.topo_solved != Int32(0) else _site_orig_elev(e_max, c0)
            var y_px1 = self.topo_graded_y[(k + 1) * TOPO_GRID_N + last] if self.topo_solved != Int32(0) else _site_orig_elev(e_max, c1)
            _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
                _RV3(e_max, base_y, c0), _RV3(e_max, y_px0, c0),
                _RV3(e_max, y_px1, c1), _RV3(e_max, base_y, c1),
                Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0), Float32(1.0), Float32(1.0), Float32(1.0), Float32(0.0),
                _RV3(Float32(1.0), Float32(0.0), Float32(0.0)))

        # 4. Watertight bottom cap (-Y outward normal)
        _emit_quad_n(pos, norm, uv, idx, vc, ic, max_v, max_i,
            _RV3(e_min, base_y, e_min), _RV3(e_max, base_y, e_min),
            _RV3(e_max, base_y, e_max), _RV3(e_min, base_y, e_max),
            Float32(0.0), Float32(0.0), Float32(1.0), Float32(0.0), Float32(1.0), Float32(1.0), Float32(0.0), Float32(1.0),
            _RV3(Float32(0.0), Float32(-1.0), Float32(0.0)))

        return ic - start_ic

    # ==========================================================================
    # 5. v11 — ASHRAE Equal-Friction HVAC Duct & Hazen-Williams Pipe Solver
    # ==========================================================================
    def revit_solve_mep_sizing(
        mut self,
        airflow_cfm: Float32,
        max_vel_ms: Float32,
        duct_len_m: Float32,
        water_gpm: Float32,
        pipe_len_m: Float32,
    ) -> Float32:
        """Computes ASHRAE equal-friction HVAC duct sizing (Altshul-Tsal Darcy-Weisbach
        + Huebscher equivalent rectangle) AND Hazen-Williams (C=130) chilled-water pipe
        sizing into `self.mep_out[0..15]`. Returns combined `fan_kw + pump_kw`."""
        # --- Part A: ASHRAE Equal-Friction HVAC Ductwork ---
        var cfm = max(Float32(25.0), airflow_cfm)
        var vmax = _clamp_f32(max_vel_ms, Float32(1.5), Float32(20.0))
        var d_len = max(Float32(1.0), duct_len_m)

        var q_m3s = cfm * Float32(0.0004719474)  # 1 CFM -> m³/s
        var a_req = q_m3s / vmax
        var d_raw_mm = sqrt(Float32(4.0) * a_req / REVIT_PI) * Float32(1000.0)
        # Snap to standard 25 mm metric spiral duct increments (min 100 mm)
        var equiv_dia_mm = max(Float32(100.0), ceil(d_raw_mm / Float32(25.0)) * Float32(25.0))
        var d_m = equiv_dia_mm * Float32(0.001)

        var vel_ms = q_m3s / (Float32(0.25) * REVIT_PI * d_m * d_m)

        # Huebscher ASHRAE equivalent rectangular duct at 1.5:1 ceiling-plenum aspect ratio
        # d_e = 1.30 * (a*b)^0.625 / (a+b)^0.25 => for a=1.5b, d_e = 1.3322 * b
        var rect_h_mm = max(Float32(100.0), ceil((equiv_dia_mm / Float32(1.3322)) / Float32(25.0)) * Float32(25.0))
        var rect_w_mm = max(rect_h_mm, ceil((rect_h_mm * Float32(1.5)) / Float32(25.0)) * Float32(25.0))

        # Altshul-Tsal friction factor (galvanized sheet steel eps=0.09 mm, air rho=1.204 kg/m³)
        var re = max(Float32(2500.0), (vel_ms * d_m) / Float32(1.51e-5))
        var f_prime = Float32(0.11) * pow(Float32(0.00009) / d_m + Float32(68.0) / re, Float32(0.25))
        var f_darcy = f_prime if f_prime >= Float32(0.018) else (Float32(0.85) * f_prime + Float32(0.0028))

        var dp_pa_per_m = f_darcy * (Float32(1.0) / d_m) * Float32(0.5) * Float32(1.204) * vel_ms * vel_ms
        # Total pressure drop: straight run + 35% fittings (elbows/tees) + 80 Pa terminal/coil
        var total_dp_pa = dp_pa_per_m * d_len * Float32(1.35) + Float32(80.0)
        var fan_kw = (q_m3s * total_dp_pa) / (Float32(1000.0) * Float32(0.65))

        # --- Part B: Hazen-Williams (C=130) Chilled-Water Piping ---
        var gpm = max(Float32(2.0), water_gpm)
        var p_len = max(Float32(1.0), pipe_len_m)
        var qw_m3s = gpm * Float32(6.30902e-5)  # 1 US GPM -> m³/s

        # Target hydronic velocity 1.8 m/s (ASHRAE 90.1 / noise-erosion ceiling 2.4 m/s)
        var p_raw_mm = sqrt(Float32(4.0) * qw_m3s / (REVIT_PI * Float32(1.8))) * Float32(1000.0)
        var dn_sizes: Array[Float32, 16] = [
            Float32(15.0), Float32(20.0), Float32(25.0), Float32(32.0),
            Float32(40.0), Float32(50.0), Float32(65.0), Float32(80.0),
            Float32(100.0), Float32(125.0), Float32(150.0), Float32(200.0),
            Float32(250.0), Float32(300.0), Float32(350.0), Float32(400.0),
        ]
        var pipe_dia_mm = dn_sizes[15]
        for i in range(16):
            if dn_sizes[i] >= p_raw_mm:
                pipe_dia_mm = dn_sizes[i]
                break

        var dp_m = pipe_dia_mm * Float32(0.001)
        var water_vel_ms = qw_m3s / (Float32(0.25) * REVIT_PI * dp_m * dp_m)

        # Hazen-Williams SI head loss: S = 10.67 * Q^1.852 / (C^1.852 * D^4.8704) [m H2O / m]
        var c_pow = pow(Float32(130.0), Float32(1.852))
        var hf_per_m = Float32(10.67) * pow(qw_m3s, Float32(1.852)) / (c_pow * pow(dp_m, Float32(4.8704)))
        # Total head loss: straight run + 25% valves/fittings + 3.5 m coil/chiller drop
        var head_loss_m = hf_per_m * p_len * Float32(1.25) + Float32(3.5)
        var pump_kw = (Float32(998.0) * Float32(9.81) * qw_m3s * head_loss_m) / (Float32(1000.0) * Float32(0.70))

        var ashrae_pass = Float32(1.0) if (dp_pa_per_m <= Float32(1.25) and water_vel_ms <= Float32(2.4)) else Float32(0.0)

        self.mep_out[0] = equiv_dia_mm
        self.mep_out[1] = rect_w_mm
        self.mep_out[2] = rect_h_mm
        self.mep_out[3] = vel_ms
        self.mep_out[4] = dp_pa_per_m
        self.mep_out[5] = total_dp_pa
        self.mep_out[6] = fan_kw
        self.mep_out[7] = pipe_dia_mm
        self.mep_out[8] = water_vel_ms
        self.mep_out[9] = head_loss_m
        self.mep_out[10] = pump_kw
        self.mep_out[11] = hf_per_m * Float32(9806.65)
        self.mep_out[12] = q_m3s
        self.mep_out[13] = qw_m3s * Float32(1000.0)
        self.mep_out[14] = fan_kw + pump_kw
        self.mep_out[15] = ashrae_pass
        return fan_kw + pump_kw

    # ==========================================================================
    # 6. v11 — 3-Phase Electrical Panel LPT Balancer & NEC 220/240.6 Sizing
    # ==========================================================================
    def revit_solve_elec_panel[ol: Origin](
        mut self,
        circuit_count: Int32,
        load_va_ptr: Pointer[Float32, ol],
        volts: Float32,
    ) -> Float32:
        """Balances up to 24 electrical circuits across 3 phases (A=0, B=1, C=2) via greedy
        LPT (Longest Processing Time) assignment. Writes telemetry into `self.elec_out[0..15]`
        and per-circuit phase assignment into `self.elec_assign[0..23]`. Returns `imbalance_pct`."""
        var n = _clamp_i(Int(circuit_count), 0, MAX_ELEC_CIRCUITS)
        var v_ll = _clamp_f32(volts, Float32(120.0), Float32(600.0))

        for i in range(MAX_ELEC_CIRCUITS):
            self.elec_assign[i] = Int32(-1)
        for i in range(16):
            self.elec_out[i] = Float32(0.0)
        if n <= 0:
            return Float32(0.0)

        var loads = Array[Float32, MAX_ELEC_CIRCUITS](fill=Float32(0.0))
        var order = Array[Int32, MAX_ELEC_CIRCUITS](fill=Int32(0))
        for i in range(n):
            loads[i] = max(Float32(0.0), load_va_ptr[unsafe_offset=i])
            order[i] = Int32(i)

        # Deterministic insertion sort descending by load VA (stable tie-break by circuit index)
        for i in range(1, n):
            var key_idx = order[i]
            var key_val = loads[Int(key_idx)]
            var j = i - 1
            while j >= 0 and loads[Int(order[j])] < key_val:
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = key_idx

        # Greedy LPT assignment to least-loaded phase
        var ph_va = Array[Float32, 3](fill=Float32(0.0))
        for k in range(n):
            var cid = Int(order[k])
            var best_p = 0
            if ph_va[1] < ph_va[best_p]:
                best_p = 1
            if ph_va[2] < ph_va[best_p]:
                best_p = 2
            self.elec_assign[cid] = Int32(best_p)
            ph_va[best_p] += loads[cid]

        var pa = ph_va[0] * Float32(0.001)
        var pb = ph_va[1] * Float32(0.001)
        var pc = ph_va[2] * Float32(0.001)
        var total_kva = pa + pb + pc

        # NEC Article 220 demand factor (first 10 kVA @ 100%, remainder @ 50%, min 0.72 commercial floor)
        var demand_kva = total_kva
        if total_kva > Float32(10.0):
            var nec_step = Float32(10.0) + (total_kva - Float32(10.0)) * Float32(0.50)
            demand_kva = max(nec_step, total_kva * Float32(0.72))
        var df = demand_kva / max(Float32(0.001), total_kva)

        # NEMA MG-1 phase imbalance %
        var avg_p = total_kva * Float32(1.0 / 3.0)
        var max_dev = max(abs(pa - avg_p), max(abs(pb - avg_p), abs(pc - avg_p)))
        var imbalance_pct = (max_dev / max(Float32(0.001), avg_p)) * Float32(100.0) if total_kva > Float32(0.001) else Float32(0.0)

        # 3-Phase line current & NEC 215.2 (125% continuous) -> NEC 240.6(A) standard breaker
        var sqrt3 = Float32(1.7320508)
        var main_amps = (demand_kva * Float32(1000.0)) / (sqrt3 * v_ll)
        var req_amps = main_amps * Float32(1.25)

        var brk_table: Array[Float32, 20] = [
            Float32(60.0), Float32(100.0), Float32(125.0), Float32(150.0), Float32(175.0),
            Float32(200.0), Float32(225.0), Float32(250.0), Float32(300.0), Float32(350.0),
            Float32(400.0), Float32(500.0), Float32(600.0), Float32(800.0), Float32(1000.0),
            Float32(1200.0), Float32(1600.0), Float32(2000.0), Float32(2500.0), Float32(3000.0),
        ]
        var rec_breaker = Float32(4000.0)
        for i in range(20):
            if brk_table[i] >= req_amps:
                rec_breaker = brk_table[i]
                break

        # Exact 3-phase vector neutral current |I_A + I_B*e^(-j120) + I_C*e^(+j120)|
        var v_ln = v_ll / sqrt3
        var ia = ph_va[0] / v_ln
        var ib = ph_va[1] / v_ln
        var ic_amp = ph_va[2] / v_ln
        var neut_sq = max(Float32(0.0), ia * ia + ib * ib + ic_amp * ic_amp - ia * ib - ib * ic_amp - ic_amp * ia)
        var i_neutral = sqrt(neut_sq)

        var nec_pass = Float32(1.0) if imbalance_pct <= Float32(10.0) else Float32(0.0)

        self.elec_out[0] = pa
        self.elec_out[1] = pb
        self.elec_out[2] = pc
        self.elec_out[3] = total_kva
        self.elec_out[4] = demand_kva
        self.elec_out[5] = imbalance_pct
        self.elec_out[6] = main_amps
        self.elec_out[7] = rec_breaker
        self.elec_out[8] = df
        self.elec_out[9] = i_neutral
        self.elec_out[10] = v_ll
        self.elec_out[11] = Float32(n)
        self.elec_out[12] = nec_pass
        self.elec_out[13] = (main_amps / max(Float32(1.0), rec_breaker)) * Float32(100.0)
        self.elec_out[14] = max(pa, max(pb, pc))
        self.elec_out[15] = min(pa, min(pb, pc))
        return imbalance_pct

    # ==========================================================================
    # 7. v12 — ACI 318-19 / Eurocode 2 Structural Reinforcement Cage Solver
    # ==========================================================================
    def revit_solve_rebar_cage(
        mut self,
        elem_cls: Int32,
        dx: Float32, dy: Float32, dz: Float32,
        fck_mpa: Float32, fy_mpa: Float32, axial_kn: Float32,
    ) -> Float32:
        """Computes ACI 318-19 / Eurocode 2 structural rebar cage sizing for Columns (2),
        Beams (3), Footings (11), Slabs (1), and Walls (0). Writes telemetry into
        `self.rebar_out[0..15]` and returns `total_rebar_kg`."""
        var ex = max(Float32(0.12), abs(dx))
        var ey = max(Float32(0.12), abs(dy))
        var ez = max(Float32(0.12), abs(dz))
        var fc = _clamp_f32(fck_mpa, Float32(20.0), Float32(80.0))
        var fy = _clamp_f32(fy_mpa, Float32(300.0), Float32(600.0))
        var pu_kn = max(Float32(0.0), abs(axial_kn))
        var vol_m3 = ex * ey * ez

        var bar_dias: Array[Float32, 7] = [
            Float32(10.0), Float32(12.0), Float32(16.0), Float32(20.0),
            Float32(25.0), Float32(28.0), Float32(32.0),
        ]

        var long_count = Int(4)
        var long_dia = Float32(16.0)
        var stir_dia: Float32
        var stir_spacing: Float32
        var stir_count: Int
        var ast_prov_mm2 = Float32(0.0)
        var steel_ratio_pct: Float32
        var total_kg: Float32
        var cap_val: Float32
        var util_ratio: Float32
        var cover_mm: Float32
        var aci_pass: Float32

        if elem_cls == REVIT_CLS_BEAM:
            # --- ACI 318 Flexural Beam Cage ---
            cover_mm = Float32(40.0)
            var span_m = max(ex, ez)
            var b_m = min(ex, ez)
            var h_m = ey
            var b_mm = b_m * Float32(1000.0)
            var h_mm = h_m * Float32(1000.0)
            var d_mm = max(Float32(100.0), h_mm - Float32(55.0))
            var ag_mm2 = b_mm * h_mm

            # Interpret axial_kn as factored total gravity load Wu (kN) -> Mu = Wu*L/8 (kN*m)
            var mu_knm = max(Float32(15.0), pu_kn * span_m * Float32(0.125))
            var as_min = max(Float32(0.25) * sqrt(fc) / fy, Float32(1.4) / fy) * b_mm * d_mm
            var as_flex = (mu_knm * Float32(1e6)) / (Float32(0.90) * fy * Float32(0.88) * d_mm)
            var as_req_bot = max(as_min, as_flex)

            # Pick bottom flexural bars (2..6) + 2 top compression/hanger bars
            var found_b = False
            var bot_cnt = Int(2)
            for bi in range(1, 7):
                var d_try = bar_dias[bi]
                var a1 = Float32(0.25) * REVIT_PI * d_try * d_try
                for cnt in range(2, 7):
                    if Float32(cnt) * a1 >= as_req_bot:
                        bot_cnt = cnt
                        long_dia = d_try
                        found_b = True
                        break
                if found_b:
                    break
            if not found_b:
                bot_cnt = 6
                long_dia = Float32(32.0)

            long_count = bot_cnt + 2  # +2 top continuous hanger bars
            var bar_area_mm2 = Float32(0.25) * REVIT_PI * long_dia * long_dia
            var as_bot_prov = Float32(bot_cnt) * bar_area_mm2
            ast_prov_mm2 = Float32(long_count) * bar_area_mm2
            steel_ratio_pct = (ast_prov_mm2 / max(Float32(1.0), ag_mm2)) * Float32(100.0)

            # ACI 318 §9.7.6.2.2 closed shear stirrups
            stir_dia = Float32(10.0) if pu_kn < Float32(450.0) else Float32(12.0)
            var s_lim = min(d_mm * Float32(0.5), Float32(250.0))
            stir_spacing = _clamp_f32(ceil(s_lim / Float32(25.0)) * Float32(25.0) - Float32(25.0), Float32(100.0), Float32(250.0))
            stir_count = Int(ceil((span_m * Float32(1000.0)) / stir_spacing)) + 1

            var stir_perim_m = Float32(2.0) * (max(Float32(0.08), b_m - Float32(0.08)) + max(Float32(0.10), h_m - Float32(0.08))) + Float32(0.22)
            var long_m3 = Float32(long_count) * (span_m + Float32(0.50)) * (bar_area_mm2 * Float32(1e-6))
            var stir_m3 = Float32(stir_count) * stir_perim_m * (Float32(0.25) * REVIT_PI * stir_dia * stir_dia * Float32(1e-6))
            total_kg = (long_m3 + stir_m3) * Float32(7850.0)

            var a_block = (as_bot_prov * fy) / max(Float32(1.0), Float32(0.85) * fc * b_mm)
            cap_val = Float32(0.90) * as_bot_prov * fy * max(Float32(10.0), d_mm - Float32(0.5) * a_block) * Float32(1e-6)
            util_ratio = mu_knm / max(Float32(1.0), cap_val)
            var rho_bot = as_bot_prov / max(Float32(1.0), b_mm * d_mm)
            aci_pass = Float32(1.0) if (util_ratio <= Float32(1.0) and rho_bot <= Float32(0.025)) else Float32(0.0)

        elif elem_cls == REVIT_CLS_FOOTING or elem_cls == REVIT_CLS_SLAB or elem_cls == REVIT_CLS_WALL:
            # --- ACI 318 Two-Way Orthogonal Mat (Footing / Slab / Shear Wall) ---
            var is_wall = elem_cls == REVIT_CLS_WALL
            cover_mm = Float32(75.0) if elem_cls == REVIT_CLS_FOOTING else Float32(30.0)
            var len_a = max(ex, ez) if is_wall else ex
            var len_b = ey if is_wall else ez
            var thk_m = min(ex, ez) if is_wall else ey
            var thk_mm = thk_m * Float32(1000.0)
            var faces = Float32(2.0) if (is_wall or thk_m >= Float32(0.35)) else Float32(1.0)

            # ACI 318 §7.6.1.1 / §11.6.1 minimum shrinkage & temperature ratio 0.0018 (0.0025 wall)
            var rho_min = Float32(0.0025) if is_wall else Float32(0.0018)
            var load_boost = (pu_kn / max(Float32(1.0), len_a * len_b * Float32(450.0))) * Float32(0.0015)
            var rho_req = _clamp_f32(rho_min + load_boost, rho_min, Float32(0.022))

            long_dia = Float32(16.0) if elem_cls == REVIT_CLS_FOOTING else Float32(12.0)
            if thk_m >= Float32(0.50):
                long_dia = Float32(20.0)
            var a1_mm2 = Float32(0.25) * REVIT_PI * long_dia * long_dia
            var req_per_m = rho_req * thk_mm * Float32(1000.0) / faces
            var sp_raw = (a1_mm2 * Float32(1000.0)) / max(Float32(50.0), req_per_m)
            stir_spacing = _clamp_f32(ceil(sp_raw / Float32(25.0)) * Float32(25.0) - Float32(25.0), Float32(100.0), Float32(250.0))
            stir_dia = long_dia

            long_count = Int(faces) * (Int(ceil((len_b * Float32(1000.0)) / stir_spacing)) + 1)
            stir_count = Int(faces) * (Int(ceil((len_a * Float32(1000.0)) / stir_spacing)) + 1)

            var total_bar_len_m = Float32(long_count) * (len_a + Float32(0.20)) + Float32(stir_count) * (len_b + Float32(0.20))
            total_kg = total_bar_len_m * (a1_mm2 * Float32(1e-6)) * Float32(7850.0)
            ast_prov_mm2 = Float32(long_count) * a1_mm2
            steel_ratio_pct = (ast_prov_mm2 / max(Float32(1.0), len_b * Float32(1000.0) * thk_mm)) * Float32(100.0)

            cap_val = Float32(0.65) * Float32(0.85) * fc * (len_a * len_b * Float32(1e3)) * Float32(0.25)
            util_ratio = pu_kn / max(Float32(1.0), cap_val)
            aci_pass = Float32(1.0) if (steel_ratio_pct >= rho_min * Float32(100.0) * Float32(0.95) and util_ratio <= Float32(1.0)) else Float32(0.0)

        else:
            # --- ACI 318-19 §22.4.2.2 Tied Concrete Column Cage (default / CLS_COLUMN) ---
            cover_mm = Float32(40.0)
            var b_m = ex
            var h_m = ez
            var col_len_m = ey
            var b_mm = b_m * Float32(1000.0)
            var h_mm = h_m * Float32(1000.0)
            var ag_mm2 = b_mm * h_mm

            # phi * Pn = 0.65 * 0.80 * [0.85*fc*(Ag - Ast) + fy*Ast]
            var denom = max(Float32(1.0), fy - Float32(0.85) * fc)
            var ast_load = ((pu_kn * Float32(1000.0)) / Float32(0.52) - Float32(0.85) * fc * ag_mm2) / denom
            var ast_min = Float32(0.01) * ag_mm2  # ACI 318 §10.6.1.1 (1.0% min)
            var ast_req = max(ast_min, ast_load)

            var bar_counts: Array[Int32, 6] = [Int32(4), Int32(6), Int32(8), Int32(12), Int32(16), Int32(20)]
            var found_c = False
            for bi in range(2, 7):  # Prefer practical 16..25 mm bars before 28..32 mm
                var d_try = bar_dias[bi]
                var a1 = Float32(0.25) * REVIT_PI * d_try * d_try
                var max_ci = 4 if bi <= 4 else 6  # Up to 12 bars for D16-D25, up to 20 for D28-D32
                for ci in range(max_ci):
                    var cnt = Int(bar_counts[ci])
                    var area_tot = Float32(cnt) * a1
                    if area_tot >= ast_req and area_tot <= Float32(0.08) * ag_mm2:
                        long_count = cnt
                        long_dia = d_try
                        ast_prov_mm2 = area_tot
                        found_c = True
                        break
                if found_c:
                    break
            if not found_c:
                long_count = 16
                long_dia = Float32(32.0)
                ast_prov_mm2 = Float32(16.0) * Float32(0.25) * REVIT_PI * Float32(32.0 * 32.0)

            steel_ratio_pct = (ast_prov_mm2 / max(Float32(1.0), ag_mm2)) * Float32(100.0)

            # ACI 318 §25.7.2.2 lateral ties
            stir_dia = Float32(10.0) if long_dia <= Float32(28.0) else Float32(12.0)
            var s_raw = min(Float32(16.0) * long_dia, min(Float32(48.0) * stir_dia, min(b_mm, h_mm)))
            var s_snap = Float32(Int(s_raw / Float32(25.0)) * 25)
            stir_spacing = _clamp_f32(s_snap, Float32(100.0), Float32(300.0))
            stir_count = Int(ceil((col_len_m * Float32(1000.0)) / stir_spacing)) + 1

            # Tie perimeter including 135-deg seismic hooks (240 mm hook allowance)
            var tie_perim_m = Float32(2.0) * (max(Float32(0.08), b_m - Float32(0.08)) + max(Float32(0.08), h_m - Float32(0.08))) + Float32(0.24)
            var long_m3 = Float32(long_count) * (col_len_m + Float32(0.45)) * (ast_prov_mm2 / Float32(long_count) * Float32(1e-6))
            var stir_m3 = Float32(stir_count) * tie_perim_m * (Float32(0.25) * REVIT_PI * stir_dia * stir_dia * Float32(1e-6))
            total_kg = (long_m3 + stir_m3) * Float32(7850.0)

            cap_val = Float32(0.52) * (Float32(0.85) * fc * (ag_mm2 - ast_prov_mm2) + fy * ast_prov_mm2) * Float32(1e-3)
            util_ratio = pu_kn / max(Float32(1.0), cap_val)
            aci_pass = Float32(1.0) if (
                steel_ratio_pct >= Float32(1.0)
                and steel_ratio_pct <= Float32(8.0)
                and cap_val >= pu_kn * Float32(0.99)
            ) else Float32(0.0)

        var rebar_cost_usd = total_kg * Float32(1.85)  # Fabricated & tied rebar ($/kg)
        var rebar_co2_kg = total_kg * Float32(1.40)    # ICE v3 / EPD recycled rebar (kgCO2e/kg)
        var kg_per_m3 = total_kg / max(Float32(0.001), vol_m3)

        self.rebar_out[0] = Float32(long_count)
        self.rebar_out[1] = long_dia
        self.rebar_out[2] = stir_dia
        self.rebar_out[3] = stir_spacing
        self.rebar_out[4] = Float32(stir_count)
        self.rebar_out[5] = steel_ratio_pct
        self.rebar_out[6] = total_kg
        self.rebar_out[7] = rebar_cost_usd
        self.rebar_out[8] = rebar_co2_kg
        self.rebar_out[9] = aci_pass
        self.rebar_out[10] = cap_val
        self.rebar_out[11] = util_ratio
        self.rebar_out[12] = ast_prov_mm2
        self.rebar_out[13] = kg_per_m3
        self.rebar_out[14] = cover_mm
        self.rebar_out[15] = vol_m3
        return total_kg
