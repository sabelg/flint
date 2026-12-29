"""Flint ImmersiveMap — Pure-Mojo 1.3 Freestanding WASM32 SIMD128 3D Globe-to-City Vector Map Engine.

Renders both:
  - Orbital 3D Earth Globe (`zoom <= 3.5`) smoothly unrolling (`zoom = 3.5..7.0`) into a flat tangent map
  - Full 3D Vector City (`zoom >= 7.0`) with Terrarium relief mountains, harbor bay, MVT roads,
    3D buildings with 4 roof types (Flat, Gabled, Hipped, Pyramidal), biome trees, and live PMTiles v3 Hilbert IDs.
"""

from std.math import abs, cos, max, min, sin, sqrt
from std.sys import size_of

comptime IM_PI: Float32 = 3.141592653589793
comptime IM_TAU: Float32 = 6.283185307179586

comptime MAX_VERTS: Int = 64000
comptime MAX_EDGE_VERTS: Int = 32000


struct ImmersiveMapWasmState:
    var vert_count: Int32
    var edge_vert_count: Int32
    var unroll_t: Float32
    var building_count: Int32
    var tree_count: Int32
    var max_elev_m: Float32
    var tile_z: Int32
    var tile_x: Int32
    var tile_y: Int32
    var hilbert_lo: UInt32
    var hilbert_hi: UInt32
    var bbox_min: Array[Float32, 3]
    var bbox_max: Array[Float32, 3]

    # Output PBR triangle buffer: 12 floats/vert (pos3, nrm3, col3, met, rough, pid)
    var verts: Array[Float32, MAX_VERTS * 12]
    # Output graticule/tile-grid/roof-edge overlay buffer: 7 floats/vert (pos3, rgba4)
    var edges: Array[Float32, MAX_EDGE_VERTS * 7]


@always_inline
def _st(ptr: Int) -> Pointer[ImmersiveMapWasmState, MutAnyOrigin]:
    return Pointer[ImmersiveMapWasmState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _push_tri(
    mut s: ImmersiveMapWasmState,
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    cx: Float32, cy: Float32, cz: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Float32,
):
    var vc = Int(s.vert_count)
    if vc + 3 > MAX_VERTS:
        return
    var e1x = bx - ax; var e1y = by - ay; var e1z = bz - az
    var e2x = cx - ax; var e2y = cy - ay; var e2z = cz - az
    var nx = e1y * e2z - e1z * e2y
    var ny = e1z * e2x - e1x * e2z
    var nz = e1x * e2y - e1y * e2x
    var nl = sqrt(nx * nx + ny * ny + nz * nz)
    if nl > Float32(1.0e-7):
        var inv = Float32(1.0) / nl
        nx *= inv; ny *= inv; nz *= inv
    else:
        nx = Float32(0.0); ny = Float32(1.0); nz = Float32(0.0)

    var b0 = vc * 12
    s.verts[b0 + 0] = ax; s.verts[b0 + 1] = ay; s.verts[b0 + 2] = az
    s.verts[b0 + 3] = nx; s.verts[b0 + 4] = ny; s.verts[b0 + 5] = nz
    s.verts[b0 + 6] = r;  s.verts[b0 + 7] = g;  s.verts[b0 + 8] = b
    s.verts[b0 + 9] = met; s.verts[b0 + 10] = rough; s.verts[b0 + 11] = pid

    var b1 = (vc + 1) * 12
    s.verts[b1 + 0] = bx; s.verts[b1 + 1] = by; s.verts[b1 + 2] = bz
    s.verts[b1 + 3] = nx; s.verts[b1 + 4] = ny; s.verts[b1 + 5] = nz
    s.verts[b1 + 6] = r;  s.verts[b1 + 7] = g;  s.verts[b1 + 8] = b
    s.verts[b1 + 9] = met; s.verts[b1 + 10] = rough; s.verts[b1 + 11] = pid

    var b2 = (vc + 2) * 12
    s.verts[b2 + 0] = cx; s.verts[b2 + 1] = cy; s.verts[b2 + 2] = cz
    s.verts[b2 + 3] = nx; s.verts[b2 + 4] = ny; s.verts[b2 + 5] = nz
    s.verts[b2 + 6] = r;  s.verts[b2 + 7] = g;  s.verts[b2 + 8] = b
    s.verts[b2 + 9] = met; s.verts[b2 + 10] = rough; s.verts[b2 + 11] = pid
    s.vert_count = Int32(vc + 3)


@always_inline
def _push_quad(
    mut s: ImmersiveMapWasmState,
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    cx: Float32, cy: Float32, cz: Float32,
    dx: Float32, dy: Float32, dz: Float32,
    r: Float32, g: Float32, b: Float32,
    met: Float32, rough: Float32, pid: Float32,
):
    _push_tri(s, ax, ay, az, bx, by, bz, cx, cy, cz, r, g, b, met, rough, pid)
    _push_tri(s, ax, ay, az, cx, cy, cz, dx, dy, dz, r, g, b, met, rough, pid)


@always_inline
def _push_edge(
    mut s: ImmersiveMapWasmState,
    ax: Float32, ay: Float32, az: Float32,
    bx: Float32, by: Float32, bz: Float32,
    r: Float32, g: Float32, b: Float32, a: Float32,
):
    var ec = Int(s.edge_vert_count)
    if ec + 2 > MAX_EDGE_VERTS:
        return
    var b0 = ec * 7
    s.edges[b0 + 0] = ax; s.edges[b0 + 1] = ay; s.edges[b0 + 2] = az
    s.edges[b0 + 3] = r;  s.edges[b0 + 4] = g;  s.edges[b0 + 5] = b; s.edges[b0 + 6] = a
    var b1 = (ec + 1) * 7
    s.edges[b1 + 0] = bx; s.edges[b1 + 1] = by; s.edges[b1 + 2] = bz
    s.edges[b1 + 3] = r;  s.edges[b1 + 4] = g;  s.edges[b1 + 5] = b; s.edges[b1 + 6] = a
    s.edge_vert_count = Int32(ec + 2)


# ============================================================================
# PMTiles v3 Exact Hilbert Curve in Pure-Mojo WASM
# ============================================================================


def _hilbert_zxy_to_u64(z: Int, x: Int, y: Int) -> UInt64:
    if z <= 0:
        return UInt64(0)
    var acc: UInt64 = 0
    var tz: UInt64 = 1
    for _ in range(z):
        acc += tz * tz
        tz <<= 1
    var n = UInt64(1) << UInt64(z)
    var tx = UInt64(x); var ty = UInt64(y)
    var d: UInt64 = 0
    var s = n >> 1
    while s > 0:
        var rx: UInt64 = 1 if (tx & s) != 0 else 0
        var ry: UInt64 = 1 if (ty & s) != 0 else 0
        d += s * s * ((UInt64(3) * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                tx = (n - 1) - tx
                ty = (n - 1) - ty
            var t = tx; tx = ty; ty = t
        s >>= 1
    return acc + d


# ============================================================================
# Globe-to-Flat Unroll Mesh (`zoom < 8.5`)
# ============================================================================


@always_inline
def _continent_elev(lat: Float32, lon: Float32) -> Float32:
    """Procedural multi-continent biome & mountain elevation field."""
    var c1 = sin(lon * Float32(1.4) + Float32(0.5)) * cos(lat * Float32(1.8) - Float32(0.3))
    var c2 = Float32(0.55) * cos(lon * Float32(2.7) - Float32(1.1)) * cos(lat * Float32(2.2) + Float32(0.4))
    var c3 = Float32(0.32) * sin(lon * Float32(5.1) + lat * Float32(4.2))
    var mtn = Float32(0.24) * abs(sin(lon * Float32(8.0) - lat * Float32(6.0)))
    var raw = c1 + c2 + c3
    if raw > Float32(0.08):
        return (raw - Float32(0.08)) * Float32(0.85) + mtn * (raw - Float32(0.08))
    return Float32(0.0)


@always_inline
def _unroll_pt(lat: Float32, lon: Float32, elev: Float32, unroll_t: Float32) -> Tuple[Float32, Float32, Float32]:
    # Sphere radius = 0.16 m; flat map spans [-0.34, +0.34] x [-0.18, +0.18]
    var r = Float32(0.16) + elev * Float32(0.018)
    var cl = cos(lat)
    var sx = r * cl * sin(lon)
    var sy = r * sin(lat)
    var sz = r * cl * cos(lon)

    var fx = (lon / IM_PI) * Float32(0.34)
    var fy = elev * Float32(0.022)
    var fz = -(lat / (IM_PI * Float32(0.5))) * Float32(0.19)

    var w = unroll_t
    return (
        sx * (Float32(1.0) - w) + fx * w,
        sy * (Float32(1.0) - w) + fy * w,
        sz * (Float32(1.0) - w) + fz * w,
    )


def _build_globe_unroll(mut s: ImmersiveMapWasmState, unroll_t: Float32, theme: Int32, relief_exag: Float32):
    var n_lon = 48
    var n_lat = 24
    var max_h = Float32(0.0)

    for j in range(n_lat):
        var lat0 = -Float32(1.42) + Float32(j) * (Float32(2.84) / Float32(n_lat))
        var lat1 = -Float32(1.42) + Float32(j + 1) * (Float32(2.84) / Float32(n_lat))
        for i in range(n_lon):
            var lon0 = -IM_PI + Float32(i) * (IM_TAU / Float32(n_lon))
            var lon1 = -IM_PI + Float32(i + 1) * (IM_TAU / Float32(n_lon))
            var e00 = _continent_elev(lat0, lon0) * relief_exag
            var e10 = _continent_elev(lat0, lon1) * relief_exag
            var e11 = _continent_elev(lat1, lon1) * relief_exag
            var e01 = _continent_elev(lat1, lon0) * relief_exag
            var em = Float32(0.25) * (e00 + e10 + e11 + e01)
            if em > max_h: max_h = em

            var p00 = _unroll_pt(lat0, lon0, e00, unroll_t)
            var p10 = _unroll_pt(lat0, lon1, e10, unroll_t)
            var p11 = _unroll_pt(lat1, lon1, e11, unroll_t)
            var p01 = _unroll_pt(lat1, lon0, e01, unroll_t)

            var cr: Float32; var cg: Float32; var cb: Float32
            var met = Float32(0.08); var rough = Float32(0.55)
            if theme == 3:
                # Terrarium Relief Heatmap
                if em <= Float32(0.005):
                    cr = Float32(0.06); cg = Float32(0.14); cb = Float32(0.32); met = Float32(0.25); rough = Float32(0.25)
                else:
                    var t = min(Float32(1.0), em * Float32(1.6))
                    cr = Float32(0.15) + t * Float32(0.83)
                    cg = Float32(0.68) - abs(t - Float32(0.5)) * Float32(0.6)
                    cb = Float32(0.25) * (Float32(1.0) - t)
            elif theme == 2:
                # Dark Blueprint Vector
                if em <= Float32(0.005):
                    cr = Float32(0.05); cg = Float32(0.09); cb = Float32(0.16); rough = Float32(0.35)
                else:
                    cr = Float32(0.14) + em * Float32(0.18); cg = Float32(0.26) + em * Float32(0.28); cb = Float32(0.40) + em * Float32(0.35)
            else:
                # Daylight Alpine / Twilight Ocean + Biomes
                var dark = Float32(0.58) if theme == 1 else Float32(1.0)
                if em <= Float32(0.005):
                    cr = Float32(0.08) * dark; cg = Float32(0.28) * dark; cb = Float32(0.54) * dark
                    met = Float32(0.20); rough = Float32(0.20)
                elif abs(lat0) > Float32(1.12) or em > Float32(0.65):
                    cr = Float32(0.88) * dark; cg = Float32(0.92) * dark; cb = Float32(0.96) * dark
                elif em > Float32(0.35):
                    cr = Float32(0.46) * dark; cg = Float32(0.44) * dark; cb = Float32(0.38) * dark
                else:
                    cr = Float32(0.22) * dark; cg = Float32(0.54) * dark; cb = Float32(0.26) * dark

            _push_quad(s, p00[0], p00[1], p00[2], p10[0], p10[1], p10[2], p11[0], p11[1], p11[2], p01[0], p01[1], p01[2], cr, cg, cb, met, rough, Float32(1.0))

    # Crisp PMTiles / Lat-Lon Graticule lines
    for j in range(1, 6):
        var lat = -Float32(1.2) + Float32(j) * Float32(0.4)
        for i in range(n_lon):
            var lon0 = -IM_PI + Float32(i) * (IM_TAU / Float32(n_lon))
            var lon1 = -IM_PI + Float32(i + 1) * (IM_TAU / Float32(n_lon))
            var a = _unroll_pt(lat, lon0, Float32(0.04), unroll_t)
            var b = _unroll_pt(lat, lon1, Float32(0.04), unroll_t)
            _push_edge(s, a[0], a[1], a[2], b[0], b[1], b[2], Float32(0.25), Float32(0.76), Float32(0.98), Float32(0.35))
    for i in range(0, 12):
        var lon = -IM_PI + Float32(i) * (IM_TAU / Float32(12))
        for j in range(n_lat):
            var lat0 = -Float32(1.42) + Float32(j) * (Float32(2.84) / Float32(n_lat))
            var lat1 = -Float32(1.42) + Float32(j + 1) * (Float32(2.84) / Float32(n_lat))
            var a = _unroll_pt(lat0, lon, Float32(0.04), unroll_t)
            var b = _unroll_pt(lat1, lon, Float32(0.04), unroll_t)
            _push_edge(s, a[0], a[1], a[2], b[0], b[1], b[2], Float32(0.25), Float32(0.76), Float32(0.98), Float32(0.35))

    s.max_elev_m = max_h * Float32(4200.0)
    s.building_count = 0
    s.tree_count = 0


# ============================================================================
# 3D Vector City Tile (`zoom >= 8.5`): Relief + Roads + 4 Roof Styles + Trees
# ============================================================================


@always_inline
def _city_terrain_y(x: Float32, z: Float32, exag: Float32) -> Float32:
    # Waterfront bay on z > +0.095, flat city bench in [-0.08, +0.095], Alpine/Fuji ridge behind z < -0.08
    if z >= Float32(0.092):
        return Float32(-0.004)
    if z >= Float32(-0.075):
        return Float32(0.0)
    var d = (-z - Float32(0.075)) / Float32(0.165)
    var ridge = d * d * Float32(0.075) * (Float32(0.65) + Float32(0.35) * cos(x * Float32(14.0) - Float32(0.6)))
    var peak_dx = x + Float32(0.04); var peak_dz = z + Float32(0.185)
    var peak = Float32(0.068) * max(Float32(0.0), Float32(1.0) - (peak_dx * peak_dx + peak_dz * peak_dz) * Float32(95.0))
    return (ridge + peak) * exag


def _emit_building(
    mut s: ImmersiveMapWasmState,
    cx: Float32, cz: Float32,
    w: Float32, d: Float32, h: Float32,
    roof_style: Int32,
    cr: Float32, cg: Float32, cb: Float32,
    rcr: Float32, rcg: Float32, rcb: Float32,
    met: Float32,
):
    var x0 = cx - w * Float32(0.5); var x1 = cx + w * Float32(0.5)
    var z0 = cz - d * Float32(0.5); var z1 = cz + d * Float32(0.5)
    var y0 = Float32(0.0); var y1 = h

    # 4 vertical facade walls
    _push_quad(s, x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, cr, cg, cb, met, Float32(0.36), Float32(10.0))
    _push_quad(s, x1, y0, z1, x0, y0, z1, x0, y1, z1, x1, y1, z1, cr * Float32(0.95), cg * Float32(0.95), cb * Float32(0.95), met, Float32(0.36), Float32(10.0))
    _push_quad(s, x0, y0, z1, x0, y0, z0, x0, y1, z0, x0, y1, z1, cr * Float32(0.88), cg * Float32(0.88), cb * Float32(0.88), met, Float32(0.36), Float32(10.0))
    _push_quad(s, x1, y0, z0, x1, y0, z1, x1, y1, z1, x1, y1, z0, cr * Float32(0.92), cg * Float32(0.92), cb * Float32(0.92), met, Float32(0.36), Float32(10.0))

    # Crisp architectural silhouette edges
    var er = Float32(0.08); var eg = Float32(0.14); var eb = Float32(0.22); var ea = Float32(0.55)
    _push_edge(s, x0, y1, z0, x1, y1, z0, er, eg, eb, ea)
    _push_edge(s, x1, y1, z0, x1, y1, z1, er, eg, eb, ea)
    _push_edge(s, x1, y1, z1, x0, y1, z1, er, eg, eb, ea)
    _push_edge(s, x0, y1, z1, x0, y1, z0, er, eg, eb, ea)

    var rh = min(w, d) * Float32(0.45)
    if roof_style == 0:  # FLAT
        _push_quad(s, x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1, rcr, rcg, rcb, Float32(0.15), Float32(0.55), Float32(11.0))
    elif roof_style == 1:  # GABLED
        var y2 = y1 + rh
        _push_quad(s, x0, y1, z0, x1, y1, z0, x1, y2, cz, x0, y2, cz, rcr, rcg, rcb, Float32(0.15), Float32(0.45), Float32(11.0))
        _push_quad(s, x1, y1, z1, x0, y1, z1, x0, y2, cz, x1, y2, cz, rcr * Float32(0.92), rcg * Float32(0.92), rcb * Float32(0.92), Float32(0.15), Float32(0.45), Float32(11.0))
        _push_tri(s, x0, y1, z1, x0, y1, z0, x0, y2, cz, cr, cg, cb, met, Float32(0.38), Float32(10.0))
        _push_tri(s, x1, y1, z0, x1, y1, z1, x1, y2, cz, cr, cg, cb, met, Float32(0.38), Float32(10.0))
    elif roof_style == 2:  # HIPPED
        var y2 = y1 + rh
        var rx0 = cx - w * Float32(0.24); var rx1 = cx + w * Float32(0.24)
        _push_quad(s, x0, y1, z0, x1, y1, z0, rx1, y2, cz, rx0, y2, cz, rcr, rcg, rcb, Float32(0.15), Float32(0.45), Float32(11.0))
        _push_quad(s, x1, y1, z1, x0, y1, z1, rx0, y2, cz, rx1, y2, cz, rcr * Float32(0.92), rcg * Float32(0.92), rcb * Float32(0.92), Float32(0.15), Float32(0.45), Float32(11.0))
        _push_tri(s, x0, y1, z1, x0, y1, z0, rx0, y2, cz, rcr * Float32(0.88), rcg * Float32(0.88), rcb * Float32(0.88), Float32(0.15), Float32(0.45), Float32(11.0))
        _push_tri(s, x1, y1, z0, x1, y1, z1, rx1, y2, cz, rcr * Float32(0.96), rcg * Float32(0.96), rcb * Float32(0.96), Float32(0.15), Float32(0.45), Float32(11.0))
    else:  # PYRAMIDAL SPIRE
        var y2 = y1 + rh * Float32(1.45)
        _push_tri(s, x0, y1, z0, x1, y1, z0, cx, y2, cz, rcr, rcg, rcb, Float32(0.60), Float32(0.22), Float32(11.0))
        _push_tri(s, x1, y1, z0, x1, y1, z1, cx, y2, cz, rcr * Float32(0.92), rcg * Float32(0.92), rcb * Float32(0.92), Float32(0.60), Float32(0.22), Float32(11.0))
        _push_tri(s, x1, y1, z1, x0, y1, z1, cx, y2, cz, rcr * Float32(0.86), rcg * Float32(0.86), rcb * Float32(0.86), Float32(0.60), Float32(0.22), Float32(11.0))
        _push_tri(s, x0, y1, z1, x0, y1, z0, cx, y2, cz, rcr * Float32(0.95), rcg * Float32(0.95), rcb * Float32(0.95), Float32(0.60), Float32(0.22), Float32(11.0))


def _emit_tree(mut s: ImmersiveMapWasmState, cx: Float32, y_base: Float32, cz: Float32, conifer: Bool, scale: Float32, dark: Float32):
    var tr = Float32(0.0022) * scale
    var th = Float32(0.008) * scale
    # Trunk (4-sided)
    _push_quad(s, cx - tr, y_base, cz - tr, cx + tr, y_base, cz - tr, cx + tr, y_base + th, cz - tr, cx - tr, y_base + th, cz - tr, Float32(0.36) * dark, Float32(0.24) * dark, Float32(0.14) * dark, Float32(0.0), Float32(0.85), Float32(20.0))
    _push_quad(s, cx + tr, y_base, cz + tr, cx - tr, y_base, cz + tr, cx - tr, y_base + th, cz + tr, cx + tr, y_base + th, cz + tr, Float32(0.36) * dark, Float32(0.24) * dark, Float32(0.14) * dark, Float32(0.0), Float32(0.85), Float32(20.0))
    # Canopy (conifer cone or broadleaf octahedron)
    var r = (Float32(0.0075) if conifer else Float32(0.009)) * scale
    var y_bot = y_base + th * Float32(0.65)
    var y_top = y_bot + (Float32(0.022) if conifer else Float32(0.015)) * scale
    var gr = (Float32(0.14) if conifer else Float32(0.24)) * dark
    var gg = (Float32(0.42) if conifer else Float32(0.58)) * dark
    var gb = (Float32(0.22) if conifer else Float32(0.24)) * dark
    for k in range(6):
        var a0 = Float32(k) * (IM_TAU / Float32(6))
        var a1 = Float32(k + 1) * (IM_TAU / Float32(6))
        _push_tri(s, cx + r * cos(a0), y_bot, cz + r * sin(a0), cx + r * cos(a1), y_bot, cz + r * sin(a1), cx, y_top, cz, gr, gg, gb, Float32(0.02), Float32(0.75), Float32(21.0))


def _build_city_tile(mut s: ImmersiveMapWasmState, theme: Int32, relief_exag: Float32, show_trees: Bool, show_roads: Bool):
    var dark = Float32(0.62) if theme == 1 else Float32(1.0)
    var nx = 34; var nz = 34
    var span = Float32(0.48)
    var half = span * Float32(0.5)
    var step = span / Float32(nx)
    var max_y = Float32(0.0)

    # 1. Terrarium Ground Relief + Waterfront Harbor Basin
    for j in range(nz):
        var z0 = -half + Float32(j) * step; var z1 = z0 + step
        for i in range(nx):
            var x0 = -half + Float32(i) * step; var x1 = x0 + step
            var y00 = _city_terrain_y(x0, z0, relief_exag)
            var y10 = _city_terrain_y(x1, z0, relief_exag)
            var y11 = _city_terrain_y(x1, z1, relief_exag)
            var y01 = _city_terrain_y(x0, z1, relief_exag)
            var ym = Float32(0.25) * (y00 + y10 + y11 + y01)
            if ym > max_y: max_y = ym

            var cr: Float32; var cg: Float32; var cb: Float32
            var met = Float32(0.06); var rough = Float32(0.68)
            if theme == 3:
                if ym < Float32(-0.001):
                    cr = Float32(0.05); cg = Float32(0.14); cb = Float32(0.36); met = Float32(0.22); rough = Float32(0.20)
                else:
                    var t = min(Float32(1.0), ym / Float32(0.095))
                    cr = Float32(0.14) + t * Float32(0.84)
                    cg = Float32(0.74) - abs(t - Float32(0.45)) * Float32(0.65)
                    cb = Float32(0.32) * (Float32(1.0) - t)
            elif theme == 2:
                if ym < Float32(-0.001):
                    cr = Float32(0.04); cg = Float32(0.08); cb = Float32(0.16)
                else:
                    cr = Float32(0.09) + ym * Float32(1.2); cg = Float32(0.14) + ym * Float32(1.8); cb = Float32(0.24) + ym * Float32(2.4)
            else:
                if ym < Float32(-0.001):
                    cr = Float32(0.08) * dark; cg = Float32(0.32) * dark; cb = Float32(0.56) * dark; met = Float32(0.24); rough = Float32(0.18)
                elif ym > Float32(0.065):
                    cr = Float32(0.90) * dark; cg = Float32(0.93) * dark; cb = Float32(0.97) * dark
                elif ym > Float32(0.015):
                    cr = Float32(0.26) * dark; cg = Float32(0.48) * dark; cb = Float32(0.28) * dark
                else:
                    # Waterfront park vs urban ground slab
                    var is_park = (x0 > Float32(-0.18) and x0 < Float32(-0.06) and z0 > Float32(0.01) and z0 < Float32(0.085))
                    if is_park:
                        cr = Float32(0.24) * dark; cg = Float32(0.56) * dark; cb = Float32(0.28) * dark
                    else:
                        cr = Float32(0.30) * dark; cg = Float32(0.33) * dark; cb = Float32(0.37) * dark
            _push_quad(s, x0, y00, z0, x0, y01, z1, x1, y11, z1, x1, y10, z0, cr, cg, cb, met, rough, Float32(2.0))

    # 2. MVT Vector Road Network + Harbor Bridge
    if show_roads:
        var r_y = Float32(0.0012)
        var rr = Float32(0.96) if theme == 1 else (Float32(0.22) if theme == 2 else Float32(0.20))
        var rg = Float32(0.68) if theme == 1 else (Float32(0.74) if theme == 2 else Float32(0.22))
        var rb = Float32(0.24) if theme == 1 else (Float32(0.97) if theme == 2 else Float32(0.26))
        # Coastal Bayfront Boulevard (E-W)
        _push_quad(s, -half, r_y, Float32(0.074), -half, r_y, Float32(0.088), half, r_y, Float32(0.088), half, r_y, Float32(0.074), rr, rg, rb, Float32(0.1), Float32(0.5), Float32(3.0))
        # Midtown Avenue (E-W)
        _push_quad(s, -half, r_y, Float32(-0.020), -half, r_y, Float32(-0.008), half, r_y, Float32(-0.008), half, r_y, Float32(-0.020), rr, rg, rb, Float32(0.1), Float32(0.5), Float32(3.0))
        # Central Meridian Ave + Bay Bridge (N-S)
        _push_quad(s, Float32(-0.008), r_y, Float32(-0.075), Float32(-0.008), r_y, half, Float32(0.008), r_y, half, Float32(0.008), r_y, Float32(-0.075), rr, rg, rb, Float32(0.1), Float32(0.5), Float32(3.0))
        # East Harbor St (N-S)
        _push_quad(s, Float32(0.112), r_y, Float32(-0.075), Float32(0.112), r_y, Float32(0.088), Float32(0.124), r_y, Float32(0.088), Float32(0.124), r_y, Float32(-0.075), rr, rg, rb, Float32(0.1), Float32(0.5), Float32(3.0))

    # 3. 3D Extruded MVT Buildings (Flat, Gabled, Hipped & Pyramidal roofs!)
    # (cx, cz, w, d, h, roof_style)
    var bx: Array[Float32, 16] = [-0.14, -0.09, -0.04, 0.05, 0.085, 0.055, 0.16, 0.18, -0.17, -0.12, -0.055, 0.045, 0.09, 0.155, 0.195, -0.025]
    var bz: Array[Float32, 16] = [-0.045, -0.048, -0.045, -0.045, -0.046, 0.030, -0.045, 0.032, 0.035, 0.040, 0.036, 0.052, 0.042, 0.055, -0.042, 0.048]
    var bw: Array[Float32, 16] = [0.032, 0.028, 0.034, 0.036, 0.026, 0.032, 0.034, 0.038, 0.028, 0.022, 0.028, 0.030, 0.026, 0.030, 0.024, 0.024]
    var bd: Array[Float32, 16] = [0.028, 0.026, 0.028, 0.032, 0.026, 0.028, 0.032, 0.030, 0.026, 0.024, 0.026, 0.026, 0.026, 0.024, 0.028, 0.024]
    var bh: Array[Float32, 16] = [0.042, 0.028, 0.068, 0.086, 0.054, 0.046, 0.038, 0.032, 0.024, 0.018, 0.058, 0.072, 0.034, 0.026, 0.048, 0.022]
    var br: Array[Int32, 16]   = [1,     2,     3,     3,     0,     0,     1,     2,     1,     2,     0,     3,     1,     2,     0,     1]

    for i in range(16):
        var cr: Float32; var cg: Float32; var cb: Float32
        var rcr: Float32; var rcg: Float32; var rcb: Float32
        var met = Float32(0.35)
        if theme == 2:
            cr = Float32(0.16); cg = Float32(0.28); cb = Float32(0.46)
            rcr = Float32(0.24); rcg = Float32(0.68); rcb = Float32(0.94); met = Float32(0.55)
        elif theme == 1:
            cr = Float32(0.22) + Float32(i % 3) * Float32(0.08); cg = Float32(0.26) + Float32(i % 2) * Float32(0.08); cb = Float32(0.38)
            rcr = Float32(0.95) if br[i] == 3 else Float32(0.45); rcg = Float32(0.62) if br[i] == 3 else Float32(0.36); rcb = Float32(0.28)
            met = Float32(0.65)
        else:
            cr = Float32(0.76) + Float32(i % 3) * Float32(0.05); cg = Float32(0.78) + Float32(i % 2) * Float32(0.05); cb = Float32(0.84)
            rcr = Float32(0.72) if br[i] == 1 else (Float32(0.58) if br[i] == 2 else (Float32(0.34) if br[i] == 3 else Float32(0.52)))
            rcg = Float32(0.36) if br[i] == 1 else (Float32(0.40) if br[i] == 2 else (Float32(0.66) if br[i] == 3 else Float32(0.56)))
            rcb = Float32(0.28) if br[i] == 1 else (Float32(0.36) if br[i] == 2 else (Float32(0.84) if br[i] == 3 else Float32(0.62)))
        _emit_building(s, bx[i], bz[i], bw[i], bd[i], bh[i], br[i], cr, cg, cb, rcr, rcg, rcb, met)

    # 4. Biome Trees (Waterfront Park Broadleaf + Alpine Foothill Conifers)
    var trees = 0
    if show_trees:
        var tx: Array[Float32, 12] = [-0.15, -0.11, -0.08, -0.13, -0.095, -0.16, -0.10, -0.02, 0.06, 0.14, -0.19, 0.19]
        var tz: Array[Float32, 12] = [0.058, 0.064, 0.055, 0.018, 0.020, -0.105, -0.125, -0.118, -0.132, -0.112, -0.135, -0.120]
        for i in range(12):
            var ty = _city_terrain_y(tx[i], tz[i], relief_exag)
            _emit_tree(s, tx[i], ty, tz[i], i >= 5, Float32(1.0) + Float32(i % 3) * Float32(0.18), dark)
            trees += 1

    # 5. Tile boundary wireframe (shows PMTiles z14 quad edge)
    _push_edge(s, -half, Float32(0.002), -half,  half, Float32(0.002), -half, Float32(0.22), Float32(0.76), Float32(0.98), Float32(0.7))
    _push_edge(s,  half, Float32(0.002), -half,  half, Float32(0.002),  half, Float32(0.22), Float32(0.76), Float32(0.98), Float32(0.7))
    _push_edge(s,  half, Float32(0.002),  half, -half, Float32(0.002),  half, Float32(0.22), Float32(0.76), Float32(0.98), Float32(0.7))
    _push_edge(s, -half, Float32(0.002),  half, -half, Float32(0.002), -half, Float32(0.22), Float32(0.76), Float32(0.98), Float32(0.7))

    s.max_elev_m = max_y * Float32(12500.0)
    s.building_count = 16
    s.tree_count = Int32(trees)


# ============================================================================
# Exported Freestanding WASM32 ABI
# ============================================================================


@export("im_state_size")
def im_state_size() abi("C") -> Int32:
    return Int32(size_of[ImmersiveMapWasmState]())


@export("im_verts_ptr")
def im_verts_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].verts[0]))


@export("im_edges_ptr")
def im_edges_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].edges[0]))


@export("im_build_map")
def im_build_map(
    ptr: Int,
    zoom: Float32,
    theme: Int32,
    relief_exag: Float32,
    show_trees: Int32,
    show_roads: Int32,
) abi("C") -> Int32:
    ref s = _st(ptr)[]
    s.vert_count = 0
    s.edge_vert_count = 0

    var z_int = max(0, min(16, Int(zoom + Float32(0.5))))
    var n_side = 1 << z_int
    # Yokohama / Tokyo Bay canonical tile coordinate
    var tx = Int(Float32(0.8878833) * Float32(n_side))
    var ty = Int(Float32(0.393748) * Float32(n_side))
    var hid = _hilbert_zxy_to_u64(z_int, tx, ty)
    s.tile_z = Int32(z_int)
    s.tile_x = Int32(tx)
    s.tile_y = Int32(ty)
    s.hilbert_lo = UInt32(hid & UInt64(0xFFFFFFFF))
    s.hilbert_hi = UInt32((hid >> UInt64(32)) & UInt64(0xFFFFFFFF))

    var ut = max(Float32(0.0), min(Float32(1.0), (zoom - Float32(3.5)) / Float32(3.5)))
    s.unroll_t = ut

    if zoom < Float32(8.5):
        _build_globe_unroll(s, ut, theme, relief_exag)
    else:
        _build_city_tile(s, theme, relief_exag, show_trees != 0, show_roads != 0)
    return s.vert_count


@export("im_get_vert_count")
def im_get_vert_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].vert_count


@export("im_get_edge_vert_count")
def im_get_edge_vert_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].edge_vert_count


@export("im_get_unroll_t")
def im_get_unroll_t(ptr: Int) abi("C") -> Float32:
    return _st(ptr)[].unroll_t


@export("im_get_building_count")
def im_get_building_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].building_count


@export("im_get_tree_count")
def im_get_tree_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].tree_count


@export("im_get_max_elev_m")
def im_get_max_elev_m(ptr: Int) abi("C") -> Float32:
    return _st(ptr)[].max_elev_m


@export("im_get_tile_z")
def im_get_tile_z(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].tile_z


@export("im_get_tile_x")
def im_get_tile_x(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].tile_x


@export("im_get_tile_y")
def im_get_tile_y(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].tile_y


@export("im_get_hilbert_lo")
def im_get_hilbert_lo(ptr: Int) abi("C") -> UInt32:
    return _st(ptr)[].hilbert_lo


@export("im_get_hilbert_hi")
def im_get_hilbert_hi(ptr: Int) abi("C") -> UInt32:
    return _st(ptr)[].hilbert_hi
