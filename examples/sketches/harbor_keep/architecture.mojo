"""Hero-grade procedural medieval harbor geometry (diagonal-braced half-timbered houses with
dormers & corbels, stratified coastal cliff, curved limestone fortress with varied towers &
buttressed Keep, craggy foreground archway, museum-grade Viking longboats with rigging &
furled sails, market stalls, cargo clusters & dockworkers) for `examples/sketches/harbor_keep`.

100% Pure Mojo 1.2 — zero external 3D models.
"""
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.noise import fbm2d
from textures import hash2d

comptime TAU: Float32 = 6.28318530718
comptime DEG: Float32 = 0.017453292519943295


@always_inline
def _rot_y(p: Vec3, yaw: Float32) -> Vec3:
    var c = cos(yaw)
    var s = sin(yaw)
    return Vec3(p.x * c + p.z * s, p.y, -p.x * s + p.z * c)


def add_quad_v(
    mut m: MeshBuilder,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    uv_scale: Float32 = 0.35,
    color: UInt32 = 0xFFFFFFFF,
):
    var n = (p1 - p0).cross(p3 - p0).normalized()
    if n.length_squared() < Float32(1e-6):
        return
    var w = (p1 - p0).length() * uv_scale
    var h = (p3 - p0).length() * uv_scale
    var i0 = m.add_vertex(p0, n, Float32(0.0), Float32(0.0), color)
    var i1 = m.add_vertex(p1, n, w, Float32(0.0), color)
    var i2 = m.add_vertex(p2, n, w, h, color)
    var i3 = m.add_vertex(p3, n, Float32(0.0), h, color)
    m.add_quad(i0, i1, i2, i3)


def add_box_rot(
    mut m: MeshBuilder,
    center: Vec3,
    size: Vec3,
    yaw_deg: Float32 = 0.0,
    uv_scale: Float32 = 0.35,
    color: UInt32 = 0xFFFFFFFF,
):
    var hx = size.x * Float32(0.5)
    var hy = size.y * Float32(0.5)
    var hz = size.z * Float32(0.5)
    var yaw = yaw_deg * DEG
    var p000 = center + _rot_y(Vec3(-hx, -hy, -hz), yaw)
    var p100 = center + _rot_y(Vec3(hx, -hy, -hz), yaw)
    var p110 = center + _rot_y(Vec3(hx, hy, -hz), yaw)
    var p010 = center + _rot_y(Vec3(-hx, hy, -hz), yaw)
    var p001 = center + _rot_y(Vec3(-hx, -hy, hz), yaw)
    var p101 = center + _rot_y(Vec3(hx, -hy, hz), yaw)
    var p111 = center + _rot_y(Vec3(hx, hy, hz), yaw)
    var p011 = center + _rot_y(Vec3(-hx, hy, hz), yaw)
    add_quad_v(m, p001, p101, p111, p011, uv_scale, color)
    add_quad_v(m, p100, p000, p010, p110, uv_scale, color)
    add_quad_v(m, p101, p100, p110, p111, uv_scale, color)
    add_quad_v(m, p000, p001, p011, p010, uv_scale, color)
    add_quad_v(m, p011, p111, p110, p010, uv_scale, color)
    add_quad_v(m, p000, p100, p101, p001, uv_scale, color)


def add_beam_between(
    mut m: MeshBuilder,
    a: Vec3,
    b: Vec3,
    radius: Float32 = 0.075,
    uv_scale: Float32 = 0.55,
    color: UInt32 = 0xFFFFFFFF,
):
    """Builds a 4-sided extruded timber beam or taut rigging rope connecting arbitrary 3D points `a` -> `b`."""
    var d = b - a
    var length = d.length()
    if length < Float32(1e-4):
        return
    var dir = d * (Float32(1.0) / length)
    var ref_v = Vec3(0.0, 1.0, 0.0) if abs(dir.y) < Float32(0.92) else Vec3(1.0, 0.0, 0.0)
    var u = dir.cross(ref_v).normalized() * radius
    var v = dir.cross(u).normalized() * radius
    var a0 = a - u - v
    var a1 = a + u - v
    var a2 = a + u + v
    var a3 = a - u + v
    var b0 = b - u - v
    var b1 = b + u - v
    var b2 = b + u + v
    var b3 = b - u + v
    add_quad_v(m, a0, a1, b1, b0, uv_scale, color)
    add_quad_v(m, a1, a2, b2, b1, uv_scale, color)
    add_quad_v(m, a2, a3, b3, b2, uv_scale, color)
    add_quad_v(m, a3, a0, b0, b3, uv_scale, color)


def add_cylinder(
    mut m: MeshBuilder,
    base_center: Vec3,
    r_bot: Float32,
    r_top: Float32,
    height: Float32,
    segs: Int = 12,
    uv_scale: Float32 = 0.45,
    color: UInt32 = 0xFFFFFFFF,
    cap_top: Bool = True,
):
    var top_center = base_center + Vec3(0.0, height, 0.0)
    var start = m.mesh.vertex_count()
    for i in range(segs + 1):
        var t = Float32(i) / Float32(segs)
        var a = t * TAU
        var ca = cos(a)
        var sa = sin(a)
        var n = Vec3(ca, Float32(0.0), sa)
        var pb = base_center + Vec3(ca * r_bot, Float32(0.0), sa * r_bot)
        var pt = top_center + Vec3(ca * r_top, Float32(0.0), sa * r_top)
        var u = t * TAU * max(r_bot, r_top) * uv_scale
        _ = m.add_vertex(pb, n, u, Float32(0.0), color)
        _ = m.add_vertex(pt, n, u, height * uv_scale, color)
        if i > 0:
            var k = start + i * 2
            m.add_quad(k - 2, k, k + 1, k - 1)
    if cap_top:
        var cidx = m.add_vertex(top_center, Vec3(0.0, 1.0, 0.0), Float32(0.5), Float32(0.5), color)
        var ring_start = m.mesh.vertex_count()
        for i in range(segs + 1):
            var a = Float32(i) * TAU / Float32(segs)
            var ca = cos(a)
            var sa = sin(a)
            _ = m.add_vertex(
                top_center + Vec3(ca * r_top, Float32(0.0), sa * r_top),
                Vec3(0.0, 1.0, 0.0),
                Float32(0.5) + ca * Float32(0.5),
                Float32(0.5) + sa * Float32(0.5),
                color,
            )
            if i > 0:
                m.add_tri(cidx, ring_start + i, ring_start + i - 1)


def add_barrel(mut timber: MeshBuilder, pos: Vec3, radius: Float32 = 0.30, height: Float32 = 0.88, color: UInt32 = 0xFFB08E6C):
    """Slightly bulged medieval oak barrel with dark iron staves/hoops."""
    var mid_r = radius * Float32(1.12)
    add_cylinder(timber, pos, radius, mid_r, height * Float32(0.5), 10, Float32(0.65), color, False)
    add_cylinder(timber, pos + Vec3(0.0, height * Float32(0.5), 0.0), mid_r, radius, height * Float32(0.5), 10, Float32(0.65), color, True)
    # 2 dark iron hoops
    add_cylinder(timber, pos + Vec3(0.0, height * Float32(0.20), 0.0), radius * Float32(1.07), radius * Float32(1.09), Float32(0.06), 10, Float32(0.5), 0xFF3A3530, False)
    add_cylinder(timber, pos + Vec3(0.0, height * Float32(0.74), 0.0), radius * Float32(1.09), radius * Float32(1.07), Float32(0.06), 10, Float32(0.5), 0xFF3A3530, False)


def add_burlap_sack(mut sack_b: MeshBuilder, pos: Vec3, yaw_deg: Float32, scale: Float32 = 1.0):
    """Bulging slumped tan burlap grain sack for dense quay market clutter."""
    var yaw = yaw_deg * DEG
    add_box_rot(sack_b, pos + Vec3(0.0, Float32(0.24) * scale, 0.0), Vec3(Float32(0.58) * scale, Float32(0.46) * scale, Float32(0.42) * scale), yaw_deg, Float32(0.6), 0xFFD4BE9A)
    add_box_rot(sack_b, pos + _rot_y(Vec3(Float32(0.04) * scale, Float32(0.48) * scale, Float32(0.0)), yaw), Vec3(Float32(0.36) * scale, Float32(0.20) * scale, Float32(0.28) * scale), yaw_deg + Float32(12.0), Float32(0.6), 0xFFC6B08C)


def add_rope_coil(
    mut m: MeshBuilder,
    center: Vec3,
    outer_r: Float32 = 0.65,
    tube_r: Float32 = 0.095,
    turns: Int = 3,
    color: UInt32 = 0xFFEADBC4,
):
    """Builds a thick layered coiled hemp rope spiral resting on the wooden pier."""
    comptime SEGS = 22
    comptime RING = 6
    for layer in range(2):
        var ly = Float32(layer) * tube_r * Float32(1.42) + tube_r
        var max_t = turns if layer == 0 else max(1, turns - 1)
        for t_idx in range(max_t):
            var rad = outer_r - Float32(t_idx) * tube_r * Float32(2.02) - Float32(layer) * tube_r * Float32(0.75)
            if rad < tube_r * Float32(1.45):
                continue
            var base_v = m.mesh.vertex_count()
            for i in range(SEGS + 1):
                var u = Float32(i) / Float32(SEGS)
                var a = u * TAU
                var ca = cos(a)
                var sa = sin(a)
                var ring_c = center + Vec3(ca * rad, ly, sa * rad)
                var rad_dir = Vec3(ca, Float32(0.0), sa)
                for j in range(RING + 1):
                    var v = Float32(j) / Float32(RING)
                    var b = v * TAU
                    var n = rad_dir * cos(b) + Vec3(0.0, sin(b), 0.0)
                    var p = ring_c + n * tube_r
                    _ = m.add_vertex(p, n, u * Float32(6.0), v, color)
                if i > 0:
                    for j in range(RING):
                        var p0 = base_v + (i - 1) * (RING + 1) + j
                        var p1 = base_v + i * (RING + 1) + j
                        var p2 = p1 + 1
                        var p3 = p0 + 1
                        m.add_quad(p0, p1, p2, p3)


def add_half_timber_house(
    mut stone: MeshBuilder,
    mut plaster: MeshBuilder,
    mut timber: MeshBuilder,
    mut roof: MeshBuilder,
    mut glow: MeshBuilder,
    base_pos: Vec3,
    width: Float32,
    depth: Float32,
    ground_h: Float32,
    upper_h: Float32,
    roof_h: Float32,
    yaw_deg: Float32,
    seed: Int,
):
    """Builds a hero medieval half-timbered house with rough stone base, jettied upper story,
    corbel brackets, diagonal X-bracing & chevron gable framing, shuttered windows, optional
    pitched dormer, weathered shingled gable roof & stepped stone chimney."""
    var yaw = yaw_deg * DEG
    var shade_var = Float32(0.84) + Float32(0.28) * hash2d(seed * 17, 3)
    var p_col = (
        UInt32(0xFF000000)
        | (UInt32(min(255, Int(Float32(242.0) * shade_var))) << UInt32(16))
        | (UInt32(min(255, Int(Float32(228.0) * shade_var))) << UInt32(8))
        | UInt32(min(255, Int(Float32(204.0) * shade_var)))
    )
    var r_var = Float32(0.76) + Float32(0.38) * hash2d(seed * 31, 9)
    var r_warm = Float32(0.92) + Float32(0.18) * hash2d(seed * 41, 5)
    var r_col = (
        UInt32(0xFF000000)
        | (UInt32(min(255, Int(Float32(225.0) * r_var * r_warm))) << UInt32(16))
        | (UInt32(min(255, Int(Float32(206.0) * r_var))) << UInt32(8))
        | UInt32(min(255, Int(Float32(190.0) * r_var)))
    )

    # 1. Ground stone foundation (extends 3.2m below base_pos to embed solidly into hillside!)
    var found_h = ground_h + Float32(3.2)
    add_box_rot(
        stone,
        base_pos + Vec3(0.0, ground_h * Float32(0.5) - Float32(1.6), 0.0),
        Vec3(width, found_h, depth),
        yaw_deg,
        Float32(0.46),
        0xFFD8D2C8,
    )

    # 2. Overhanging half-timbered upper story (jetty overhang = +0.52m)
    var uw = width + Float32(0.52)
    var ud = depth + Float32(0.52)
    var uy = base_pos.y + ground_h + upper_h * Float32(0.5)
    add_box_rot(plaster, Vec3(base_pos.x, uy, base_pos.z), Vec3(uw, upper_h, ud), yaw_deg, Float32(0.34), p_col)

    # 3. 3D Extruded dark oak half-timber frame: sills, girts, vertical posts, corbels & DIAGONAL X-BRACES!
    var bt = Float32(0.18)
    var h_uw = uw * Float32(0.5)
    var h_ud = ud * Float32(0.5)
    var y_bot = base_pos.y + ground_h
    var y_mid = y_bot + upper_h * Float32(0.48)
    var y_top = y_bot + upper_h
    for lv in range(3):
        var ly = y_bot if lv == 0 else (y_mid if lv == 1 else y_top)
        add_box_rot(timber, Vec3(base_pos.x, ly, base_pos.z), Vec3(uw + Float32(0.12), bt, ud + Float32(0.12)), yaw_deg, Float32(0.5))

    # Front/back bays + vertical posts + corbel brackets + diagonal Tudor braces!
    var bays_x = max(2, Int(uw / Float32(1.48)))
    for bx in range(bays_x + 1):
        var lx = -h_uw + Float32(bx) * uw / Float32(bays_x)
        for sz in range(2):
            var lz = -h_ud if sz == 0 else h_ud
            var wp = Vec3(base_pos.x, uy, base_pos.z) + _rot_y(Vec3(lx, Float32(0.0), lz), yaw)
            add_box_rot(timber, wp, Vec3(bt, upper_h + Float32(0.10), bt + Float32(0.06)), yaw_deg, Float32(0.5))
            # Under-jetty carved wooden corbel bracket supporting overhanging floor
            var c_p = Vec3(base_pos.x, y_bot - Float32(0.24), base_pos.z) + _rot_y(Vec3(lx, Float32(0.0), lz * Float32(0.94)), yaw)
            add_box_rot(timber, c_p, Vec3(Float32(0.16), Float32(0.42), Float32(0.34)), yaw_deg, Float32(0.6))
        # Diagonal knee braces & X-braces inside corner/alternating panels!
        if bx < bays_x:
            var lx0 = -h_uw + Float32(bx) * uw / Float32(bays_x)
            var lx1 = -h_uw + Float32(bx + 1) * uw / Float32(bays_x)
            for sz in range(2):
                var lz = (-h_ud - Float32(0.03)) if sz == 0 else (h_ud + Float32(0.03))
                var p_bl = Vec3(base_pos.x, y_bot, base_pos.z) + _rot_y(Vec3(lx0, Float32(0.0), lz), yaw)
                var p_br = Vec3(base_pos.x, y_bot, base_pos.z) + _rot_y(Vec3(lx1, Float32(0.0), lz), yaw)
                var p_ml = Vec3(base_pos.x, y_mid, base_pos.z) + _rot_y(Vec3(lx0, Float32(0.0), lz), yaw)
                var p_mr = Vec3(base_pos.x, y_mid, base_pos.z) + _rot_y(Vec3(lx1, Float32(0.0), lz), yaw)
                var p_tl = Vec3(base_pos.x, y_top, base_pos.z) + _rot_y(Vec3(lx0, Float32(0.0), lz), yaw)
                var p_tr = Vec3(base_pos.x, y_top, base_pos.z) + _rot_y(Vec3(lx1, Float32(0.0), lz), yaw)
                if bx == 0:
                    add_beam_between(timber, p_bl, p_mr, Float32(0.075))
                    add_beam_between(timber, p_ml, p_tr, Float32(0.075))
                elif bx == bays_x - 1:
                    add_beam_between(timber, p_br, p_ml, Float32(0.075))
                    add_beam_between(timber, p_mr, p_tl, Float32(0.075))
                elif ((seed + bx) % 2) == 0:
                    add_beam_between(timber, p_bl, p_mr, Float32(0.070))
                    add_beam_between(timber, p_br, p_ml, Float32(0.070))

    # Side walls vertical posts + diagonal braces
    var bays_z = max(2, Int(ud / Float32(1.55)))
    for bz in range(1, bays_z):
        var lz = -h_ud + Float32(bz) * ud / Float32(bays_z)
        for sx in range(2):
            var lx = -h_uw if sx == 0 else h_uw
            var wp = Vec3(base_pos.x, uy, base_pos.z) + _rot_y(Vec3(lx, Float32(0.0), lz), yaw)
            add_box_rot(timber, wp, Vec3(bt + Float32(0.06), upper_h + Float32(0.10), bt), yaw_deg, Float32(0.5))
    for bz in range(bays_z):
        var lz0 = -h_ud + Float32(bz) * ud / Float32(bays_z)
        var lz1 = -h_ud + Float32(bz + 1) * ud / Float32(bays_z)
        for sx in range(2):
            var lx = (-h_uw - Float32(0.03)) if sx == 0 else (h_uw + Float32(0.03))
            if bz == 0 or bz == bays_z - 1 or ((seed + bz + sx) % 2) == 0:
                var a = Vec3(base_pos.x, y_bot, base_pos.z) + _rot_y(Vec3(lx, Float32(0.0), lz0), yaw)
                var b = Vec3(base_pos.x, y_mid, base_pos.z) + _rot_y(Vec3(lx, Float32(0.0), lz1), yaw)
                var c = Vec3(base_pos.x, y_bot, base_pos.z) + _rot_y(Vec3(lx, Float32(0.0), lz1), yaw)
                var d = Vec3(base_pos.x, y_mid, base_pos.z) + _rot_y(Vec3(lx, Float32(0.0), lz0), yaw)
                add_beam_between(timber, a, b, Float32(0.070))
                if bz == 0 or bz == bays_z - 1:
                    add_beam_between(timber, c, d, Float32(0.070))

    # Recessed shuttered windows + warm amber tavern lights + ground floor timber doorway
    var win_y = y_bot + upper_h * Float32(0.72)
    for sz in range(2):
        var lz = (-h_ud - Float32(0.05)) if sz == 0 else (h_ud + Float32(0.05))
        for bx in range(bays_x):
            var lx = -h_uw + (Float32(bx) + Float32(0.5)) * uw / Float32(bays_x)
            var wp = Vec3(base_pos.x, win_y, base_pos.z) + _rot_y(Vec3(lx, Float32(0.0), lz), yaw)
            # Dark recessed window pane + timber frame & sill
            add_box_rot(timber, wp, Vec3(Float32(0.78), Float32(0.92), Float32(0.14)), yaw_deg, Float32(0.5), 0xFF42362C)
            add_box_rot(timber, wp + Vec3(0.0, Float32(-0.48), 0.0), Vec3(Float32(0.92), Float32(0.10), Float32(0.22)), yaw_deg, Float32(0.5), 0xFF8A725C)
            if ((seed + bx * 3 + sz * 7) % 4) == 0:
                var gp = Vec3(base_pos.x, win_y, base_pos.z) + _rot_y(Vec3(lx, Float32(0.0), lz + (Float32(-0.06) if sz == 0 else Float32(0.06))), yaw)
                add_box_rot(glow, gp, Vec3(Float32(0.52), Float32(0.68), Float32(0.05)), yaw_deg, Float32(0.5), 0xFFFFBA60)

    # 4. Steep pitched medieval gable roof + plaster gable triangles + chevron timber framing!
    var eave_y = y_top
    var ov_x = Float32(0.52)
    var ov_z = Float32(0.56)
    var rw = h_uw + ov_x
    var rd = h_ud + ov_z
    var peak_y = eave_y + roof_h

    # Front (+Z) & Back (-Z) plaster gable triangles
    var g_bl_f = Vec3(base_pos.x, eave_y, base_pos.z) + _rot_y(Vec3(-h_uw, Float32(0.0), h_ud), yaw)
    var g_br_f = Vec3(base_pos.x, eave_y, base_pos.z) + _rot_y(Vec3(h_uw, Float32(0.0), h_ud), yaw)
    var g_pk_f = Vec3(base_pos.x, peak_y, base_pos.z) + _rot_y(Vec3(Float32(0.0), Float32(0.0), h_ud), yaw)
    var nf = _rot_y(Vec3(0.0, 0.0, 1.0), yaw)
    var i0 = plaster.add_vertex(g_bl_f, nf, Float32(0.0), Float32(0.0), p_col)
    var i1 = plaster.add_vertex(g_br_f, nf, uw * Float32(0.35), Float32(0.0), p_col)
    var i2 = plaster.add_vertex(g_pk_f, nf, uw * Float32(0.175), roof_h * Float32(0.35), p_col)
    plaster.add_tri(i0, i1, i2)

    var g_bl_b = Vec3(base_pos.x, eave_y, base_pos.z) + _rot_y(Vec3(h_uw, Float32(0.0), -h_ud), yaw)
    var g_br_b = Vec3(base_pos.x, eave_y, base_pos.z) + _rot_y(Vec3(-h_uw, Float32(0.0), -h_ud), yaw)
    var g_pk_b = Vec3(base_pos.x, peak_y, base_pos.z) + _rot_y(Vec3(Float32(0.0), Float32(0.0), -h_ud), yaw)
    var nb = _rot_y(Vec3(0.0, 0.0, -1.0), yaw)
    var j0 = plaster.add_vertex(g_bl_b, nb, Float32(0.0), Float32(0.0), p_col)
    var j1 = plaster.add_vertex(g_br_b, nb, uw * Float32(0.35), Float32(0.0), p_col)
    var j2 = plaster.add_vertex(g_pk_b, nb, uw * Float32(0.175), roof_h * Float32(0.35), p_col)
    plaster.add_tri(j0, j1, j2)

    # Gable king posts, collar ties & diagonal chevron struts on BOTH gable ends!
    for sz in range(2):
        var gz = (h_ud + Float32(0.05)) if sz == 1 else (-h_ud - Float32(0.05))
        var g_base = Vec3(base_pos.x, eave_y, base_pos.z) + _rot_y(Vec3(Float32(0.0), Float32(0.0), gz), yaw)
        var g_top = Vec3(base_pos.x, peak_y, base_pos.z) + _rot_y(Vec3(Float32(0.0), Float32(0.0), gz), yaw)
        var g_ml = Vec3(base_pos.x, eave_y + roof_h * Float32(0.46), base_pos.z) + _rot_y(Vec3(-h_uw * Float32(0.52), Float32(0.0), gz), yaw)
        var g_mr = Vec3(base_pos.x, eave_y + roof_h * Float32(0.46), base_pos.z) + _rot_y(Vec3(h_uw * Float32(0.52), Float32(0.0), gz), yaw)
        var g_bl = Vec3(base_pos.x, eave_y, base_pos.z) + _rot_y(Vec3(-h_uw, Float32(0.0), gz), yaw)
        var g_br = Vec3(base_pos.x, eave_y, base_pos.z) + _rot_y(Vec3(h_uw, Float32(0.0), gz), yaw)
        add_beam_between(timber, g_base, g_top, Float32(0.085))
        add_beam_between(timber, g_ml, g_mr, Float32(0.075))
        add_beam_between(timber, g_base, g_ml, Float32(0.070))
        add_beam_between(timber, g_base, g_mr, Float32(0.070))
        add_beam_between(timber, g_bl, g_top, Float32(0.095))
        add_beam_between(timber, g_br, g_top, Float32(0.095))

    # Thickened left and right roof slabs + ridge timber
    var th = Float32(0.24)
    var r_lf_e = Vec3(base_pos.x, eave_y - Float32(0.22), base_pos.z) + _rot_y(Vec3(-rw, Float32(0.0), rd), yaw)
    var r_lb_e = Vec3(base_pos.x, eave_y - Float32(0.22), base_pos.z) + _rot_y(Vec3(-rw, Float32(0.0), -rd), yaw)
    var r_rf_e = Vec3(base_pos.x, eave_y - Float32(0.22), base_pos.z) + _rot_y(Vec3(rw, Float32(0.0), rd), yaw)
    var r_rb_e = Vec3(base_pos.x, eave_y - Float32(0.22), base_pos.z) + _rot_y(Vec3(rw, Float32(0.0), -rd), yaw)
    var r_pk_f = Vec3(base_pos.x, peak_y + th, base_pos.z) + _rot_y(Vec3(Float32(0.0), Float32(0.0), rd), yaw)
    var r_pk_b = Vec3(base_pos.x, peak_y + th, base_pos.z) + _rot_y(Vec3(Float32(0.0), Float32(0.0), -rd), yaw)
    add_quad_v(roof, r_lb_e, r_lf_e, r_pk_f, r_pk_b, Float32(0.45), r_col)
    add_quad_v(roof, r_rf_e, r_rb_e, r_pk_b, r_pk_f, Float32(0.45), r_col)
    add_quad_v(roof, r_lf_e, r_lb_e, r_pk_b + Vec3(0.0, -th, 0.0), r_pk_f + Vec3(0.0, -th, 0.0), Float32(0.45), 0xFF7C746C)
    add_quad_v(roof, r_rb_e, r_rf_e, r_pk_f + Vec3(0.0, -th, 0.0), r_pk_b + Vec3(0.0, -th, 0.0), Float32(0.45), 0xFF7C746C)
    add_box_rot(timber, Vec3(base_pos.x, peak_y + th * Float32(0.95), base_pos.z), Vec3(Float32(0.30), Float32(0.26), rd * Float32(2.04)), yaw_deg, Float32(0.45))

    # Optional pitched dormer sticking out of the roof slope for organic medieval roof silhouette!
    if (seed % 2) == 0 and depth > Float32(5.2):
        var d_side = Float32(-1.0) if (seed % 4) == 0 else Float32(1.0)
        var d_pos = Vec3(base_pos.x, eave_y + roof_h * Float32(0.42), base_pos.z) + _rot_y(Vec3(d_side * rw * Float32(0.48), Float32(0.0), Float32(0.0)), yaw)
        add_box_rot(plaster, d_pos, Vec3(Float32(1.45), Float32(1.35), Float32(1.55)), yaw_deg, Float32(0.4), p_col)
        add_box_rot(roof, d_pos + Vec3(0.0, Float32(0.82), 0.0), Vec3(Float32(1.75), Float32(0.32), Float32(1.88)), yaw_deg, Float32(0.5), r_col)
        add_box_rot(timber, d_pos + _rot_y(Vec3(d_side * Float32(0.75), Float32(0.0), Float32(0.0)), yaw), Vec3(Float32(0.10), Float32(0.74), Float32(0.68)), yaw_deg, Float32(0.5), 0xFF3E332A)

    # 5. Stepped medieval stone chimney + flue pot + occasional hanging warm quay street lantern!
    if (seed % 3) != 0:
        var ch_side = Float32(-1.0) if (seed & 1) == 0 else Float32(1.0)
        var ch_pos = Vec3(base_pos.x, peak_y + Float32(0.40), base_pos.z) + _rot_y(Vec3(ch_side * rw * Float32(0.36), Float32(0.0), rd * Float32(0.22)), yaw)
        add_box_rot(stone, ch_pos, Vec3(Float32(0.84), Float32(2.6), Float32(0.84)), yaw_deg, Float32(0.48), 0xFFC0B8AE)
        add_box_rot(stone, ch_pos + Vec3(0.0, Float32(1.32), 0.0), Vec3(Float32(1.04), Float32(0.20), Float32(1.04)), yaw_deg, Float32(0.48), 0xFFACA49A)
        add_cylinder(stone, ch_pos + Vec3(0.0, Float32(1.42), 0.0), Float32(0.20), Float32(0.16), Float32(0.38), 8, Float32(0.6), 0xFF8C7C6E)

    # Warm hanging iron lantern sconce under the eave on waterfront houses (seed 100..115)
    if seed >= 100 and seed < 112 and (seed % 2) == 0:
        var l_pos = Vec3(base_pos.x, y_bot - Float32(0.45), base_pos.z) + _rot_y(Vec3(Float32(0.0), Float32(0.0), h_ud + Float32(0.35)), yaw)
        add_box_rot(timber, l_pos + Vec3(0.0, Float32(0.22), Float32(-0.14)), Vec3(Float32(0.08), Float32(0.08), Float32(0.36)), yaw_deg, Float32(0.5), 0xFF282420)
        add_box_rot(glow, l_pos, Vec3(Float32(0.24), Float32(0.34), Float32(0.24)), yaw_deg, Float32(0.5), 0xFFFFC468)


def add_coastal_bush(mut foliage: MeshBuilder, pos: Vec3, radius: Float32 = 1.15, seed: Int = 1):
    """Low hugging dark wind-swept coastal heather & olive gorse cushion (blends naturally into cliff rock)."""
    for lobe in range(4):
        var a = Float32(lobe) * Float32(1.57) + hash2d(seed * 13, lobe * 7) * Float32(1.2)
        var off_r = radius * Float32(0.42) if lobe > 0 else Float32(0.0)
        var lr = radius * (Float32(0.72) if lobe == 0 else (Float32(0.48) + Float32(0.22) * hash2d(seed * 19, lobe * 11)))
        var center = pos + Vec3(cos(a) * off_r, lr * Float32(0.22), sin(a) * off_r)
        var shade = Float32(0.70) + Float32(0.32) * hash2d(seed * 29 + lobe, 3)
        var col = (
            UInt32(0xFF000000)
            | (UInt32(min(255, Int(Float32(138.0) * shade))) << UInt32(16))
            | (UInt32(min(255, Int(Float32(148.0) * shade))) << UInt32(8))
            | UInt32(min(255, Int(Float32(114.0) * shade)))
        )
        comptime RINGS = 5
        comptime SEGS = 8
        var start = foliage.mesh.vertex_count()
        for iy in range(RINGS + 1):
            var v = Float32(iy) / Float32(RINGS)
            var phi = v * Float32(3.14159)
            var sp = sin(phi)
            var cp = cos(phi)
            for ix in range(SEGS + 1):
                var u = Float32(ix) / Float32(SEGS)
                var th = u * TAU
                var nx = sp * cos(th)
                var ny = cp * Float32(0.46)
                var nz = sp * sin(th)
                var jit = Float32(0.84) + Float32(0.32) * fbm2d(nx * Float32(2.4) + Float32(seed), nz * Float32(2.4) + ny, octaves=2)
                var p = center + Vec3(nx * lr * jit, ny * lr * jit, nz * lr * jit)
                _ = foliage.add_vertex(p, Vec3(nx, max(Float32(0.15), ny), nz).normalized(), u, v, col)
            if iy > 0:
                for ix in range(SEGS):
                    var p0 = start + (iy - 1) * (SEGS + 1) + ix
                    var p1 = p0 + 1
                    var p2 = start + iy * (SEGS + 1) + ix + 1
                    var p3 = start + iy * (SEGS + 1) + ix
                    foliage.add_quad(p0, p3, p2, p1)


def _add_sculpted_stone_column(
    mut m: MeshBuilder,
    center_x: Float32,
    center_z: Float32,
    y_bot: Float32,
    y_top: Float32,
    rx: Float32,
    rz: Float32,
    seed: Int,
    shoulder_boost: Float32 = 0.0,
):
    """Lofts an organic, weathered, softly-rounded sculpted stone arch pillar with 3D FBM erosion
    and subtle beveled masonry courses — ZERO sharp 90-degree Minecraft/Lego block corners!"""
    comptime RINGS = 22
    comptime SEGS = 16
    var start = m.mesh.vertex_count()
    for iy in range(RINGS + 1):
        var v = Float32(iy) / Float32(RINGS)
        var y = y_bot + v * (y_top - y_bot)
        # Subtle curved widening near bottom shoulder (matches @rewind02's organic stone frame!)
        var low_w = shoulder_boost * max(Float32(0.0), Float32(1.0) - v * Float32(2.3))
        # Soft carved horizontal stone-course undulation (not harsh boxes!)
        var course = Float32(0.06) * sin(v * Float32(28.0))
        for ix in range(SEGS + 1):
            var u = Float32(ix) / Float32(SEGS)
            var a = u * TAU
            var ca = cos(a)
            var sa = sin(a)
            var er = fbm2d(ca * Float32(1.6) + Float32(seed * 3), v * Float32(5.5) + sa * Float32(1.4), octaves=3)
            var disp = Float32(0.84) + Float32(0.30) * er + course
            var px = center_x + ca * (rx + low_w) * disp
            var pz = center_z + sa * (rz + low_w * Float32(0.5)) * disp
            var n = Vec3(ca, Float32(0.12) * (er - Float32(0.5)), sa).normalized()
            var dark = Float32(0.76) + Float32(0.24) * er
            var col = (
                UInt32(0xFF000000)
                | (UInt32(Int(Float32(210.0) * dark)) << UInt32(16))
                | (UInt32(Int(Float32(204.0) * dark)) << UInt32(8))
                | UInt32(Int(Float32(196.0) * dark))
            )
            _ = m.add_vertex(Vec3(px, y, pz), n, u * Float32(2.4), v * Float32(3.6), col)
        if iy > 0:
            for ix in range(SEGS):
                var p0 = start + (iy - 1) * (SEGS + 1) + ix
                var p1 = p0 + 1
                var p2 = start + iy * (SEGS + 1) + ix + 1
                var p3 = start + iy * (SEGS + 1) + ix
                m.add_quad(p0, p1, p2, p3)


def build_foreground_arch() -> NativeMesh:
    """Builds a grounded coastal harbor-mouth stone sea-arch at Z=34.4 (extending deep into the
    seabed at Y=-3.5 with craggy rocky footings & an overhead arch bridge at Y=21.5..24.5) so it
    frames the @rewind02 aerial opening cleanly AND looks monumental from the Castle Battlements!"""
    var m = MeshBuilder()
    # Screen-LEFT (+X) & Screen-RIGHT (-X) grounded stone arch piers plunging cleanly into the water
    _add_sculpted_stone_column(m, Float32(7.65), Float32(34.4), Float32(-3.5), Float32(23.2), Float32(2.65), Float32(2.15), 11, Float32(1.45))
    _add_sculpted_stone_column(m, Float32(-7.85), Float32(34.4), Float32(-3.5), Float32(22.8), Float32(2.75), Float32(2.20), 29, Float32(1.65))
    # Craggy rocky footings & breakwater shoulders anchoring both piers into the sea
    add_box_rot(m, Vec3(Float32(10.8), Float32(2.2), Float32(35.2)), Vec3(Float32(6.8), Float32(9.2), Float32(6.4)), Float32(14.0), Float32(0.24), 0xFF848684)
    add_box_rot(m, Vec3(Float32(-10.8), Float32(1.4), Float32(35.0)), Vec3(Float32(6.2), Float32(7.6), Float32(5.8)), Float32(-18.0), Float32(0.24), 0xFF7E8280)
    # Sweeping arched stone bridge spanning cleanly overhead (Y=21.2..24.6) above the aerial camera (Y=16.2)
    for k in range(7):
        var t = Float32(k) / Float32(6.0)
        var bx = Float32(-7.4) + t * Float32(14.8)
        var arch_rise = sin(t * Float32(3.14159)) * Float32(2.4)
        var by = Float32(21.4) + arch_rise
        add_box_rot(m, Vec3(bx, by, Float32(34.4)), Vec3(Float32(3.1), Float32(2.8), Float32(4.2)), (t - Float32(0.5)) * Float32(12.0), Float32(0.26), 0xFFB0ACA6)
    return m^.finish()


def build_longboat_meshes(
    length: Float32 = 8.4,
    beam: Float32 = 2.40,
    has_sail: Bool = False,
    sail_yaw_deg: Float32 = 16.0,
) -> Tuple[NativeMesh, NativeMesh, NativeMesh]:
    """Builds a museum-grade double-walled clinker-built Viking longboat returning
    `(oak_hull_and_ribs, dark_mast_rigging_and_furled_spar, ochre_sail)` centered at `(0, 0, 0)`."""
    var hull = MeshBuilder(double_sided=True)
    var rig = MeshBuilder()
    var sail = MeshBuilder(double_sided=True)

    comptime STATIONS = 18
    comptime PROFILE = 7
    var half_l = length * Float32(0.5)
    var half_b = beam * Float32(0.5)

    # Outer & inner lofted clinker oak hull planking
    for shell in range(2):
        var inset = Float32(0.0) if shell == 0 else Float32(0.11)
        var start = hull.mesh.vertex_count()
        for i in range(STATIONS + 1):
            var u = Float32(i) / Float32(STATIONS)
            var s = u * Float32(2.0) - Float32(1.0)
            var z = s * half_l * (Float32(1.0) - inset * Float32(0.24))
            var taper = sqrt(max(Float32(0.002), Float32(1.0) - s * s * Float32(0.96)))
            var sheer = Float32(0.98) * s * s * s * s + Float32(0.22) * s * s
            var keel_y = Float32(-0.32) + Float32(0.50) * s * s * s * s + inset * Float32(0.8)
            var gunwale_y = Float32(0.70) + sheer
            var bw = max(Float32(0.02), half_b * taper - inset)

            for j in range(PROFILE):
                var v = Float32(j) / Float32(PROFILE - 1)
                var t = v * Float32(2.0) - Float32(1.0)
                var abs_t = abs(t)
                var x = t * bw * sqrt(max(Float32(0.0), abs_t))
                var y = keel_y + (gunwale_y - keel_y) * (abs_t * abs_t * Float32(0.70) + abs_t * Float32(0.30))
                var nx = t * Float32(0.88)
                var ny = Float32(-0.48) * (Float32(1.0) - abs_t) + Float32(0.24) * abs_t
                var n = Vec3(nx, ny, s * Float32(0.22)).normalized()
                if shell == 1:
                    n = n * Float32(-1.0)
                var dark_wl = (Float32(0.68) + Float32(0.32) * abs_t) if shell == 0 else Float32(0.80)
                var col = (
                    UInt32(0xFF000000)
                    | (UInt32(Int(Float32(246.0) * dark_wl)) << UInt32(16))
                    | (UInt32(Int(Float32(232.0) * dark_wl)) << UInt32(8))
                    | UInt32(Int(Float32(216.0) * dark_wl))
                )
                _ = hull.add_vertex(Vec3(x, y, z), n, u * Float32(3.6), v * Float32(1.8), col)
            if i > 0:
                for j in range(PROFILE - 1):
                    var p0 = start + (i - 1) * PROFILE + j
                    var p1 = start + i * PROFILE + j
                    var p2 = p1 + 1
                    var p3 = p0 + 1
                    if shell == 0:
                        hull.add_quad(p0, p3, p2, p1)
                    else:
                        hull.add_quad(p0, p1, p2, p3)

    # Smooth continuous lofted oak gunwale rails
    for side in range(2):
        var sgn = Float32(-1.0) if side == 0 else Float32(1.0)
        var gstart = hull.mesh.vertex_count()
        for i in range(STATIONS + 1):
            var u = Float32(i) / Float32(STATIONS)
            var s = u * Float32(2.0) - Float32(1.0)
            var taper = sqrt(max(Float32(0.004), Float32(1.0) - s * s * Float32(0.96)))
            var sheer = Float32(0.98) * s * s * s * s + Float32(0.22) * s * s
            var gx_out = sgn * half_b * taper
            var gx_in = sgn * max(Float32(0.01), half_b * taper - Float32(0.14))
            var gy = Float32(0.71) + sheer
            var gz = s * half_l
            _ = hull.add_vertex(Vec3(gx_out, gy, gz), Vec3(0.0, 1.0, 0.0), u * Float32(4.0), Float32(0.0), 0xFFEAD2B8)
            _ = hull.add_vertex(Vec3(gx_in, gy, gz), Vec3(0.0, 1.0, 0.0), u * Float32(4.0), Float32(1.0), 0xFFD8BE9E)
            if i > 0:
                var k = gstart + i * 2
                if side == 0:
                    hull.add_quad(k - 2, k, k + 1, k - 1)
                else:
                    hull.add_quad(k - 2, k - 1, k + 1, k)

    # Interior oak floorboards, 6 rowing thwart benches & cargo barrel inside the boat
    add_box_rot(hull, Vec3(0.0, Float32(0.08), 0.0), Vec3(beam * Float32(0.58), Float32(0.12), length * Float32(0.70)), Float32(0.0), Float32(0.5), 0xFFC8AE92)
    for b in range(6):
        var s = Float32(-0.62) + Float32(b) * Float32(0.248)
        var taper = sqrt(max(Float32(0.12), Float32(1.0) - s * s * Float32(0.96)))
        var bw = beam * taper * Float32(0.88)
        add_box_rot(hull, Vec3(0.0, Float32(0.42), s * half_l), Vec3(bw, Float32(0.09), Float32(0.32)), Float32(0.0), Float32(0.6), 0xFFE4D0BA)
    # Cargo crate & barrel stowed aft
    add_box_rot(hull, Vec3(Float32(0.18), Float32(0.40), Float32(-0.24) * half_l), Vec3(Float32(0.58), Float32(0.48), Float32(0.58)), Float32(12.0), Float32(0.6), 0xFFD6BE9E)

    # Graceful sweeping curved Viking dragon/scroll stem & stern posts!
    for end_sign in range(2):
        var es = Float32(-1.0) if end_sign == 0 else Float32(1.0)
        for k in range(7):
            var fk = Float32(k) / Float32(6.0)
            var pz = es * (half_l + fk * Float32(0.46) - fk * fk * Float32(0.62))
            var py = Float32(0.95) + fk * Float32(1.52)
            add_box_rot(hull, Vec3(0.0, py, pz), Vec3(Float32(0.16), Float32(0.38), Float32(0.24)), Float32(0.0), Float32(0.5), 0xFFD6B492)

    # Tall central mast + taut standing rigging shrouds, forestay & backstay!
    var mast_h = length * Float32(0.78)
    var mast_z = Float32(-0.15)
    var mast_top = Vec3(0.0, mast_h * Float32(0.94), mast_z)
    add_cylinder(rig, Vec3(0.0, Float32(0.15), mast_z), Float32(0.12), Float32(0.075), mast_h, 8, Float32(0.4), 0xFFD0BCA8)
    # Forestay, backstay & 4 side shrouds
    add_beam_between(rig, mast_top, Vec3(0.0, Float32(1.45), half_l * Float32(0.95)), Float32(0.022), Float32(0.5), 0xFF706050)
    add_beam_between(rig, mast_top, Vec3(0.0, Float32(1.45), -half_l * Float32(0.95)), Float32(0.022), Float32(0.5), 0xFF706050)
    add_beam_between(rig, mast_top, Vec3(-half_b * Float32(0.94), Float32(0.76), mast_z - Float32(0.35)), Float32(0.020), Float32(0.5), 0xFF706050)
    add_beam_between(rig, mast_top, Vec3(half_b * Float32(0.94), Float32(0.76), mast_z - Float32(0.35)), Float32(0.020), Float32(0.5), 0xFF706050)
    add_beam_between(rig, mast_top, Vec3(-half_b * Float32(0.92), Float32(0.76), mast_z + Float32(0.45)), Float32(0.020), Float32(0.5), 0xFF706050)
    add_beam_between(rig, mast_top, Vec3(half_b * Float32(0.92), Float32(0.76), mast_z + Float32(0.45)), Float32(0.020), Float32(0.5), 0xFF706050)

    # Billowing sunlit golden-ochre square sail OR furled canvas bundle lashed along stowed yardarm!
    if has_sail:
        var yard_y = mast_h * Float32(0.84)
        var sail_w = length * Float32(0.55)
        var sail_h = mast_h * Float32(0.57)
        var syaw = sail_yaw_deg * DEG
        add_box_rot(rig, Vec3(0.0, yard_y, mast_z), Vec3(sail_w + Float32(0.55), Float32(0.11), Float32(0.11)), sail_yaw_deg, Float32(0.5))
        comptime SX = 10
        comptime SY = 8
        var sv = sail.mesh.vertex_count()
        for iy in range(SY + 1):
            var v = Float32(iy) / Float32(SY)
            var y = yard_y - v * sail_h
            for ix in range(SX + 1):
                var u = Float32(ix) / Float32(SX)
                var lx = (u - Float32(0.5)) * sail_w
                var belly = sin(v * Float32(3.14159)) * (Float32(0.55) + Float32(0.45) * sin(u * Float32(3.14159))) * Float32(1.02)
                var lp = _rot_y(Vec3(lx, Float32(0.0), belly), syaw) + Vec3(0.0, y, mast_z)
                var ln = _rot_y(Vec3(Float32(0.0), Float32(0.18), Float32(1.0)), syaw).normalized()
                _ = sail.add_vertex(lp, ln, u, v, 0xFFF4E6CC)
            if iy > 0:
                for ix in range(SX):
                    var p0 = sv + (iy - 1) * (SX + 1) + ix
                    var p1 = p0 + 1
                    var p2 = sv + iy * (SX + 1) + ix + 1
                    var p3 = sv + iy * (SX + 1) + ix
                    sail.add_quad(p0, p1, p2, p3)
    else:
        # Angled stowed yardarm + furled canvas roll resting above the benches
        add_box_rot(rig, Vec3(0.0, Float32(1.52), Float32(-0.15)), Vec3(Float32(0.10), Float32(0.10), length * Float32(0.58)), Float32(6.0), Float32(0.5))
        add_box_rot(sail, Vec3(0.0, Float32(1.66), Float32(-0.15)), Vec3(Float32(0.28), Float32(0.24), length * Float32(0.48)), Float32(6.0), Float32(0.6), 0xFFE6D6BA)

    return (hull^.finish(), rig^.finish(), sail^.finish())


def add_market_stall(
    mut timber: MeshBuilder,
    mut awning: MeshBuilder,
    pos: Vec3,
    width: Float32,
    depth: Float32,
    yaw_deg: Float32,
    seed: Int,
):
    var yaw = yaw_deg * DEG
    var hw = width * Float32(0.5)
    var hd = depth * Float32(0.5)
    var h_front = Float32(2.30)
    var h_back = Float32(2.88)
    for ix in range(2):
        for iz in range(2):
            var lx = -hw if ix == 0 else hw
            var lz = -hd if iz == 0 else hd
            var ph = h_back if iz == 0 else h_front
            var wp = pos + _rot_y(Vec3(lx, ph * Float32(0.5), lz), yaw)
            add_box_rot(timber, wp, Vec3(Float32(0.13), ph, Float32(0.13)), yaw_deg, Float32(0.5))
    # Table counter + crates + barrels tucked underneath
    var tbl = pos + _rot_y(Vec3(0.0, Float32(0.46), Float32(0.0)), yaw)
    add_box_rot(timber, tbl, Vec3(width * Float32(0.88), Float32(0.90), depth * Float32(0.58)), yaw_deg, Float32(0.5), 0xFFD2BEAA)
    add_box_rot(timber, pos + _rot_y(Vec3(hw * Float32(0.42), Float32(1.06), Float32(0.0)), yaw), Vec3(Float32(0.62), Float32(0.32), Float32(0.46)), yaw_deg + Float32(15.0), Float32(0.6), 0xFFC2A482)
    # Draped sloped canvas canopy with organic sag & hanging valance skirt
    var shade = Float32(0.84) + Float32(0.26) * hash2d(seed * 23, 7)
    var acol = (
        UInt32(0xFF000000)
        | (UInt32(min(255, Int(Float32(240.0) * shade))) << UInt32(16))
        | (UInt32(min(255, Int(Float32(224.0) * shade))) << UInt32(8))
        | UInt32(min(255, Int(Float32(194.0) * shade)))
    )
    comptime NX = 5
    comptime NZ = 4
    var sv = awning.mesh.vertex_count()
    for iz in range(NZ + 1):
        var v = Float32(iz) / Float32(NZ)
        var lz = -hd - Float32(0.22) + v * (depth + Float32(0.44))
        var base_y = h_back + v * (h_front - h_back)
        for ix in range(NX + 1):
            var u = Float32(ix) / Float32(NX)
            var lx = -hw - Float32(0.20) + u * (width + Float32(0.40))
            var sag = sin(u * Float32(3.14159)) * sin(v * Float32(3.14159)) * Float32(-0.22)
            var wp = pos + _rot_y(Vec3(lx, base_y + sag, lz), yaw)
            var n = _rot_y(Vec3(0.0, Float32(0.95), Float32(0.28)), yaw).normalized()
            _ = awning.add_vertex(wp, n, u, v, acol)
        if iz > 0:
            for ix in range(NX):
                var p0 = sv + (iz - 1) * (NX + 1) + ix
                var p1 = p0 + 1
                var p2 = sv + iz * (NX + 1) + ix + 1
                var p3 = sv + iz * (NX + 1) + ix
                awning.add_quad(p0, p3, p2, p1)


def add_villager(mut people: MeshBuilder, pos: Vec3, yaw_deg: Float32, seed: Int):
    """Tapered medieval hooded/cloaked dockworker silhouette in earthy wool tones."""
    var h = seed % 4
    var coat = UInt32(0xFF4C3C30) if h == 0 else (
        UInt32(0xFF3A444C) if h == 1 else (
            UInt32(0xFF564432) if h == 2 else UInt32(0xFF3E4A3A)
        )
    )
    # Tapered cloak/tunic + boots + hood/head
    add_cylinder(people, pos, Float32(0.22), Float32(0.18), Float32(0.72), 7, Float32(0.7), 0xFF322C28, False)
    add_cylinder(people, pos + Vec3(0.0, Float32(0.70), 0.0), Float32(0.24), Float32(0.18), Float32(0.68), 7, Float32(0.7), coat, True)
    add_cylinder(people, pos + Vec3(0.0, Float32(1.38), 0.0), Float32(0.13), Float32(0.11), Float32(0.24), 7, Float32(0.8), 0xFFC8A688, True)
    # Optional dark wool hood/cap
    add_cylinder(people, pos + Vec3(0.0, Float32(1.54), 0.0), Float32(0.14), Float32(0.09), Float32(0.12), 7, Float32(0.8), coat, True)


def build_cliff_headland() -> NativeMesh:
    """High-resolution stratified coastal headland cliff behind the village (screen-LEFT, X > -12)
    with sharp rocky spurs & terraced ledges rising seamlessly into the fortress base at Y=16.2m."""
    var m = MeshBuilder()
    comptime NX = 68
    comptime NZ = 52
    var x0 = Float32(-22.0)
    var x1 = Float32(56.0)
    var z0 = Float32(-90.0)
    var z1 = Float32(28.0)

    var heights = List[Float32](length=(NX + 1) * (NZ + 1), fill=Float32(-5.0))
    for iz in range(NZ + 1):
        var vz = Float32(iz) / Float32(NZ)
        var z = z0 + vz * (z1 - z0)
        for ix in range(NX + 1):
            var ux = Float32(ix) / Float32(NX)
            var x = x0 + ux * (x1 - x0)

            var crag = fbm2d(x * Float32(0.085) + Float32(2.3), z * Float32(0.085) - Float32(1.1), octaves=4)
            var ridge = fbm2d(x * Float32(0.19) - Float32(1.4), z * Float32(0.19) + Float32(0.8), octaves=3)
            var fine = fbm2d(x * Float32(0.32), z * Float32(0.32), octaves=2)

            # 1. Village hillside slope kept cleanly inland behind the generous cobblestone quay plaza!
            var slope_edge_x = Float32(13.8) - (Float32(24.0) - z) * Float32(0.18)
            var dist_inland = x - slope_edge_x
            var village_h = Float32(-5.0)
            if dist_inland > Float32(0.0):
                village_h = Float32(1.65) + min(Float32(12.2), dist_inland * Float32(0.40)) + (crag - Float32(0.5)) * Float32(1.1)

            # 2. Dramatic craggy coastal castle cliff in the back (Z < -31, X > -12)
            var cliff_z = Float32(-32.0) - z + (crag - Float32(0.5)) * Float32(3.5)
            var cliff_x = x - (Float32(-11.8) + Float32(3.2) * (crag - Float32(0.5)) + Float32(1.6) * (ridge - Float32(0.5)))
            var castle_h = Float32(-5.0)
            if cliff_z > Float32(-6.0) and cliff_x > Float32(-5.5):
                var fz = max(Float32(0.0), min(Float32(1.0), (cliff_z + Float32(3.5)) / Float32(14.5)))
                var fx = max(Float32(0.0), min(Float32(1.0), (cliff_x + Float32(2.5)) / Float32(8.0)))
                var s_z = fz * fz * (Float32(3.0) - Float32(2.0) * fz)
                var s_x = fx * fx * (Float32(3.0) - Float32(2.0) * fx)
                var plateau = s_z * s_x
                # Stratified rocky cliff ledges & buttress ribs along the escarpment!
                var raw_h = plateau * Float32(22.8)
                var strata_step = sin(raw_h * Float32(1.15)) * Float32(0.44) * (Float32(1.0) - plateau) * plateau * Float32(4.0)
                var rough_face = (Float32(1.0) - plateau) * plateau * Float32(4.0) * (crag - Float32(0.42)) * Float32(4.5)
                castle_h = Float32(-4.8) + raw_h + rough_face + strata_step + (fine - Float32(0.5)) * Float32(0.95)

            # Flatten castle wall footprint cleanly at Y=17.35 (just below cobbled Bailey floor at Y=17.60!)
            if z < Float32(-47.0) and z > Float32(-68.5) and x > Float32(-9.5) and x < Float32(52.0):
                castle_h = Float32(17.35)

            var h = max(village_h, castle_h)

            # Sculpt clean architectural terraces beneath every walkable plaza, street & staircase
            # so cliff rock never pokes through cobblestone floors or stairs!
            # 1) Market Square terrace (X=16.5..36.0, Z=4.0..26.5 -> floor at Y=4.20)
            if x >= Float32(16.2) and x <= Float32(36.8) and z >= Float32(3.5) and z <= Float32(27.0):
                h = min(h, Float32(3.92))
            # 2) Wide Market Staircase cutout (X=11.0..18.2, Z=11.5..18.5 -> 1.65 -> 4.20)
            if x >= Float32(11.0) and x <= Float32(18.5) and z >= Float32(11.2) and z <= Float32(18.8):
                var t_ms = max(Float32(0.0), min(Float32(1.0), (x - Float32(12.2)) / Float32(5.4)))
                h = min(h, Float32(1.40) + t_ms * Float32(2.50))
            # 3) Stepped Grande Rue corridor (Z=-30.5..5.8 -> floor rises 4.20 -> 11.60)
            if z >= Float32(-30.5) and z <= Float32(5.8):
                var t_gr = max(Float32(0.0), min(Float32(1.0), (Float32(5.2) - z) / Float32(34.7)))
                var gr_cx = Float32(22.5) - t_gr * Float32(6.3)
                if abs(x - gr_cx) <= Float32(3.8):
                    h = min(h, Float32(3.85) + t_gr * Float32(7.35))
            # 4) St. Jude's Chapel Terrace (X=7.0..17.5, Z=-28.5..-16.5 -> floor at Y=9.40)
            if x >= Float32(7.0) and x <= Float32(17.5) and z >= Float32(-28.5) and z <= Float32(-16.5):
                h = min(h, Float32(9.05))
            # 5) Switchback Staircase & Barbican Gatehouse approach (Z=-48.0..-29.0)
            if x >= Float32(12.2) and x <= Float32(26.2) and z >= Float32(-48.0) and z <= Float32(-29.0):
                var t_sw = max(Float32(0.0), min(Float32(1.0), (Float32(-29.5) - z) / Float32(17.3)))
                h = min(h, Float32(11.20) + t_sw * Float32(6.05))
            # 6) Castle Inner Bailey & Gatehouse passage (Z=-68.5..-47.0 -> floor at Y=17.60)
            if x >= Float32(-6.0) and x <= Float32(45.5) and z >= Float32(-68.5) and z <= Float32(-47.0):
                h = min(h, Float32(17.32))

            heights[iz * (NX + 1) + ix] = h

    var start = m.mesh.vertex_count()
    for iz in range(NZ + 1):
        var vz = Float32(iz) / Float32(NZ)
        var z = z0 + vz * (z1 - z0)
        for ix in range(NX + 1):
            var ux = Float32(ix) / Float32(NX)
            var x = x0 + ux * (x1 - x0)
            var y = heights[iz * (NX + 1) + ix]
            var hx0 = heights[iz * (NX + 1) + max(0, ix - 1)]
            var hx1 = heights[iz * (NX + 1) + min(NX, ix + 1)]
            var hz0 = heights[max(0, iz - 1) * (NX + 1) + ix]
            var hz1 = heights[min(NZ, iz + 1) * (NX + 1) + ix]
            var dx = (x1 - x0) / Float32(NX)
            var dz = (z1 - z0) / Float32(NZ)
            var n = Vec3((hx0 - hx1) / (Float32(2.0) * dx), Float32(1.0), (hz0 - hz1) / (Float32(2.0) * dz)).normalized()

            var col = UInt32(0xFFD0D6D0)
            if y < Float32(1.1):
                col = 0xFF4E5654  # wet dark intertidal sea rock
            elif n.y > Float32(0.66) and y > Float32(3.5):
                col = 0xFF7E8E6E  # coastal olive grass & heather on cliff ledges
            # Slope-aware UVs: horizontal rock strata on steep cliffs (no stretched vertical stripes!)
            var uv_u = (x + z * Float32(0.5)) * Float32(0.09) if n.y < Float32(0.72) else x * Float32(0.10)
            var uv_v = y * Float32(0.13) if n.y < Float32(0.72) else z * Float32(0.10)
            _ = m.add_vertex(Vec3(x, y, z), n, uv_u, uv_v, col)

    for iz in range(NZ):
        for ix in range(NX):
            var idx0 = iz * (NX + 1) + ix
            var idx1 = idx0 + 1
            var idx2 = idx0 + (NX + 1) + 1
            var idx3 = idx0 + (NX + 1)
            # Skip deep underwater flat skirt quads so ZERO rectangular terrain seam shows through water!
            if (
                heights[idx0] < Float32(-2.2)
                and heights[idx1] < Float32(-2.2)
                and heights[idx2] < Float32(-2.2)
                and heights[idx3] < Float32(-2.2)
            ):
                continue
            m.add_quad(start + idx0, start + idx3, start + idx2, start + idx1)
    return m^.finish()


def build_distant_headland() -> NativeMesh:
    """Craggy flat-topped misty sea-cliff headland receding smoothly into the distant right bay."""
    var m = MeshBuilder()
    comptime NX = 36
    comptime NZ = 20
    var x0 = Float32(-60.0)
    var x1 = Float32(4.0)
    var z0 = Float32(-156.0)
    var z1 = Float32(-94.0)
    var heights = List[Float32](length=(NX + 1) * (NZ + 1), fill=Float32(-5.0))
    for iz in range(NZ + 1):
        var vz = Float32(iz) / Float32(NZ)
        var z = z0 + vz * (z1 - z0)
        for ix in range(NX + 1):
            var ux = Float32(ix) / Float32(NX)
            var x = x0 + ux * (x1 - x0)
            var crag = fbm2d(x * Float32(0.08) + Float32(1.7), z * Float32(0.08), octaves=4)
            var fx = max(Float32(0.0), min(Float32(1.0), (ux - Float32(0.34) + (crag - Float32(0.5)) * Float32(0.08)) / Float32(0.13)))
            var sx = fx * fx * (Float32(3.0) - Float32(2.0) * fx)
            var fz = sin(vz * Float32(3.14159))
            var sz = min(Float32(1.0), fz * Float32(1.75))
            var plateau = sx * sz
            heights[iz * (NX + 1) + ix] = Float32(-5.0) + plateau * (Float32(21.5) + (crag - Float32(0.5)) * Float32(4.2))

    var start = m.mesh.vertex_count()
    for iz in range(NZ + 1):
        var vz = Float32(iz) / Float32(NZ)
        var z = z0 + vz * (z1 - z0)
        for ix in range(NX + 1):
            var ux = Float32(ix) / Float32(NX)
            var x = x0 + ux * (x1 - x0)
            var y = heights[iz * (NX + 1) + ix]
            var hx0 = heights[iz * (NX + 1) + max(0, ix - 1)]
            var hx1 = heights[iz * (NX + 1) + min(NX, ix + 1)]
            var hz0 = heights[max(0, iz - 1) * (NX + 1) + ix]
            var hz1 = heights[min(NZ, iz + 1) * (NX + 1) + ix]
            var dx = (x1 - x0) / Float32(NX)
            var dz = (z1 - z0) / Float32(NZ)
            var n = Vec3((hx0 - hx1) / (Float32(2.0) * dx), Float32(1.0), (hz0 - hz1) / (Float32(2.0) * dz)).normalized()
            var uv_u = (x + z * Float32(0.4)) * Float32(0.06)
            var uv_v = y * Float32(0.10) if n.y < Float32(0.70) else z * Float32(0.06)
            _ = m.add_vertex(Vec3(x, y, z), n, uv_u, uv_v, 0xFFC2CED8)
    for iz in range(NZ):
        for ix in range(NX):
            var idx0 = iz * (NX + 1) + ix
            var idx1 = idx0 + 1
            var idx2 = idx0 + (NX + 1) + 1
            var idx3 = idx0 + (NX + 1)
            # Skip deep underwater flat skirt quads so ZERO rectangular terrain seam shows through water!
            if (
                heights[idx0] < Float32(-2.2)
                and heights[idx1] < Float32(-2.2)
                and heights[idx2] < Float32(-2.2)
                and heights[idx3] < Float32(-2.2)
            ):
                continue
            m.add_quad(start + idx0, start + idx3, start + idx2, start + idx1)
    return m^.finish()


def build_castle_fortress() -> NativeMesh:
    """Builds the sweeping cliffside limestone fortress spanning the upper-left-to-center skyline
    at Y=17.6m with battered plinth, vertical buttresses, 5 varied watchtowers, lower outer bailey
    rampart, and monumental multi-tiered seaward Keep dominating the right cliff edge."""
    var m = MeshBuilder()
    var base_y = Float32(17.6)
    var wall_z = Float32(-54.5)
    var wall_h = Float32(6.4)

    # 1. Battered sloped plinth & sweeping curtain wall spanning X = -7..+52 with an OPEN 4.4m
    #    walkable Castle Gatehouse archway passage at X = 13.3..17.7 (Z = -54.5)!
    # Seaward/Right section: X = -7.0..+13.3 (center = +3.15, width = 20.3)
    add_box_rot(m, Vec3(Float32(3.15), base_y - Float32(1.4), wall_z + Float32(0.35)), Vec3(Float32(20.4), Float32(4.6), Float32(4.2)), Float32(-3.5), Float32(0.22), 0xFFD0D4D6)
    add_box_rot(m, Vec3(Float32(3.15), base_y + wall_h * Float32(0.5), wall_z), Vec3(Float32(20.3), wall_h, Float32(3.2)), Float32(-3.5), Float32(0.24), 0xFFE2E5E7)
    # Inland/Left section: X = +17.7..+52.0 (center = +34.85, width = 34.3)
    add_box_rot(m, Vec3(Float32(34.85), base_y - Float32(1.4), wall_z + Float32(0.35)), Vec3(Float32(34.4), Float32(4.6), Float32(4.2)), Float32(-3.5), Float32(0.22), 0xFFD0D4D6)
    add_box_rot(m, Vec3(Float32(34.85), base_y + wall_h * Float32(0.5), wall_z), Vec3(Float32(34.3), wall_h, Float32(3.2)), Float32(-3.5), Float32(0.24), 0xFFE2E5E7)
    # Overhead stone arch lintel bridging OVER the open gatehouse passage (clear headroom = 4.4m!)
    add_box_rot(m, Vec3(Float32(15.5), base_y + Float32(5.4), wall_z), Vec3(Float32(4.8), Float32(2.0), Float32(3.4)), Float32(-3.5), Float32(0.26), 0xFFE4E8EA)
    add_box_rot(m, Vec3(Float32(22.0), base_y + wall_h + Float32(0.15), wall_z + Float32(0.22)), Vec3(Float32(58.8), Float32(0.48), Float32(3.55)), Float32(-3.5), Float32(0.28), 0xFFD6DADC)
    for i in range(38):
        var mx = Float32(49.5) - Float32(i) * Float32(1.48)
        var mz = wall_z - (Float32(22.0) - mx) * Float32(0.061)
        add_box_rot(m, Vec3(mx, base_y + wall_h + Float32(0.88), mz + Float32(1.42)), Vec3(Float32(0.86), Float32(1.15), Float32(0.62)), Float32(-3.5), Float32(0.35), 0xFFE8EBED)
        if (i % 4) == 1 and (mx < Float32(12.5) or mx > Float32(18.5)):
            add_box_rot(m, Vec3(mx, base_y + wall_h * Float32(0.42) - Float32(1.0), mz + Float32(1.65)), Vec3(Float32(1.18), wall_h + Float32(2.4), Float32(1.08)), Float32(-3.5), Float32(0.28), 0xFFDADEE0)

    # 2. Lower stepped outer bailey wall with open gateway gap at X = 12..19 for the switchback approach!
    add_box_rot(m, Vec3(Float32(5.5), base_y - Float32(2.8), wall_z + Float32(6.6)), Vec3(Float32(12.0), Float32(4.4), Float32(2.2)), Float32(-5.0), Float32(0.26), 0xFFD2D6D8)
    add_box_rot(m, Vec3(Float32(28.0), base_y - Float32(2.8), wall_z + Float32(6.6)), Vec3(Float32(16.0), Float32(4.4), Float32(2.2)), Float32(-5.0), Float32(0.26), 0xFFD2D6D8)
    for i in range(20):
        var mx = Float32(34.0) - Float32(i) * Float32(1.65)
        if mx > Float32(11.8) and mx < Float32(19.6):
            continue
        var mz = wall_z + Float32(6.6) - (Float32(18.0) - mx) * Float32(0.087)
        add_box_rot(m, Vec3(mx, base_y - Float32(0.2), mz + Float32(0.8)), Vec3(Float32(0.82), Float32(0.95), Float32(0.55)), Float32(-5.0), Float32(0.35), 0xFFDCE0E2)

    # 3. 5 Distinct Varied-Height Watchtowers spaced organically across the sweeping curtain wall!
    var tower_xs = List[Float32]()
    var tower_hs = List[Float32]()
    var tower_rs = List[Float32]()
    tower_xs.append(Float32(44.0)); tower_hs.append(Float32(8.8)); tower_rs.append(Float32(2.60))
    tower_xs.append(Float32(31.5)); tower_hs.append(Float32(9.6)); tower_rs.append(Float32(2.75))
    tower_xs.append(Float32(19.8)); tower_hs.append(Float32(7.8)); tower_rs.append(Float32(2.35))
    tower_xs.append(Float32(10.2)); tower_hs.append(Float32(9.0)); tower_rs.append(Float32(2.55))
    tower_xs.append(Float32(1.0));  tower_hs.append(Float32(7.6)); tower_rs.append(Float32(2.25))

    for ti in range(len(tower_xs)):
        var tx = tower_xs[ti]
        var tz = wall_z - (Float32(22.0) - tx) * Float32(0.061) + Float32(1.05)
        var th = tower_hs[ti]
        var tr = tower_rs[ti]
        var segs = 14 if (ti != 3) else 8
        add_cylinder(m, Vec3(tx, base_y - Float32(3.2), tz), tr * Float32(1.08), tr, th + Float32(3.2), segs, Float32(0.26), 0xFFE4E7E9)
        add_cylinder(m, Vec3(tx, base_y + th - Float32(0.25), tz), tr * Float32(1.14), tr * Float32(1.14), Float32(0.55), segs, Float32(0.30), 0xFFD6DADC)
        for k in range(8):
            var a = Float32(k) * TAU / Float32(8.0)
            var mp = Vec3(tx + cos(a) * (tr * Float32(0.98)), base_y + th + Float32(0.75), tz + sin(a) * (tr * Float32(0.98)))
            add_box_rot(m, mp, Vec3(Float32(0.72), Float32(0.98), Float32(0.56)), Float32(k) * Float32(45.0), Float32(0.35), 0xFFECEFF1)

    # 4. Monumental Multi-Tiered Square Seaward Keep at the cliff edge (X=-6.0, Z=-53.2)!
    var kx = Float32(-6.0)
    var kz = Float32(-53.2)
    var kh = Float32(12.8)
    # Battered stone foundation skirt
    add_box_rot(m, Vec3(kx, base_y - Float32(1.6), kz), Vec3(Float32(8.6), Float32(5.2), Float32(8.2)), Float32(-6.0), Float32(0.20), 0xFFD2D4D2)
    # Main Keep shaft
    add_box_rot(m, Vec3(kx, base_y + kh * Float32(0.5), kz), Vec3(Float32(7.4), kh, Float32(7.0)), Float32(-6.0), Float32(0.22), 0xFFE6E8E8)
    # 4 Corner stone pilasters / buttresses + upper bartizan turrets
    for ix in range(2):
        for iz in range(2):
            var cx = Float32(-3.45) if ix == 0 else Float32(3.45)
            var cz = Float32(-3.25) if iz == 0 else Float32(3.25)
            var bp = Vec3(kx, base_y + kh * Float32(0.5), kz) + _rot_y(Vec3(cx, Float32(0.0), cz), Float32(-6.0) * DEG)
            add_box_rot(m, bp, Vec3(Float32(1.45), kh + Float32(0.4), Float32(1.45)), Float32(-6.0), Float32(0.26), 0xFFDCDEE0)
            var tp = Vec3(kx, base_y + kh + Float32(1.45), kz) + _rot_y(Vec3(cx, Float32(0.0), cz), Float32(-6.0) * DEG)
            add_box_rot(m, tp, Vec3(Float32(1.85), Float32(2.6), Float32(1.85)), Float32(-6.0), Float32(0.30), 0xFFECEEEE)
    # Corbeled crown cornice + crenellations
    add_box_rot(m, Vec3(kx, base_y + kh + Float32(0.25), kz), Vec3(Float32(8.1), Float32(0.65), Float32(7.7)), Float32(-6.0), Float32(0.26), 0xFFD8DADA)
    for side in range(4):
        for k in range(3):
            var t = Float32(-1.6) + Float32(k) * Float32(1.6)
            var local = Vec3(t, Float32(0.0), Float32(3.45)) if side == 0 else (
                Vec3(t, Float32(0.0), Float32(-3.45)) if side == 1 else (
                    Vec3(Float32(3.65), Float32(0.0), t) if side == 2 else Vec3(Float32(-3.65), Float32(0.0), t)
                )
            )
            var mp = Vec3(kx, base_y + kh + Float32(0.95), kz) + _rot_y(local, Float32(-6.0) * DEG)
            add_box_rot(m, mp, Vec3(Float32(0.92), Float32(1.08), Float32(0.64)), Float32(-6.0), Float32(0.35), 0xFFECEEEE)

    # Inner elevated Donjon spire peeking behind the curtain wall for rich layered castle skyline!
    add_box_rot(m, Vec3(Float32(-1.5), base_y + Float32(5.2), Float32(-59.5)), Vec3(Float32(6.0), Float32(11.0), Float32(5.6)), Float32(-4.0), Float32(0.24), 0xFFDEDFE0)

    # 5. Rear North & East Curtain Walls + Corner Watchtowers enclosing the Inner Bailey Courtyard on all 4 sides!
    # Rear North Wall (X = -5.5..+44.5, Z = -68.2)
    add_box_rot(m, Vec3(Float32(19.5), base_y + Float32(3.4), Float32(-68.2)), Vec3(Float32(50.5), Float32(6.8), Float32(2.6)), Float32(0.0), Float32(0.24), 0xFFDCDFE2)
    for i in range(28):
        var mx = Float32(-4.2) + Float32(i) * Float32(1.75)
        add_box_rot(m, Vec3(mx, base_y + Float32(7.3), Float32(-68.2)), Vec3(Float32(0.92), Float32(1.10), Float32(0.75)), Float32(0.0), Float32(0.35), 0xFFE6EAEB)
    # East Side Enclosure Wall (X = +44.2, Z = -68.2..-53.0)
    add_box_rot(m, Vec3(Float32(44.2), base_y + Float32(3.4), Float32(-60.8)), Vec3(Float32(2.6), Float32(6.8), Float32(16.0)), Float32(0.0), Float32(0.24), 0xFFDCDFE2)
    # West Seaward Side Enclosure Wall behind Great Keep (X = -5.5, Z = -68.2..-56.0)
    add_box_rot(m, Vec3(Float32(-5.5), base_y + Float32(3.4), Float32(-62.2)), Vec3(Float32(2.6), Float32(6.8), Float32(13.0)), Float32(0.0), Float32(0.24), 0xFFDCDFE2)
    # 2 Rear Corner Watchtowers (NW & NE) framing the bailey skyline!
    add_cylinder(m, Vec3(Float32(-5.2), base_y - Float32(2.0), Float32(-68.0)), Float32(2.7), Float32(2.5), Float32(11.6), 12, Float32(0.26), 0xFFE2E5E7)
    add_cylinder(m, Vec3(Float32(44.2), base_y - Float32(2.0), Float32(-68.0)), Float32(2.7), Float32(2.5), Float32(11.6), 12, Float32(0.26), 0xFFE2E5E7)
    add_cylinder(m, Vec3(Float32(15.5), base_y - Float32(2.0), Float32(-68.2)), Float32(2.6), Float32(2.4), Float32(11.2), 12, Float32(0.26), 0xFFE0E4E6)

    return m^.finish()
