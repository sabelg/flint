"""Parametric 3D Mechanical CAD & Cutaway Primitives (`flint.procedural.cad_kit`).

100% Pure Mojo 1.2 adaptation of Engine A mechanical CAD primitives and color-lock guardrails
from *Aaryan1524/Visualize* (MIT License):
  - Strict 4-token monochrome clay structural palette (`clayLight`, `clayMid`, `clayDark`, `graphite`)
    + 5 saturated focus/force accent tokens (`orange`, `cobalt`, `ember`, `teal`, `gold`).
  - `extract_hard_edges`: dihedral-angle crease/silhouette edge extractor (`EdgesGeometry` equivalent).
  - 11 parametric mechanical primitives returning `CadPart` (`NativeMesh` + hard edges + bounds):
    `cad_cutaway_cylinder`, `cad_blade_ring`, `cad_combustor_ring`, `cad_shaft`, `cad_pipe_elbow`,
    `cad_helical_spring`, `cad_spur_gear`, `cad_piston_plunger`, `cad_flow_ribbon`,
    `cad_box_plate`, `cad_base_mount`.
"""
from std.collections import Dict, List
from std.math import abs, cos, max, min, sin, sqrt

from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.dxf import DxfDocument

comptime _PI: Float32 = 3.14159265
comptime _TAU: Float32 = 6.28318530


# ---------------------------------------------------------------------------
# Color Lock Palette Tokens
# ---------------------------------------------------------------------------

def cad_is_structural_token(token: String) -> Bool:
    return (
        token == "clayLight"
        or token == "clayMid"
        or token == "clayDark"
        or token == "graphite"
    )


def cad_is_accent_token(token: String) -> Bool:
    return (
        token == "orange"
        or token == "cobalt"
        or token == "ember"
        or token == "teal"
        or token == "gold"
    )


def cad_token_rgb(token: String, dark_mode: Bool = False) -> Vec3:
    """Maps Visualize palette tokens to linear RGB (adapting monochrome clay for Light/Dark Studio)."""
    if token == "clayLight":
        return Vec3(0.42, 0.44, 0.48) if dark_mode else Vec3(0.86, 0.85, 0.82)
    if token == "clayMid":
        return Vec3(0.30, 0.32, 0.36) if dark_mode else Vec3(0.70, 0.69, 0.66)
    if token == "clayDark":
        return Vec3(0.20, 0.22, 0.26) if dark_mode else Vec3(0.50, 0.49, 0.47)
    if token == "graphite":
        return Vec3(0.14, 0.15, 0.18) if dark_mode else Vec3(0.24, 0.25, 0.27)
    if token == "orange":
        return Vec3(0.95, 0.46, 0.14)
    if token == "cobalt":
        return Vec3(0.20, 0.56, 0.96)
    if token == "ember":
        return Vec3(0.96, 0.26, 0.14)
    if token == "teal":
        return Vec3(0.14, 0.78, 0.72)
    if token == "gold":
        return Vec3(0.94, 0.76, 0.22)
    return Vec3(0.70, 0.69, 0.66)


def _pack_rgb(c: Vec3) -> UInt32:
    var r = Int(max(Float32(0.0), min(Float32(1.0), c.x)) * Float32(255.0) + Float32(0.5))
    var g = Int(max(Float32(0.0), min(Float32(1.0), c.y)) * Float32(255.0) + Float32(0.5))
    var b = Int(max(Float32(0.0), min(Float32(1.0), c.z)) * Float32(255.0) + Float32(0.5))
    return UInt32(0xFF000000) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(b)


# ---------------------------------------------------------------------------
# CAD Part & Crease Edge Structures
# ---------------------------------------------------------------------------

@fieldwise_init
struct CadEdgeSegment(Copyable, ImplicitlyCopyable, Movable):
    var a: Vec3
    var b: Vec3


struct CadPart(Copyable, Movable):
    var id: String
    var label: String
    var color_token: String
    var is_force: Bool
    var mesh: NativeMesh
    var edges: List[CadEdgeSegment]
    var bounds_min: Vec3
    var bounds_max: Vec3

    def __init__(
        out self,
        id: String = "part",
        label: String = "Part",
        color_token: String = "clayMid",
        is_force: Bool = False,
    ):
        self.id = id
        self.label = label
        self.color_token = color_token
        self.is_force = is_force
        self.mesh = NativeMesh()
        self.mesh.name = id
        self.mesh.material_name = color_token
        self.mesh.base_color = _pack_rgb(cad_token_rgb(color_token, False))
        self.mesh.roughness = Float32(0.78) if not is_force else Float32(0.35)
        self.edges = List[CadEdgeSegment]()
        self.bounds_min = Vec3()
        self.bounds_max = Vec3()

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.label = copy.label
        self.color_token = copy.color_token
        self.is_force = copy.is_force
        self.mesh = copy.mesh.copy()
        self.edges = copy.edges.copy()
        self.bounds_min = copy.bounds_min
        self.bounds_max = copy.bounds_max


def _push_vert(mut m: NativeMesh, p: Vec3, n: Vec3, u: Float32 = 0.0, v: Float32 = 0.0) -> Int:
    var idx = len(m.positions) // 3
    m.positions.append(p.x)
    m.positions.append(p.y)
    m.positions.append(p.z)
    var nn = n.normalized()
    if nn.length_squared() < Float32(1e-8):
        nn = Vec3(0.0, 1.0, 0.0)
    m.normals.append(nn.x)
    m.normals.append(nn.y)
    m.normals.append(nn.z)
    m.texcoords.append(u)
    m.texcoords.append(v)
    return idx


def _push_tri(mut m: NativeMesh, i0: Int, i1: Int, i2: Int):
    m.indices.append(i0)
    m.indices.append(i1)
    m.indices.append(i2)


def _push_quad(mut m: NativeMesh, p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3):
    var n = (p1 - p0).cross(p2 - p0)
    if n.length_squared() < Float32(1e-12):
        return
    var i0 = _push_vert(m, p0, n, Float32(0.0), Float32(0.0))
    var i1 = _push_vert(m, p1, n, Float32(1.0), Float32(0.0))
    var i2 = _push_vert(m, p2, n, Float32(1.0), Float32(1.0))
    var i3 = _push_vert(m, p3, n, Float32(0.0), Float32(1.0))
    _push_tri(m, i0, i1, i2)
    _push_tri(m, i0, i2, i3)


def _vert_pos(m: NativeMesh, idx: Int) -> Vec3:
    var o = idx * 3
    return Vec3(m.positions[o], m.positions[o + 1], m.positions[o + 2])


def _pos_key(p: Vec3) -> UInt64:
    """Quantizes vertex position to 0.5mm grid so split-normal CAD edges weld cleanly."""
    var ix = Int(p.x * Float32(2000.0) + (Float32(0.5) if p.x >= Float32(0.0) else Float32(-0.5))) + 1048576
    var iy = Int(p.y * Float32(2000.0) + (Float32(0.5) if p.y >= Float32(0.0) else Float32(-0.5))) + 1048576
    var iz = Int(p.z * Float32(2000.0) + (Float32(0.5) if p.z >= Float32(0.0) else Float32(-0.5))) + 1048576
    return (UInt64(ix & 0x1FFFFF) << 42) | (UInt64(iy & 0x1FFFFF) << 21) | UInt64(iz & 0x1FFFFF)


def _edge_key(ka: UInt64, kb: UInt64) -> UInt64:
    var lo = ka if ka < kb else kb
    var hi = kb if ka < kb else ka
    return (lo * UInt64(0x9E3779B97F4A7C15)) ^ (hi * UInt64(0xBF58476D1CE4E5B9))


def extract_hard_edges(mesh: NativeMesh, threshold_deg: Float32 = 28.0) -> List[CadEdgeSegment]:
    """Extracts crisp CAD crease & open-boundary edges (Pure-Mojo `EdgesGeometry` equivalent)."""
    var cos_thresh = cos(threshold_deg * _PI / Float32(180.0))
    var n_tris = len(mesh.indices) // 3
    var edge_map = Dict[UInt64, Int]()
    var normals = List[Vec3]()
    var seg_a = List[Vec3]()
    var seg_b = List[Vec3]()
    var counts = List[Int]()
    var keep = List[Bool]()

    for ti in range(n_tris):
        var a = _vert_pos(mesh, mesh.indices[ti * 3])
        var b = _vert_pos(mesh, mesh.indices[ti * 3 + 1])
        var c = _vert_pos(mesh, mesh.indices[ti * 3 + 2])
        var face_n = (b - a).cross(c - a)
        var fl = face_n.length()
        if fl < Float32(1e-8):
            continue
        face_n = face_n * (Float32(1.0) / fl)

        var ka = _pos_key(a)
        var kb = _pos_key(b)
        var kc = _pos_key(c)

        var pts_0 = [a, b, c]
        var pts_1 = [b, c, a]
        var keys_0 = [ka, kb, kc]
        var keys_1 = [kb, kc, ka]

        for ei in range(3):
            var ek = _edge_key(keys_0[ei], keys_1[ei])
            var existing = edge_map.get(ek)
            if existing:
                var slot = existing.value()
                counts[slot] += 1
                if normals[slot].dot(face_n) < cos_thresh:
                    keep[slot] = True
            else:
                var slot = len(normals)
                edge_map[ek] = slot
                normals.append(face_n)
                seg_a.append(pts_0[ei])
                seg_b.append(pts_1[ei])
                counts.append(1)
                keep.append(False)

    var out = List[CadEdgeSegment]()
    for i in range(len(normals)):
        if counts[i] == 1 or keep[i]:
            out.append(CadEdgeSegment(seg_a[i], seg_b[i]))
    return out^


def _finalize_part(mut part: CadPart, crease_deg: Float32 = 28.0):
    var n_v = len(part.mesh.positions) // 3
    if n_v > 0:
        var bmin = _vert_pos(part.mesh, 0)
        var bmax = bmin
        for i in range(1, n_v):
            var p = _vert_pos(part.mesh, i)
            bmin = Vec3(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
            bmax = Vec3(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))
        part.bounds_min = bmin
        part.bounds_max = bmax
    part.edges = extract_hard_edges(part.mesh, crease_deg)


def _basis_for_axis(axis: Vec3) -> Tuple[Vec3, Vec3, Vec3]:
    var ax = axis.normalized()
    if ax.length_squared() < Float32(1e-8):
        ax = Vec3(1.0, 0.0, 0.0)
    var ref_v = Vec3(0.0, 1.0, 0.0) if abs(ax.y) < Float32(0.9) else Vec3(0.0, 0.0, 1.0)
    var u = ref_v.cross(ax).normalized()
    var v = ax.cross(u).normalized()
    return (ax, u, v)


# ---------------------------------------------------------------------------
# 11 Parametric Mechanical CAD & Cutaway Primitives
# ---------------------------------------------------------------------------

@always_inline
def _cyl_pt(center: Vec3, ax: Vec3, u: Vec3, v: Vec3, rad: Float32, ang: Float32, x_off: Float32) -> Vec3:
    return center + ax * x_off + (u * cos(ang) + v * sin(ang)) * rad


def cad_cutaway_cylinder(
    id: String,
    label: String,
    outer_r: Float32,
    inner_r: Float32,
    length: Float32,
    cutaway_start_deg: Float32 = 35.0,
    cutaway_sweep_deg: Float32 = 250.0,
    segs: Int = 28,
    center: Vec3 = Vec3(),
    axis: Vec3 = Vec3(1.0, 0.0, 0.0),
    color_token: String = "clayLight",
    is_force: Bool = False,
) -> CadPart:
    """Hollow cylindrical housing with exact radial cutaway section walls."""
    var part = CadPart(id, label, color_token, is_force)
    var b = _basis_for_axis(axis)
    var ax = b[0]; var u = b[1]; var v = b[2]
    var half_l = max(Float32(1e-3), length) * Float32(0.5)
    var r_out = max(Float32(2e-3), outer_r)
    var r_in = max(Float32(1e-3), min(r_out - Float32(1e-3), inner_r))
    var n = max(6, segs)
    var a0 = cutaway_start_deg * _PI / Float32(180.0)
    var sweep = max(Float32(10.0), min(Float32(360.0), cutaway_sweep_deg)) * _PI / Float32(180.0)

    for i in range(n):
        var t0 = a0 + sweep * (Float32(i) / Float32(n))
        var t1 = a0 + sweep * (Float32(i + 1) / Float32(n))
        var o00 = _cyl_pt(center, ax, u, v, r_out, t0, -half_l); var o10 = _cyl_pt(center, ax, u, v, r_out, t1, -half_l)
        var o01 = _cyl_pt(center, ax, u, v, r_out, t0, half_l);  var o11 = _cyl_pt(center, ax, u, v, r_out, t1, half_l)
        var i00 = _cyl_pt(center, ax, u, v, r_in, t0, -half_l);  var i10 = _cyl_pt(center, ax, u, v, r_in, t1, -half_l)
        var i01 = _cyl_pt(center, ax, u, v, r_in, t0, half_l);   var i11 = _cyl_pt(center, ax, u, v, r_in, t1, half_l)
        # Outer wall, inner wall, front annulus, back annulus
        _push_quad(part.mesh, o00, o01, o11, o10)
        _push_quad(part.mesh, i00, i10, i11, i01)
        _push_quad(part.mesh, i00, o00, o10, i10)
        _push_quad(part.mesh, o01, i01, i11, o11)

    if cutaway_sweep_deg < Float32(359.5):
        # Exact cutaway section caps at a0 and a0 + sweep
        var a1 = a0 + sweep
        _push_quad(part.mesh, _cyl_pt(center, ax, u, v, r_in, a0, -half_l), _cyl_pt(center, ax, u, v, r_in, a0, half_l), _cyl_pt(center, ax, u, v, r_out, a0, half_l), _cyl_pt(center, ax, u, v, r_out, a0, -half_l))
        _push_quad(part.mesh, _cyl_pt(center, ax, u, v, r_out, a1, -half_l), _cyl_pt(center, ax, u, v, r_out, a1, half_l), _cyl_pt(center, ax, u, v, r_in, a1, half_l), _cyl_pt(center, ax, u, v, r_in, a1, -half_l))

    _finalize_part(part)
    return part^


def cad_blade_ring(
    id: String,
    label: String,
    hub_r: Float32,
    tip_r: Float32,
    blade_count: Int = 14,
    chord: Float32 = 0.16,
    pitch_deg: Float32 = 30.0,
    center: Vec3 = Vec3(),
    axis: Vec3 = Vec3(1.0, 0.0, 0.0),
    color_token: String = "clayMid",
) -> CadPart:
    """Radial fan / compressor / turbine rotor with twisted blades."""
    var part = CadPart(id, label, color_token, False)
    var b = _basis_for_axis(axis)
    var ax = b[0]; var u = b[1]; var v = b[2]
    var nb = max(4, blade_count)
    var pitch = pitch_deg * _PI / Float32(180.0)
    var half_c = max(Float32(0.01), chord) * Float32(0.5)
    var thick = max(Float32(0.008), chord * Float32(0.14))

    for bi in range(nb):
        var ang = _TAU * Float32(bi) / Float32(nb)
        var rad_dir = u * cos(ang) + v * sin(ang)
        var tan_dir = u * (-sin(ang)) + v * cos(ang)
        var chord_dir = ax * cos(pitch) + tan_dir * sin(pitch)
        var norm_dir = ax * (-sin(pitch)) + tan_dir * cos(pitch)

        var r0 = center + rad_dir * hub_r
        var r1 = center + rad_dir * tip_r
        var a0 = r0 - chord_dir * half_c + norm_dir * thick
        var b0 = r0 + chord_dir * half_c + norm_dir * thick
        var a1 = r1 - chord_dir * (half_c * Float32(0.85)) + norm_dir * (thick * Float32(0.6))
        var b1 = r1 + chord_dir * (half_c * Float32(0.85)) + norm_dir * (thick * Float32(0.6))

        var c0 = r0 - chord_dir * half_c - norm_dir * thick
        var d0 = r0 + chord_dir * half_c - norm_dir * thick
        var c1 = r1 - chord_dir * (half_c * Float32(0.85)) - norm_dir * (thick * Float32(0.6))
        var d1 = r1 + chord_dir * (half_c * Float32(0.85)) - norm_dir * (thick * Float32(0.6))

        _push_quad(part.mesh, a0, b0, b1, a1)
        _push_quad(part.mesh, d0, c0, c1, d1)
        _push_quad(part.mesh, a0, a1, c1, c0)
        _push_quad(part.mesh, b0, d0, d1, b1)
        _push_quad(part.mesh, a1, b1, d1, c1)

    _finalize_part(part)
    return part^


def cad_combustor_ring(
    id: String,
    label: String,
    inner_r: Float32,
    outer_r: Float32,
    length: Float32,
    center: Vec3 = Vec3(),
    axis: Vec3 = Vec3(1.0, 0.0, 0.0),
    color_token: String = "ember",
    is_force: Bool = True,
) -> CadPart:
    """Annular combustion chamber / luminous flame torus sleeve."""
    return cad_cutaway_cylinder(
        id, label, outer_r, inner_r, length,
        Float32(0.0), Float32(360.0), 24, center, axis, color_token, is_force,
    )


def cad_shaft(
    id: String,
    label: String,
    radius: Float32,
    length: Float32,
    center: Vec3 = Vec3(),
    axis: Vec3 = Vec3(1.0, 0.0, 0.0),
    color_token: String = "graphite",
) -> CadPart:
    """Solid cylindrical drive shaft with end caps."""
    var part = CadPart(id, label, color_token, False)
    var b = _basis_for_axis(axis)
    var ax = b[0]; var u = b[1]; var v = b[2]
    var half_l = max(Float32(1e-3), length) * Float32(0.5)
    var r = max(Float32(1e-3), radius)
    var segs = 16
    var c0 = center - ax * half_l
    var c1 = center + ax * half_l

    for i in range(segs):
        var t0 = _TAU * Float32(i) / Float32(segs)
        var t1 = _TAU * Float32(i + 1) / Float32(segs)
        var d0 = (u * cos(t0) + v * sin(t0)) * r
        var d1 = (u * cos(t1) + v * sin(t1)) * r
        _push_quad(part.mesh, c0 + d0, c1 + d0, c1 + d1, c0 + d1)
        var ia = _push_vert(part.mesh, c0, ax * Float32(-1.0))
        var ib = _push_vert(part.mesh, c0 + d1, ax * Float32(-1.0))
        var ic = _push_vert(part.mesh, c0 + d0, ax * Float32(-1.0))
        _push_tri(part.mesh, ia, ib, ic)
        var ja = _push_vert(part.mesh, c1, ax)
        var jb = _push_vert(part.mesh, c1 + d0, ax)
        var jc = _push_vert(part.mesh, c1 + d1, ax)
        _push_tri(part.mesh, ja, jb, jc)

    _finalize_part(part)
    return part^


@always_inline
def _pipe_ring_pt(center: Vec3, bend_r: Float32, pipe_r: Float32, a_bend: Float32, a_tube: Float32) -> Vec3:
    var r_eff = bend_r + pipe_r * cos(a_tube)
    return center + Vec3(r_eff * cos(a_bend), r_eff * sin(a_bend), pipe_r * sin(a_tube))


def cad_pipe_elbow(
    id: String,
    label: String,
    pipe_r: Float32,
    bend_r: Float32,
    sweep_deg: Float32 = 90.0,
    center: Vec3 = Vec3(),
    color_token: String = "clayDark",
) -> CadPart:
    """Swept 90-deg (or arbitrary angle) circular manifold pipe bend in XY plane."""
    var part = CadPart(id, label, color_token, False)
    var rings = 12
    var segs = 12
    var sweep = sweep_deg * _PI / Float32(180.0)

    for ri in range(rings):
        var b0 = sweep * Float32(ri) / Float32(rings)
        var b1 = sweep * Float32(ri + 1) / Float32(rings)
        for si in range(segs):
            var s0 = _TAU * Float32(si) / Float32(segs)
            var s1 = _TAU * Float32(si + 1) / Float32(segs)
            _push_quad(
                part.mesh,
                _pipe_ring_pt(center, bend_r, pipe_r, b0, s0),
                _pipe_ring_pt(center, bend_r, pipe_r, b1, s0),
                _pipe_ring_pt(center, bend_r, pipe_r, b1, s1),
                _pipe_ring_pt(center, bend_r, pipe_r, b0, s1),
            )

    _finalize_part(part)
    return part^


@always_inline
def _spring_pt(center: Vec3, y0: Float32, height: Float32, turns: Float32, coil_r: Float32, wire_r: Float32, frac: Float32, tube_a: Float32) -> Vec3:
    var ang = frac * turns * _TAU
    var cy = y0 + frac * height
    var r_eff = coil_r + wire_r * cos(tube_a)
    return center + Vec3(r_eff * cos(ang), cy + wire_r * sin(tube_a), r_eff * sin(ang))


def cad_helical_spring(
    id: String,
    label: String,
    coil_r: Float32,
    wire_r: Float32,
    height: Float32,
    turns: Float32 = 4.5,
    center: Vec3 = Vec3(),
    color_token: String = "graphite",
) -> CadPart:
    """Swept helical coil spring aligned along +Y."""
    var part = CadPart(id, label, color_token, False)
    var steps = max(16, Int(turns * Float32(12.0)))
    var segs = 8
    var y0 = -height * Float32(0.5)

    for i in range(steps):
        var f0 = Float32(i) / Float32(steps)
        var f1 = Float32(i + 1) / Float32(steps)
        for si in range(segs):
            var s0 = _TAU * Float32(si) / Float32(segs)
            var s1 = _TAU * Float32(si + 1) / Float32(segs)
            _push_quad(
                part.mesh,
                _spring_pt(center, y0, height, turns, coil_r, wire_r, f0, s0),
                _spring_pt(center, y0, height, turns, coil_r, wire_r, f1, s0),
                _spring_pt(center, y0, height, turns, coil_r, wire_r, f1, s1),
                _spring_pt(center, y0, height, turns, coil_r, wire_r, f0, s1),
            )

    _finalize_part(part)
    return part^


def cad_spur_gear(
    id: String,
    label: String,
    pitch_r: Float32,
    thickness: Float32,
    teeth: Int = 14,
    bore_r: Float32 = 0.08,
    center: Vec3 = Vec3(),
    axis: Vec3 = Vec3(0.0, 0.0, 1.0),
    color_token: String = "clayMid",
) -> CadPart:
    """Toothed mechanical spur gear with center shaft bore."""
    var part = CadPart(id, label, color_token, False)
    var b = _basis_for_axis(axis)
    var ax = b[0]; var u = b[1]; var v = b[2]
    var nt = max(6, teeth)
    var segs = nt * 4
    var half_t = max(Float32(0.01), thickness) * Float32(0.5)
    var tooth_h = pitch_r * Float32(0.14)
    var r_in = max(Float32(0.01), min(pitch_r - tooth_h * Float32(1.5), bore_r))

    for i in range(segs):
        var a0 = _TAU * Float32(i) / Float32(segs)
        var a1 = _TAU * Float32(i + 1) / Float32(segs)
        var p0 = i % 4
        var p1 = (i + 1) % 4
        var r0 = pitch_r + tooth_h if (p0 == 1 or p0 == 2) else pitch_r - tooth_h * Float32(0.6)
        var r1 = pitch_r + tooth_h if (p1 == 1 or p1 == 2) else pitch_r - tooth_h * Float32(0.6)
        var o00 = _cyl_pt(center, ax, u, v, r0, a0, -half_t); var o10 = _cyl_pt(center, ax, u, v, r1, a1, -half_t)
        var o01 = _cyl_pt(center, ax, u, v, r0, a0, half_t);  var o11 = _cyl_pt(center, ax, u, v, r1, a1, half_t)
        var i00 = _cyl_pt(center, ax, u, v, r_in, a0, -half_t); var i10 = _cyl_pt(center, ax, u, v, r_in, a1, -half_t)
        var i01 = _cyl_pt(center, ax, u, v, r_in, a0, half_t);  var i11 = _cyl_pt(center, ax, u, v, r_in, a1, half_t)
        _push_quad(part.mesh, o00, o01, o11, o10)
        _push_quad(part.mesh, i00, i10, i11, i01)
        _push_quad(part.mesh, i00, o00, o10, i10)
        _push_quad(part.mesh, o01, i01, i11, o11)

    _finalize_part(part)
    return part^


def cad_piston_plunger(
    id: String,
    label: String,
    radius: Float32,
    crown_h: Float32,
    rod_len: Float32,
    center: Vec3 = Vec3(),
    axis: Vec3 = Vec3(0.0, 1.0, 0.0),
    color_token: String = "clayLight",
) -> CadPart:
    """Engine piston crown + connecting rod aligned along `axis`."""
    var crown = cad_shaft(id, label, radius, crown_h, center, axis, color_token)
    var ax = axis.normalized()
    var rod_center = center - ax * (crown_h * Float32(0.5) + rod_len * Float32(0.5))
    var rod = cad_shaft(id + "_rod", label, radius * Float32(0.24), rod_len, rod_center, axis, color_token)
    # Merge rod geometry into crown part
    var v_off = len(crown.mesh.positions) // 3
    for i in range(len(rod.mesh.positions)):
        crown.mesh.positions.append(rod.mesh.positions[i])
        crown.mesh.normals.append(rod.mesh.normals[i])
    for i in range(len(rod.mesh.texcoords)):
        crown.mesh.texcoords.append(rod.mesh.texcoords[i])
    for i in range(len(rod.mesh.indices)):
        crown.mesh.indices.append(rod.mesh.indices[i] + v_off)
    _finalize_part(crown)
    return crown^


def cad_flow_ribbon(
    id: String,
    label: String,
    start_pt: Vec3,
    end_pt: Vec3,
    width: Float32 = 0.14,
    wave_amp: Float32 = 0.04,
    color_token: String = "cobalt",
) -> CadPart:
    """Directional airflow / exhaust / fluid stream ribbon (`is_force=True`)."""
    var part = CadPart(id, label, color_token, True)
    var span = end_pt - start_pt
    var b = _basis_for_axis(span)
    var side = b[1] * (width * Float32(0.5))
    var lift = b[2]
    var segs = 16
    for i in range(segs):
        var f0 = Float32(i) / Float32(segs)
        var f1 = Float32(i + 1) / Float32(segs)
        var c0 = start_pt + span * f0 + lift * (sin(f0 * _TAU * Float32(2.0)) * wave_amp)
        var c1 = start_pt + span * f1 + lift * (sin(f1 * _TAU * Float32(2.0)) * wave_amp)
        _push_quad(part.mesh, c0 - side, c1 - side, c1 + side, c0 + side)
    _finalize_part(part)
    return part^


def cad_box_plate(
    id: String,
    label: String,
    half_extents: Vec3,
    center: Vec3 = Vec3(),
    color_token: String = "clayDark",
) -> CadPart:
    """Structural box housing / engine block / mounting plate."""
    var part = CadPart(id, label, color_token, False)
    var hx = half_extents.x; var hy = half_extents.y; var hz = half_extents.z
    var p000 = center + Vec3(-hx, -hy, -hz); var p100 = center + Vec3(hx, -hy, -hz)
    var p010 = center + Vec3(-hx, hy, -hz);  var p110 = center + Vec3(hx, hy, -hz)
    var p001 = center + Vec3(-hx, -hy, hz);  var p101 = center + Vec3(hx, -hy, hz)
    var p011 = center + Vec3(-hx, hy, hz);   var p111 = center + Vec3(hx, hy, hz)
    _push_quad(part.mesh, p001, p101, p111, p011)  # +Z
    _push_quad(part.mesh, p100, p000, p010, p110)  # -Z
    _push_quad(part.mesh, p101, p100, p110, p111)  # +X
    _push_quad(part.mesh, p000, p001, p011, p010)  # -X
    _push_quad(part.mesh, p011, p111, p110, p010)  # +Y
    _push_quad(part.mesh, p000, p100, p101, p001)  # -Y
    _finalize_part(part)
    return part^


def cad_base_mount(
    id: String,
    label: String,
    width: Float32,
    height: Float32,
    depth: Float32,
    center: Vec3 = Vec3(),
    color_token: String = "graphite",
) -> CadPart:
    """Test-stand base pedestal plate."""
    return cad_box_plate(
        id, label, Vec3(width * Float32(0.5), height * Float32(0.5), depth * Float32(0.5)), center, color_token
    )


@fieldwise_init
struct _OrthoProjTri(Copyable, ImplicitlyCopyable, Movable):
    """2D-projected orthographic triangle `(u, v, depth_w)` with precomputed 2D AABB for fast HLR."""

    var u0: Float32
    var v0: Float32
    var w0: Float32
    var u1: Float32
    var v1: Float32
    var w1: Float32
    var u2: Float32
    var v2: Float32
    var w2: Float32
    var min_u: Float32
    var max_u: Float32
    var min_v: Float32
    var max_v: Float32
    var max_w: Float32
    var area2: Float32


@always_inline
def _seg2d_intersect_t(
    ax: Float32,
    ay: Float32,
    bx: Float32,
    by: Float32,
    cx: Float32,
    cy: Float32,
    dx: Float32,
    dy: Float32,
) -> Float32:
    """Returns parameter `t in (1e-4, 1 - 1e-4)` along segment AB where it crosses segment CD, else `-1`."""
    var rx = bx - ax
    var ry = by - ay
    var sx = dx - cx
    var sy = dy - cy
    var denom = rx * sy - ry * sx
    if abs(denom) <= Float32(1e-8):
        return Float32(-1.0)
    var qpx = cx - ax
    var qpy = cy - ay
    var t = (qpx * sy - qpy * sx) / denom
    var u = (qpx * ry - qpy * rx) / denom
    if t > Float32(1e-4) and t < Float32(1.0 - 1e-4) and u >= Float32(-1e-4) and u <= Float32(1.0 + 1e-4):
        return t
    return Float32(-1.0)


struct _OrthoTriGrid(Movable):
    """2D uniform grid spatial index over projected orthographic triangles for near-linear HLR."""

    var min_u: Float32
    var min_v: Float32
    var cell_du: Float32
    var cell_dv: Float32
    var inv_du: Float32
    var inv_dv: Float32
    var nx: Int
    var ny: Int
    var cell_offsets: List[Int]
    var cell_tris: List[Int]

    def __init__(out self, tris: List[_OrthoProjTri], min_u: Float32, max_u: Float32, min_v: Float32, max_v: Float32):
        var n_tris = len(tris)
        if n_tris == 0:
            self.min_u = Float32(0.0)
            self.min_v = Float32(0.0)
            self.cell_du = Float32(1.0)
            self.cell_dv = Float32(1.0)
            self.inv_du = Float32(1.0)
            self.inv_dv = Float32(1.0)
            self.nx = 1
            self.ny = 1
            self.cell_offsets = List[Int](length=2, fill=0)
            self.cell_tris = List[Int]()
            return
        var pad = Float32(1e-4)
        var span_u = max(Float32(1e-4), (max_u - min_u) + pad * Float32(2.0))
        var span_v = max(Float32(1e-4), (max_v - min_v) + pad * Float32(2.0))
        var target = max(4, min(64, Int(sqrt(Float32(n_tris)))))
        var aspect = span_u / span_v
        var gx = max(2, min(64, Int(Float32(target) * sqrt(max(Float32(0.25), min(Float32(4.0), aspect))))))
        var gy = max(2, min(64, Int(Float32(target) / sqrt(max(Float32(0.25), min(Float32(4.0), aspect))))))
        self.min_u = min_u - pad
        self.min_v = min_v - pad
        self.nx = gx
        self.ny = gy
        self.cell_du = span_u / Float32(gx)
        self.cell_dv = span_v / Float32(gy)
        self.inv_du = Float32(gx) / span_u
        self.inv_dv = Float32(gy) / span_v

        var n_cells = gx * gy
        var counts = List[Int](length=n_cells, fill=0)
        var eps = Float32(1e-5)
        for ti in range(n_tris):
            ref tr = tris[ti]
            var x0 = max(0, min(gx - 1, Int((tr.min_u - eps - self.min_u) * self.inv_du)))
            var x1 = max(0, min(gx - 1, Int((tr.max_u + eps - self.min_u) * self.inv_du)))
            var y0 = max(0, min(gy - 1, Int((tr.min_v - eps - self.min_v) * self.inv_dv)))
            var y1 = max(0, min(gy - 1, Int((tr.max_v + eps - self.min_v) * self.inv_dv)))
            for cy in range(y0, y1 + 1):
                var row = cy * gx
                for cx in range(x0, x1 + 1):
                    counts[row + cx] += 1

        self.cell_offsets = List[Int](length=n_cells + 1, fill=0)
        var total = 0
        for ci in range(n_cells):
            self.cell_offsets[ci] = total
            total += counts[ci]
        self.cell_offsets[n_cells] = total

        self.cell_tris = List[Int](length=total, fill=0)
        var cursor = List[Int](capacity=n_cells)
        for ci in range(n_cells):
            cursor.append(self.cell_offsets[ci])

        for ti in range(n_tris):
            ref tr = tris[ti]
            var x0 = max(0, min(gx - 1, Int((tr.min_u - eps - self.min_u) * self.inv_du)))
            var x1 = max(0, min(gx - 1, Int((tr.max_u + eps - self.min_u) * self.inv_du)))
            var y0 = max(0, min(gy - 1, Int((tr.min_v - eps - self.min_v) * self.inv_dv)))
            var y1 = max(0, min(gy - 1, Int((tr.max_v + eps - self.min_v) * self.inv_dv)))
            for cy in range(y0, y1 + 1):
                var row = cy * gx
                for cx in range(x0, x1 + 1):
                    var cidx = row + cx
                    self.cell_tris[cursor[cidx]] = ti
                    cursor[cidx] += 1


@always_inline
def _seg2d_hits_box(
    ax: Float32,
    ay: Float32,
    bx: Float32,
    by: Float32,
    mnx: Float32,
    mny: Float32,
    mxx: Float32,
    mxy: Float32,
) -> Bool:
    """Fast Liang-Barsky slab overlap test between 2D segment AB and axis-aligned cell box."""
    var dx = bx - ax
    var dy = by - ay
    var t0 = Float32(0.0)
    var t1 = Float32(1.0)
    if abs(dx) <= Float32(1e-9):
        if ax < mnx or ax > mxx:
            return False
    else:
        var inv_dx = Float32(1.0) / dx
        var tx0 = (mnx - ax) * inv_dx
        var tx1 = (mxx - ax) * inv_dx
        if tx0 > tx1:
            var tmp = tx0; tx0 = tx1; tx1 = tmp
        t0 = max(t0, tx0)
        t1 = min(t1, tx1)
        if t0 > t1:
            return False
    if abs(dy) <= Float32(1e-9):
        if ay < mny or ay > mxy:
            return False
    else:
        var inv_dy = Float32(1.0) / dy
        var ty0 = (mny - ay) * inv_dy
        var ty1 = (mxy - ay) * inv_dy
        if ty0 > ty1:
            var tmp = ty0; ty0 = ty1; ty1 = tmp
        t0 = max(t0, ty0)
        t1 = min(t1, ty1)
        if t0 > t1:
            return False
    return True


def _point_occluded_by_grid(
    u: Float32,
    v: Float32,
    w: Float32,
    tris: List[_OrthoProjTri],
    grid: _OrthoTriGrid,
    depth_eps: Float32,
) -> Bool:
    """Returns True iff any projected 2D triangle in the containing uniform-grid cell covers `(u, v)`
    at strictly closer depth `w_tri > w + depth_eps`."""
    if len(tris) == 0:
        return False
    var cx = Int((u - grid.min_u) * grid.inv_du)
    var cy = Int((v - grid.min_v) * grid.inv_dv)
    if cx < 0 or cx >= grid.nx or cy < 0 or cy >= grid.ny:
        return False
    var cidx = cy * grid.nx + cx
    var beg = grid.cell_offsets[cidx]
    var end = grid.cell_offsets[cidx + 1]
    for k in range(beg, end):
        ref t = tris[grid.cell_tris[k]]
        if t.max_w <= w + depth_eps:
            continue
        if u < t.min_u - Float32(1e-5) or u > t.max_u + Float32(1e-5) or v < t.min_v - Float32(1e-5) or v > t.max_v + Float32(1e-5):
            continue
        var inv_a = Float32(1.0) / t.area2
        var l0 = ((t.u1 - u) * (t.v2 - v) - (t.v1 - v) * (t.u2 - u)) * inv_a
        var l1 = ((t.u2 - u) * (t.v0 - v) - (t.v2 - v) * (t.u0 - u)) * inv_a
        var l2 = Float32(1.0) - l0 - l1
        if l0 >= Float32(-1e-4) and l1 >= Float32(-1e-4) and l2 >= Float32(-1e-4):
            var w_tri = l0 * t.w0 + l1 * t.w1 + l2 * t.w2
            if w_tri > w + depth_eps:
                return True
    return False


def cad_kit_to_dxf_ortho(
    parts: List[CadPart],
    view_dir: Vec3 = Vec3(0.0, 0.0, 1.0),
    section_plane: Vec3 = Vec3(0.0, 0.0, 0.0),
    section_offset: Float32 = Float32(0.0),
    name: String = "cad_ortho",
) -> DxfDocument:
    """Projects 3D `CadPart` crease edges & optional section-plane cuts into a layered orthographic `DxfDocument`
    with 2D uniform-grid-accelerated triangle hidden-line removal (splitting visible segments onto `OUTLINE` and
    occluded segments onto dashed `HIDDEN`)."""
    var doc = DxfDocument(name, "m")
    doc.ensure_layer("OUTLINE", 7)
    doc.ensure_layer("HIDDEN", 8)
    doc.ensure_layer("SECTION", 1)
    doc.ensure_layer("DIM", 2)
    doc.ensure_layer("ANNOTATIONS", 4)

    var basis = _basis_for_axis(view_dir)
    var bw = basis[0]
    var bu = basis[1]
    var bv = basis[2]

    var has_section = section_plane.length_squared() > Float32(1e-6)
    var sec_n = section_plane.normalized() if has_section else Vec3(0.0, 0.0, 1.0)

    # 1. Pre-project all mesh triangles into orthographic `(u, v, depth_w)` & build 2D uniform grid
    var proj_tris = List[_OrthoProjTri]()
    var w_min_all = Float32(1e30)
    var w_max_all = Float32(-1e30)
    var tri_min_u = Float32(1e30)
    var tri_max_u = Float32(-1e30)
    var tri_min_v = Float32(1e30)
    var tri_max_v = Float32(-1e30)
    for pi in range(len(parts)):
        ref part = parts[pi]
        var n_tris = len(part.mesh.indices) // 3
        for ti in range(n_tris):
            var p0 = _vert_pos(part.mesh, part.mesh.indices[ti * 3])
            var p1 = _vert_pos(part.mesh, part.mesh.indices[ti * 3 + 1])
            var p2 = _vert_pos(part.mesh, part.mesh.indices[ti * 3 + 2])
            var u0 = p0.dot(bu); var v0 = p0.dot(bv); var w0 = p0.dot(bw)
            var u1 = p1.dot(bu); var v1 = p1.dot(bv); var w1 = p1.dot(bw)
            var u2 = p2.dot(bu); var v2 = p2.dot(bv); var w2 = p2.dot(bw)
            w_min_all = min(w_min_all, min(w0, min(w1, w2)))
            w_max_all = max(w_max_all, max(w0, max(w1, w2)))
            var area2 = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
            if abs(area2) <= Float32(1e-8):
                continue
            var t_mn_u = min(u0, min(u1, u2))
            var t_mx_u = max(u0, max(u1, u2))
            var t_mn_v = min(v0, min(v1, v2))
            var t_mx_v = max(v0, max(v1, v2))
            tri_min_u = min(tri_min_u, t_mn_u)
            tri_max_u = max(tri_max_u, t_mx_u)
            tri_min_v = min(tri_min_v, t_mn_v)
            tri_max_v = max(tri_max_v, t_mx_v)
            proj_tris.append(
                _OrthoProjTri(
                    u0, v0, w0, u1, v1, w1, u2, v2, w2,
                    t_mn_u, t_mx_u, t_mn_v, t_mx_v,
                    max(w0, max(w1, w2)),
                    area2,
                )
            )

    var tri_grid = _OrthoTriGrid(proj_tris, tri_min_u, tri_max_u, tri_min_v, tri_max_v)
    var tri_stamp = List[Int](length=len(proj_tris), fill=0)
    var cur_stamp = 0

    var depth_span = max(Float32(1e-3), w_max_all - w_min_all) if w_max_all > w_min_all else Float32(1.0)
    var depth_eps = max(Float32(2e-4), depth_span * Float32(1.5e-3))

    var mnu = Float32(1e30)
    var mnv = Float32(1e30)
    var mxu = Float32(-1e30)
    var mxv = Float32(-1e30)
    var has_pts = False

    # 2. Split every projected crease edge via 2D uniform-grid traversal and classify visible vs HIDDEN
    for pi in range(len(parts)):
        ref part = parts[pi]
        var vis_layer = String("OUTLINE")
        if part.is_force:
            vis_layer = "FORCE"
            doc.ensure_layer(vis_layer, 30)
        for ei in range(len(part.edges)):
            var a = part.edges[ei].a
            var b = part.edges[ei].b
            var ua = a.dot(bu); var va = a.dot(bv); var wa = a.dot(bw)
            var ub = b.dot(bu); var vb = b.dot(bv); var wb = b.dot(bw)
            if (ub - ua) * (ub - ua) + (vb - va) * (vb - va) < Float32(1e-10):
                continue
            mnu = min(mnu, min(ua, ub)); mnv = min(mnv, min(va, vb))
            mxu = max(mxu, max(ua, ub)); mxv = max(mxv, max(va, vb))
            has_pts = True

            var seg_min_u = min(ua, ub); var seg_max_u = max(ua, ub)
            var seg_min_v = min(va, vb); var seg_max_v = max(va, vb)
            var seg_min_w = min(wa, wb)

            var splits = List[Float32](capacity=16)
            splits.append(Float32(0.0))
            splits.append(Float32(1.0))

            if len(proj_tris) > 0:
                cur_stamp += 1
                var eps = Float32(1e-5)
                var gx0 = max(0, min(tri_grid.nx - 1, Int((seg_min_u - eps - tri_grid.min_u) * tri_grid.inv_du)))
                var gx1 = max(0, min(tri_grid.nx - 1, Int((seg_max_u + eps - tri_grid.min_u) * tri_grid.inv_du)))
                var gy0 = max(0, min(tri_grid.ny - 1, Int((seg_min_v - eps - tri_grid.min_v) * tri_grid.inv_dv)))
                var gy1 = max(0, min(tri_grid.ny - 1, Int((seg_max_v + eps - tri_grid.min_v) * tri_grid.inv_dv)))
                for cy in range(gy0, gy1 + 1):
                    var cell_v0 = tri_grid.min_v + Float32(cy) * tri_grid.cell_dv - eps
                    var cell_v1 = cell_v0 + tri_grid.cell_dv + eps * Float32(2.0)
                    var row = cy * tri_grid.nx
                    for cx in range(gx0, gx1 + 1):
                        var cell_u0 = tri_grid.min_u + Float32(cx) * tri_grid.cell_du - eps
                        var cell_u1 = cell_u0 + tri_grid.cell_du + eps * Float32(2.0)
                        if not _seg2d_hits_box(ua, va, ub, vb, cell_u0, cell_v0, cell_u1, cell_v1):
                            continue
                        var cidx = row + cx
                        var beg = tri_grid.cell_offsets[cidx]
                        var end = tri_grid.cell_offsets[cidx + 1]
                        for ck in range(beg, end):
                            var ti = tri_grid.cell_tris[ck]
                            if tri_stamp[ti] == cur_stamp:
                                continue
                            tri_stamp[ti] = cur_stamp
                            ref tr = proj_tris[ti]
                            if tr.max_w <= seg_min_w + depth_eps:
                                continue
                            if tr.max_u < seg_min_u - eps or tr.min_u > seg_max_u + eps:
                                continue
                            if tr.max_v < seg_min_v - eps or tr.min_v > seg_max_v + eps:
                                continue
                            var t01 = _seg2d_intersect_t(ua, va, ub, vb, tr.u0, tr.v0, tr.u1, tr.v1)
                            if t01 > Float32(0.0):
                                splits.append(t01)
                            var t12 = _seg2d_intersect_t(ua, va, ub, vb, tr.u1, tr.v1, tr.u2, tr.v2)
                            if t12 > Float32(0.0):
                                splits.append(t12)
                            var t20 = _seg2d_intersect_t(ua, va, ub, vb, tr.u2, tr.v2, tr.u0, tr.v0)
                            if t20 > Float32(0.0):
                                splits.append(t20)

            # Insertion-sort split parameters in [0, 1]
            for i in range(1, len(splits)):
                var key = splits[i]
                var j = i - 1
                while j >= 0 and splits[j] > key:
                    splits[j + 1] = splits[j]
                    j -= 1
                splits[j + 1] = key

            # Deduplicate near-equal split parameters & merge consecutive same-visibility runs
            var run_active = False
            var run_hidden = False
            var run_t0 = Float32(0.0)
            var run_t1 = Float32(0.0)
            for si in range(len(splits) - 1):
                var t0 = splits[si]
                var t1 = splits[si + 1]
                if t1 - t0 <= Float32(1e-4):
                    continue
                var tm = (t0 + t1) * Float32(0.5)
                var um = ua + (ub - ua) * tm
                var vm = va + (vb - va) * tm
                var wm = wa + (wb - wa) * tm
                var is_hidden = _point_occluded_by_grid(um, vm, wm, proj_tris, tri_grid, depth_eps)
                if not run_active:
                    run_active = True
                    run_hidden = is_hidden
                    run_t0 = t0
                    run_t1 = t1
                elif is_hidden == run_hidden:
                    run_t1 = t1
                else:
                    var su0 = ua + (ub - ua) * run_t0; var sv0 = va + (vb - va) * run_t0
                    var su1 = ua + (ub - ua) * run_t1; var sv1 = va + (vb - va) * run_t1
                    doc.add_line(su0, sv0, su1, sv1, "HIDDEN" if run_hidden else vis_layer)
                    run_hidden = is_hidden
                    run_t0 = t0
                    run_t1 = t1
            if run_active:
                var su0 = ua + (ub - ua) * run_t0; var sv0 = va + (vb - va) * run_t0
                var su1 = ua + (ub - ua) * run_t1; var sv1 = va + (vb - va) * run_t1
                doc.add_line(su0, sv0, su1, sv1, "HIDDEN" if run_hidden else vis_layer)

        if has_section:
            var n_tris = len(part.mesh.indices) // 3
            for ti in range(n_tris):
                var p0 = _vert_pos(part.mesh, part.mesh.indices[ti * 3])
                var p1 = _vert_pos(part.mesh, part.mesh.indices[ti * 3 + 1])
                var p2 = _vert_pos(part.mesh, part.mesh.indices[ti * 3 + 2])
                var d0 = p0.dot(sec_n) - section_offset
                var d1 = p1.dot(sec_n) - section_offset
                var d2 = p2.dot(sec_n) - section_offset
                var hits = List[Vec3](capacity=3)
                var tri_a = [p0, p1, p2]
                var tri_b = [p1, p2, p0]
                var da = [d0, d1, d2]
                var db = [d1, d2, d0]
                for k in range(3):
                    var va_d = da[k]
                    var vb_d = db[k]
                    if (va_d > Float32(0.0) and vb_d <= Float32(0.0)) or (va_d <= Float32(0.0) and vb_d > Float32(0.0)):
                        var denom = va_d - vb_d
                        if abs(denom) > Float32(1e-8):
                            var t = va_d / denom
                            hits.append(tri_a[k] + (tri_b[k] - tri_a[k]) * t)
                if len(hits) >= 2:
                    var h0 = hits[0]
                    var h1 = hits[1]
                    var hu0 = h0.dot(bu); var hv0 = h0.dot(bv)
                    var hu1 = h1.dot(bu); var hv1 = h1.dot(bv)
                    if (hu1 - hu0) * (hu1 - hu0) + (hv1 - hv0) * (hv1 - hv0) > Float32(1e-10):
                        doc.add_line(hu0, hv0, hu1, hv1, "SECTION")

    if has_pts:
        var margin = max(Float32(0.05), max(mxu - mnu, mxv - mnv) * Float32(0.08))
        doc.add_dimension(mnu, mnv - margin, mxu, mnv - margin, "", "DIM")
        doc.add_dimension(mxu + margin, mnv, mxu + margin, mxv, "", "DIM")
        doc.add_text(mnu, mxv + margin * Float32(0.5), name, margin * Float32(0.4), "ANNOTATIONS")
    return doc^
