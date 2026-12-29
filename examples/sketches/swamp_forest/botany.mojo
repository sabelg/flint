"""Procedural Swamp Forest Botany: Crooked Cypress Trees, Spanish Moss, Jagged Stumps,
Notched Lily Pads & Interactive Collision-Bending Reeds/Cattails (`examples/sketches/swamp_forest/botany.mojo`).

100% Pure Mojo 1.2 — zero external 3D models.
"""
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3

from textures import hash2d


comptime _PI: Float32 = 3.14159265359
comptime _TAU: Float32 = 6.28318530718


def _add_tapered_limb(
    mut mb: MeshBuilder,
    pts: List[Vec3],
    radii: List[Float32],
    sides: Int = 7,
    color: UInt32 = 0xFF3A322A,
    flute_amp: Float32 = Float32(0.0),
):
    """Sweeps a clean gnarled tubular trunk/branch along `pts` with optional cypress buttress fluting."""
    var n = len(pts)
    if n < 2 or len(radii) < n:
        return
    var segs = max(4, sides)
    var ring_starts = List[Int](capacity=n)

    for i in range(n):
        var p = pts[i]
        var tang = (pts[i + 1] - p) if i == 0 else ((p - pts[i - 1]) if i == n - 1 else (pts[i + 1] - pts[i - 1]))
        tang = tang.normalized()
        if tang.length_squared() < Float32(0.5):
            tang = Vec3(0, 1, 0)
        var ref_v = Vec3(1, 0, 0) if abs(tang.x) < Float32(0.85) else Vec3(0, 0, 1)
        var ax = ref_v.cross(tang).normalized()
        var ay = tang.cross(ax).normalized()
        var rad = radii[i]
        var v_coord = Float32(i) * Float32(0.6)
        var flute_t = max(Float32(0.0), Float32(1.0) - Float32(i) / Float32(max(1, n // 2)))
        var start_v = mb.mesh.vertex_count()
        ring_starts.append(start_v)
        for s in range(segs + 1):
            var a = _TAU * Float32(s) / Float32(segs)
            var flute = Float32(1.0) + flute_amp * flute_t * sin(a * Float32(5.0))
            var dir = ax * cos(a) + ay * sin(a)
            var pos = p + dir * (rad * flute)
            _ = mb.add_vertex(pos, dir, Float32(s) / Float32(segs) * Float32(2.0), v_coord, color)

    for i in range(n - 1):
        var r0 = ring_starts[i]
        var r1 = ring_starts[i + 1]
        for s in range(segs):
            mb.add_quad(r0 + s, r0 + s + 1, r1 + s + 1, r1 + s)


def add_swamp_cypress_tree(
    mut trunk_mb: MeshBuilder,
    mut canopy_mb: MeshBuilder,
    mut moss_mb: MeshBuilder,
    base_pos: Vec3,
    height: Float32,
    trunk_radius: Float32,
    lean_dir: Vec3,
    seed: Int,
    moss_density: Float32 = Float32(1.0),
):
    """Builds a crooked swamp cypress with flared buttress roots, gnarled arching limbs,
    feathery canopy sprays, and dangling curtains of Spanish moss."""
    var h = max(Float32(3.5), height)
    var r0 = max(Float32(0.12), trunk_radius)
    var lean = Vec3(lean_dir.x, Float32(0.0), lean_dir.z)

    # 1. Crooked main trunk rising from underwater (-0.4m) with buttress flare
    var trunk_pts = List[Vec3]()
    var trunk_r = List[Float32]()
    var steps = 8
    for i in range(steps + 1):
        var t = Float32(i) / Float32(steps)
        var y = Float32(-0.45) + t * (h + Float32(0.45))
        var wiggle_x = sin(t * _PI * Float32(1.8) + Float32(seed) * Float32(1.7)) * Float32(0.32) * t
        var wiggle_z = cos(t * _PI * Float32(1.5) + Float32(seed) * Float32(2.3)) * Float32(0.28) * t
        var bend = lean * (t * t * h * Float32(0.28))
        trunk_pts.append(Vec3(base_pos.x + bend.x + wiggle_x, base_pos.y + y, base_pos.z + bend.z + wiggle_z))
        # Cypress flared base near waterline (t < 0.25)
        var flare = Float32(1.0) + max(Float32(0.0), Float32(1.0) - t * Float32(4.2)) * Float32(0.95)
        var rad = r0 * flare * max(Float32(0.14), Float32(1.0) - t * Float32(0.84))
        trunk_r.append(rad)
    _add_tapered_limb(trunk_mb, trunk_pts, trunk_r, 8, 0xFF3A3229, Float32(0.22))

    # 2. Primary gnarled spreading branches + secondary twigs + hanging Spanish moss curtains
    var n_branches = 6 + (seed % 3)
    for bi in range(n_branches):
        var frac = Float32(0.42) + Float32(bi) / Float32(n_branches) * Float32(0.54)
        var idx = min(steps - 1, max(2, Int(frac * Float32(steps))))
        var b_start = trunk_pts[idx]
        var ang = Float32(bi) * Float32(2.39996) + Float32(seed) * Float32(1.13)
        var b_dir = Vec3(cos(ang), Float32(0.18) + hash2d(seed, bi * 7) * Float32(0.36), sin(ang)).normalized()
        var b_len = h * (Float32(0.30) + hash2d(seed + 13, bi) * Float32(0.24)) * (Float32(1.15) - frac * Float32(0.45))

        var b_pts = List[Vec3]()
        var b_rad = List[Float32]()
        var b_steps = 5
        for k in range(b_steps + 1):
            var u = Float32(k) / Float32(b_steps)
            var droop = -u * u * Float32(0.32) * b_len + sin(u * _PI) * Float32(0.16) * b_len
            var side = Vec3(-b_dir.z, Float32(0.0), b_dir.x) * (sin(u * _PI * Float32(1.6) + Float32(bi)) * Float32(0.18))
            b_pts.append(b_start + b_dir * (u * b_len) + Vec3(0, droop, 0) + side)
            b_rad.append(trunk_r[idx] * Float32(0.55) * max(Float32(0.12), Float32(1.0) - u * Float32(0.85)))
        _add_tapered_limb(trunk_mb, b_pts, b_rad, 5, 0xFF332C24, Float32(0.0))

        # Secondary crooked twigs forking off each primary branch (fine silhouette lace against sunset!)
        for tw_i in range(2):
            var tw_idx = min(b_steps - 1, max(1, (b_steps // 2) + tw_i))
            var tw_start = b_pts[tw_idx]
            var tw_ang = ang + (Float32(0.85) if tw_i == 0 else Float32(-0.85))
            var tw_dir = Vec3(cos(tw_ang), Float32(0.26) + hash2d(seed + tw_i * 7, bi) * Float32(0.35), sin(tw_ang)).normalized()
            var tw_len = b_len * Float32(0.54)
            var tw_pts = List[Vec3]()
            var tw_rad = List[Float32]()
            for tk in range(4):
                var tu = Float32(tk) / Float32(3.0)
                tw_pts.append(tw_start + tw_dir * (tu * tw_len) + Vec3(0, sin(tu * _PI) * Float32(0.14), 0))
                tw_rad.append(b_rad[tw_idx] * Float32(0.56) * max(Float32(0.18), Float32(1.0) - tu * Float32(0.82)))
            _add_tapered_limb(trunk_mb, tw_pts, tw_rad, 4, 0xFF28211A, Float32(0.0))

        # Hang 2-3 tattered curtains of Spanish moss vertically from this limb
        var moss_cnt = Int(Float32(2.0 + hash2d(seed + 31, bi) * Float32(2.0)) * moss_density)
        for mi in range(moss_cnt):
            var u_pos = Float32(0.30) + Float32(mi) * Float32(0.24) + hash2d(seed + mi * 5, bi) * Float32(0.12)
            var m_idx = min(b_steps, max(1, Int(u_pos * Float32(b_steps))))
            var top_p = b_pts[m_idx]
            var drape_len = Float32(1.2) + hash2d(seed + bi * 11, mi * 17) * Float32(2.4)
            # Never hang into the water; keep tips >= 0.45m above waterline
            drape_len = min(drape_len, max(Float32(0.5), top_p.y - Float32(0.45)))
            var half_w = Float32(0.18) + hash2d(seed + mi * 19, bi * 3) * Float32(0.26)
            var yaw = hash2d(seed + bi * 29, mi) * _PI
            var rx = cos(yaw) * half_w
            var rz = sin(yaw) * half_w
            # Crossed double ribbons so moss reads full from every camera angle
            for cross_i in range(2):
                var cx = rx if cross_i == 0 else -rz
                var cz = rz if cross_i == 0 else rx
                var n_v = Vec3(-cz, Float32(0.0), cx).normalized()
                var v0 = moss_mb.add_vertex(top_p + Vec3(-cx, 0, -cz), n_v, Float32(0.0), Float32(0.0), 0xFFD4CBB0)
                var v1 = moss_mb.add_vertex(top_p + Vec3(cx, 0, cz), n_v, Float32(1.0), Float32(0.0), 0xFFD4CBB0)
                var v2 = moss_mb.add_vertex(top_p + Vec3(cx * Float32(0.75), -drape_len, cz * Float32(0.75)), n_v, Float32(1.0), Float32(1.0), 0xFFB8AF96)
                var v3 = moss_mb.add_vertex(top_p + Vec3(-cx * Float32(0.75), -drape_len, -cz * Float32(0.75)), n_v, Float32(0.0), Float32(1.0), 0xFFB8AF96)
                moss_mb.add_quad(v0, v1, v2, v3)

        # Rich lacy crossed cypress foliage spray cards along outer branches (veiling the sunset sky!)
        for fi in range(6):
            var anchor = b_pts[max(2, b_steps - (fi % 3))]
            var tip = anchor + Vec3(
                (hash2d(seed + fi * 13, bi) - Float32(0.5)) * Float32(1.8),
                (hash2d(seed + bi * 7, fi) - Float32(0.25)) * Float32(0.9),
                (hash2d(seed + fi * 23, bi + 1) - Float32(0.5)) * Float32(1.8),
            )
            var sz = Float32(0.85) + hash2d(seed, bi * 13 + fi) * Float32(0.95)
            var a0 = hash2d(seed + 5, bi * 19 + fi) * _TAU
            var c0 = cos(a0) * sz
            var s0 = sin(a0) * sz
            for plane_i in range(2):
                var rx = c0 if plane_i == 0 else -s0
                var rz = s0 if plane_i == 0 else c0
                var n_c = Vec3(-rz, Float32(0.4), rx).normalized()
                var v0 = canopy_mb.add_vertex(tip + Vec3(-rx, -sz * Float32(0.45), -rz), n_c, Float32(0), Float32(1), 0xFFD8D0B8)
                var v1 = canopy_mb.add_vertex(tip + Vec3(rx, -sz * Float32(0.45), rz), n_c, Float32(1), Float32(1), 0xFFD8D0B8)
                var v2 = canopy_mb.add_vertex(tip + Vec3(rx, sz * Float32(0.55), rz), n_c, Float32(1), Float32(0), 0xFFE8DFC4)
                var v3 = canopy_mb.add_vertex(tip + Vec3(-rx, sz * Float32(0.55), -rz), n_c, Float32(0), Float32(0), 0xFFE8DFC4)
                canopy_mb.add_quad(v0, v1, v2, v3)


def add_jagged_stump(
    mut mb: MeshBuilder,
    base_pos: Vec3,
    height: Float32,
    base_radius: Float32,
    lean: Vec3,
    seed: Int,
):
    """Builds an organic weathered hollow swamp snag/stump jutting out of the dark water."""
    var segs = 18
    var rings = 8
    var starts = List[Int](capacity=rings + 1)
    for r in range(rings + 1):
        var t = Float32(r) / Float32(rings)
        var start_v = mb.mesh.vertex_count()
        starts.append(start_v)
        for s in range(segs + 1):
            var a = _TAU * Float32(s) / Float32(segs)
            var crown = Float32(0.78) + Float32(0.28) * sin(a * Float32(2.0) + Float32(seed)) + Float32(0.16) * cos(a * Float32(3.0) - Float32(seed) * Float32(0.7))
            var y = Float32(-0.35) + t * (height * (Float32(1.0) - t * Float32(0.35) + t * Float32(0.35) * crown) + Float32(0.35))
            var root_flare = Float32(1.0) + max(Float32(0.0), Float32(1.0) - t * Float32(2.3)) * (Float32(0.45) + Float32(0.22) * sin(a * Float32(4.0) + Float32(seed)))
            var gnarl = Float32(1.0) + Float32(0.11) * sin(t * Float32(7.0) + a * Float32(3.0) + Float32(seed))
            var rad = base_radius * root_flare * gnarl * max(Float32(0.40), Float32(1.0) - t * Float32(0.42))
            var cx = base_pos.x + lean.x * t * t
            var cz = base_pos.z + lean.z * t * t
            var dir = Vec3(cos(a), Float32(0.0), sin(a))
            _ = mb.add_vertex(Vec3(cx + dir.x * rad, base_pos.y + y, cz + dir.z * rad), dir, Float32(s) / Float32(segs) * Float32(2.0), t * Float32(2.0), 0xFF201A15)
    for r in range(rings):
        for s in range(segs):
            mb.add_quad(starts[r] + s, starts[r] + s + 1, starts[r + 1] + s + 1, starts[r + 1] + s)
    var top_c = mb.add_vertex(base_pos + Vec3(lean.x, height * Float32(0.84), lean.z), Vec3(0, 1, 0), Float32(0.5), Float32(0.5), 0xFF181410)
    for s in range(segs):
        mb.add_tri(top_c, starts[rings] + s, starts[rings] + s + 1)


def build_lily_pad_mesh(radius: Float32 = Float32(0.22), segs: Int = 14) -> NativeMesh:
    """Single floating notched circular lily pad centered at origin (`Y = 0`)."""
    var mb = MeshBuilder(0xFFFFFFFF, Float32(0.38), Float32(0.0), double_sided=True)
    var r = max(Float32(0.06), radius)
    var c = mb.add_vertex(Vec3(0, Float32(0.008), 0), Vec3(0, 1, 0), Float32(0.5), Float32(0.5), 0xFF425228)
    # Leave a ~28-degree V-notch like a real Nymphaea water lily pad!
    var start_a = Float32(0.24)
    var end_a = _TAU - Float32(0.24)
    var rim = List[Int](capacity=segs + 1)
    for i in range(segs + 1):
        var t = Float32(i) / Float32(segs)
        var a = start_a + t * (end_a - start_a)
        var wavy_r = r * (Float32(0.95) + Float32(0.05) * sin(a * Float32(5.0)))
        var edge_lift = Float32(0.018)
        rim.append(
            mb.add_vertex(
                Vec3(cos(a) * wavy_r, edge_lift, sin(a) * wavy_r),
                Vec3(cos(a) * Float32(0.15), Float32(0.98), sin(a) * Float32(0.15)).normalized(),
                Float32(0.5) + cos(a) * Float32(0.48),
                Float32(0.5) + sin(a) * Float32(0.48),
                0xFF566B33,
            )
        )
    for i in range(segs):
        mb.add_tri(c, rim[i], rim[i + 1])
    return mb^.finish()


def build_reed_clump_meshes(seed: Int, blade_count: Int = 11, has_cattails: Bool = True) -> Tuple[NativeMesh, NativeMesh, NativeMesh]:
    """Builds a modular reed + cattail + marsh-plume clump anchored at `(0, 0, 0)` so each clump
    can tilt and part dynamically on camera collision!"""
    var reed_mb = MeshBuilder(0xFFFFFFFF, Float32(0.62), Float32(0.0), double_sided=True)
    var cat_mb = MeshBuilder(0xFFFFFFFF, Float32(0.94), Float32(0.0))
    var plume_mb = MeshBuilder(0xFFFFFFFF, Float32(0.84), Float32(0.0), double_sided=True)

    for b in range(max(4, blade_count)):
        var ang = hash2d(seed, b * 13) * _TAU
        var dist = hash2d(seed + 7, b * 17) * Float32(0.32)
        var ox = cos(ang) * dist
        var oz = sin(ang) * dist
        var h = Float32(1.05) + hash2d(seed + 23, b) * Float32(1.10)
        var w = Float32(0.012) + hash2d(seed + 41, b) * Float32(0.009)
        var lean_a = hash2d(seed + 59, b) * _TAU
        var lean_m = Float32(0.12) + hash2d(seed + 71, b) * Float32(0.32)
        var lx = cos(lean_a) * lean_m
        var lz = sin(lean_a) * lean_m
        var face_a = lean_a + Float32(1.5708)
        var rx = cos(face_a) * w
        var rz = sin(face_a) * w
        var n_v = Vec3(cos(lean_a), Float32(0.2), sin(lean_a)).normalized()

        # 4-segment tapering gracefully arched reed blade
        var segs = 4
        var prev_l = -1
        var prev_r = -1
        for s in range(segs + 1):
            var t = Float32(s) / Float32(segs)
            var tw = Float32(1.0) - t * Float32(0.88)
            var px = ox + lx * t * t
            var py = Float32(-0.18) + t * (h + Float32(0.18))
            var pz = oz + lz * t * t
            var col = UInt32(0xFF4F5D2B) if t > Float32(0.45) else UInt32(0xFF2B3418)
            var vl = reed_mb.add_vertex(Vec3(px - rx * tw, py, pz - rz * tw), n_v, Float32(0.0), t, col)
            var vr = reed_mb.add_vertex(Vec3(px + rx * tw, py, pz + rz * tw), n_v, Float32(1.0), t, col)
            if s > 0:
                reed_mb.add_quad(prev_l, prev_r, vr, vl)
            prev_l = vl
            prev_r = vr

        # Velvety brown cattail cylinder spike on ~25% of stalks
        if has_cattails and (b % 4 == 1):
            var c_y0 = h * Float32(0.74)
            var c_y1 = h * Float32(0.95)
            var cx = ox + lx * Float32(0.72)
            var cz = oz + lz * Float32(0.72)
            cat_mb.add_ellipsoid(
                Vec3(cx, Float32(0.5) * (c_y0 + c_y1), cz),
                Vec3(Float32(0.026), Float32(0.5) * (c_y1 - c_y0), Float32(0.026)),
                5,
                8,
                color=0xFF2E1E14,
            )
        # Feathery golden backlit marsh plume quad card on ~20% of stalks
        elif b % 5 == 0:
            var py0 = h * Float32(0.76)
            var py1 = h * Float32(1.06)
            var px = ox + lx * Float32(0.82)
            var pz = oz + lz * Float32(0.82)
            var pw = Float32(0.08)
            for ci in range(2):
                var dx = pw if ci == 0 else Float32(0.0)
                var dz = Float32(0.0) if ci == 0 else pw
                var p0 = plume_mb.add_vertex(Vec3(px - dx, py0, pz - dz), Vec3(0, 0.5, 1), Float32(0), Float32(1), 0xFFFFFFFF)
                var p1 = plume_mb.add_vertex(Vec3(px + dx, py0, pz + dz), Vec3(0, 0.5, 1), Float32(1), Float32(1), 0xFFFFFFFF)
                var p2 = plume_mb.add_vertex(Vec3(px + dx + lx * Float32(0.14), py1, pz + dz + lz * Float32(0.14)), Vec3(0, 0.5, 1), Float32(1), Float32(0), 0xFFFFFFFF)
                var p3 = plume_mb.add_vertex(Vec3(px - dx + lx * Float32(0.14), py1, pz - dz + lz * Float32(0.14)), Vec3(0, 0.5, 1), Float32(0), Float32(0), 0xFFFFFFFF)
                plume_mb.add_quad(p0, p1, p2, p3)

    return (reed_mb^.finish(), cat_mb^.finish(), plume_mb^.finish())
