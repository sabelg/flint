"""Procedural Twilight Urban Facades, Emissive Windows, Aviation Beacons & Waterfront Landmarks (`flint.procedural.urban_twilight`).

100% Pure Mojo 1.2:
  - Procedural skyscraper curtain-wall & warm/cool interior-lit window atlas generator
    (`bake_twilight_facade_atlas`).
  - GIS `CityDataset` -> 3D extruded architectural mesh builder (`extrude_city_buildings_mesh`)
    with stepped-tower setbacks, crescent sail-roof tapering, story-scaled facade UVs, and
    automatic rooftop red aviation beacon placement (`height >= 60 m`).
  - Procedural illuminated Ferris wheel landmark generator (`build_ferris_wheel_mesh`).
"""
from std.collections import List
from std.math import cos, max, min, sin, sqrt

from flint.assets.city_gis import (
    ROOF_SAIL_CURVE,
    ROOF_STEPPED_TOWER,
    CityDataset,
)
from flint.assets.image import encode_png
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh, NativeTexture
from flint.core.math import Vec2, Vec3
from flint.procedural.arch_kit import (
    CGA_FACADE_SHELL_Z_BIAS_M,
    CGA_FACADE_WALL_Z_M,
    bake_cyber_billboard_512,
    bake_interior_windowbox_atlas_512,
    bake_windowbox_emissive_rgb_512,
    build_rooftop_hvac_chiller,
    build_rooftop_vtol_helipad,
    build_street_bollard_and_grate,
    build_street_traffic_cantilever,
    build_transit_shelter,
    pack_windowbox_normal_argb_512,
)
from flint.procedural.floorplan import PortalSpec
from flint.procedural.grammar_wfc import (
    BuildingStyle,
    CgaBuildingWithInterior,
    ScopeBox,
    eval_cga_building_facades,
)
from flint.procedural.shapes import box, merge
from flint.procedural.terrain_graph import TerrainField


@fieldwise_init
struct TwilightFacadeConfig(Copyable, ImplicitlyCopyable, Movable):
    var cols: Int
    var rows: Int
    var lit_probability: Float32
    var warm_ratio: Float32
    var seed: UInt32

    @staticmethod
    def default_cfg() -> Self:
        return Self(16, 24, Float32(0.46), Float32(0.62), UInt32(2026))


@always_inline
def _pack_argb(a: Int, r: Int, g: Int, b: Int) -> UInt32:
    return (
        (UInt32(max(0, min(255, a))) << 24)
        | (UInt32(max(0, min(255, r))) << 16)
        | (UInt32(max(0, min(255, g))) << 8)
        | UInt32(max(0, min(255, b)))
    )


@always_inline
def _hash01(a: Int, b: Int, seed: UInt32) -> Float32:
    var h = (UInt32(a) * UInt32(0x9E3779B1)) ^ (UInt32(b) * UInt32(0x85EBCA77)) ^ (seed * UInt32(0xC2B2AE3D))
    h ^= h >> 15
    h *= UInt32(0x27D4EB2D)
    h ^= h >> 13
    return Float32(h & UInt32(0x00FFFFFF)) / Float32(16777215.0)


def bake_twilight_facade_atlas(
    width: Int = 256,
    height: Int = 256,
    cfg: TwilightFacadeConfig = TwilightFacadeConfig.default_cfg(),
) -> Tuple[List[UInt32], List[UInt32]]:
    """Bakes paired `(albedo_glass, emissive_windows)` twilight skyscraper facade textures."""
    var w = max(32, width)
    var h = max(32, height)
    var n = w * h
    var albedo = List[UInt32](length=n, fill=_pack_argb(255, 42, 48, 60))
    var emissive = List[UInt32](length=n, fill=_pack_argb(255, 0, 0, 0))

    var cols = max(4, cfg.cols)
    var rows = max(4, cfg.rows)

    for y in range(h):
        var fy = Float32(y) / Float32(h) * Float32(rows)
        var row = min(rows - 1, Int(fy))
        var ly = fy - Float32(row)
        # Mechanical / darkened floor bands every 12 floors
        var is_mech_floor = (row % 12 == 0)
        for x in range(w):
            var fx = Float32(x) / Float32(w) * Float32(cols)
            var col = min(cols - 1, Int(fx))
            var lx = fx - Float32(col)
            var idx = y * w + x

            # Curtain-wall mullion frame vs window pane
            var in_pane = (lx > Float32(0.14) and lx < Float32(0.86) and ly > Float32(0.22) and ly < Float32(0.86))
            if not in_pane or is_mech_floor:
                albedo[idx] = _pack_argb(255, 36, 40, 48)
                continue

            # Dark reflective dusk curtain glass
            albedo[idx] = _pack_argb(255, 58, 72, 96)

            # Per-office-room randomized illumination + partial venetian blind gradient
            var r_lit = _hash01(col, row, cfg.seed)
            var r_warm = _hash01(col + 31, row + 17, cfg.seed + 7)
            var r_int = Float32(0.55) + Float32(0.45) * _hash01(col + 73, row + 41, cfg.seed + 19)
            if r_lit < cfg.lit_probability:
                var blind = Float32(0.65) + Float32(0.35) * ly
                var intensity = r_int * blind
                if r_warm < cfg.warm_ratio:
                    # Warm tungsten / amber interior (2700K-3200K)
                    emissive[idx] = _pack_argb(
                        255,
                        Int(Float32(255.0) * intensity),
                        Int(Float32(204.0) * intensity),
                        Int(Float32(130.0) * intensity),
                    )
                else:
                    # Cool modern office fluorescent/LED (5600K)
                    emissive[idx] = _pack_argb(
                        255,
                        Int(Float32(198.0) * intensity),
                        Int(Float32(226.0) * intensity),
                        Int(Float32(255.0) * intensity),
                    )

    return (albedo^, emissive^)


def export_twilight_facade_pngs(
    width: Int = 256,
    height: Int = 256,
    cfg: TwilightFacadeConfig = TwilightFacadeConfig.default_cfg(),
) -> Tuple[List[UInt8], List[UInt8]]:
    var maps = bake_twilight_facade_atlas(width, height, cfg)
    var alb = maps[0].copy()
    var emi = maps[1].copy()
    var p_alb = encode_png(alb, width, height, "Flint TwilightFacade Albedo", alpha=False)
    var p_emi = encode_png(emi, width, height, "Flint TwilightFacade Emissive", alpha=False)
    return (p_alb^, p_emi^)


def _append_extruded_ring(
    mut mb: MeshBuilder,
    ring: List[Vec2],
    y0: Float32,
    y1: Float32,
    taper_top: Float32 = Float32(1.0),
):
    var n = len(ring)
    if n < 3 or y1 <= y0:
        return
    var cx = Float32(0.0)
    var cz = Float32(0.0)
    for i in range(n):
        cx += ring[i].x
        cz += ring[i].y
    cx /= Float32(n)
    cz /= Float32(n)

    var top_ring = List[Vec2](capacity=n)
    for i in range(n):
        top_ring.append(Vec2(cx + (ring[i].x - cx) * taper_top, cz + (ring[i].y - cz) * taper_top))

    var h = y1 - y0
    var u_acc = Float32(0.0)
    for i in range(n):
        var j = (i + 1) % n
        var p0 = Vec3(ring[i].x, y0, ring[i].y)
        var p1 = Vec3(ring[j].x, y0, ring[j].y)
        var p2 = Vec3(top_ring[j].x, y1, top_ring[j].y)
        var p3 = Vec3(top_ring[i].x, y1, top_ring[i].y)
        var ex = p1.x - p0.x
        var ez = p1.z - p0.z
        var elen = max(Float32(1e-4), sqrt(ex * ex + ez * ez))
        var nrm = Vec3(ez / elen, Float32(0.0), -ex / elen)
        var u1 = u_acc + elen / Float32(18.0)
        var v1 = h / Float32(36.0)
        var v0 = mb.add_vertex(p0, nrm, u_acc, Float32(0.0))
        var v1_i = mb.add_vertex(p1, nrm, u1, Float32(0.0))
        var v2 = mb.add_vertex(p2, nrm, u1, v1)
        var v3 = mb.add_vertex(p3, nrm, u_acc, v1)
        mb.add_quad(v0, v1_i, v2, v3)
        u_acc = u1

    # Roof cap via 2D ear-clipping triangulation (handles arbitrary concave L/U/T footprints cleanly!)
    var r_nrm = Vec3(0.0, 1.0, 0.0)
    var cap_ids = List[Int](capacity=n)
    for i in range(n):
        cap_ids.append(
            mb.add_vertex(
                Vec3(top_ring[i].x, y1, top_ring[i].y),
                r_nrm,
                top_ring[i].x * Float32(0.05),
                top_ring[i].y * Float32(0.05),
            )
        )
    var tris = _triangulate_polygon_earclip(top_ring)
    var nt = len(tris) // 3
    for ti in range(nt):
        mb.add_tri(cap_ids[tris[ti * 3]], cap_ids[tris[ti * 3 + 1]], cap_ids[tris[ti * 3 + 2]])


def _cross2d(a: Vec2, b: Vec2, c: Vec2) -> Float32:
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)


def _pt_in_tri2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2, ccw: Bool) -> Bool:
    var c1 = _cross2d(a, b, p)
    var c2 = _cross2d(b, c, p)
    var c3 = _cross2d(c, a, p)
    if ccw:
        return c1 >= Float32(-1.0e-5) and c2 >= Float32(-1.0e-5) and c3 >= Float32(-1.0e-5)
    return c1 <= Float32(1.0e-5) and c2 <= Float32(1.0e-5) and c3 <= Float32(1.0e-5)


def _triangulate_polygon_earclip(ring: List[Vec2]) -> List[Int]:
    """Ear-clipping 2D triangulation returning flat index triples for simple convex or concave rings."""
    var n = len(ring)
    var out = List[Int]()
    if n < 3:
        return out^
    var area2 = Float32(0.0)
    for i in range(n):
        var j = (i + 1) % n
        area2 += ring[i].x * ring[j].y - ring[j].x * ring[i].y
    var ccw = area2 >= Float32(0.0)

    var poly = List[Int](capacity=n)
    for i in range(n):
        poly.append(i)

    var iteration_guard = n * n + 8
    while len(poly) > 3 and iteration_guard > 0:
        iteration_guard -= 1
        var m = len(poly)
        var clipped = False
        for i in range(m):
            var i_prev = poly[(i + m - 1) % m]
            var i_curr = poly[i]
            var i_next = poly[(i + 1) % m]
            var a = ring[i_prev]
            var b = ring[i_curr]
            var c = ring[i_next]
            var cr = _cross2d(a, b, c)
            var is_convex = (cr > Float32(1.0e-6)) if ccw else (cr < Float32(-1.0e-6))
            if not is_convex:
                continue
            var has_inside = False
            for k in range(m):
                var ik = poly[k]
                if ik == i_prev or ik == i_curr or ik == i_next:
                    continue
                if _pt_in_tri2d(ring[ik], a, b, c, ccw):
                    has_inside = True
                    break
            if not has_inside:
                if ccw:
                    out.append(i_prev); out.append(i_curr); out.append(i_next)
                else:
                    out.append(i_prev); out.append(i_next); out.append(i_curr)
                _ = poly.pop(i)
                clipped = True
                break
        if not clipped:
            break

    if len(poly) == 3:
        if ccw:
            out.append(poly[0]); out.append(poly[1]); out.append(poly[2])
        else:
            out.append(poly[0]); out.append(poly[2]); out.append(poly[1])
    elif len(poly) > 3:
        for i in range(1, len(poly) - 1):
            out.append(poly[0]); out.append(poly[i]); out.append(poly[i + 1])
    return out^


def _scale_ring(ring: List[Vec2], factor: Float32) -> List[Vec2]:
    var n = len(ring)
    var out = List[Vec2](capacity=n)
    if n == 0:
        return out^
    var cx = Float32(0.0)
    var cz = Float32(0.0)
    for i in range(n):
        cx += ring[i].x
        cz += ring[i].y
    cx /= Float32(n)
    cz /= Float32(n)
    for i in range(n):
        out.append(Vec2(cx + (ring[i].x - cx) * factor, cz + (ring[i].y - cz) * factor))
    return out^


def extrude_city_buildings_mesh(
    dataset: CityDataset,
    max_buildings: Int = 512,
) -> Tuple[NativeMesh, List[Vec3]]:
    """Extrudes GIS buildings into a unified 3D skyline mesh + returns rooftop red aviation beacons."""
    var mb = MeshBuilder()
    var beacons = List[Vec3]()
    var limit = min(len(dataset.buildings), max(1, max_buildings))

    for bi in range(limit):
        ref b = dataset.buildings[bi]
        if len(b.footprint_xz) < 3:
            continue
        var y0 = b.base_y_m
        var h = b.height_m
        if b.roof_style == ROOF_STEPPED_TOWER and h > Float32(80.0):
            # Cleanly chained 3-tier tapered skyscraper setback (Landmark / Queen's Square silhouette)
            var r1 = _scale_ring(b.footprint_xz, Float32(0.90))
            var r2 = _scale_ring(b.footprint_xz, Float32(0.76))
            _append_extruded_ring(mb, b.footprint_xz, y0, y0 + h * Float32(0.68), Float32(0.90))
            _append_extruded_ring(mb, r1, y0 + h * Float32(0.68), y0 + h * Float32(0.90), Float32(0.84))
            _append_extruded_ring(mb, r2, y0 + h * Float32(0.90), y0 + h, Float32(0.82))
        elif b.roof_style == ROOF_SAIL_CURVE and h > Float32(50.0):
            # Smoothly chained crescent/sail waterfront tower tapering cleanly toward apex
            var r1 = _scale_ring(b.footprint_xz, Float32(0.82))
            var r2 = _scale_ring(b.footprint_xz, Float32(0.54))
            _append_extruded_ring(mb, b.footprint_xz, y0, y0 + h * Float32(0.45), Float32(0.82))
            _append_extruded_ring(mb, r1, y0 + h * Float32(0.45), y0 + h * Float32(0.80), Float32(0.66))
            _append_extruded_ring(mb, r2, y0 + h * Float32(0.80), y0 + h, Float32(0.35))
        else:
            _append_extruded_ring(mb, b.footprint_xz, y0, y0 + h, Float32(1.0))

        if b.has_beacon:
            var cx = Float32(0.0)
            var cz = Float32(0.0)
            for k in range(len(b.footprint_xz)):
                cx += b.footprint_xz[k].x
                cz += b.footprint_xz[k].y
            cx /= Float32(len(b.footprint_xz))
            cz /= Float32(len(b.footprint_xz))
            beacons.append(Vec3(cx, y0 + h + Float32(2.5), cz))

    return (mb^.finish(), beacons^)


def build_ferris_wheel_mesh(
    center: Vec3 = Vec3(86.0, 58.0, -135.0),
    radius_m: Float32 = Float32(50.0),
    spokes: Int = 24,
) -> NativeMesh:
    """Builds a procedural waterfront Ferris wheel landmark (rim truss, radial spokes & A-frame legs)."""
    var mb = MeshBuilder()
    var ns = max(8, spokes)
    var tau = Float32(6.28318530)
    var rim_t = Float32(2.4)
    var half_d = Float32(3.0)

    # Outer rim segments
    for i in range(ns):
        var a0 = Float32(i) / Float32(ns) * tau
        var a1 = Float32((i + 1) % ns) / Float32(ns) * tau
        var c0 = cos(a0); var s0 = sin(a0)
        var c1 = cos(a1); var s1 = sin(a1)
        var p00 = Vec3(center.x + c0 * radius_m, center.y + s0 * radius_m, center.z - half_d)
        var p01 = Vec3(center.x + c1 * radius_m, center.y + s1 * radius_m, center.z - half_d)
        var p10 = Vec3(center.x + c0 * (radius_m - rim_t), center.y + s0 * (radius_m - rim_t), center.z + half_d)
        var p11 = Vec3(center.x + c1 * (radius_m - rim_t), center.y + s1 * (radius_m - rim_t), center.z + half_d)
        var nrm = Vec3(0.0, 0.0, 1.0)
        var v0 = mb.add_vertex(p00, nrm, Float32(0.0), Float32(0.0))
        var v1 = mb.add_vertex(p01, nrm, Float32(1.0), Float32(0.0))
        var v2 = mb.add_vertex(p11, nrm, Float32(1.0), Float32(1.0))
        var v3 = mb.add_vertex(p10, nrm, Float32(0.0), Float32(1.0))
        mb.add_quad(v0, v1, v2, v3)

        # Radial spoke ribbon from hub to rim
        var sw = Float32(0.65)
        var rx = -s0 * sw
        var ry = c0 * sw
        var s0_i = mb.add_vertex(Vec3(center.x - rx, center.y - ry, center.z), nrm, Float32(0.0), Float32(0.0))
        var s1_i = mb.add_vertex(Vec3(center.x + rx, center.y + ry, center.z), nrm, Float32(1.0), Float32(0.0))
        var s2_i = mb.add_vertex(Vec3(center.x + c0 * radius_m + rx, center.y + s0 * radius_m + ry, center.z), nrm, Float32(1.0), Float32(1.0))
        var s3_i = mb.add_vertex(Vec3(center.x + c0 * radius_m - rx, center.y + s0 * radius_m - ry, center.z), nrm, Float32(0.0), Float32(1.0))
        mb.add_quad(s0_i, s1_i, s2_i, s3_i)

    # A-frame support legs down to ground Y = 0
    var leg_spread = radius_m * Float32(0.55)
    var n_leg = Vec3(0.0, 0.0, 1.0)
    for side in range(-1, 2, 2):
        var sx = Float32(side) * leg_spread
        var l0 = mb.add_vertex(Vec3(center.x - Float32(2.0), center.y, center.z), n_leg, Float32(0.0), Float32(0.0))
        var l1 = mb.add_vertex(Vec3(center.x + Float32(2.0), center.y, center.z), n_leg, Float32(1.0), Float32(0.0))
        var l2 = mb.add_vertex(Vec3(center.x + sx + Float32(2.5), Float32(0.0), center.z), n_leg, Float32(1.0), Float32(1.0))
        var l3 = mb.add_vertex(Vec3(center.x + sx - Float32(2.5), Float32(0.0), center.z), n_leg, Float32(0.0), Float32(1.0))
        mb.add_quad(l0, l1, l2, l3)

    return mb^.finish()


def build_waterfront_props_mesh() -> NativeMesh:
    """Builds Yokohama waterfront dressing: quay piers, moored boats, roller coaster loop & expressway."""
    var mb = MeshBuilder()
    var n_up = Vec3(0.0, 1.0, 0.0)

    # 1. Waterfront quay promenade deck & Red Brick pier aprons (Y = 0..2.2m)
    var quay = List[Vec2]()
    quay.append(Vec2(-540.0, -72.0))
    quay.append(Vec2(540.0, -72.0))
    quay.append(Vec2(540.0, -820.0))
    quay.append(Vec2(-540.0, -820.0))
    _append_extruded_ring(mb, quay, Float32(-1.5), Float32(2.2), Float32(1.0))

    # Three finger piers extending into the bay (Z = -72 .. +18m)
    for pi in range(3):
        var px = Float32(-150.0) + Float32(pi) * Float32(140.0)
        var pier = List[Vec2]()
        pier.append(Vec2(px - Float32(14.0), Float32(18.0)))
        pier.append(Vec2(px + Float32(14.0), Float32(18.0)))
        pier.append(Vec2(px + Float32(14.0), Float32(-72.0)))
        pier.append(Vec2(px - Float32(14.0), Float32(-72.0)))
        _append_extruded_ring(mb, pier, Float32(-1.0), Float32(1.8), Float32(1.0))

    # 2. Six moored excursion boats/yachts along the waterfront piers
    for bi in range(6):
        var bx = Float32(-175.0) + Float32(bi) * Float32(58.0)
        var bz = Float32(-18.0) + Float32((bi % 3) * 14)
        var hull = List[Vec2]()
        hull.append(Vec2(bx - Float32(3.5), bz - Float32(9.0)))
        hull.append(Vec2(bx + Float32(3.5), bz - Float32(9.0)))
        hull.append(Vec2(bx + Float32(4.2), bz + Float32(5.0)))
        hull.append(Vec2(bx, bz + Float32(11.0)))  # pointed bow
        hull.append(Vec2(bx - Float32(4.2), bz + Float32(5.0)))
        _append_extruded_ring(mb, hull, Float32(-0.4), Float32(2.4), Float32(0.88))
        var cabin = List[Vec2]()
        cabin.append(Vec2(bx - Float32(2.4), bz - Float32(5.0)))
        cabin.append(Vec2(bx + Float32(2.4), bz - Float32(5.0)))
        cabin.append(Vec2(bx + Float32(2.4), bz + Float32(3.0)))
        cabin.append(Vec2(bx - Float32(2.4), bz + Float32(3.0)))
        _append_extruded_ring(mb, cabin, Float32(2.4), Float32(5.2), Float32(0.82))

    # 3. Elevated coastal expressway viaduct spanning behind the waterfront (Y = 12..14.5m)
    var hwy = List[Vec2]()
    hwy.append(Vec2(-520.0, -118.0))
    hwy.append(Vec2(520.0, -118.0))
    hwy.append(Vec2(520.0, -132.0))
    hwy.append(Vec2(-520.0, -132.0))
    _append_extruded_ring(mb, hwy, Float32(11.5), Float32(14.0), Float32(1.0))

    # 4. Looping waterfront roller coaster track beside the Ferris wheel (X = 35..140, Z = -98)
    var track_segs = 32
    var tau = Float32(6.28318530)
    for si in range(track_segs):
        var t0 = Float32(si) / Float32(track_segs)
        var t1 = Float32(si + 1) / Float32(track_segs)
        var x0 = Float32(32.0) + t0 * Float32(105.0)
        var x1 = Float32(32.0) + t1 * Float32(105.0)
        var y0 = Float32(14.0) + Float32(18.0) * sin(t0 * tau * Float32(1.5)) * sin(t0 * tau * Float32(1.5))
        var y1 = Float32(14.0) + Float32(18.0) * sin(t1 * tau * Float32(1.5)) * sin(t1 * tau * Float32(1.5))
        var z0 = Float32(-96.0) + Float32(10.0) * cos(t0 * tau)
        var z1 = Float32(-96.0) + Float32(10.0) * cos(t1 * tau)
        var v0 = mb.add_vertex(Vec3(x0, y0, z0 - Float32(1.4)), n_up, Float32(0.0), Float32(0.0))
        var v1 = mb.add_vertex(Vec3(x1, y1, z1 - Float32(1.4)), n_up, Float32(1.0), Float32(0.0))
        var v2 = mb.add_vertex(Vec3(x1, y1, z1 + Float32(1.4)), n_up, Float32(1.0), Float32(1.0))
        var v3 = mb.add_vertex(Vec3(x0, y0, z0 + Float32(1.4)), n_up, Float32(0.0), Float32(1.0))
        mb.add_quad(v0, v1, v2, v3)

    return mb^.finish()


@fieldwise_init
struct UrbanParcel(Copyable, ImplicitlyCopyable, Movable):
    """Single subdivided urban building lot within a street block."""

    var origin: Vec3
    var width_m: Float32
    var depth_m: Float32
    var yaw_rad: Float32
    var stories: Int
    var seed: Int


struct UrbanBlockOutput(Copyable, Movable):
    """Synthesized street block combining OBB parcels, 4-sided portal-carved CGA facades, interiors,
    rooftop/street `arch_kit` dressing, and mounted windowbox/billboard `NativeMesh` + `NativeTexture` atlases."""

    var parcels: List[UrbanParcel]
    var buildings: List[CgaBuildingWithInterior]
    var combined_mesh: NativeMesh
    var street_props_mesh: NativeMesh
    var rooftop_kits_mesh: NativeMesh
    var windowbox_facade_mesh: NativeMesh
    var billboard_sign_mesh: NativeMesh
    var textures: List[NativeTexture]
    var windowbox_albedo_tex_idx: Int
    var windowbox_normal_tex_idx: Int
    var windowbox_orm_tex_idx: Int
    var windowbox_emissive_tex_idx: Int
    var billboard_tex_idx: Int
    var windowbox_albedo_512: List[UInt32]
    var windowbox_normal_512: List[UInt32]
    var windowbox_orm_512: List[UInt32]
    var windowbox_emissive_512: List[UInt32]
    var billboard_rgba_512: List[UInt32]

    def __init__(out self):
        self.parcels = List[UrbanParcel]()
        self.buildings = List[CgaBuildingWithInterior]()
        self.combined_mesh = NativeMesh()
        self.street_props_mesh = NativeMesh()
        self.rooftop_kits_mesh = NativeMesh()
        self.windowbox_facade_mesh = NativeMesh()
        self.billboard_sign_mesh = NativeMesh()
        self.textures = List[NativeTexture]()
        self.windowbox_albedo_tex_idx = -1
        self.windowbox_normal_tex_idx = -1
        self.windowbox_orm_tex_idx = -1
        self.windowbox_emissive_tex_idx = -1
        self.billboard_tex_idx = -1
        self.windowbox_albedo_512 = List[UInt32]()
        self.windowbox_normal_512 = List[UInt32]()
        self.windowbox_orm_512 = List[UInt32]()
        self.windowbox_emissive_512 = List[UInt32]()
        self.billboard_rgba_512 = List[UInt32]()


def _make_native_texture_512(pixels: List[UInt32]) -> NativeTexture:
    var tex = NativeTexture()
    tex.width = 512
    tex.height = 512
    tex.pixels = pixels.copy()
    tex.mime = "image/raw-argb"
    return tex^


def _append_textured_quad_local(
    mut mb: MeshBuilder,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    nrm: Vec3,
    u0: Float32,
    v0: Float32,
    u1: Float32,
    v1: Float32,
):
    var i0 = mb.add_vertex(p0, nrm, u0, v1, 0xFFFFFFFF)
    var i1 = mb.add_vertex(p1, nrm, u1, v1, 0xFFFFFFFF)
    var i2 = mb.add_vertex(p2, nrm, u1, v0, 0xFFFFFFFF)
    var i3 = mb.add_vertex(p3, nrm, u0, v0, 0xFFFFFFFF)
    mb.add_quad(i0, i1, i2, i3)


@always_inline
def _face_local_to_parcel(
    face_idx: Int, u: Float32, y: Float32, z: Float32, hw: Float32, hd: Float32
) -> Vec3:
    var z_off = CGA_FACADE_SHELL_Z_BIAS_M + z
    if face_idx == 0:
        return Vec3(u, y, hd + z_off)
    if face_idx == 1:
        return Vec3(hw + z_off, y, -u)
    if face_idx == 2:
        return Vec3(-u, y, -hd - z_off)
    return Vec3(-hw - z_off, y, u)


@always_inline
def _face_normal_parcel(face_idx: Int) -> Vec3:
    if face_idx == 0:
        return Vec3(0.0, 0.0, 1.0)
    if face_idx == 1:
        return Vec3(1.0, 0.0, 0.0)
    if face_idx == 2:
        return Vec3(0.0, 0.0, -1.0)
    return Vec3(-1.0, 0.0, 0.0)


def _emit_windowbox_aperture_strip(
    mut mb: MeshBuilder,
    face_idx: Int,
    x0: Float32,
    x1: Float32,
    ry0: Float32,
    ry1: Float32,
    wb_z: Float32,
    hw: Float32,
    hd: Float32,
    tile_col: Int,
    tile_row: Int,
):
    """Emits one recessed per-bay windowbox quad inside the glazed window aperture, strictly behind
    solid cladding/mullions and outside any portal opening (`#078`)."""
    var seg_w = x1 - x0
    var bh = ry1 - ry0
    if seg_w <= Float32(0.08) or bh <= Float32(0.08):
        return
    var sill_h = max(Float32(0.18), min(Float32(0.95), bh * Float32(0.28)))
    var head_h = max(Float32(0.14), min(Float32(0.45), bh * Float32(0.12)))
    if sill_h + head_h >= bh - Float32(0.22):
        return
    var cheek_w = min(Float32(0.12), seg_w * Float32(0.10))
    var qx0 = x0 + cheek_w
    var qx1 = x1 - cheek_w
    var qy0 = ry0 + sill_h
    var qy1 = ry1 - head_h
    if qx1 <= qx0 + Float32(0.05) or qy1 <= qy0 + Float32(0.05):
        return
    var nrm = _face_normal_parcel(face_idx)
    var p0 = _face_local_to_parcel(face_idx, qx0, qy0, wb_z, hw, hd)
    var p1 = _face_local_to_parcel(face_idx, qx1, qy0, wb_z, hw, hd)
    var p2 = _face_local_to_parcel(face_idx, qx1, qy1, wb_z, hw, hd)
    var p3 = _face_local_to_parcel(face_idx, qx0, qy1, wb_z, hw, hd)
    var tx = tile_col & 3
    var ty = tile_row & 3
    var u0 = Float32(tx) * Float32(0.25)
    var v0 = Float32(ty) * Float32(0.25)
    _append_textured_quad_local(
        mb, p0, p1, p2, p3, nrm, u0, v0, u0 + Float32(0.25), v0 + Float32(0.25)
    )


def _build_parcel_windowbox_quads(
    p: UrbanParcel,
    story_h: Float32,
    portals: List[PortalSpec] = List[PortalSpec](),
) -> NativeMesh:
    """Builds per-bay recessed interior-windowbox aperture quads at `wall_z - 0.015 m` behind
    exterior cladding & mullions, strictly clipped against `portals` on all 4 facades (`#078`)."""
    var mb = MeshBuilder(base_color=0xFFFFFFFF, roughness=0.22, metallic=0.10)
    var w = max(Float32(6.0), p.width_m)
    var d = max(Float32(6.0), p.depth_m)
    var st = max(1, min(10, p.stories))
    var sh = max(Float32(2.8), story_h)
    var h = Float32(st) * sh
    var hw = w * Float32(0.5)
    var hd = d * Float32(0.5)
    var p_rad = Float32(0.24)
    var fac_h = max(Float32(1.2), h - Float32(0.04))
    var fac_w_x = max(Float32(2.0), w - p_rad * Float32(0.8))
    var fac_w_z = max(Float32(2.0), d - p_rad * Float32(0.8))
    var bw = Float32(2.4)
    var cols_x = max(2, min(12, Int(w / bw)))
    var cols_z = max(2, min(12, Int(d / bw)))
    # Recessed strictly behind exterior cladding (`wall_z + wall_half_d = 0.11 m`) & mullions (`0.15..0.22 m`)
    var wb_z = CGA_FACADE_WALL_Z_M - Float32(0.015)

    var eff_portals = portals.copy()
    if len(eff_portals) == 0:
        var ew = max(Float32(1.0), min(w * Float32(0.4), Float32(1.8)))
        var eh = min(Float32(2.6), h / Float32(st) * Float32(0.82))
        eff_portals.append(PortalSpec(0, Float32(0.0), Float32(0.0), ew, eh, 0, True))

    var seed_base = abs(p.seed)
    for face_idx in range(4):
        var fw = fac_w_x if (face_idx == 0 or face_idx == 2) else fac_w_z
        var n_cols = cols_x if (face_idx == 0 or face_idx == 2) else cols_z
        var fhw = max(Float32(2.0), fw * Float32(0.5))

        var face_portals = List[PortalSpec]()
        for pi in range(len(eff_portals)):
            if eff_portals[pi].face == face_idx:
                face_portals.append(eff_portals[pi])
        for i in range(1, len(face_portals)):
            var key = face_portals[i]
            var key_u = key.center_u - key.width_m * Float32(0.5)
            var j = i - 1
            while j >= 0 and (face_portals[j].center_u - face_portals[j].width_m * Float32(0.5)) > key_u:
                face_portals[j + 1] = face_portals[j]
                j -= 1
            face_portals[j + 1] = key

        for r in range(st):
            var ry0 = (Float32(r) / Float32(st)) * fac_h
            var ry1 = (Float32(r + 1) / Float32(st)) * fac_h
            for c in range(n_cols):
                var cx0 = -fhw + (Float32(c) / Float32(n_cols)) * (fhw * Float32(2.0))
                var cx1 = -fhw + (Float32(c + 1) / Float32(n_cols)) * (fhw * Float32(2.0))
                var cur_x = cx0
                for pi in range(len(face_portals)):
                    var pr = face_portals[pi]
                    var py0 = max(ry0, pr.y_bottom)
                    var py1 = min(ry1, pr.y_bottom + pr.height_m)
                    if py1 <= py0 + Float32(0.04):
                        continue
                    var pu0 = max(cur_x, pr.center_u - pr.width_m * Float32(0.5))
                    var pu1 = min(cx1, pr.center_u + pr.width_m * Float32(0.5))
                    if pu1 <= pu0 + Float32(0.04):
                        continue
                    if pu0 > cur_x + Float32(0.08):
                        _emit_windowbox_aperture_strip(
                            mb, face_idx, cur_x, pu0, ry0, ry1, wb_z, hw, hd,
                            seed_base + c + face_idx, (seed_base >> 2) + r,
                        )
                    cur_x = max(cur_x, pu1)
                if cx1 > cur_x + Float32(0.08):
                    _emit_windowbox_aperture_strip(
                        mb, face_idx, cur_x, cx1, ry0, ry1, wb_z, hw, hd,
                        seed_base + c + face_idx, (seed_base >> 2) + r,
                    )

    var m = mb^.finish()
    _transform_urban_mesh(m, p.origin, p.yaw_rad)
    return m^


def _build_parcel_billboard_panel(p: UrbanParcel, story_h: Float32) -> NativeMesh:
    """Mounts a UV-mapped cyber-billboard signboard onto the street-facing `+Z` upper parapet of parcel `p`."""
    var mb = MeshBuilder(base_color=0xFFFFFFFF, roughness=0.30, metallic=0.25)
    var bw = min(Float32(5.2), max(Float32(2.4), p.width_m * Float32(0.42)))
    var bh = min(Float32(2.4), story_h * Float32(0.68))
    var y0 = Float32(max(1, p.stories - 1)) * story_h + Float32(0.45)
    var y1 = y0 + bh
    var z_face = p.depth_m * Float32(0.5) + Float32(0.32)
    var hbw = bw * Float32(0.5)
    # Front illuminated billboard face (full [0..1]^2 UV for 512x512 billboard atlas)
    _append_textured_quad_local(
        mb,
        Vec3(-hbw, y0, z_face), Vec3(hbw, y0, z_face), Vec3(hbw, y1, z_face), Vec3(-hbw, y1, z_face),
        Vec3(0.0, 0.0, 1.0), Float32(0.0), Float32(0.0), Float32(1.0), Float32(1.0),
    )
    # Backing bezel & wall brackets
    mb.add_beveled_box(
        Vec3(0.0, (y0 + y1) * Float32(0.5), z_face - Float32(0.08)),
        Vec3(hbw + Float32(0.08), bh * Float32(0.5) + Float32(0.08), Float32(0.06)),
        bevel=0.015,
        color=0xFF28303C,
    )
    var m = mb^.finish()
    _transform_urban_mesh(m, p.origin, p.yaw_rad)
    return m^


def _transform_urban_mesh(mut m: NativeMesh, offset: Vec3, yaw_rad: Float32):
    var cy = cos(yaw_rad)
    var sy = sin(yaw_rad)
    var vc = m.vertex_count()
    for i in range(vc):
        var px = m.positions[i * 3]
        var py = m.positions[i * 3 + 1]
        var pz = m.positions[i * 3 + 2]
        m.positions[i * 3] = px * cy + pz * sy + offset.x
        m.positions[i * 3 + 1] = py + offset.y
        m.positions[i * 3 + 2] = -px * sy + pz * cy + offset.z
    if len(m.normals) == vc * 3:
        for i in range(vc):
            var nx = m.normals[i * 3]
            var ny = m.normals[i * 3 + 1]
            var nz = m.normals[i * 3 + 2]
            m.normals[i * 3] = nx * cy + nz * sy
            m.normals[i * 3 + 1] = ny
            m.normals[i * 3 + 2] = -nx * sy + nz * cy


def _rotate_xz_offset(origin: Vec3, lx: Float32, lz: Float32, yaw_rad: Float32) -> Vec3:
    var cy = cos(yaw_rad)
    var sy = sin(yaw_rad)
    return Vec3(origin.x + lx * cy + lz * sy, origin.y, origin.z - lx * sy + lz * cy)


def subdivide_urban_block_parcels(
    block_origin: Vec3 = Vec3(),
    block_width_m: Float32 = Float32(48.0),
    block_depth_m: Float32 = Float32(36.0),
    sidewalk_margin_m: Float32 = Float32(3.0),
    target_parcel_w_m: Float32 = Float32(14.0),
    stories_min: Int = 2,
    stories_max: Int = 5,
    seed: Int = 2026,
    block_yaw_rad: Float32 = Float32(0.0),
) -> List[UrbanParcel]:
    """Subdivides an oriented (OBB) city street block into dual-facing buildable architectural parcels."""
    var out = List[UrbanParcel]()
    var usable_w = max(Float32(8.0), block_width_m - sidewalk_margin_m * Float32(2.0))
    var usable_d = max(Float32(8.0), block_depth_m - sidewalk_margin_m * Float32(2.0))
    var cols = max(1, min(12, Int(usable_w / max(Float32(6.0), target_parcel_w_m))))
    var rows = 2 if usable_d >= Float32(16.0) else 1
    var lot_w = usable_w / Float32(cols)
    var lot_d = usable_d / Float32(rows)
    var gap = Float32(1.4)
    var s_lo = max(1, stories_min)
    var s_hi = max(s_lo, stories_max)

    var idx = 0
    for r in range(rows):
        var lz = -usable_d * Float32(0.5) + (Float32(r) + Float32(0.5)) * lot_d
        var local_yaw = Float32(0.0) if (r == rows - 1) else Float32(3.14159265)
        var yaw = block_yaw_rad + local_yaw
        for c in range(cols):
            var lx = -usable_w * Float32(0.5) + (Float32(c) + Float32(0.5)) * lot_w
            var world_pos = _rotate_xz_offset(block_origin, lx, lz, block_yaw_rad)
            var h_rnd = _hash01(idx, 11, UInt32(max(1, seed)))
            var st = s_lo + Int(h_rnd * Float32(s_hi - s_lo + 1))
            st = min(s_hi, max(s_lo, st))
            out.append(
                UrbanParcel(
                    world_pos,
                    max(Float32(6.0), lot_w - gap),
                    max(Float32(6.0), lot_d - gap),
                    yaw,
                    st,
                    seed + idx * 101,
                )
            )
            idx += 1
    return out^


def _sample_parcel_terrain_bounds(
    terrain: TerrainField,
    center: Vec3,
    w: Float32,
    d: Float32,
    yaw_rad: Float32,
) -> Tuple[Float32, Float32]:
    """Samples terrain elevation at the OBB parcel center and 4 rotated corners, returning `(center_y, min_corner_y)`."""
    var hw = w * Float32(0.5)
    var hd = d * Float32(0.5)
    var h_c = terrain.sample_height(center.x, center.z)
    var c0 = _rotate_xz_offset(center, -hw, -hd, yaw_rad)
    var c1 = _rotate_xz_offset(center, hw, -hd, yaw_rad)
    var c2 = _rotate_xz_offset(center, hw, hd, yaw_rad)
    var c3 = _rotate_xz_offset(center, -hw, hd, yaw_rad)
    var h0 = terrain.sample_height(c0.x, c0.z)
    var h1 = terrain.sample_height(c1.x, c1.z)
    var h2 = terrain.sample_height(c2.x, c2.z)
    var h3 = terrain.sample_height(c3.x, c3.z)
    var h_min = min(min(h0, h1), min(h2, h3))
    return (h_c, min(h_c, h_min))


def _build_cga_urban_block_impl(
    block_origin: Vec3,
    block_width_m: Float32,
    block_depth_m: Float32,
    include_interiors: Bool,
    seed: Int,
    block_yaw_rad: Float32,
    bake_atlases: Bool,
    has_terrain: Bool,
    terrain: TerrainField,
) -> UrbanBlockOutput:
    var out = UrbanBlockOutput()
    var origin_y = terrain.sample_height(block_origin.x, block_origin.z) if has_terrain else block_origin.y
    var snapped_origin = Vec3(block_origin.x, origin_y, block_origin.z)
    out.parcels = subdivide_urban_block_parcels(
        snapped_origin,
        block_width_m,
        block_depth_m,
        Float32(3.0),
        Float32(14.0),
        2,
        4,
        seed,
        block_yaw_rad,
    )

    var parts = List[NativeMesh]()
    var street_parts = List[NativeMesh]()
    var roof_parts = List[NativeMesh]()

    # OBB sidewalk plinth snapped cleanly to terrain slope
    var curb_h = Float32(0.24)
    if has_terrain:
        var b_sample = _sample_parcel_terrain_bounds(terrain, snapped_origin, block_width_m, block_depth_m, block_yaw_rad)
        curb_h = max(Float32(0.32), (b_sample[0] - b_sample[1]) + Float32(0.4))
    var curb = box(block_width_m, curb_h, block_depth_m)
    _transform_urban_mesh(curb, Vec3(snapped_origin.x, origin_y - curb_h * Float32(0.5), snapped_origin.z), block_yaw_rad)
    parts.append(curb^)

    var tallest_idx = 0
    var tallest_stories = 0
    for pi in range(len(out.parcels)):
        if out.parcels[pi].stories > tallest_stories:
            tallest_stories = out.parcels[pi].stories
            tallest_idx = pi

    for pi in range(len(out.parcels)):
        var p = out.parcels[pi]
        var style = BuildingStyle()
        style.stories = p.stories
        style.story_height = Float32(3.4)
        if has_terrain:
            var ps = _sample_parcel_terrain_bounds(terrain, p.origin, p.width_m, p.depth_m, p.yaw_rad)
            p.origin.y = ps[0]
            out.parcels[pi] = p
            style.plinth_depth = max(Float32(1.2), (ps[0] - ps[1]) + Float32(0.65))
        var sc = ScopeBox(p.origin, Vec3(p.width_m, Float32(p.stories) * style.story_height, p.depth_m), p.yaw_rad)
        var bldg = eval_cga_building_facades(sc, style, include_interiors, 4, p.seed, pi + 1)
        parts.append(bldg.combined_mesh.copy())

        # Rooftop arch_kit dressing (HVAC chiller + helipad on tallest flat-top tower)
        var roof_y = p.origin.y + Float32(p.stories) * style.story_height + Float32(0.26)
        if p.stories >= 3:
            roof_y += style.story_height * Float32(0.85)
        var hvac = build_rooftop_hvac_chiller()
        var hvac_pos = _rotate_xz_offset(Vec3(p.origin.x, roof_y, p.origin.z), p.width_m * Float32(0.18), Float32(0.0), p.yaw_rad)
        _transform_urban_mesh(hvac, hvac_pos, p.yaw_rad)
        roof_parts.append(hvac.copy())
        parts.append(hvac^)
        if pi == tallest_idx and min(p.width_m, p.depth_m) >= Float32(9.0):
            var pad_r = min(Float32(3.6), min(p.width_m, p.depth_m) * Float32(0.26))
            var helipad = build_rooftop_vtol_helipad(pad_r)
            var pad_pos = _rotate_xz_offset(Vec3(p.origin.x, roof_y + Float32(0.06), p.origin.z), -p.width_m * Float32(0.12), Float32(0.0), p.yaw_rad)
            _transform_urban_mesh(helipad, pad_pos, p.yaw_rad)
            roof_parts.append(helipad.copy())
            parts.append(helipad^)

        out.buildings.append(bldg^)

    # Street-level arch_kit furniture along the OBB sidewalk perimeter snapped to terrain
    var hw = block_width_m * Float32(0.5) - Float32(1.1)
    var hd = block_depth_m * Float32(0.5) - Float32(1.1)
    var corner_coords: List[Tuple[Float32, Float32, Float32]] = [
        (-hw, hd, block_yaw_rad),
        (hw, -hd, block_yaw_rad + Float32(3.14159265)),
    ]
    for ci in range(len(corner_coords)):
        var pos = _rotate_xz_offset(snapped_origin, corner_coords[ci][0], corner_coords[ci][1], block_yaw_rad)
        if has_terrain:
            pos.y = terrain.sample_height(pos.x, pos.z)
        var cant = build_street_traffic_cantilever()
        _transform_urban_mesh(cant, pos, corner_coords[ci][2])
        street_parts.append(cant.copy())
        parts.append(cant^)

    var shelter_pos = _rotate_xz_offset(snapped_origin, Float32(0.0), hd, block_yaw_rad)
    if has_terrain:
        shelter_pos.y = terrain.sample_height(shelter_pos.x, shelter_pos.z)
    var shelter = build_transit_shelter()
    _transform_urban_mesh(shelter, shelter_pos, block_yaw_rad)
    street_parts.append(shelter.copy())
    parts.append(shelter^)

    var bollard_lx: List[Float32] = [-hw * Float32(0.55), hw * Float32(0.55), -hw * Float32(0.55), hw * Float32(0.55)]
    var bollard_lz: List[Float32] = [hd, hd, -hd, -hd]
    for bi in range(len(bollard_lx)):
        var bpos = _rotate_xz_offset(snapped_origin, bollard_lx[bi], bollard_lz[bi], block_yaw_rad)
        if has_terrain:
            bpos.y = terrain.sample_height(bpos.x, bpos.z)
        var bol = build_street_bollard_and_grate()
        _transform_urban_mesh(bol, bpos, block_yaw_rad)
        street_parts.append(bol.copy())
        parts.append(bol^)

    if len(street_parts) > 0:
        out.street_props_mesh = merge(street_parts)
        out.street_props_mesh.ensure_bounds()
    if len(roof_parts) > 0:
        out.rooftop_kits_mesh = merge(roof_parts)
        out.rooftop_kits_mesh.ensure_bounds()

    if bake_atlases:
        var wb = bake_interior_windowbox_atlas_512()
        out.windowbox_albedo_512 = wb[0].copy()
        out.windowbox_normal_512 = pack_windowbox_normal_argb_512(wb[1])
        out.windowbox_orm_512 = wb[2].copy()
        out.windowbox_emissive_512 = bake_windowbox_emissive_rgb_512(wb[0], wb[2])
        out.billboard_rgba_512 = bake_cyber_billboard_512(abs(seed) % 8)

        out.windowbox_albedo_tex_idx = len(out.textures)
        out.textures.append(_make_native_texture_512(out.windowbox_albedo_512))
        out.windowbox_normal_tex_idx = len(out.textures)
        out.textures.append(_make_native_texture_512(out.windowbox_normal_512))
        out.windowbox_orm_tex_idx = len(out.textures)
        out.textures.append(_make_native_texture_512(out.windowbox_orm_512))
        out.windowbox_emissive_tex_idx = len(out.textures)
        out.textures.append(_make_native_texture_512(out.windowbox_emissive_512))
        out.billboard_tex_idx = len(out.textures)
        out.textures.append(_make_native_texture_512(out.billboard_rgba_512))

        var wb_parts = List[NativeMesh](capacity=len(out.parcels))
        var bb_parts = List[NativeMesh](capacity=len(out.parcels))
        for pi in range(len(out.parcels)):
            var p = out.parcels[pi]
            wb_parts.append(_build_parcel_windowbox_quads(p, Float32(3.4), out.buildings[pi].portals))
            bb_parts.append(_build_parcel_billboard_panel(p, Float32(3.4)))
        if len(wb_parts) > 0:
            out.windowbox_facade_mesh = merge(wb_parts)
            out.windowbox_facade_mesh.name = "urban_windowbox_facades"
            out.windowbox_facade_mesh.texture = out.windowbox_albedo_tex_idx
            out.windowbox_facade_mesh.normal_orm_texture = out.windowbox_normal_tex_idx
            out.windowbox_facade_mesh.orm_texture = out.windowbox_orm_tex_idx
            out.windowbox_facade_mesh.emissive_texture = out.windowbox_emissive_tex_idx
            out.windowbox_facade_mesh.emissive_color = Vec3(1.0, 0.92, 0.78)
            out.windowbox_facade_mesh.emissive_strength = Float32(1.4)
            out.windowbox_facade_mesh.ensure_bounds()
        if len(bb_parts) > 0:
            out.billboard_sign_mesh = merge(bb_parts)
            out.billboard_sign_mesh.name = "urban_billboard_signs"
            out.billboard_sign_mesh.texture = out.billboard_tex_idx
            out.billboard_sign_mesh.emissive_texture = out.billboard_tex_idx
            out.billboard_sign_mesh.emissive_color = Vec3(1.0, 1.0, 1.0)
            out.billboard_sign_mesh.emissive_strength = Float32(1.8)
            out.billboard_sign_mesh.ensure_bounds()

    out.combined_mesh = merge(parts)
    out.combined_mesh.ensure_bounds()
    return out^


def build_cga_urban_block(
    block_origin: Vec3 = Vec3(),
    block_width_m: Float32 = Float32(48.0),
    block_depth_m: Float32 = Float32(36.0),
    include_interiors: Bool = True,
    seed: Int = 2026,
    block_yaw_rad: Float32 = Float32(0.0),
    bake_atlases: Bool = True,
) -> UrbanBlockOutput:
    """Synthesizes an oriented street block: OBB parcels, 4-sided portal-carved CGA facades & interiors,
    rooftop/street `arch_kit` props, and baked windowbox/billboard 512² atlases."""
    return _build_cga_urban_block_impl(
        block_origin,
        block_width_m,
        block_depth_m,
        include_interiors,
        seed,
        block_yaw_rad,
        bake_atlases,
        False,
        TerrainField(),
    )


def build_cga_urban_block_on_terrain(
    terrain: TerrainField,
    block_origin: Vec3 = Vec3(),
    block_width_m: Float32 = Float32(48.0),
    block_depth_m: Float32 = Float32(36.0),
    include_interiors: Bool = True,
    seed: Int = 2026,
    block_yaw_rad: Float32 = Float32(0.0),
    bake_atlases: Bool = True,
) -> UrbanBlockOutput:
    """Synthesizes a terrain-snapped OBB street block with adaptive foundation plinths, rooftop/street kits,
    and baked interior windowbox + cyber billboard atlases."""
    return _build_cga_urban_block_impl(
        block_origin,
        block_width_m,
        block_depth_m,
        include_interiors,
        seed,
        block_yaw_rad,
        bake_atlases,
        terrain.nx >= 2 and terrain.nz >= 2,
        terrain,
    )

