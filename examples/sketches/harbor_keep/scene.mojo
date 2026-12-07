"""Medieval Coastal Harbor Keep — Master-Craft Scene Assembly (`examples/sketches/harbor_keep/scene.mojo`).

Features:
- Pure-Mojo generated golden-hour Radiance `.hdr` coastal IBL probe + low raking warm sun
- Real mirrored waterfront reflections beneath a 512x512 normal-mapped rippled translucent sea
  (matching Crown of Salt's photographic WebGL2 + Vulkan water quality)
- Wide sun-splashed cobblestone quay plaza packed with market stalls, slatted crates, hooped
  barrels, burlap grain sacks, wooden cart, crimson banner & cloaked dockworkers
- 30 densely clustered diagonal-braced half-timbered houses with dormers & feathered drifting
  RGBA chimney smoke plumes (visible in both WebGL2 browser and native Vulkan!)
- Stratified craggy coastal cliff + curved weathered limestone fortress with buttressed Keep

Screen orientation (looking along -Z):
  +X = Screen LEFT (village hillside, wide cobblestone quay, market stalls, cliffside fortress)
  -X = Screen RIGHT (calm rippled coastal bay, outer sailing jetty, misty distant headland)

100% Pure Mojo 1.2 — zero external binary assets or C/C++ wrapper libraries.
"""
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.noise import fbm2d
from flint.procedural.textures import mat_emissive, mat_pbr
from flint.render.material_graph import MAT_FLAG_ALPHA_BLEND, MAT_FLAG_DOUBLE_SIDED
from flint.sketch import Stage3D, StageMaterial

from architecture import (
    DEG,
    TAU,
    add_barrel,
    add_beam_between,
    add_box_rot,
    add_burlap_sack,
    add_coastal_bush,
    add_cylinder,
    add_half_timber_house,
    add_market_stall,
    add_quad_v,
    add_rope_coil,
    add_villager,
    build_castle_fortress,
    build_cliff_headland,
    build_distant_headland,
    build_foreground_arch,
    build_longboat_meshes,
)
from textures import HarborCavityBaker, HarborMaterials, ensure_harbor_hdr_probe, hash2d
from town import (
    add_castle_approach_gatehouse_and_bailey,
    add_grande_rue_and_chapel,
    add_harbor_crane,
    add_market_square,
    add_shipwright_yard,
)

comptime DOLLY_DURATION_SEC: Float32 = 9.0
comptime HDR_PATH: String = "examples/sketches/harbor_keep/harbor_golden.hdr"


@fieldwise_init
struct AnimatedBoat(Copyable, Movable):
    var hull_handle: Int
    var rig_handle: Int
    var sail_handle: Int
    var refl_hull: Int
    var refl_rig: Int
    var refl_sail: Int
    var base_pos: Vec3
    var base_yaw_deg: Float32
    var phase: Float32
    var bob_amp: Float32
    var roll_amp_deg: Float32


@fieldwise_init
struct HarborGull(Copyable, Movable):
    var handle: Int
    var center: Vec3
    var radius_x: Float32
    var radius_z: Float32
    var speed: Float32
    var phase: Float32


struct HarborSceneState(Copyable, Movable):
    var boats: List[AnimatedBoat]
    var gulls: List[HarborGull]
    var dolly_time: Float32

    def __init__(out self):
        self.boats = List[AnimatedBoat]()
        self.gulls = List[HarborGull]()
        self.dolly_time = Float32(0.0)


def _hillside_y(x: Float32, z: Float32) -> Float32:
    """Analytical village hillside elevation on screen-LEFT (+X) matching `build_cliff_headland()`."""
    var crag = fbm2d(x * Float32(0.085) + Float32(2.3), z * Float32(0.085) - Float32(1.1), octaves=4)
    var slope_edge_x = Float32(13.8) - (Float32(24.0) - z) * Float32(0.18)
    var dist_inland = x - slope_edge_x
    if dist_inland <= Float32(0.0):
        return Float32(1.65)
    return Float32(1.65) + min(Float32(12.2), dist_inland * Float32(0.40)) + (crag - Float32(0.5)) * Float32(0.9)


def _clip_above_water(mesh: NativeMesh, pos_y: Float32 = 0.0) -> NativeMesh:
    """Returns a copy of `mesh` keeping ONLY triangles that extend above waterline `Y = 0`
    and clamping vertices so `y + pos_y >= 0.01`, guaranteeing that mirrored reflections
    (`scale = (1, -1, 1)`) NEVER protrude above the water surface!"""
    var out = mesh.copy()
    var vc = out.vertex_count()
    var min_local_y = Float32(0.01) - pos_y
    var new_idx = List[Int](capacity=len(out.indices))
    for i in range(len(out.indices) // 3):
        var a = out.indices[i * 3]
        var b = out.indices[i * 3 + 1]
        var c = out.indices[i * 3 + 2]
        if a < 0 or b < 0 or c < 0 or a >= vc or b >= vc or c >= vc:
            continue
        var ya = out.positions[a * 3 + 1]
        var yb = out.positions[b * 3 + 1]
        var yc = out.positions[c * 3 + 1]
        # Skip any triangle completely submerged below waterline!
        if ya <= min_local_y and yb <= min_local_y and yc <= min_local_y:
            continue
        new_idx.append(a)
        new_idx.append(b)
        new_idx.append(c)
    for v in range(vc):
        if out.positions[v * 3 + 1] < min_local_y:
            out.positions[v * 3 + 1] = min_local_y
    out.indices = new_idx^
    return out^


def _add_reflection(
    mut stage: Stage3D,
    mesh: NativeMesh,
    material: StageMaterial,
    pos: Vec3 = Vec3(),
    rot_deg: Vec3 = Vec3(),
    name: String = "Harbor reflection",
) -> Int:
    """Mirrors ONLY above-water geometry across `Y = 0` beneath the translucent rippled sea mesh
    for crisp real-time reflections in both WebGL2 Art Gallery and Vulkan (zero submerged ceilings!)."""
    var clipped = _clip_above_water(mesh, pos.y)
    if len(clipped.indices) == 0:
        return -1
    var echo = material.copy()
    echo.asset.flags |= MAT_FLAG_DOUBLE_SIDED
    echo.asset.base_color = echo.asset.base_color * Float32(0.58)
    echo.asset.emissive = echo.asset.emissive * Float32(0.40) + Vec3(0.04, 0.06, 0.09)
    return stage.add(
        clipped,
        echo,
        pos=Vec3(pos.x, -pos.y, pos.z),
        rot_deg=Vec3(-rot_deg.x, rot_deg.y, -rot_deg.z),
        scale=Vec3(1.0, -1.0, 1.0),
        cast_shadows=False,
        name=name,
    )


def _add_waterfront(
    mut stage: Stage3D,
    mesh: NativeMesh,
    material: StageMaterial,
    name: String,
    cast_shadows: Bool = True,
):
    _ = stage.add(mesh, material, name=name, cast_shadows=cast_shadows)
    _ = _add_reflection(stage, mesh, material, name="Harbor reflection")


def _build_harbor_water_and_seabed(mut stage: Stage3D, sea_mat: StageMaterial):
    """Vast dark emerald-navy seabed + triple-mapped anisotropic horizontal coastal sea-chop surface
    over mirrored waterfront reflections — crisp horizontal wind ripples survive mipmapping all the
    way to the horizon in BOTH Vulkan and WebGL2!"""
    # 1. Vast dark emerald-navy seabed extending to Z=-1100
    var bed = MeshBuilder()
    var b0 = bed.add_vertex(Vec3(-1100.0, -28.0, -1100.0), Vec3(0.0, 1.0, 0.0), 0.0, 0.0, 0xFF0A141E)
    var b1 = bed.add_vertex(Vec3(350.0, -28.0, -1100.0), Vec3(0.0, 1.0, 0.0), 1.0, 0.0, 0xFF0C1822)
    var b2 = bed.add_vertex(Vec3(350.0, -28.0, 260.0), Vec3(0.0, 1.0, 0.0), 1.0, 1.0, 0xFF08121A)
    var b3 = bed.add_vertex(Vec3(-1100.0, -28.0, 260.0), Vec3(0.0, 1.0, 0.0), 0.0, 1.0, 0xFF0A141E)
    bed.add_quad(b0, b3, b2, b1)
    _ = stage.add(bed^.finish(), mat_pbr(Vec3(0.04, 0.09, 0.14), roughness=Float32(0.92)), cast_shadows=False, name="Harbor seabed")

    # 2. Level sea surface mesh carrying triple-mapped horizontal sea ripples (albedo + normal + ORM)
    var water = MeshBuilder()
    comptime NX = 56
    comptime NZ = 56
    var x0 = Float32(-680.0)
    var x1 = Float32(95.0)
    var z0 = Float32(-680.0)
    var z1 = Float32(110.0)
    var start = water.mesh.vertex_count()
    for iz in range(NZ + 1):
        var vz = Float32(iz) / Float32(NZ)
        var t_near = Float32(1.0) - vz
        var z = z1 - (t_near * t_near * Float32(0.75) + t_near * Float32(0.25)) * (z1 - z0)
        for ix in range(NX + 1):
            var ux = Float32(ix) / Float32(NX)
            var t_left = Float32(1.0) - ux
            var x = x1 - (t_left * t_left * Float32(0.75) + t_left * Float32(0.25)) * (x1 - x0)
            # Deep dark emerald-navy in inner harbor shadow -> rich steel-blue-silver across open bay!
            var open_bay = max(Float32(0.0), min(Float32(1.0), (Float32(4.0) - x) / Float32(65.0)))
            var far_mist = max(Float32(0.0), min(Float32(1.0), (Float32(-18.0) - z) / Float32(230.0)))
            var blend = min(Float32(1.0), open_bay * Float32(0.45) + far_mist * Float32(0.55))
            var shade = Float32(0.52) + Float32(0.56) * blend
            var r = min(Float32(255.0), Float32(180.0) * shade)
            var g = min(Float32(255.0), Float32(212.0) * shade)
            var b = min(Float32(255.0), Float32(246.0) * shade)
            var col = (
                UInt32(0xFF000000)
                | (UInt32(Int(r)) << UInt32(16))
                | (UInt32(Int(g)) << UInt32(8))
                | UInt32(Int(b))
            )
            _ = water.add_vertex(Vec3(x, Float32(0.0), z), Vec3(0.0, 1.0, 0.0), x * Float32(0.048), z * Float32(0.095), col)
    for iz in range(NZ):
        for ix in range(NX):
            var p0 = start + iz * (NX + 1) + ix
            var p1 = p0 + 1
            var p2 = p0 + (NX + 1) + 1
            var p3 = p0 + (NX + 1)
            water.add_quad(p0, p3, p2, p1)

    _ = stage.add(water^.finish(), sea_mat, cast_shadows=False, name="Harbor sea ripples")


def _build_coastal_sky_dome() -> NativeMesh:
    """Vast 820m luminous coastal afternoon sky dome sitting strictly at/above horizon (lat >= -0.005)
    so it NEVER clips beneath the ocean plane!"""
    var m = MeshBuilder(double_sided=True)
    comptime ROWS = 14
    comptime SEGS = 48
    for row in range(ROWS + 1):
        var t = Float32(row) / Float32(ROWS)
        var lat = t * Float32(1.57) - Float32(0.005)
        var hz = max(Float32(0.0), min(Float32(1.0), t * Float32(1.65)))
        for i in range(SEGS + 1):
            var u = Float32(i) / Float32(SEGS)
            var ang = TAU * u
            var n = Vec3(cos(lat) * cos(ang), sin(lat), cos(lat) * sin(ang))
            var sun_side = max(Float32(0.0), n.x) * (Float32(1.0) - hz)
            var r = min(Float32(255.0), Float32(238.0) * (Float32(1.0) - hz) + Float32(146.0) * hz + sun_side * Float32(22.0))
            var g = min(Float32(255.0), Float32(242.0) * (Float32(1.0) - hz) + Float32(172.0) * hz + sun_side * Float32(12.0))
            var b = min(Float32(255.0), Float32(248.0) * (Float32(1.0) - hz) + Float32(204.0) * hz - sun_side * Float32(8.0))
            var col = (
                UInt32(0xFF000000)
                | (UInt32(Int(r)) << UInt32(16))
                | (UInt32(Int(g)) << UInt32(8))
                | UInt32(Int(b))
            )
            _ = m.add_vertex(n * Float32(820.0), -n, u, Float32(1.0) - t, col)
            var k = row * (SEGS + 1) + i
            if i > 0 and row > 0:
                m.add_quad(k - (SEGS + 2), k - (SEGS + 1), k, k - 1)
    return m^.finish()


def _build_quay_and_seawall(mut quay: MeshBuilder, mut timber: MeshBuilder):
    """Builds the wide sun-splashed cobblestone harbor plaza on screen-LEFT (+X), stepped stone
    seawall, secondary mid-harbor stone cargo jetty, timber fenders, bollards & cliff boulders."""
    # 1. Generous sweeping cobblestone harbor apron (Z=32 to Z=-32, wide 16m cobbled plaza!)
    comptime SEGS = 16
    for i in range(SEGS):
        var t0 = Float32(i) / Float32(SEGS)
        var t1 = Float32(i + 1) / Float32(SEGS)
        var z0 = Float32(32.0) - t0 * Float32(64.0)
        var z1 = Float32(32.0) - t1 * Float32(64.0)
        var zc = (z0 + z1) * Float32(0.5)
        var dz = abs(z0 - z1) + Float32(0.45)
        var edge_x = Float32(5.2) + sin(t0 * Float32(2.8)) * Float32(2.6) - t0 * Float32(2.2)
        var w = Float32(16.5)
        var cx = edge_x + w * Float32(0.5)
        add_box_rot(quay, Vec3(cx, Float32(-0.15), zc), Vec3(w, Float32(3.6), dz), Float32(0.0), Float32(0.32), 0xFFE6DED4)
        # Beveled stone coping blocks along seawall lip
        add_box_rot(quay, Vec3(edge_x + Float32(0.40), Float32(1.75), zc), Vec3(Float32(0.88), Float32(0.24), dz), Float32(0.0), Float32(0.45), 0xFFD6CEC4)
        # Timber fender posts & sturdy iron-banded mooring bollards
        if (i % 2) == 0:
            add_cylinder(timber, Vec3(edge_x - Float32(0.14), Float32(-2.4), zc), Float32(0.16), Float32(0.15), Float32(4.35), 8, Float32(0.5), 0xFF968270)
            add_cylinder(timber, Vec3(edge_x + Float32(0.48), Float32(1.80), zc), Float32(0.19), Float32(0.17), Float32(0.62), 8, Float32(0.5), 0xFF7A6858)

    # 2. Broad foreground lower-left cobblestone market plaza extending under crates/cart/banner!
    add_box_rot(quay, Vec3(Float32(12.0), Float32(-0.18), Float32(23.5)), Vec3(Float32(18.0), Float32(3.65), Float32(15.0)), Float32(8.0), Float32(0.30), 0xFFE4DCD2)

    # 3. Secondary Mid-Harbor Stone Cargo Wharf jutting out below the cliff toe (Z=-16..-9, X=-5..+5)!
    # Matches the busy stone cargo landing behind the moored longboats in @rewind02's video!
    add_box_rot(quay, Vec3(Float32(-0.4), Float32(-0.22), Float32(-13.8)), Vec3(Float32(11.2), Float32(3.5), Float32(7.6)), Float32(-10.0), Float32(0.34), 0xFFDFD7CD)
    add_box_rot(quay, Vec3(Float32(-0.4), Float32(1.62), Float32(-10.2)), Vec3(Float32(11.2), Float32(0.24), Float32(0.85)), Float32(-10.0), Float32(0.45), 0xFFCEC6BC)

    # 4. Craggy intertidal coastal boulders clustered along the cliff headland base (X=-15..-5)
    for i in range(22):
        var fi = Float32(i)
        var bx = Float32(-5.0) - hash2d(i * 13 + 5, 7) * Float32(10.0)
        var bz = Float32(-32.0) - fi * Float32(1.45) + (hash2d(i * 29, 3) - Float32(0.5)) * Float32(2.8)
        var sx = Float32(1.6) + hash2d(i * 7, 19) * Float32(2.6)
        var sy = Float32(1.1) + hash2d(i * 11, 23) * Float32(2.0)
        var sz = Float32(1.5) + hash2d(i * 17, 13) * Float32(2.4)
        add_box_rot(quay, Vec3(bx, sy * Float32(0.30) - Float32(0.45), bz), Vec3(sx, sy, sz), fi * Float32(37.0), Float32(0.35), 0xFF767C7A)


def _build_main_and_outer_piers(
    mut pier_deck: MeshBuilder,
    mut timber: MeshBuilder,
    mut rope: MeshBuilder,
):
    """Builds the hero diagonal foreground wooden pier across the bottom of the frame (with
    cross-braced pilings, bollards, 5 coiled hemp ropes, mooring lines, crates & barrels),
    the inner spur landing, and the outer mid-right wooden sailing jetty."""
    # 1. Hero Diagonal Foreground Wooden Pier: from (6.2, 1.56, 19.8) -> (-14.2, 1.56, 10.6)
    var p0 = Vec3(Float32(6.2), Float32(1.56), Float32(19.8))
    var p1 = Vec3(Float32(-14.2), Float32(1.56), Float32(10.6))
    var diff = p1 - p0
    var pier_len = sqrt(diff.x * diff.x + diff.z * diff.z)
    var pier_mid = (p0 + p1) * Float32(0.5)
    var yaw_deg = Float32(-24.3)
    var dir = Vec3(diff.x / pier_len, Float32(0.0), diff.z / pier_len)
    var perp = Vec3(-dir.z, Float32(0.0), dir.x)

    # Planked top deck slab + edge timber curbs
    add_box_rot(pier_deck, pier_mid, Vec3(pier_len, Float32(0.24), Float32(3.75)), yaw_deg, Float32(0.48), 0xFFEEE0CE)
    for s in range(2):
        var side = Float32(-1.52) if s == 0 else Float32(1.52)
        add_box_rot(timber, pier_mid + perp * side + Vec3(0.0, Float32(-0.28), 0.0), Vec3(pier_len, Float32(0.34), Float32(0.28)), yaw_deg, Float32(0.45))

    # 9 bents of heavy timber pilings + cross-beams + diagonal X-bracing plunging into dark water!
    for b in range(9):
        var frac = Float32(b) / Float32(8.0)
        var bp = p0 + diff * frac
        add_box_rot(timber, bp + Vec3(0.0, Float32(-0.34), 0.0), Vec3(Float32(0.30), Float32(0.30), Float32(4.05)), yaw_deg, Float32(0.45))
        var pl = bp + perp * Float32(-1.66)
        var pr = bp + perp * Float32(1.66)
        var post_top = Float32(2.42) if (b % 2 == 1 or b == 8) else Float32(1.54)
        add_cylinder(timber, Vec3(pl.x, Float32(-4.4), pl.z), Float32(0.18), Float32(0.16), post_top + Float32(4.4), 8, Float32(0.45), 0xFF9E8C78)
        add_cylinder(timber, Vec3(pr.x, Float32(-4.4), pr.z), Float32(0.18), Float32(0.16), post_top + Float32(4.4), 8, Float32(0.45), 0xFF9E8C78)
        # Diagonal under-pier cross-brace timbers between pilings!
        if (b % 2) == 0:
            add_beam_between(timber, Vec3(pl.x, Float32(1.25), pl.z), Vec3(pr.x, Float32(0.15), pr.z), Float32(0.085), Float32(0.5), 0xFF8C7A68)
            add_beam_between(timber, Vec3(pr.x, Float32(1.25), pr.z), Vec3(pl.x, Float32(0.15), pl.z), Float32(0.085), Float32(0.5), 0xFF8C7A68)

    # 7 Prominent Coiled Hemp Ropes on foreground pier — including a tight 3-coil cluster near the right end (matches reference!)
    var rope_ts = List[Float32]()
    rope_ts.append(Float32(0.22)); rope_ts.append(Float32(0.40)); rope_ts.append(Float32(0.62))
    rope_ts.append(Float32(0.76)); rope_ts.append(Float32(0.83)); rope_ts.append(Float32(0.89)); rope_ts.append(Float32(0.92))
    var rope_sides = List[Float32]()
    rope_sides.append(Float32(-0.92)); rope_sides.append(Float32(0.88)); rope_sides.append(Float32(-0.82))
    rope_sides.append(Float32(0.74)); rope_sides.append(Float32(-0.20)); rope_sides.append(Float32(-0.78)); rope_sides.append(Float32(0.42))
    for i in range(len(rope_ts)):
        var rp = p0 + diff * rope_ts[i] + perp * rope_sides[i] + Vec3(0.0, Float32(0.12), 0.0)
        add_rope_coil(rope, rp, Float32(0.64) + Float32(i % 3) * Float32(0.11), Float32(0.10), 3, 0xFFF4E6D0)

    # Slatted crates & hooped oak barrels grouped along the pier
    var c1 = p0 + diff * Float32(0.14) + perp * Float32(0.95) + Vec3(0.0, Float32(0.56), 0.0)
    add_box_rot(pier_deck, c1, Vec3(Float32(0.96), Float32(0.88), Float32(0.96)), Float32(-14.0), Float32(0.55), 0xFFE4CEB4)
    add_box_rot(pier_deck, c1 + Vec3(Float32(0.12), Float32(0.82), Float32(-0.08)), Vec3(Float32(0.72), Float32(0.68), Float32(0.72)), Float32(8.0), Float32(0.55), 0xFFD4BE9E)
    var c2 = p0 + diff * Float32(0.54) + perp * Float32(0.95) + Vec3(0.0, Float32(0.12), 0.0)
    add_barrel(timber, c2, Float32(0.32), Float32(0.92))
    add_barrel(timber, c2 + dir * Float32(0.76), Float32(0.30), Float32(0.86))

    # 2. Inner Harbor Wooden Mooring Catwalk / Spur Pier (around Z=2.2, X=-1.0..6.2)
    var sp_mid = Vec3(Float32(2.6), Float32(1.42), Float32(2.2))
    add_box_rot(pier_deck, sp_mid, Vec3(Float32(7.8), Float32(0.22), Float32(2.4)), Float32(6.0), Float32(0.48), 0xFFE6D8C6)
    for b in range(4):
        var bx = Float32(5.6) - Float32(b) * Float32(2.1)
        for s in range(2):
            var sz = Float32(1.20) if s == 0 else Float32(3.20)
            add_cylinder(timber, Vec3(bx, Float32(-3.8), sz), Float32(0.15), Float32(0.14), Float32(5.8), 8, Float32(0.45), 0xFF9C8A78)

    # 3. Outer Mid-Right Wooden Jetty (screen-RIGHT: X=-15.5..-8.0, Z=-13.0..-6.0) where sailing ship moors!
    var oj_mid = Vec3(Float32(-11.2), Float32(1.45), Float32(-10.2))
    add_box_rot(pier_deck, oj_mid, Vec3(Float32(9.0), Float32(0.24), Float32(3.4)), Float32(-16.0), Float32(0.48), 0xFFEADCC8)
    for b in range(5):
        var bx = Float32(-7.6) - Float32(b) * Float32(1.8)
        var bz = Float32(-9.2) - Float32(b) * Float32(0.52)
        for s in range(2):
            var oz = Float32(-1.45) if s == 0 else Float32(1.45)
            add_cylinder(timber, Vec3(bx, Float32(-4.2), bz + oz), Float32(0.16), Float32(0.15), Float32(6.3), 8, Float32(0.45), 0xFF988674)
    add_box_rot(pier_deck, Vec3(Float32(-12.2), Float32(2.02), Float32(-10.6)), Vec3(Float32(1.05), Float32(0.92), Float32(1.05)), Float32(-22.0), Float32(0.55), 0xFFE4CEB4)
    add_barrel(timber, Vec3(Float32(-10.2), Float32(1.57), Float32(-9.8)), Float32(0.30), Float32(0.86))
    add_rope_coil(rope, Vec3(Float32(-9.2), Float32(1.58), Float32(-9.9)), Float32(0.58), Float32(0.09), 3, 0xFFF2E6D2)


def _build_village_and_market(
    mut stone: MeshBuilder,
    mut plaster: MeshBuilder,
    mut timber: MeshBuilder,
    mut roof: MeshBuilder,
    mut glow: MeshBuilder,
    mut awning: MeshBuilder,
    mut banner: MeshBuilder,
    mut people: MeshBuilder,
    mut chimney_tips: List[Vec3],
):
    """Populates 30 densely clustered diagonal-braced half-timbered houses climbing the left
    hillside, 6 market stalls, rich cargo clusters (crates, barrels, burlap sacks, wooden cart),
    lower-left muted crimson banner & 22 cloaked medieval dockworkers."""
    # Tier 1: Waterfront Quay-Front Row (leaving clean open Market Stairway entrance at Z=15.0!)
    var t1_x = List[Float32]()
    var t1_z = List[Float32]()
    var t1_w = List[Float32]()
    var t1_d = List[Float32]()
    var t1_yaw = List[Float32]()

    t1_x.append(16.0); t1_z.append(25.2);  t1_w.append(6.0); t1_d.append(6.6); t1_yaw.append(-78.0)
    t1_x.append(15.2); t1_z.append(19.6);  t1_w.append(4.8); t1_d.append(4.6); t1_yaw.append(12.0)
    t1_x.append(14.6); t1_z.append(9.8);   t1_w.append(5.2); t1_d.append(5.8); t1_yaw.append(-80.0)
    t1_x.append(13.6); t1_z.append(3.4);   t1_w.append(5.0); t1_d.append(5.6); t1_yaw.append(8.0)
    t1_x.append(12.6); t1_z.append(-3.2);  t1_w.append(5.4); t1_d.append(6.2); t1_yaw.append(-84.0)
    t1_x.append(11.0); t1_z.append(-10.0); t1_w.append(5.0); t1_d.append(5.8); t1_yaw.append(6.0)
    t1_x.append(9.2);  t1_z.append(-16.6); t1_w.append(5.4); t1_d.append(6.0); t1_yaw.append(-88.0)
    t1_x.append(2.2);  t1_z.append(-28.4); t1_w.append(5.0); t1_d.append(5.6); t1_yaw.append(-82.0)
    t1_x.append(-2.6); t1_z.append(-30.5); t1_w.append(4.8); t1_d.append(5.4); t1_yaw.append(12.0)
    # Hero sunlit half-timbered harbor warehouse right behind the stone cargo wharf (matches reference!)
    t1_x.append(4.8);  t1_z.append(-18.2); t1_w.append(5.2); t1_d.append(5.4); t1_yaw.append(-18.0)

    for i in range(len(t1_x)):
        var x = t1_x[i]
        var z = t1_z[i]
        var by = max(Float32(1.65), _hillside_y(x, z))
        var gh = Float32(2.8) + Float32(i % 2) * Float32(0.45)
        var uh = Float32(2.65) + Float32((i + 1) % 3) * Float32(0.38)
        var rh = Float32(3.1) + Float32(i % 3) * Float32(0.44)
        add_half_timber_house(stone, plaster, timber, roof, glow, Vec3(x, by, z), t1_w[i], t1_d[i], gh, uh, rh, t1_yaw[i], 100 + i)
        if i == 1 or i == 3 or i == 6 or i == 8:
            chimney_tips.append(Vec3(x, by + gh + uh + rh + Float32(1.9), z))

    # Tier 3: Outer Upper-Hillside Town Backdrop Cluster (cleanly inland of Market Square & Grande Rue!)
    for i in range(9):
        var z = Float32(24.0) - Float32(i) * Float32(6.5)
        var x = Float32(37.5) - Float32(i) * Float32(1.4) + (hash2d(i * 23, 17) - Float32(0.5)) * Float32(2.0)
        var by = max(Float32(7.0), _hillside_y(x, z))
        var w = Float32(5.4) + hash2d(i * 7, 31) * Float32(1.8)
        var d = Float32(5.6) + hash2d(i * 29, 7) * Float32(1.6)
        var gh = Float32(3.1)
        var uh = Float32(2.85)
        var rh = Float32(3.4) + Float32(i % 2) * Float32(0.5)
        var yaw = Float32(8.0) if (i % 2) == 0 else Float32(-82.0)
        add_half_timber_house(stone, plaster, timber, roof, glow, Vec3(x, by, z), w, d, gh, uh, rh, yaw, 300 + i)
        if i == 2 or i == 5:
            chimney_tips.append(Vec3(x, by + gh + uh + rh + Float32(1.9), z))

    # 5 Warm Tan Canvas Market Stalls along the seafront quay (leaving clear stair passage at Z=15.0!)
    add_market_stall(timber, awning, Vec3(Float32(10.6), Float32(1.65), Float32(21.4)), Float32(3.3), Float32(2.3), Float32(-76.0), 1)
    add_market_stall(timber, awning, Vec3(Float32(9.4),  Float32(1.65), Float32(9.2)),  Float32(3.3), Float32(2.2), Float32(-74.0), 3)
    add_market_stall(timber, awning, Vec3(Float32(8.4),  Float32(1.65), Float32(2.0)),  Float32(3.5), Float32(2.3), Float32(-84.0), 4)
    add_market_stall(timber, awning, Vec3(Float32(7.0),  Float32(1.65), Float32(-5.2)), Float32(3.1), Float32(2.1), Float32(-90.0), 5)
    add_market_stall(timber, awning, Vec3(Float32(5.2),  Float32(1.65), Float32(-11.6)), Float32(3.0), Float32(2.1), Float32(-96.0), 6)

    # Tall Muted Crimson Medieval Banner on Lower-Left Quay Plaza!
    var bp = Vec3(Float32(11.4), Float32(1.65), Float32(22.8))
    add_cylinder(timber, bp, Float32(0.08), Float32(0.06), Float32(6.0), 8, Float32(0.5), 0xFF7C644C)
    add_box_rot(timber, bp + Vec3(0.0, Float32(5.82), 0.0), Vec3(Float32(1.18), Float32(0.09), Float32(0.09)), Float32(-22.0), Float32(0.5))
    comptime BY = 8
    comptime BX = 4
    var sv = banner.mesh.vertex_count()
    for iy in range(BY + 1):
        var v = Float32(iy) / Float32(BY)
        var y = Float32(5.75) - v * Float32(3.05)
        var flutter = sin(v * Float32(4.2)) * Float32(0.15) * v
        var taper = Float32(1.0) - max(Float32(0.0), (v - Float32(0.75)) * Float32(2.2))
        for ix in range(BX + 1):
            var u = Float32(ix) / Float32(BX)
            var lx = (u - Float32(0.5)) * Float32(0.96) * taper
            var wp = bp + Vec3(lx * Float32(0.93) - flutter, y, lx * Float32(0.37) + flutter * Float32(0.5))
            _ = banner.add_vertex(wp, Vec3(-0.35, 0.0, 0.94).normalized(), u, v, 0xFFE6DCDA)
        if iy > 0:
            for ix in range(BX):
                var p0 = sv + (iy - 1) * (BX + 1) + ix
                var p1 = p0 + 1
                var p2 = sv + iy * (BX + 1) + ix + 1
                var p3 = sv + iy * (BX + 1) + ix
                banner.add_quad(p0, p1, p2, p3)

    # Dense Storytelling Cargo Clutter: Wooden Handcart, Stacked Slatted Crates, Hooped Barrels & Burlap Sacks!
    var cart_p = Vec3(Float32(8.0), Float32(1.65), Float32(16.8))
    add_box_rot(timber, cart_p + Vec3(0.0, Float32(0.64), 0.0), Vec3(Float32(1.75), Float32(0.56), Float32(1.12)), Float32(-18.0), Float32(0.55), 0xFFC6AC8E)
    add_cylinder(timber, cart_p + Vec3(Float32(0.0), Float32(0.44), Float32(0.62)), Float32(0.44), Float32(0.44), Float32(0.10), 12, Float32(0.6), 0xFF947A60)
    add_cylinder(timber, cart_p + Vec3(Float32(0.0), Float32(0.44), Float32(-0.62)), Float32(0.44), Float32(0.44), Float32(0.10), 12, Float32(0.6), 0xFF947A60)
    add_burlap_sack(awning, cart_p + Vec3(Float32(0.25), Float32(0.92), Float32(0.10)), Float32(25.0), Float32(1.05))
    add_burlap_sack(awning, cart_p + Vec3(Float32(-0.35), Float32(0.92), Float32(-0.15)), Float32(-12.0), Float32(0.95))

    # Rich cargo clusters tucked solidly on the cobblestone quay (edge_x + 1.05..2.3, never overhanging water!)
    for k in range(18):
        var kz = Float32(24.8) - Float32(k) * Float32(2.35)
        if kz > Float32(13.0) and kz < Float32(17.2):
            continue
        var u_edge = (Float32(31.0) - kz) / Float32(51.0)
        var edge_x = Float32(7.0) - u_edge * Float32(5.0) - sin(u_edge * Float32(3.14159)) * Float32(1.4)
        var kx = edge_x + Float32(1.15) + hash2d(k * 17, 13) * Float32(0.95)
        add_box_rot(timber, Vec3(kx, Float32(2.08), kz), Vec3(Float32(0.86), Float32(0.82), Float32(0.86)), Float32(k) * Float32(29.0), Float32(0.6), 0xFFD8BE9E)
        if (k % 2) == 0:
            add_box_rot(timber, Vec3(kx + Float32(0.14), Float32(2.86), kz - Float32(0.10)), Vec3(Float32(0.68), Float32(0.68), Float32(0.68)), Float32(k) * Float32(43.0), Float32(0.6), 0xFFC8AE8E)
            add_barrel(timber, Vec3(kx + Float32(0.76), Float32(1.65), kz + Float32(0.36)), Float32(0.30), Float32(0.88))
        if (k % 3) == 0:
            add_burlap_sack(awning, Vec3(kx + Float32(0.74), Float32(1.65), kz + Float32(0.42)), Float32(k) * Float32(37.0), Float32(1.05))
            add_burlap_sack(awning, Vec3(kx + Float32(0.42), Float32(1.65), kz + Float32(0.78)), Float32(k) * Float32(61.0), Float32(0.92))

    # Secondary Mid-Harbor Stone Wharf cargo stacks tucked along the inland side of the Shipwright's Yard!
    for k in range(4):
        var kx = Float32(3.6) - Float32(k % 2) * Float32(1.15)
        var kz = Float32(-11.2) - Float32(k) * Float32(1.55)
        add_box_rot(timber, Vec3(kx, Float32(1.98), kz), Vec3(Float32(0.92), Float32(0.84), Float32(0.92)), Float32(k) * Float32(21.0), Float32(0.6), 0xFFD8BE9E)
        add_barrel(timber, Vec3(kx + Float32(0.65), Float32(1.55), kz + Float32(0.55)), Float32(0.29), Float32(0.86))
        if (k % 2) == 0:
            add_burlap_sack(awning, Vec3(kx - Float32(0.55), Float32(1.55), kz + Float32(0.65)), Float32(k) * Float32(47.0), Float32(1.0))

    # 22 Cloaked Medieval Dockworkers & Villagers along the wide quay, stone wharf & piers!
    var vx = List[Float32]()
    var vz = List[Float32]()
    var vy = List[Float32]()
    vx.append(8.8);   vz.append(22.4); vy.append(1.65)
    vx.append(7.6);   vz.append(19.6); vy.append(1.65)
    vx.append(6.6);   vz.append(17.2); vy.append(1.65)
    vx.append(8.4);   vz.append(14.4); vy.append(1.65)
    vx.append(7.2);   vz.append(11.2); vy.append(1.65)
    vx.append(8.0);   vz.append(8.2);  vy.append(1.65)
    vx.append(6.8);   vz.append(4.8);  vy.append(1.65)
    vx.append(7.4);   vz.append(1.2);  vy.append(1.65)
    vx.append(6.4);   vz.append(-2.8); vy.append(1.65)
    vx.append(5.6);   vz.append(-6.4); vy.append(1.65)
    vx.append(4.6);   vz.append(-10.4); vy.append(1.65)
    vx.append(2.0);   vz.append(-12.6); vy.append(1.55)
    vx.append(-1.4);  vz.append(-11.8); vy.append(1.55)
    vx.append(-3.6);  vz.append(-12.8); vy.append(1.55)
    # Workers out on foreground wooden pier, inner catwalk & outer sailing jetty
    vx.append(0.8);   vz.append(17.2); vy.append(1.68)
    vx.append(-3.2);  vz.append(15.4); vy.append(1.68)
    vx.append(-7.8);  vz.append(13.4); vy.append(1.68)
    vx.append(-11.2); vz.append(11.9); vy.append(1.68)
    vx.append(2.4);   vz.append(2.2);  vy.append(1.54)
    vx.append(-9.6);  vz.append(-9.8); vy.append(1.57)
    vx.append(-12.0); vz.append(-10.6); vy.append(1.57)
    vx.append(-13.4); vz.append(-10.9); vy.append(1.57)
    for i in range(len(vx)):
        add_villager(people, Vec3(vx[i], vy[i], vz[i]), Float32(i) * Float32(53.0), i + 7)


def _build_smoke_plume_mesh(height: Float32 = 6.2, drift_x: Float32 = -7.5, drift_z: Float32 = -2.8) -> NativeMesh:
    """Continuous overlapping wide feathered smoke wisp ribbon streaming gently rightward across
    the sunlit village roofs — soft atmospheric hearth haze with zero separate 'dots'."""
    var m = MeshBuilder(double_sided=True)
    comptime PUFFS = 8
    for p in range(PUFFS):
        var t = (Float32(p) + Float32(0.25)) / Float32(PUFFS)
        var curve_y = sqrt(t) * height
        var center = Vec3(drift_x * t, curve_y, drift_z * t)
        var rad = Float32(1.75) + t * Float32(3.1)
        var alpha_fade = Float32(0.76) * (Float32(1.0) - t * Float32(0.58))
        var col = (
            (UInt32(Int(alpha_fade * Float32(255.0))) << UInt32(24))
            | UInt32(0x00ECEEF0)
        )
        var rx = Vec3(rad * Float32(1.25), Float32(0.0), Float32(0.0))
        var ry = Vec3(Float32(0.0), rad * Float32(0.75), Float32(0.0))
        var n = Vec3(0.0, 0.25, 0.97).normalized()
        var i0 = m.add_vertex(center - rx - ry, n, Float32(0.0), Float32(1.0), col)
        var i1 = m.add_vertex(center + rx - ry, n, Float32(1.0), Float32(1.0), col)
        var i2 = m.add_vertex(center + rx + ry, n, Float32(1.0), Float32(0.0), col)
        var i3 = m.add_vertex(center - rx + ry, n, Float32(0.0), Float32(0.0), col)
        m.add_quad(i0, i1, i2, i3)
    return m^.finish()


def _build_gull_mesh() -> NativeMesh:
    var m = MeshBuilder(double_sided=True)
    var nose = Vec3(0.0, 0.0, -0.32)
    var tail = Vec3(0.0, -0.02, 0.28)
    var lw = Vec3(-0.78, 0.14, 0.04)
    var rw = Vec3(0.78, 0.14, 0.04)
    var n = Vec3(0.0, 1.0, 0.0)
    var i0 = m.add_vertex(nose, n, 0.5, 0.0, 0xFFF2F4F6)
    var i1 = m.add_vertex(tail, n, 0.5, 1.0, 0xFFD8DDE2)
    var i2 = m.add_vertex(lw, n, 0.0, 0.5, 0xFFE8ECEF)
    var i3 = m.add_vertex(rw, n, 1.0, 0.5, 0xFFE8ECEF)
    m.add_tri(i0, i2, i1)
    m.add_tri(i0, i1, i3)
    return m^.finish()


def build_harbor_scene(mut stage: Stage3D) -> HarborSceneState:
    """Constructs the complete Medieval Harbor Keep world inside `stage` (portable across Vulkan & WebGPU)."""
    var state = HarborSceneState()

    # 1. Pure-Mojo Golden-Hour Coastal Radiance HDR Environment Probe + Crisp Golden Front-Left Sunlight!
    _ = ensure_harbor_hdr_probe(HDR_PATH)
    stage.mood("overcast_studio")
    stage.set_background(Vec3(0.90, 0.93, 0.96))
    stage.sun(
        azimuth_deg=Float32(44.0),
        elevation_deg=Float32(28.5),
        color=Vec3(1.0, 0.80, 0.46),
        intensity=Float32(15.2),
    )
    _ = stage.set_environment_map(HDR_PATH)
    stage.set_environment_intensity(Float32(1.22))
    stage.set_exposure(Float32(1.44))
    _ = stage.set_bloom(Float32(0.08), Float32(1.15))

    # Luminous sun-bleached coastal sky dome
    var sky_mesh = _build_coastal_sky_dome()
    var sky_mat = mat_pbr(Vec3(0.0, 0.0, 0.0), roughness=Float32(1.0))
    sky_mat.asset.emissive = Vec3(1.66, 1.70, 1.76)
    _ = stage.add(sky_mesh, sky_mat, cast_shadows=False, name="Coastal afternoon sky")

    # 2. 512x512 Procedural PBR Material Palette (100% Pure Mojo TexCanvas -> GPU Textures)
    var mats = HarborMaterials(stage)

    # 3. Deep Seabed + Triple-Mapped Rippled Coastal Harbor Water Surface (over Mirrored Reflections!)
    _build_harbor_water_and_seabed(stage, mats.sea_water)

    # 4. Build Static World Geometry
    var cliff_mesh = build_cliff_headland()
    var dist_headland = build_distant_headland()
    var castle_mesh = build_castle_fortress()
    var arch_mesh = build_foreground_arch()

    var quay_b = MeshBuilder()
    var stone_b = MeshBuilder()
    var plaster_b = MeshBuilder()
    var timber_b = MeshBuilder()
    var roof_b = MeshBuilder(double_sided=True)
    var glow_b = MeshBuilder()
    var awning_b = MeshBuilder(double_sided=True)
    var banner_b = MeshBuilder(double_sided=True)
    var people_b = MeshBuilder()
    var pier_deck_b = MeshBuilder()
    var rope_b = MeshBuilder()
    var foliage_b = MeshBuilder()
    var boatyard_b = MeshBuilder()
    var bailey_stone_b = MeshBuilder()

    _build_quay_and_seawall(quay_b, timber_b)
    _build_main_and_outer_piers(pier_deck_b, timber_b, rope_b)
    # Mooring lines draping from front longboats onto foreground pier bollards!
    add_beam_between(rope_b, Vec3(Float32(5.4), Float32(1.5), Float32(13.8)), Vec3(Float32(3.6), Float32(2.15), Float32(18.6)), Float32(0.045), Float32(0.6), 0xFFD8C2A2)
    add_beam_between(rope_b, Vec3(Float32(-0.8), Float32(1.5), Float32(10.6)), Vec3(Float32(-1.4), Float32(2.15), Float32(16.2)), Float32(0.045), Float32(0.6), 0xFFD8C2A2)
    add_beam_between(rope_b, Vec3(Float32(-5.4), Float32(1.5), Float32(9.2)), Vec3(Float32(-6.5), Float32(2.15), Float32(13.8)), Float32(0.045), Float32(0.6), 0xFFD8C2A2)
    # Subtle dark coastal heather tucked along cliff crevices & upper hillside slopes
    for bi in range(12):
        var fx = Float32(-6.0) + Float32(bi) * Float32(2.6)
        var fz = Float32(-39.0) - hash2d(bi * 17, 11) * Float32(9.0)
        var fy = Float32(13.8) + hash2d(bi * 23, 5) * Float32(3.6)
        add_coastal_bush(foliage_b, Vec3(fx, fy, fz), Float32(1.0) + hash2d(bi * 7, 19) * Float32(0.75), bi + 3)

    var chimney_tips = List[Vec3]()
    _build_village_and_market(
        stone_b, plaster_b, timber_b, roof_b, glow_b, awning_b, banner_b, people_b, chimney_tips
    )

    # Full 7-District Walkable Medieval Town Landmarks & Streets (`town.mojo`)!
    add_harbor_crane(timber_b, roof_b, rope_b, Vec3(Float32(6.8), Float32(1.65), Float32(16.2)))
    add_shipwright_yard(timber_b, boatyard_b, glow_b, rope_b, Vec3(Float32(-1.2), Float32(1.55), Float32(-13.8)))
    add_market_square(quay_b, stone_b, plaster_b, timber_b, roof_b, glow_b, awning_b, banner_b, people_b, chimney_tips)
    add_grande_rue_and_chapel(quay_b, stone_b, plaster_b, timber_b, roof_b, glow_b, people_b, chimney_tips)
    add_castle_approach_gatehouse_and_bailey(quay_b, bailey_stone_b, timber_b, roof_b, glow_b, banner_b, people_b)

    var quay_mesh = quay_b^.finish()
    var stone_mesh = stone_b^.finish()
    var plaster_mesh = plaster_b^.finish()
    var timber_mesh = timber_b^.finish()
    var roof_mesh = roof_b^.finish()
    var glow_mesh = glow_b^.finish()
    var awning_mesh = awning_b^.finish()
    var banner_mesh = banner_b^.finish()
    var people_mesh = people_b^.finish()
    var pier_deck_mesh = pier_deck_b^.finish()
    var rope_mesh = rope_b^.finish()
    var foliage_mesh = foliage_b^.finish()
    var boatyard_mesh = boatyard_b^.finish()
    var bailey_stone_mesh = bailey_stone_b^.finish()

    # 5. Bake 12-Sample BVH8 Hemisphere Sky-Cavity AO into Static Medieval Architecture!
    var baker = HarborCavityBaker()
    baker.add(quay_mesh)
    baker.add(stone_mesh)
    baker.add(plaster_mesh)
    baker.add(timber_mesh)
    baker.add(roof_mesh)
    baker.add(pier_deck_mesh)
    baker.add(castle_mesh)
    baker.add(bailey_stone_mesh)
    baker.add(arch_mesh)
    baker.build()
    baker.shade(quay_mesh, Float32(2.8), Float32(0.46))
    baker.shade(stone_mesh, Float32(3.0), Float32(0.52))
    baker.shade(plaster_mesh, Float32(2.6), Float32(0.48))
    baker.shade(timber_mesh, Float32(2.4), Float32(0.44))
    baker.shade(roof_mesh, Float32(2.8), Float32(0.44))
    baker.shade(pier_deck_mesh, Float32(2.4), Float32(0.42))
    baker.shade(castle_mesh, Float32(4.2), Float32(0.46))
    baker.shade(bailey_stone_mesh, Float32(3.6), Float32(0.48))
    baker.shade(arch_mesh, Float32(2.8), Float32(0.52))

    # 6. Upload Static Architecture WITH Real Mirrored Waterfront Reflections!
    _add_waterfront(stage, cliff_mesh, mats.cliff_rock, name="Coastal cliff headland")
    _ = stage.add(dist_headland, mats.cliff_rock, cast_shadows=False, name="Distant misty headland")
    _add_waterfront(stage, castle_mesh, mats.castle_stone, name="Cliffside limestone fortress")
    _ = stage.add(bailey_stone_mesh, mats.castle_stone, name="Castle gatehouse & bailey")
    _ = stage.add(boatyard_mesh, mats.boat_oak, name="Shipwright hull skeleton")
    _ = stage.add(arch_mesh, mats.arch_rock, cast_shadows=False, name="Foreground framing arch")
    _ = stage.add(foliage_mesh, mats.foliage, name="Coastal scrub & heather")
    _add_waterfront(stage, quay_mesh, mats.quay_cobble, name="Cobblestone quay & seawall")
    _add_waterfront(stage, stone_mesh, mats.arch_stone, name="Village stone foundations")
    _add_waterfront(stage, plaster_mesh, mats.plaster, name="Half-timbered plaster walls")
    _add_waterfront(stage, timber_mesh, mats.dark_timber, name="Dark oak beams & pilings")
    _add_waterfront(stage, roof_mesh, mats.shingle_roof, name="Slate shingle roofs")
    _ = stage.add(glow_mesh, mat_emissive(Vec3(1.0, 0.70, 0.28), intensity=Float32(2.6)), cast_shadows=False, name="Warm tavern windows")
    _add_waterfront(stage, awning_mesh, mats.awning_canvas, name="Market canvas awnings")
    _ = stage.add(banner_mesh, mats.red_banner, name="Crimson harbor banner")
    _add_waterfront(stage, pier_deck_mesh, mats.pier_planks, name="Wooden harbor piers")
    _ = stage.add(rope_mesh, mats.rope_hemp, name="Coiled hemp ropes")
    _ = stage.add(people_mesh, mat_pbr(Vec3(0.92, 0.90, 0.88), roughness=Float32(0.88)), name="Dockworkers & villagers")

    # 7. Warm Amber Tavern, Forge, Grande Rue & Castle Gatehouse Lantern Lights!
    _ = stage.point_light(Vec3(Float32(10.0), Float32(3.6), Float32(16.2)), Vec3(1.0, 0.65, 0.25), Float32(22.0), Float32(9.0))
    _ = stage.point_light(Vec3(Float32(9.2),  Float32(3.6), Float32(3.8)),  Vec3(1.0, 0.64, 0.24), Float32(20.0), Float32(9.0))
    _ = stage.point_light(Vec3(Float32(24.6), Float32(6.5), Float32(19.0)), Vec3(1.0, 0.66, 0.28), Float32(26.0), Float32(11.0))
    _ = stage.point_light(Vec3(Float32(27.8), Float32(5.6), Float32(7.2)),  Vec3(1.0, 0.42, 0.14), Float32(24.0), Float32(9.5))
    _ = stage.point_light(Vec3(Float32(15.5), Float32(20.6), Float32(-48.0)), Vec3(1.0, 0.62, 0.22), Float32(24.0), Float32(10.0))

    # 8. 6 Museum-Grade Clinker Viking Longboats & Sailing Ship (+ 1 Tiny Distant Horizon Ship) WITH Reflections!
    var b_pos = List[Vec3]()
    var b_yaw = List[Float32]()
    var b_len = List[Float32]()
    var b_beam = List[Float32]()
    var b_sail = List[Bool]()
    var b_syaw = List[Float32]()

    # 5 Inner Harbor Viking Longboats riding gracefully in the shadowed basin behind the main pier!
    b_pos.append(Vec3(Float32(2.2),  Float32(0.22), Float32(12.2))); b_yaw.append(Float32(64.0));  b_len.append(Float32(8.2));  b_beam.append(Float32(2.40)); b_sail.append(False); b_syaw.append(Float32(0.0))
    b_pos.append(Vec3(Float32(-4.4), Float32(0.22), Float32(8.6)));  b_yaw.append(Float32(72.0));  b_len.append(Float32(8.8));  b_beam.append(Float32(2.50)); b_sail.append(False); b_syaw.append(Float32(0.0))
    b_pos.append(Vec3(Float32(-0.4), Float32(0.22), Float32(4.0)));  b_yaw.append(Float32(78.0));  b_len.append(Float32(8.8));  b_beam.append(Float32(2.50)); b_sail.append(True);  b_syaw.append(Float32(-18.0))
    b_pos.append(Vec3(Float32(-4.6), Float32(0.22), Float32(-0.8))); b_yaw.append(Float32(66.0));  b_len.append(Float32(8.4));  b_beam.append(Float32(2.38)); b_sail.append(False); b_syaw.append(Float32(0.0))
    b_pos.append(Vec3(Float32(-1.4), Float32(0.22), Float32(-6.2))); b_yaw.append(Float32(48.0));  b_len.append(Float32(8.4));  b_beam.append(Float32(2.40)); b_sail.append(False); b_syaw.append(Float32(0.0))
    # 6th: Hero Outer Sailing Ship moored beside Mid-Right Wooden Jetty!
    b_pos.append(Vec3(Float32(-15.0), Float32(0.26), Float32(-9.2))); b_yaw.append(Float32(-22.0)); b_len.append(Float32(11.0)); b_beam.append(Float32(3.15)); b_sail.append(True); b_syaw.append(Float32(-16.0))
    # 7th: Tiny Distant Sailing Vessel silhouetted cleanly in the open golden-silver bay right of the distant headland!
    b_pos.append(Vec3(Float32(-54.0), Float32(0.18), Float32(-124.0))); b_yaw.append(Float32(-28.0)); b_len.append(Float32(6.6)); b_beam.append(Float32(1.9)); b_sail.append(True); b_syaw.append(Float32(-10.0))

    for i in range(len(b_pos)):
        var parts = build_longboat_meshes(b_len[i], b_beam[i], b_sail[i], b_syaw[i])
        var rot = Vec3(0.0, b_yaw[i], 0.0)
        var h_hull = stage.add(parts[0], mats.boat_oak, pos=b_pos[i], rot_deg=rot, name="Harbor boat hull")
        var h_rig = stage.add(parts[1], mats.dark_timber, pos=b_pos[i], rot_deg=rot, name="Harbor boat mast")
        var h_sail = stage.add(parts[2], mats.sail_canvas, pos=b_pos[i], rot_deg=rot, name="Harbor boat sail")
        # Real mirrored water reflections for every single boat, mast & sail!
        var r_hull = _add_reflection(stage, parts[0], mats.boat_oak, pos=b_pos[i], rot_deg=rot, name="Boat hull reflection")
        var r_rig = _add_reflection(stage, parts[1], mats.dark_timber, pos=b_pos[i], rot_deg=rot, name="Boat mast reflection")
        var r_sail = _add_reflection(stage, parts[2], mats.sail_canvas, pos=b_pos[i], rot_deg=rot, name="Boat sail reflection")
        state.boats.append(
            AnimatedBoat(
                h_hull,
                h_rig,
                h_sail,
                r_hull,
                r_rig,
                r_sail,
                b_pos[i],
                b_yaw[i],
                Float32(i) * Float32(1.37),
                Float32(0.055),
                Float32(1.25),
            )
        )

    # 9. Soft Feathered Drifting Chimney Smoke Plumes (works identically in WebGL2 AND Vulkan!)
    var plume_mesh = _build_smoke_plume_mesh(Float32(5.2), Float32(-8.2), Float32(-2.6))
    for ci in range(len(chimney_tips)):
        _ = stage.add(plume_mesh, mats.smoke_wisp, pos=chimney_tips[ci], cast_shadows=False, name="Chimney smoke")

    # 10. 6 Subtle Harbor Gulls wheeling above the inner bay
    var gull_mesh = _build_gull_mesh()
    var gull_mat = mat_pbr(Vec3(0.95, 0.96, 0.98), roughness=Float32(0.70))
    gull_mat.asset.flags |= MAT_FLAG_DOUBLE_SIDED
    for gi in range(6):
        var center = Vec3(Float32(-10.0) - Float32(gi) * Float32(3.5), Float32(12.0) + Float32(gi % 3) * Float32(2.2), Float32(-18.0) - Float32(gi) * Float32(6.5))
        var h = stage.add(gull_mesh, gull_mat, pos=center, cast_shadows=False, name="Harbor gull")
        state.gulls.append(
            HarborGull(
                h,
                center,
                Float32(7.5) + Float32(gi % 3) * Float32(3.5),
                Float32(5.5) + Float32(gi % 2) * Float32(3.0),
                Float32(0.32) + Float32(gi % 3) * Float32(0.06),
                Float32(gi) * Float32(1.05),
            )
        )

    apply_dolly_frame(stage, state, Float32(0.0))
    return state^


def apply_dolly_frame(mut stage: Stage3D, mut state: HarborSceneState, t_sec: Float32):
    """Updates the 9-second smooth forward dolly camera, gentle boat + reflection bobbing,
    and wheeling seabirds at exact time `t_sec` in `[0, 9]`."""
    var t = max(Float32(0.0), min(DOLLY_DURATION_SEC, t_sec))
    var u = t / DOLLY_DURATION_SEC

    # Smooth elevated 9-second forward dolly matching @rewind02's wide bird's-eye framing:
    # t=0.0s (Z=42.0): rough craggy stone archway frames left & right edges
    # t=4.5s (Z=36.0): archway rocks just kiss bottom-left/bottom-right corners (exact match to final_step_27.png!)
    # t=8.5s (Z=30.4): cleared archway completely, wide panorama over harbor village, pier, boats & castle!
    var eye = Vec3(
        Float32(0.8) - u * Float32(0.95),
        Float32(16.2) - u * Float32(2.15),
        Float32(42.0) - u * Float32(12.0),
    )
    var target = Vec3(
        Float32(0.8) - u * Float32(0.65),
        Float32(4.6) - u * Float32(0.45),
        Float32(-17.5) - u * Float32(3.5),
    )
    stage.set_camera(eye, target, fov_deg=Float32(50.0))

    # Gentle coastal swell bobbing & roll on all moored boats + mirrored reflections!
    for i in range(len(state.boats)):
        ref b = state.boats[i]
        var ph = t * Float32(1.45) + b.phase
        var dy = sin(ph) * b.bob_amp
        var roll = cos(ph * Float32(0.85)) * b.roll_amp_deg
        var pitch = sin(ph * Float32(0.62) + Float32(0.7)) * Float32(0.45)
        var p = b.base_pos + Vec3(0.0, dy, 0.0)
        var rp = Vec3(p.x, -p.y, p.z)
        var r = Vec3(pitch, b.base_yaw_deg, roll)
        var rr = Vec3(-pitch, b.base_yaw_deg, -roll)
        stage.set_pos(b.hull_handle, p); stage.set_rot(b.hull_handle, r)
        stage.set_pos(b.rig_handle, p);  stage.set_rot(b.rig_handle, r)
        stage.set_pos(b.sail_handle, p); stage.set_rot(b.sail_handle, r)
        stage.set_pos(b.refl_hull, rp);  stage.set_rot(b.refl_hull, rr)
        stage.set_pos(b.refl_rig, rp);   stage.set_rot(b.refl_rig, rr)
        stage.set_pos(b.refl_sail, rp);  stage.set_rot(b.refl_sail, rr)

    # Subtle circling harbor gulls
    for i in range(len(state.gulls)):
        ref g = state.gulls[i]
        var ang = t * g.speed + g.phase
        var gx = g.center.x + cos(ang) * g.radius_x
        var gz = g.center.z + sin(ang) * g.radius_z
        var gy = g.center.y + sin(ang * Float32(2.0)) * Float32(0.75)
        var heading = -(ang * Float32(57.29578))
        stage.set_pos(g.handle, Vec3(gx, gy, gz))
        stage.set_rot(g.handle, Vec3(Float32(0.0), heading, Float32(12.0)))
