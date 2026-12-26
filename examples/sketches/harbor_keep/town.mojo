"""Walkable 7-District Medieval Coastal Town Landmarks & Street Infrastructure
(`examples/sketches/harbor_keep/town.mojo`).

Transforms Harbor Keep from a single-camera vista into a complete, 360-degree walkable
medieval port town modeled on Conwy, Mont-Saint-Michel, Bryggen, and Rye:
  1. Timber Pier & Harbor Treadwheel Crane
  2. Seafront Cobblestone Quay & Fishmarket
  3. Shipwright's Slipway & Half-Built Viking Hull Yard
  4. Terraced Market Square, Arcaded Cloth Guildhall, Salt Anchor Tavern & Blacksmith's Forge
  5. Stepped Grande Rue, Overhead Lantern Alleys & St. Jude's Cliffside Chapel
  6. Cliffside Switchback Stair, Twin-Tower Barbican Gatehouse & Castle Inner Bailey Courtyard
  7. Castle Curtain Wall Chemin de Ronde Battlement Rampart Walk

100% Pure Mojo 1.2 — zero external models.
"""
from std.collections import List
from std.math import cos, max, min, sin, sqrt
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3

from architecture import (
    DEG,
    TAU,
    add_barrel,
    add_beam_between,
    add_box_rot,
    add_burlap_sack,
    add_cylinder,
    add_half_timber_house,
    add_quad_v,
    add_rope_coil,
    add_villager,
)
from textures import hash2d


def add_stone_staircase(
    mut stone: MeshBuilder,
    mut timber: MeshBuilder,
    p_start: Vec3,
    p_end: Vec3,
    width: Float32,
    steps: Int,
    parapet_sides: Bool = True,
):
    """Builds a solid walkable stepped cobblestone staircase from `p_start` to `p_end`
    with clean step risers, grounded stone foundation skirt, and optional low stone cheek walls."""
    var diff = p_end - p_start
    var horiz_len = sqrt(diff.x * diff.x + diff.z * diff.z)
    if horiz_len < Float32(0.1) or steps <= 0:
        return
    var dx = diff.x / horiz_len
    var dz = diff.z / horiz_len
    # Yaw such that local +Z points along (dx, dz): _rot_y((0,0,1), yaw) = (sin(yaw), 0, cos(yaw))
    # Instead of atan2, build exact rotated quads/boxes using basis vectors `fwd` and `right`!
    var fwd = Vec3(dx, Float32(0.0), dz)
    var right = Vec3(-dz, Float32(0.0), dx)
    var step_len = horiz_len / Float32(steps)
    var hw = width * Float32(0.5)

    for i in range(steps):
        var t0 = Float32(i) / Float32(steps)
        var t1 = Float32(i + 1) / Float32(steps)
        var y_top = p_start.y + diff.y * t1
        var y_bot = min(p_start.y, p_end.y) - Float32(2.6)
        var c0 = Vec3(p_start.x + diff.x * t0, Float32(0.0), p_start.z + diff.z * t0)
        var c1 = Vec3(p_start.x + diff.x * t1, Float32(0.0), p_start.z + diff.z * t1)
        var l0 = c0 - right * hw
        var r0 = c0 + right * hw
        var l1 = c1 - right * hw
        var r1 = c1 + right * hw
        var col = UInt32(0xFFE0D8CE) if (i % 2) == 0 else UInt32(0xFFD2CAC0)
        # Top tread
        add_quad_v(stone, Vec3(l0.x, y_top, l0.z), Vec3(r0.x, y_top, r0.z), Vec3(r1.x, y_top, r1.z), Vec3(l1.x, y_top, l1.z), Float32(0.45), col)
        # Front riser
        var y_prev = p_start.y + diff.y * t0 - Float32(0.15)
        add_quad_v(stone, Vec3(l0.x, y_prev, l0.z), Vec3(r0.x, y_prev, r0.z), Vec3(r0.x, y_top, r0.z), Vec3(l0.x, y_top, l0.z), Float32(0.45), 0xFFB8B0A6)
        # Left & right side foundation skirts
        add_quad_v(stone, Vec3(l1.x, y_bot, l1.z), Vec3(l0.x, y_bot, l0.z), Vec3(l0.x, y_top, l0.z), Vec3(l1.x, y_top, l1.z), Float32(0.35), 0xFFB2AAA0)
        add_quad_v(stone, Vec3(r0.x, y_bot, r0.z), Vec3(r1.x, y_bot, r1.z), Vec3(r1.x, y_top, r1.z), Vec3(r0.x, y_top, r0.z), Float32(0.35), 0xFFB2AAA0)
        # Optional low stone cheek parapet walls + occasional timber rail posts
        if parapet_sides:
            var pw = Float32(0.36)
            var ph = Float32(0.72)
            for s in range(2):
                var sgn = Float32(-1.0) if s == 0 else Float32(1.0)
                var w_in = (hw - pw * Float32(0.2)) * sgn
                var w_out = (hw + pw) * sgn
                var p0_in = c0 + right * w_in
                var p1_in = c1 + right * w_in
                var p0_out = c0 + right * w_out
                var p1_out = c1 + right * w_out
                var py = y_top + ph
                add_quad_v(stone, Vec3(p0_in.x, py, p0_in.z), Vec3(p0_out.x, py, p0_out.z), Vec3(p1_out.x, py, p1_out.z), Vec3(p1_in.x, py, p1_in.z), Float32(0.45), 0xFFC8C2B8)
                add_quad_v(stone, Vec3(p0_out.x, y_top - Float32(0.2), p0_out.z), Vec3(p1_out.x, y_top - Float32(0.2), p1_out.z), Vec3(p1_out.x, py, p1_out.z), Vec3(p0_out.x, py, p0_out.z), Float32(0.45), 0xFFB4AEA4)
                add_quad_v(stone, Vec3(p1_in.x, y_top - Float32(0.2), p1_in.z), Vec3(p0_in.x, y_top - Float32(0.2), p0_in.z), Vec3(p0_in.x, py, p0_in.z), Vec3(p1_in.x, py, p1_in.z), Float32(0.45), 0xFFB8B2A8)
        _ = step_len
        _ = fwd
    _ = timber


def add_harbor_crane(
    mut timber: MeshBuilder,
    mut roof: MeshBuilder,
    mut rope: MeshBuilder,
    pos: Vec3,
):
    """Iconic medieval Hanseatic wooden treadwheel harbor cargo crane right on the stone quay edge,
    hoisting a cargo crate out over the water near the foreground pier!"""
    # Heavy braced octagonal timber pedestal + kingpost mast
    add_box_rot(timber, pos + Vec3(0.0, Float32(0.55), 0.0), Vec3(Float32(2.4), Float32(1.1), Float32(2.4)), Float32(0.0), Float32(0.45), 0xFFA68E74)
    add_cylinder(timber, pos + Vec3(0.0, Float32(0.9), 0.0), Float32(0.28), Float32(0.24), Float32(6.4), 8, Float32(0.4), 0xFF947A62)
    # 4 diagonal base support struts
    for k in range(4):
        var a = Float32(k) * Float32(1.5708) + Float32(0.785)
        add_beam_between(timber, pos + Vec3(cos(a) * Float32(1.15), Float32(0.9), sin(a) * Float32(1.15)), pos + Vec3(0.0, Float32(3.1), 0.0), Float32(0.11), Float32(0.5), 0xFF8C725A)
    # Timber crane house enclosing the human treadwheel (classic Gdansk/Lüneburg crane silhouette!)
    add_cylinder(timber, pos + Vec3(0.0, Float32(2.15), 0.0), Float32(0.75), Float32(0.95), Float32(0.35), 10, Float32(0.5), 0xFF5A4838)
    add_box_rot(timber, pos + Vec3(0.0, Float32(3.6), 0.0), Vec3(Float32(2.3), Float32(2.4), Float32(2.7)), Float32(-18.0), Float32(0.48), 0xFFB69C80)
    # Pitched hipped shingle cap on crane housing
    add_box_rot(roof, pos + Vec3(0.0, Float32(4.92), 0.0), Vec3(Float32(2.75), Float32(0.28), Float32(3.15)), Float32(-18.0), Float32(0.5), 0xFF887A6E)
    add_cylinder(roof, pos + Vec3(0.0, Float32(5.05), 0.0), Float32(1.92), Float32(0.26), Float32(1.35), 4, Float32(0.5), 0xFF7E7268)
    # Giant slatted wooden treadwheel drum peeking out the side
    add_cylinder(timber, pos + Vec3(Float32(0.85), Float32(2.6), Float32(0.0)), Float32(1.35), Float32(1.35), Float32(0.55), 14, Float32(0.45), 0xFFC8AE8E)
    # Long angled wooden jib boom reaching out seaward (-X) over the water!
    var boom_base = pos + Vec3(Float32(-0.4), Float32(4.4), Float32(0.0))
    var boom_tip = pos + Vec3(Float32(-5.4), Float32(8.1), Float32(-1.4))
    var mast_top = pos + Vec3(Float32(0.0), Float32(7.2), Float32(0.0))
    add_beam_between(timber, boom_base, boom_tip, Float32(0.14), Float32(0.45), 0xFF9C8268)
    add_beam_between(timber, pos + Vec3(Float32(-0.5), Float32(2.6), Float32(0.0)), pos + Vec3(Float32(-3.2), Float32(6.5), Float32(-0.8)), Float32(0.11), Float32(0.45), 0xFF8C745C)
    # Heavy hoist rope from mast top -> jib tip -> suspended cargo crate swinging above water!
    add_beam_between(rope, mast_top, boom_tip, Float32(0.045), Float32(0.6), 0xFFDCC6A6)
    var crate_p = Vec3(boom_tip.x, pos.y + Float32(2.4), boom_tip.z)
    add_beam_between(rope, boom_tip, crate_p + Vec3(0.0, Float32(0.6), 0.0), Float32(0.045), Float32(0.6), 0xFFDCC6A6)
    add_box_rot(timber, crate_p, Vec3(Float32(1.15), Float32(1.05), Float32(1.15)), Float32(22.0), Float32(0.55), 0xFFD8BE9E)


def add_shipwright_yard(
    mut timber: MeshBuilder,
    mut boat_oak: MeshBuilder,
    mut glow: MeshBuilder,
    mut rope: MeshBuilder,
    pos: Vec3,
):
    """Builds the medieval Shipwright's Slipway & Boatyard on the mid-harbor stone cargo wharf:
    a half-built Viking longboat hull skeleton (curved keel + 9 oak ribs on timber stocks),
    seasoned timber plank stacks, sawhorses, and a glowing iron pitch-caulking brazier!"""
    # 1. Sloped timber launch stocks & half-planked Viking boat skeleton!
    var keel_len = Float32(7.8)
    var half_l = keel_len * Float32(0.5)
    # Heavy keel beam + sweeping upturned stem & stern posts
    add_box_rot(boat_oak, pos + Vec3(0.0, Float32(0.55), 0.0), Vec3(Float32(0.24), Float32(0.26), keel_len), Float32(16.0), Float32(0.5), 0xFFD0AE8C)
    var yaw = Float32(16.0) * DEG
    var cy = cos(yaw)
    var sy = sin(yaw)
    for end_s in range(2):
        var es = Float32(-1.0) if end_s == 0 else Float32(1.0)
        for k in range(5):
            var fk = Float32(k) / Float32(4.0)
            var lz = es * (half_l + fk * Float32(0.38) - fk * fk * Float32(0.45))
            var ly = Float32(0.62) + fk * Float32(1.35)
            var wp = pos + Vec3(lz * sy, ly, lz * cy)
            add_box_rot(boat_oak, wp, Vec3(Float32(0.18), Float32(0.36), Float32(0.24)), Float32(16.0), Float32(0.5), 0xFFD8B896)

    # 9 pairs of curved oak frame ribs rising from the keel (instant visual storytelling!)
    for r in range(9):
        var s = Float32(-0.78) + Float32(r) * Float32(0.195)
        var taper = sqrt(max(Float32(0.15), Float32(1.0) - s * s * Float32(0.90)))
        var hw = Float32(1.22) * taper
        var lz = s * half_l
        var base = pos + Vec3(lz * sy, Float32(0.62), lz * cy)
        var mid_l = pos + Vec3(-hw * Float32(0.68) * cy + lz * sy, Float32(0.95), hw * Float32(0.68) * sy + lz * cy)
        var top_l = pos + Vec3(-hw * cy + lz * sy, Float32(1.58), hw * sy + lz * cy)
        var mid_r = pos + Vec3(hw * Float32(0.68) * cy + lz * sy, Float32(0.95), -hw * Float32(0.68) * sy + lz * cy)
        var top_r = pos + Vec3(hw * cy + lz * sy, Float32(1.58), -hw * sy + lz * cy)
        add_beam_between(boat_oak, base, mid_l, Float32(0.06), Float32(0.6), 0xFFD8B896)
        add_beam_between(boat_oak, mid_l, top_l, Float32(0.06), Float32(0.6), 0xFFD8B896)
        add_beam_between(boat_oak, base, mid_r, Float32(0.06), Float32(0.6), 0xFFD8B896)
        add_beam_between(boat_oak, mid_r, top_r, Float32(0.06), Float32(0.6), 0xFFD8B896)
    # 3 timber cradle chock blocks under the keel
    for c in range(3):
        var cz = (Float32(c) - Float32(1.0)) * Float32(2.4)
        var cp = pos + Vec3(cz * sy, Float32(0.22), cz * cy)
        add_box_rot(timber, cp, Vec3(Float32(1.5), Float32(0.44), Float32(0.36)), Float32(16.0), Float32(0.5), 0xFF8C7660)

    # 2. Seasoned oak timber plank stacks & caulking pitch brazier with glowing embers!
    add_box_rot(timber, pos + Vec3(Float32(2.8), Float32(0.40), Float32(1.2)), Vec3(Float32(1.2), Float32(0.80), Float32(3.6)), Float32(8.0), Float32(0.5), 0xFFC8AE8E)
    var braz = pos + Vec3(Float32(2.1), Float32(0.0), Float32(-1.6))
    add_cylinder(timber, braz, Float32(0.36), Float32(0.46), Float32(0.82), 8, Float32(0.6), 0xFF363230)
    add_cylinder(glow, braz + Vec3(0.0, Float32(0.76), 0.0), Float32(0.34), Float32(0.26), Float32(0.18), 8, Float32(0.6), 0xFFFF7828)
    add_rope_coil(rope, pos + Vec3(Float32(-2.2), Float32(0.02), Float32(2.1)), Float32(0.55), Float32(0.085), 3)


def add_market_square(
    mut quay: MeshBuilder,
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
    """Builds District 4: Terraced Cobblestone Market Square (Y=4.20m) accessed by a wide stone
    stair from the quay, featuring:
      - Carved Stone Market Cross & Timber-Roofed Town Well
      - Grand Arcaded Cloth Guildhall with open stone arches & bell cupola
      - The Salt Anchor Tavern with hanging oak signboard, outdoor benches & glowing doorway
      - Open-sided Blacksmith's Forge with glowing red-orange coal furnace & iron anvil!"""
    var sq_y = Float32(4.20)

    # 1. Flat Cobblestone Market Square Terrace Plaza (X=17.5..35.0, Z=4.5..26.0, Y=4.20)
    add_box_rot(quay, Vec3(Float32(26.2), sq_y - Float32(2.0), Float32(15.2)), Vec3(Float32(18.0), Float32(4.0), Float32(22.0)), Float32(0.0), Float32(0.30), 0xFFE6DED4)
    # Wide stepped cobblestone staircase connecting Seafront Quay (X=12.4, Y=1.65) -> Market Square (X=17.5, Y=4.20) at Z=15.0!
    add_stone_staircase(quay, timber, Vec3(Float32(12.2), Float32(1.65), Float32(15.0)), Vec3(Float32(17.6), sq_y, Float32(15.0)), Float32(4.4), 10, True)

    # 2. Carved Stone Market Cross & Timber-Roofed Town Well in the center of Market Square (23.8, 4.20, 14.8)!
    var wp = Vec3(Float32(23.8), sq_y, Float32(14.8))
    # Octagonal stepped stone plinth + hollow-rimmed circular well curb + dark water shaft
    add_cylinder(stone, wp, Float32(2.25), Float32(2.15), Float32(0.24), 8, Float32(0.45), 0xFFD4CCC2)
    add_cylinder(stone, wp + Vec3(0.0, Float32(0.24), 0.0), Float32(1.15), Float32(1.12), Float32(0.76), 12, Float32(0.5), 0xFFC8C2B8)
    # Dark deep-well water disk sitting visibly inside a raised 10-stone coping ring!
    add_cylinder(timber, wp + Vec3(0.0, Float32(0.98), 0.0), Float32(0.88), Float32(0.88), Float32(0.06), 12, Float32(0.5), 0xFF141E28)
    for wr in range(10):
        var wa = Float32(wr) * TAU / Float32(10.0)
        var rpos = wp + Vec3(cos(wa) * Float32(0.98), Float32(1.10), sin(wa) * Float32(0.98))
        add_box_rot(stone, rpos, Vec3(Float32(0.32), Float32(0.24), Float32(0.64)), -wa * Float32(57.2958), Float32(0.5), 0xFFD6D0C6)
    # Twin timber posts + horizontal windlass crank + hanging iron bucket + solid thick pitched roof!
    add_box_rot(timber, wp + Vec3(Float32(-1.05), Float32(1.90), Float32(0.0)), Vec3(Float32(0.18), Float32(2.2), Float32(0.18)), Float32(0.0), Float32(0.5))
    add_box_rot(timber, wp + Vec3(Float32(1.05), Float32(1.90), Float32(0.0)), Vec3(Float32(0.18), Float32(2.2), Float32(0.18)), Float32(0.0), Float32(0.5))
    add_box_rot(timber, wp + Vec3(Float32(0.0), Float32(1.88), Float32(0.0)), Vec3(Float32(2.45), Float32(0.12), Float32(0.12)), Float32(0.0), Float32(0.5))
    add_cylinder(timber, wp + Vec3(Float32(0.0), Float32(1.22), Float32(0.0)), Float32(0.18), Float32(0.22), Float32(0.30), 8, Float32(0.6), 0xFF6A5440)
    add_box_rot(timber, wp + Vec3(Float32(0.0), Float32(2.96), Float32(0.0)), Vec3(Float32(2.85), Float32(0.16), Float32(0.18)), Float32(0.0), Float32(0.5))
    # Solid thick shingled pitched canopy (stacked overlapping sloped timber-and-slate planks)
    for sr in range(5):
        var ft = Float32(sr) / Float32(4.0)
        var rz = Float32(1.30) * (Float32(1.0) - ft)
        var ry = Float32(2.86) + ft * Float32(0.86)
        add_box_rot(roof, wp + Vec3(Float32(0.0), ry, -rz), Vec3(Float32(2.96), Float32(0.16), Float32(0.46)), Float32(0.0), Float32(0.5), 0xFF9C9084)
        add_box_rot(roof, wp + Vec3(Float32(0.0), ry, rz), Vec3(Float32(2.96), Float32(0.16), Float32(0.46)), Float32(0.0), Float32(0.5), 0xFF9C9084)
    add_box_rot(timber, wp + Vec3(Float32(0.0), Float32(3.78), Float32(0.0)), Vec3(Float32(3.04), Float32(0.18), Float32(0.22)), Float32(0.0), Float32(0.5), 0xFF564434)

    # 3. Grand Arcaded Cloth Guildhall on the inland edge of Market Square ((32.6, 4.20, 15.2))!
    var gp = Vec3(Float32(32.6), sq_y, Float32(15.2))
    # Deep projecting open stone ground colonnade (5 thick limestone piers cleanly in front of recessed hall!)
    for p in range(5):
        var pz = Float32(-5.4) + Float32(p) * Float32(2.7)
        add_box_rot(stone, gp + Vec3(Float32(-4.45), Float32(1.65), pz), Vec3(Float32(0.68), Float32(3.3), Float32(0.68)), Float32(0.0), Float32(0.45), 0xFFDCD6CC)
        # Overhead corbel beam linking pier back to the recessed guildhall wall
        add_box_rot(timber, gp + Vec3(Float32(-3.6), Float32(3.22), pz), Vec3(Float32(1.7), Float32(0.26), Float32(0.32)), Float32(0.0), Float32(0.5))
    add_box_rot(stone, gp + Vec3(Float32(-4.45), Float32(3.40), Float32(0.0)), Vec3(Float32(0.78), Float32(0.58), Float32(12.2)), Float32(0.0), Float32(0.45), 0xFFD2CCC2)
    add_box_rot(timber, gp + Vec3(Float32(-3.65), Float32(3.65), Float32(0.0)), Vec3(Float32(2.1), Float32(0.24), Float32(12.4)), Float32(0.0), Float32(0.45), 0xFF644E3C)
    # Warm glowing recessed guildhall doorway & arched windows inside the shadowed stone loggia!
    add_box_rot(timber, gp + Vec3(Float32(-2.98), Float32(1.45), Float32(0.0)), Vec3(Float32(0.24), Float32(2.7), Float32(1.7)), Float32(0.0), Float32(0.5), 0xFF3E2E22)
    add_box_rot(glow, gp + Vec3(Float32(-3.04), Float32(1.95), Float32(-2.7)), Vec3(Float32(0.10), Float32(1.15), Float32(0.85)), Float32(0.0), Float32(0.5), 0xFFFFB858)
    add_box_rot(glow, gp + Vec3(Float32(-3.04), Float32(1.95), Float32(2.7)), Vec3(Float32(0.10), Float32(1.15), Float32(0.85)), Float32(0.0), Float32(0.5), 0xFFFFB858)
    # Grand jettied half-timbered upper guild chamber + steep pitched roof + rooftop bell cupola spire!
    add_half_timber_house(stone, plaster, timber, roof, glow, gp + Vec3(Float32(0.6), Float32(0.6), Float32(0.0)), Float32(6.8), Float32(12.2), Float32(3.0), Float32(3.4), Float32(4.2), Float32(0.0), 401)
    # Octagonal bell-cupola lantern spire rising above the Guildhall ridge!
    var cup = gp + Vec3(Float32(0.6), Float32(11.1), Float32(0.0))
    add_cylinder(timber, cup, Float32(0.95), Float32(0.90), Float32(1.9), 8, Float32(0.5), 0xFF705844)
    add_cylinder(glow, cup + Vec3(0.0, Float32(0.45), 0.0), Float32(0.68), Float32(0.68), Float32(1.0), 8, Float32(0.5), 0xFFFFCC70)
    add_cylinder(roof, cup + Vec3(0.0, Float32(1.85), 0.0), Float32(1.22), Float32(0.06), Float32(2.6), 8, Float32(0.5), 0xFF687074)
    # Guildhall crimson ceremonial banner hanging cleanly in front of the arcade lintel
    add_box_rot(banner, gp + Vec3(Float32(-4.92), Float32(5.1), Float32(0.0)), Vec3(Float32(0.08), Float32(2.6), Float32(1.1)), Float32(0.0), Float32(0.5), 0xFFE6DCDA)

    # 4. The Salt Anchor Tavern on the south edge of Market Square ((24.6, 4.20, 23.6))!
    var tp = Vec3(Float32(24.6), sq_y, Float32(23.6))
    add_half_timber_house(stone, plaster, timber, roof, glow, tp, Float32(8.8), Float32(6.2), Float32(3.1), Float32(2.9), Float32(3.6), Float32(0.0), 402)
    chimney_tips.append(tp + Vec3(Float32(1.6), Float32(11.2), Float32(0.4)))
    # Framed oak tavern doorway (heavy timber jambs, lintel, paneled oak door + warm glowing transom & porch lantern!)
    add_box_rot(stone, tp + Vec3(Float32(0.0), Float32(0.12), Float32(-3.32)), Vec3(Float32(1.85), Float32(0.24), Float32(0.52)), Float32(0.0), Float32(0.5), 0xFFC8C2B8)
    add_box_rot(timber, tp + Vec3(Float32(-0.76), Float32(1.30), Float32(-3.16)), Vec3(Float32(0.22), Float32(2.4), Float32(0.26)), Float32(0.0), Float32(0.5), 0xFF3A2A1E)
    add_box_rot(timber, tp + Vec3(Float32(0.76), Float32(1.30), Float32(-3.16)), Vec3(Float32(0.22), Float32(2.4), Float32(0.26)), Float32(0.0), Float32(0.5), 0xFF3A2A1E)
    add_box_rot(timber, tp + Vec3(Float32(0.0), Float32(2.50), Float32(-3.18)), Vec3(Float32(1.92), Float32(0.26), Float32(0.32)), Float32(0.0), Float32(0.5), 0xFF3A2A1E)
    # Recessed paneled oak door leaf slightly ajar + warm amber tavern hearth glow through glass panes!
    add_box_rot(timber, tp + Vec3(Float32(0.0), Float32(0.95), Float32(-3.12)), Vec3(Float32(1.30), Float32(1.45), Float32(0.14)), Float32(0.0), Float32(0.5), 0xFF4A3424)
    add_box_rot(glow, tp + Vec3(Float32(0.0), Float32(1.98), Float32(-3.14)), Vec3(Float32(1.18), Float32(0.68), Float32(0.10)), Float32(0.0), Float32(0.5), 0xFFFFB24A)
    add_box_rot(timber, tp + Vec3(Float32(0.0), Float32(1.98), Float32(-3.18)), Vec3(Float32(0.08), Float32(0.72), Float32(0.08)), Float32(0.0), Float32(0.5), 0xFF2A1E16)
    # Hanging glowing porch lantern & painted tavern signboard on iron bracket
    add_box_rot(timber, tp + Vec3(Float32(0.0), Float32(2.74), Float32(-3.45)), Vec3(Float32(0.28), Float32(0.10), Float32(0.28)), Float32(0.0), Float32(0.5), 0xFF282624)
    add_box_rot(glow, tp + Vec3(Float32(0.0), Float32(2.56), Float32(-3.45)), Vec3(Float32(0.18), Float32(0.26), Float32(0.18)), Float32(0.0), Float32(0.5), 0xFFFFBA54)
    add_box_rot(timber, tp + Vec3(Float32(1.8), Float32(3.35), Float32(-3.75)), Vec3(Float32(0.08), Float32(0.08), Float32(1.25)), Float32(0.0), Float32(0.5), 0xFF282420)
    add_box_rot(banner, tp + Vec3(Float32(1.8), Float32(2.82), Float32(-4.10)), Vec3(Float32(0.08), Float32(0.75), Float32(0.95)), Float32(0.0), Float32(0.5), 0xFFE8C894)
    # Outdoor wooden trestle tables, benches & ale barrels outside the tavern!
    for tb in range(2):
        var tx = tp.x - Float32(2.6) + Float32(tb) * Float32(5.2)
        var tz = tp.z - Float32(4.6)
        add_box_rot(timber, Vec3(tx, sq_y + Float32(0.78), tz), Vec3(Float32(2.1), Float32(0.12), Float32(0.95)), Float32(0.0), Float32(0.5), 0xFFB89878)
        add_box_rot(timber, Vec3(tx - Float32(0.75), sq_y + Float32(0.38), tz), Vec3(Float32(0.14), Float32(0.76), Float32(0.78)), Float32(0.0), Float32(0.5))
        add_box_rot(timber, Vec3(tx + Float32(0.75), sq_y + Float32(0.38), tz), Vec3(Float32(0.14), Float32(0.76), Float32(0.78)), Float32(0.0), Float32(0.5))
        add_box_rot(timber, Vec3(tx, sq_y + Float32(0.44), tz - Float32(0.75)), Vec3(Float32(1.95), Float32(0.10), Float32(0.34)), Float32(0.0), Float32(0.5), 0xFFA88A6C)
        add_box_rot(timber, Vec3(tx, sq_y + Float32(0.44), tz + Float32(0.75)), Vec3(Float32(1.95), Float32(0.10), Float32(0.34)), Float32(0.0), Float32(0.5), 0xFFA88A6C)
        add_barrel(timber, Vec3(tx + Float32(1.45), sq_y, tz + Float32(0.25)), Float32(0.28), Float32(0.84))

    # 5. The Blacksmith's Forge on the north-west corner of Market Square ((28.6, 4.20, 7.2))!
    var fp = Vec3(Float32(28.6), sq_y, Float32(7.2))
    # Stone hearth chimney + open timber smithy lean-to roof
    add_box_rot(stone, fp + Vec3(Float32(1.4), Float32(1.5), Float32(0.0)), Vec3(Float32(2.2), Float32(3.0), Float32(3.4)), Float32(0.0), Float32(0.45), 0xFFB4AEA4)
    add_box_rot(stone, fp + Vec3(Float32(1.6), Float32(4.4), Float32(0.0)), Vec3(Float32(1.2), Float32(3.2), Float32(1.2)), Float32(0.0), Float32(0.45), 0xFFA6A096)
    chimney_tips.append(fp + Vec3(Float32(1.6), Float32(6.2), Float32(0.0)))
    # Glowing orange-red coal forge hearth bed framed by a stone chimney hood!
    add_box_rot(stone, fp + Vec3(Float32(0.15), Float32(0.45), Float32(0.0)), Vec3(Float32(1.25), Float32(0.90), Float32(1.75)), Float32(0.0), Float32(0.45), 0xFF8C867E)
    add_box_rot(glow, fp + Vec3(Float32(0.15), Float32(1.02), Float32(0.0)), Vec3(Float32(0.92), Float32(0.26), Float32(1.32)), Float32(0.0), Float32(0.5), 0xFFFF5E18)
    add_box_rot(stone, fp + Vec3(Float32(0.55), Float32(2.35), Float32(0.0)), Vec3(Float32(1.45), Float32(0.95), Float32(1.90)), Float32(0.0), Float32(0.45), 0xFF7A746C)
    # Timber corner posts, heavy beams & thick sloped smithy shingle canopy roof!
    add_box_rot(timber, fp + Vec3(Float32(-2.2), Float32(1.4), Float32(-1.8)), Vec3(Float32(0.22), Float32(2.8), Float32(0.22)), Float32(0.0), Float32(0.5))
    add_box_rot(timber, fp + Vec3(Float32(-2.2), Float32(1.4), Float32(1.8)), Vec3(Float32(0.22), Float32(2.8), Float32(0.22)), Float32(0.0), Float32(0.5))
    add_box_rot(timber, fp + Vec3(Float32(-2.2), Float32(2.75), Float32(0.0)), Vec3(Float32(0.24), Float32(0.24), Float32(4.2)), Float32(0.0), Float32(0.5))
    for fs in range(6):
        var ft = Float32(fs) / Float32(5.0)
        var fx = Float32(-2.5) + ft * Float32(4.8)
        var fy = Float32(2.82) + ft * Float32(1.02)
        add_box_rot(roof, fp + Vec3(fx, fy, Float32(0.0)), Vec3(Float32(1.05), Float32(0.18), Float32(4.5)), Float32(0.0), Float32(0.5), 0xFF8C8076)
    # Oak chopping stump + iron blacksmith's anvil + water quenching barrel!
    add_cylinder(timber, fp + Vec3(Float32(-1.05), Float32(0.0), Float32(0.25)), Float32(0.32), Float32(0.30), Float32(0.72), 8, Float32(0.6), 0xFF7A624C)
    add_box_rot(stone, fp + Vec3(Float32(-1.05), Float32(0.86), Float32(0.25)), Vec3(Float32(0.34), Float32(0.28), Float32(0.86)), Float32(12.0), Float32(0.6), 0xFF323438)
    add_barrel(timber, fp + Vec3(Float32(-1.65), Float32(0.0), Float32(-0.95)), Float32(0.32), Float32(0.82))

    # Market square villagers & burlap/crate market stalls
    add_burlap_sack(awning, wp + Vec3(Float32(-2.8), Float32(0.0), Float32(2.4)), Float32(22.0), Float32(1.1))
    add_burlap_sack(awning, wp + Vec3(Float32(-2.3), Float32(0.0), Float32(2.9)), Float32(-18.0), Float32(0.95))
    add_villager(people, wp + Vec3(Float32(-2.0), Float32(0.0), Float32(-1.4)), Float32(40.0), 51)
    add_villager(people, wp + Vec3(Float32(2.6), Float32(0.0), Float32(1.8)), Float32(-110.0), 52)
    add_villager(people, fp + Vec3(Float32(-1.8), Float32(0.0), Float32(0.8)), Float32(80.0), 53)
    add_villager(people, tp + Vec3(Float32(0.8), Float32(0.0), Float32(-4.4)), Float32(160.0), 54)


def add_grande_rue_and_chapel(
    mut quay: MeshBuilder,
    mut stone: MeshBuilder,
    mut plaster: MeshBuilder,
    mut timber: MeshBuilder,
    mut roof: MeshBuilder,
    mut glow: MeshBuilder,
    mut people: MeshBuilder,
    mut chimney_tips: List[Vec3],
):
    """Builds District 5: Stepped Cobblestone Grande Rue winding northward from Market Square
    (Y=4.20 -> 11.6m) beneath overhanging half-timbered upper stories & lantern beams, plus
    St. Jude's Cliffside Chapel perched overlooking the harbor & sea!"""
    # 3 connected stepped stone street segments climbing smoothly up the hillside!
    add_stone_staircase(quay, timber, Vec3(Float32(22.5), Float32(4.20), Float32(5.2)), Vec3(Float32(21.0), Float32(6.80), Float32(-6.0)), Float32(4.6), 16, True)
    add_stone_staircase(quay, timber, Vec3(Float32(21.0), Float32(6.80), Float32(-6.0)), Vec3(Float32(19.0), Float32(9.40), Float32(-18.0)), Float32(4.4), 16, True)
    add_stone_staircase(quay, timber, Vec3(Float32(19.0), Float32(9.40), Float32(-18.0)), Vec3(Float32(16.2), Float32(11.60), Float32(-29.5)), Float32(4.2), 14, True)

    # Overhead wooden flying-beam street arches with wrought-iron framed amber hanging lanterns!
    for li in range(4):
        var t = (Float32(li) + Float32(0.5)) / Float32(4.0)
        var lx = Float32(22.0) - t * Float32(5.4)
        var ly = Float32(4.6) + t * Float32(7.0)
        var lz = Float32(3.5) - t * Float32(31.5)
        add_box_rot(timber, Vec3(lx - Float32(2.3), ly + Float32(2.1), lz), Vec3(Float32(0.24), Float32(4.4), Float32(0.24)), Float32(0.0), Float32(0.5))
        add_box_rot(timber, Vec3(lx + Float32(2.3), ly + Float32(2.1), lz), Vec3(Float32(0.24), Float32(4.4), Float32(0.24)), Float32(0.0), Float32(0.5))
        add_box_rot(timber, Vec3(lx, ly + Float32(4.2), lz), Vec3(Float32(5.0), Float32(0.24), Float32(0.26)), Float32(0.0), Float32(0.5))
        # Wrought-iron suspension rod, lantern cap, glowing glass pane core & bottom finial
        add_box_rot(timber, Vec3(lx, ly + Float32(3.98), lz), Vec3(Float32(0.06), Float32(0.35), Float32(0.06)), Float32(0.0), Float32(0.5), 0xFF222428)
        add_cylinder(timber, Vec3(lx, ly + Float32(3.76), lz), Float32(0.24), Float32(0.06), Float32(0.18), 6, Float32(0.5), 0xFF24262A)
        add_box_rot(glow, Vec3(lx, ly + Float32(3.54), lz), Vec3(Float32(0.24), Float32(0.32), Float32(0.24)), Float32(0.0), Float32(0.5), 0xFFFFC060)
        add_box_rot(timber, Vec3(lx, ly + Float32(3.34), lz), Vec3(Float32(0.30), Float32(0.08), Float32(0.30)), Float32(0.0), Float32(0.5), 0xFF24262A)

    # Flanking upper-town half-timbered artisan shops along the INLAND (+X) side of the Grande Rue
    for i in range(6):
        var t = Float32(i) / Float32(5.0)
        var x = Float32(27.5) - t * Float32(5.2)
        var z = Float32(1.5) - t * Float32(28.5)
        var by = Float32(4.4) + t * Float32(7.0)
        var w = Float32(5.2) + hash2d(i * 17, 3) * Float32(1.4)
        var d = Float32(5.2) + hash2d(i * 23, 7) * Float32(1.2)
        var yaw = Float32(-84.0) if (i % 2) == 0 else Float32(6.0)
        add_half_timber_house(stone, plaster, timber, roof, glow, Vec3(x, by, z), w, d, Float32(2.9), Float32(2.8), Float32(3.3), yaw, 500 + i)
        if i == 1 or i == 4:
            chimney_tips.append(Vec3(x, by + Float32(10.6), z))

    # St. Jude's Cliffside Chapel perched on a stone overlook terrace beside the upper Grande Rue!
    var cp = Vec3(Float32(12.2), Float32(9.4), Float32(-22.5))
    # Stone overlook terrace platform
    add_box_rot(quay, cp + Vec3(Float32(0.5), Float32(-1.8), Float32(0.0)), Vec3(Float32(9.5), Float32(3.6), Float32(11.0)), Float32(0.0), Float32(0.32), 0xFFDCD6CE)
    # Weathered limestone chapel nave + side stone buttresses + steep pitched dark roof!
    add_box_rot(stone, cp + Vec3(Float32(0.0), Float32(2.4), Float32(0.0)), Vec3(Float32(5.4), Float32(4.8), Float32(8.8)), Float32(-6.0), Float32(0.36), 0xFFDCDAD4)
    for b in range(3):
        var bz = Float32(-3.0) + Float32(b) * Float32(3.0)
        add_box_rot(stone, cp + Vec3(Float32(-2.85), Float32(1.9), bz), Vec3(Float32(0.55), Float32(3.8), Float32(0.65)), Float32(-6.0), Float32(0.4), 0xFFD0CEC8)
        add_box_rot(stone, cp + Vec3(Float32(2.85), Float32(1.9), bz), Vec3(Float32(0.55), Float32(3.8), Float32(0.65)), Float32(-6.0), Float32(0.4), 0xFFD0CEC8)
    # Warm glowing lancet chapel windows & arched doorway facing the Grande Rue (+X / +Z)
    add_box_rot(glow, cp + Vec3(Float32(2.74), Float32(2.6), Float32(-1.4)), Vec3(Float32(0.08), Float32(1.75), Float32(0.52)), Float32(-6.0), Float32(0.5), 0xFFFFCA74)
    add_box_rot(glow, cp + Vec3(Float32(2.74), Float32(2.6), Float32(1.4)), Vec3(Float32(0.08), Float32(1.75), Float32(0.52)), Float32(-6.0), Float32(0.5), 0xFFFFCA74)
    add_box_rot(timber, cp + Vec3(Float32(0.0), Float32(1.4), Float32(4.44)), Vec3(Float32(1.45), Float32(2.8), Float32(0.18)), Float32(-6.0), Float32(0.5), 0xFF4C3A2C)
    # Solid thick pitched chapel roof + stone gable peaks + timber bell-cote & bronze bell!
    for rs in range(8):
        var ft = Float32(rs) / Float32(7.0)
        var rx = Float32(3.15) * (Float32(1.0) - ft)
        var ry = Float32(4.82) + ft * Float32(3.55)
        add_box_rot(roof, cp + Vec3(-rx, ry, Float32(0.0)), Vec3(Float32(0.88), Float32(0.24), Float32(9.6)), Float32(-6.0), Float32(0.45), 0xFF8C827A)
        add_box_rot(roof, cp + Vec3(rx, ry, Float32(0.0)), Vec3(Float32(0.88), Float32(0.24), Float32(9.6)), Float32(-6.0), Float32(0.45), 0xFF8C827A)
        # Solid limestone triangular gable infill walls at front & back of the chapel nave!
        var gw = max(Float32(0.6), (Float32(1.0) - ft) * Float32(5.2))
        add_box_rot(stone, cp + Vec3(Float32(0.0), ry - Float32(0.12), Float32(4.2)), Vec3(gw, Float32(0.56), Float32(0.55)), Float32(-6.0), Float32(0.38), 0xFFD8D6D0)
        add_box_rot(stone, cp + Vec3(Float32(0.0), ry - Float32(0.12), Float32(-4.2)), Vec3(gw, Float32(0.56), Float32(0.55)), Float32(-6.0), Float32(0.38), 0xFFD8D6D0)
    add_box_rot(timber, cp + Vec3(Float32(0.0), Float32(8.52), Float32(0.0)), Vec3(Float32(0.28), Float32(0.28), Float32(9.8)), Float32(-6.0), Float32(0.5), 0xFF5A4838)
    # Timber bell-cote spire anchored solidly on the chapel roof ridge with bronze bell
    add_box_rot(timber, cp + Vec3(Float32(0.0), Float32(9.1), Float32(3.0)), Vec3(Float32(1.22), Float32(2.3), Float32(1.22)), Float32(-6.0), Float32(0.5), 0xFF6A5440)
    add_cylinder(timber, cp + Vec3(Float32(0.0), Float32(8.8), Float32(3.0)), Float32(0.32), Float32(0.18), Float32(0.55), 8, Float32(0.6), 0xFFB89650)
    add_cylinder(roof, cp + Vec3(Float32(0.0), Float32(10.2), Float32(3.0)), Float32(0.98), Float32(0.06), Float32(2.2), 8, Float32(0.5), 0xFF6E767A)

    # Strolling townsfolk along the Grande Rue & chapel terrace
    add_villager(people, Vec3(Float32(21.2), Float32(5.6), Float32(-1.2)), Float32(170.0), 61)
    add_villager(people, Vec3(Float32(19.6), Float32(8.4), Float32(-13.4)), Float32(-20.0), 62)
    add_villager(people, Vec3(Float32(15.6), Float32(9.4), Float32(-21.0)), Float32(-90.0), 63)


def add_castle_approach_gatehouse_and_bailey(
    mut quay: MeshBuilder,
    mut castle_stone: MeshBuilder,
    mut timber: MeshBuilder,
    mut roof: MeshBuilder,
    mut glow: MeshBuilder,
    mut banner: MeshBuilder,
    mut people: MeshBuilder,
):
    """Builds Districts 6 & 7:
      - Cliffside stone switchback stair climbing from Grande Rue (Y=11.6) to Castle Bailey (Y=17.6)
      - Twin-Towered Castle Barbican Gatehouse with open vaulted archway & raised iron portcullis
      - Cobbled Castle Inner Bailey Courtyard with Garrison Barracks, Archery Targets, Well & Banners
      - Interior Stone Rampart Staircase ascending to the Chemin de Ronde Battlement Walk (Y=23.8m)!"""
    var bailey_y = Float32(17.6)

    # 1. Switchback Stone Ramp & Stair climbing from upper Grande Rue (16.2, 11.6, -29.5) -> Gatehouse (15.5, 17.6, -46.8)
    add_stone_staircase(quay, timber, Vec3(Float32(16.2), Float32(11.6), Float32(-29.5)), Vec3(Float32(22.5), Float32(14.6), Float32(-38.0)), Float32(4.0), 14, True)
    add_box_rot(quay, Vec3(Float32(22.5), Float32(12.8), Float32(-38.2)), Vec3(Float32(5.6), Float32(3.6), Float32(5.2)), Float32(0.0), Float32(0.35), 0xFFDCD6CE)
    add_stone_staircase(quay, timber, Vec3(Float32(22.2), Float32(14.6), Float32(-38.8)), Vec3(Float32(15.5), bailey_y, Float32(-46.8)), Float32(4.0), 14, True)

    # 2. Twin-Towered Castle Barbican Gatehouse with REAL OPEN WALKABLE ARCHWAY PASSAGE at (15.5, 17.6, -48.6)!
    var ghp = Vec3(Float32(15.5), bailey_y, Float32(-48.6))
    # Left & Right flanking Gatehouse Drum Towers (spaced 5.6m apart -> wide 3.6m clear arched passage!)
    add_cylinder(castle_stone, ghp + Vec3(Float32(-3.1), Float32(-2.2), Float32(0.0)), Float32(1.95), Float32(1.85), Float32(10.8), 12, Float32(0.28), 0xFFE2E6E8)
    add_cylinder(castle_stone, ghp + Vec3(Float32(3.1), Float32(-2.2), Float32(0.0)), Float32(1.95), Float32(1.85), Float32(10.8), 12, Float32(0.28), 0xFFE2E6E8)
    # Stone bridge & machicolated gatehouse chamber spanning OVER the open archway (clear ceiling height = 4.4m!)
    add_box_rot(castle_stone, ghp + Vec3(Float32(0.0), Float32(6.2), Float32(0.0)), Vec3(Float32(4.8), Float32(3.6), Float32(3.8)), Float32(0.0), Float32(0.28), 0xFFE4E8EA)
    # Raised iron portcullis teeth visible overhead at the top of the archway!
    for pt in range(7):
        var px = Float32(-1.35) + Float32(pt) * Float32(0.45)
        add_box_rot(timber, ghp + Vec3(px, Float32(4.25), Float32(1.55)), Vec3(Float32(0.08), Float32(0.85), Float32(0.08)), Float32(0.0), Float32(0.5), 0xFF2A2C30)
    add_box_rot(timber, ghp + Vec3(Float32(0.0), Float32(4.35), Float32(1.55)), Vec3(Float32(3.2), Float32(0.10), Float32(0.10)), Float32(0.0), Float32(0.5), 0xFF2A2C30)
    # Flanking stone barbican walls connecting the twin drum towers (Z=-48.6) flush to the main curtain wall (Z=-54.5)!
    add_box_rot(castle_stone, ghp + Vec3(Float32(-2.65), Float32(2.6), Float32(-3.0)), Vec3(Float32(1.1), Float32(6.4), Float32(5.8)), Float32(0.0), Float32(0.28), 0xFFDCE0E2)
    add_box_rot(castle_stone, ghp + Vec3(Float32(2.65), Float32(2.6), Float32(-3.0)), Vec3(Float32(1.1), Float32(6.4), Float32(5.8)), Float32(0.0), Float32(0.28), 0xFFDCE0E2)
    # Glowing iron wall torches flanking the open gatehouse entrance & passage!
    add_box_rot(glow, ghp + Vec3(Float32(-1.9), Float32(2.8), Float32(1.95)), Vec3(Float32(0.26), Float32(0.42), Float32(0.26)), Float32(0.0), Float32(0.5), 0xFFFF9838)
    add_box_rot(glow, ghp + Vec3(Float32(1.9), Float32(2.8), Float32(1.95)), Vec3(Float32(0.26), Float32(0.42), Float32(0.26)), Float32(0.0), Float32(0.5), 0xFFFF9838)
    add_box_rot(glow, ghp + Vec3(Float32(-1.95), Float32(2.8), Float32(-3.2)), Vec3(Float32(0.24), Float32(0.38), Float32(0.24)), Float32(0.0), Float32(0.5), 0xFFFF9838)
    add_box_rot(glow, ghp + Vec3(Float32(1.95), Float32(2.8), Float32(-3.2)), Vec3(Float32(0.24), Float32(0.38), Float32(0.24)), Float32(0.0), Float32(0.5), 0xFFFF9838)

    # 3. Cobblestone Barbican Causeway + Castle Inner Bailey Courtyard Deck (Y=17.6)
    add_box_rot(quay, Vec3(Float32(15.5), bailey_y - Float32(1.5), Float32(-50.5)), Vec3(Float32(6.8), Float32(3.0), Float32(9.2)), Float32(0.0), Float32(0.28), 0xFFDCD8D2)
    add_box_rot(quay, Vec3(Float32(19.5), bailey_y - Float32(1.5), Float32(-61.5)), Vec3(Float32(50.0), Float32(3.0), Float32(14.0)), Float32(0.0), Float32(0.28), 0xFFDCD8D2)

    # 4. Castle Garrison Barracks along the north edge of the bailey ((27.0, 17.6, -63.5))
    var bp = Vec3(Float32(27.0), bailey_y, Float32(-63.5))
    add_box_rot(castle_stone, bp + Vec3(Float32(0.0), Float32(2.3), Float32(0.0)), Vec3(Float32(14.0), Float32(4.6), Float32(6.4)), Float32(0.0), Float32(0.32), 0xFFDADEE0)
    add_quad_v(roof, bp + Vec3(-7.4, Float32(4.5), 3.6), bp + Vec3(7.4, Float32(4.5), 3.6), bp + Vec3(7.4, Float32(7.4), 0.0), bp + Vec3(-7.4, Float32(7.4), 0.0), Float32(0.45), 0xFF948A82)
    add_quad_v(roof, bp + Vec3(7.4, Float32(4.5), -3.6), bp + Vec3(-7.4, Float32(4.5), -3.6), bp + Vec3(-7.4, Float32(7.4), 0.0), bp + Vec3(7.4, Float32(7.4), 0.0), Float32(0.45), 0xFF948A82)
    add_box_rot(glow, bp + Vec3(Float32(-3.2), Float32(2.5), Float32(3.24)), Vec3(Float32(0.65), Float32(1.05), Float32(0.08)), Float32(0.0), Float32(0.5), 0xFFFFBC5E)
    add_box_rot(glow, bp + Vec3(Float32(3.2), Float32(2.5), Float32(3.24)), Vec3(Float32(0.65), Float32(1.05), Float32(0.08)), Float32(0.0), Float32(0.5), 0xFFFFBC5E)

    # 5. Hollow-Rimmed Bailey Stone Castle Well + 3 Upright Straw Archery Butts + Fluttering Crimson Banners!
    var bwp = Vec3(Float32(11.8), bailey_y, Float32(-60.2))
    add_cylinder(castle_stone, bwp, Float32(1.18), Float32(1.14), Float32(0.76), 12, Float32(0.5), 0xFFD2D6D8)
    add_cylinder(timber, bwp + Vec3(0.0, Float32(0.74), 0.0), Float32(0.88), Float32(0.88), Float32(0.06), 12, Float32(0.5), 0xFF141E28)
    for wr in range(10):
        var wa = Float32(wr) * TAU / Float32(10.0)
        add_box_rot(castle_stone, bwp + Vec3(cos(wa) * Float32(0.98), Float32(0.88), sin(wa) * Float32(0.98)), Vec3(Float32(0.30), Float32(0.24), Float32(0.62)), -wa * Float32(57.2958), Float32(0.5), 0xFFDCE0E2)
    add_box_rot(timber, bwp + Vec3(Float32(-1.05), Float32(1.65), Float32(0.0)), Vec3(Float32(0.16), Float32(1.9), Float32(0.16)), Float32(0.0), Float32(0.5))
    add_box_rot(timber, bwp + Vec3(Float32(1.05), Float32(1.65), Float32(0.0)), Vec3(Float32(0.16), Float32(1.9), Float32(0.16)), Float32(0.0), Float32(0.5))
    add_box_rot(timber, bwp + Vec3(Float32(0.0), Float32(2.55), Float32(0.0)), Vec3(Float32(2.4), Float32(0.14), Float32(0.16)), Float32(0.0), Float32(0.5))

    # 3 Upright Straw Archery Targets on wooden A-frame tripods facing the courtyard!
    for t in range(3):
        var tx = Float32(3.5) + Float32(t) * Float32(2.6)
        var tz = Float32(-63.2)
        # Wooden tripod legs
        add_beam_between(timber, Vec3(tx - Float32(0.52), bailey_y, tz + Float32(0.15)), Vec3(tx, bailey_y + Float32(1.85), tz), Float32(0.055), Float32(0.5), 0xFF6E5844)
        add_beam_between(timber, Vec3(tx + Float32(0.52), bailey_y, tz + Float32(0.15)), Vec3(tx, bailey_y + Float32(1.85), tz), Float32(0.055), Float32(0.5), 0xFF6E5844)
        add_beam_between(timber, Vec3(tx, bailey_y, tz - Float32(0.85)), Vec3(tx, bailey_y + Float32(1.85), tz), Float32(0.055), Float32(0.5), 0xFF6E5844)
        # Upright circular/octagonal woven straw target boss + crimson bullseye ring!
        add_box_rot(timber, Vec3(tx, bailey_y + Float32(1.18), tz + Float32(0.14)), Vec3(Float32(1.08), Float32(1.08), Float32(0.22)), Float32(0.0), Float32(0.6), 0xFFDCC286)
        add_box_rot(timber, Vec3(tx, bailey_y + Float32(1.18), tz + Float32(0.26)), Vec3(Float32(0.76), Float32(0.76), Float32(0.04)), Float32(0.0), Float32(0.6), 0xFFF2ECE0)
        add_box_rot(banner, Vec3(tx, bailey_y + Float32(1.18), tz + Float32(0.29)), Vec3(Float32(0.42), Float32(0.42), Float32(0.04)), Float32(0.0), Float32(0.5), 0xFFE4D8D6)

    # 2 Tall Crimson War-Banners flanking the Great Keep inner bailey entrance
    for s in range(2):
        var bx = Float32(-1.4)
        var bz = Float32(-56.8) if s == 0 else Float32(-61.2)
        add_cylinder(timber, Vec3(bx, bailey_y, bz), Float32(0.08), Float32(0.06), Float32(5.4), 8, Float32(0.5), 0xFF705842)
        add_box_rot(banner, Vec3(bx - Float32(0.55), bailey_y + Float32(3.9), bz), Vec3(Float32(1.05), Float32(2.1), Float32(0.06)), Float32(0.0), Float32(0.5), 0xFFE6DCDA)

    # 6. Interior Stone Rampart Staircase ascending from the Castle Bailey (Y=17.6) up onto the
    #    Chemin de Ronde Curtain Wall Battlement Walkway (Y=24.35m — clear eye-level vista over merlons!)
    add_stone_staircase(castle_stone, timber, Vec3(Float32(26.5), bailey_y, Float32(-56.2)), Vec3(Float32(16.5), Float32(24.35), Float32(-56.2)), Float32(2.6), 16, True)
    # Continuous timber/stone parapet walkway deck right behind the front curtain wall merlons!
    add_box_rot(castle_stone, Vec3(Float32(18.0), Float32(24.18), Float32(-55.2)), Vec3(Float32(48.0), Float32(0.36), Float32(2.5)), Float32(-3.5), Float32(0.32), 0xFFD6DADC)

    # Castle guards on patrol in the bailey & on the battlements!
    add_villager(people, Vec3(Float32(13.2), bailey_y, Float32(-51.5)), Float32(20.0), 71)
    add_villager(people, Vec3(Float32(18.2), bailey_y, Float32(-57.0)), Float32(-60.0), 72)
    add_villager(people, Vec3(Float32(5.5), Float32(24.36), Float32(-54.8)), Float32(0.0), 73)
    add_villager(people, Vec3(Float32(15.5), Float32(24.36), Float32(-55.1)), Float32(15.0), 74)
