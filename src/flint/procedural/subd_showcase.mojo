"""Showcase Parametric Catmull-Clark SubD Cages (`subd_showcase.mojo`).

Separated from core Catmull-Clark subdivision (`subd.mojo`) to keep engine geometry
primitives cleanly decoupled from demo-specific vehicle and coaster presets:
  1. `build_subd_supercar_body_and_glass()` (`~2,560` tris)
  2. `build_subd_spinner_hovercar_body_and_canopy()` (`~1,920` tris)
  3. `build_subd_traffic_vehicle_parts(archetype)` / `build_subd_traffic_vehicle(archetype)`
  4. `build_subd_coaster_car_parts(style)` / `build_subd_coaster_car_shell(style)`
"""
from flint.core.math import Vec3
from flint.assets.model import NativeMesh
from flint.procedural.subd import SubdCage, creased_subdivide


# ============================================================================
# Watertight Half-Cage Station-Sweep Helpers (`x >= 0` -> `mirror_x_and_weld`)
# ============================================================================

def _make_manifold_p5_vehicle_cage(
    stations_pts: List[List[Vec3]],
    band_groups: List[List[Int]],
    band_long_sharp: List[Float32],
    station_ring_sharp: List[Float32],
    front_recess_z: Float32,
    rear_recess_z: Float32,
) -> SubdCage:
    """Exact genus-0 all-quad half-cage builder (`P = 5` transverse bands + 3-quad front/rear recessed caps)."""
    var cage = SubdCage()
    var n_stat = len(stations_pts)
    if n_stat < 2:
        return cage^

    var grid = List[List[Int]]()
    for s in range(n_stat):
        var row = List[Int](capacity=6)
        for p in range(6):
            row.append(cage.add_vert(stations_pts[s][p]))
        grid.append(row^)

    for s in range(n_stat - 1):
        for p in range(5):
            cage.add_quad(
                grid[s][p],
                grid[s + 1][p],
                grid[s + 1][p + 1],
                grid[s][p + 1],
                group=band_groups[s][p],
            )

    for p in range(6):
        var sh = band_long_sharp[p]
        if sh > Float32(0.0):
            for s in range(n_stat - 1):
                cage.set_edge_sharpness(grid[s][p], grid[s + 1][p], sh)

    for s in range(n_stat):
        var rsh = station_ring_sharp[s]
        if rsh > Float32(0.0):
            for p in range(5):
                cage.set_edge_sharpness(grid[s][p], grid[s][p + 1], rsh)

    # Rear recessed cap (`s = 0`, outward normal `-Z`, recessed tailbar & Venturi diffuser channel)
    ref r0 = grid[0]
    var rp0 = stations_pts[0][0]
    var rp5 = stations_pts[0][5]
    var r_chi = cage.add_vert(Vec3(0.0, rp0.y * Float32(0.66) + rp5.y * Float32(0.34), rear_recess_z))
    var r_clo = cage.add_vert(Vec3(0.0, rp0.y * Float32(0.28) + rp5.y * Float32(0.72), rear_recess_z))
    cage.add_quad(r0[0], r0[1], r0[2], r_chi, group=0)
    cage.add_quad(r_chi, r0[2], r0[3], r_clo, group=0)
    cage.add_quad(r_clo, r0[3], r0[4], r0[5], group=0)
    cage.set_edge_sharpness(r_chi, r0[2], Float32(3.6))
    cage.set_edge_sharpness(r_clo, r0[3], Float32(3.4))

    # Front recessed cap (`s = n_stat - 1`, outward normal `+Z`, recessed radiator mouth & splitter intake)
    ref f_ring = grid[n_stat - 1]
    var fp0 = stations_pts[n_stat - 1][0]
    var fp5 = stations_pts[n_stat - 1][5]
    var f_chi = cage.add_vert(Vec3(0.0, fp0.y * Float32(0.64) + fp5.y * Float32(0.36), front_recess_z))
    var f_clo = cage.add_vert(Vec3(0.0, fp0.y * Float32(0.28) + fp5.y * Float32(0.72), front_recess_z))
    cage.add_quad(f_ring[0], f_chi, f_ring[2], f_ring[1], group=0)
    cage.add_quad(f_chi, f_clo, f_ring[3], f_ring[2], group=0)
    cage.add_quad(f_clo, f_ring[5], f_ring[4], f_ring[3], group=0)
    cage.set_edge_sharpness(f_chi, f_ring[2], Float32(3.5))
    cage.set_edge_sharpness(f_clo, f_ring[3], Float32(3.5))

    return cage^


def _make_manifold_p4_vehicle_cage(
    stations_pts: List[List[Vec3]],
    band_groups: List[List[Int]],
    band_long_sharp: List[Float32],
    station_ring_sharp: List[Float32],
    front_recess_z: Float32,
    rear_recess_z: Float32,
) -> SubdCage:
    """Exact genus-0 all-quad half-cage builder (`P = 4` transverse bands + 2-quad front/rear recessed caps)."""
    var cage = SubdCage()
    var n_stat = len(stations_pts)
    if n_stat < 2:
        return cage^

    var grid = List[List[Int]]()
    for s in range(n_stat):
        var row = List[Int](capacity=5)
        for p in range(5):
            row.append(cage.add_vert(stations_pts[s][p]))
        grid.append(row^)

    for s in range(n_stat - 1):
        for p in range(4):
            cage.add_quad(
                grid[s][p],
                grid[s + 1][p],
                grid[s + 1][p + 1],
                grid[s][p + 1],
                group=band_groups[s][p],
            )

    for p in range(5):
        var sh = band_long_sharp[p]
        if sh > Float32(0.0):
            for s in range(n_stat - 1):
                cage.set_edge_sharpness(grid[s][p], grid[s + 1][p], sh)

    for s in range(n_stat):
        var rsh = station_ring_sharp[s]
        if rsh > Float32(0.0):
            for p in range(4):
                cage.set_edge_sharpness(grid[s][p], grid[s][p + 1], rsh)

    ref r0 = grid[0]
    var r_cmid = cage.add_vert(
        Vec3(0.0, (stations_pts[0][0].y + stations_pts[0][4].y) * Float32(0.5), rear_recess_z)
    )
    cage.add_quad(r0[0], r0[1], r0[2], r_cmid, group=0)
    cage.add_quad(r_cmid, r0[2], r0[3], r0[4], group=0)

    ref f_ring = grid[n_stat - 1]
    var f_cmid = cage.add_vert(
        Vec3(0.0, (stations_pts[n_stat - 1][0].y + stations_pts[n_stat - 1][4].y) * Float32(0.5), front_recess_z)
    )
    cage.add_quad(f_ring[0], f_cmid, f_ring[2], f_ring[1], group=0)
    cage.add_quad(f_cmid, f_ring[4], f_ring[3], f_ring[2], group=0)

    return cage^


# ============================================================================
# 1. Parametric AAA Supercar Sculpt (`Vanguard GT-R` ~2,560 tris)
# ============================================================================

def build_subd_supercar_body_and_glass() -> Tuple[NativeMesh, NativeMesh]:
    """Builds a sculpted widebody Catmull-Clark supercar (`~2,560` tris across `body_mesh` + `glass_mesh`):
    - Widebody carbon nose splitter (`z = +2.28`) & recessed radiator mouth (`z = +2.06`)
    - Concave flared front & rear wheel-arch housings (`z = ±1.38`) so `r = 0.35m` wheels never clip slabs
    - Coke-bottle door undercut + NACA side intake crease (`z = -0.35 .. +0.35`)
    - Flush teardrop smoked obsidian glass canopy (`face_group = 1`)
    - Muscular rear haunches (`x = ±1.03m`), recessed plasma tailbar channel & 4-strake Venturi diffuser!
    """
    var st = List[List[Vec3]]()

    st.append([
        Vec3(0.0, 0.72, -2.24), Vec3(0.58, 0.71, -2.24), Vec3(0.92, 0.64, -2.22),
        Vec3(0.96, 0.42, -2.20), Vec3(0.84, 0.24, -2.26), Vec3(0.0, 0.26, -2.26),
    ])  # s0: Rear fascia & Venturi diffuser lip
    st.append([
        Vec3(0.0, 0.78, -1.38), Vec3(0.52, 0.76, -1.38), Vec3(0.98, 0.76, -1.38),
        Vec3(1.04, 0.72, -1.38), Vec3(0.66, 0.68, -1.38), Vec3(0.0, 0.14, -1.38),
    ])  # s1: Rear axle center
    st.append([
        Vec3(0.0, 0.94, -0.78), Vec3(0.54, 0.89, -0.78), Vec3(1.02, 0.74, -0.78),
        Vec3(1.00, 0.46, -0.78), Vec3(0.92, 0.16, -0.78), Vec3(0.0, 0.13, -0.78),
    ])  # s2: Muscular rear haunch & engine louver base
    st.append([
        Vec3(0.0, 1.08, -0.10), Vec3(0.56, 1.01, -0.10), Vec3(0.82, 0.68, -0.10),
        Vec3(0.86, 0.42, -0.10), Vec3(0.94, 0.15, -0.10), Vec3(0.0, 0.13, -0.10),
    ])  # s3: Cockpit apex + deep coke-bottle NACA door undercut
    st.append([
        Vec3(0.0, 0.96, 0.68), Vec3(0.54, 0.88, 0.68), Vec3(0.88, 0.66, 0.68),
        Vec3(0.94, 0.44, 0.68), Vec3(0.94, 0.15, 0.68), Vec3(0.0, 0.13, 0.68),
    ])  # s4: Windshield base / A-pillar cowl
    st.append([
        Vec3(0.0, 0.66, 1.38), Vec3(0.48, 0.68, 1.38), Vec3(0.94, 0.72, 1.38),
        Vec3(1.01, 0.69, 1.38), Vec3(0.65, 0.65, 1.38), Vec3(0.0, 0.14, 1.38),
    ])  # s5: Front axle center
    st.append([
        Vec3(0.0, 0.50, 1.98), Vec3(0.46, 0.52, 1.98), Vec3(0.88, 0.52, 1.96),
        Vec3(0.94, 0.36, 1.96), Vec3(0.90, 0.16, 1.98), Vec3(0.0, 0.14, 1.98),
    ])  # s6: Low wedge nose & headlight brow
    st.append([
        Vec3(0.0, 0.38, 2.24), Vec3(0.44, 0.38, 2.24), Vec3(0.84, 0.34, 2.22),
        Vec3(0.96, 0.22, 2.26), Vec3(0.98, 0.14, 2.28), Vec3(0.0, 0.13, 2.28),
    ])  # s7: Forward carbon aero splitter & radiator mouth

    var b_groups = List[List[Int]]()
    for s in range(7):
        if s >= 2 and s <= 3:
            b_groups.append([1, 1, 0, 0, 0])
        elif s == 1 or s == 4:
            b_groups.append([1, 0, 0, 0, 0])
        else:
            b_groups.append([0, 0, 0, 0, 0])

    var long_sharp: List[Float32] = [0.0, 3.2, 2.6, 2.8, 3.4, 0.0]
    var ring_sharp: List[Float32] = [3.8, 2.4, 1.8, 0.0, 2.2, 2.4, 2.0, 3.8]

    var cage = _make_manifold_p5_vehicle_cage(
        st, b_groups, long_sharp, ring_sharp, front_recess_z=2.04, rear_recess_z=-2.06
    )
    cage.mirror_x_and_weld(eps=1e-4)

    var meshes = creased_subdivide(cage, levels=2, split_sharp_threshold=1.4)
    var body = meshes[0].copy()
    body.base_color = 0xFFD81B3A
    body.roughness = 0.24
    body.metallic = 0.35
    body.clearcoat = 1.0
    body.clearcoat_roughness = 0.04

    var glass = NativeMesh()
    if len(meshes) > 1:
        glass = meshes[1].copy()
    glass.base_color = 0xFF0B1018
    glass.roughness = 0.05
    glass.metallic = 0.10
    glass.clearcoat = 1.0
    glass.clearcoat_roughness = 0.02
    return (body^, glass^)


# ============================================================================
# 2. Syd Mead Twin-Prong Hover-Spinner (`Spinner Mk9` ~1,920 tris)
# ============================================================================

def build_subd_spinner_hovercar_body_and_canopy() -> Tuple[NativeMesh, NativeMesh]:
    """Builds a Syd Mead twin-prong mag-lev Spinner (`~1,920` tris across `hull_mesh` + `canopy_mesh`)."""
    var main_st = List[List[Vec3]]()
    main_st.append([
        Vec3(0.0, 0.64, -1.96), Vec3(0.52, 0.72, -1.94), Vec3(1.06, 1.08, -1.98),
        Vec3(0.76, 0.34, -1.88), Vec3(0.0, 0.28, -1.86),
    ])
    main_st.append([
        Vec3(0.0, 0.86, -1.18), Vec3(0.56, 0.82, -1.18), Vec3(0.92, 0.66, -1.18),
        Vec3(0.78, 0.24, -1.18), Vec3(0.0, 0.24, -1.18),
    ])
    main_st.append([
        Vec3(0.0, 1.08, -0.25), Vec3(0.58, 0.98, -0.25), Vec3(0.88, 0.58, -0.25),
        Vec3(0.76, 0.23, -0.25), Vec3(0.0, 0.25, -0.25),
    ])
    main_st.append([
        Vec3(0.0, 0.94, 0.45), Vec3(0.54, 0.84, 0.45), Vec3(0.86, 0.54, 0.45),
        Vec3(0.76, 0.24, 0.45), Vec3(0.0, 0.26, 0.45),
    ])
    main_st.append([
        Vec3(0.0, 0.62, 0.78), Vec3(0.32, 0.60, 0.78), Vec3(0.88, 0.52, 0.78),
        Vec3(0.80, 0.24, 0.78), Vec3(0.0, 0.28, 0.78),
    ])

    var sp_cage = SubdCage()
    var sg = List[List[Int]]()
    for s in range(5):
        var row = List[Int](capacity=5)
        for p in range(5):
            row.append(sp_cage.add_vert(main_st[s][p]))
        sg.append(row^)

    for s in range(4):
        for p in range(4):
            var grp = 1 if ((s >= 1 and s <= 3) and p <= 1) else 0
            sp_cage.add_quad(sg[s][p], sg[s + 1][p], sg[s + 1][p + 1], sg[s][p + 1], group=grp)
        sp_cage.set_edge_sharpness(sg[s][1], sg[s + 1][1], Float32(2.6))
        sp_cage.set_edge_sharpness(sg[s][2], sg[s + 1][2], Float32(3.4))
        sp_cage.set_edge_sharpness(sg[s][3], sg[s + 1][3], Float32(3.0))

    ref sr0 = sg[0]
    var sr_cm = sp_cage.add_vert(Vec3(0.0, 0.46, -1.78))
    sp_cage.add_quad(sr0[0], sr0[1], sr0[2], sr_cm, group=0)
    sp_cage.add_quad(sr_cm, sr0[2], sr0[3], sr0[4], group=0)
    sp_cage.set_edge_sharpness(sr0[1], sr0[2], Float32(3.8))

    ref sf = sg[4]
    var fc_mid = sp_cage.add_vert(Vec3(0.0, 0.44, 0.68))
    var prong_in_lo = sp_cage.add_vert(Vec3(0.34, 0.26, 0.78))
    sp_cage.add_quad(sf[0], fc_mid, prong_in_lo, sf[1], group=0)
    sp_cage.add_quad(fc_mid, sf[4], sf[3], prong_in_lo, group=0)
    sp_cage.set_edge_sharpness(sf[1], prong_in_lo, Float32(3.0))

    var pr_ring0: List[Int] = [sf[1], sf[2], sf[3], prong_in_lo]
    var pr_ring1: List[Int] = [
        sp_cage.add_vert(Vec3(0.36, 0.52, 1.56)),
        sp_cage.add_vert(Vec3(0.84, 0.46, 1.56)),
        sp_cage.add_vert(Vec3(0.76, 0.22, 1.56)),
        sp_cage.add_vert(Vec3(0.36, 0.22, 1.56)),
    ]
    var pr_ring2: List[Int] = [
        sp_cage.add_vert(Vec3(0.40, 0.40, 2.24)),
        sp_cage.add_vert(Vec3(0.74, 0.36, 2.22)),
        sp_cage.add_vert(Vec3(0.70, 0.23, 2.20)),
        sp_cage.add_vert(Vec3(0.40, 0.23, 2.22)),
    ]
    for k in range(4):
        var kn = (k + 1) % 4
        sp_cage.add_quad(pr_ring0[k], pr_ring1[k], pr_ring1[kn], pr_ring0[kn], group=0)
        sp_cage.add_quad(pr_ring1[k], pr_ring2[k], pr_ring2[kn], pr_ring1[kn], group=0)
        sp_cage.set_edge_sharpness(pr_ring0[k], pr_ring1[k], Float32(3.2))
        sp_cage.set_edge_sharpness(pr_ring1[k], pr_ring2[k], Float32(3.2))
        sp_cage.set_edge_sharpness(pr_ring2[k], pr_ring2[kn], Float32(3.6))

    sp_cage.add_quad(pr_ring2[0], pr_ring2[3], pr_ring2[2], pr_ring2[1], group=0)
    sp_cage.mirror_x_and_weld(eps=1e-4)

    var meshes = creased_subdivide(sp_cage, levels=2, split_sharp_threshold=1.4)
    var hull = meshes[0].copy()
    hull.base_color = 0xFF28364A
    hull.roughness = 0.28
    hull.metallic = 0.42
    hull.clearcoat = 0.92
    hull.clearcoat_roughness = 0.05

    var canopy = NativeMesh()
    if len(meshes) > 1:
        canopy = meshes[1].copy()
    canopy.base_color = 0xFF0C1520
    canopy.roughness = 0.05
    canopy.metallic = 0.12
    canopy.clearcoat = 1.0
    canopy.clearcoat_roughness = 0.02
    return (hull^, canopy^)


# ============================================================================
# 3. SubD Traffic Vehicle Archetypes (`0`=Fastback Coupe, `1`=Cyber-Sedan, `2`=Armored Van)
# ============================================================================

def build_subd_traffic_vehicle_parts(archetype: Int) -> Tuple[NativeMesh, NativeMesh]:
    """Builds `(body_mesh, glass_mesh)` for 3 urban traffic archetypes (`~1,408` watertight tris each)."""
    var arch = max(0, min(2, archetype))
    var st = List[List[Vec3]]()
    var b_groups: List[List[Int]]
    var long_sharp: List[Float32] = [0.0, 2.8, 3.0, 2.8, 0.0]
    var ring_sharp: List[Float32] = [3.6, 2.0, 1.4, 1.8, 2.0, 3.6]
    var front_rec: Float32
    var rear_rec: Float32
    var paint_col: UInt32

    if arch == 0:
        paint_col = 0xFFE8590C
        front_rec = Float32(1.98)
        rear_rec = Float32(-1.98)
        st.append([Vec3(0.0, 0.84, -2.10), Vec3(0.62, 0.80, -2.08), Vec3(0.90, 0.62, -2.06), Vec3(0.84, 0.24, -2.08), Vec3(0.0, 0.22, -2.08)])
        st.append([Vec3(0.0, 1.04, -1.25), Vec3(0.58, 0.98, -1.25), Vec3(0.94, 0.72, -1.25), Vec3(0.76, 0.58, -1.25), Vec3(0.0, 0.16, -1.25)])
        st.append([Vec3(0.0, 1.28, -0.18), Vec3(0.56, 1.20, -0.18), Vec3(0.90, 0.74, -0.18), Vec3(0.92, 0.18, -0.18), Vec3(0.0, 0.16, -0.18)])
        st.append([Vec3(0.0, 0.92, 0.72), Vec3(0.58, 0.88, 0.72), Vec3(0.90, 0.72, 0.72), Vec3(0.92, 0.18, 0.72), Vec3(0.0, 0.16, 0.72)])
        st.append([Vec3(0.0, 0.72, 1.35), Vec3(0.56, 0.72, 1.35), Vec3(0.92, 0.68, 1.35), Vec3(0.75, 0.56, 1.35), Vec3(0.0, 0.16, 1.35)])
        st.append([Vec3(0.0, 0.46, 2.12), Vec3(0.52, 0.46, 2.10), Vec3(0.88, 0.38, 2.08), Vec3(0.88, 0.18, 2.12), Vec3(0.0, 0.16, 2.12)])
        b_groups = [[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    elif arch == 1:
        paint_col = 0xFF3B4859
        front_rec = Float32(2.20)
        rear_rec = Float32(-2.20)
        long_sharp = [0.0, 3.4, 3.6, 3.0, 0.0]
        st.append([Vec3(0.0, 0.92, -2.32), Vec3(0.68, 0.90, -2.30), Vec3(0.92, 0.68, -2.28), Vec3(0.88, 0.24, -2.30), Vec3(0.0, 0.20, -2.30)])
        st.append([Vec3(0.0, 0.98, -1.42), Vec3(0.66, 0.96, -1.42), Vec3(0.95, 0.76, -1.42), Vec3(0.78, 0.60, -1.42), Vec3(0.0, 0.17, -1.42)])
        st.append([Vec3(0.0, 1.40, -0.35), Vec3(0.62, 1.34, -0.35), Vec3(0.94, 0.84, -0.35), Vec3(0.94, 0.19, -0.35), Vec3(0.0, 0.17, -0.35)])
        st.append([Vec3(0.0, 1.36, 0.58), Vec3(0.62, 1.30, 0.58), Vec3(0.94, 0.82, 0.58), Vec3(0.94, 0.19, 0.58), Vec3(0.0, 0.17, 0.58)])
        st.append([Vec3(0.0, 0.84, 1.44), Vec3(0.64, 0.82, 1.44), Vec3(0.94, 0.74, 1.44), Vec3(0.78, 0.58, 1.44), Vec3(0.0, 0.17, 1.44)])
        st.append([Vec3(0.0, 0.64, 2.34), Vec3(0.62, 0.62, 2.32), Vec3(0.90, 0.48, 2.30), Vec3(0.88, 0.20, 2.32), Vec3(0.0, 0.18, 2.32)])
        b_groups = [[0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]]
    else:
        paint_col = 0xFF2B303A
        front_rec = Float32(2.40)
        rear_rec = Float32(-2.42)
        long_sharp = [0.0, 3.6, 3.8, 3.4, 0.0]
        st.append([Vec3(0.0, 1.98, -2.52), Vec3(0.82, 1.92, -2.50), Vec3(1.04, 1.12, -2.52), Vec3(1.00, 0.28, -2.50), Vec3(0.0, 0.24, -2.50)])
        st.append([Vec3(0.0, 2.05, -1.52), Vec3(0.84, 1.98, -1.52), Vec3(1.06, 1.14, -1.52), Vec3(0.84, 0.68, -1.52), Vec3(0.0, 0.22, -1.52)])
        st.append([Vec3(0.0, 2.05, 0.20), Vec3(0.84, 1.98, 0.20), Vec3(1.06, 1.14, 0.20), Vec3(1.04, 0.24, 0.20), Vec3(0.0, 0.22, 0.20)])
        st.append([Vec3(0.0, 1.96, 1.48), Vec3(0.80, 1.90, 1.48), Vec3(1.04, 1.10, 1.48), Vec3(0.84, 0.68, 1.48), Vec3(0.0, 0.22, 1.48)])
        st.append([Vec3(0.0, 1.32, 2.18), Vec3(0.76, 1.28, 2.18), Vec3(1.02, 0.96, 2.18), Vec3(1.00, 0.26, 2.18), Vec3(0.0, 0.22, 2.18)])
        st.append([Vec3(0.0, 0.92, 2.54), Vec3(0.72, 0.90, 2.52), Vec3(0.98, 0.62, 2.52), Vec3(0.96, 0.26, 2.56), Vec3(0.0, 0.24, 2.56)])
        b_groups = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]]

    var cage = _make_manifold_p4_vehicle_cage(st, b_groups, long_sharp, ring_sharp, front_rec, rear_rec)
    cage.mirror_x_and_weld(eps=1e-4)

    var meshes = creased_subdivide(cage, levels=2, split_sharp_threshold=1.4)
    var body = meshes[0].copy()
    body.base_color = paint_col
    body.roughness = 0.28
    body.metallic = 0.30
    body.clearcoat = 0.88
    body.clearcoat_roughness = 0.06

    var glass = NativeMesh()
    if len(meshes) > 1:
        glass = meshes[1].copy()
    glass.base_color = 0xFF0E151E
    glass.roughness = 0.05
    glass.metallic = 0.12
    glass.clearcoat = 1.0
    glass.clearcoat_roughness = 0.02
    return (body^, glass^)


def build_subd_traffic_vehicle(archetype: Int) -> NativeMesh:
    """Unified single-mesh SubD traffic vehicle (`~1,536` tris, vertex-colored body + smoked glasshouse + cavity AO)."""
    var parts = build_subd_traffic_vehicle_parts(archetype)
    var out = parts[0].copy()
    var bcol = out.base_color
    var br = UInt8((bcol >> 16) & 255)
    var bg = UInt8((bcol >> 8) & 255)
    var bb = UInt8(bcol & 255)
    var vc0 = out.vertex_count()
    for i in range(vc0):
        out.colors[i * 4 + 0] = br
        out.colors[i * 4 + 1] = bg
        out.colors[i * 4 + 2] = bb
        out.colors[i * 4 + 3] = UInt8(255)

    ref gl = parts[1]
    var gvc = gl.vertex_count()
    for i in range(gvc):
        out.positions.append(gl.positions[i * 3 + 0])
        out.positions.append(gl.positions[i * 3 + 1])
        out.positions.append(gl.positions[i * 3 + 2])
        out.normals.append(gl.normals[i * 3 + 0])
        out.normals.append(gl.normals[i * 3 + 1])
        out.normals.append(gl.normals[i * 3 + 2])
        out.texcoords.append(gl.texcoords[i * 2 + 0])
        out.texcoords.append(gl.texcoords[i * 2 + 1])
        out.colors.append(UInt8(16))
        out.colors.append(UInt8(24))
        out.colors.append(UInt8(36))
        out.colors.append(UInt8(255))
        out.ao.append(gl.ao[i])
    for idx in gl.indices:
        out.indices.append(vc0 + idx)

    out.base_color = 0xFFFFFFFF
    out.ensure_bounds()
    return out^


# ============================================================================
# 4. Contoured SubD RollerCoaster Car Shells (`style = 0..3`, `~1,344` tris each)
# ============================================================================

def build_subd_coaster_car_parts(style: Int) -> Tuple[NativeMesh, NativeMesh]:
    """Builds `(shell_mesh, interior_bolster_mesh)` for 4 commercial coaster train styles (`~1,344` watertight tris)."""
    var st_mode = max(0, min(3, style))
    var st = List[List[Vec3]]()
    var b_groups: List[List[Int]]
    var long_sharp: List[Float32] = [0.0, 3.0, 3.4, 2.4, 2.8, 0.0]
    var ring_sharp: List[Float32] = [3.4, 2.2, 2.2, 3.4]
    var front_rec: Float32
    var rear_rec: Float32
    var shell_col: UInt32

    if st_mode == 0:
        shell_col = 0xFFE03131
        front_rec = Float32(1.18)
        rear_rec = Float32(-1.16)
        st.append([Vec3(0.0, 0.96, -1.24), Vec3(0.44, 0.94, -1.22), Vec3(0.58, 0.88, -1.22), Vec3(0.64, 0.56, -1.20), Vec3(0.52, 0.18, -1.18), Vec3(0.0, 0.14, -1.18)])
        st.append([Vec3(0.0, 0.42, -0.35), Vec3(0.42, 0.48, -0.35), Vec3(0.60, 0.78, -0.35), Vec3(0.66, 0.50, -0.35), Vec3(0.54, 0.16, -0.35), Vec3(0.0, 0.12, -0.35)])
        st.append([Vec3(0.0, 0.28, 0.48), Vec3(0.40, 0.34, 0.48), Vec3(0.58, 0.76, 0.48), Vec3(0.64, 0.48, 0.48), Vec3(0.52, 0.16, 0.48), Vec3(0.0, 0.12, 0.48)])
        st.append([Vec3(0.0, 0.68, 1.26), Vec3(0.36, 0.66, 1.24), Vec3(0.50, 0.62, 1.22), Vec3(0.56, 0.40, 1.24), Vec3(0.46, 0.18, 1.26), Vec3(0.0, 0.15, 1.26)])
        b_groups = [[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]]
    elif st_mode == 1:
        shell_col = 0xFF1971C2
        front_rec = Float32(1.56)
        rear_rec = Float32(-1.22)
        st.append([Vec3(0.0, 0.98, -1.30), Vec3(0.46, 0.94, -1.28), Vec3(0.60, 0.88, -1.28), Vec3(0.66, 0.54, -1.26), Vec3(0.54, 0.18, -1.24), Vec3(0.0, 0.14, -1.24)])
        st.append([Vec3(0.0, 0.32, -0.22), Vec3(0.42, 0.38, -0.22), Vec3(0.62, 0.78, -0.22), Vec3(0.68, 0.48, -0.22), Vec3(0.56, 0.15, -0.22), Vec3(0.0, 0.12, -0.22)])
        st.append([Vec3(0.0, 0.76, 0.72), Vec3(0.38, 0.74, 0.72), Vec3(0.56, 0.68, 0.72), Vec3(0.62, 0.44, 0.72), Vec3(0.50, 0.16, 0.72), Vec3(0.0, 0.13, 0.72)])
        st.append([Vec3(0.0, 0.34, 1.68), Vec3(0.18, 0.34, 1.66), Vec3(0.32, 0.32, 1.64), Vec3(0.38, 0.24, 1.65), Vec3(0.34, 0.15, 1.68), Vec3(0.0, 0.14, 1.68)])
        b_groups = [[1, 1, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
    elif st_mode == 2:
        shell_col = 0xFF7048E8
        front_rec = Float32(0.58)
        rear_rec = Float32(-0.66)
        long_sharp = [0.0, 3.2, 3.6, 3.0, 3.0, 0.0]
        st.append([Vec3(0.0, 0.18, -0.72), Vec3(0.24, 0.16, -0.70), Vec3(0.86, -0.18, -0.68), Vec3(0.92, -0.58, -0.68), Vec3(0.76, -0.92, -0.64), Vec3(0.0, -0.94, -0.64)])
        st.append([Vec3(0.0, 0.16, -0.18), Vec3(0.22, 0.14, -0.18), Vec3(0.88, -0.22, -0.18), Vec3(0.94, -0.64, -0.18), Vec3(0.82, -0.88, -0.18), Vec3(0.0, -0.86, -0.18)])
        st.append([Vec3(0.0, -0.48, 0.28), Vec3(0.46, -0.46, 0.28), Vec3(0.86, -0.52, 0.28), Vec3(0.90, -0.78, 0.28), Vec3(0.80, -0.94, 0.28), Vec3(0.0, -0.92, 0.28)])
        st.append([Vec3(0.0, -0.72, 0.64), Vec3(0.44, -0.72, 0.62), Vec3(0.82, -0.74, 0.62), Vec3(0.84, -0.88, 0.62), Vec3(0.74, -0.96, 0.64), Vec3(0.0, -0.95, 0.64)])
        b_groups = [[0, 0, 1, 1, 0], [1, 1, 1, 0, 0], [1, 1, 0, 0, 0]]
    else:
        shell_col = 0xFF9C5221
        front_rec = Float32(1.16)
        rear_rec = Float32(-1.16)
        long_sharp = [0.0, 3.6, 3.8, 3.6, 3.6, 0.0]
        ring_sharp = [3.8, 2.8, 2.8, 3.8]
        st.append([Vec3(0.0, 0.94, -1.22), Vec3(0.48, 0.94, -1.22), Vec3(0.60, 0.92, -1.22), Vec3(0.62, 0.56, -1.22), Vec3(0.60, 0.16, -1.22), Vec3(0.0, 0.14, -1.22)])
        st.append([Vec3(0.0, 0.38, -0.36), Vec3(0.46, 0.40, -0.36), Vec3(0.60, 0.84, -0.36), Vec3(0.62, 0.50, -0.36), Vec3(0.60, 0.16, -0.36), Vec3(0.0, 0.14, -0.36)])
        st.append([Vec3(0.0, 0.26, 0.46), Vec3(0.46, 0.28, 0.46), Vec3(0.60, 0.82, 0.46), Vec3(0.62, 0.48, 0.46), Vec3(0.60, 0.16, 0.46), Vec3(0.0, 0.14, 0.46)])
        st.append([Vec3(0.0, 0.78, 1.22), Vec3(0.44, 0.78, 1.22), Vec3(0.56, 0.76, 1.22), Vec3(0.58, 0.46, 1.22), Vec3(0.56, 0.16, 1.22), Vec3(0.0, 0.14, 1.22)])
        b_groups = [[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 0, 0, 0]]

    var cage = _make_manifold_p5_vehicle_cage(st, b_groups, long_sharp, ring_sharp, front_rec, rear_rec)
    cage.mirror_x_and_weld(eps=1e-4)

    var meshes = creased_subdivide(cage, levels=2, split_sharp_threshold=1.4)
    var shell = meshes[0].copy()
    shell.base_color = shell_col
    shell.roughness = 0.48 if st_mode == 3 else 0.22
    shell.metallic = 0.08 if st_mode == 3 else 0.28
    shell.clearcoat = 0.35 if st_mode == 3 else 0.95
    shell.clearcoat_roughness = 0.06

    var interior = NativeMesh()
    if len(meshes) > 1:
        interior = meshes[1].copy()
    interior.base_color = 0xFF212529
    interior.roughness = 0.62
    interior.metallic = 0.05
    return (shell^, interior^)


def build_subd_coaster_car_shell(style: Int) -> NativeMesh:
    """Unified single-mesh SubD coaster car shell + bolstered cockpit interior (`~1,344` tris)."""
    var parts = build_subd_coaster_car_parts(style)
    var out = parts[0].copy()
    var scol = out.base_color
    var sr = UInt8((scol >> 16) & 255)
    var sg = UInt8((scol >> 8) & 255)
    var sb = UInt8(scol & 255)
    var vc0 = out.vertex_count()
    for i in range(vc0):
        out.colors[i * 4 + 0] = sr
        out.colors[i * 4 + 1] = sg
        out.colors[i * 4 + 2] = sb
        out.colors[i * 4 + 3] = UInt8(255)

    ref seat = parts[1]
    var svc = seat.vertex_count()
    for i in range(svc):
        out.positions.append(seat.positions[i * 3 + 0])
        out.positions.append(seat.positions[i * 3 + 1])
        out.positions.append(seat.positions[i * 3 + 2])
        out.normals.append(seat.normals[i * 3 + 0])
        out.normals.append(seat.normals[i * 3 + 1])
        out.normals.append(seat.normals[i * 3 + 2])
        out.texcoords.append(seat.texcoords[i * 2 + 0])
        out.texcoords.append(seat.texcoords[i * 2 + 1])
        out.colors.append(UInt8(36))
        out.colors.append(UInt8(40))
        out.colors.append(UInt8(48))
        out.colors.append(UInt8(255))
        out.ao.append(seat.ao[i])
    for idx in seat.indices:
        out.indices.append(vc0 + idx)

    out.base_color = 0xFFFFFFFF
    out.ensure_bounds()
    return out^
