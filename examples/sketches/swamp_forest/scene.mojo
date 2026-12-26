"""Swamp Forest (`《沼泽森林》`) — Pure-Mojo 1.2 Vulkan Sunset Lagoon Showcase (`examples/sketches/swamp_forest/scene.mojo`).

Recreates a photorealistic backlit sunset swamp lagoon in 100% Pure Mojo 1.2:
  - Low golden-amber sunset disk veiled by crooked cypress branches & warm atmospheric haze
  - Volumetric diagonal sun god-ray shafts + layered drifting ground mist hovering over the water
  - Dark calm reflective lagoon with real mirrored tree/stump silhouettes & rippled specular sun path
  - Crooked cypress trees draped in hanging curtains of Spanish moss + jagged broken snags
  - Floating notched lily pads with gentle wave bobbing
  - Interactive collision-bending reed, cattail & backlit marsh-plume clusters that part naturally
    around the camera with spring-damped recovery
  - Exact 39-second choreographed tour matching open lagoon -> parting reed bed -> misty lagoon
"""
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.textures import mat_emissive, mat_pbr
from flint.sketch import Stage3D, StageMaterial

from botany import (
    add_jagged_stump,
    add_swamp_cypress_tree,
    build_lily_pad_mesh,
    build_reed_clump_meshes,
)
from textures import SwampMaterials, ensure_swamp_sunset_hdr_probe, hash2d


comptime TOUR_DURATION_SEC: Float32 = 39.0
comptime HDR_PATH: String = "examples/sketches/swamp_forest/swamp_sunset.hdr"
comptime _PI: Float32 = 3.14159265359
comptime _TAU: Float32 = 6.28318530718


@fieldwise_init
struct InteractiveReedCluster(Copyable, Movable):
    var reed_handle: Int
    var cattail_handle: Int
    var plume_handle: Int
    var pos: Vec3
    var base_yaw_deg: Float32
    var phase: Float32
    var tilt_x_deg: Float32
    var tilt_z_deg: Float32


@fieldwise_init
struct BobbingLilyPad(Copyable, Movable):
    var handle: Int
    var base_pos: Vec3
    var base_yaw_deg: Float32
    var phase: Float32


@fieldwise_init
struct DriftingMistSheet(Copyable, Movable):
    var handle: Int
    var base_pos: Vec3
    var drift_amp: Float32
    var phase: Float32


struct SwampSceneState(Copyable, Movable):
    var reeds: List[InteractiveReedCluster]
    var lily_pads: List[BobbingLilyPad]
    var mist_sheets: List[DriftingMistSheet]
    var tour_time: Float32

    def __init__(out self):
        self.reeds = List[InteractiveReedCluster]()
        self.lily_pads = List[BobbingLilyPad]()
        self.mist_sheets = List[DriftingMistSheet]()
        self.tour_time = Float32(0.0)


def _clip_and_mirror_y0(mesh: NativeMesh) -> NativeMesh:
    """Clips geometry to `Y >= 0.0` and mirrors across `Y = 0` for authentic lagoon reflections."""
    var out = NativeMesh()
    out.base_color = mesh.base_color
    out.roughness = mesh.roughness
    out.metallic = mesh.metallic
    out.double_sided = True
    var vc = mesh.vertex_count()
    var ic = len(mesh.indices)
    var has_n = len(mesh.normals) >= vc * 3
    var has_uv = len(mesh.texcoords) >= vc * 2
    var has_c = len(mesh.colors) >= vc * 4

    for t in range(0, ic - 2, 3):
        var i0 = mesh.indices[t]
        var i1 = mesh.indices[t + 1]
        var i2 = mesh.indices[t + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        var y0 = mesh.positions[i0 * 3 + 1]
        var y1 = mesh.positions[i1 * 3 + 1]
        var y2 = mesh.positions[i2 * 3 + 1]
        if y0 < Float32(0.0) and y1 < Float32(0.0) and y2 < Float32(0.0):
            continue
        var base = out.vertex_count()
        var ids: List[Int] = [i0, i2, i1]  # Flip winding for mirrored reflection
        for k in range(3):
            var vi = ids[k]
            var px = mesh.positions[vi * 3]
            var py = max(Float32(0.02), mesh.positions[vi * 3 + 1])
            var pz = mesh.positions[vi * 3 + 2]
            out.positions.append(px)
            out.positions.append(-py * Float32(0.96) - Float32(0.04))
            out.positions.append(pz)
            if has_n:
                out.normals.append(mesh.normals[vi * 3])
                out.normals.append(-mesh.normals[vi * 3 + 1])
                out.normals.append(mesh.normals[vi * 3 + 2])
            else:
                out.normals.append(Float32(0)); out.normals.append(Float32(-1)); out.normals.append(Float32(0))
            if has_uv:
                out.texcoords.append(mesh.texcoords[vi * 2])
                out.texcoords.append(mesh.texcoords[vi * 2 + 1])
            else:
                out.texcoords.append(Float32(0)); out.texcoords.append(Float32(0))
            if has_c:
                # Darken reflected silhouettes slightly to match dark tannin lagoon water
                out.colors.append(UInt8(Int(mesh.colors[vi * 4]) * 7 // 10))
                out.colors.append(UInt8(Int(mesh.colors[vi * 4 + 1]) * 7 // 10))
                out.colors.append(UInt8(Int(mesh.colors[vi * 4 + 2]) * 7 // 10))
                out.colors.append(mesh.colors[vi * 4 + 3])
            else:
                out.colors.append(UInt8(160)); out.colors.append(UInt8(150)); out.colors.append(UInt8(135)); out.colors.append(UInt8(255))
            out.ao.append(UInt8(200))
        out.indices.append(base)
        out.indices.append(base + 1)
        out.indices.append(base + 2)
    return out^


def _add_lagoon_reflected(mut stage: Stage3D, mesh: NativeMesh, mat: StageMaterial, name: String):
    _ = stage.add(mesh, mat, cast_shadows=True, name=name)
    var refl = _clip_and_mirror_y0(mesh)
    if refl.vertex_count() >= 3:
        _ = stage.add(refl, mat, cast_shadows=False, name=name + " (reflection)")


def _build_sunset_sky_dome() -> NativeMesh:
    """Warm sepia-amber sunset sky dome with bright golden solar halo straight ahead along -Z."""
    var mb = MeshBuilder(0xFFFFFFFF, Float32(1.0), Float32(0.0), double_sided=True)
    var r = Float32(165.0)
    var rings = 18
    var segs = 36
    var sun_dir = Vec3(0.24, 0.21, -0.948).normalized()

    for ri in range(rings + 1):
        var v = Float32(ri) / Float32(rings)
        var phi = v * _PI * Float32(0.56)  # Zenith down to slightly below horizon
        var sp = sin(phi)
        var cp = cos(phi)
        for si in range(segs + 1):
            var u = Float32(si) / Float32(segs)
            var th = u * _TAU
            var dir = Vec3(sin(th) * sp, cp, cos(th) * sp).normalized()
            var sdot = max(Float32(0.0), dir.dot(sun_dir))
            var elev = max(Float32(0.0), dir.y)
            var h_t = min(Float32(1.0), elev * Float32(2.6))
            # Horizon warm creamy gold -> mid-sky hazy sepia -> muted dark olive zenith
            var cr = Float32(0.95) * (Float32(1.0) - h_t) + Float32(0.42) * h_t
            var cg = Float32(0.76) * (Float32(1.0) - h_t) + Float32(0.35) * h_t
            var cb = Float32(0.52) * (Float32(1.0) - h_t) + Float32(0.24) * h_t
            var halo = sdot * sdot * sdot * sdot
            var core = halo * halo * halo
            cr = min(Float32(1.0), cr + halo * Float32(0.45) + core * Float32(0.8))
            cg = min(Float32(1.0), cg + halo * Float32(0.38) + core * Float32(0.7))
            cb = min(Float32(1.0), cb + halo * Float32(0.24) + core * Float32(0.55))
            var col = (
                UInt32(0xFF000000)
                | (UInt32(Int(cr * Float32(255.0))) << UInt32(16))
                | (UInt32(Int(cg * Float32(255.0))) << UInt32(8))
                | UInt32(Int(cb * Float32(255.0)))
            )
            _ = mb.add_vertex(dir * r, -dir, u, v, col)
    for ri in range(rings):
        for si in range(segs):
            var a = ri * (segs + 1) + si
            var b = a + 1
            var c = a + (segs + 1) + 1
            var d = a + (segs + 1)
            mb.add_quad(a, d, c, b)
    return mb^.finish()


def _build_water_plane(extent: Float32 = Float32(75.0), grid: Int = 36) -> NativeMesh:
    var mb = MeshBuilder(0xFFFFFFFF, Float32(0.10), Float32(0.0), double_sided=True)
    for z in range(grid + 1):
        var fz = Float32(z) / Float32(grid)
        var wz = -extent + fz * extent * Float32(2.0)
        for x in range(grid + 1):
            var fx = Float32(x) / Float32(grid)
            var wx = -extent + fx * extent * Float32(2.0)
            _ = mb.add_vertex(Vec3(wx, Float32(0.0), wz), Vec3(0, 1, 0), fx * Float32(24.0), fz * Float32(24.0), 0xFFFFFFFF)
    for z in range(grid):
        for x in range(grid):
            var a = z * (grid + 1) + x
            var b = a + 1
            var c = a + (grid + 1) + 1
            var d = a + (grid + 1)
            mb.add_quad(a, b, c, d)
    return mb^.finish()


def _build_mist_card(width: Float32, height: Float32) -> NativeMesh:
    var mb = MeshBuilder(0xFFFFFFFF, Float32(0.98), Float32(0.0), double_sided=True)
    var hw = width * Float32(0.5)
    var hh = height * Float32(0.5)
    var v0 = mb.add_vertex(Vec3(-hw, -hh, 0), Vec3(0, 0, 1), Float32(0), Float32(1), 0xFFFFFFFF)
    var v1 = mb.add_vertex(Vec3(hw, -hh, 0), Vec3(0, 0, 1), Float32(1), Float32(1), 0xFFFFFFFF)
    var v2 = mb.add_vertex(Vec3(hw, hh, 0), Vec3(0, 0, 1), Float32(1), Float32(0), 0xFFFFFFFF)
    var v3 = mb.add_vertex(Vec3(-hw, hh, 0), Vec3(0, 0, 1), Float32(0), Float32(0), 0xFFFFFFFF)
    mb.add_quad(v0, v1, v2, v3)
    return mb^.finish()


def build_swamp_scene(mut stage: Stage3D) -> SwampSceneState:
    """Constructs the complete sunset Swamp Forest lagoon scene inside `stage`."""
    var state = SwampSceneState()

    # 1. Golden-Amber Backlit Sunset Atmosphere, HDR Probe & Warm Bloom
    _ = ensure_swamp_sunset_hdr_probe(HDR_PATH)
    stage.mood("golden_hour")
    stage.set_background(Vec3(0.76, 0.62, 0.44))
    # Sun straight ahead along -Z, slightly right (+X ~ 14 deg right of -Z -> azimuth ~ 166 deg, low elevation 12 deg)
    stage.sun(
        azimuth_deg=Float32(166.0),
        elevation_deg=Float32(12.2),
        color=Vec3(1.0, 0.78, 0.46),
        intensity=Float32(16.5),
    )
    _ = stage.set_environment_map(HDR_PATH)
    stage.set_environment_intensity(Float32(0.58))
    stage.set_exposure(Float32(1.25))
    _ = stage.set_bloom(Float32(0.28), Float32(0.88))

    # Sunset sky dome + glowing solar disk veiled behind distant cypress crowns
    var sky_mesh = _build_sunset_sky_dome()
    var sky_mat = mat_pbr(Vec3(0.0, 0.0, 0.0), roughness=Float32(1.0))
    sky_mat.asset.emissive = Vec3(1.55, 1.32, 0.96)
    _ = stage.add(sky_mesh, sky_mat, cast_shadows=False, name="Swamp sunset sky")

    var sun_mb = MeshBuilder()
    sun_mb.add_ellipsoid(Vec3(23.5, 19.5, -92.0), Vec3(3.8, 3.8, 1.2), 10, 16, color=0xFFFFF4D2)
    _ = stage.add(
        sun_mb^.finish(),
        mat_emissive(Vec3(1.0, 0.88, 0.62), intensity=Float32(9.5)),
        cast_shadows=False,
        name="Golden sunset disk",
    )

    # 2. Procedural PBR Material Palette
    var mats = SwampMaterials(stage)

    # 3. Dark Muddy Swamp Lakebed + Translucent Rippled Water Surface + Shimmering Sun Path
    var bed_mb = MeshBuilder(0xFF15120D, Float32(0.95), Float32(0.0))
    var b0 = bed_mb.add_vertex(Vec3(-85, Float32(-1.45), -85), Vec3(0, 1, 0), Float32(0), Float32(0), 0xFF14110D)
    var b1 = bed_mb.add_vertex(Vec3(85, Float32(-1.45), -85), Vec3(0, 1, 0), Float32(1), Float32(0), 0xFF14110D)
    var b2 = bed_mb.add_vertex(Vec3(85, Float32(-1.45), 85), Vec3(0, 1, 0), Float32(1), Float32(1), 0xFF14110D)
    var b3 = bed_mb.add_vertex(Vec3(-85, Float32(-1.45), 85), Vec3(0, 1, 0), Float32(0), Float32(1), 0xFF14110D)
    bed_mb.add_quad(b0, b1, b2, b3)
    _ = stage.add(bed_mb^.finish(), mat_pbr(Vec3(0.06, 0.05, 0.035), roughness=Float32(0.96)), cast_shadows=False, name="Swamp silt bed")

    var water_mesh = _build_water_plane(Float32(75.0), 36)
    _ = stage.add(water_mesh, mats.lagoon_water, cast_shadows=False, name="Lagoon reflective water")

    # 4. Crooked Moss-Draped Swamp Cypress Forest & Iconic Jagged Stumps (with Mirrored Reflections!)
    var trunk_mb = MeshBuilder()
    var canopy_mb = MeshBuilder(double_sided=True)
    var moss_mb = MeshBuilder(double_sided=True)
    var stump_mb = MeshBuilder()

    # Hero framing foreground & midground cypresses matching @MabraX's lagoon composition
    # Left dramatic overhanging tree framing 00:01 & 00:37
    add_swamp_cypress_tree(trunk_mb, canopy_mb, moss_mb, Vec3(-5.8, 0.0, 5.2), Float32(10.5), Float32(0.46), Vec3(0.85, 0, -0.25), 11, Float32(1.25))
    # Right channel cypress flanking the reed bed
    add_swamp_cypress_tree(trunk_mb, canopy_mb, moss_mb, Vec3(6.8, 0.0, 1.5), Float32(11.2), Float32(0.44), Vec3(-0.65, 0, -0.2), 23, Float32(1.2))
    # Midground silhouettes framing the golden sun reflection
    add_swamp_cypress_tree(trunk_mb, canopy_mb, moss_mb, Vec3(-8.5, 0.0, -7.2), Float32(12.0), Float32(0.48), Vec3(0.55, 0, 0.15), 37, Float32(1.15))
    add_swamp_cypress_tree(trunk_mb, canopy_mb, moss_mb, Vec3(8.2, 0.0, -11.4), Float32(11.8), Float32(0.45), Vec3(-0.72, 0, 0.10), 41, Float32(1.2))
    add_swamp_cypress_tree(trunk_mb, canopy_mb, moss_mb, Vec3(-3.4, 0.0, -20.5), Float32(10.8), Float32(0.36), Vec3(0.62, 0, -0.1), 53, Float32(1.1))
    add_swamp_cypress_tree(trunk_mb, canopy_mb, moss_mb, Vec3(5.6, 0.0, -24.5), Float32(12.6), Float32(0.42), Vec3(-0.48, 0, 0.2), 67, Float32(1.1))

    # Distant swamp forest treeline veiling the sunset horizon
    for ti in range(28):
        var side = Float32(-1.0) if (ti % 2 == 0) else Float32(1.0)
        var ring_t = Float32(ti) / Float32(28.0)
        var tx = side * (Float32(4.2) + hash2d(ti * 19, 3) * Float32(26.0))
        if ti % 5 == 0:
            tx = (hash2d(ti * 31, 7) - Float32(0.5)) * Float32(18.0)
        var tz = Float32(-14.0) - ring_t * Float32(40.0) - hash2d(ti * 11, 5) * Float32(8.0)
        # Keep the immediate hero sun corridor gently framed rather than blocked solid
        if abs(tx - Float32(1.5)) < Float32(2.8) and tz > Float32(-28.0):
            tx += side * Float32(4.5)
        var th = Float32(8.5) + hash2d(ti * 13, 17) * Float32(6.5)
        var tr = Float32(0.24) + hash2d(ti * 29, 11) * Float32(0.22)
        var lx = (hash2d(ti * 7, 23) - Float32(0.5)) * Float32(1.1)
        var lz = (hash2d(ti * 5, 29) - Float32(0.5)) * Float32(0.7)
        add_swamp_cypress_tree(trunk_mb, canopy_mb, moss_mb, Vec3(tx, 0.0, tz), th, tr, Vec3(lx, 0, lz), 100 + ti * 13, Float32(0.9))

    # Iconic jagged weathered tree stumps/snags rising directly out of the lagoon!
    add_jagged_stump(stump_mb, Vec3(-2.6, 0.0, -1.8), Float32(2.35), Float32(0.42), Vec3(0.18, 0, -0.10), 17)
    add_jagged_stump(stump_mb, Vec3(3.9, 0.0, -15.6), Float32(2.65), Float32(0.56), Vec3(-0.24, 0, 0.12), 29)
    add_jagged_stump(stump_mb, Vec3(-4.4, 0.0, -15.2), Float32(1.95), Float32(0.36), Vec3(0.22, 0, 0.14), 43)
    add_jagged_stump(stump_mb, Vec3(1.6, 0.0, -23.0), Float32(1.45), Float32(0.32), Vec3(-0.12, 0, -0.08), 61)
    add_jagged_stump(stump_mb, Vec3(-6.4, 0.0, 2.2), Float32(1.30), Float32(0.34), Vec3(0.15, 0, 0.05), 79)

    _add_lagoon_reflected(stage, trunk_mb^.finish(), mats.cypress_bark, "Swamp cypress trunks")
    _add_lagoon_reflected(stage, stump_mb^.finish(), mats.cypress_bark, "Weathered lagoon stumps")
    _add_lagoon_reflected(stage, canopy_mb^.finish(), mats.canopy_leaves, "Cypress foliage canopy")
    _add_lagoon_reflected(stage, moss_mb^.finish(), mats.spanish_moss, "Hanging Spanish moss")

    # 5. Interactive Collision-Bending Reed, Cattail & Marsh-Plume Clusters!
    # 3 distinct clump archetypes shared across 42 independently animated handles
    var c0 = build_reed_clump_meshes(101, 13, True)
    var c1 = build_reed_clump_meshes(211, 12, True)
    var c2 = build_reed_clump_meshes(307, 10, False)

    for ri in range(42):
        var rx: Float32
        var rz: Float32
        if ri < 20:
            # Dense navigable reed & cattail bed directly along the 00:07-00:22 glide path!
            var t = Float32(ri) / Float32(20.0)
            rx = Float32(1.1) + hash2d(ri * 17, 3) * Float32(4.2)
            rz = Float32(4.2) - t * Float32(13.5) + (hash2d(ri * 23, 9) - Float32(0.5)) * Float32(1.4)
        elif ri < 32:
            # Foreground right & left channel margins
            var k = ri - 20
            var side = Float32(1.0) if (k % 2 == 0) else Float32(-1.0)
            rx = side * (Float32(3.4) + hash2d(k * 19, 11) * Float32(4.5))
            rz = Float32(8.5) - Float32(k) * Float32(1.6)
        else:
            # Mid-lagoon reed islands around the stumps (visible at 00:27 & 00:37)
            var k = ri - 32
            rx = Float32(2.6) + hash2d(k * 29, 7) * Float32(5.2) if (k % 2 == 0) else Float32(-6.5) - hash2d(k * 31, 5) * Float32(3.5)
            rz = Float32(-11.5) - Float32(k) * Float32(1.4)

        var pos = Vec3(rx, Float32(0.0), rz)
        var yaw = hash2d(ri * 41, 13) * Float32(360.0)
        var kind = ri % 3
        var r_h: Int
        var cat_h = -1
        var pl_h = -1
        if kind == 0:
            r_h = stage.add(c0[0], mats.reed_blade, pos=pos, rot_deg=Vec3(0, yaw, 0), cast_shadows=False, name="Reed clump")
            if c0[1].vertex_count() > 0:
                cat_h = stage.add(c0[1], mats.cattail_head, pos=pos, rot_deg=Vec3(0, yaw, 0), cast_shadows=False, name="Cattails")
            if c0[2].vertex_count() > 0:
                pl_h = stage.add(c0[2], mats.marsh_plume, pos=pos, rot_deg=Vec3(0, yaw, 0), cast_shadows=False, name="Marsh plumes")
        elif kind == 1:
            r_h = stage.add(c1[0], mats.reed_blade, pos=pos, rot_deg=Vec3(0, yaw, 0), cast_shadows=False, name="Reed clump")
            if c1[1].vertex_count() > 0:
                cat_h = stage.add(c1[1], mats.cattail_head, pos=pos, rot_deg=Vec3(0, yaw, 0), cast_shadows=False, name="Cattails")
            if c1[2].vertex_count() > 0:
                pl_h = stage.add(c1[2], mats.marsh_plume, pos=pos, rot_deg=Vec3(0, yaw, 0), cast_shadows=False, name="Marsh plumes")
        else:
            r_h = stage.add(c2[0], mats.reed_blade, pos=pos, rot_deg=Vec3(0, yaw, 0), cast_shadows=False, name="Reed clump")
            if c2[2].vertex_count() > 0:
                pl_h = stage.add(c2[2], mats.marsh_plume, pos=pos, rot_deg=Vec3(0, yaw, 0), cast_shadows=False, name="Marsh plumes")

        state.reeds.append(
            InteractiveReedCluster(r_h, cat_h, pl_h, pos, yaw, hash2d(ri * 13, 29) * _TAU, Float32(0.0), Float32(0.0))
        )

    # 6. Floating Notched Lily Pads (left foreground channel + mid-lagoon cluster)
    var pad_sm = build_lily_pad_mesh(Float32(0.18), 14)
    var pad_lg = build_lily_pad_mesh(Float32(0.28), 14)
    for li in range(28):
        var lx: Float32
        var lz: Float32
        if li < 14:
            # Left open-water channel foreground (00:01)
            lx = Float32(-3.2) + hash2d(li * 11, 5) * Float32(2.8)
            lz = Float32(3.2) + hash2d(li * 17, 7) * Float32(5.6)
        else:
            # Open misty lagoon around stumps (00:27 & 00:37)
            var k = li - 14
            lx = Float32(-1.6) + hash2d(k * 13, 19) * Float32(4.4)
            lz = Float32(-11.2) - hash2d(k * 23, 3) * Float32(6.8)
        var yaw = hash2d(li * 31, 11) * Float32(360.0)
        var pos = Vec3(lx, Float32(0.014), lz)
        var lh = stage.add(
            pad_lg if (li % 3 == 0) else pad_sm,
            mats.lily_pad,
            pos=pos,
            rot_deg=Vec3(0, yaw, 0),
            cast_shadows=False,
            name="Lily pad",
        )
        state.lily_pads.append(BobbingLilyPad(lh, pos, yaw, hash2d(li * 7, 37) * _TAU))

    # 7. Layered Low-Lying Golden Ground Mist & Volumetric Diagonal Sun God-Ray Shafts
    var mist_card = _build_mist_card(Float32(14.0), Float32(3.2))
    for mi in range(14):
        var mx = (hash2d(mi * 17, 5) - Float32(0.5)) * Float32(24.0)
        var mz = Float32(-3.5) - Float32(mi) * Float32(2.8)
        var my = Float32(0.95) + hash2d(mi * 29, 3) * Float32(1.1)
        var mh = stage.add(
            mist_card,
            mats.mist_wisp,
            pos=Vec3(mx, my, mz),
            rot_deg=Vec3(0, (hash2d(mi * 7, 13) - Float32(0.5)) * Float32(24.0), 0),
            cast_shadows=False,
            name="Lagoon ground mist",
        )
        state.mist_sheets.append(DriftingMistSheet(mh, Vec3(mx, my, mz), Float32(0.6) + hash2d(mi, 11) * Float32(0.7), hash2d(mi * 5, 19) * _TAU))

    var shaft_card = _build_mist_card(Float32(5.2), Float32(18.0))
    for si in range(7):
        var sx = Float32(-7.0) + Float32(si) * Float32(3.1)
        var sz = Float32(-14.0) - Float32(si % 3) * Float32(7.5)
        var sy = Float32(6.8)
        # Slanted diagonally from the upper-right solar disk down toward the misty water!
        _ = stage.add(
            shaft_card,
            mats.godray_shaft,
            pos=Vec3(sx, sy, sz),
            rot_deg=Vec3(Float32(14.0), Float32(-12.0), Float32(-22.0)),
            cast_shadows=False,
            name="Volumetric sun shaft",
        )

    # Warm low backlit bounce fill light on the misty lagoon center
    _ = stage.point_light(Vec3(Float32(3.5), Float32(2.4), Float32(-18.0)), Vec3(1.0, 0.78, 0.44), Float32(28.0), Float32(26.0))

    # Initial camera at t = 1s matching the iconic opening open-channel frame
    update_swamp_frame(stage, state, Float32(1.0), Float32(0.016))
    return state^


def sample_swamp_tour_camera(t_sec: Float32) -> Tuple[Vec3, Vec3]:
    """39-second choreographed camera matching @MabraX's Swamp Forest video beats:
    00:01 open water channel -> 00:07-00:22 gliding through parting reed bed -> 00:27-00:37 misty lagoon."""
    var t = max(Float32(0.0), min(TOUR_DURATION_SEC, t_sec))
    var eye: Vec3
    var target: Vec3

    if t <= Float32(7.0):
        # Segment 1: Open water channel looking toward the golden sunset & stumps
        var u = t / Float32(7.0)
        var s = u * u * (Float32(3.0) - Float32(2.0) * u)
        eye = Vec3(
            Float32(-0.4) + s * Float32(2.4),
            Float32(1.18) - s * Float32(0.12),
            Float32(10.8) - s * Float32(7.8),
        )
        target = Vec3(
            Float32(1.2) + s * Float32(1.4),
            Float32(1.85) - s * Float32(0.25),
            Float32(-26.0),
        )
    elif t <= Float32(22.0):
        # Segment 2: Pushing directly into and through dense parting cattails & backlit reeds
        var u = (t - Float32(7.0)) / Float32(15.0)
        var s = u * u * (Float32(3.0) - Float32(2.0) * u)
        var weave = sin(u * _PI) * Float32(1.35)
        eye = Vec3(
            Float32(2.0) + weave - s * Float32(1.2),
            Float32(1.04) + sin(u * _TAU) * Float32(0.04),
            Float32(3.0) - s * Float32(11.4),
        )
        target = Vec3(
            Float32(2.6) - s * Float32(1.4),
            Float32(1.55) + sin(u * _PI) * Float32(0.2),
            Float32(-28.0),
        )
    else:
        # Segment 3: Emerging back out into the misty open lagoon past the large stumps & lily pads
        var u = (t - Float32(22.0)) / Float32(17.0)
        var s = u * u * (Float32(3.0) - Float32(2.0) * u)
        eye = Vec3(
            Float32(0.8) - s * Float32(1.8),
            Float32(1.08) + s * Float32(0.22),
            Float32(-8.4) - s * Float32(3.2),
        )
        target = Vec3(
            Float32(1.2) + s * Float32(1.6),
            Float32(1.75) + s * Float32(0.35),
            Float32(-32.0),
        )
    return (eye, target)


def update_swamp_frame(
    mut stage: Stage3D,
    mut state: SwampSceneState,
    t_sec: Float32,
    dt: Float32,
    drive_camera: Bool = True,
):
    """Updates tour camera (optional), collision-bending reeds, bobbing lily pads & drifting mist."""
    state.tour_time = t_sec
    var cam_eye: Vec3
    if drive_camera:
        var cam = sample_swamp_tour_camera(t_sec)
        cam_eye = cam[0]
        stage.set_camera(cam[0], cam[1], fov_deg=Float32(48.0))
    else:
        cam_eye = stage.camera_eye()

    # 1. Collision-driven reed & cattail parting + gentle evening breeze
    var push_r = Float32(2.4)
    var blend = min(Float32(1.0), max(Float32(0.18), dt * Float32(6.5)))
    for i in range(len(state.reeds)):
        ref r = state.reeds[i]
        var dx = r.pos.x - cam_eye.x
        var dz = r.pos.z - cam_eye.z
        var d = sqrt(dx * dx + dz * dz)

        var wind_x = sin(t_sec * Float32(1.35) + r.phase) * Float32(3.2)
        var wind_z = cos(t_sec * Float32(1.10) + r.phase * Float32(1.3)) * Float32(2.6)
        var target_tx = wind_x
        var target_tz = wind_z

        if d < push_r:
            var inv_d = Float32(1.0) / max(Float32(0.18), d)
            var push = (Float32(1.0) - d / push_r)
            var strength = push * push * Float32(52.0)
            # Tilt outward away from the camera lens so stalks part gracefully!
            target_tx += (dz * inv_d) * strength
            target_tz -= (dx * inv_d) * strength

        r.tilt_x_deg += (target_tx - r.tilt_x_deg) * blend
        r.tilt_z_deg += (target_tz - r.tilt_z_deg) * blend
        var rot = Vec3(r.tilt_x_deg, r.base_yaw_deg, r.tilt_z_deg)
        stage.set_rot(r.reed_handle, rot)
        if r.cattail_handle >= 0:
            stage.set_rot(r.cattail_handle, rot)
        if r.plume_handle >= 0:
            stage.set_rot(r.plume_handle, rot)

    # 2. Gentle lagoon ripple bobbing on floating lily pads (+ wake heave near camera)
    for i in range(len(state.lily_pads)):
        ref lp = state.lily_pads[i]
        var dx = lp.base_pos.x - cam_eye.x
        var dz = lp.base_pos.z - cam_eye.z
        var d = sqrt(dx * dx + dz * dz)
        var wake = max(Float32(0.0), Float32(1.0) - d / Float32(3.5)) * sin(d * Float32(5.0) - t_sec * Float32(4.5)) * Float32(0.025)
        var bob = sin(t_sec * Float32(1.4) + lp.phase) * Float32(0.008) + wake
        stage.set_pos(lp.handle, Vec3(lp.base_pos.x, lp.base_pos.y + bob, lp.base_pos.z))
        var tilt = sin(t_sec * Float32(1.6) + lp.phase) * Float32(2.4) + wake * Float32(180.0)
        stage.set_rot(lp.handle, Vec3(tilt, lp.base_yaw_deg, tilt * Float32(0.6)))

    # 3. Slow drifting ground mist banks hovering above the lagoon
    for i in range(len(state.mist_sheets)):
        ref ms = state.mist_sheets[i]
        var drift = sin(t_sec * Float32(0.28) + ms.phase) * ms.drift_amp
        stage.set_pos(ms.handle, Vec3(ms.base_pos.x + drift, ms.base_pos.y, ms.base_pos.z))
