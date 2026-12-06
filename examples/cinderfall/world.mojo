"""Cinderfall Keep — Procedural World, 500K Excluded GPU Grass, SDF Cliff Arches,
.flook Lookdev, Destructible Keep Wall, Tearable XPBD Banners & Streaming NavMesh
(`examples/cinderfall/world.mojo`).
"""
from std.collections import List
from std.math import cos, max, min, sin, sqrt
from flint.app.engine_app import EngineApp, Resource
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.audio.acoustics import (
    AcousticMaterialTable,
    AcousticPortal,
    PortalDiffractionResult,
    evaluate_portal_diffraction,
)
from flint.audio.biome_soundscape import BiomeWeatherState
from flint.audio.foley import FOLEY_MAT_STONE
from flint.audio.server import AudioServer
from flint.core.math import Quat, Vec2, Vec3
from flint.ecs.world import Entity, comp_hash64
from flint.nav.navmesh import NavMesh
from flint.nav.plugin import NavPluginStateResource
from flint.nav.streaming_cache import (
    StreamingNavConfig,
    StreamingNavTileCache,
)
from flint.physics.bvh import Bvh8MeshCollider
from flint.physics.destruction import DestructibleComponent
from flint.physics.plugin import ColliderComponent, RigidBodyComponent
from flint.physics.world import BODY_MOTION_STATIC, PhysicsWorld
from flint.physics.xpbd_tear import TearableCloth, TearableGrappleRope
from flint.procedural.sdf import SdfDcConfig, SdfGraph, contour_sdf
from flint.procedural.shapes import box, cylinder, icosahedron
from flint.procedural.terrain_graph import TerrainSpline
from flint.procedural.weathering import (
    WeatheringConfig,
    WeatheringPalette,
    analyze_mesh_weathering,
    bake_weathering_vertex_colors,
)
from flint.procedural.world_recipe import (
    RECIPE_OP_SPLINE_CARVE,
    RECIPE_OP_TERRAIN,
    RECIPE_OP_WFC_SETTLEMENT,
    WorldRecipeGraph,
    WorldRecipeOutput,
)
from flint.render.aaa_foliage_field import (
    FoliageFieldConfig,
    FoliageFieldSystem,
    TrampleStamp,
)
from flint.render.material_graph import MaterialAsset
from flint.render.plugin import (
    CameraComponent,
    EnvironmentComponent,
    MeshRendererComponent,
    PointLightComponent,
)
from flint.render.render_world import ScalableRenderer
from flint.render.sketch_effects import (
    FlookLookdevProfile,
    STYLIZED_FX_CHROMATIC_SHADOW,
    STYLIZED_FX_CREASE_INK,
    STYLIZED_FX_OBJECT_ANCHORED_HATCH,
)
from flint.scene.transform_hierarchy import LocalTransform


def build_cinderfall_recipe(erosion_droplets: Float32 = 900.0) -> WorldRecipeGraph:
    """Builds Cinderfall Keep's deterministic `WorldRecipeGraph`:
    1. Hydraulically & thermally eroded coastal basalt fjord (`RECIPE_OP_TERRAIN`).
    2. Carved fjord river channel + crossing causeway road & arched spline bridge (`RECIPE_OP_SPLINE_CARVE`).
    3. Terrain-conforming `WfcGrid3D` ruined keep courtyard overlooking the fjord (`RECIPE_OP_WFC_SETTLEMENT`).
    """
    var recipe = WorldRecipeGraph()

    var n_terrain = recipe.add_node("fjord_terrain", RECIPE_OP_TERRAIN, seed=314159)
    _ = recipe.set_param(n_terrain, "grid_size", Float32(40.0), Float32(16.0), Float32(64.0), Float32(4.0))
    _ = recipe.set_param(n_terrain, "cell_size", Float32(1.5), Float32(0.5), Float32(4.0), Float32(0.25))
    _ = recipe.set_param(n_terrain, "height_scale", Float32(4.6), Float32(1.0), Float32(18.0), Float32(0.5))
    _ = recipe.set_param(n_terrain, "frequency", Float32(0.028), Float32(0.01), Float32(0.1), Float32(0.004))
    _ = recipe.set_param(n_terrain, "erosion_droplets", erosion_droplets, Float32(0.0), Float32(3000.0), Float32(100.0))
    _ = recipe.set_param(n_terrain, "thermal_iters", Float32(6.0), Float32(0.0), Float32(20.0), Float32(1.0))
    _ = recipe.set_param(n_terrain, "origin_x", Float32(-30.0), Float32(-120.0), Float32(120.0), Float32(1.0))
    _ = recipe.set_param(n_terrain, "origin_z", Float32(-30.0), Float32(-120.0), Float32(120.0), Float32(1.0))

    # Fjord channel running East-West south of the keep headland
    var river_pts = List[Vec3]()
    river_pts.append(Vec3(-26.0, 0.0, 8.5))
    river_pts.append(Vec3(-10.0, 0.0, 6.2))
    river_pts.append(Vec3(6.0, 0.0, 7.0))
    river_pts.append(Vec3(24.0, 0.0, 9.5))
    _ = recipe.splines.add_spline(
        TerrainSpline.river(0, river_pts^, half_width=Float32(2.6), shoulder_width=Float32(1.8), carve_depth=Float32(1.6))
    )

    # Causeway approach road crossing the fjord via an arched masonry spline bridge into the keep gate
    var road_pts = List[Vec3]()
    road_pts.append(Vec3(0.0, 0.0, 22.0))
    road_pts.append(Vec3(0.0, 0.0, 12.0))
    road_pts.append(Vec3(0.0, 0.0, 1.0))
    road_pts.append(Vec3(0.0, 0.0, -14.0))
    _ = recipe.splines.add_spline(
        TerrainSpline.road(
            1, road_pts^, half_width=Float32(2.0), shoulder_width=Float32(1.4), bridge_clearance=Float32(1.35)
        )
    )

    var carve_in = List[Int]()
    carve_in.append(n_terrain)
    var n_carve = recipe.add_node("fjord_splines", RECIPE_OP_SPLINE_CARVE, seed=314160, inputs=carve_in)

    # WfcGrid3D fortified keep complex on the north basalt ridge
    var wfc_in = List[Int]()
    wfc_in.append(n_carve)
    var n_wfc = recipe.add_node("cinderfall_wfc_keep", RECIPE_OP_WFC_SETTLEMENT, seed=314161, inputs=wfc_in)
    _ = recipe.set_param(n_wfc, "grid_x", Float32(3.0), Float32(2.0), Float32(6.0), Float32(1.0))
    _ = recipe.set_param(n_wfc, "grid_y", Float32(2.0), Float32(1.0), Float32(3.0), Float32(1.0))
    _ = recipe.set_param(n_wfc, "grid_z", Float32(3.0), Float32(2.0), Float32(6.0), Float32(1.0))
    _ = recipe.set_param(n_wfc, "cell_size", Float32(4.4), Float32(3.0), Float32(8.0), Float32(0.5))
    _ = recipe.set_param(n_wfc, "story_height", Float32(3.2), Float32(2.4), Float32(4.5), Float32(0.2))
    _ = recipe.set_param(n_wfc, "origin_x", Float32(-6.6), Float32(-30.0), Float32(30.0), Float32(0.5))
    _ = recipe.set_param(n_wfc, "origin_z", Float32(-19.5), Float32(-30.0), Float32(30.0), Float32(0.5))
    _ = recipe.set_param(n_wfc, "max_slope", Float32(1.1), Float32(0.3), Float32(1.8), Float32(0.05))

    return recipe^


def build_cinderfall_cliff_arch_sdf() -> SdfGraph:
    """Sculpts a weathered Nordic basalt cliff arch framing Cinderfall Keep's gatehouse."""
    var g = SdfGraph()
    var left_buttress = g.round_box(Vec3(0.85, 2.35, 0.90), radius=Float32(0.14), center=Vec3(-2.65, 2.25, 0.0))
    var right_buttress = g.round_box(Vec3(0.85, 2.35, 0.90), radius=Float32(0.14), center=Vec3(2.65, 2.25, 0.0))
    var crown = g.round_box(Vec3(3.55, 0.72, 0.95), radius=Float32(0.16), center=Vec3(0.0, 4.45, 0.0))
    var crest = g.round_box(Vec3(3.80, 0.24, 1.05), radius=Float32(0.08), center=Vec3(0.0, 5.10, 0.0))
    var u0 = g.smooth_union(left_buttress, right_buttress, Float32(0.18))
    var u1 = g.smooth_union(u0, crown, Float32(0.28))
    var u2 = g.smooth_union(u1, crest, Float32(0.12))

    # Carve dramatic gothic gateway passage & beacon embrasure
    var passage = g.round_box(Vec3(1.65, 2.05, 1.65), radius=Float32(0.55), center=Vec3(0.0, 1.85, 0.0))
    var oculus = g.sphere(Float32(0.46), Vec3(0.0, 4.50, 0.72))
    var c0 = g.smooth_subtract(u2, passage, Float32(0.12))
    var c1 = g.smooth_subtract(c0, oculus, Float32(0.08))
    g.set_root(c1)
    return g^


def build_cinderfall_lookdev(preset_idx: Int = 0, ink_strength: Float32 = 0.35) -> FlookLookdevProfile:
    """Constructs and validates Cinderfall Keep's portable `<4 KB` `.flook` lookdev profile."""
    if preset_idx == 1:
        var p = FlookLookdevProfile.preset_arcane_painterly()
        p.config.ink_strength = ink_strength
        return p^
    if preset_idx == 2:
        var p = FlookLookdevProfile.preset_spiderverse_halftone()
        p.config.ink_strength = ink_strength
        return p^

    var prof = FlookLookdevProfile("cinderfall_nordic_ember")
    prof.tonemapper = String("agx")
    prof.exposure_bias = Float32(0.15)
    prof.config.flags = STYLIZED_FX_CHROMATIC_SHADOW | STYLIZED_FX_OBJECT_ANCHORED_HATCH
    if ink_strength > Float32(0.05):
        prof.config.flags |= STYLIZED_FX_CREASE_INK
    prof.config.ink_thickness_px = Float32(1.4)
    prof.config.ink_depth_thresh = Float32(0.05)
    prof.config.ink_strength = ink_strength
    prof.object_hatch_scale = Float32(12.0)
    prof.shadow_tint = Vec3(0.38, 0.48, 0.74)
    prof.shadow_tint_strength = Float32(0.28)
    prof.rim_tint = Vec3(1.0, 0.68, 0.34)
    return prof^


struct CinderfallWorldState(Resource, Movable):
    """Live world resource holding Cinderfall Keep's procedural world, 500K grass system,
    tearable XPBD cloth/rope, acoustic portals, lookdev profile, and key entity handles."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("examples.cinderfall.CinderfallWorldState")

    var recipe: WorldRecipeGraph
    var world_out: WorldRecipeOutput
    var foliage_sys: FoliageFieldSystem
    var grass_blades_uploaded: Int
    var grass_excluded_count: Int
    var lookdev: FlookLookdevProfile
    var flook_json_bytes: Int
    var banner_cloth: TearableCloth
    var grapple_rope: TearableGrappleRope
    var banner_entity: Entity
    var banner_mat_id: Int
    var rope_entity: Entity
    var rope_mat_id: Int
    var breach_wall_entity: Entity
    var breach_wall_body_id: Int
    var breach_wall_center: Vec3
    var breach_wall_half_extents: Vec3
    var breach_wall_shattered: Bool
    var parapet_pos: Vec3
    var camera_entity: Entity
    var env_entity: Entity
    var player_entity: Entity
    var scout_entity: Entity
    var enemy_entities: List[Entity]
    var ground_y: Float32
    var gate_portal: AcousticPortal
    var acoustic_mats: AcousticMaterialTable
    var portal_bvh: Bvh8MeshCollider
    var last_portal_diffraction: PortalDiffractionResult
    var weather: BiomeWeatherState

    def __init__(out self):
        self.recipe = WorldRecipeGraph()
        self.world_out = WorldRecipeOutput()
        self.foliage_sys = FoliageFieldSystem(FoliageFieldConfig.default_meadow(max_blades=500000))
        self.grass_blades_uploaded = 0
        self.grass_excluded_count = 0
        self.lookdev = FlookLookdevProfile("cinderfall_nordic_ember")
        self.flook_json_bytes = 0
        self.banner_cloth = TearableCloth()
        self.grapple_rope = TearableGrappleRope()
        self.banner_entity = Entity()
        self.banner_mat_id = 0
        self.rope_entity = Entity()
        self.rope_mat_id = 0
        self.breach_wall_entity = Entity()
        self.breach_wall_body_id = -1
        self.breach_wall_center = Vec3(0.0, 2.0, -4.0)
        self.breach_wall_half_extents = Vec3(2.4, 1.8, 0.55)
        self.breach_wall_shattered = False
        self.parapet_pos = Vec3(3.4, 0.0, 1.5)
        self.camera_entity = Entity()
        self.env_entity = Entity()
        self.player_entity = Entity()
        self.scout_entity = Entity()
        self.enemy_entities = List[Entity]()
        self.ground_y = Float32(0.0)
        self.gate_portal = AcousticPortal(
            Vec3(0.0, 2.0, -4.0),
            Vec3(0.0, 0.0, 1.0),
            Float32(1.8),
            Float32(2.0),
            Float32(0.35),
        )
        self.acoustic_mats = AcousticMaterialTable()
        self.portal_bvh = Bvh8MeshCollider()
        self.last_portal_diffraction = PortalDiffractionResult()
        self.weather = BiomeWeatherState()


def _quat_look_at(eye: Vec3, target: Vec3) -> Quat:
    """Computes a camera orientation quaternion looking from `eye` toward `target` (`-Z` forward)."""
    var fwd = (target - eye).normalized()
    var up_ref = Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
    var right = fwd.cross(up_ref)
    if right.length_squared() < Float32(1.0e-6):
        right = Vec3(Float32(1.0), Float32(0.0), Float32(0.0))
    else:
        right = right.normalized()
    var up = right.cross(fwd).normalized()
    # Basis columns: X = right, Y = up, Z = -fwd
    var m00 = right.x; var m01 = up.x; var m02 = -fwd.x
    var m10 = right.y; var m11 = up.y; var m12 = -fwd.y
    var m20 = right.z; var m21 = up.z; var m22 = -fwd.z
    var trace = m00 + m11 + m22
    if trace > Float32(0.0):
        var s = sqrt(trace + Float32(1.0)) * Float32(2.0)
        return Quat(
            (m21 - m12) / s,
            (m02 - m20) / s,
            (m10 - m01) / s,
            Float32(0.25) * s,
        ).normalized()
    elif m00 > m11 and m00 > m22:
        var s = sqrt(Float32(1.0) + m00 - m11 - m22) * Float32(2.0)
        return Quat(
            Float32(0.25) * s,
            (m01 + m10) / s,
            (m02 + m20) / s,
            (m21 - m12) / s,
        ).normalized()
    elif m11 > m22:
        var s = sqrt(Float32(1.0) + m11 - m00 - m22) * Float32(2.0)
        return Quat(
            (m01 + m10) / s,
            Float32(0.25) * s,
            (m12 + m21) / s,
            (m02 - m20) / s,
        ).normalized()
    else:
        var s = sqrt(Float32(1.0) + m22 - m00 - m11) * Float32(2.0)
        return Quat(
            (m02 + m20) / s,
            (m12 + m21) / s,
            Float32(0.25) * s,
            (m10 - m01) / s,
        ).normalized()


def populate_cinderfall_world(mut app: EngineApp) -> CinderfallWorldState:
    """Builds the entire Cinderfall Keep 3D world and uploads meshes, physics, 500K grass,
    destructible keep wall, streaming navmesh, tearable cloth/rope, .flook lookdev, and audio."""
    var state = CinderfallWorldState()

    # 1. Evaluate deterministic WorldRecipeGraph (eroded fjord + spline bridge + WFC keep)
    state.recipe = build_cinderfall_recipe(erosion_droplets=Float32(900.0))
    state.world_out = state.recipe.evaluate()

    # Sample keep courtyard ground elevation
    var courtyard_y = state.world_out.terrain_field.sample_height(Float32(0.0), Float32(-4.0))
    state.ground_y = courtyard_y

    # 2. Register rich PBR materials on ScalableRenderer
    var rend_opt = app.resources.get_ptr_mut[ScalableRenderer]()
    var phys_opt = app.resources.get_ptr_mut[PhysicsWorld]()

    var mat_terrain = 0
    var mat_road = 0
    var mat_river = 0
    var mat_bridge = 0
    var mat_keep_stone = 0
    var mat_arch_basalt = 0
    var mat_wall_cracked = 0
    var mat_banner_crimson = 0
    var mat_rope_hemp = 0
    var mat_hero_armor = 0
    var mat_raider_iron = 0
    var mat_ember_beacon = 0

    if rend_opt:
        ref rend = rend_opt.value()[unsafe_offset=0]
        mat_terrain = rend.register_material(MaterialAsset(base_color=Vec3(0.24, 0.34, 0.19), roughness=0.88, metallic=0.0))
        mat_road = rend.register_material(MaterialAsset(base_color=Vec3(0.42, 0.38, 0.32), roughness=0.84, metallic=0.0))
        mat_river = rend.register_material(MaterialAsset(base_color=Vec3(0.07, 0.22, 0.34), roughness=0.12, metallic=0.08))
        mat_bridge = rend.register_material(MaterialAsset(base_color=Vec3(0.48, 0.44, 0.39), roughness=0.78, metallic=0.0))
        mat_keep_stone = rend.register_material(MaterialAsset(base_color=Vec3(0.52, 0.49, 0.45), roughness=0.74, metallic=0.02))
        mat_arch_basalt = rend.register_material(MaterialAsset(base_color=Vec3(0.32, 0.33, 0.36), roughness=0.80, metallic=0.04))
        mat_wall_cracked = rend.register_material(MaterialAsset(base_color=Vec3(0.58, 0.46, 0.38), roughness=0.76, metallic=0.02))
        mat_banner_crimson = rend.register_material(MaterialAsset(base_color=Vec3(0.76, 0.14, 0.12), roughness=0.78, metallic=0.0))
        mat_rope_hemp = rend.register_material(MaterialAsset(base_color=Vec3(0.56, 0.45, 0.28), roughness=0.90, metallic=0.0))
        mat_hero_armor = rend.register_material(MaterialAsset(base_color=Vec3(0.24, 0.46, 0.72), roughness=0.35, metallic=0.65))
        mat_raider_iron = rend.register_material(MaterialAsset(base_color=Vec3(0.46, 0.18, 0.16), roughness=0.45, metallic=0.55))
        var ember_mat_asset = MaterialAsset(
            base_color=Vec3(0.95, 0.52, 0.14),
            roughness=0.25,
            metallic=0.1,
        )
        ember_mat_asset.emissive = Vec3(3.6, 1.5, 0.35)
        mat_ember_beacon = rend.register_material(ember_mat_asset)
        state.banner_mat_id = mat_banner_crimson
        state.rope_mat_id = mat_rope_hemp

        # 3. Upload procedural world meshes into ECS + ScalableRenderer
        if state.world_out.terrain_mesh.vertex_count() > 0:
            var mid = rend.register_mesh(state.world_out.terrain_mesh, mat_terrain, build_lods=False)
            var e = app.world.spawn()
            _ = app.world.insert[LocalTransform](e, LocalTransform(Vec3(), Quat(), Vec3(1.0, 1.0, 1.0)))
            _ = app.world.insert[MeshRendererComponent](e, MeshRendererComponent(mid, mat_terrain, cast_shadows=False))

        if state.world_out.road_mesh.vertex_count() > 0:
            var mid = rend.register_mesh(state.world_out.road_mesh, mat_road, build_lods=False)
            var e = app.world.spawn()
            _ = app.world.insert[LocalTransform](e, LocalTransform(Vec3(0.0, 0.04, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
            _ = app.world.insert[MeshRendererComponent](e, MeshRendererComponent(mid, mat_road, cast_shadows=False))

        if state.world_out.river_mesh.vertex_count() > 0:
            var mid = rend.register_mesh(state.world_out.river_mesh, mat_river, build_lods=False)
            var e = app.world.spawn()
            _ = app.world.insert[LocalTransform](e, LocalTransform(Vec3(0.0, 0.02, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
            _ = app.world.insert[MeshRendererComponent](e, MeshRendererComponent(mid, mat_river, cast_shadows=False))

        if state.world_out.bridge_mesh.vertex_count() > 0:
            var mid = rend.register_mesh(state.world_out.bridge_mesh, mat_bridge, build_lods=False)
            var e = app.world.spawn()
            _ = app.world.insert[LocalTransform](e, LocalTransform(Vec3(), Quat(), Vec3(1.0, 1.0, 1.0)))
            _ = app.world.insert[MeshRendererComponent](e, MeshRendererComponent(mid, mat_bridge, cast_shadows=True))

        if state.world_out.settlement_mesh.vertex_count() > 0:
            var mid = rend.register_mesh(state.world_out.settlement_mesh, mat_keep_stone, build_lods=False)
            var e = app.world.spawn()
            _ = app.world.insert[LocalTransform](e, LocalTransform(Vec3(), Quat(), Vec3(1.0, 1.0, 1.0)))
            _ = app.world.insert[MeshRendererComponent](e, MeshRendererComponent(mid, mat_keep_stone, cast_shadows=True))

        # 4. SDF Cliff Arch with curvature/cavity/moss weathering flanking the gatehouse
        var arch_sdf = build_cinderfall_cliff_arch_sdf()
        var dc_cfg = SdfDcConfig.default(Vec3(-4.2, -0.2, -1.5), Vec3(4.2, 5.6, 1.5), resolution=24)
        var arch_mesh = contour_sdf(arch_sdf, dc_cfg)
        var w_cfg = WeatheringConfig.default(ground_y=Float32(0.0))
        var w_ana = analyze_mesh_weathering(arch_mesh, w_cfg)
        bake_weathering_vertex_colors(arch_mesh, w_ana, WeatheringPalette.weathered_stone())
        var arch_mid = rend.register_mesh(arch_mesh, mat_arch_basalt, build_lods=False)
        var arch_e = app.world.spawn()
        _ = app.world.insert[LocalTransform](
            arch_e, LocalTransform(Vec3(0.0, courtyard_y - Float32(0.15), -3.8), Quat(), Vec3(1.0, 1.0, 1.0))
        )
        _ = app.world.insert[MeshRendererComponent](arch_e, MeshRendererComponent(arch_mid, mat_arch_basalt, cast_shadows=True))

        # Flanking curtain walls & brazier beacons
        var flank_mesh = box(5.5, 4.0, 1.1)
        var flank_mid = rend.register_mesh(flank_mesh, mat_keep_stone, build_lods=False)
        var left_wall = app.world.spawn()
        _ = app.world.insert[LocalTransform](
            left_wall, LocalTransform(Vec3(-5.2, courtyard_y + Float32(2.0), -4.0), Quat(), Vec3(1.0, 1.0, 1.0))
        )
        _ = app.world.insert[MeshRendererComponent](left_wall, MeshRendererComponent(flank_mid, mat_keep_stone, cast_shadows=True))
        var right_wall = app.world.spawn()
        _ = app.world.insert[LocalTransform](
            right_wall, LocalTransform(Vec3(5.2, courtyard_y + Float32(2.0), -4.0), Quat(), Vec3(1.0, 1.0, 1.0))
        )
        _ = app.world.insert[MeshRendererComponent](right_wall, MeshRendererComponent(flank_mid, mat_keep_stone, cast_shadows=True))

        # Keep Ember Braziers (emissive meshes + warm clustered PointLightComponents)
        var brazier_mesh = icosahedron(0.38, detail=1)
        var brazier_mid = rend.register_mesh(brazier_mesh, mat_ember_beacon, build_lods=False)
        var brazier_positions = List[Vec3]()
        brazier_positions.append(Vec3(-2.6, courtyard_y + Float32(2.4), -2.2))
        brazier_positions.append(Vec3(2.6, courtyard_y + Float32(2.4), -2.2))
        brazier_positions.append(Vec3(0.0, courtyard_y + Float32(3.2), -9.0))
        for bi in range(len(brazier_positions)):
            var bp = brazier_positions[bi]
            var be = app.world.spawn()
            _ = app.world.insert[LocalTransform](be, LocalTransform(bp, Quat(), Vec3(1.0, 1.0, 1.0)))
            _ = app.world.insert[MeshRendererComponent](be, MeshRendererComponent(brazier_mid, mat_ember_beacon, cast_shadows=False))
            _ = app.world.insert[PointLightComponent](
                be, PointLightComponent(radiance=Vec3(18.0, 9.5, 3.2), radius=Float32(16.0), enabled=True)
            )

        # 5. Breachable Keep Gate Wall (`DestructibleComponent` + Voronoi shards on blast)
        state.breach_wall_half_extents = Vec3(2.4, 1.8, 0.55)
        state.breach_wall_center = Vec3(0.0, courtyard_y + state.breach_wall_half_extents.y, -4.0)
        var wall_mesh = box(
            state.breach_wall_half_extents.x * Float32(2.0),
            state.breach_wall_half_extents.y * Float32(2.0),
            state.breach_wall_half_extents.z * Float32(2.0),
        )
        var wall_mid = rend.register_mesh(wall_mesh, mat_wall_cracked, build_lods=False)
        var wall_e = app.world.spawn()
        _ = app.world.insert[LocalTransform](wall_e, LocalTransform(state.breach_wall_center, Quat(), Vec3(1.0, 1.0, 1.0)))
        _ = app.world.insert[MeshRendererComponent](wall_e, MeshRendererComponent(wall_mid, mat_wall_cracked, cast_shadows=True))
        var dcomp = DestructibleComponent(
            half_extents=state.breach_wall_half_extents,
            num_sites=10,
            density=Float32(2400.0),
            tensile_strength=Float32(85.0),
            impact_threshold=Float32(25.0),
            seed=9091,
            foley_material_id=FOLEY_MAT_STONE,
            shard_material_id=mat_wall_cracked,
        )
        dcomp.ensure_cluster(state.breach_wall_center)
        _ = app.world.insert[DestructibleComponent](wall_e, dcomp^)
        state.breach_wall_entity = wall_e

        # Waist-high stone parapet for ParkourSolver vaulting demonstration
        state.parapet_pos = Vec3(3.4, courtyard_y + Float32(0.48), 1.5)
        var para_mesh = box(2.2, 0.96, 0.72)
        var para_mid = rend.register_mesh(para_mesh, mat_keep_stone, build_lods=False)
        var para_e = app.world.spawn()
        _ = app.world.insert[LocalTransform](para_e, LocalTransform(state.parapet_pos, Quat(), Vec3(1.0, 1.0, 1.0)))
        _ = app.world.insert[MeshRendererComponent](para_e, MeshRendererComponent(para_mid, mat_keep_stone, cast_shadows=True))

        # 6. Tearable XPBD Battle Banner + Grapple Rope uploaded live to ScalableRenderer
        state.banner_cloth = TearableCloth.create_banner(
            origin=Vec3(-2.35, courtyard_y + Float32(4.25), -2.75),
            width=Float32(1.25),
            height=Float32(2.35),
            cols=7,
            rows=10,
            particle_mass=Float32(0.12),
            compliance=Float32(0.0005),
            max_stretch_ratio=Float32(1.42),
            pin_top_row=True,
        )
        state.banner_cloth.floor_y = courtyard_y + Float32(0.05)
        for _ in range(24):
            _ = state.banner_cloth.step(Float32(1.0 / 60.0), 4, 3, Vec3(2.8, 0.2, 3.4))
        var banner_nm = state.banner_cloth.to_native_mesh()
        var banner_mid = rend.register_mesh(banner_nm, mat_banner_crimson, build_lods=False)
        state.banner_entity = app.world.spawn()
        _ = app.world.insert[LocalTransform](state.banner_entity, LocalTransform(Vec3(), Quat(), Vec3(1.0, 1.0, 1.0)))
        _ = app.world.insert[MeshRendererComponent](
            state.banner_entity, MeshRendererComponent(banner_mid, mat_banner_crimson, cast_shadows=True)
        )

        state.grapple_rope = TearableGrappleRope.create_between(
            start=Vec3(2.15, courtyard_y + Float32(4.10), -2.90),
            end=Vec3(4.35, courtyard_y + Float32(2.65), 1.35),
            segments=12,
            radius=Float32(0.048),
            max_stretch_ratio=Float32(1.48),
            pin_start=True,
            pin_end=True,
        )
        state.grapple_rope.floor_y = courtyard_y + Float32(0.05)
        for _ in range(18):
            _ = state.grapple_rope.step(Float32(1.0 / 60.0), 4, 3, Vec3(1.2, 0.0, 1.6))
        var rope_nm = state.grapple_rope.to_native_mesh(sides=6)
        var rope_mid = rend.register_mesh(rope_nm, mat_rope_hemp, build_lods=False)
        state.rope_entity = app.world.spawn()
        _ = app.world.insert[LocalTransform](state.rope_entity, LocalTransform(Vec3(), Quat(), Vec3(1.0, 1.0, 1.0)))
        _ = app.world.insert[MeshRendererComponent](
            state.rope_entity, MeshRendererComponent(rope_mid, mat_rope_hemp, cast_shadows=True)
        )

        # 7. Hero, Keep Scout NPC, and Keep Raider Enemies (stylized low-poly articulated forms)
        var actor_mesh = cylinder(0.36, 0.42, 1.75, segs=16)
        var hero_mid = rend.register_mesh(actor_mesh, mat_hero_armor, build_lods=False)
        var raider_mid = rend.register_mesh(actor_mesh, mat_raider_iron, build_lods=False)
        var scout_mid = rend.register_mesh(actor_mesh, mat_bridge, build_lods=False)

        state.player_entity = app.world.spawn()
        _ = app.world.insert[LocalTransform](
            state.player_entity,
            LocalTransform(Vec3(0.0, courtyard_y + Float32(0.90), 2.5), Quat(), Vec3(1.0, 1.0, 1.0)),
        )
        _ = app.world.insert[MeshRendererComponent](
            state.player_entity, MeshRendererComponent(hero_mid, mat_hero_armor, cast_shadows=True)
        )

        state.scout_entity = app.world.spawn()
        _ = app.world.insert[LocalTransform](
            state.scout_entity,
            LocalTransform(Vec3(-2.4, courtyard_y + Float32(0.90), 4.2), Quat(), Vec3(1.0, 1.0, 1.0)),
        )
        _ = app.world.insert[MeshRendererComponent](
            state.scout_entity, MeshRendererComponent(scout_mid, mat_bridge, cast_shadows=True)
        )

        var enemy_spawns = List[Vec3]()
        enemy_spawns.append(Vec3(-0.6, courtyard_y + Float32(0.90), -8.5))
        enemy_spawns.append(Vec3(1.4, courtyard_y + Float32(0.90), -9.6))
        for ei in range(len(enemy_spawns)):
            var ee = app.world.spawn()
            _ = app.world.insert[LocalTransform](ee, LocalTransform(enemy_spawns[ei], Quat(), Vec3(1.0, 1.0, 1.0)))
            _ = app.world.insert[MeshRendererComponent](ee, MeshRendererComponent(raider_mid, mat_raider_iron, cast_shadows=True))
            state.enemy_entities.append(ee)

        # 8. 500K-Budget GPU Indirect Grass Meadow conforming to eroded TerrainField & road/river exclusion_mask
        var fcfg = FoliageFieldConfig.default_meadow(max_blades=500000)
        fcfg.field_radius_m = Float32(22.0)
        fcfg.cell_size_m = Float32(2.0)
        fcfg.blades_per_cell = 96
        fcfg.lod0_dist_m = Float32(14.0)
        fcfg.lod1_dist_m = Float32(22.0)
        fcfg.fade_end_m = Float32(24.0)
        state.foliage_sys = FoliageFieldSystem(fcfg)
        _ = state.foliage_sys.push_trample_stamp(
            TrampleStamp.make(Vec3(0.0, courtyard_y, 2.5), radius=Float32(1.4), strength=Float32(1.0))
        )
        var cam_eye = Vec3(5.6, courtyard_y + Float32(4.8), 11.4)
        var cam_target = Vec3(0.0, courtyard_y + Float32(2.0), -4.2)
        var cam_fwd = (cam_target - cam_eye).normalized()
        var disp = state.foliage_sys.generate_and_cull_on_terrain_field(
            state.world_out.terrain_field,
            cam_eye,
            cam_fwd,
            frustum_cos_limit=Float32(-0.35),
            exclusion_threshold=Float32(0.15),
        )
        state.grass_blades_uploaded = rend.upload_foliage_dispatch(disp, state.foliage_sys)
        # Count excluded terrain cells along carved fjord/road
        var ex_cnt = 0
        for mi in range(len(state.world_out.terrain_field.exclusion_mask)):
            if state.world_out.terrain_field.exclusion_mask[mi] > Float32(0.15):
                ex_cnt += 1
        state.grass_excluded_count = ex_cnt

        # 9. Apply .flook Stylized Lookdev 2.0 Profile (round-tripped via JSON to verify <4KB portability)
        var raw_lookdev = build_cinderfall_lookdev(preset_idx=0, ink_strength=Float32(0.28))
        var flook_json = raw_lookdev.to_flook_json()
        state.flook_json_bytes = flook_json.byte_length()
        try:
            state.lookdev = FlookLookdevProfile.from_flook_json(flook_json)
        except:
            state.lookdev = raw_lookdev^
        rend.set_stylized_lookdev(state.lookdev.config)
        if rend.uses_vulkan():
            rend.gpu_slot[0].set_flook_profile(state.lookdev)

        # 10. Camera & Golden-Hour Nordic Environment
        state.camera_entity = app.world.spawn()
        var cam_rot = _quat_look_at(cam_eye, cam_target)
        _ = app.world.insert[LocalTransform](state.camera_entity, LocalTransform(cam_eye, cam_rot, Vec3(1.0, 1.0, 1.0)))
        _ = app.world.insert[CameraComponent](
            state.camera_entity,
            CameraComponent(fov_y_deg=Float32(52.0), near_z=Float32(0.12), far_z=Float32(320.0), exposure=Float32(1.15), active=True),
        )

        state.env_entity = app.world.spawn()
        _ = app.world.insert[EnvironmentComponent](
            state.env_entity,
            EnvironmentComponent(
                sun_dir=Vec3(0.48, 0.56, 0.67).normalized(),
                sun_radiance=Vec3(4.2, 3.2, 2.3),
                exposure=Float32(1.15),
                ibl_intensity=Float32(1.10),
                turbidity=Float32(2.8),
                enabled=True,
            ),
        )

    # 11. PhysicsWorld static ground slab, flanking keep walls, breachable wall collider & parkour parapet
    if phys_opt:
        ref phys = phys_opt.value()[unsafe_offset=0]
        # Walkable courtyard + approach ground deck aligned at courtyard_y
        _ = phys.add_box(Vec3(0.0, courtyard_y - Float32(0.5), -2.0), Vec3(24.0, 0.5, 24.0), Float32(0.0))
        # Flanking keep curtain walls (remain intact after center gate wall breaches!)
        _ = phys.add_box(Vec3(-5.2, courtyard_y + Float32(2.0), -4.0), Vec3(2.75, 2.0, 0.55), Float32(0.0))
        _ = phys.add_box(Vec3(5.2, courtyard_y + Float32(2.0), -4.0), Vec3(2.75, 2.0, 0.55), Float32(0.0))
        # Breachable center gate wall static collider (removed upon Voronoi fracture!)
        state.breach_wall_body_id = phys.add_box(
            state.breach_wall_center, state.breach_wall_half_extents, Float32(0.0)
        )
        # Waist-high stone parapet for ParkourSolver vault probe
        _ = phys.add_box(state.parapet_pos, Vec3(1.1, 0.48, 0.36), Float32(0.0))

        # Bind RigidBodyComponent + ColliderComponent to breach wall entity for PhysicsPlugin destruction
        if app.world.is_alive(state.breach_wall_entity):
            var wall_rb = RigidBodyComponent(motion_mode=BODY_MOTION_STATIC, mass=Float32(0.0))
            wall_rb.body_id = state.breach_wall_body_id
            _ = app.world.insert[RigidBodyComponent](state.breach_wall_entity, wall_rb^)
            _ = app.world.insert[ColliderComponent](
                state.breach_wall_entity,
                ColliderComponent.box(state.breach_wall_half_extents),
            )

    # 12. Initialize StreamingNavTileCache covering the fjord bridge, approach, and keep courtyard
    var nav_cfg = StreamingNavConfig()
    nav_cfg.tile_world_size = Float32(8.0)
    nav_cfg.stream_radius_m = Float32(20.0)
    nav_cfg.max_tiles_per_frame = 2
    nav_cfg.auto_parkour_links = True
    var cache = StreamingNavTileCache(nav_cfg)
    var anchors = List[Vec3]()
    anchors.append(Vec3(0.0, courtyard_y, -4.0))
    anchors.append(Vec3(0.0, courtyard_y, 6.0))
    _ = cache.update_anchors(anchors)
    _ = cache.notify_spline_bridge(
        Vec3(0.0, courtyard_y, 12.0),
        Vec3(0.0, courtyard_y, 2.5),
        half_width=Float32(2.0),
        arch_height=Float32(0.45),
        segments=5,
    )
    var nav_opt = app.resources.get_ptr_mut[NavPluginStateResource]()
    if phys_opt and nav_opt:
        _ = cache.rebuild_all_dirty(phys_opt.value()[unsafe_offset=0], nav_opt.value()[unsafe_offset=0].navmesh, app.pool)
    app.insert_resource[StreamingNavTileCache](cache^)

    # 13. Zero-WAV Spatial Audio: FOA Coastal Fjord Biome Weather + Gatehouse AcousticPortal
    state.weather = BiomeWeatherState()
    state.weather.wind_speed_mps = Float32(9.2)
    state.weather.wind_dir = Vec3(0.75, 0.0, 0.66).normalized()
    state.weather.gustiness = Float32(0.55)
    state.weather.rain_intensity = Float32(0.32)
    state.weather.foliage_density = Float32(0.68)
    state.weather.wetness = Float32(0.45)
    state.weather.surface_material_id = FOLEY_MAT_STONE

    var audio_opt = app.resources.get_ptr[AudioServer]()
    if audio_opt:
        _ = audio_opt.value()[unsafe_offset=0].set_biome_weather(state.weather, enabled=True, gain=Float32(0.8))

    state.gate_portal = AcousticPortal(
        Vec3(0.0, courtyard_y + Float32(1.8), -4.0),
        Vec3(0.0, 0.0, 1.0),
        Float32(2.2),
        Float32(1.8),
        Float32(0.25),
    )
    var portals = List[AcousticPortal]()
    portals.append(state.gate_portal)
    state.last_portal_diffraction = evaluate_portal_diffraction(
        state.portal_bvh,
        state.acoustic_mats,
        portals,
        Vec3(0.0, courtyard_y + Float32(1.6), 4.0),
        Vec3(0.0, courtyard_y + Float32(1.6), -9.0),
    )

    return state^
