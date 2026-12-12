"""Showpiece 09: Living Worlds — Real WorldRecipeGraph (Eroded Terrain + Spline Road/River/Bridge
+ Terrain-Aligned WFC Settlement + Weathered SDF Arch + Road/River-Excluded GPU Grass + Live FOA/Cycles AudioServer)."""
from std.collections import List
from std.math import max
from flint.assets.model import NativeMesh
from flint.audio.biome_soundscape import BiomeWeatherState
from flint.audio.foley import FOLEY_MAT_STONE
from flint.core.math import Vec3
from flint.physics.plugin import ClothMeshComponent, RopeChainComponent
from flint.physics.xpbd import ChainCollider
from flint.procedural.biome_scatter import BiomeExclusionZone, BiomeLayerRule, BiomeScatterGraph
from flint.procedural.foliage import build_botanical_pine, build_flowering_bush
from flint.procedural.sdf import SdfDcConfig, SdfGraph, contour_sdf
from flint.procedural.shapes import cylinder, icosahedron, merge
from flint.procedural.terrain_graph import TerrainSpline
from flint.procedural.textures import mat_clay, mat_pbr, mat_subsurface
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
)
from flint.render.aaa_foliage_field import (
    DECAL_BLEND_EMISSIVE,
    DecalNormalBlendDesc,
    FoliageFieldConfig,
    FoliageFieldSystem,
    TrampleStamp,
)
from flint.render.shader_dsl import (
    ShaderDsl,
    ShaderParamBlock,
    cosine_palette,
    fbm,
    fresnel,
    smoothstep,
    voronoi,
)
from flint.render.sketch_effects import (
    STYLIZED_FX_CREASE_INK,
    StylizedLookdevConfig,
)
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.sketch import Stage3D, StageMaterial


def _build_ruin_arch_sdf() -> SdfGraph:
    """Builds a sculpted ancient stone sanctuary arch via SDF CSG (smooth union + boolean archway)."""
    var g = SdfGraph()
    var left_pillar = g.round_box(Vec3(0.58, 1.90, 0.62), radius=Float32(0.08), center=Vec3(-2.1, 1.85, 0.0))
    var right_pillar = g.round_box(Vec3(0.58, 1.90, 0.62), radius=Float32(0.08), center=Vec3(2.1, 1.85, 0.0))
    var lintel = g.round_box(Vec3(2.90, 0.52, 0.72), radius=Float32(0.10), center=Vec3(0.0, 3.65, 0.0))
    var cap = g.round_box(Vec3(3.10, 0.16, 0.82), radius=Float32(0.06), center=Vec3(0.0, 4.18, 0.0))
    var base_l = g.round_box(Vec3(0.80, 0.28, 0.82), radius=Float32(0.06), center=Vec3(-2.1, 0.25, 0.0))
    var base_r = g.round_box(Vec3(0.80, 0.28, 0.82), radius=Float32(0.06), center=Vec3(2.1, 0.25, 0.0))

    var u0 = g.smooth_union(left_pillar, right_pillar, Float32(0.12))
    var u1 = g.smooth_union(u0, lintel, Float32(0.24))
    var u2 = g.smooth_union(u1, cap, Float32(0.10))
    var u3 = g.smooth_union(u2, base_l, Float32(0.14))
    var u4 = g.smooth_union(u3, base_r, Float32(0.14))

    # Carve central oculus niche into the lintel & doorway passage
    var cut_niche = g.sphere(Float32(0.42), Vec3(0.0, 3.72, 0.62))
    var cut_door = g.round_box(Vec3(1.38, 1.65, 1.40), radius=Float32(0.48), center=Vec3(0.0, 1.50, 0.0))
    var c0 = g.smooth_subtract(u4, cut_door, Float32(0.10))
    var c1 = g.smooth_subtract(c0, cut_niche, Float32(0.08))
    g.set_root(c1)
    return g^


def _rune_crystal_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    """Audio-reactive & ShaderParamBlock-driven monolithic rune crystal SurfaceShader."""
    var pulse_gain = dsl.param_float("pulse_gain", Float32(1.6), Float32(0.2), Float32(4.0))
    var hue_shift = dsl.param_float("hue_shift", Float32(0.18), Float32(0.0), Float32(1.0))

    var kick = dsl.audio_kick()
    var beat = dsl.audio_beat_pulse()
    var rms = dsl.audio_rms()

    var cell = voronoi(
        dsl, inp.local_pos * Float32(2.8) + dsl.vec3(dsl.f32(0.0), inp.time * Float32(0.35), dsl.f32(0.0))
    )
    var f = fbm(dsl, inp.world_pos * Float32(2.0), octaves=3)
    var rim = fresnel(dsl, inp.normal, inp.view_dir, Float32(2.8))

    var energy = smoothstep(
        dsl, Float32(0.08), Float32(0.75), cell * Float32(0.65) + rim * Float32(0.55) + f * Float32(0.20)
    )
    var col = cosine_palette(
        dsl,
        energy + hue_shift + kick * Float32(0.25),
        dsl.vec3_const(0.28, 0.44, 0.56),
        dsl.vec3_const(0.42, 0.38, 0.44),
        dsl.vec3_const(1.0, 1.0, 1.0),
        dsl.vec3_const(0.02, 0.22, 0.48),
    )
    var glow_scale = (Float32(0.85) + kick * Float32(1.8) + beat * Float32(0.9) + rms * Float32(0.6)) * pulse_gain
    return SurfaceShaderOutputs(
        base_color=col,
        roughness=dsl.f32(0.14),
        metallic=dsl.f32(0.25),
        emissive=col * (rim * glow_scale + energy * Float32(0.45)),
        clearcoat=dsl.f32(0.95),
    )


def _build_living_world_recipe() -> WorldRecipeGraph:
    """Builds a real deterministic `WorldRecipeGraph` (eroded terrain + spline road/river/bridge + WFC settlement)."""
    var recipe = WorldRecipeGraph()

    var n_terrain = recipe.add_node("terrain", RECIPE_OP_TERRAIN, seed=202609)
    _ = recipe.set_param(n_terrain, "grid_size", Float32(36.0), Float32(16.0), Float32(64.0), Float32(4.0))
    _ = recipe.set_param(n_terrain, "cell_size", Float32(1.5), Float32(0.5), Float32(4.0), Float32(0.25))
    _ = recipe.set_param(n_terrain, "height_scale", Float32(5.2), Float32(1.0), Float32(20.0), Float32(0.5))
    _ = recipe.set_param(n_terrain, "frequency", Float32(0.032), Float32(0.01), Float32(0.1), Float32(0.005))
    _ = recipe.set_param(n_terrain, "erosion_droplets", Float32(800.0), Float32(0.0), Float32(4000.0), Float32(100.0))
    _ = recipe.set_param(n_terrain, "thermal_iters", Float32(6.0), Float32(0.0), Float32(20.0), Float32(1.0))
    _ = recipe.set_param(n_terrain, "origin_x", Float32(-26.25), Float32(-100.0), Float32(100.0), Float32(1.0))
    _ = recipe.set_param(n_terrain, "origin_z", Float32(-26.25), Float32(-100.0), Float32(100.0), Float32(1.0))

    # Carve a winding mountain river and a crossing road with an auto-arched masonry bridge
    var river_pts = List[Vec3]()
    river_pts.append(Vec3(-22.0, 0.0, -14.0))
    river_pts.append(Vec3(-9.0, 0.0, -7.5))
    river_pts.append(Vec3(3.0, 0.0, -9.0))
    river_pts.append(Vec3(18.0, 0.0, -14.5))
    _ = recipe.splines.add_spline(TerrainSpline.river(0, river_pts^, half_width=Float32(2.2), shoulder_width=Float32(1.8), carve_depth=Float32(1.35)))

    var road_pts = List[Vec3]()
    road_pts.append(Vec3(-5.0, 0.0, 14.0))
    road_pts.append(Vec3(-1.5, 0.0, 4.0))
    road_pts.append(Vec3(-2.5, 0.0, -8.5))
    road_pts.append(Vec3(-4.0, 0.0, -20.0))
    _ = recipe.splines.add_spline(TerrainSpline.road(1, road_pts^, half_width=Float32(1.65), shoulder_width=Float32(1.35), bridge_clearance=Float32(1.25)))

    var carve_in = List[Int]()
    carve_in.append(n_terrain)
    var n_carve = recipe.add_node("splines", RECIPE_OP_SPLINE_CARVE, seed=202610, inputs=carve_in)

    # Terrain-conforming WFC hillside settlement overlooking the sanctuary valley
    var wfc_in = List[Int]()
    wfc_in.append(n_carve)
    var n_wfc = recipe.add_node("settlement", RECIPE_OP_WFC_SETTLEMENT, seed=202611, inputs=wfc_in)
    _ = recipe.set_param(n_wfc, "grid_x", Float32(3.0), Float32(2.0), Float32(6.0), Float32(1.0))
    _ = recipe.set_param(n_wfc, "grid_y", Float32(2.0), Float32(1.0), Float32(3.0), Float32(1.0))
    _ = recipe.set_param(n_wfc, "grid_z", Float32(3.0), Float32(2.0), Float32(6.0), Float32(1.0))
    _ = recipe.set_param(n_wfc, "cell_size", Float32(4.2), Float32(3.0), Float32(8.0), Float32(0.5))
    _ = recipe.set_param(n_wfc, "story_height", Float32(3.0), Float32(2.4), Float32(4.5), Float32(0.2))
    _ = recipe.set_param(n_wfc, "origin_x", Float32(6.5), Float32(-30.0), Float32(30.0), Float32(0.5))
    _ = recipe.set_param(n_wfc, "origin_z", Float32(-22.0), Float32(-30.0), Float32(30.0), Float32(0.5))
    _ = recipe.set_param(n_wfc, "max_slope", Float32(0.95), Float32(0.3), Float32(1.5), Float32(0.05))

    return recipe^


def _step_living_frame(mut stage: Stage3D, dt: Float32):
    # Live `AudioServer` FOA/Cycles/UPOLA telemetry is automatically pumped by `Stage3D` into `u_audio[4]`!
    # Update biome wind/rain parameters live from F6 TweakPanel
    var wind_spd = stage.tweak_get("weather.wind_mps")
    var rain_amt = stage.tweak_get("weather.rain")
    var weather = BiomeWeatherState()
    weather.wind_speed_mps = wind_spd
    weather.wind_dir = Vec3(0.85, 0.0, 0.52).normalized()
    weather.gustiness = Float32(0.45)
    weather.rain_intensity = rain_amt
    weather.foliage_density = Float32(0.75)
    weather.wetness = max(Float32(0.2), rain_amt * Float32(0.85))
    weather.surface_material_id = FOLEY_MAT_STONE
    _ = stage.set_biome_weather(weather, enabled=True, gain=Float32(0.75))

    # Stream live ShaderParamBlock from F6 TweakPanel sliders
    var gain = stage.tweak_get("crystal.pulse_gain")
    var hue = stage.tweak_get("crystal.hue_shift")
    var pb = ShaderParamBlock()
    _ = pb.param_float("pulse_gain", gain, Float32(0.2), Float32(4.0))
    _ = pb.param_float("hue_shift", hue, Float32(0.0), Float32(1.0))
    _ = stage.set_surface_shader_params_by_id(0, pb)

    # Toggle opt-in stylized crease ink pass if user enables it in F6 TweakPanel
    var ink_on = stage.tweak_on("lookdev.crease_ink")
    var lcfg = StylizedLookdevConfig()
    if ink_on:
        lcfg.flags = STYLIZED_FX_CREASE_INK
        lcfg.ink_thickness_px = Float32(2.0)
        lcfg.ink_depth_thresh = Float32(0.04)
    stage.set_stylized_lookdev(lcfg)
    _ = dt


def main():
    var stage = Stage3D("Flint Sketch 09 - Living Worlds", mood="golden_hour")

    # 1. Real WorldRecipeGraph: Hydraulically/Thermally Eroded Terrain + Spline Road/River/Bridge + WFC Settlement
    var recipe = _build_living_world_recipe()
    var terrain_mat = mat_pbr(Vec3(0.32, 0.42, 0.22), roughness=0.88, metallic=0.0)
    var road_mat = mat_clay(Vec3(0.44, 0.39, 0.32), roughness=0.84)
    var river_mat = mat_pbr(Vec3(0.10, 0.26, 0.34), roughness=0.14, metallic=0.05)
    var bridge_mat = mat_clay(Vec3(0.50, 0.46, 0.40), roughness=0.78)
    var settle_mat = mat_clay(Vec3(0.62, 0.56, 0.48), roughness=0.76)
    var stone_mat = mat_clay(Vec3(0.54, 0.50, 0.44), roughness=0.78)
    var world_out = stage.add_world_recipe(
        recipe,
        terrain_mat,
        road_mat,
        river_mat,
        bridge_mat,
        settle_mat,
        stone_mat,
    )
    var sanctuary_y = world_out.terrain_field.sample_height(Float32(0.0), Float32(0.0))

    # 2. SDF CSG Carved Ancient Ruin Arch grounded on eroded terrain + Curvature/Cavity/Moss Weathering
    var arch_sdf = _build_ruin_arch_sdf()
    var dc_cfg = SdfDcConfig.default(Vec3(-3.6, -0.2, -1.3), Vec3(3.6, 4.6, 1.3), resolution=28)
    var arch_mesh = contour_sdf(arch_sdf, dc_cfg)
    var w_cfg = WeatheringConfig.default(ground_y=Float32(0.0))
    var w_analysis = analyze_mesh_weathering(arch_mesh, w_cfg)
    bake_weathering_vertex_colors(arch_mesh, w_analysis, WeatheringPalette.weathered_stone())
    w_analysis.apply_damp_ao(arch_mesh, damp_darken=Float32(0.28))
    var arch_splats = w_analysis.to_splat_weights_u24()
    _ = stage.add_splat_mesh(
        arch_mesh,
        arch_splats,
        stone_mat,
        pos=Vec3(0.0, sanctuary_y - Float32(0.15), 0.0),
        name="ruin_arch_sdf",
    )

    # 3. Audio-Reactive Monolithic Rune Crystal driven by LIVE AudioServer `u_audio[4]`
    var rune_shader = SurfaceShader("living_rune_crystal", _rune_crystal_eval)
    var rune_mat = StageMaterial.surface_shader(rune_shader)
    var plinth_mat = mat_clay(Vec3(0.28, 0.27, 0.25), roughness=0.68)
    _ = stage.add(
        cylinder(0.68, 0.82, 0.50, segs=24),
        plinth_mat,
        pos=Vec3(0.0, sanctuary_y + Float32(0.15), 0.0),
        name="rune_plinth",
    )
    _ = stage.add(
        icosahedron(0.62, detail=2),
        rune_mat,
        pos=Vec3(0.0, sanctuary_y + Float32(1.45), 0.0),
        scale=Vec3(0.72, 1.55, 0.72),
        name="rune_crystal",
    )

    # 4. BiomeScatterGraph Multi-Tier Woodland respecting road, river, settlement & sanctuary exclusions
    var biome = BiomeScatterGraph(seed=4209)
    biome.add_exclusion(BiomeExclusionZone.disc_xz(Vec3(0.0, sanctuary_y, 0.0), radius=Float32(4.8)))
    for zi in range(len(world_out.exclusion_zones)):
        biome.add_exclusion(world_out.exclusion_zones[zi].copy())
    var pines = BiomeLayerRule.make("pines", species_id=0, target_count=32, exclusion_radius=Float32(3.4))
    pines.canopy_radius = Float32(2.8)
    pines.blocks_other_layers = True
    pines.scale_min = Float32(0.85)
    pines.scale_max = Float32(1.30)
    pines.max_slope_deg = Float32(28.0)
    var pine_layer = biome.add_layer(pines^)

    var boulders = BiomeLayerRule.make("boulders", species_id=1, target_count=26, exclusion_radius=Float32(2.4))
    boulders.scale_min = Float32(0.55)
    boulders.scale_max = Float32(1.25)
    boulders.max_slope_deg = Float32(35.0)
    _ = biome.add_layer(boulders^)

    var shrubs = BiomeLayerRule.make("understory_shrubs", species_id=2, target_count=64, exclusion_radius=Float32(0.95))
    shrubs.parent_layer_id = pine_layer
    shrubs.cluster_radius_min = Float32(1.35)
    shrubs.cluster_radius_max = Float32(3.2)
    shrubs.children_per_parent_min = 1
    shrubs.children_per_parent_max = 3
    shrubs.scale_min = Float32(0.70)
    shrubs.scale_max = Float32(1.15)
    _ = biome.add_layer(shrubs^)

    var pine_pair = build_botanical_pine(height=5.2, seed=7)
    var pine_parts = List[NativeMesh]()
    pine_parts.append(pine_pair[0].copy())
    pine_parts.append(pine_pair[1].copy())
    var pine_mesh = merge(pine_parts)
    var boulder_mesh = icosahedron(0.65, detail=1)
    var shrub_mesh = build_flowering_bush(radius=0.55, seed=11)
    var layer_meshes = List[NativeMesh]()
    layer_meshes.append(pine_mesh^)
    layer_meshes.append(boulder_mesh^)
    layer_meshes.append(shrub_mesh^)
    var layer_mats = List[StageMaterial]()
    layer_mats.append(mat_subsurface(Vec3(0.14, 0.30, 0.14), roughness=0.72))
    layer_mats.append(mat_clay(Vec3(0.42, 0.40, 0.37), roughness=0.84))
    layer_mats.append(mat_subsurface(Vec3(0.22, 0.42, 0.18), roughness=0.68))
    _ = stage.scatter_biome(biome, world_out.terrain_mesh, layer_meshes, layer_mats)

    # 5. Live GPU-Driven Indirect Foliage Meadow conforming to eroded TerrainField & respecting road/river exclusion_mask!
    var fcfg = FoliageFieldConfig.default_meadow(max_blades=24000)
    fcfg.field_radius_m = Float32(18.0)
    fcfg.cell_size_m = Float32(2.0)
    fcfg.blades_per_cell = 64
    fcfg.lod0_dist_m = Float32(11.0)
    fcfg.lod1_dist_m = Float32(17.0)
    fcfg.fade_end_m = Float32(18.0)
    var fsys = FoliageFieldSystem(fcfg)
    _ = fsys.push_trample_stamp(TrampleStamp.make(Vec3(0.0, sanctuary_y, 2.2), radius=Float32(1.35), strength=Float32(1.0)))
    var cam_eye = Vec3(3.4, sanctuary_y + Float32(3.6), 9.6)
    var cam_target = Vec3(0.5, sanctuary_y + Float32(1.85), -2.5)
    var cam_fwd = (cam_target - cam_eye).normalized()
    _ = stage.bind_foliage_to_terrain_field(
        world_out.terrain_field, fsys, cam_eye, cam_fwd, frustum_cos_limit=Float32(-0.25)
    )

    # 6. Simulated & Rendered XPBD Cloth Banner & Catenary Rope on the Ruin Arch
    var banner = ClothMeshComponent.banner(
        origin=Vec3(-1.35, sanctuary_y + Float32(3.10), 0.78),
        width=Float32(0.85),
        height=Float32(1.85),
        cols=8,
        rows=10,
        wind=Vec3(1.8, 0.1, 2.6),
    )
    var rope = RopeChainComponent.between(
        start=Vec3(-1.55, sanctuary_y + Float32(3.03), -0.45),
        end=Vec3(1.55, sanctuary_y + Float32(3.03), -0.45),
        segments=14,
        radius=Float32(0.045),
        pin_start=True,
        pin_end=True,
        wind=Vec3(0.4, 0.0, 0.8),
    )
    var wind_cloth = List[Vec3](length=banner.mesh.count(), fill=banner.wind)
    var wind_rope = List[Vec3](length=rope.chain.count(), fill=rope.wind)
    var no_cols = List[ChainCollider]()
    for _ in range(36):
        banner.mesh.step(Float32(1.0 / 60.0), 4, Float32(9.81), wind_cloth, no_cols, 2)
        rope.chain.step(Float32(1.0 / 60.0), 4, Float32(9.81), wind_rope, no_cols, 2)
    var banner_mat = mat_pbr(Vec3(0.68, 0.14, 0.12), roughness=0.82, metallic=0.0)
    var rope_mat = mat_clay(Vec3(0.52, 0.42, 0.28), roughness=0.90)
    _ = stage.add_xpbd_cloth(banner, banner_mat, name="sanctuary_banner")
    _ = stage.add_xpbd_rope(rope, rope_mat, name="sanctuary_rope")

    # 7. RNM/Emissive Ground Rune Decal beneath the Arch
    var rune_decal = DecalNormalBlendDesc.make_normal_decal(
        center=Vec3(0.0, sanctuary_y + Float32(0.05), 1.35),
        half_extents=Vec3(1.2, 0.35, 1.2),
        albedo_slot=UInt16(0),
        normal_slot=UInt16(0),
        normal_strength=Float32(0.65),
    )
    rune_decal.blend_flags |= DECAL_BLEND_EMISSIVE
    rune_decal.emissive_strength = Float32(1.4)
    rune_decal.tint_rgb = Vec3(0.18, 0.72, 1.15)
    stage.add_normal_decal(rune_decal)

    # 8. Live Managed AudioServer: Zero-WAV FOA Biome Weather + UPOLA Valley Convolution + Live Cycles Groove
    _ = stage.enable_audio(start_rt=True)
    var init_weather = BiomeWeatherState()
    init_weather.wind_speed_mps = Float32(7.5)
    init_weather.wind_dir = Vec3(0.85, 0.0, 0.52).normalized()
    init_weather.gustiness = Float32(0.45)
    init_weather.rain_intensity = Float32(0.25)
    init_weather.foliage_density = Float32(0.75)
    init_weather.wetness = Float32(0.35)
    _ = stage.set_biome_weather(init_weather, enabled=True, gain=Float32(0.75))
    _ = stage.set_room_convolution(rt60_sec=Float32(1.45), predelay_ms=Float32(14.0), wet_mix=Float32(0.24))
    _ = stage.play_cycles('d1 $ s "bd ~ sn ~" # gain 0.85', gain=Float32(0.8))

    # Lighting, F6 TweakPanel & Camera
    stage.sun(azimuth_deg=42.0, elevation_deg=26.0)
    _ = stage.point_light(Vec3(0.0, sanctuary_y + Float32(1.8), 0.4), Vec3(0.35, 0.78, 1.0), intensity=14.0, radius=10.0)
    _ = stage.tweak_number("crystal.pulse_gain", Float32(1.6), Float32(0.2), Float32(4.0))
    _ = stage.tweak_number("crystal.hue_shift", Float32(0.18), Float32(0.0), Float32(1.0))
    _ = stage.tweak_number("weather.wind_mps", Float32(7.5), Float32(0.0), Float32(28.0))
    _ = stage.tweak_number("weather.rain", Float32(0.25), Float32(0.0), Float32(1.0))
    _ = stage.tweak_toggle("lookdev.crease_ink", False)
    stage.on_frame(_step_living_frame)
    stage.set_camera(cam_eye, cam_target, fov_deg=50.0)
    stage.run()
