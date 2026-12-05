"""Showpiece 09: Living Worlds — SDF CSG + Weathering + Biome Scatter + GPU Grass + Audio-Reactive SurfaceShader + XPBD Cloth & Rope."""
from std.collections import List
from std.math import cos, max, min, sin
from flint.assets.model import NativeMesh
from flint.audio.server import AudioReactiveTelemetry
from flint.core.math import Vec3
from flint.physics.plugin import ClothMeshComponent, RopeChainComponent
from flint.physics.xpbd import ChainCollider
from flint.procedural.biome_scatter import BiomeExclusionZone, BiomeLayerRule, BiomeScatterGraph
from flint.procedural.foliage import build_botanical_pine, build_flowering_bush
from flint.procedural.noise import fbm2d
from flint.procedural.sdf import SdfDcConfig, SdfGraph, contour_sdf
from flint.procedural.shapes import cylinder, heightfield, icosahedron, merge
from flint.procedural.textures import mat_clay, mat_pbr, mat_subsurface
from flint.procedural.weathering import (
    WeatheringConfig,
    WeatheringPalette,
    analyze_mesh_weathering,
    bake_weathering_vertex_colors,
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


def _terrain_height(x: Float32, z: Float32) -> Float32:
    """Gentle rolling meadow surrounding a flat central ruin sanctuary."""
    var r2 = x * x + z * z
    var flat_mask = min(Float32(1.0), max(Float32(0.0), (r2 - Float32(10.0)) / Float32(28.0)))
    var hills = (
        sin(x * Float32(0.14)) * cos(z * Float32(0.13)) * Float32(1.35)
        + fbm2d(x * Float32(0.08), z * Float32(0.08), octaves=3) * Float32(1.1)
    )
    return hills * flat_mask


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


def _step_living_frame(mut stage: Stage3D, dt: Float32):
    var t = stage.time_sec

    # Synthesize rhythmic audio telemetry (kick/beat/rms/rt60) driving the rune shader `u_audio[4]`
    var beat_phase = (t * Float32(2.0)) - Float32(Int(t * Float32(2.0)))
    var kick_env = max(Float32(0.0), Float32(1.0) - beat_phase * Float32(4.5))
    var telem = AudioReactiveTelemetry()
    telem.bpm_phase = beat_phase
    telem.cycle_phase = (t * Float32(0.5)) - Float32(Int(t * Float32(0.5)))
    telem.beat_pulse = kick_env * kick_env
    telem.bar_index = Int(t * Float32(0.5))
    telem.kick_env = kick_env
    telem.snare_env = max(Float32(0.0), sin(t * Float32(3.14159)) * Float32(0.45))
    telem.rms_level = Float32(0.32) + kick_env * Float32(0.35)
    telem.sub_band = kick_env * Float32(0.8)
    telem.mid_band = Float32(0.35) + Float32(0.15) * sin(t * Float32(1.7))
    telem.high_band = Float32(0.22)
    telem.active_rt60_sec = Float32(1.45)
    stage.set_audio_telemetry(telem)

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

    # 1. Rolling terrain heightfield
    var terrain_mesh = heightfield(40.0, 40.0, 48, 48, _terrain_height)
    var terrain_mat = mat_pbr(Vec3(0.24, 0.34, 0.16), roughness=0.86, metallic=0.0)
    _ = stage.add(terrain_mesh, terrain_mat, name="meadow_terrain")

    # 2. SDF CSG Carved Ancient Ruin Arch + Curvature/Cavity/Moss Weathering
    var arch_sdf = _build_ruin_arch_sdf()
    var dc_cfg = SdfDcConfig.default(Vec3(-3.6, -0.2, -1.3), Vec3(3.6, 4.6, 1.3), resolution=28)
    var arch_mesh = contour_sdf(arch_sdf, dc_cfg)
    var w_cfg = WeatheringConfig.default(ground_y=Float32(0.0))
    var w_analysis = analyze_mesh_weathering(arch_mesh, w_cfg)
    bake_weathering_vertex_colors(arch_mesh, w_analysis, WeatheringPalette.weathered_stone())
    w_analysis.apply_damp_ao(arch_mesh, damp_darken=Float32(0.28))
    var arch_splats = w_analysis.to_splat_weights_u24()
    var stone_mat = mat_clay(Vec3(0.54, 0.50, 0.44), roughness=0.78)
    _ = stage.add_splat_mesh(arch_mesh, arch_splats, stone_mat, pos=Vec3(0.0, 0.0, 0.0), name="ruin_arch_sdf")

    # 3. Audio-Reactive Monolithic Rune Crystal using ShaderParamBlock + u_audio[4]
    var rune_shader = SurfaceShader("living_rune_crystal", _rune_crystal_eval)
    var rune_mat = StageMaterial.surface_shader(rune_shader)
    var plinth_mat = mat_clay(Vec3(0.28, 0.27, 0.25), roughness=0.68)
    _ = stage.add(cylinder(0.68, 0.82, 0.50, segs=24), plinth_mat, pos=Vec3(0.0, 0.25, 0.0), name="rune_plinth")
    _ = stage.add(
        icosahedron(0.62, detail=2),
        rune_mat,
        pos=Vec3(0.0, 1.55, 0.0),
        scale=Vec3(0.72, 1.55, 0.72),
        name="rune_crystal",
    )

    # 4. BiomeScatterGraph Multi-Tier Woodland (Trees + Boulders + Understory Shrubs)
    var biome = BiomeScatterGraph(seed=4209)
    biome.add_exclusion(BiomeExclusionZone.disc_xz(Vec3(0.0, 0.0, 0.0), radius=Float32(4.8)))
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
    _ = stage.scatter_biome(biome, terrain_mesh, layer_meshes, layer_mats)

    # 5. Live GPU-Driven Indirect Foliage Meadow on Terrain Elevation + Trample Stamp
    var fcfg = FoliageFieldConfig.default_meadow(max_blades=24000)
    fcfg.field_radius_m = Float32(16.0)
    fcfg.cell_size_m = Float32(2.0)
    fcfg.blades_per_cell = 64
    fcfg.lod0_dist_m = Float32(10.0)
    fcfg.lod1_dist_m = Float32(15.0)
    fcfg.fade_end_m = Float32(16.0)
    var fsys = FoliageFieldSystem(fcfg)
    _ = fsys.push_trample_stamp(TrampleStamp.make(Vec3(0.0, 0.0, 2.2), radius=Float32(1.35), strength=Float32(1.0)))
    var cam_eye = Vec3(2.8, 3.1, 8.8)
    var cam_fwd = (Vec3(0.0, 1.85, 0.0) - cam_eye).normalized()
    var fdisp = fsys.generate_and_cull_with_height(_terrain_height, cam_eye, cam_fwd, frustum_cos_limit=Float32(-0.25))
    _ = stage.set_foliage_field(fdisp, fsys)

    # 6. Simulated & Rendered XPBD Cloth Banner & Catenary Rope on the Ruin Arch
    var banner = ClothMeshComponent.banner(
        origin=Vec3(-1.35, 3.25, 0.78),
        width=Float32(0.85),
        height=Float32(1.85),
        cols=8,
        rows=10,
        wind=Vec3(1.8, 0.1, 2.6),
    )
    var rope = RopeChainComponent.between(
        start=Vec3(-1.55, 3.18, -0.45),
        end=Vec3(1.55, 3.18, -0.45),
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
        center=Vec3(0.0, 0.05, 1.35),
        half_extents=Vec3(1.2, 0.35, 1.2),
        albedo_slot=UInt16(0),
        normal_slot=UInt16(0),
        normal_strength=Float32(0.65),
    )
    rune_decal.blend_flags |= DECAL_BLEND_EMISSIVE
    rune_decal.emissive_strength = Float32(1.4)
    rune_decal.tint_rgb = Vec3(0.18, 0.72, 1.15)
    stage.add_normal_decal(rune_decal)

    # Lighting, F6 TweakPanel & Camera
    stage.sun(azimuth_deg=42.0, elevation_deg=26.0)
    _ = stage.point_light(Vec3(0.0, 1.8, 0.4), Vec3(0.35, 0.78, 1.0), intensity=14.0, radius=10.0)
    _ = stage.tweak_number("crystal.pulse_gain", Float32(1.6), Float32(0.2), Float32(4.0))
    _ = stage.tweak_number("crystal.hue_shift", Float32(0.18), Float32(0.0), Float32(1.0))
    _ = stage.tweak_toggle("lookdev.crease_ink", False)
    stage.on_frame(_step_living_frame)
    stage.set_camera(cam_eye, Vec3(0.0, 1.85, 0.0), fov_deg=50.0)
    stage.run()
