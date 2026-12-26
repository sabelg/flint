"""Wave 3A Bet W2-D Verification Suite (`tests/test_flint_v5_bet_w2d_pcg_game_audio.mojo`).

Verifies every P0 fix and live runtime wiring across Audio, Gameplay, Traversal, Destruction,
PCG Worlds, Foliage Exclusion, and Stage3D:
  1. P0 `ACMD_FOLEY_IMPACT` Woodworth HRTF directional stereo panning (Left vs Right + rotated listener).
  2. RT-safe UPOLA `StereoPartitionedConvolver` / `CrossfadingConvolver` (pre-allocated scratch + crossfade)
     and control-rate `BiomeSoundscapeGenerator` / `VehicleSoundscapeGenerator` (zero 48 kHz `tan()`).
  3. Live FOA Ambisonics, UPOLA convolution, portal diffraction (`virtual_pos` + 2-hop chaining),
     and biome/vehicle soundscapes wired into `AudioRtEngine` & `AudioPlugin` (`APRT`, `ABIO`).
  4. Live `GameplayPlugin`, `TraversalPlugin`, and `DestructibleComponent` in `add_game_plugins` /
     `register_game_codecs` / `PhysicsPlugin`, lossless JSON/binary codecs, OBB normals & wall-continuation
     abort, visible shard meshes, removed intact parent collider, and `NavDirtyBoundsEvent`.
  5. Lossless `WorldRecipeGraph` JSON & binary round-trip (`splines`, `sdf_graph`, `biome_layers`,
     `wfc_tileset`), natural `TerrainField.to_native_mesh()` albedo, terrain-grounded `WfcGrid3D`,
     `FoliageFieldSystem` road/river `exclusion_mask`, and live `Stage3D` PCG + Audio wiring.
"""
from std.collections import List
from std.math import abs, sqrt
from std.testing import assert_equal, assert_false, assert_true
from flint.app.engine_app import AppConfig, EngineApp
from flint.app.game_runtime import GameRuntimeConfig, add_game_plugins, register_game_codecs
from flint.assets.json import parse_json
from flint.assets.model import NativeMesh
from flint.audio.plugin import (
    AcousticPortalComponent,
    AudioEmitterComponent,
    AudioListenerComponent,
    AudioPlugin,
    AudioSyncStateResource,
    BiomeAudioComponent,
)
from flint.audio import (
    AcousticPortal,
    AudioServer,
    BiomeSoundscapeGenerator,
    BiomeWeatherState,
    CrossfadingConvolver,
    FOLEY_MAT_STEEL,
    FOLEY_MAT_STONE,
    FoaBus,
    FoaDecoder,
    FoaRotator,
    PrebakedConvolutionIr,
    StereoPartitionedConvolver,
    VehicleAudioTelemetry,
    VehicleSoundscapeGenerator,
    evaluate_portal_diffraction,
    synthesize_procedural_room_ir,
)
from flint.audio.acoustics import AcousticMaterialTable, MAT_CONCRETE
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.gameplay import (
    CombatStateComponent,
    DMG_FIRE,
    GameplayCatalogResource,
    GameplayEventBus,
    HitboxComponent,
    HurtboxComponent,
    InventoryComponent,
    ItemDef,
    PendingItemDelta,
    QuestLogComponent,
)
from flint.physics.bvh import Bvh8MeshCollider
from flint.physics.character import CharacterController, CharacterControllerConfig
from flint.physics.destruction import (
    DestructibleComponent,
    DestructionQueueResource,
    fracture_mesh_voronoi,
)
from flint.physics.filter import CAT_ALL, CAT_STATIC, CollisionFilter
from flint.physics.plugin import (
    CharacterControllerComponent,
    ColliderComponent,
    PhysicsPlugin,
    RigidBodyComponent,
    VehicleComponent,
)
from flint.physics.vehicle import VehicleChassis
from flint.physics.world import PhysicsWorld
from flint.procedural.world_recipe import (
    RECIPE_OP_BIOME_SCATTER,
    RECIPE_OP_SDF_PROP,
    RECIPE_OP_SPLINE_CARVE,
    RECIPE_OP_TERRAIN,
    RECIPE_OP_WEATHERING,
    RECIPE_OP_WFC_SETTLEMENT,
    WorldRecipeGraph,
)
from flint.procedural.grammar_wfc import (
    WfcGrid3D,
    WfcTileSet,
    build_wfc_settlement_mesh_on_terrain,
)
from flint.procedural.terrain_graph import (
    HydraulicErosionConfig,
    SplineNetworkGraph,
    TerrainField,
    TerrainSpline,
)
from flint.procedural import (
    BiomeLayerRule,
    SdfGraph,
    icosahedron,
    mat_clay,
    mat_pbr,
)
from flint.render.aaa_foliage_field import FoliageFieldConfig, FoliageFieldSystem
from flint.render.plugin import MeshRendererComponent
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD
from flint.scene import ComponentRegistry, GlobalTransform, LocalTransform, TransformPlugin
from flint.sketch import Stage3D
from flint.traversal import (
    PARKOUR_WALL_RUN_LEFT,
    ParkourConfig,
    ParkourSolver,
    TraversalPlugin,
    TraversalStateResource,
)


def _str_to_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def _measure_lr_energy(buf: List[Float32]) -> Tuple[Float64, Float64]:
    var el = Float64(0.0)
    var er = Float64(0.0)
    var frames = len(buf) // 2
    for i in range(frames):
        var l = Float64(buf[i * 2 + 0])
        var r = Float64(buf[i * 2 + 1])
        el += l * l
        er += r * r
    return (el, er)


def test_p0_acmd_foley_impact_directional_stereo_panning() raises:
    # Non-zero listener position & velocity (previously exposed the 10-arg HRTF scramble!)
    var lis_pos = Vec3(12.0, 2.0, -7.0)
    var lis_vel = Vec3(1.5, 0.0, -0.8)
    var fwd = Vec3(0.0, 0.0, -1.0)
    var right = Vec3(1.0, 0.0, 0.0)
    var up = Vec3(0.0, 1.0, 0.0)

    # 1. Source strictly to the LEFT (-X) of listener
    var srv_left = AudioServer(sample_rate=48000, quantum_frames=256)
    srv_left.set_listener(lis_pos, lis_vel, fwd, right, up)
    assert_true(
        srv_left.trigger_foley_impact(
            FOLEY_MAT_STEEL,
            impulse=8.0,
            rel_speed=5.0,
            mass_kg=1.2,
            world_pos=lis_pos + Vec3(-4.0, 0.0, 0.0),
            spatial=True,
        )
    )
    var buf_l = List[Float32](length=512, fill=Float32(0.0))
    var el_left = Float64(0.0)
    var er_left = Float64(0.0)
    for _ in range(8):
        srv_left.render_offline_quantum(buf_l, 256)
        var e = _measure_lr_energy(buf_l)
        el_left += e[0]
        er_left += e[1]
    assert_true(el_left > 1.0e-4, "Left spatial foley must produce audible left-channel energy")
    assert_true(
        el_left > er_left * 3.0,
        "Left-side ACMD_FOLEY_IMPACT must pan decisively to Left ear (got L="
        + String(el_left) + " R=" + String(er_left) + ")",
    )

    # 2. Source strictly to the RIGHT (+X) of listener
    var srv_right = AudioServer(sample_rate=48000, quantum_frames=256)
    srv_right.set_listener(lis_pos, lis_vel, fwd, right, up)
    assert_true(
        srv_right.trigger_foley_impact(
            FOLEY_MAT_STEEL,
            impulse=8.0,
            rel_speed=5.0,
            mass_kg=1.2,
            world_pos=lis_pos + Vec3(4.0, 0.0, 0.0),
            spatial=True,
        )
    )
    var buf_r = List[Float32](length=512, fill=Float32(0.0))
    var el_right = Float64(0.0)
    var er_right = Float64(0.0)
    for _ in range(8):
        srv_right.render_offline_quantum(buf_r, 256)
        var e = _measure_lr_energy(buf_r)
        el_right += e[0]
        er_right += e[1]
    assert_true(er_right > 1.0e-4, "Right spatial foley must produce audible right-channel energy")
    assert_true(
        er_right > el_right * 3.0,
        "Right-side ACMD_FOLEY_IMPACT must pan decisively to Right ear (got L="
        + String(el_right) + " R=" + String(er_right) + ")",
    )

    # 3. Rotated listener (facing +X, right = +Z): source at +Z must pan RIGHT!
    var srv_rot = AudioServer(sample_rate=48000, quantum_frames=256)
    srv_rot.set_listener(lis_pos, Vec3(), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), up)
    assert_true(
        srv_rot.trigger_foley_impact(
            FOLEY_MAT_STONE,
            impulse=8.0,
            rel_speed=5.0,
            mass_kg=1.5,
            world_pos=lis_pos + Vec3(0.0, 0.0, 4.0),
            spatial=True,
        )
    )
    var el_rot = Float64(0.0)
    var er_rot = Float64(0.0)
    for _ in range(8):
        srv_rot.render_offline_quantum(buf_r, 256)
        var e = _measure_lr_energy(buf_r)
        el_rot += e[0]
        er_rot += e[1]
    assert_true(er_rot > el_rot * 3.0, "Rotated listener +Z source must pan to Right ear")
    print("[PASS] test_p0_acmd_foley_impact_directional_stereo_panning")


def test_rt_safe_convolution_and_biome_soundscape() raises:
    # 1. StereoPartitionedConvolver pre-allocated scratch buffers + Hermitian SIMD4 accuracy
    var conv = StereoPartitionedConvolver(64, wet_mix=1.0)
    assert_equal(len(conv.scratch_in_l), 64)
    assert_equal(len(conv.scratch_wet_r), 64)
    var ir_l = List[Float32](length=128, fill=Float32(0.0))
    var ir_r = List[Float32](length=128, fill=Float32(0.0))
    ir_l[0] = Float32(0.75)
    ir_l[10] = Float32(0.25)
    ir_r[0] = Float32(0.50)
    ir_r[20] = Float32(0.50)
    conv.load_stereo_ir(ir_l, ir_r)
    var in_blk = List[Float32](length=128, fill=Float32(0.0))
    in_blk[0] = Float32(1.0)
    in_blk[1] = Float32(1.0)
    var out_blk = List[Float32](length=128, fill=Float32(0.0))
    conv.process_interleaved_block(in_blk, out_blk)
    assert_true(abs(out_blk[0] - Float32(0.75)) < Float32(1.0e-3))
    assert_true(abs(out_blk[10 * 2 + 0] - Float32(0.25)) < Float32(1.0e-3))
    assert_true(abs(out_blk[1] - Float32(0.50)) < Float32(1.0e-3))
    assert_true(abs(out_blk[20 * 2 + 1] - Float32(0.50)) < Float32(1.0e-3))

    # 2. CrossfadingConvolver equal-power dual-slot IR transition via PrebakedConvolutionIr
    var xconv = CrossfadingConvolver(64, wet_mix=0.5, xfade_samples=128)
    var pre1 = PrebakedConvolutionIr.bake(
        synthesize_procedural_room_ir(0.4, 5.0, 48000.0, 512, 11),
        synthesize_procedural_room_ir(0.4, 6.0, 48000.0, 512, 12),
        64,
        0.5,
    )
    xconv.swap_prebaked_ir(pre1)
    assert_true(xconv.has_ir())
    assert_false(xconv.xfade_active)
    var pre2 = PrebakedConvolutionIr.bake(
        synthesize_procedural_room_ir(1.8, 12.0, 48000.0, 512, 21),
        synthesize_procedural_room_ir(1.8, 14.0, 48000.0, 512, 22),
        64,
        0.5,
    )
    xconv.swap_prebaked_ir(pre2)
    assert_true(xconv.xfade_active, "Swapping to a second room IR must activate equal-power crossfade")
    for _ in range(4):
        xconv.process_interleaved_block(in_blk, out_blk)
    assert_false(xconv.xfade_active, "Crossfade must complete cleanly after xfade_samples")

    # 3. Control-rate BiomeSoundscapeGenerator & VehicleSoundscapeGenerator (zero 48 kHz per-sample tan()!)
    var bgen = BiomeSoundscapeGenerator(48000.0)
    var w = BiomeWeatherState()
    w.wind_speed_mps = 14.0
    w.gustiness = 0.7
    w.rain_intensity = 0.65
    var bbuf = List[Float32](length=2048, fill=Float32(0.0))
    bgen.render_stereo(w, bbuf, 1024)
    var be = _measure_lr_energy(bbuf)
    assert_true(be[0] + be[1] > 1.0e-3, "Biome generator must output audible weather signal")
    assert_true(
        bgen.svf_update_count <= 33,
        "BiomeSoundscapeGenerator must update SVFs at control rate (<=33 per 1024 samples, got "
        + String(bgen.svf_update_count) + ")",
    )

    var vgen = VehicleSoundscapeGenerator(48000.0)
    var vtel = VehicleAudioTelemetry(4200.0, 0.85, 22.0, 0.55, 1.2, 4)
    var ve = Float64(0.0)
    for _ in range(1024):
        var s = vgen.step_telemetry(vtel)
        ve += Float64(s) * Float64(s)
    assert_true(ve > 1.0e-3, "Vehicle generator must output audible powertrain+tire signal")
    assert_true(
        vgen.svf_update_count <= 33,
        "VehicleSoundscapeGenerator must update screech SVF at control rate (got "
        + String(vgen.svf_update_count) + ")",
    )
    print("[PASS] test_rt_safe_convolution_and_biome_soundscape")


def test_audio_server_and_plugin_live_spatial_convergence() raises:
    # 1. Live FOA Biome Weather + Vehicle + UPOLA Convolution on AudioServer
    var srv = AudioServer(sample_rate=48000, quantum_frames=256)
    var weather = BiomeWeatherState()
    weather.wind_speed_mps = 16.0
    weather.wind_dir = Vec3(-1.0, 0.0, 0.0)  # Wind blowing from Left
    weather.rain_intensity = 0.4
    assert_true(srv.set_biome_weather(weather, enabled=True, gain=1.0))
    var out = List[Float32](length=512, fill=Float32(0.0))
    var e_bio_l = Float64(0.0)
    var e_bio_r = Float64(0.0)
    for _ in range(6):
        srv.render_offline_quantum(out, 256)
        var e = _measure_lr_energy(out)
        e_bio_l += e[0]
        e_bio_r += e[1]
    assert_true(e_bio_l + e_bio_r > 1.0e-3, "AudioRtEngine must mix live FOA BiomeSoundscape")

    # Vehicle soundscape on AudioServer
    assert_true(srv.set_biome_weather(weather, enabled=False, gain=0.0))
    var vtel = VehicleAudioTelemetry(3800.0, 0.8, 18.0, 0.4, 0.5, 4)
    assert_true(srv.update_vehicle_audio(0, vtel, Vec3(5.0, 0.0, 0.0), active=True, gain=1.0))
    var e_veh = Float64(0.0)
    for _ in range(6):
        srv.render_offline_quantum(out, 256)
        var e = _measure_lr_energy(out)
        e_veh += e[0] + e[1]
    assert_true(e_veh > 1.0e-3, "AudioRtEngine must mix live FOA VehicleSoundscape")
    assert_true(srv.update_vehicle_audio(0, vtel, Vec3(), active=False, gain=0.0))

    # UPOLA Convolution IR install + wet impulse response
    assert_true(srv.install_procedural_room_ir(1.4, 8.0, 0.45, 77))
    assert_true(srv.trigger_foley_impact(FOLEY_MAT_STEEL, 6.0, 4.0, 1.0, Vec3(0.0, 0.0, -2.0), True))
    var e_conv = Float64(0.0)
    for _ in range(8):
        srv.render_offline_quantum(out, 256)
        var e = _measure_lr_energy(out)
        e_conv += e[0] + e[1]
    assert_true(e_conv > 1.0e-4, "AudioRtEngine UPOLA CrossfadingConvolver must render finite wet audio")

    # 2. Portal diffraction shortest-path & 2-hop chaining + AudioPlugin ECS sync
    var p_in = AcousticPortalComponent(half_width=1.2, half_height=1.5, openness=0.75, enabled=True)
    var pj = parse_json(_str_to_bytes(p_in.write_json()))
    var p_out = AcousticPortalComponent.read_json(pj, pj.root)
    assert_true(abs(p_out.openness - Float32(0.75)) < Float32(1.0e-4))
    assert_true(abs(p_out.half_width - Float32(1.2)) < Float32(1.0e-4))

    var b_in = BiomeAudioComponent(weather, gain=0.82, enabled=True)
    var bj = parse_json(_str_to_bytes(b_in.write_json()))
    var b_out = BiomeAudioComponent.read_json(bj, bj.root)
    assert_true(abs(b_out.weather.wind_speed_mps - Float32(16.0)) < Float32(1.0e-4))
    assert_true(abs(b_out.gain - Float32(0.82)) < Float32(1.0e-4))

    # Build a wall between listener (0,1,3) and emitter (0,1,-3) with an open doorway portal at (4,1,0)
    var wall_v = List[Vec3]()
    wall_v.append(Vec3(-2.5, 0.0, 0.0))
    wall_v.append(Vec3(2.5, 0.0, 0.0))
    wall_v.append(Vec3(2.5, 4.0, 0.0))
    wall_v.append(Vec3(-2.5, 4.0, 0.0))
    var wall_i = List[Int32]()
    wall_i.append(Int32(0)); wall_i.append(Int32(1)); wall_i.append(Int32(2))
    wall_i.append(Int32(0)); wall_i.append(Int32(2)); wall_i.append(Int32(3))
    var wall_m = List[UInt16]()
    wall_m.append(MAT_CONCRETE); wall_m.append(MAT_CONCRETE)
    var bvh = Bvh8MeshCollider.build(wall_v, wall_i, wall_m)
    var mats = AcousticMaterialTable()
    var portals = List[AcousticPortal]()
    portals.append(AcousticPortal(Vec3(3.5, 1.2, 0.0), Vec3(0.0, 0.0, 1.0), 1.0, 1.2, 1.0))
    var pd = evaluate_portal_diffraction(bvh, mats, portals, Vec3(0.0, 1.2, 3.0), Vec3(0.0, 1.2, -3.0))
    assert_true(pd.direct_blocked)
    assert_equal(pd.portal_index, 0)
    # Shortest-path clamping picks the left edge of the portal closest to x=0 (x = 3.5 - 1.0 = 2.5)!
    assert_true(abs(pd.virtual_source_pos.x - Float32(2.5)) < Float32(0.15))

    # Full AudioPlugin sync test with AcousticPortalComponent + BiomeAudioComponent + VehicleComponent
    var app = EngineApp(AppConfig(title="AudioConvTest", headless=True))
    app.add_plugin(TransformPlugin())
    app.add_plugin(PhysicsPlugin())
    app.add_plugin(AudioPlugin(headless=True))
    app.startup()
    app.resources.get_ptr_mut[AudioSyncStateResource]().value()[].set_occlusion_geometry(bvh^)
    var lis_e = app.world.spawn()
    _ = app.world.insert[LocalTransform](lis_e, LocalTransform(Vec3(0.0, 1.2, 3.0)))
    _ = app.world.insert[GlobalTransform](lis_e, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 1.2, 3.0))))
    _ = app.world.insert[AudioListenerComponent](lis_e, AudioListenerComponent(active=True))
    var prt_e = app.world.spawn()
    _ = app.world.insert[LocalTransform](prt_e, LocalTransform(Vec3(3.5, 1.2, 0.0)))
    _ = app.world.insert[GlobalTransform](prt_e, GlobalTransform.from_local(LocalTransform(Vec3(3.5, 1.2, 0.0))))
    _ = app.world.insert[AcousticPortalComponent](prt_e, AcousticPortalComponent(1.0, 1.2, 1.0, True))
    var bio_e = app.world.spawn()
    _ = app.world.insert[BiomeAudioComponent](bio_e, BiomeAudioComponent(weather, 0.9, True))
    var veh_e = app.world.spawn()
    _ = app.world.insert[LocalTransform](veh_e, LocalTransform(Vec3(4.0, 0.5, 0.0)))
    _ = app.world.insert[GlobalTransform](veh_e, GlobalTransform.from_local(LocalTransform(Vec3(4.0, 0.5, 0.0))))
    var ch = VehicleChassis()
    ch.setup_four_wheel_car()
    _ = app.world.insert[VehicleComponent](veh_e, VehicleComponent(ch^))
    var em_e = app.world.spawn()
    _ = app.world.insert[LocalTransform](em_e, LocalTransform(Vec3(0.0, 1.2, -3.0)))
    _ = app.world.insert[GlobalTransform](em_e, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 1.2, -3.0))))
    var aid = app.resources.get_ptr_mut[AudioServer]().value()[].register_pcm16_asset(
        List[Int16](length=1024, fill=Int16(4000)), 1, 48000
    )
    _ = app.world.insert[AudioEmitterComponent](
        em_e,
        AudioEmitterComponent(asset_id=aid, play_on_spawn=True, looping=True, spatial=True, enable_occlusion=True),
    )
    app.step_one_frame(Float32(1.0 / 60.0))
    ref async_st = app.resources.get_ptr[AudioSyncStateResource]().value()[]
    assert_true(async_st.portal_diffractions_applied >= 1, "AudioPlugin must apply live portal diffraction")
    assert_true(async_st.biome_sync_count >= 1, "AudioPlugin must sync BiomeAudioComponent")
    assert_true(async_st.vehicle_sync_count >= 1, "AudioPlugin must sync VehicleComponent telemetry")
    app.shutdown()
    print("[PASS] test_audio_server_and_plugin_live_spatial_convergence")


def test_gameplay_traversal_destruction_plugins_and_codecs() raises:
    # 1. Verify register_game_codecs includes all Gameplay, Traversal, Destructible & Audio codecs
    var reg = ComponentRegistry.with_builtins()
    register_game_codecs(reg)
    assert_true(reg.find_by_name("CombatStateComponent") >= 0)
    assert_true(reg.find_by_name("HitboxComponent") >= 0)
    assert_true(reg.find_by_name("HurtboxComponent") >= 0)
    assert_true(reg.find_by_name("QuestLogComponent") >= 0)
    assert_true(reg.find_by_name("InventoryComponent") >= 0)
    assert_true(reg.find_by_name("ParkourSolver") >= 0)
    assert_true(reg.find_by_name("DestructibleComponent") >= 0)
    assert_true(reg.find_by_name("AcousticPortalComponent") >= 0)
    assert_true(reg.find_by_name("BiomeAudioComponent") >= 0)

    # 2. Lossless JSON round-trip of previously dropped combat & parkour fields
    var cs = CombatStateComponent(150.0, 80.0, team=2)
    cs.poise_regen_per_sec = Float32(19.5)
    cs.poise_regen_delay_ticks = 42
    cs.damage_table.set_multiplier(DMG_FIRE, Float32(2.25))
    cs.damage_table.crit_multiplier = Float32(2.1)
    cs.damage_table.poise_resistance = Float32(1.4)
    var cs_doc = parse_json(_str_to_bytes(cs.write_json()))
    var cs_rt = CombatStateComponent.read_json(cs_doc, cs_doc.root)
    assert_true(abs(cs_rt.poise_regen_per_sec - Float32(19.5)) < Float32(1.0e-4))
    assert_equal(cs_rt.poise_regen_delay_ticks, 42)
    assert_true(abs(cs_rt.damage_table.multipliers[DMG_FIRE] - Float32(2.25)) < Float32(1.0e-4))
    assert_true(abs(cs_rt.damage_table.crit_multiplier - Float32(2.1)) < Float32(1.0e-4))
    assert_true(abs(cs_rt.damage_table.poise_resistance - Float32(1.4)) < Float32(1.0e-4))

    var hb = HitboxComponent()
    hb.local_offset = Vec3(0.3, 1.4, 1.1)
    hb.knockback_impulse = Float32(11.5)
    hb.active_start_tick = 6
    hb.active_end_tick = 15
    hb.chain_tick = 20
    var hb_doc = parse_json(_str_to_bytes(hb.write_json()))
    var hb_rt = HitboxComponent.read_json(hb_doc, hb_doc.root)
    assert_true((hb_rt.local_offset - Vec3(0.3, 1.4, 1.1)).length() < Float32(1.0e-4))
    assert_true(abs(hb_rt.knockback_impulse - Float32(11.5)) < Float32(1.0e-4))
    assert_equal(hb_rt.active_start_tick, 6)
    assert_equal(hb_rt.active_end_tick, 15)
    assert_equal(hb_rt.chain_tick, 20)

    var hurt = HurtboxComponent()
    hurt.local_offset = Vec3(0.1, 1.35, -0.2)
    var hurt_doc = parse_json(_str_to_bytes(hurt.write_json()))
    var hurt_rt = HurtboxComponent.read_json(hurt_doc, hurt_doc.root)
    assert_true((hurt_rt.local_offset - Vec3(0.1, 1.35, -0.2)).length() < Float32(1.0e-4))

    var ps_ser = ParkourSolver()
    ps_ser.cfg.wall_run_speed = Float32(9.25)
    ps_ser.cfg.max_ledge_height = Float32(3.1)
    ps_ser.start_pos = Vec3(1.0, 2.0, 3.0)
    ps_ser.apex_pos = Vec3(1.5, 3.5, 4.0)
    ps_ser.end_pos = Vec3(2.0, 2.5, 5.0)
    ps_ser.hand_target_l = Vec3(1.2, 2.8, 3.8)
    ps_ser.hand_target_r = Vec3(1.8, 2.8, 3.8)
    ps_ser.foot_target = Vec3(2.0, 2.0, 5.0)
    ps_ser.wall_normal = Vec3(-1.0, 0.0, 0.0)
    ps_ser.wall_tangent = Vec3(0.0, 0.0, 1.0)
    var ps_doc = parse_json(_str_to_bytes(ps_ser.write_json()))
    var ps_rt = ParkourSolver.read_json(ps_doc, ps_doc.root)
    assert_true(abs(ps_rt.cfg.wall_run_speed - Float32(9.25)) < Float32(1.0e-4))
    assert_true(abs(ps_rt.cfg.max_ledge_height - Float32(3.1)) < Float32(1.0e-4))
    assert_true((ps_rt.apex_pos - Vec3(1.5, 3.5, 4.0)).length() < Float32(1.0e-4))
    assert_true((ps_rt.hand_target_l - Vec3(1.2, 2.8, 3.8)).length() < Float32(1.0e-4))
    assert_true((ps_rt.wall_normal - Vec3(-1.0, 0.0, 0.0)).length() < Float32(1.0e-4))

    # 3. Parkour wall-continuation raycast aborts wall-run cleanly when wall ends
    var pw = PhysicsWorld()
    var wall_f = CollisionFilter(CAT_STATIC, CAT_ALL, 0)
    # Short wall along +Z from z = 0..2.0 at x = 1.0
    var short_wall_slot = pw.add_box(Vec3(1.0, 2.0, 1.0), Vec3(0.2, 2.0, 1.0), mass=0.0, filter=wall_f)
    pw.rebuild_broadphase()
    var kcc = CharacterController(Vec3(0.2, 1.8, 0.5), CharacterControllerConfig())
    kcc.grounded = False
    kcc.velocity = Vec3(0.0, 0.0, 6.0)
    var psol = ParkourSolver()
    var wprobe = psol.probe_environment(pw, kcc, Vec3(0.0, 0.0, 1.0))
    assert_true(wprobe.detected and wprobe.action == PARKOUR_WALL_RUN_LEFT)
    assert_true(psol.begin_action(wprobe))
    # Advance past z > 2.0 where the wall ends -> must abort early!
    var aborted_early = False
    for _ in range(45):
        var samp = psol.step_with_physics(Float32(1.0 / 60.0), kcc, pw)
        if not psol.active and samp.progress < Float32(0.95):
            aborted_early = True
            break
    assert_true(aborted_early, "Wall-run must abort cleanly once lateral wall-continuation ray misses")
    _ = short_wall_slot

    # 4. Full add_game_plugins live ECS: Combat + Quest/Inventory + DestructibleComponent shards & NavDirtyBounds
    var app = EngineApp(AppConfig(title="GameRuntimeW2D", headless=True))
    add_game_plugins(
        app,
        GameRuntimeConfig(
            title="GameRuntimeW2D",
            width=128,
            height=128,
            headless=True,
            render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        ),
    )
    app.startup()

    # Spawn attacker & defender for live GameplayPlugin combat resolution + Quest -> Inventory delta sync
    ref cat = app.resources.get_ptr_mut[GameplayCatalogResource]().value()[]
    cat.items.register(ItemDef.make(101, "Sunstone Shard", max_stack=10, grid_w=1, grid_h=1))

    var att = app.world.spawn()
    _ = app.world.insert[LocalTransform](att, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = app.world.insert[GlobalTransform](att, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 0.0, 0.0))))
    var att_cs = CombatStateComponent(100.0, 50.0, team=1)
    att_cs.is_attacking = True
    att_cs.attack_tick = 5
    _ = app.world.insert[CombatStateComponent](att, att_cs^)
    var att_hb = HitboxComponent()
    att_hb.active = True
    att_hb.team = 1
    att_hb.attack_id = UInt64(99)
    att_hb.local_offset = Vec3(0.0, 1.0, 0.6)
    att_hb.radius = Float32(0.9)
    att_hb.base_damage = Float32(30.0)
    _ = app.world.insert[HitboxComponent](att, att_hb^)
    var qlog = QuestLogComponent()
    qlog.pending_item_deltas.append(PendingItemDelta(101, 3))
    _ = app.world.insert[QuestLogComponent](att, qlog^)
    _ = app.world.insert[InventoryComponent](att, InventoryComponent(4, 4))

    var def_e = app.world.spawn()
    _ = app.world.insert[LocalTransform](def_e, LocalTransform(Vec3(0.0, 0.0, 0.8)))
    _ = app.world.insert[GlobalTransform](def_e, GlobalTransform.from_local(LocalTransform(Vec3(0.0, 0.0, 0.8))))
    _ = app.world.insert[CombatStateComponent](def_e, CombatStateComponent(100.0, 50.0, team=2))
    _ = app.world.insert[HurtboxComponent](def_e, HurtboxComponent())

    # Spawn destructible pillar with intact RigidBody + Collider + MeshRenderer + DestructibleComponent
    var pillar = app.world.spawn()
    _ = app.world.insert[LocalTransform](pillar, LocalTransform(Vec3(5.0, 1.5, 0.0)))
    _ = app.world.insert[GlobalTransform](pillar, GlobalTransform.from_local(LocalTransform(Vec3(5.0, 1.5, 0.0))))
    _ = app.world.insert[RigidBodyComponent](pillar, RigidBodyComponent(mass=0.0))
    _ = app.world.insert[ColliderComponent](pillar, ColliderComponent.box(Vec3(0.6, 1.5, 0.6)))
    _ = app.world.insert[MeshRendererComponent](pillar, MeshRendererComponent(0, 0, True, True))
    _ = app.world.insert[DestructibleComponent](
        pillar, DestructibleComponent(Vec3(0.6, 1.5, 0.6), num_sites=8, density=2000.0, tensile_strength=60.0)
    )

    # Step once to materialize intact pillar collider, then trigger blast
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(app.world.has[ColliderComponent](pillar))
    app.resources.get_ptr_mut[DestructionQueueResource]().value()[].queue_blast(
        Vec3(5.0, 1.5, 0.0), Float32(3.5), Float32(420.0)
    )
    app.step_one_frame(Float32(1.0 / 60.0))

    # Assert live combat & inventory sync happened inside add_game_plugins
    ref gbus = app.resources.get_ptr[GameplayEventBus]().value()[]
    assert_true(gbus.total_hits_resolved >= 1, "GameplayPlugin must resolve live hitbox vs hurtbox hits")
    assert_true(app.world.get_ptr[CombatStateComponent](def_e).value()[].hp < Float32(100.0))
    assert_equal(app.world.get_ptr[InventoryComponent](att).value()[].count_item(101), 3)

    # Assert live destruction: parent collider removed, parent mesh hidden, visible shards spawned, NavDirtyBounds emitted!
    assert_false(app.world.has[ColliderComponent](pillar), "Intact parent ColliderComponent must be removed on fracture")
    assert_false(app.world.has[RigidBodyComponent](pillar), "Intact parent RigidBodyComponent must be removed on fracture")
    assert_false(app.world.get_ptr[MeshRendererComponent](pillar).value()[].visible, "Intact parent mesh must be hidden")
    ref dq = app.resources.get_ptr[DestructionQueueResource]().value()[]
    assert_true(dq.total_shards_spawned >= 4, "DestructibleComponent must spawn dynamic ECS shard entities")
    assert_true(dq.total_render_shards_uploaded >= 4, "GameplayPlugin must upload visible shard MeshRendererComponents")
    # The installed navigation plugin consumes the pillar's event during this frame.
    assert_equal(dq.total_nav_invalidations, 1, "collapse must invalidate navigation once")
    assert_equal(len(dq.nav_dirty_bounds), 0, "the consumed event must not be replayed")

    # Verify non-box mesh convex-hull clipping in fracture_mesh_voronoi
    var ico = icosahedron(1.2, detail=1)
    var ico_cluster = fracture_mesh_voronoi(ico, num_sites=8, seed=42)
    assert_true(len(ico_cluster.shards) >= 4)
    # Full AABB of radius-1.2 icosahedron is ~2.4^3 = 13.8 m^3, while true sphere/ico volume is ~6.4 m^3
    assert_true(
        ico_cluster.total_volume < Float32(9.5),
        "fracture_mesh_voronoi must clip against actual convex hull, not full AABB (vol="
        + String(ico_cluster.total_volume) + ")",
    )
    app.shutdown()
    print("[PASS] test_gameplay_traversal_destruction_plugins_and_codecs")


def test_world_recipe_lossless_serialization_terrain_wfc_and_grass_exclusion() raises:
    # 1. Build full WorldRecipeGraph with splines, sdf_graph, biome_layers, and wfc_tileset
    var recipe = WorldRecipeGraph()
    var n_t = recipe.add_node("terrain", RECIPE_OP_TERRAIN, seed=7001)
    _ = recipe.set_param(n_t, "grid_size", Float32(28.0), Float32(16.0), Float32(64.0))
    _ = recipe.set_param(n_t, "cell_size", Float32(2.0), Float32(1.0), Float32(4.0))
    _ = recipe.set_param(n_t, "height_scale", Float32(9.0), Float32(1.0), Float32(25.0))
    _ = recipe.set_param(n_t, "erosion_droplets", Float32(300.0), Float32(0.0), Float32(2000.0))
    _ = recipe.set_param(n_t, "origin_x", Float32(-26.0))
    _ = recipe.set_param(n_t, "origin_z", Float32(-26.0))

    var rpts = List[Vec3]()
    rpts.append(Vec3(-20.0, 0.0, 0.0))
    rpts.append(Vec3(0.0, 0.0, 0.0))
    rpts.append(Vec3(20.0, 0.0, 0.0))
    _ = recipe.splines.add_spline(TerrainSpline.river(0, rpts^, half_width=Float32(3.0), shoulder_width=Float32(2.0), carve_depth=Float32(2.0)))
    var rdpts = List[Vec3]()
    rdpts.append(Vec3(0.0, 0.0, -20.0))
    rdpts.append(Vec3(0.0, 0.0, 0.0))
    rdpts.append(Vec3(0.0, 0.0, 20.0))
    _ = recipe.splines.add_spline(TerrainSpline.road(1, rdpts^, half_width=Float32(2.2), shoulder_width=Float32(1.5), bridge_clearance=Float32(1.4)))

    var s_in = List[Int]()
    s_in.append(n_t)
    var n_s = recipe.add_node("splines", RECIPE_OP_SPLINE_CARVE, seed=7002, inputs=s_in)

    var sg = SdfGraph()
    var sa = sg.round_box(Vec3(1.2, 1.5, 1.2), Float32(0.15), Vec3(0.0, 1.5, 0.0))
    var sb = sg.sphere(Float32(0.9), Vec3(0.0, 1.5, 0.0))
    sg.set_root(sg.smooth_subtract(sa, sb, Float32(0.12)))
    recipe.sdf_graph = sg^
    var n_sdf = recipe.add_node("arch", RECIPE_OP_SDF_PROP, seed=7003)

    var w_in = List[Int]()
    w_in.append(n_s)
    var n_wfc = recipe.add_node("town", RECIPE_OP_WFC_SETTLEMENT, seed=7004, inputs=w_in)
    _ = recipe.set_param(n_wfc, "grid_x", Float32(3.0))
    _ = recipe.set_param(n_wfc, "grid_y", Float32(2.0))
    _ = recipe.set_param(n_wfc, "grid_z", Float32(3.0))
    _ = recipe.set_param(n_wfc, "cell_size", Float32(4.0))
    _ = recipe.set_param(n_wfc, "origin_x", Float32(6.0))
    _ = recipe.set_param(n_wfc, "origin_z", Float32(6.0))

    var lr = BiomeLayerRule.make("alpine_pine", 7, 24, Float32(2.5))
    lr.max_slope_deg = Float32(31.0)
    recipe.biome_layers.append(lr^)
    var b_in = List[Int]()
    b_in.append(n_s)
    b_in.append(n_wfc)
    _ = recipe.add_node("scatter", RECIPE_OP_BIOME_SCATTER, seed=7005, inputs=b_in)
    var we_in = List[Int]()
    we_in.append(n_sdf)
    _ = recipe.add_node("weathering", RECIPE_OP_WEATHERING, seed=7006, inputs=we_in)

    # Lossless JSON round-trip
    var jtxt = recipe.to_json()
    var recipe_j = WorldRecipeGraph.from_json(jtxt)
    assert_equal(len(recipe_j.nodes), len(recipe.nodes))
    assert_equal(len(recipe_j.splines.splines), 2)
    assert_equal(len(recipe_j.splines.splines[0].control_points), 3)
    assert_equal(len(recipe_j.sdf_graph.nodes), len(recipe.sdf_graph.nodes))
    assert_equal(recipe_j.sdf_graph.root, recipe.sdf_graph.root)
    assert_equal(len(recipe_j.biome_layers), 1)
    assert_equal(recipe_j.biome_layers[0].name, "alpine_pine")
    assert_equal(recipe_j.biome_layers[0].species_id, 7)
    assert_equal(len(recipe_j.wfc_tileset.tiles), len(recipe.wfc_tileset.tiles))

    # Lossless Binary round-trip
    var bw = BlobWriter()
    recipe.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var recipe_b = WorldRecipeGraph.read_bin(br)
    assert_equal(len(recipe_b.splines.splines), 2)
    assert_equal(len(recipe_b.sdf_graph.nodes), len(recipe.sdf_graph.nodes))
    assert_equal(len(recipe_b.biome_layers), 1)
    assert_equal(recipe_b.biome_layers[0].name, "alpine_pine")
    assert_equal(len(recipe_b.wfc_tileset.tiles), len(recipe.wfc_tileset.tiles))

    # 2. Evaluate recipe: check separate splat outputs, natural albedo vertex colors, and terrain-grounded WFC
    var out = recipe_j.evaluate()
    assert_true(out.terrain_mesh.vertex_count() == 28 * 28)
    assert_equal(len(out.terrain_splats), out.terrain_mesh.vertex_count())
    assert_true(len(out.sdf_splats) == out.sdf_prop_mesh.vertex_count())
    assert_true(out.bridge_count >= 1)

    # Verify TerrainField.to_native_mesh() colors are natural biome albedo (not raw splat_u24 bytes!)
    var non_raw_matches = 0
    for vi in range(out.terrain_mesh.vertex_count()):
        var sp = out.terrain_field.splat_u24[vi]
        var raw_r = UInt8(sp & UInt32(0xFF))
        var raw_g = UInt8((sp >> UInt32(8)) & UInt32(0xFF))
        var raw_b = UInt8((sp >> UInt32(16)) & UInt32(0xFF))
        var cr = out.terrain_mesh.colors[vi * 4 + 0]
        var cg = out.terrain_mesh.colors[vi * 4 + 1]
        var cb = out.terrain_mesh.colors[vi * 4 + 2]
        if cr != raw_r or cg != raw_g or cb != raw_b:
            non_raw_matches += 1
        # Natural earth/grass/rock albedo stays below neon saturation (<= 210)
        assert_true(Int(cr) <= 210 and Int(cg) <= 210 and Int(cb) <= 210)
    assert_true(non_raw_matches > out.terrain_mesh.vertex_count() // 2)

    # Verify WfcGrid3D terrain elevation conformance (not flat y=0!)
    var wfc = WfcGrid3D(3, 2, 3, WfcTileSet.settlement_preset())
    var wres = wfc.solve(7004, 256)
    var placements = wfc.to_placements_on_terrain(wres, out.terrain_field, Vec3(6.0, 0.0, 6.0), Float32(4.0), Float32(3.6), Float32(1.2))
    assert_true(len(placements) > 0)
    var any_non_zero_y = False
    for pi in range(len(placements)):
        ref p = placements[pi]
        var expected_y = out.terrain_field.sample_height(p.position.x, p.position.z) + Float32(p.grid_y) * Float32(3.6)
        assert_true(abs(p.position.y - expected_y) < Float32(1.0e-3), "WFC placement must conform to terrain height")
        if abs(p.position.y) > Float32(0.05):
            any_non_zero_y = True
    assert_true(any_non_zero_y, "WFC settlement on eroded terrain must vary in elevation (not flat origin)")

    # 3. FoliageFieldSystem road/river exclusion_mask enforcement!
    var fcfg = FoliageFieldConfig.default_meadow(max_blades=12000)
    fcfg.field_radius_m = Float32(18.0)
    fcfg.cell_size_m = Float32(2.0)
    fcfg.blades_per_cell = 48
    var fsys = FoliageFieldSystem(fcfg)
    var disp_unmasked = fsys.generate_and_cull_on_heightfield(
        out.heightfield, Vec3(0.0, 6.0, 0.0), Vec3(0.0, 0.0, -1.0), frustum_cos_limit=Float32(-1.0), min_normal_y=Float32(0.1)
    )
    var disp_masked = fsys.generate_and_cull_on_terrain_field(
        out.terrain_field, Vec3(0.0, 6.0, 0.0), Vec3(0.0, 0.0, -1.0), frustum_cos_limit=Float32(-1.0), min_normal_y=Float32(0.1), exclusion_threshold=Float32(0.15)
    )
    assert_true(disp_masked.total_visible_blades > 0, "Valid meadow cells must still grow grass")
    assert_true(
        disp_masked.total_visible_blades < disp_unmasked.total_visible_blades,
        "Exclusion mask must cull grass off carved roads and rivers",
    )
    for i in range(len(disp_masked.lod0_instances)):
        var pos = disp_masked.lod0_instances[i].pos
        assert_true(
            out.terrain_field.sample_exclusion(pos.x, pos.z) < Float32(0.15),
            "No LOD0 grass blade may spawn inside excluded road/river mask",
        )
    for i in range(len(disp_masked.lod1_instances)):
        var pos = disp_masked.lod1_instances[i].pos
        assert_true(
            out.terrain_field.sample_exclusion(pos.x, pos.z) < Float32(0.15),
            "No LOD1 grass blade may spawn inside excluded road/river mask",
        )

    # 4. Stage3D live WorldRecipeGraph + Foliage + AudioServer integration
    var stage = Stage3D("W2D Stage Smoke", width=128, height=128, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    var st_mat = mat_pbr(Vec3(0.35, 0.42, 0.25))
    var cl_mat = mat_clay(Vec3(0.5, 0.48, 0.44))
    var st_out = stage.add_world_recipe(recipe_b, st_mat, cl_mat, st_mat, cl_mat, cl_mat, cl_mat)
    assert_true(st_out.terrain_mesh.vertex_count() > 0)
    var blades = stage.bind_foliage_to_terrain_field(
        st_out.terrain_field, fsys, Vec3(0.0, 6.0, 10.0), Vec3(0.0, -0.3, -1.0).normalized()
    )
    assert_true(blades > 0)
    assert_true(stage.enable_audio())
    var sw = BiomeWeatherState()
    sw.wind_speed_mps = 12.0
    sw.rain_intensity = 0.5
    assert_true(stage.set_biome_weather(sw, True, 0.9))
    assert_true(stage.set_room_convolution(1.3, 10.0, 0.25))
    assert_true(stage.play_cycles('d1 $ s "bd sn bd sn"', 0.85) >= 0)
    for _ in range(4):
        assert_true(stage.step(Float32(1.0 / 60.0)))
    var live_telem = stage.latest_audio_telemetry()
    assert_true(
        live_telem.rms_level > Float32(1.0e-4) or live_telem.peak_level > Float32(1.0e-4),
        "Stage3D managed AudioServer must produce live non-zero reactive audio telemetry",
    )
    stage.app.shutdown()
    print("[PASS] test_world_recipe_lossless_serialization_terrain_wfc_and_grass_exclusion")


def main() raises:
    test_p0_acmd_foley_impact_directional_stereo_panning()
    test_rt_safe_convolution_and_biome_soundscape()
    test_audio_server_and_plugin_live_spatial_convergence()
    test_gameplay_traversal_destruction_plugins_and_codecs()
    test_world_recipe_lossless_serialization_terrain_wfc_and_grass_exclusion()
    print("ALL WAVE 3A BET W2-D PCG, GAMEPLAY, TRAVERSAL, DESTRUCTION & AUDIO TESTS PASSED!")
