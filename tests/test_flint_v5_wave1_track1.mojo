"""Wave 1 Track 1 Regression Suite: Core Physics, Destruction, Audio RT-Safety, Rendering, Cooker & Glyphs."""
from std.collections import List
from std.math import abs, pi
from std.testing import assert_equal, assert_false, assert_true

from flint.app.engine_app import AppConfig, EngineApp, STAGE_FIXED_UPDATE
from flint.assets.cooker_v2 import _classify_asset_ext
from flint.audio.server import AudioServer, BUS_MUSIC, BUS_SFX, MAX_LOGICAL_EMITTERS
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.cycles.pattern import Event, Frac, Params
from flint.cycles.synth import CyclesEngine
from flint.input.input_map import (
    ACTION_BOOL,
    INPUT_DEV_KBM,
    INPUT_DEV_XBOX,
    InputContext,
    InputMap,
)
from flint.platform.input import PAD_X
from flint.physics.destruction import (
    BlastImpulseRequest,
    DestructibleComponent,
    DestructionQueueResource,
)
from flint.physics.plugin import (
    ColliderComponent,
    PhysicsPlugin,
    RigidBodyComponent,
)
from flint.physics.world import PhysicsWorld
from flint.render.aaa_raster_fallbacks import blend_mesh_fragment_shader
from flint.render.aaa_visbuffer import meshlet_cull_shader
from flint.render.aaa_vsm import (
    VSM_VIRTUAL_PAGE_COUNT,
    VsmPageManager,
    compute_vsm_cascade_matrices,
)
from flint.scene.transform_hierarchy import LocalTransform
from flint.ui.button_glyphs import (
    ACTION_JUMP,
    SHAPE_FACE,
    SHAPE_KEYCAP,
    action_id,
    glyph_from_input_map,
)


def test_obb_raycast_all_6_faces_rotated() raises:
    var pw = PhysicsWorld()
    var rot = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(0.75)) * Quat.from_axis_angle(
        Vec3(1.0, 0.0, 0.0), Float32(0.35)
    )
    var center = Vec3(2.0, 3.0, -1.5)
    var half = Vec3(1.0, 0.75, 1.25)
    _ = pw.add_box(center, half, mass=Float32(0.0), rot=rot)
    pw.rebuild_broadphase()

    var local_normals: List[Vec3] = [
        Vec3(1.0, 0.0, 0.0),
        Vec3(-1.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        Vec3(0.0, -1.0, 0.0),
        Vec3(0.0, 0.0, 1.0),
        Vec3(0.0, 0.0, -1.0),
    ]
    for i in range(6):
        var expected_n = rot.rotate(local_normals[i]).normalized()
        var origin = center + expected_n * Float32(5.0)
        var ray_dir = expected_n * Float32(-1.0)
        var hit = pw.raycast(origin, ray_dir, Float32(10.0))
        assert_true(hit.hit)
        var align = hit.normal.dot(expected_n)
        assert_true(align > Float32(0.995))


def test_partial_destruction_standing_colliders_and_serialization() raises:
    var app = EngineApp(AppConfig(worker_threads=0))
    app.add_plugin(PhysicsPlugin())

    # Tall wall: blast only its top corner so lower anchored shards remain standing!
    var e = app.world.spawn()
    _ = app.world.insert[LocalTransform](e, LocalTransform(Vec3(0.0, 2.0, 0.0)))
    _ = app.world.insert[RigidBodyComponent](e, RigidBodyComponent(mass=Float32(0.0)))
    _ = app.world.insert[ColliderComponent](e, ColliderComponent.box(Vec3(2.0, 2.0, 0.4)))
    _ = app.world.insert[DestructibleComponent](
        e,
        DestructibleComponent(
            half_extents=Vec3(2.0, 2.0, 0.4),
            num_sites=12,
            tensile_strength=Float32(180.0),
            seed=42,
        ),
    )
    app.step_one_frame(Float32(1.0 / 60.0))

    # Queue localized blast near upper right corner
    var dq_opt = app.resources.get_ptr_mut[DestructionQueueResource]()
    assert_true(Bool(dq_opt))
    dq_opt.value()[unsafe_offset=0].queue_blast(Vec3(1.6, 3.6, 0.0), Float32(1.8), Float32(900.0))
    app.step_one_frame(Float32(1.0 / 60.0))

    var dc_opt = app.world.get_ptr[DestructibleComponent](e)
    assert_true(Bool(dc_opt))
    ref dc = dc_opt.value()[unsafe_offset=0]
    assert_true(dc.fractured)
    var detached = dc.cluster.detached_count()
    var standing = len(dc.cluster.shards) - detached
    assert_true(detached > 0)
    assert_true(standing > 0)

    # Verify standing shards have live static colliders in PhysicsWorld
    var pw_opt = app.resources.get_ptr[PhysicsWorld]()
    assert_true(Bool(pw_opt))
    ref pw = pw_opt.value()[unsafe_offset=0]
    var standing_hits = 0
    for si in range(len(dc.cluster.shards)):
        if not dc.cluster.shards[si].detached:
            var sbid = dc.cluster.shards[si].static_body_id
            assert_true(sbid >= 0)
            var slot = pw.find_slot_by_id_any(sbid)
            assert_true(slot >= 0)
            standing_hits += 1
    assert_equal(standing_hits, standing)

    # Verify v2 binary round-trip preserves exact cluster fracture + bond stress state
    var bw = BlobWriter()
    dc.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var restored = DestructibleComponent.read_bin(br, DestructibleComponent.SCHEMA_VERSION)
    assert_equal(restored.intact, dc.intact)
    assert_equal(restored.fractured, dc.fractured)
    assert_equal(len(restored.cluster.shards), len(dc.cluster.shards))
    assert_equal(restored.cluster.detached_count(), dc.cluster.detached_count())
    assert_equal(restored.cluster.intact_bond_count(), dc.cluster.intact_bond_count())


def test_audio_freelist_preserves_looping_music_and_exact_priority() raises:
    var srv = AudioServer(sample_rate=48000, quantum_frames=256)
    var out_lr = List[Float32](length=512, fill=Float32(0.0))
    var pcm = List[Int16](length=2048, fill=Int16(4000))
    var clip_id = srv.register_pcm16_asset(pcm, channels=1, sample_rate=48000)

    # Start a looping music track first (slot 0)
    var music_h = srv.play_2d(clip_id, volume=Float32(0.8), bus_id=BUS_MUSIC, looping=True)
    srv.render_offline_quantum(out_lr, 256)
    assert_true(srv.is_playing(music_h))

    # Spam 600 (> MAX_LOGICAL_EMITTERS = 512) one-shot 3D SFX
    for i in range(MAX_LOGICAL_EMITTERS + 88):
        _ = srv.play_3d(
            clip_id,
            Vec3(Float32(i % 10), 0.0, 2.0),
            volume=Float32(0.5),
            bus_id=BUS_SFX,
            looping=False,
            priority=1,
            max_dist=Float32(123.5),
        )
        if (i % 64) == 63:
            srv.render_offline_quantum(out_lr, 256)
    srv.render_offline_quantum(out_lr, 256)

    # Music handle MUST still be playing!
    assert_true(srv.is_playing(music_h))

    # Verify exact fractional max_dist + priority decoding without floor corruption
    var h3 = srv.play_3d(
        clip_id,
        Vec3(1.0, 0.0, 0.0),
        bus_id=BUS_SFX,
        looping=True,
        priority=7,
        ref_dist=Float32(4.0),
        max_dist=Float32(123.5),
    )
    srv.render_offline_quantum(out_lr, 256)
    ref em = srv._rt_core()[].emitters[Int(h3.slot)]
    assert_true(abs(em.max_dist - Float32(123.5)) < Float32(1.0e-3))
    assert_equal(em.priority, 7)


def test_cycles_rt_noalloc_safety() raises:
    var eng = CyclesEngine(48000)
    eng.rt_noalloc = True
    var p = Params()
    p.has_sound = True
    p.sound = "nonexistent_disk_sample_folder_xyz"
    var ev = Event(Frac(0, 1), Frac(1, 2), Frac(0, 1), Frac(1, 2), p^)
    eng.spawn(ev, 0)
    assert_equal(len(eng.missing), 0)
    assert_equal(len(eng.voices), 0)


def test_render_shaders_and_localized_vsm_invalidation() raises:
    var spv_cull = meshlet_cull_shader()
    assert_true(len(spv_cull) > 64)
    assert_equal(spv_cull[0], UInt32(0x07230203))

    var spv_blend = blend_mesh_fragment_shader()
    assert_true(len(spv_blend) > 64)
    assert_equal(spv_blend[0], UInt32(0x07230203))

    var vsm = VsmPageManager()
    for i in range(VSM_VIRTUAL_PAGE_COUNT):
        vsm.virtual_valid[i] = True
    var cascades = compute_vsm_cascade_matrices(Vec3(0.0, 0.0, 0.0), Vec3(0.4, 0.85, 0.3))
    var dirty = vsm.invalidate_world_aabb(
        Vec3(-1.0, 0.0, -1.0),
        Vec3(1.0, 2.0, 1.0),
        cascades,
        use_cascades=True,
    )
    assert_true(dirty > 0)
    assert_true(dirty < 500)


def test_cooker_extensions_and_input_map_glyphs() raises:
    assert_true(_classify_asset_ext("textures/albedo.ktx2")[0])
    assert_true(_classify_asset_ext("cinematics/intro.flseq")[0])
    assert_true(_classify_asset_ext("looks/noir.flook")[0])
    assert_equal(action_id("jump"), ACTION_JUMP)
    assert_equal(action_id("roar"), -1)

    var imap = InputMap()
    _ = imap.register_action("grapple", ACTION_BOOL)
    var ctx = InputContext("gameplay", priority=10)
    ctx.bind_key("grapple", 70)  # 'F'
    ctx.bind_pad_button("grapple", PAD_X)
    imap.add_context(ctx^)
    imap.push_context("gameplay")

    imap.active_device = INPUT_DEV_KBM
    var gk = glyph_from_input_map(imap, "grapple")
    assert_equal(gk[0], SHAPE_KEYCAP)
    assert_equal(gk[1], "F")

    imap.active_device = INPUT_DEV_XBOX
    var gp = glyph_from_input_map(imap, "grapple")
    assert_equal(gp[0], SHAPE_FACE)
    assert_equal(gp[1], "X")


def main() raises:
    test_obb_raycast_all_6_faces_rotated()
    test_partial_destruction_standing_colliders_and_serialization()
    test_audio_freelist_preserves_looping_music_and_exact_priority()
    test_cycles_rt_noalloc_safety()
    test_render_shaders_and_localized_vsm_invalidation()
    test_cooker_extensions_and_input_map_glyphs()
    print("[PASS] test_flint_v5_wave1_track1 (all 6 Track 1 fixes verified!)")
