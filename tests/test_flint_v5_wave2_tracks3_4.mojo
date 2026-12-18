"""Wave 2 (Tracks W2-3 & W2-4) verification suite.

Covers:
  - Track W2-3:
    * Beat/bar-quantized recorded-stem `MusicDirector` & `MusicDirectorPlugin`
      (musical clock, vertical intensity stem layering, horizontal bar-quantized section
      transitions, beat-quantized stingers)
    * `AudioPlugin` default-on `physics_occlusion=True` (overridable to `False`)
    * `AudioDesignResource` (`SoundBank` events, RTPCs, `MixerSnapshot` blending) wired into `AudioPlugin`
  - Track W2-4:
    * Studio Timeline authoring helpers (`upsert_keyframe`, `move_keyframe`, `delete_keyframe`)
      + `.flseq` JSON export -> Runtime `SequenceAsset` / `SequencePlayerComponent` / `SequencePlugin`
      (TRS interpolation, camera cut/FOV, float curve, and `SequenceEventsResource` cue markers)
    * Text GPOS Mark-to-Base (`LookupType 4`) anchor positioning + OS `system_font_fallback_dirs`
    * 2D Gamepad UI Focus Navigation (`UiContext.register_focusable_rect` & `focus_move_2d` + D-pad)
"""
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_true

from flint.app.engine_app import AppConfig, EngineApp
from flint.audio.design import (
    GameParameter,
    MixerSnapshot,
    SoundEntry,
    SoundEvent,
)
from flint.audio.music_director import (
    MusicDirectorResource,
    MusicSection,
)
from flint.audio.plugin import (
    AudioDesignResource,
    AudioPlugin,
    AudioSyncStateResource,
)
from flint.audio.server import AudioServer, BUS_SFX
from flint.core.math import Vec3
from flint.input.input_map import InputMap
from flint.platform.input import (
    InputState,
    PAD_DOWN,
    PAD_LEFT,
    PAD_RIGHT,
    PAD_UP,
)
from flint.scene.sequencer import (
    SequenceAsset,
    SequenceEventsResource,
    SequencePlayerComponent,
    SequencePlugin,
)
from flint.scene.transform_hierarchy import LocalTransform, TransformPlugin
from flint.studio.timeline_panel import (
    INTERP_BEZIER,
    INTERP_LINEAR,
    TRACK_CAMERA_CUT,
    TRACK_ENTITY_TRS,
    TRACK_FLOAT_CURVE,
    TimelineKeyframe,
    TimelinePanelState,
)
from flint.text.shaper import (
    FontFallbackChain,
    system_font_fallback_candidates,
    system_font_fallback_dirs,
)
from flint.text.ttf import TrueTypeFont, tag_value
from flint.ui.context import UiContext
from flint.ui.flexbox_dock import RectF


def _put_u16_be(mut buf: List[UInt8], v: Int):
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8(v & 0xFF))


def _put_s16_be(mut buf: List[UInt8], v: Int):
    var u = v & 0xFFFF
    buf.append(UInt8((u >> 8) & 0xFF))
    buf.append(UInt8(u & 0xFF))


def _put_u32_be(mut buf: List[UInt8], v: Int):
    buf.append(UInt8((v >> 24) & 0xFF))
    buf.append(UInt8((v >> 16) & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8(v & 0xFF))


def _make_synthetic_gpos_mark_font(
    base_gid: Int, mark_gid: Int, base_x: Int, base_y: Int, mark_x: Int, mark_y: Int
) -> TrueTypeFont:
    """Builds a minimal `TrueTypeFont` with a valid OpenType GPOS LookupType 4 (`mark`) table."""
    # GPOS table layout (offsets from GPOS start):
    #   0..9   : Header (major=1, minor=0, scriptList=10, featureList=12, lookupList=28)
    #  10..11  : ScriptList (count=0)
    #  12..27  : FeatureList: count=1, record('mark', off=8 -> abs 20); FeatureTable@20: params=0, lookupCount=1, idx=0
    #  28..31  : LookupList: count=1, lookupOff[0]=4 (-> abs 32)
    #  32..39  : LookupTable: type=4 (MarkBasePos), flag=0, subTableCount=1, subOff[0]=8 (-> abs 40)
    #  40..51  : MarkBasePos Format 1: fmt=1, markCov=12(52), baseCov=18(58), classCount=1, markArr=24(64), baseArr=38(78)
    #  52..57  : MarkCoverage Format 1: fmt=1, count=1, gid=mark_gid
    #  58..63  : BaseCoverage Format 1: fmt=1, count=1, gid=base_gid
    #  64..77  : MarkArray: count=1, rec=(class=0, anchorOff=6 -> abs 70); Anchor@70: fmt=1, x=mark_x, y=mark_y
    #  78..89  : BaseArray: count=1, anchorOff=4 (-> abs 82); Anchor@82: fmt=1, x=base_x, y=base_y
    var gpos = List[UInt8]()
    # Header (10 B)
    _put_u16_be(gpos, 1)
    _put_u16_be(gpos, 0)
    _put_u16_be(gpos, 10)
    _put_u16_be(gpos, 12)
    _put_u16_be(gpos, 28)
    # ScriptList @ 10 (2 B)
    _put_u16_be(gpos, 0)
    # FeatureList @ 12 (16 B)
    _put_u16_be(gpos, 1)
    _put_u32_be(gpos, tag_value("mark"))
    _put_u16_be(gpos, 8)
    # FeatureTable @ 20 (6 B) + 2 B pad
    _put_u16_be(gpos, 0)
    _put_u16_be(gpos, 1)
    _put_u16_be(gpos, 0)
    _put_u16_be(gpos, 0)
    # LookupList @ 28 (4 B)
    _put_u16_be(gpos, 1)
    _put_u16_be(gpos, 4)
    # LookupTable @ 32 (8 B)
    _put_u16_be(gpos, 4)  # LookupType 4 = Mark-to-Base
    _put_u16_be(gpos, 0)
    _put_u16_be(gpos, 1)
    _put_u16_be(gpos, 8)
    # MarkBasePos Format 1 @ 40 (12 B)
    _put_u16_be(gpos, 1)
    _put_u16_be(gpos, 12)  # markCoverage -> 52
    _put_u16_be(gpos, 18)  # baseCoverage -> 58
    _put_u16_be(gpos, 1)   # markClassCount = 1
    _put_u16_be(gpos, 24)  # markArray -> 64
    _put_u16_be(gpos, 38)  # baseArray -> 78
    # MarkCoverage @ 52 (6 B)
    _put_u16_be(gpos, 1)
    _put_u16_be(gpos, 1)
    _put_u16_be(gpos, mark_gid)
    # BaseCoverage @ 58 (6 B)
    _put_u16_be(gpos, 1)
    _put_u16_be(gpos, 1)
    _put_u16_be(gpos, base_gid)
    # MarkArray @ 64 (14 B)
    _put_u16_be(gpos, 1)
    _put_u16_be(gpos, 0)   # markClass = 0
    _put_u16_be(gpos, 6)   # anchor offset from MarkArray -> 70
    # Mark Anchor @ 70 (6 B) + 2 B pad
    _put_u16_be(gpos, 1)
    _put_s16_be(gpos, mark_x)
    _put_s16_be(gpos, mark_y)
    _put_u16_be(gpos, 0)
    # BaseArray @ 78 (10 B)
    _put_u16_be(gpos, 1)
    _put_u16_be(gpos, 4)   # anchor offset from BaseArray -> 82
    # Base Anchor @ 82 (6 B)
    _put_u16_be(gpos, 1)
    _put_s16_be(gpos, base_x)
    _put_s16_be(gpos, base_y)

    var font = TrueTypeFont()
    font.data = gpos^
    font.tables[tag_value("GPOS")] = 0
    font.lengths[tag_value("GPOS")] = len(font.data)
    font.valid = True
    font._populate_default_gpos_caches()
    return font^


def _step_music_frames(mut app: EngineApp, count: Int) raises:
    var output = List[Float32]()
    for _ in range(count):
        ref server = app.resources.get_ptr_mut[AudioServer]().value()[]
        var before = server.rt_sample_frame()
        var frames = server.sample_rate // 40
        server.render_offline_quantum(output, frames)
        server.render_offline_quantum(output, frames)
        assert_equal(server.rt_sample_frame() - before, Int64(2 * frames))
        app.step_one_frame(Float32(0.05))


def test_audio_middleware_music_director_and_default_occlusion() raises:
    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    TransformPlugin().build(app)
    AudioPlugin(headless=True).build(app)
    app.startup()
    # The director follows the mixer's sample clock. Drive its quanta from the
    # test after joining the real-time thread started by the normal plugin.
    app.resources.get_ptr_mut[AudioServer]().value()[].stop()
    app.step_one_frame(Float32(0.0))  # Observe any startup samples before playback.

    # 1. Default-on physics acoustic occlusion (still overridable via physics_occlusion=False)
    assert_true(app.resources.has[AudioSyncStateResource]())
    assert_true(app.resources.get_ptr[AudioSyncStateResource]().value()[unsafe_offset=0].physics_occlusion)
    assert_equal(app.resources.get_ptr[AudioSyncStateResource]().value()[unsafe_offset=0].occlusion_every_n, 4)

    var app_no_occ = EngineApp(AppConfig(headless=True, worker_threads=0))
    AudioPlugin(headless=True, physics_occlusion=False).build(app_no_occ)
    assert_true(not app_no_occ.resources.get_ptr[AudioSyncStateResource]().value()[unsafe_offset=0].physics_occlusion)

    # 2. AudioDesignResource (`SoundBank` RTPC + MixerSnapshot blending) wired into AudioPlugin
    assert_true(app.resources.has[AudioDesignResource]())
    var des = app.resources.get_ptr_mut[AudioDesignResource]().value()
    _ = des[unsafe_offset=0].bank.add_parameter(GameParameter("combat_heat", 0.0, 0.0, 1.0, 2.0))
    var snap = MixerSnapshot("underwater")
    snap.set_gain(BUS_SFX, Float32(0.3))
    _ = des[unsafe_offset=0].bank.add_snapshot(snap^)
    assert_true(des[unsafe_offset=0].set_parameter("combat_heat", Float32(1.0)))
    assert_true(des[unsafe_offset=0].activate_snapshot("underwater", Float32(0.2)))

    # 3. Beat-quantized recorded-stem `MusicDirector` wired into AudioPlugin
    assert_true(app.resources.has[MusicDirectorResource]())
    var md_ptr = app.resources.get_ptr_mut[MusicDirectorResource]().value()
    var srv_ptr = app.resources.get_ptr_mut[AudioServer]().value()

    # Load tiny PCM16 buffers as synthetic recorded stems & stinger
    var pcm = List[Int16](length=2048, fill=Int16(500))
    var id_pad = srv_ptr[unsafe_offset=0].register_pcm16_asset(pcm, 1, 48000)
    var id_drums = srv_ptr[unsafe_offset=0].register_pcm16_asset(pcm, 1, 48000)
    var id_boss = srv_ptr[unsafe_offset=0].register_pcm16_asset(pcm, 1, 48000)
    var id_sting = srv_ptr[unsafe_offset=0].register_pcm16_asset(pcm, 1, 48000)

    var sec_explore = MusicSection("Explore", bpm=Float32(120.0), beats_per_bar=4, length_beats=16.0)
    sec_explore.add_stem("AmbientPad", id_pad, min_intensity=Float32(0.0), max_intensity=Float32(0.2))
    sec_explore.add_stem("CombatDrums", id_drums, min_intensity=Float32(0.4), max_intensity=Float32(0.9))
    _ = md_ptr[unsafe_offset=0].director.add_section(sec_explore^)

    var sec_boss = MusicSection("Boss", bpm=Float32(140.0), beats_per_bar=4, length_beats=16.0)
    sec_boss.add_stem("BossFull", id_boss, min_intensity=Float32(0.0), max_intensity=Float32(0.1))
    _ = md_ptr[unsafe_offset=0].director.add_section(sec_boss^)

    assert_true(md_ptr[unsafe_offset=0].director.start_section(srv_ptr[unsafe_offset=0], "Explore"))
    md_ptr[unsafe_offset=0].director.set_intensity(Float32(0.0), immediate=True)

    # Queue bar-quantized transition to "Boss" (at 120 BPM, 1 beat = 0.5s, 1 bar = 4 beats = 2.0s)
    # and a beat-quantized stinger at next beat (beat 1.0 = 0.5s)
    assert_true(md_ptr[unsafe_offset=0].director.request_section("Boss", quantize_beats=Float32(4.0), crossfade_beats=Float32(1.0)))
    var sting_beat = md_ptr[unsafe_offset=0].director.queue_stinger(id_sting, quantize_beats=Float32(1.0), gain=Float32(0.8))
    assert_true(sting_beat >= 1.0)

    # Raise intensity to 1.0 (vertical stem ramp) and step 0.75s (1.5 beats):
    # - stinger should have fired (beat >= 1.0)
    # - section transition should STILL be pending (beat < 4.0)
    # - CombatDrums vertical stem should be rising
    # - SoundBank snapshot blend should have completed (`bus_gain(BUS_SFX) ~ 0.3`)
    md_ptr[unsafe_offset=0].director.set_intensity(Float32(1.0))
    _step_music_frames(app, 15)

    ref md_mid = app.resources.get_ptr[MusicDirectorResource]().value()[unsafe_offset=0].director
    assert_equal(md_mid.stingers_fired, 1)
    assert_equal(md_mid.active_section, 0)  # Still in Explore until bar boundary (beat 4)
    assert_true(md_mid.sections[0].stems[1].current_gain > Float32(0.3))
    assert_true(abs(app.resources.get_ptr[AudioDesignResource]().value()[unsafe_offset=0].bank.bus_gain(BUS_SFX) - Float32(0.3)) < Float32(0.02))

    # Step another 1.5s (total 2.25s = 4.5 beats -> crosses bar boundary beat 4.0!)
    _step_music_frames(app, 30)

    ref md_end = app.resources.get_ptr[MusicDirectorResource]().value()[unsafe_offset=0].director
    assert_equal(md_end.active_section, 1)  # Transitioned cleanly to Boss on bar boundary!
    assert_equal(md_end.section_transitions_completed, 1)
    assert_true(abs(md_end.bpm - Float32(140.0)) < Float32(0.01))
    print("[PASS] test_audio_middleware_music_director_and_default_occlusion")


def test_timeline_authoring_and_runtime_flseq_sequencer() raises:
    # 1. Author a sequence in Studio TimelinePanelState using new upsert/move/delete helpers
    var tl = TimelinePanelState()
    tl.name = "BossIntro"
    tl.duration_sec = Float32(4.0)
    var t_cam = tl.add_track(TRACK_CAMERA_CUT, "MainCam")
    assert_true(tl.upsert_keyframe(t_cam, TimelineKeyframe(0.0, 0.0, 2.0, 10.0, 0.0, 1.0, 0.0, 50.0, INTERP_LINEAR, "CutStart")))
    assert_true(tl.upsert_keyframe(t_cam, TimelineKeyframe(2.0, 0.0, 4.0, 6.0, 0.0, 1.0, 0.0, 40.0, INTERP_LINEAR, "CutMid")))
    assert_true(tl.upsert_keyframe(t_cam, TimelineKeyframe(3.0, 9.0, 9.0, 9.0, 0.0, 0.0, 0.0, 90.0, INTERP_LINEAR, "TempDelete")))
    assert_equal(len(tl.tracks[t_cam].keyframes), 3)
    assert_true(tl.delete_keyframe(t_cam, 2))
    assert_equal(len(tl.tracks[t_cam].keyframes), 2)

    var t_trs = tl.add_track(TRACK_ENTITY_TRS, "HeroMove", target_entity_id=7)
    assert_true(tl.upsert_keyframe(t_trs, TimelineKeyframe(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 52.0, INTERP_LINEAR, "WalkBegin")))
    assert_true(tl.upsert_keyframe(t_trs, TimelineKeyframe(1.0, 10.0, 0.0, 0.0, 2.0, 2.0, 2.0, 52.0, INTERP_LINEAR, "WalkEnd")))
    # Move keyframe 1 from 1.0s -> 2.0s
    var moved_idx = tl.move_keyframe(t_trs, 1, Float32(2.0))
    assert_equal(moved_idx, 1)
    assert_true(abs(tl.tracks[t_trs].keyframes[1].time_sec - Float32(2.0)) < Float32(1e-4))

    var t_curve = tl.add_track(TRACK_FLOAT_CURVE, "BloomIntensity")
    assert_true(tl.upsert_keyframe(t_curve, TimelineKeyframe(0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 52.0, INTERP_LINEAR)))
    assert_true(tl.upsert_keyframe(t_curve, TimelineKeyframe(2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 52.0, INTERP_LINEAR)))

    var flseq_json = tl.to_flseq_json()

    # 2. Load `.flseq` JSON into standalone runtime `SequenceAsset` and play in `EngineApp`
    var seq = SequenceAsset.from_flseq_json(flseq_json)
    assert_equal(seq.name, "BossIntro")
    assert_equal(len(seq.tracks), 3)

    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    TransformPlugin().build(app)
    SequencePlugin().build(app)

    var director_ent = app.world.spawn_empty()
    var hero_ent = app.world.spawn_empty()
    _ = app.world.insert[LocalTransform](hero_ent, LocalTransform(Vec3(0.0, 0.0, 0.0)))

    var player = SequencePlayerComponent(seq^, playing=True, looping=False)
    player.bind_target(7, hero_ent)
    _ = app.world.insert[SequencePlayerComponent](director_ent, player^)

    # Step 1.0 second (midpoint of 0..2s)
    var saw_cut_start = False
    var ev_cursor = 0
    for _ in range(10):
        app.step_one_frame(Float32(0.1))
        var ev_res = app.resources.get_ptr[SequenceEventsResource]().value()
        var batch = ev_res[unsafe_offset=0].events.read_since(ev_cursor)
        for k in range(len(batch)):
            if batch[k].label == "CutStart":
                saw_cut_start = True

    var hero_lt = app.world.get_ptr[LocalTransform](hero_ent).value()[unsafe_offset=0]
    assert_true(abs(hero_lt.translation.x - Float32(5.0)) < Float32(0.05))
    assert_true(abs(hero_lt.scale.x - Float32(1.5)) < Float32(0.05))

    ref sp = app.world.get_ptr[SequencePlayerComponent](director_ent).value()[unsafe_offset=0]
    assert_true(sp.has_camera)
    assert_true(abs(sp.cam_eye.z - Float32(8.0)) < Float32(0.05))
    assert_true(abs(sp.cam_fov_deg - Float32(45.0)) < Float32(0.05))
    assert_true(abs(sp.get_curve("BloomIntensity") - Float32(0.6)) < Float32(0.05))
    assert_true(saw_cut_start)
    print("[PASS] test_timeline_authoring_and_runtime_flseq_sequencer")


def test_text_gpos_mark_positioning_and_os_font_fallback() raises:
    # 1. OpenType GPOS LookupType 4 Mark-to-Base anchor calculation
    var f = _make_synthetic_gpos_mark_font(
        base_gid=42, mark_gid=301, base_x=280, base_y=720, mark_x=110, mark_y=520
    )
    assert_equal(len(f.mark_lookups), 1)
    var hit = f.mark_base_offset(42, 301)
    assert_true(hit[0])
    assert_true(abs(hit[1] - Float32(170.0)) < Float32(0.01))  # 280 - 110
    assert_true(abs(hit[2] - Float32(200.0)) < Float32(0.01))  # 720 - 520

    var miss = f.mark_base_offset(42, 999)
    assert_true(not miss[0])

    # 2. Cross-platform OS font fallback discovery
    var dirs = system_font_fallback_dirs()
    assert_true(len(dirs) >= 1)
    var cands = system_font_fallback_candidates()
    assert_true(len(cands) >= 1)
    var chain = FontFallbackChain()
    _ = chain.load_system_fallbacks(max_fonts=2)
    print("[PASS] test_text_gpos_mark_positioning_and_os_font_fallback (dirs=", len(dirs), ", loaded=", chain.count(), ")")


def test_ui_2d_gamepad_focus_navigation() raises:
    var ui = UiContext()
    var inp = InputState()
    var imap = InputMap()

    var id_tl = UInt64(101)
    var id_tr = UInt64(102)
    var id_bl = UInt64(103)
    var id_br = UInt64(104)

    # Frame 1: Register 2x2 button grid; focus starts on Top-Left (101), press PAD_RIGHT -> 102
    inp.pads[0].set_control(PAD_RIGHT, True)
    ui.begin_frame(inp, 1280.0, 720.0, 1.0 / 60.0, imap)
    ui.register_focusable_rect(id_tl, RectF(100.0, 100.0, 120.0, 40.0))
    ui.register_focusable_rect(id_tr, RectF(300.0, 100.0, 120.0, 40.0))
    ui.register_focusable_rect(id_bl, RectF(100.0, 220.0, 120.0, 40.0))
    ui.register_focusable_rect(id_br, RectF(300.0, 220.0, 120.0, 40.0))
    ui.end_frame()
    assert_equal(ui.focused_id, id_tr)

    # Frame 2: Press PAD_DOWN from Top-Right (102) -> Bottom-Right (104) (skipping Bottom-Left!)
    inp.begin_frame()
    inp.pads[0].set_control(PAD_RIGHT, False)
    inp.pads[0].set_control(PAD_DOWN, True)
    ui.begin_frame(inp, 1280.0, 720.0, 1.0 / 60.0, imap)
    ui.register_focusable_rect(id_tl, RectF(100.0, 100.0, 120.0, 40.0))
    ui.register_focusable_rect(id_tr, RectF(300.0, 100.0, 120.0, 40.0))
    ui.register_focusable_rect(id_bl, RectF(100.0, 220.0, 120.0, 40.0))
    ui.register_focusable_rect(id_br, RectF(300.0, 220.0, 120.0, 40.0))
    ui.end_frame()
    assert_equal(ui.focused_id, id_br)

    # Frame 3: Press PAD_LEFT from Bottom-Right (104) -> Bottom-Left (103)
    inp.begin_frame()
    inp.pads[0].set_control(PAD_DOWN, False)
    inp.pads[0].set_control(PAD_LEFT, True)
    ui.begin_frame(inp, 1280.0, 720.0, 1.0 / 60.0, imap)
    ui.register_focusable_rect(id_tl, RectF(100.0, 100.0, 120.0, 40.0))
    ui.register_focusable_rect(id_tr, RectF(300.0, 100.0, 120.0, 40.0))
    ui.register_focusable_rect(id_bl, RectF(100.0, 220.0, 120.0, 40.0))
    ui.register_focusable_rect(id_br, RectF(300.0, 220.0, 120.0, 40.0))
    ui.end_frame()
    assert_equal(ui.focused_id, id_bl)

    # Frame 4: Press PAD_UP from Bottom-Left (103) -> Top-Left (101)
    inp.begin_frame()
    inp.pads[0].set_control(PAD_LEFT, False)
    inp.pads[0].set_control(PAD_UP, True)
    ui.begin_frame(inp, 1280.0, 720.0, 1.0 / 60.0, imap)
    ui.register_focusable_rect(id_tl, RectF(100.0, 100.0, 120.0, 40.0))
    ui.register_focusable_rect(id_tr, RectF(300.0, 100.0, 120.0, 40.0))
    ui.register_focusable_rect(id_bl, RectF(100.0, 220.0, 120.0, 40.0))
    ui.register_focusable_rect(id_br, RectF(300.0, 220.0, 120.0, 40.0))
    ui.end_frame()
    assert_equal(ui.focused_id, id_tl)
    print("[PASS] test_ui_2d_gamepad_focus_navigation")


def main() raises:
    test_audio_middleware_music_director_and_default_occlusion()
    test_timeline_authoring_and_runtime_flseq_sequencer()
    test_text_gpos_mark_positioning_and_os_font_fallback()
    test_ui_2d_gamepad_focus_navigation()
    print("=== ALL WAVE 2 TRACKS 3 & 4 TESTS PASSED ===")
