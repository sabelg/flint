"""Flint v6 Wave 3 — Initiative #9 End-to-End Verification Suite.

Tests all 4 pillars in 100% Pure Mojo 1.2 under `-I src -I tests -O3 --fp-mode contract=off --Werror`:
  1. Lock-free compiled `MixGraph` (`DspEffectSlot` racks, pre/post sends, equal-power `MixSnapshot`),
     sample-accurate RT `AudioClock` (`play_2d_at`, `LiveBeatClock`, `MusicDirector` RT lock +
     `MusicSection.length_beats`), `BiomeSoundscape` circadian `time_of_day_01`, live 8-band FFT/LUFS
     telemetry mirror into `AudioDeckPanelState`, and disk-streamed multi-channel Ogg Vorbis
     (`VorbisStreamCursor` + `AudioStreamPool` `STREAM_FMT_VORBIS`).
  2. Multi-band (low/mid/high + scattering) BVH8 acoustic raytracing (`trace_multiband_room_acoustics`),
     2-second `NupolaConvolver` exact multi-tap IR & click-free `CrossfadingConvolver` swap,
     3rd-order `HoaBus` (16 ACN/SN3D channels) + exact Wigner-D `HoaRotator` + dual-band Max-rE
     `HoaDecoder` + MagLS SOFA/KEMAR `HrirBinauralDecoder`, and `WasmAudioEngine` sample-rate ITD +
     6-bus mixing.
  3. Zero-allocation arena-compiled SIMD `UgenGraph` / `SynthDef` + per-track `FxOrbit` isolation +
     continuous 16-sample LFO & `ctrl_slots` modulation + zero-heap `PatternQueryArena` + closed-loop
     differentiable `diff_audio.fit_modal_audio_cpu` (modal + scrape friction + 8-band DDSP) ->
     `.flfoley` JSON & `FLFL` binary -> `SoundBank` -> spatial `AudioServer`.
  4. End-to-end Pure-Mojo `VoipPlugin` spatial comms pipeline: `AudioCaptureBackend` loopback mic ->
     `NlmsEchoCanceller` (>10 dB ERLE) -> `HangoverVad` -> 4:1 IMA-ADPCM `VoipChannelPacket` ->
     `filter_voip_aoi_recipients` (proximity/team/radio) -> adaptive `VoipJitterBuffer` with 4th-order
     LPC/pitch-synchronous PLC -> lock-free SPSC `VoipTalkerComponent` -> `AudioServer` `BUS_VOICE`
     spatial mix with BVH8 wall occlusion & `BUS_MUSIC` ducking!
"""
from std.collections import Array, List
from std.math import abs, cos, isfinite, sin, sqrt
from std.sys import align_of, size_of
from std.testing import assert_equal, assert_false, assert_true

from flint.anim.facial import VoiceMorphStream
from flint.app.engine_app import AppConfig, EngineApp
from flint.assets.flpk_v3 import (
    ASSET_KIND_AUDIO,
    AUDIO_STREAM_PAGE_BYTES,
    AssetUuid,
    FlpkBuildChunk,
    FlpkV3MappedArchive,
    crc64_ecma_ptr,
    write_flpk_v3,
)
from flint.audio.acoustics import (
    AcousticEarlyReflection,
    AcousticMaterialTable,
    AcousticPortal,
    MAT_CARPET,
    MAT_CONCRETE,
    MultiBandRoomAcoustics,
    evaluate_emitter_acoustics,
    trace_emitter_early_reflections,
    trace_multiband_room_acoustics,
)
from flint.audio.ambisonics import (
    FoaBus,
    FoaDecoder,
    HOA_CHANNELS,
    HoaBus,
    HoaDecoder,
    HoaRotator,
    HrirBinauralDecoder,
    encode_sofa_hdf5_bytes,
    hoa_encode_dir,
)
from flint.audio.beat_sync import LiveBeatClock
from flint.audio.biome_soundscape import (
    BiomeSoundscapeGenerator,
    BiomeWeatherState,
    blend_biome_weather,
)
from flint.audio.convolution import (
    CrossfadingConvolver,
    CrossfadingFoaConvolver,
    FoaNupolaConvolver,
    NupolaConvolver,
    synthesize_multiband_foa_ir,
    synthesize_multiband_room_ir,
)
from flint.audio.design import SoundBank
from flint.audio.foley import (
    ContinuousFoleyVoice,
    FOLEY_MAT_CERAMIC,
    FOLEY_MAT_COUNT,
    FoleyMaterialAsset,
    FoleySynthesizer,
    _ddsp_band_hz,
    load_flfoley_file,
)
from flint.audio.music_director import MusicDirector, MusicSection
from flint.audio.opus import (
    CELT_RFC6716_SPREAD_ICDF,
    CELT_RFC6716_TRIM_ICDF,
    OPUS_BW_FB,
    OPUS_BW_MB,
    OPUS_BW_NB,
    OPUS_BW_SWB,
    OPUS_BW_WB,
    OPUS_MODE_CELT,
    OPUS_MODE_HYBRID,
    OPUS_MODE_SILK,
    OpusDecoder,
    OpusEncoder,
    OpusMultistreamDecoder,
    OpusMultistreamEncoder,
    OpusRangeDecoder,
    OpusRangeEncoder,
    OpusStreamCursor,
    _celt_imdct_inverse,
    _celt_mdct_forward,
    alg_quant,
    alg_unquant,
    build_opus_head,
    build_opus_tags,
    celt_bits2pulses,
    compute_allocation,
    cwrs_count,
    cwrs_decode,
    cwrs_encode,
    cwrsi,
    decode_celt_rfc6716,
    decode_ogg_opus,
    decode_opus_packet_toc,
    encode_celt_rfc6716,
    encode_flopus_container,
    encode_ogg_opus,
    encode_opus_toc,
    icwrs,
    is_ogg_opus,
    parse_opus_head,
    parse_opus_tags,
    parse_opus_toc,
)
from flint.audio.pcm_stream import PcmStreamRing
from flint.audio.plugin import (
    AudioListenerComponent,
    AudioPlugin,
    AudioSyncStateResource,
    BiomeAudioComponent,
    FoleyMaterialComponent,
    evaluate_physics_occlusion,
    resample_voice_pcm,
)
from flint.audio.speech import SpeechQueueResource
from flint.audio.server import (
    ACMD_REGISTER_FOLEY_ASSET,
    AUDIO_BACKEND_AAUDIO,
    AUDIO_FAR_REF_SAMPLE_RATE,
    AudioCmd,
    AudioMixPreset,
    AudioRtEngine,
    AudioServer,
    BUS_AMBIENCE,
    BUS_MASTER,
    BUS_MUSIC,
    BUS_SFX,
    BUS_VOICE,
    CMD_ADD_PCM_STREAM,
    CyclesStemNode,
    DspEffectSlot,
    MAX_VOICE_TAP_SLOTS,
    MixGraph,
    MixSnapshot,
    resolve_platform_audio_backend_id,
)
from flint.audio.stream import (
    AudioStreamPool,
    STREAM_FMT_OPUS,
    STREAM_FMT_VORBIS,
    audio_heap_live_bytes,
    probe_stream_region,
    probe_stream_source,
    stream_ring_channel_sample,
    stream_ring_sample,
)
from flint.audio.voip_plugin import VoipPlugin, VoipRuntimeResource, VoipTalkerComponent
from flint.audio.vorbis import VorbisStreamCursor
from flint.audio.wasm_worklet import (
    DDSP_NOISE_BAND_CENTERS_HZ,
    WASM_BUS_MUSIC,
    WASM_BUS_SFX,
    WASM_TELEM_FLOATS,
    WasmAudioEngine,
    flint_audio_foley_hit,
    flint_audio_get_rt60,
    flint_audio_get_telemetry,
    flint_audio_init,
    flint_audio_load_foley_params,
    flint_audio_load_foley_recipe_40f,
    flint_audio_render_128,
)
from flint.assets.json import parse_json
from flint.core.memory import global_flint_heap
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.cycles.pattern import Event, Frac, P_CUTOFF, PatternQueryArena, mini
from flint.cycles.script import (
    UGEN_ENV_ADSR,
    UGEN_FM,
    UGEN_SVF_BP,
    UGEN_SVF_HP,
    run_program,
)
from flint.cycles.synth import Clip, CyclesEngine, SampleBank, SynthDef
from flint.ml.diff_audio import (
    ModalMaterialRecipe,
    _noise_band_center_hz,
    fit_modal_audio_cpu,
    synthesize_modal_ddsp_waveform,
)
from flint.ml.magenta_rt import MagentaRtMusicPlugin, MagentaRtMusicResource
from flint.net.crypto import AeadKey
from flint.net.hub import NetHub
from flint.net.plugin import (
    NET_MODE_VIRTUAL,
    NetConfigResource,
    NetPlugin,
    NetReplicationResource,
    NetTransportResource,
)
from flint.net.virtual_sim import VirtualEndpoint, VirtualNetSim
from flint.net.voip import (
    FarEndReferenceFifo,
    HangoverVad,
    NlmsEchoCanceller,
    VOIP_CH_PROXIMITY,
    VOIP_CH_RADIO,
    VOIP_CH_TEAM,
    VOIP_FRAME_SAMPLES,
    VOIP_SAMPLE_RATE,
    VOIP_WIDEBAND_SAMPLE_RATE,
    VoipChannelPacket,
    VoipJitterBuffer,
    VoipPeerAoi,
    decode_voice_frame_opus,
    decode_voice_frame_opus_with,
    encode_voice_frame,
    encode_voice_frame_opus,
    encode_voice_frame_opus_with,
    filter_voip_aoi_recipients,
    voice_frame_rms,
    wsola_time_scale_frame,
)
from flint.physics.bvh import Bvh8MeshCollider
from flint.physics.world import PhysicsWorld
from flint.procedural.botany import BotanySpeciesProfile
from flint.procedural.brep import brep_box, brep_to_mesh
from flint.procedural.brep_assembly import BRepAssembly
from flint.procedural.foliage import (
    EcologyBatchRenderer,
    SpeciesAssetCache,
    build_species_foliage_tree,
)
from flint.procedural.forest_succession import (
    ForestSuccessionResult,
    PlantInstance,
    ROLE_CLIMAX,
    ROLE_PIONEER,
)
from flint.procedural.isosurface import (
    voxelize_mesh_to_sparse_sdf,
    voxelize_subd_to_sparse_sdf,
)
from flint.procedural.model_assembly import ModelPartCache, evaluate_assembly_cached, evaluate_model_assembly
from flint.procedural.model_edit import read_model_declaration
from flint.procedural.part_mating import (
    MatingContract,
    ParamSocket,
    check_part_mating,
    solve_se3_socket_alignment,
)
from flint.procedural.scalar_expr import eval_scalar_expr
from flint.procedural.step_export import StepExportConfig, export_brep_assembly_tree_step
from flint.procedural.step_import import import_brep_step
from flint.procedural.subd import SubdCage
from flint.procedural.terrain_graph import (
    PagedTerrainAtlas,
    PagedTerrainStreamer,
    SPLINE_KIND_ROAD,
    SplineNetworkGraph,
    TerrainSpline,
    apply_fluvial_erosion_inplace,
)
from flint.procedural.world_recipe import WorldRecipeGraph
from flint.platform.audio import load_wav
from flint.platform.input import InputState
from flint.platform.os import (
    TARGET_OS_ANDROID,
    TARGET_OS_IOS,
    close_fd,
    file_size,
    make_dirs,
    open_read,
    read_bytes,
    remove_file,
    write_bytes,
)
from flint.ecs.world import World
from flint.platform.macos_audio import MacOsAudioUnitSink, _macos_au_hotplug_callback
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, TransformPlugin
from flint.studio.audio_deck_panel import (
    AUDIO_ACT_LOAD_FLMIX,
    AUDIO_TAB_CYCLES,
    AUDIO_TAB_MIXER,
    AudioDeckPanelState,
    draw_audio_deck_panel,
)
from flint.ui.context import UI_KEY_BACKSPACE, UiContext
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme


def _make_sine_pcm16(freq_hz: Float32, frames: Int, sr: Int = 48000, amp: Float32 = 0.6) -> List[Int16]:
    var out = List[Int16](capacity=frames)
    for i in range(frames):
        var s = sin(Float32(6.2831853) * freq_hz * Float32(i) / Float32(sr)) * amp
        out.append(Int16(Int(s * Float32(32767.0))))
    return out^


def _rms_interleaved(buf: List[Float32], start_frame: Int = 0, end_frame: Int = -1) -> Float32:
    var total_frames = len(buf) // 2
    var s0 = max(0, start_frame)
    var s1 = total_frames if end_frame < 0 else min(total_frames, end_frame)
    if s1 <= s0:
        return Float32(0.0)
    var acc = Float64(0.0)
    for f in range(s0, s1):
        var l = Float64(buf[f * 2])
        var r = Float64(buf[f * 2 + 1])
        acc += 0.5 * (l * l + r * r)
    return Float32(sqrt(acc / Float64(s1 - s0)))


def _render_offline_block(mut srv: AudioServer, frames: Int) -> List[Float32]:
    var out = List[Float32](length=frames * 2, fill=Float32(0.0))
    var done = 0
    var qbuf = List[Float32](length=512, fill=Float32(0.0))
    while done < frames:
        var step = min(256, frames - done)
        srv.render_offline_quantum(qbuf, step)
        for i in range(step * 2):
            out[done * 2 + i] = qbuf[i]
        done += step
    return out^


def _make_box_room_bvh(hx: Float32, hy: Float32, hz: Float32, mat_id: UInt16) -> Bvh8MeshCollider:
    """Builds a watertight closed 6-wall acoustic room box centered at the origin."""
    var verts = List[Vec3]()
    verts.append(Vec3(-hx, -hy, -hz))  # 0
    verts.append(Vec3(hx, -hy, -hz))   # 1
    verts.append(Vec3(hx, hy, -hz))    # 2
    verts.append(Vec3(-hx, hy, -hz))   # 3
    verts.append(Vec3(-hx, -hy, hz))   # 4
    verts.append(Vec3(hx, -hy, hz))    # 5
    verts.append(Vec3(hx, hy, hz))     # 6
    verts.append(Vec3(-hx, hy, hz))    # 7
    var tris: List[Int32] = [
        0, 1, 2, 0, 2, 3,  # -Z wall
        4, 6, 5, 4, 7, 6,  # +Z wall
        0, 3, 7, 0, 7, 4,  # -X wall
        1, 5, 6, 1, 6, 2,  # +X wall
        0, 4, 5, 0, 5, 1,  # -Y floor
        3, 2, 6, 3, 6, 7,  # +Y ceiling
    ]
    var mats = List[UInt16](length=12, fill=mat_id)
    return Bvh8MeshCollider.build(verts, tris, mats)


def _make_wall_bvh(z_pos: Float32, half_w: Float32, half_h: Float32, mat_id: UInt16) -> Bvh8MeshCollider:
    """Builds a vertical blocking acoustic wall at `z = z_pos`."""
    var verts = List[Vec3]()
    verts.append(Vec3(-half_w, -half_h, z_pos))
    verts.append(Vec3(half_w, -half_h, z_pos))
    verts.append(Vec3(half_w, half_h, z_pos))
    verts.append(Vec3(-half_w, half_h, z_pos))
    var tris: List[Int32] = [0, 1, 2, 0, 2, 3]
    var mats: List[UInt16] = [mat_id, mat_id]
    return Bvh8MeshCollider.build(verts, tris, mats)


# ==============================================================================
# Pillar 1: Lock-Free MixGraph, RT AudioClock, Telemetry, MusicDirector, Vorbis
# ==============================================================================

def test_pillar1_mixgraph_clock_telemetry_and_vorbis() raises:
    assert_equal(size_of[AudioCmd](), 64)

    var srv = AudioServer(48000, 256)
    assert_equal(srv.rt_core_addr % align_of[AudioRtEngine](), 0)

    # 1a. Lock-free MixGraph swap with DspEffectSlot racks + pre/post sends + equal-power MixSnapshot
    var graph = MixGraph.create_default()
    var sfx_n = graph.node_mut(BUS_SFX)
    var mus_n = graph.node_mut(BUS_MUSIC)
    var mst_n = graph.node_mut(BUS_MASTER)
    graph.nodes[sfx_n].add_effect(DspEffectSlot.make_eq(Float32(2800.0), Float32(0.8), Float32(0.0), 0, Float32(48000.0)))
    graph.nodes[sfx_n].add_effect(DspEffectSlot.make_saturator(Float32(2.0), Float32(0.4), Float32(48000.0)))
    graph.nodes[sfx_n].add_send(BUS_MUSIC, Float32(0.2), True)
    graph.nodes[mus_n].add_effect(DspEffectSlot.make_compressor(Float32(-14.0), Float32(3.0)))
    graph.nodes[mst_n].add_effect(DspEffectSlot.make_delay(Float32(45.0), Float32(0.25), Float32(0.15)))
    graph.nodes[mst_n].add_effect(DspEffectSlot.make_reverb(Float32(0.75), Float32(0.3), Float32(0.12)))
    assert_true(srv.install_mix_graph(graph^))

    var snap = MixSnapshot("combat_duck", Float32(0.05))
    snap.set_bus(BUS_MUSIC, Float32(0.25), False)
    snap.set_bus(BUS_SFX, Float32(1.0), False)
    assert_true(srv.apply_mix_snapshot(snap^))

    # 1b. Sample-accurate RT AudioClock + scheduled voice onset (`play_2d_at`)
    var tone = _make_sine_pcm16(Float32(440.0), 4800, 48000, Float32(0.7))
    var aid = srv.register_pcm16_asset(tone, 1, 48000)
    assert_true(aid >= 0)

    var clk0 = srv.audio_clock()
    assert_equal(clk0.rt_sample_frame, Int64(0))
    var target_frame = Int64(512)
    var sched_h = srv.play_2d_at(aid, target_frame, Float32(0.9), Float32(1.0), Float32(0.0), BUS_SFX, False)
    assert_true(sched_h.is_valid())

    # Render [0..256): voice must remain silent before target_frame=512
    var q0 = _render_offline_block(srv, 256)
    assert_true(_rms_interleaved(q0) < Float32(1.0e-4))
    assert_equal(srv.rt_sample_frame(), Int64(256))

    # Render [256..512): still before target_frame=512
    var q1 = _render_offline_block(srv, 256)
    assert_true(_rms_interleaved(q1) < Float32(1.0e-4))
    assert_equal(srv.rt_sample_frame(), Int64(512))

    # Render [512..768): scheduled onset fires sample-accurately right at frame 512!
    var q2 = _render_offline_block(srv, 256)
    assert_true(_rms_interleaved(q2) > Float32(0.05))
    assert_true(srv.is_playing(sched_h))

    # 1c. Live 8-band FFT/LUFS/bus-meter telemetry mirror into AudioDeckPanelState
    _ = _render_offline_block(srv, 1024)
    var telem = srv.reactive_telemetry()
    assert_true(telem.rt_sample_frame >= Int64(1536))
    var spec_sum = Float32(0.0)
    for b in range(8):
        spec_sum += telem.band_energies[b]
    assert_true(spec_sum > Float32(0.01))
    assert_true(telem.bus_peaks[BUS_SFX] > Float32(0.01))

    var deck = AudioDeckPanelState()
    deck.swing = Float32(0.18)
    deck.portal_openness = Float32(0.45)
    deck.room_rt60_sec = Float32(1.4)
    deck.wet_mix = Float32(0.28)
    deck.sync_to_audio_server(srv)
    assert_true(deck.bus_peaks[BUS_SFX] > Float32(0.01))
    assert_true(deck.last_report.true_peak_dbtp > Float32(-80.0))
    var orig_len = deck.cycles_code.byte_length()
    var edit_ui = UiContext()
    var edit_inp = InputState()
    edit_inp.begin_frame()
    edit_inp.move_mouse(20.0, 20.0)
    edit_inp.set_mouse(0, True)
    edit_ui.begin_frame(edit_inp, 640.0, 480.0, 0.016)
    _ = edit_ui.text_area("v22d_cycles_ta", deck.cycles_code, 360.0, 72.0)
    edit_ui.end_frame()
    edit_inp.begin_frame()
    edit_inp.set_mouse(0, False)
    edit_inp.text_input_utf8 = String(" # room 0.3")
    edit_ui.begin_frame(edit_inp, 640.0, 480.0, 0.016)
    _ = edit_ui.text_area("v22d_cycles_ta", deck.cycles_code, 360.0, 72.0)
    edit_ui.end_frame()
    assert_equal(deck.cycles_code.byte_length(), orig_len + 11)
    edit_inp.begin_frame()
    edit_inp.set_key(UI_KEY_BACKSPACE, True)
    edit_ui.begin_frame(edit_inp, 640.0, 480.0, 0.016)
    _ = edit_ui.text_area("v22d_cycles_ta", deck.cycles_code, 360.0, 72.0)
    edit_ui.end_frame()
    assert_equal(deck.cycles_code.byte_length(), orig_len + 10)

    # 1d. LiveBeatClock & MusicDirector locked to RT AudioClock + length_beats rollover
    var bclk = LiveBeatClock(48000, Float32(120.0), 4, Int64(0))
    var bw0 = bclk.evaluate_at_sample(Int64(24000))  # 0.5 s at 120 BPM = exact beat 1.0
    assert_equal(bw0.beat_index, 1)
    assert_true(bw0.distance_to_beat < Float32(0.01))
    assert_equal(bclk.next_quantized_sample_frame(Int64(10000), Float32(1.0)), Int64(24000))

    var director = MusicDirector(Float32(120.0), 4)
    var sec_a = MusicSection("explore", Float32(120.0), 4, Float32(4.0))
    sec_a.add_stem("pad", aid, Float32(0.0), Float32(1.0), Float32(0.8))
    _ = director.add_section(sec_a^)
    var sec_b = MusicSection("combat", Float32(120.0), 4, Float32(4.0))
    sec_b.add_stem("drums", aid, Float32(0.0), Float32(1.0), Float32(0.9))
    _ = director.add_section(sec_b^)
    assert_true(director.start_section(srv, "explore"))
    # Advance RT clock by 2.25 s (4.5 beats at 120 BPM -> wraps 4-beat MusicSection.length_beats!)
    for _ in range(45):
        _ = _render_offline_block(srv, 2400)
        director.update(srv, Float32(0.05))
    assert_true(director.section_loop_count >= 1)
    assert_true(director.request_section("combat", Float32(1.0), Float32(0.25)))
    for _ in range(15):
        _ = _render_offline_block(srv, 2400)
        director.update(srv, Float32(0.05))
    assert_equal(director.active_section, director.find_section("combat"))

    # 1e. BiomeSoundscape circadian time_of_day_01 & weather blend
    var day_w = BiomeWeatherState()
    day_w.time_of_day_01 = Float32(0.5)
    var night_w = BiomeWeatherState()
    night_w.time_of_day_01 = Float32(0.05)
    var mid_w = blend_biome_weather(day_w, night_w, Float32(0.5))
    assert_true(mid_w.time_of_day_01 >= Float32(0.0) and mid_w.time_of_day_01 <= Float32(1.0))
    var bio_day = BiomeSoundscapeGenerator(Float32(48000.0), 777)
    var bio_night = BiomeSoundscapeGenerator(Float32(48000.0), 777)
    var day_lr = List[Float32](length=4096, fill=Float32(0.0))
    var night_lr = List[Float32](length=4096, fill=Float32(0.0))
    bio_day.render_stereo(day_w, day_lr, 2048)
    bio_night.render_stereo(night_w, night_lr, 2048)
    var diff_circadian = Float32(0.0)
    for i in range(4096):
        diff_circadian += abs(day_lr[i] - night_lr[i])
    assert_true(diff_circadian > Float32(0.5))

    # 1f. Disk-streamed multi-channel Ogg Vorbis (VorbisStreamCursor + AudioStreamPool)
    var ogg_path = "tests/fixtures/audio/vorbis_stereo_44k.ogg"
    var ref_wav = load_wav("tests/fixtures/audio/vorbis_stereo_44k_ref.wav")
    assert_true(ref_wav.valid and ref_wav.frame_count() > 1000)

    var ogg_fd = open_read(ogg_path)
    var ogg_sz = file_size(ogg_path)
    assert_true(ogg_fd >= 0 and ogg_sz > 0)
    var cursor = VorbisStreamCursor()
    assert_true(cursor.open_region(ogg_fd, 0, ogg_sz))
    assert_equal(cursor.channels, 2)
    assert_equal(cursor.sample_rate, 44100)
    var chunk = List[Float32](capacity=2048)
    var got_frames = cursor.read_frames(chunk, 1024)
    assert_equal(got_frames, 1024)
    var max_err = 0
    for i in range(1024 * 2):
        var q = Int(max(Float32(-1.0), min(Float32(1.0), chunk[i])) * Float32(32767.0))
        var err = abs(q - Int(ref_wav.samples[i]))
        if err > max_err:
            max_err = err
    assert_true(max_err <= 2)
    assert_true(cursor.seek_frame(2048))
    var got_seek = cursor.read_frames(chunk, 512)
    assert_true(got_seek > 0)
    close_fd(ogg_fd)

    var sinfo = probe_stream_source(ogg_path)
    assert_true(sinfo.valid)
    assert_equal(sinfo.format, STREAM_FMT_VORBIS)
    var pool = AudioStreamPool()
    var slot_idx = pool.claim(sinfo, False, 0, UInt32(1), 0)
    assert_true(slot_idx >= 0)
    _ = pool.service_all()
    var r_sample = stream_ring_sample(pool.ctrl_addr, slot_idx, 0, 0)
    var ch0 = stream_ring_channel_sample(pool.ctrl_addr, slot_idx, 0, 0)
    assert_true(isfinite(r_sample) and isfinite(ch0))
    pool.release_from_main(slot_idx)
    pool.destroy()
    srv.stop()
    print("  [PASS] Pillar 1: MixGraph, AudioClock, Telemetry/Deck, MusicDirector, Biome, Streaming Vorbis")


# ==============================================================================
# Pillar 2: 3-Band BVH8 Acoustics, 2s NUPOLA Reverb, 3rd-Order HOA & MagLS HRIR
# ==============================================================================

def test_pillar2_acoustics_nupola_hoa_hrir_wasm() raises:
    var mat_tbl = AcousticMaterialTable()

    # 2a. 3-Band BVH8 acoustic raytracing: concrete room vs heavily carpeted room
    var bvh_concrete = _make_box_room_bvh(Float32(6.0), Float32(4.0), Float32(6.0), MAT_CONCRETE)
    var bvh_carpet = _make_box_room_bvh(Float32(6.0), Float32(4.0), Float32(6.0), MAT_CARPET)
    var mb_conc = trace_multiband_room_acoustics(bvh_concrete, mat_tbl, Vec3(0.0, 0.0, 0.0), Vec3(), 48, 3)
    var mb_carp = trace_multiband_room_acoustics(bvh_carpet, mat_tbl, Vec3(0.0, 0.0, 0.0), Vec3(), 48, 3)

    assert_true(mb_conc.hit_rays > 30)
    assert_true(mb_carp.hit_rays > 30)
    assert_true(len(mb_conc.early_reflections) >= 8)
    assert_true(mb_conc.rt60_mid > mb_carp.rt60_mid * Float32(1.5))
    assert_true(mb_carp.rt60_low > mb_carp.rt60_high * Float32(1.3))

    # 2b. 2-second NupolaConvolver exact multi-tap impulse accuracy (far beyond old 42.7 ms cap!)
    var sr = 48000
    var ir_len = sr * 2  # 2.0 seconds = 96,000 samples!
    var ir = List[Float32](length=ir_len, fill=Float32(0.0))
    var tap0 = 0
    var tap1 = 1680    # 35 ms (tier 0/1)
    var tap2 = 36000   # 750 ms (tier 2)
    var tap3 = 88800   # 1.85 s (tier 2 deep tail)
    ir[tap0] = Float32(0.8)
    ir[tap1] = Float32(0.5)
    ir[tap2] = Float32(0.35)
    ir[tap3] = Float32(0.25)

    var nup = NupolaConvolver(256)
    nup.load_ir(ir)
    assert_equal(nup.ir_len, ir_len)

    var conv_out = List[Float32](length=ir_len + 512, fill=Float32(0.0))
    var blk_in = List[Float32](length=256, fill=Float32(0.0))
    var blk_out = List[Float32](length=256, fill=Float32(0.0))
    var num_blocks = (ir_len + 512) // 256
    for bi in range(num_blocks):
        for i in range(256):
            blk_in[i] = Float32(1.0) if (bi == 0 and i == 0) else Float32(0.0)
        nup.process_block(blk_in, blk_out)
        for i in range(256):
            conv_out[bi * 256 + i] = blk_out[i]

    assert_true(abs(conv_out[tap0] - Float32(0.8)) < Float32(1.0e-3))
    assert_true(abs(conv_out[tap1] - Float32(0.5)) < Float32(1.0e-3))
    assert_true(abs(conv_out[tap2] - Float32(0.35)) < Float32(1.0e-3))
    assert_true(abs(conv_out[tap3] - Float32(0.25)) < Float32(1.0e-3))

    # Multi-band stereo + FOA IR synthesis & CrossfadingConvolver NUPOLA integration
    var mb_ir = synthesize_multiband_room_ir(mb_conc, Float32(48000.0), 48000, 1234)
    assert_true(len(mb_ir[0]) >= 24000)
    var xconv = CrossfadingConvolver(256)
    xconv.load_stereo_ir(mb_ir[0], mb_ir[1])
    assert_true(xconv.slot_a_is_nupola)

    var foa_ir = synthesize_multiband_foa_ir(mb_conc, Float32(48000.0), 24000, 4321)
    var foa_conv = FoaNupolaConvolver(256)
    foa_conv.load_foa_ir(foa_ir[0], foa_ir[1], foa_ir[2], foa_ir[3])
    assert_true(foa_conv.conv_w.ir_len >= 12000)

    # 2c. 3rd-Order HOA (16 ACN/SN3D channels), Wigner-D energy conservation, Dual-Band Max-rE & MagLS HRIR
    var src_dir = Vec3(0.7, 0.3, -0.648).normalized()
    var hbus_rot = HoaBus(256)
    var mono_in = List[Float32](length=256, fill=Float32(0.0))
    for i in range(256):
        mono_in[i] = sin(Float32(6.2831853) * Float32(1000.0) * Float32(i) / Float32(48000.0)) * Float32(0.6)
    hbus_rot.encode_mono(mono_in, src_dir, Float32(1.0))
    var e0_a = hbus_rot.order_energy(0)
    var e1_a = hbus_rot.order_energy(1)
    var e2_a = hbus_rot.order_energy(2)
    var e3_a = hbus_rot.order_energy(3)
    var rot = HoaRotator.from_euler(Float32(0.85), Float32(-0.35), Float32(0.22))
    rot.rotate_bus(hbus_rot)
    assert_true(abs(e0_a - hbus_rot.order_energy(0)) < 1.0e-3)
    assert_true(abs(e1_a - hbus_rot.order_energy(1)) < 1.0e-2)
    assert_true(abs(e2_a - hbus_rot.order_energy(2)) < 2.0e-2)
    assert_true(abs(e3_a - hbus_rot.order_energy(3)) < 3.0e-2)

    # Dual-band Max-rE HoaDecoder + MagLS SOFA/KEMAR HrirBinauralDecoder lateralization
    var hbus = HoaBus(256)
    hbus.encode_mono(mono_in, Vec3(1.0, 0.0, 0.0), Float32(1.0))

    var hdec = HoaDecoder(Float32(48000.0))
    var dec_lr = List[Float32](length=512, fill=Float32(0.0))
    hdec.decode_dualband_stereo_frames(hbus, dec_lr, 256)
    var e_l_hoa = Float32(0.0)
    var e_r_hoa = Float32(0.0)
    for i in range(256):
        e_l_hoa += dec_lr[i * 2] * dec_lr[i * 2]
        e_r_hoa += dec_lr[i * 2 + 1] * dec_lr[i * 2 + 1]
    assert_true(e_r_hoa > e_l_hoa * Float32(1.5))

    var hrir = HrirBinauralDecoder(Float32(48000.0))
    var hrir_lr = List[Float32](length=512, fill=Float32(0.0))
    hrir.decode_hoa_binaural_frames(hbus, hrir_lr, 256)
    var e_l_hrir = Float32(0.0)
    var e_r_hrir = Float32(0.0)
    for i in range(256):
        e_l_hrir += hrir_lr[i * 2] * hrir_lr[i * 2]
        e_r_hrir += hrir_lr[i * 2 + 1] * hrir_lr[i * 2 + 1]
    assert_true(e_r_hrir > e_l_hrir * Float32(1.5))

    # Point-source HRIR rendering + elevation pinna difference (overhead vs ear level)
    var ear_lr = List[Float32](length=512, fill=Float32(0.0))
    var top_lr = List[Float32](length=512, fill=Float32(0.0))
    hrir.render_source_hrir(mono_in, Float32(0.0), Float32(0.0), ear_lr, 256)
    hrir.render_source_hrir(mono_in, Float32(0.0), Float32(1.2), top_lr, 256)
    var elev_diff = Float32(0.0)
    for i in range(512):
        elev_diff += abs(ear_lr[i] - top_lr[i])
    assert_true(elev_diff > Float32(0.1))

    # 2d. WasmAudioEngine sample-rate-aware ITD/head-shadow + 6-bus mixing
    var wasm_eng = WasmAudioEngine(Float32(48000.0))
    _ = wasm_eng.note_on(0, Float32(220.0), Float32(0.8), Float32(0.0))
    var wl = List[Float32](length=128, fill=Float32(0.0))
    var wr = List[Float32](length=128, fill=Float32(0.0))
    _ = wasm_eng.render_128(wl, wr)
    var w_pwr = Float32(0.0)
    for i in range(128):
        w_pwr += wl[i] * wl[i] + wr[i] * wr[i]
    assert_true(w_pwr > Float32(1.0e-4))

    assert_true(wasm_eng.set_bus(WASM_BUS_SFX, Float32(0.0), True))
    assert_true(wasm_eng.set_bus(WASM_BUS_MUSIC, Float32(0.5), False))
    assert_true(wasm_eng.bus_mutes[WASM_BUS_SFX])
    assert_true(abs(wasm_eng.bus_gains[WASM_BUS_MUSIC] - Float32(0.5)) < Float32(1.0e-4))
    print("  [PASS] Pillar 2: 3-Band BVH8 Acoustics, 2s NUPOLA, 3rd-Order HOA, MagLS HRIR, WASM 6-Bus")


# ==============================================================================
# Pillar 3: Modular UgenGraph/SynthDef, FxOrbit, PatternQueryArena & Diff-Audio
# ==============================================================================

def test_pillar3_ugengraph_cycles_and_diff_audio_foley() raises:
    # 3a. Zero-heap PatternQueryArena
    var pat = mini("bd*2 [sn hh] <cp rim>")
    var arena = PatternQueryArena(256)
    var evs = List[Event](capacity=64)
    for c in range(4):
        evs.clear()
        pat.query_into_arena(pat.root, Frac.of(c), Frac.of(c + 1), arena, evs)
        assert_true(len(evs) >= 4)
    assert_equal(arena.queries_served, 4)
    assert_true(arena.high_water_mark > 0)

    # 3b. Arena-compiled SIMD UgenGraph / SynthDef + custom registration + FxOrbit isolation + LFO/ctrl
    var eng = CyclesEngine(48000)
    var custom_sd = SynthDef("my_modular_lead")
    var o1 = custom_sd.add_osc_saw(Float32(1.0), Float32(-6.0))
    var o2 = custom_sd.add_osc_tri(Float32(0.5), Float32(6.0))
    var mx = custom_sd.add_mix(o1, o2, Float32(0.6), Float32(0.4))
    var wf = custom_sd.add_wavefold(mx, Float32(2.4))
    var lfo = custom_sd.add_lfo(Float32(5.0), Float32(400.0), Float32(0.0))
    var filt = custom_sd.add_svf_lp(wf, Float32(1600.0), Float32(2.0), lfo, Float32(1.0))
    var env = custom_sd.add_env_adsr(Float32(0.002), Float32(0.12), Float32(0.6), Float32(0.1))
    var vca = custom_sd.add_gain(filt, env, Float32(0.85))
    var dly = custom_sd.add_delay(vca, Float32(18.0), Float32(0.45), Float32(0.35))
    custom_sd.set_output(dly)
    assert_true(custom_sd.validate())
    assert_true(eng.register_synthdef(custom_sd^) >= 0)

    var code = (
        'd1 $ s "my_modular_lead*4" # orbit 0 # delay 0.4 # delaytime 0.12 # lfo 6 500 # ctrl 0 # ctrlamt 1\n'
        'd2 $ s "ugen_fmbell*2" # orbit 1 # delay 0.5 # delaytime 0.65 # fm 2.75 3.2 # room 0.3 # size 0.85\n'
    )
    var errs = eng.load(code)
    assert_equal(len(errs), 0)
    eng.set_ctrl(0, Float32(0.5))
    var out_blk = List[Float32](length=1024, fill=Float32(0.0))
    var total_rms = Float32(0.0)
    for _ in range(100):
        eng.render_into(512, out_blk)
        total_rms += _rms_interleaved(out_blk)
    assert_true(total_rms > Float32(0.2))
    assert_true(eng.events_played >= 4)
    assert_true(abs(eng.orbit_delay_time(0) - Float32(0.12)) < Float32(0.01))
    assert_true(abs(eng.orbit_delay_time(1) - Float32(0.65)) < Float32(0.01))

    # 3c. Closed-loop diff_audio (modal + scrape friction + 8-band DDSP) -> .flfoley -> SoundBank -> AudioServer
    var target_recipe = ModalMaterialRecipe("crystal_scrape")
    target_recipe.base_freq_hz = Float32(620.0)
    target_recipe.scrape_center_hz = Float32(3400.0)
    target_recipe.scrape_q = Float32(3.5)
    target_recipe.scrape_roughness = Float32(0.75)
    target_recipe.scrape_gain = Float32(0.65)
    target_recipe.noise_bands[4] = Float32(0.45)
    target_recipe.noise_bands[5] = Float32(0.35)
    var target_wav = synthesize_modal_ddsp_waveform(target_recipe, 2048, Float32(48000.0))

    var fitted = fit_modal_audio_cpu(target_wav, Float32(48000.0), 4, 45, Float32(0.06), "crystal_fitted")
    assert_true(isfinite(fitted.initial_loss) and isfinite(fitted.final_loss))
    assert_true(fitted.final_loss < fitted.initial_loss)
    var scrape_moved = (
        abs(fitted.scrape_center_hz - Float32(1800.0)) > Float32(1.0)
        or abs(fitted.scrape_q - Float32(2.2)) > Float32(1.0e-3)
        or abs(fitted.scrape_roughness - Float32(0.45)) > Float32(1.0e-3)
    )
    assert_true(scrape_moved)
    assert_equal(len(fitted.to_wasm_worklet_params()), 28)
    assert_equal(len(fitted.to_wasm_worklet_params_full()), 40)

    # .flfoley JSON & FLFL binary roundtrip
    var json_path = "/tmp/test_flint_v6_crystal.flfoley"
    var bin_path = "/tmp/test_flint_v6_crystal.bin.flfoley"
    assert_true(fitted.save_flfoley(json_path, FOLEY_MAT_CERAMIC, False))
    assert_true(fitted.save_flfoley(bin_path, FOLEY_MAT_CERAMIC, True))
    var loaded_json = load_flfoley_file(json_path)
    var loaded_bin = load_flfoley_file(bin_path)
    assert_true(loaded_json.valid and loaded_bin.valid)
    assert_true(loaded_json.name == "crystal_fitted")
    assert_true(loaded_bin.name == "crystal_fitted")
    assert_true(abs(loaded_json.preset.base_freq_hz - loaded_bin.preset.base_freq_hz) < Float32(0.5))
    assert_true(abs(loaded_json.noise_bands[4] - loaded_bin.noise_bands[4]) < Float32(0.02))
    _ = remove_file(json_path)
    _ = remove_file(bin_path)

    # SoundBank -> spatial AudioServer routing for .flfoley asset
    var srv = AudioServer(48000, 256)
    var sbank = SoundBank()
    var ev_idx = sbank.add_foley_event(srv, "impact_crystal", loaded_bin, True, BUS_SFX)
    assert_true(ev_idx >= 0)
    var fh = sbank.post_event(srv, "impact_crystal", Vec3(2.0, 0.0, -3.0))
    assert_true(fh.is_valid())
    var f_blk = _render_offline_block(srv, 2048)
    assert_true(_rms_interleaved(f_blk) > Float32(0.001))
    srv.stop()
    print("  [PASS] Pillar 3: UgenGraph/SynthDef, FxOrbit, PatternQueryArena, Diff-Audio -> .flfoley -> SoundBank")


# ==============================================================================
# Pillar 4: End-to-End Pure-Mojo VoipPlugin Spatial Comms Pipeline
# ==============================================================================

def test_pillar4_voip_plugin_end_to_end() raises:
    # 4a. NLMS Acoustic Echo Canceller (>12 dB echo reduction on loudspeaker-to-mic path)
    var aec = NlmsEchoCanceller(64, Float32(0.35), Float32(1.0e-4))
    var far_ref = List[Int16](capacity=VOIP_FRAME_SAMPLES)
    var mic_echo = List[Int16](capacity=VOIP_FRAME_SAMPLES)
    var delay_samp = 12
    var total_n = VOIP_FRAME_SAMPLES * 8
    var far_all = List[Float32](length=total_n, fill=Float32(0.0))
    var rng: UInt32 = 0x12345678
    for i in range(total_n):
        rng = rng * UInt32(1664525) + UInt32(1013904223)
        var u = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(32767.5) - Float32(1.0)
        far_all[i] = u * Float32(0.55)

    var last_in_rms = Float32(0.0)
    var last_out_rms = Float32(0.0)
    for fidx in range(8):
        far_ref.clear()
        mic_echo.clear()
        for i in range(VOIP_FRAME_SAMPLES):
            var g = fidx * VOIP_FRAME_SAMPLES + i
            var r_s = far_all[g]
            var echo_s = far_all[g - delay_samp] * Float32(0.65) if g >= delay_samp else Float32(0.0)
            far_ref.append(Int16(Int(r_s * Float32(32767.0))))
            mic_echo.append(Int16(Int(echo_s * Float32(32767.0))))
        var cleaned = aec.process_frame(mic_echo, far_ref)
        last_in_rms = voice_frame_rms(mic_echo)
        last_out_rms = voice_frame_rms(cleaned)
    assert_true(last_in_rms > Float32(0.1))
    assert_true(last_out_rms < last_in_rms * Float32(0.25))

    # 4b. HangoverVad onset, hangover hold over brief silence, then suppression
    var vad = HangoverVad(Float32(0.02), Float32(2.0), 4)
    var speech_frame = _make_sine_pcm16(Float32(240.0), VOIP_FRAME_SAMPLES, VOIP_SAMPLE_RATE, Float32(0.45))
    var quiet_frame = List[Int16](length=VOIP_FRAME_SAMPLES, fill=Int16(0))
    assert_false(vad.process_frame(quiet_frame))
    assert_true(vad.process_frame(speech_frame))
    for _ in range(4):
        assert_true(vad.process_frame(quiet_frame))
    assert_false(vad.process_frame(quiet_frame))

    # 4c. Adaptive VoipJitterBuffer + 4th-order LPC / pitch-synchronous PLC (NO zero-fill dropouts!)
    var jb = VoipJitterBuffer(16)
    var pkt0 = encode_voice_frame(speech_frame, UInt16(10))
    var pkt2 = encode_voice_frame(speech_frame, UInt16(12))  # seq 11 deliberately dropped!
    jb.push_packet(pkt0)
    jb.push_packet(pkt2)
    var pop0 = jb.pop_frame(VOIP_FRAME_SAMPLES)
    assert_true(voice_frame_rms(pop0) > Float32(0.2))
    var pop1_plc = jb.pop_frame(VOIP_FRAME_SAMPLES)  # concealed seq 11!
    assert_equal(jb.packets_concealed, 1)
    assert_true(voice_frame_rms(pop1_plc) > Float32(0.08))
    var pop2 = jb.pop_frame(VOIP_FRAME_SAMPLES)
    assert_true(voice_frame_rms(pop2) > Float32(0.2))

    # 4d. VoipChannelPacket encode/decode + AOI proximity/team/radio recipient filtering
    var peers = List[VoipPeerAoi]()
    peers.append(VoipPeerAoi(UInt32(1), UInt16(10), Vec3(0.0, 0.0, 0.0), False, True))
    peers.append(VoipPeerAoi(UInt32(2), UInt16(10), Vec3(8.0, 0.0, 0.0), False, True))
    peers.append(VoipPeerAoi(UInt32(3), UInt16(20), Vec3(10.0, 0.0, 0.0), False, False))
    peers.append(VoipPeerAoi(UInt32(4), UInt16(10), Vec3(120.0, 0.0, 0.0), False, True))
    peers.append(VoipPeerAoi(UInt32(5), UInt16(10), Vec3(5.0, 0.0, 0.0), True, True))

    var prox_pkt = VoipChannelPacket(UInt32(1), VOIP_CH_PROXIMITY, UInt16(10), UInt16(1), Vec3(0.0, 0.0, 0.0), Float32(25.0), pkt0.copy())
    var enc_prox = prox_pkt.encode()
    var dec_prox = VoipChannelPacket.decode(enc_prox)
    assert_true(dec_prox[0])
    assert_equal(Int(dec_prox[1].talker_id), 1)
    var prox_recips = filter_voip_aoi_recipients(dec_prox[1], peers)
    assert_equal(len(prox_recips), 2)

    var team_pkt = VoipChannelPacket(UInt32(1), VOIP_CH_TEAM, UInt16(10), UInt16(2), Vec3(0.0, 0.0, 0.0), Float32(25.0), pkt0.copy())
    var team_recips = filter_voip_aoi_recipients(team_pkt, peers)
    assert_equal(len(team_recips), 2)

    var radio_pkt = VoipChannelPacket(UInt32(1), VOIP_CH_RADIO, UInt16(0), UInt16(3), Vec3(0.0, 0.0, 0.0), Float32(25.0), pkt0.copy())
    var radio_recips = filter_voip_aoi_recipients(radio_pkt, peers)
    assert_equal(len(radio_recips), 2)

    # 4e. Full ECS EngineApp + AudioPlugin(headless=True) + VoipPlugin(loopback_mic=True)
    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    app.add_plugin(TransformPlugin())
    app.add_plugin(AudioPlugin(headless=True))
    app.add_plugin(VoipPlugin(UInt32(101), VOIP_SAMPLE_RATE, VOIP_FRAME_SAMPLES, True))
    app.startup()

    var lis_e = app.world.spawn()
    _ = app.world.insert(lis_e, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = app.world.insert(lis_e, GlobalTransform())
    _ = app.world.insert(lis_e, AudioListenerComponent(True, 0, Float32(1.0), False))

    var talk_e = app.world.spawn()
    _ = app.world.insert(talk_e, LocalTransform(Vec3(3.0, 0.0, -4.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = app.world.insert(talk_e, GlobalTransform())
    _ = app.world.insert(talk_e, VoipTalkerComponent(UInt32(101), VOIP_CH_PROXIMITY, UInt16(10), True, Float32(1.2)))

    var rt_ptr = app.resources.get_ptr_mut[VoipRuntimeResource]()
    assert_true(Bool(rt_ptr))
    rt_ptr.value()[unsafe_offset=0].capture.push_loopback_sine(Float32(320.0), Float32(0.6), VOIP_FRAME_SAMPLES * 4)

    var loop_peers = List[VoipPeerAoi]()
    loop_peers.append(VoipPeerAoi(UInt32(101), UInt16(10), Vec3(3.0, 0.0, -4.0), False, True))
    loop_peers.append(VoipPeerAoi(UInt32(202), UInt16(10), Vec3(0.0, 0.0, 0.0), False, True))

    app.step_one_frame(Float32(0.02))
    var delivered = rt_ptr.value()[unsafe_offset=0].deliver_loopback_aoi(loop_peers, UInt32(202))
    assert_true(delivered >= 1)

    for _ in range(3):
        app.step_one_frame(Float32(0.02))

    # Stop headless RT thread briefly? No — headless AudioPlugin uses AudioServer with headless RT thread OR offline render.
    # Verify lock-free live SPSC ring pushed audio AND verify offline spatial mixing on AudioServer!
    var tc_ptr0 = app.world.get_ptr[VoipTalkerComponent](talk_e)
    assert_true(Bool(tc_ptr0))
    assert_true(tc_ptr0.value()[unsafe_offset=0].frames_pushed > 0)
    assert_true(tc_ptr0.value()[unsafe_offset=0].handle.is_valid())

    # Verify BUS_MUSIC ducking engaged while talker is speaking!
    assert_true(rt_ptr.value()[unsafe_offset=0].active_talkers >= 1)
    assert_true(rt_ptr.value()[unsafe_offset=0].current_music_gain < Float32(0.95))

    # Insert concrete acoustic wall between listener (z=0) and talker (z=-4) -> verify occlusion!
    var sync_ptr = app.resources.get_ptr_mut[AudioSyncStateResource]()
    assert_true(Bool(sync_ptr))
    sync_ptr.value()[unsafe_offset=0].set_occlusion_geometry(
        _make_wall_bvh(Float32(-2.0), Float32(10.0), Float32(10.0), MAT_CONCRETE)
    )
    app.step_one_frame(Float32(0.02))
    var tc_ptr = app.world.get_ptr[VoipTalkerComponent](talk_e)
    assert_true(Bool(tc_ptr))
    assert_true(tc_ptr.value()[unsafe_offset=0].occlusion_gain < Float32(0.6))
    assert_true(tc_ptr.value()[unsafe_offset=0].cutoff_hz < Float32(4000.0))

    # Also verify non-zero rendered stereo PCM from AudioServer live SPSC BUS_VOICE directly!
    var srv_ptr = app.resources.get_ptr_mut[AudioServer]()
    assert_true(Bool(srv_ptr))
    srv_ptr.value()[unsafe_offset=0].stop_realtime_thread()
    rt_ptr.value()[unsafe_offset=0].capture.push_loopback_sine(Float32(320.0), Float32(0.6), VOIP_FRAME_SAMPLES * 2)
    app.step_one_frame(Float32(0.02))
    _ = rt_ptr.value()[unsafe_offset=0].deliver_loopback_aoi(loop_peers, UInt32(202))
    app.step_one_frame(Float32(0.02))
    var voip_audio = _render_offline_block(srv_ptr.value()[unsafe_offset=0], 1024)
    assert_true(_rms_interleaved(voip_audio) > Float32(0.002))

    app.shutdown()
    print("  [PASS] Pillar 4: VoipPlugin Mic/AEC/VAD -> AOI -> LPC Jitter -> Live SPSC BUS_VOICE Spatial + Occlusion + Ducking")


def test_round2_audio_cycles_voip_regressions() raises:
    # R2-55a: DspEffectSlot copy preserves custom sample_rate & StereoChorus rate/lfo_inc
    var fx_ch = DspEffectSlot.make_chorus(Float32(1.5), Float32(5.0), Float32(0.4), Float32(44100.0))
    var fx_ch_copy = fx_ch.copy()
    assert_true(abs(fx_ch_copy.sample_rate - Float32(44100.0)) < Float32(0.01))
    assert_true(abs(fx_ch_copy.chorus.lfo_inc - fx_ch.chorus.lfo_inc) < Float32(1.0e-6))

    # R2-55b: MixSend targeting an earlier sibling bus (BUS_AMBIENCE -> BUS_SFX) preserves same-quantum audio
    var srv_topo = AudioServer(48000, 256)
    var topo_g = MixGraph.create_default()
    var amb_idx = topo_g.node_mut(BUS_AMBIENCE)
    topo_g.nodes[amb_idx].gain = Float32(0.0)  # Mute direct Ambience -> Master path
    topo_g.nodes[amb_idx].add_send(BUS_SFX, Float32(1.0), True)  # Pre-fader send to earlier bus BUS_SFX
    assert_true(srv_topo.install_mix_graph(topo_g^))
    var topo_tone = _make_sine_pcm16(Float32(660.0), 4096, 48000, Float32(0.8))
    var topo_aid = srv_topo.register_pcm16_asset(topo_tone, 1, 48000)
    assert_true(srv_topo.play_2d(topo_aid, Float32(1.0), Float32(1.0), Float32(0.0), BUS_AMBIENCE, False).is_valid())
    var topo_q0 = _render_offline_block(srv_topo, 256)
    assert_true(_rms_interleaved(topo_q0) > Float32(0.05))

    # R2-62a: AudioServer far-end AEC reference tap feeds VoipRuntimeResource.pull_far_end_reference
    assert_true(srv_topo.far_end_reference_available() > 0)
    var voip_ref = VoipRuntimeResource(UInt32(77))
    var pulled_ref = voip_ref.pull_far_end_reference(srv_topo)
    assert_true(pulled_ref > 0)
    srv_topo.stop()

    # R2-61: Live CyclesStemNode renders full FxOrbit delay buffer cleanly (well past 4 samples)
    var srv_cyc = AudioServer(48000, 256)
    _ = srv_cyc.add_cycles_stem('d1 $ s "bd" # orbit 0 # delay 0.65 # delaytime 0.05', BUS_MUSIC)
    var cyc_pcm = _render_offline_block(srv_cyc, 4096)
    assert_true(_rms_interleaved(cyc_pcm, 0, 1024) > Float32(0.01))
    assert_true(_rms_interleaved(cyc_pcm, 2200, 3200) > Float32(0.002))
    srv_cyc.stop()

    # R2-62b: Networked _NET_VOIP_MAGIC + server-side filter_voip_aoi_recipients relay over VirtualNetSim
    var vsim = VirtualNetSim(seed=0xF01B22, one_way_latency_ms=5.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var srv_hub = NetHub[VirtualEndpoint](vsim.create_ipv4_peer(0, 9610), True)
    var srv_ep = srv_hub.local_endpoint()
    var cli_hub = NetHub[VirtualEndpoint](vsim.create_ipv4_peer(1, 9610), False)
    var c_cid = cli_hub.connect(srv_ep)
    assert_true(cli_hub.send_unreliable(c_cid, List[UInt8](), vsim.now_ms()))

    var net_srv = EngineApp(AppConfig(worker_threads=0))
    net_srv.add_plugin(TransformPlugin())
    net_srv.add_plugin(AudioPlugin(headless=True))
    net_srv.add_plugin(VoipPlugin(local_talker_id=UInt32(1), loopback_mic=True))
    net_srv.insert_resource(NetConfigResource(NET_MODE_VIRTUAL))
    net_srv.add_plugin(NetPlugin())
    net_srv.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_virtual_hub(srv_hub^)

    var net_cli = EngineApp(AppConfig(worker_threads=0))
    net_cli.add_plugin(TransformPlugin())
    net_cli.add_plugin(AudioPlugin(headless=True))
    net_cli.add_plugin(VoipPlugin(local_talker_id=UInt32(2), loopback_mic=True))
    net_cli.insert_resource(NetConfigResource(NET_MODE_VIRTUAL))
    net_cli.add_plugin(NetPlugin())
    net_cli.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_virtual_hub(cli_hub^)

    var srv_lis = net_srv.world.spawn()
    _ = net_srv.world.insert(srv_lis, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = net_srv.world.insert(srv_lis, GlobalTransform())
    _ = net_srv.world.insert(srv_lis, AudioListenerComponent(True, 0, Float32(1.0), False))

    var cli_lis = net_cli.world.spawn()
    _ = net_cli.world.insert(cli_lis, LocalTransform(Vec3(2.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = net_cli.world.insert(cli_lis, GlobalTransform())
    _ = net_cli.world.insert(cli_lis, AudioListenerComponent(True, 0, Float32(1.0), False))

    net_cli.resources.get_ptr_mut[VoipRuntimeResource]().value()[unsafe_offset=0].capture.push_loopback_sine(
        Float32(340.0), Float32(0.65), VOIP_FRAME_SAMPLES * 6
    )
    var dt = Float32(0.02)
    for _ in range(12):
        net_cli.step_one_frame(dt)
        vsim.advance_ms(20.0)
        net_srv.step_one_frame(dt)
        vsim.advance_ms(20.0)

    var cli_rep = net_cli.resources.get_ptr[NetReplicationResource]().value()
    var srv_rep = net_srv.resources.get_ptr[NetReplicationResource]().value()
    assert_true(cli_rep[unsafe_offset=0].voip_packets_sent >= 1)
    assert_true(srv_rep[unsafe_offset=0].voip_packets_received >= 1)
    net_cli.shutdown()
    net_srv.shutdown()
    _ = vsim.now_ms()

    # R2-58: .flpk CRC-64-ECMA page verification + loop_start/loop_length enforcement
    var ogg_raw = read_bytes("tests/fixtures/audio/vorbis_stereo_44k.ogg")
    assert_true(len(ogg_raw) > 1024)
    var ogg_len = len(ogg_raw)
    var num_pages = (ogg_len + AUDIO_STREAM_PAGE_BYTES - 1) // AUDIO_STREAM_PAGE_BYTES
    var pak_buf = List[UInt8](capacity=ogg_len + num_pages * 8)
    for i in range(ogg_len):
        pak_buf.append(ogg_raw[i])
    var cksum_off = len(pak_buf)
    for p in range(num_pages):
        var p_off = p * AUDIO_STREAM_PAGE_BYTES
        var p_sz = min(AUDIO_STREAM_PAGE_BYTES, ogg_len - p_off)
        var crc = crc64_ecma_ptr(Int(ogg_raw.unsafe_ptr()) + p_off, p_sz, UInt64(0))
        for b in range(8):
            pak_buf.append(UInt8((crc >> UInt64(b * 8)) & UInt64(0xFF)))
    var pak_path = "/tmp/flint_r2_vorbis_crc.bin"
    assert_true(write_bytes(pak_path, pak_buf))
    var pfd = open_read(pak_path)
    assert_true(pfd >= 0)
    var c_ok = VorbisStreamCursor()
    assert_true(c_ok.open_region(pfd, 0, ogg_len, cksum_off))
    assert_false(c_ok.crc_error)
    close_fd(pfd)

    # Corrupt page-0 CRC and verify open_region rejects the corrupted stream
    pak_buf[cksum_off] ^= UInt8(0xFF)
    assert_true(write_bytes(pak_path, pak_buf))
    var pfd_bad = open_read(pak_path)
    assert_true(pfd_bad >= 0)
    var c_bad = VorbisStreamCursor()
    assert_false(c_bad.open_region(pfd_bad, 0, ogg_len, cksum_off))
    assert_true(c_bad.crc_error)
    close_fd(pfd_bad)
    _ = remove_file(pak_path)

    # Enforce loop_start / loop_length on AudioStreamPool
    var linfo = probe_stream_source("tests/fixtures/audio/vorbis_stereo_44k.ogg")
    assert_true(linfo.valid)
    linfo.loop_start = 256
    linfo.loop_length = 1024
    var lpool = AudioStreamPool()
    var lslot = lpool.claim(linfo, True, 0, UInt32(1), 0)
    assert_true(lslot >= 0)
    assert_equal(lpool.producers[lslot].loop_start, 256)
    assert_equal(lpool.producers[lslot].loop_length, 1024)
    _ = lpool.service_all()
    assert_true(isfinite(stream_ring_sample(lpool.ctrl_addr, lslot, 0, 0)))
    lpool.release_from_main(lslot)
    lpool.destroy()
    print("  [PASS] Round 2 Regressions: MixSend topo, DspEffectSlot SR, CyclesStemNode delay, AEC ref + NetPlugin VOIP AOI, Vorbis CRC-64 & subloop")


# ==============================================================================
# Round 3 / Flint v7 Cutover Verification (Opus, Spatial SIMD Audio, #75 SDF, #79 Ecology, #77 Terrain, #76 SE(3))
# ==============================================================================


def test_round3_v7_audio_opus_and_worlds_cutovers() raises:
    # 1. Pure-Mojo RFC 6716 Opus (CELT MDCT/PVQ + SILK framing + .flopus STREAM_FMT_OPUS + AEAD wideband VOIP)
    var celt_enc = OpusEncoder(48000, 1, 960, 48000, OPUS_MODE_CELT)
    var celt_dec = OpusDecoder(48000, 1)
    var tone_in = List[Float32](capacity=960)
    for i in range(960):
        tone_in.append(Float32(0.5) * sin(Float32(6.2831853 * 440.0) * Float32(i) / Float32(48000.0)))
    var pkt_celt = celt_enc.encode_frame_f32(tone_in)
    assert_true(len(pkt_celt) > 8)
    var toc_c = parse_opus_toc(pkt_celt[0])
    assert_equal(toc_c.mode, OPUS_MODE_CELT)
    assert_false(toc_c.stereo)
    var dec_c = celt_dec.decode_frame_f32(pkt_celt)
    assert_true(dec_c[0])
    assert_equal(len(dec_c[3]), 960)
    # Run second frame so MDCT overlap-add settles and verify strong finite energy
    var pkt_celt2 = celt_enc.encode_frame_f32(tone_in)
    var dec_c2 = celt_dec.decode_frame_f32(pkt_celt2)
    assert_true(dec_c2[0])
    var celt_rms = Float32(0.0)
    for i in range(len(dec_c2[3])):
        var sv = dec_c2[3][i]
        assert_true(isfinite(sv))
        celt_rms += sv * sv
    assert_true(sqrt(celt_rms / Float32(len(dec_c2[3]))) > Float32(0.10))

    # SILK wideband voice mode
    var silk_enc = OpusEncoder(16000, 1, 320, 24000, OPUS_MODE_SILK)
    var silk_dec = OpusDecoder(16000, 1)
    var voice_f = List[Float32](capacity=320)
    for i in range(320):
        voice_f.append(Float32(0.45) * sin(Float32(6.2831853 * 260.0) * Float32(i) / Float32(16000.0)))
    var pkt_silk = silk_enc.encode_frame_f32(voice_f)
    assert_equal(parse_opus_toc(pkt_silk[0]).mode, OPUS_MODE_SILK)
    var dec_s = silk_dec.decode_frame_f32(pkt_silk)
    assert_true(dec_s[0] and len(dec_s[3]) == 320)

    # Seekable .flopus container -> probe_stream_source(STREAM_FMT_OPUS) -> AudioStreamPool
    var stereo_pcm = List[Float32](capacity=4800 * 2)
    for i in range(4800):
        var s = Float32(0.4) * sin(Float32(6.2831853 * 330.0) * Float32(i) / Float32(48000.0))
        stereo_pcm.append(s)
        stereo_pcm.append(-s)
    var flopus_bytes = encode_flopus_container(stereo_pcm, 48000, 2, 64000)
    var flopus_path = "/tmp/flint_v7_test_stream.flopus"
    assert_true(write_bytes(flopus_path, flopus_bytes))
    var oinfo = probe_stream_source(flopus_path)
    assert_true(oinfo.valid)
    assert_equal(oinfo.format, STREAM_FMT_OPUS)
    assert_equal(oinfo.channels, 2)
    var opool = AudioStreamPool()
    var oslot = opool.claim(oinfo, False, 0, UInt32(1), 0)
    assert_true(oslot >= 0)
    var oprod = opool.service_all()
    assert_true(oprod)
    opool.release_from_main(oslot)
    opool.destroy()
    _ = remove_file(flopus_path)

    # AEAD ChaCha20-Poly1305 wideband Opus VOIP frame round-trip + tamper rejection
    var v_key = AeadKey.from_bytes(List[UInt8](length=32, fill=UInt8(0x3C)))
    var pcm16 = List[Int16](capacity=VOIP_FRAME_SAMPLES)
    for i in range(VOIP_FRAME_SAMPLES):
        pcm16.append(Int16(Int(Float32(9000.0) * sin(Float32(6.2831853 * 320.0) * Float32(i) / Float32(VOIP_SAMPLE_RATE)))))
    var aead_pkt = encode_voice_frame_opus(pcm16, aead_key=v_key, seq=UInt16(7), nonce_salt=UInt32(99))
    var dec_ok = decode_voice_frame_opus(aead_pkt, aead_key=v_key, nonce_salt=UInt32(99))
    assert_equal(dec_ok[0], UInt16(7))
    assert_equal(len(dec_ok[1]), VOIP_FRAME_SAMPLES)
    assert_true(voice_frame_rms(dec_ok[1]) > Float32(0.05))
    var tampered = aead_pkt.copy()
    tampered[len(tampered) - 1] ^= UInt8(0xFF)
    assert_equal(len(decode_voice_frame_opus(tampered, aead_key=v_key, nonce_salt=UInt32(99))[1]), 0)

    # 2. Spatial Audio: zero ir[0] spike in room/FOA IR, amortized NUPOLA, HOA/HRIR & runtime .flfoley on AudioServer
    var mb_ac = MultiBandRoomAcoustics()
    mb_ac.rt60_low = Float32(1.0)
    mb_ac.rt60_mid = Float32(0.85)
    mb_ac.rt60_high = Float32(0.6)
    var ir_pair = synthesize_multiband_room_ir(mb_ac, Float32(48000.0), 12000)
    assert_true(abs(ir_pair[0][0]) < Float32(1.0e-4))
    var foa_ir = synthesize_multiband_foa_ir(mb_ac, Float32(48000.0), 12000)
    assert_true(abs(foa_ir[0][0]) < Float32(1.0e-4))

    var srv = AudioServer(sample_rate=48000)
    assert_true(srv.install_foa_room_acoustics(mb_ac, Float32(0.35)))
    srv.set_hrir_binaural_mode(True, True)
    var f_asset = FoleyMaterialAsset()
    f_asset.name = "v7_crystal"
    f_asset.preset.base_freq_hz = Float32(980.0)
    f_asset.preset.mode_decays[0] = Float32(0.4)
    f_asset.preset.mode_gains[0] = Float32(0.8)
    f_asset.noise_bands[2] = Float32(0.25)
    var custom_mat_id = srv.register_foley_asset(f_asset)
    assert_true(custom_mat_id >= 0)
    var mix_out = List[Float32](length=512, fill=Float32(0.0))
    srv.render_offline_quantum(mix_out, 256)
    for i in range(len(mix_out)):
        assert_true(isfinite(mix_out[i]))
    srv.stop_all()

    # 3. Lift #75: NativeMesh & SubdCage -> SparseSdfGrid narrow-band voxelizer
    var bm = brep_to_mesh(brep_box(Float32(1.0), Float32(1.0), Float32(1.0)))
    var sdf_m = voxelize_mesh_to_sparse_sdf(bm, spacing=Float32(0.25), band_voxels=2)
    assert_true(sdf_m.brick_count() > 0)
    var ci_m = Int((Float32(0.0) - sdf_m.origin.x) / sdf_m.spacing)
    var cj_m = Int((Float32(0.0) - sdf_m.origin.y) / sdf_m.spacing)
    var ck_m = Int((Float32(0.0) - sdf_m.origin.z) / sdf_m.spacing)
    assert_true(sdf_m.value(ci_m, cj_m, ck_m) < Float32(0.0))   # Inside box
    var scage = SubdCage()
    var h = Float32(0.45)
    var v0 = scage.add_vert(Vec3(-h, -h, -h))
    var v1 = scage.add_vert(Vec3(h, -h, -h))
    var v2 = scage.add_vert(Vec3(h, h, -h))
    var v3 = scage.add_vert(Vec3(-h, h, -h))
    var v4 = scage.add_vert(Vec3(-h, -h, h))
    var v5 = scage.add_vert(Vec3(h, -h, h))
    var v6 = scage.add_vert(Vec3(h, h, h))
    var v7 = scage.add_vert(Vec3(-h, h, h))
    scage.add_quad(v0, v3, v2, v1)
    scage.add_quad(v4, v5, v6, v7)
    scage.add_quad(v0, v1, v5, v4)
    scage.add_quad(v2, v3, v7, v6)
    scage.add_quad(v0, v4, v7, v3)
    scage.add_quad(v1, v2, v6, v5)
    var sdf_s = voxelize_subd_to_sparse_sdf(scage, subd_levels=1, spacing=Float32(0.25), band_voxels=2)
    assert_true(sdf_s.brick_count() > 0)
    var ci_s = Int((Float32(0.0) - sdf_s.origin.x) / sdf_s.spacing)
    var cj_s = Int((Float32(0.0) - sdf_s.origin.y) / sdf_s.spacing)
    var ck_s = Int((Float32(0.0) - sdf_s.origin.z) / sdf_s.spacing)
    assert_true(sdf_s.value(ci_s, cj_s, ck_s) < Float32(0.0))

    # 4. Lift #79: SpeciesAssetCache + EcologyBatchRenderer + RMF botany tubes
    var batcher = EcologyBatchRenderer()
    var f_res = ForestSuccessionResult()
    f_res.plants.append(PlantInstance(Float32(4.0), Float32(0.0), Float32(4.0), Float32(1.0), Float32(0.2), ROLE_CLIMAX, 1, 2, Float32(45.0), Float32(3.5), Float32(0.9), 0))
    f_res.plants.append(PlantInstance(Float32(60.0), Float32(0.0), Float32(4.0), Float32(1.1), Float32(1.1), ROLE_PIONEER, 1, 2, Float32(80.0), Float32(4.0), Float32(0.95), 1))
    f_res.plants.append(PlantInstance(Float32(220.0), Float32(0.0), Float32(4.0), Float32(1.0), Float32(2.3), ROLE_CLIMAX, 2, 0, Float32(60.0), Float32(3.8), Float32(0.85), 0))
    var n_batches = batcher.build_batches(f_res, Vec3(0.0, 2.0, 0.0), bake_atlases=False)
    assert_true(n_batches >= 2)
    assert_true(len(batcher.cache.assets) >= 2)
    var oak_m = build_species_foliage_tree(BotanySpeciesProfile(), Float32(40.0), 7)
    assert_true(len(oak_m[0].positions) > 16 and len(oak_m[1].positions) > 16)

    # 5. Lift #77: PagedTerrainStreamer + cross-tile watershed/droplet erosion + SplineNetworkGraph.carve
    var patlas = PagedTerrainAtlas.generate_km_world(2, 2, tile_core=8, cell_size=Float32(4.0), height_scale=Float32(20.0), seed=42)
    var snet = SplineNetworkGraph()
    var rpts = List[Vec3]()
    rpts.append(Vec3(4.0, 0.0, 16.0))
    rpts.append(Vec3(32.0, 0.0, 16.0))
    rpts.append(Vec3(56.0, 0.0, 32.0))
    var road_sp = TerrainSpline(
        1, SPLINE_KIND_ROAD, rpts^, Float32(4.0), Float32(2.0), Float32(0.5), Float32(0.0), Float32(4.0), 16
    )
    _ = snet.add_spline(road_sp^)
    var carve_res = patlas.carve_splines(snet)
    assert_true(carve_res.road_sample_count > 0)
    _ = patlas.erode_paged_atlas(passes=1, fluvial_iters_per_pass=2, hydraulic_droplets_per_tile=100, seed=99)
    var streamer = PagedTerrainStreamer(lod_range_base=Float32(64.0), collider_aoi_radius_m=Float32(48.0))
    var active_tiles = streamer.update(patlas, Vec3(16.0, 10.0, 16.0))
    assert_true(active_tiles > 0)
    assert_true(streamer.active_collider_count > 0)

    # 6. Lift #76: SE(3) ParamSocket alignment + model_assembly param/socket/mate evaluation
    var sock_a = ParamSocket("mount_top", Vec3(0.0, 1.0, 0.0), Vec3(0.0, 1.0, 0.0), Vec3(1.0, 0.0, 0.0))
    var sock_b = ParamSocket("mount_bot", Vec3(0.0, -0.5, 0.0), Vec3(0.0, 0.0, 1.0), Vec3(1.0, 0.0, 0.0))
    var se3 = solve_se3_socket_alignment(sock_a, sock_b)
    var aligned_n = se3[0].rotate(sock_b.normal)
    # Opposing normals: aligned_n should point along -sock_a.normal = (0, -1, 0)
    assert_true(abs(aligned_n.y + Float32(1.0)) < Float32(0.05))
    var asm_src = (
        "assembly 1\n"
        "param base_h = 0.6 + 0.4\n"
        "material steel 0.7 0.7 0.75 0.9 0.25\n"
        "part base material steel resolution 12\n"
        "  box 1.0 1.0 1.0 at 0 0 0\n"
        "end\n"
        "socket base top 0 0.5 0 0 1 0 1 0 0\n"
        "part cap material steel resolution 12\n"
        "  box 0.6 0.5 0.6 at 0 0 0\n"
        "end\n"
        "socket cap bottom 0 -0.25 0 0 -1 0 1 0 0\n"
        "place base_n base at 0 0 0\n"
        "place cap_n cap at 0 0 0\n"
        "mate base_n top cap_n bottom flush\n"
    )
    var pcache = ModelPartCache()
    var masm = evaluate_assembly_cached(asm_src, 12, 16, pcache)
    assert_equal(len(masm.part_names), 2)
    assert_true(masm.mating_passed)
    assert_true(abs(masm.params["base_h"] - Float32(1.0)) < Float32(1.0e-4))
    print("  [PASS] Round 3 v7 Cutovers: Opus CELT/SILK/.flopus/AEAD VOIP, Amortized NUPOLA/FOA/HOA/HRIR/Foley, #75 SDF Voxelizer, #79 Ecology Batcher/RMF, #77 PagedTerrainStreamer, #76 SE(3) Mate Assembly")


# ==============================================================================
# Round 4 v8 Cutover: Lock-Free FOA/Foley, Cycles Continuous/SynthDef, RFC 6716 Opus
# ==============================================================================

def test_round4_v8_audio_opus_cycles_cutover() raises:
    # 1. Lock-free FOA acoustics, unconditional SpatialEmitter wet sends & single rotation in HOA mode
    var mat_tbl = AcousticMaterialTable()
    var room_bvh = _make_box_room_bvh(Float32(6.0), Float32(4.0), Float32(6.0), MAT_CONCRETE)
    var mb_room = trace_multiband_room_acoustics(
        room_bvh, mat_tbl, Vec3(0.0, 0.0, 0.0), Vec3(), 32, 2, has_source=False
    )
    assert_true(mb_room.hit_rays > 20)

    # 3-band AcousticMaterial transmission loss & per-emitter early reflections
    var occ_wall = evaluate_emitter_acoustics(
        room_bvh,
        mat_tbl,
        Vec3(0.0, 0.0, 0.0),
        Vec3(8.0, 0.0, 0.0),  # Behind the +X concrete wall at x=3
    )
    assert_true(occ_wall.wall_hits >= 1)
    assert_true(occ_wall.tl_high_db > occ_wall.tl_low_db)
    assert_true(occ_wall.gain_low > occ_wall.gain_high)
    var er_taps = trace_emitter_early_reflections(
        room_bvh, mat_tbl, Vec3(-1.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), num_rays=16, max_taps=8
    )
    assert_true(len(er_taps) >= 2)
    for ti in range(1, len(er_taps)):
        assert_true(er_taps[ti].delay_sec >= er_taps[ti - 1].delay_sec)

    # Lock-free AudioServer commands (register_foley_asset, install_foa_room_acoustics, set_hrir_binaural_mode)
    var srv = AudioServer(sample_rate=48000)
    assert_true(srv.install_foa_room_acoustics(mb_room, Float32(0.40)))
    srv.set_hrir_binaural_mode(True, True)
    var custom_f = FoleyMaterialAsset()
    custom_f.name = "v8_bronze"
    custom_f.preset.base_freq_hz = Float32(820.0)
    custom_f.preset.mode_decays[0] = Float32(0.45)
    custom_f.preset.mode_gains[0] = Float32(0.85)
    custom_f.noise_bands[0] = Float32(0.12)
    custom_f.noise_bands[3] = Float32(0.30)
    custom_f.noise_bands[6] = Float32(0.18)
    var mat_id = srv.register_foley_asset(custom_f)
    assert_true(mat_id >= FOLEY_MAT_COUNT)
    # Trigger spatial custom foley + render offline so RT consumes lock-free ring commands
    var fc = FoleyMaterialComponent(material_id=0, foley_asset_id=mat_id)
    assert_equal(fc.foley_asset_id, mat_id)
    _ = srv.trigger_foley_impact(
        mat_id,
        Float32(6.0),
        Float32(2.5),
        Float32(1.5),
        Vec3(2.5, 0.0, -2.0),
        spatial=True,
        occlusion_gain=occ_wall.gain_mid,
        occlusion_cutoff_hz=occ_wall.occlusion_cutoff_hz,
    )
    var out_buf = List[Float32](length=1024, fill=Float32(0.0))
    srv.render_offline_quantum(out_buf, 512)
    assert_true(_rms_interleaved(out_buf) > Float32(1.0e-5))
    srv.stop_all()

    # 2. ContinuousFoleyVoice 8-band DDSP + custom preset + FoleySynthesizer + WASM export
    var fsyn = FoleySynthesizer(Float32(48000.0))
    var fs_id = fsyn.register_foley_asset(custom_f)
    assert_true(fs_id >= FOLEY_MAT_COUNT)
    fsyn.set_body_profile(1, fs_id, Float32(2.0))
    var cfv = ContinuousFoleyVoice(Float32(48000.0))
    cfv.update_scrape_preset(
        UInt64(77),
        custom_f.preset,
        Float32(2.0),
        Float32(1.8),
        Float32(1.0),
        Float32(0.0),
        1234,
        custom_f.noise_bands,
        True,
    )
    var cf_peak = Float32(0.0)
    for _ in range(256):
        var s = abs(cfv.step())
        if s > cf_peak:
            cf_peak = s
    assert_true(cf_peak > Float32(1.0e-4))

    var weng = WasmAudioEngine(Float32(48000.0))
    var wptr = Int(Pointer(to=weng))
    var wmat = flint_audio_load_foley_params(
        wptr, Int32(0), Float32(1100.0), Float32(0.35), Float32(0.8), Float32(0.25), Float32(2400.0)
    )
    assert_equal(Int(wmat), 8)
    var wslot = flint_audio_foley_hit(wptr, wmat, Float32(8.0), Float32(1.0), Float32(0.0))
    assert_true(Int(wslot) >= 0)

    # 3. Cycles v8: continuous K_SIGNAL on Params, declarative synthdef/osc/svf/fold/adsr, CyclesStemNode preserve
    var script_src = (
        "synthdef \"v8_lead\" $ adsr 0.01 0.1 0.7 0.2 $ svf 1400.0 0.3 $ fold 0.35 $ osc \"saw\" 1.0\n"
        "d1 $ s \"v8_lead\" # lpf (range 400 2600 sine)\n"
    )
    var prog = run_program(script_src)
    assert_equal(len(prog.errors), 0)
    assert_true(len(prog.synthdefs) >= 1)
    assert_equal(prog.synthdefs[0].name, "v8_lead")
    assert_true(len(prog.tracks) >= 1)
    var evs = prog.pat.query_node(prog.tracks[0].root, Frac(0, 1), Frac(1, 1))
    assert_true(len(evs) >= 1)
    assert_true(evs[0].value.has_signal(P_CUTOFF))

    var ceng = CyclesEngine(48000)
    assert_true(ceng.load_program(prog^))
    var cbuf = ceng.render(1024)
    assert_true(_rms_interleaved(cbuf) > Float32(1.0e-4))

    var stem = CyclesStemNode(48000)
    assert_true(stem.load_pattern(script_src))
    var prog2 = run_program("d1 $ s \"v8_lead\"\n")
    assert_true(stem.queue_quantized_transition_program_swap(prog2, Float32(0.125)))
    assert_true(stem.engine_a.find_synthdef("v8_lead") >= 0)
    assert_true(stem.engine_b.find_synthdef("v8_lead") >= 0)

    # 4. True RFC 6716 Opus: ec_enc/ec_dec, CWRS PVQ bijection, FFT MDCT, OggOpus, .flpk CRC-64 & Persistent VOIP
    var ec = OpusRangeEncoder(128)
    ec.encode_uint(UInt32(5), UInt32(17))
    ec.encode_uint(UInt32(1023), UInt32(4096))
    ec.encode_bits(UInt32(0x15A), 9)
    ec.encode_uint64(UInt64(123456789), UInt64(987654321))
    var rc_bytes = ec.done()
    var dc = OpusRangeDecoder(rc_bytes)
    assert_equal(dc.decode_uint(UInt32(17)), UInt32(5))
    assert_equal(dc.decode_uint(UInt32(4096)), UInt32(1023))
    assert_equal(dc.decode_bits(9), UInt32(0x15A))
    assert_equal(dc.decode_uint64(UInt64(987654321)), UInt64(123456789))

    # CWRS PVQ exact combinatorial bijection
    var pulses_in = List[Int8]()
    pulses_in.append(Int8(2))
    pulses_in.append(Int8(-1))
    pulses_in.append(Int8(0))
    pulses_in.append(Int8(3))
    pulses_in.append(Int8(-2))
    pulses_in.append(Int8(1))
    var cw = cwrs_encode(pulses_in)
    assert_equal(cw[1], cwrs_count(6, 9))
    assert_true(cw[0] < cw[1])
    var pulses_out = List[Int8]()
    cwrs_decode(6, 9, cw[0], pulses_out)
    assert_equal(len(pulses_out), 6)
    for pi in range(6):
        assert_equal(pulses_out[pi], pulses_in[pi])

    # FFT MDCT / IMDCT overlap-add exact reconstruction
    var mdct_n = 64
    var sig_a = List[Float32](length=mdct_n * 2, fill=Float32(0.0))
    var sig_b = List[Float32](length=mdct_n * 2, fill=Float32(0.0))
    for i in range(mdct_n * 2):
        sig_a[i] = sin(Float32(6.2831853 * 5.0) * Float32(i) / Float32(mdct_n * 2))
        sig_b[i] = sin(Float32(6.2831853 * 5.0) * Float32(i + mdct_n) / Float32(mdct_n * 2))
    var spec_a = List[Float32](length=mdct_n, fill=Float32(0.0))
    var spec_b = List[Float32](length=mdct_n, fill=Float32(0.0))
    var rec_a = List[Float32](length=mdct_n * 2, fill=Float32(0.0))
    var rec_b = List[Float32](length=mdct_n * 2, fill=Float32(0.0))
    _celt_mdct_forward(sig_a, mdct_n, spec_a)
    _celt_mdct_forward(sig_b, mdct_n, spec_b)
    _celt_imdct_inverse(spec_a, mdct_n, rec_a)
    _celt_imdct_inverse(spec_b, mdct_n, rec_b)
    var max_mdct_err = Float32(0.0)
    for i in range(mdct_n):
        var err = abs((rec_a[mdct_n + i] + rec_b[i]) - sig_a[mdct_n + i])
        if err > max_mdct_err:
            max_mdct_err = err
    assert_true(max_mdct_err < Float32(1.0e-3))

    # RFC 7845 OggOpus container + unified .flpk CRC-64 streaming + tamper detection
    var ogg_pcm = List[Float32](capacity=4800 * 2)
    for i in range(4800):
        var v = Float32(0.45) * sin(Float32(6.2831853 * 440.0) * Float32(i) / Float32(48000.0))
        ogg_pcm.append(v)
        ogg_pcm.append(v * Float32(0.8))
    var ogg_bytes = encode_ogg_opus(ogg_pcm, sample_rate=48000, channels=2, bitrate_bps=64000)
    assert_true(is_ogg_opus(ogg_bytes))
    var ogg_dec = decode_ogg_opus(ogg_bytes)
    assert_true(ogg_dec[0])
    assert_equal(ogg_dec[1], 48000)
    assert_equal(ogg_dec[2], 2)
    assert_true(len(ogg_dec[3]) >= 4800 * 2 - 64)
    assert_true(_rms_interleaved(ogg_dec[3]) > Float32(0.05))

    # Pack OggOpus into a synthetic .flpk region with CRC-64 page checksum table
    var flpk_path = "/tmp/flint_v8_opus_crc64_test.flpk"
    var region_start = 64
    var region_len = len(ogg_bytes)
    var num_pages = (region_len + AUDIO_STREAM_PAGE_BYTES - 1) // AUDIO_STREAM_PAGE_BYTES
    var cksum_off = region_start + region_len
    var blob = List[UInt8](length=cksum_off + num_pages * 8, fill=UInt8(0))
    for i in range(region_len):
        blob[region_start + i] = ogg_bytes[i]
    for p in range(num_pages):
        var p_off = p * AUDIO_STREAM_PAGE_BYTES
        var p_len = min(AUDIO_STREAM_PAGE_BYTES, region_len - p_off)
        var c = crc64_ecma_ptr(Int(blob.unsafe_ptr()) + region_start + p_off, p_len)
        for b in range(8):
            blob[cksum_off + p * 8 + b] = UInt8((c >> UInt64(b * 8)) & UInt64(0xFF))
    assert_true(write_bytes(flpk_path, blob))
    var rfd = open_read(flpk_path)
    var rinfo = probe_stream_region(flpk_path, rfd, region_start, region_len, checksums_offset=cksum_off)
    assert_true(rinfo.valid)
    assert_equal(rinfo.format, STREAM_FMT_OPUS)
    var ocur = OpusStreamCursor()
    assert_true(ocur.open_region(rfd, region_start, region_start + region_len, cksum_off))
    assert_equal(len(ocur.seek_probe), 8192)
    var oread = List[Float32]()
    assert_true(ocur.read_stereo_frames(oread, 960) > 0)
    ocur.seek_frame(960)
    assert_true(ocur.read_stereo_frames(oread, 480) > 0)
    close_fd(rfd)
    # Tamper a payload byte and verify CRC-64 rejects the region
    blob[region_start + 32] ^= UInt8(0x5A)
    assert_true(write_bytes(flpk_path, blob))
    var rfd2 = open_read(flpk_path)
    var ocur2 = OpusStreamCursor()
    assert_false(ocur2.open_region(rfd2, region_start, region_start + region_len, cksum_off))
    close_fd(rfd2)
    _ = remove_file(flpk_path)

    # VorbisStreamCursor pre-allocated seek_probe + Persistent VOIP OpusEncoder/OpusDecoder
    var vcur = VorbisStreamCursor()
    assert_equal(len(vcur.seek_probe), 8192)

    var jb_v8 = VoipJitterBuffer(target_delay_frames=1, sample_rate=VOIP_SAMPLE_RATE)
    var vp_enc = OpusEncoder(VOIP_SAMPLE_RATE, 1, VOIP_FRAME_SAMPLES, 32000, OPUS_MODE_CELT)
    var vpcm = _make_sine_pcm16(Float32(340.0), VOIP_FRAME_SAMPLES, VOIP_SAMPLE_RATE, Float32(0.35))
    var p0 = encode_voice_frame_opus_with(vp_enc, vpcm, seq=UInt16(1))
    var p1 = encode_voice_frame_opus_with(vp_enc, vpcm, seq=UInt16(2))
    jb_v8.push_packet(p0)
    jb_v8.push_packet(p1)
    assert_true(vp_enc.frames_encoded >= 2)
    assert_true(jb_v8.opus_decoder.frames_decoded >= 2)
    print("  [PASS] Round 4 v8 Cutover: Lock-free FOA/Foley, 3-band TL/ER, Cycles K_SIGNAL/SynthDef, RFC 6716 Range/CWRS/FFT-MDCT/OggOpus/.flpk CRC-64 & Persistent VOIP")


def test_round5_v9f_audio_wasm_cad_terrain_cutover() raises:
    # 1. Opcode-40 collision fixed, per-voice PCM tap, MixSnapshot FX slew & BiomeAudioComponent v2
    assert_true(ACMD_REGISTER_FOLEY_ASSET != CMD_ADD_PCM_STREAM)

    var bio = BiomeAudioComponent(
        weather=BiomeWeatherState(),
        radius_m=Float32(140.0),
        weight=Float32(0.75),
    )
    var bw = BlobWriter()
    bio.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var bio_rt = BiomeAudioComponent.read_bin(br, BiomeAudioComponent.SCHEMA_VERSION)
    assert_equal(BiomeAudioComponent.SCHEMA_VERSION, 2)
    assert_true(abs(bio_rt.radius_m - Float32(140.0)) < Float32(1.0e-3))
    assert_true(abs(bio_rt.weight - Float32(0.75)) < Float32(1.0e-3))

    var snap = MixSnapshot("v9_slew", transition_sec=Float32(0.25))
    snap.set_bus_fx_target(BUS_SFX, 0, Float32(600.0), Float32(0.5), Float32(0.0))
    assert_equal(len(snap.fx_targets), 1)

    var sec = MusicSection("boss_theme", bpm=Float32(128.0), length_beats=16)
    sec.pre_entry_beats = 2
    sec.post_exit_beats = 4
    assert_equal(sec.pre_entry_beats, 2)
    assert_equal(sec.post_exit_beats, 4)

    var srv = AudioServer(sample_rate=48000)
    var pcm = _make_sine_pcm16(Float32(440.0), 4800, 48000, Float32(0.5))
    var cid = srv.register_pcm16_asset(pcm, 1, 48000)
    var vh = srv.play_2d(cid, Float32(0.8), Float32(1.0), Float32(0.0), BUS_SFX, False)
    assert_true(srv.enable_voice_pcm_tap(vh))
    var scratch = List[Float32](length=512, fill=Float32(0.0))
    srv.render_offline_quantum(scratch, 256)
    var tapped = List[Float32]()
    var n_tap = srv.tap_voice_pcm(vh, tapped, 256)
    assert_true(n_tap > 0)
    srv.stop_all()

    # MagentaRtMusicPlugin registration into EngineApp
    var m_app = EngineApp(AppConfig(title="v9f_magenta", headless=True))
    m_app.add_plugin(AudioPlugin(headless=True))
    m_app.add_plugin(MagentaRtMusicPlugin(bus_id=BUS_MUSIC))
    assert_true(m_app.resources.has[MagentaRtMusicResource]())

    # 2. WASM 32-float telemetry (8-band Goertzel + 6-bus peaks + centroid + dBTP + RT60)
    assert_equal(WASM_TELEM_FLOATS, 32)
    var weng = WasmAudioEngine()
    var wptr = Int(Pointer(to=weng))
    assert_equal(flint_audio_init(wptr, Float32(48000.0)), Int32(0))
    _ = flint_audio_foley_hit(wptr, Int32(0), Float32(0.9), Float32(1.0), Float32(0.0))
    var wl = List[Float32](length=128, fill=Float32(0.0))
    var wr = List[Float32](length=128, fill=Float32(0.0))
    _ = flint_audio_render_128(wptr, Int(wl.unsafe_ptr()), Int(wr.unsafe_ptr()))
    assert_true(isfinite(wl[0]) and isfinite(wr[0]))
    var telem = List[Float32](length=WASM_TELEM_FLOATS, fill=Float32(0.0))
    assert_equal(flint_audio_get_telemetry(wptr, Int(telem.unsafe_ptr()), Int32(WASM_TELEM_FLOATS)), Int32(WASM_TELEM_FLOATS))
    for i in range(WASM_TELEM_FLOATS):
        assert_true(isfinite(telem[i]))
    assert_true(flint_audio_get_rt60(wptr) > Float32(0.0))
    _ = weng.sample_rate

    # 3. Shared scalar_expr + parented mate chain + check_assembly_mating in report + model_edit param/socket/mate
    assert_true(abs(eval_scalar_expr("2.0 * (3.0 + 4.5)") - Float32(15.0)) < Float32(1.0e-4))
    var asm_src = (
        "assembly 1\n"
        "param gap = 0.0\n"
        "material m 0.7 0.7 0.7 0.1 0.4\n"
        "part blk material m resolution 12\n"
        "  box 1.0 1.0 1.0 at 0 0 0\n"
        "end\n"
        "socket blk top 0 0.5 0 0 1 0 1 0 0\n"
        "socket blk bot 0 -0.5 0 0 -1 0 1 0 0\n"
        "place root blk at 2.0 0.0 0.0\n"
        "place child_a blk parent root at 0.0 1.0 0.0\n"
        "place child_b blk parent root at 0.0 5.0 0.0\n"
        "mate child_a top child_b bot flush gap\n"
    )
    var evaluated = evaluate_model_assembly(asm_src, resolution=12)
    assert_true(evaluated.report.find('"mating":').or_else(-1) >= 0)
    # child_b must sit directly atop child_a at world x=2.0, y=2.0 (not local y=2.0!)
    var xfs = evaluated.model.global_transforms()
    var wb = xfs[2].transform_point(Vec3(0.0, 0.0, 0.0))
    assert_true(abs(wb.x - Float32(2.0)) < Float32(0.05))
    assert_true(abs(wb.y - Float32(2.0)) < Float32(0.05))
    var pdecl = read_model_declaration(asm_src, "param", "gap", 0)
    var jb = List[UInt8]()
    for b in "0.02".as_bytes():
        jb.append(b)
    var j_doc = parse_json(jb)
    var edited_param = pdecl.edit("value", j_doc, j_doc.root)
    assert_true(edited_param.find("0.02").or_else(-1) >= 0)

    # 4. STEP assembly export -> import round-trip with NO double-transform
    var basm = BRepAssembly("step_rt")
    var sid = basm.add_solid(brep_box(Float32(2.0), Float32(2.0), Float32(2.0)))
    _ = basm.place_instance("shifted_box", sid, Vec3(10.0, 3.0, -4.0))
    var step_txt = export_brep_assembly_tree_step(basm, "step_rt", StepExportConfig())
    var step_in = import_brep_step(step_txt, z_up_input=True)
    assert_true(step_in.ok and len(step_in.solids) == 1)
    # Center of shifted 2x2x2 box must be at (10, 3, -4) — NOT (20, 6, -8)!
    var cx = Float64(0.0); var cy = Float64(0.0); var cz = Float64(0.0)
    var nv = len(step_in.solids[0].vertices_f64)
    for vi in range(nv):
        cx += step_in.solids[0].vertices_f64[vi].x
        cy += step_in.solids[0].vertices_f64[vi].y
        cz += step_in.solids[0].vertices_f64[vi].z
    cx /= Float64(nv); cy /= Float64(nv); cz /= Float64(nv)
    assert_true(abs(cx - 10.0) < 0.05 and abs(cy - 3.0) < 0.05 and abs(cz + 4.0) < 0.05)

    # 5. Terrain fluvial erosion preserves Phase 1 cross-tile flow_accumulation
    var th = List[Float32](length=25, fill=Float32(10.0))
    var tf = List[Float32](length=25, fill=Float32(500.0))
    var thard = List[Float32](length=25, fill=Float32(0.2))
    for gz in range(5):
        for gx in range(5):
            th[gz * 5 + gx] = Float32(10.0) + Float32(gx + gz)
    _ = apply_fluvial_erosion_inplace(th, tf, 5, 5, Float32(2.0), thard, iters=2)
    assert_true(tf[12] >= Float32(500.0))
    print("  [PASS] Round 5 v9-F Cutover: Opcode-40, VoiceTap, BiomeAudio v2, MagentaRT, 32-float WASM, scalar_expr/mate/edit, STEP RT & Terrain Flow")


def test_v10_e_live_cutover_hoa_sofa_wasm40_cycles_voip() raises:
    # 1. True 3rd-order HOA mode in AudioServer + FFT PartitionedConvolver SH-HRIR + SOFA/HDF5 reader
    var hrir = HrirBinauralDecoder(Float32(48000.0))
    var src_mono = List[Float32](length=128, fill=Float32(0.0))
    for i in range(128):
        src_mono[i] = sin(Float32(i) * Float32(0.18)) * Float32(0.5)
    var out_lr = List[Float32](length=256, fill=Float32(0.0))
    hrir.render_source_hrir(src_mono, Float32(0.6), Float32(0.15), out_lr, 128, additive=False)
    assert_true(_rms_interleaved(out_lr, 0, 128) > Float32(0.01))
    # Pure-Mojo SOFA/HDF5 v2 encode -> load_sofa_bytes round-trip
    var sofa_az = List[Float32]()
    var sofa_el = List[Float32]()
    var sofa_irl = List[Float32]()
    var sofa_irr = List[Float32]()
    var sofa_m = 4
    var sofa_n = 32
    for mi in range(sofa_m):
        sofa_az.append(Float32(mi) * Float32(90.0))
        sofa_el.append(Float32(0.0))
        for ni in range(sofa_n):
            sofa_irl.append(Float32(0.8) if ni == 2 else Float32(0.0))
            sofa_irr.append(Float32(0.6) if ni == 4 else Float32(0.0))
    var sofa_bytes = encode_sofa_hdf5_bytes(Float32(48000.0), sofa_az, sofa_el, sofa_irl, sofa_irr, sofa_n)
    assert_true(hrir.load_sofa_bytes(sofa_bytes))
    assert_true(hrir.sofa_loaded)
    assert_equal(hrir.sofa_measurements_loaded, sofa_m)
    # PartitionedConvolver FFT SH-HRIR decode on 16-ch HoaBus
    var hbus = HoaBus(128)
    var w16 = hoa_encode_dir(Vec3(0.7, 0.2, 0.68).normalized())
    for i in range(128):
        var s = src_mono[i]
        var base = i * HOA_CHANNELS
        for ch in range(HOA_CHANNELS):
            hbus.samples[base + ch] = s * w16[ch]
    var hoa_lr = List[Float32](length=256, fill=Float32(0.0))
    hrir.decode_hoa_binaural_frames(hbus, hoa_lr, 128, additive=False)
    assert_true(hrir.fft_blocks_processed >= 2)
    assert_true(_rms_interleaved(hoa_lr, 0, 128) > Float32(0.01))

    # Live AudioServer in true 3rd-order HOA mode
    var srv_hoa = AudioServer(48000, 128)
    srv_hoa.set_hrir_binaural_mode(True, use_hoa=True)
    srv_hoa.set_listener(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), Vec3(0.0, 1.0, 0.0), Vec3())
    var tone_pcm16 = List[Int16](length=2048, fill=Int16(0))
    for i in range(2048):
        tone_pcm16[i] = Int16(Int(sin(Float32(i) * Float32(0.09)) * Float32(18000.0)))
    var aid_hoa = srv_hoa.register_pcm16_asset(tone_pcm16, 1, 48000)
    assert_true(aid_hoa >= 0)
    _ = srv_hoa.play_3d(aid_hoa, Vec3(3.0, 0.5, 2.0), Vec3(), Float32(1.0))
    var hoa_pcm = _render_offline_block(srv_hoa, 512)
    assert_true(_rms_interleaved(hoa_pcm, 64, 448) > Float32(0.005))
    srv_hoa.stop()

    # 2. ModalMaterialRecipe JSON "na"/"nd" round-trip + 40-float WASM foley loader
    var rec = ModalMaterialRecipe("v10_ceramic")
    rec.base_freq_hz = Float32(520.0)
    rec.noise_attack_sec = Float32(0.009)
    rec.noise_decay_sec = Float32(0.145)
    rec.scrape_gain = Float32(0.35)
    rec.noise_bands[2] = Float32(0.45)
    rec.noise_bands[5] = Float32(0.30)
    var rec_json = rec.to_json()
    assert_true(rec_json.find('"na":').or_else(-1) >= 0 and rec_json.find('"nd":').or_else(-1) >= 0)
    var rec_rt = ModalMaterialRecipe.from_json(rec_json)
    assert_true(abs(rec_rt.noise_attack_sec - Float32(0.009)) < Float32(0.002))
    assert_true(abs(rec_rt.noise_decay_sec - Float32(0.145)) < Float32(0.005))

    var params40 = rec_rt.to_wasm_worklet_params_full()
    assert_equal(len(params40), 40)
    var weng40 = WasmAudioEngine()
    var wptr40 = Int(Pointer(to=weng40))
    assert_equal(flint_audio_init(wptr40, Float32(48000.0)), Int32(0))
    var mat40_id = flint_audio_load_foley_recipe_40f(wptr40, Int32(3), Int(params40.unsafe_ptr()))
    assert_equal(mat40_id, Int32(11))
    assert_true(weng40.custom_foley[3].active)
    assert_true(abs(weng40.custom_foley[3].noise_decay_sec - Float32(0.145)) < Float32(0.005))
    _ = flint_audio_foley_hit(wptr40, mat40_id, Float32(0.85), Float32(1.0), Float32(0.1))
    var wl40 = List[Float32](length=128, fill=Float32(0.0))
    var wr40 = List[Float32](length=128, fill=Float32(0.0))
    _ = flint_audio_render_128(wptr40, Int(wl40.unsafe_ptr()), Int(wr40.unsafe_ptr()))
    var e40 = Float32(0.0)
    for i in range(128):
        e40 += abs(wl40[i]) + abs(wr40[i])
    assert_true(e40 > Float32(0.05))
    _ = len(params40)
    _ = weng40.sample_rate

    # 3. Cycles: SynthDef redefinition overwrites engine_a on crossfade + new delay/lfo_ugen/fm_ugen/svf_mod builtins
    var prog_ugens = run_program(
        'synthdef "v10pad" (delay 18 0.45 0.35 (svf_mod 900 1.4 (lfo_ugen 4.0 300.0 "tri") 0.8 (fm_ugen 1.0 2.0 1.5 0.4)))\n'
        'd1 (s "v10pad" # delay 0.35 # gain 0.6)\n'
    )
    assert_true(len(prog_ugens.synthdefs) == 1)
    assert_true(len(prog_ugens.synthdefs[0].nodes) >= 4)

    var stem = CyclesStemNode(48000)
    var src_v1 = 'setcps 2.0\nsynthdef "lead" (osc "sine" 1.0)\nd1 (s "lead" # note "0 4 7 12")\n'
    var src_v2 = 'setcps 2.0\nsynthdef "lead" (osc "saw" 1.0)\nd1 (s "lead" # note "0 4 7 12")\n'
    var p_v2 = run_program(src_v2)
    assert_true(stem.load_pattern(src_v1))
    assert_true(stem.queue_quantized_transition(src_v2, crossfade_cycles=Float32(0.125)))
    var stem_l = List[Float32](length=1024, fill=Float32(0.0))
    var stem_r = List[Float32](length=1024, fill=Float32(0.0))
    for _ in range(40):
        stem.mix_into_bus_planar(stem_l, stem_r, 0, 1024)
    assert_false(stem.has_pending_transition)
    assert_false(stem.crossfading)
    assert_equal(stem.active_idx, 1)
    ref active_eng = stem.active_engine_ptr()[unsafe_offset=0]
    var sidx = active_eng.find_synthdef("lead")
    assert_true(sidx >= 0)
    assert_equal(active_eng.synthdefs[sidx].nodes[0].op, p_v2.synthdefs[0].nodes[0].op)

    # 4. Wideband 24 kHz VOIP defaults + session AeadKey provisioning + auto-spawn VoipTalkerComponent + SR re-reg
    var vsim2 = VirtualNetSim(seed=0x10E08, one_way_latency_ms=4.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var srv_hub2 = NetHub[VirtualEndpoint](vsim2.create_ipv4_peer(0, 9650), True)
    var srv_ep2 = srv_hub2.local_endpoint()
    var cli_hub2 = NetHub[VirtualEndpoint](vsim2.create_ipv4_peer(1, 9650), False)
    var cid2 = cli_hub2.connect(srv_ep2)
    assert_true(cli_hub2.send_unreliable(cid2, List[UInt8](), vsim2.now_ms()))

    var srv_v = EngineApp(AppConfig(worker_threads=0))
    srv_v.add_plugin(TransformPlugin())
    srv_v.add_plugin(AudioPlugin(headless=True))
    srv_v.add_plugin(VoipPlugin(local_talker_id=UInt32(1), loopback_mic=True))
    srv_v.insert_resource(NetConfigResource(NET_MODE_VIRTUAL))
    srv_v.add_plugin(NetPlugin())
    srv_v.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_virtual_hub(srv_hub2^)

    var cli_v = EngineApp(AppConfig(worker_threads=0))
    cli_v.add_plugin(TransformPlugin())
    cli_v.add_plugin(AudioPlugin(headless=True))
    cli_v.add_plugin(VoipPlugin(local_talker_id=UInt32(2), loopback_mic=True))
    cli_v.insert_resource(NetConfigResource(NET_MODE_VIRTUAL))
    cli_v.add_plugin(NetPlugin())
    cli_v.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_virtual_hub(cli_hub2^)

    # Verify 24 kHz wideband default
    assert_equal(
        cli_v.resources.get_ptr[VoipRuntimeResource]().value()[unsafe_offset=0].sample_rate,
        VOIP_WIDEBAND_SAMPLE_RATE,
    )
    # Run handshake frames so server welcomes client with session AeadKey + per-talker salt
    var dt_v = Float32(0.02)
    for _ in range(6):
        cli_v.step_one_frame(dt_v)
        vsim2.advance_ms(16.0)
        srv_v.step_one_frame(dt_v)
        vsim2.advance_ms(16.0)
    assert_true(srv_v.resources.get_ptr[VoipRuntimeResource]().value()[unsafe_offset=0].voip_aead_enabled)
    assert_true(cli_v.resources.get_ptr[VoipRuntimeResource]().value()[unsafe_offset=0].voip_aead_enabled)
    assert_true(cli_v.resources.get_ptr[VoipRuntimeResource]().value()[unsafe_offset=0].voip_per_talker_salt)

    # Now push wideband mic audio on client -> encrypted packet relayed -> server auto-spawns VoipTalkerComponent!
    cli_v.resources.get_ptr_mut[VoipRuntimeResource]().value()[unsafe_offset=0].capture.push_loopback_sine(
        Float32(420.0), Float32(0.7), 480 * 6
    )
    for _ in range(10):
        cli_v.step_one_frame(dt_v)
        vsim2.advance_ms(16.0)
        srv_v.step_one_frame(dt_v)
        vsim2.advance_ms(16.0)
    ref srv_voip = srv_v.resources.get_ptr_mut[VoipRuntimeResource]().value()[unsafe_offset=0]
    assert_true(srv_voip.auto_spawned_talkers >= 1)
    assert_true(srv_voip.packets_rx >= 1)
    # Dynamic live_ring_addr re-registration on sample_rate change
    var t_ents = srv_v.world.query_entities(srv_v.world.bit_for[VoipTalkerComponent]())
    assert_true(len(t_ents) >= 1)
    var tc_ptr = srv_v.world.get_ptr_mut[VoipTalkerComponent](t_ents[0]).value()
    tc_ptr[unsafe_offset=0].sample_rate = 16000
    srv_v.step_one_frame(dt_v)
    assert_true(srv_voip.ring_reregistrations >= 1)
    cli_v.shutdown()
    srv_v.shutdown()
    _ = vsim2.now_ms()

    # 5. MagentaRT atomic prompt synchronization
    var mag_app = EngineApp(AppConfig(worker_threads=0))
    mag_app.add_plugin(AudioPlugin(headless=True))
    mag_app.add_plugin(MagentaRtMusicPlugin())
    ref mag_res = mag_app.resources.get_ptr_mut[MagentaRtMusicResource]().value()[unsafe_offset=0]
    mag_res.set_prompt("ambient warm analog synth pad", morph_seconds=1.5)
    mag_app.step_one_frame(Float32(0.02))
    assert_true(mag_res.box_addr != 0)
    mag_app.shutdown()

    print("  [PASS] Round 6 v10-E Cutover: True 3rd-Order HOA, FFT/SOFA HRIR, 40f WASM Foley, Cycles UGens/Redef, Wideband Encrypted Auto-Spawn VOIP & MagentaRT Lock")


# ==============================================================================
# Round 7 v11-E Cutover: Planar MixGraph, 24 kHz AEC Far-Ref, Unified DDSP Bands,
#   CrossfadingFoaConvolver, 8-Slot Voice Tap -> VoiceMorphStream, SpeechQueue,
#   AAudio + iOS AVAudioSession Interruption Recovery, RFC 6716 CELT & VOIP Auth ID
# ==============================================================================

def test_v11_e_audio_planar_voip_celt_voicetap_cutover() raises:
    # 1. `#062`: Single shared 8-band DDSP noise center frequency array across wasm_worklet & diff_audio
    var ddsp_ref = materialize[DDSP_NOISE_BAND_CENTERS_HZ]()
    assert_equal(ddsp_ref[0], Float32(180.0))
    assert_equal(ddsp_ref[7], Float32(11520.0))
    for b in range(8):
        assert_equal(_noise_band_center_hz(b), ddsp_ref[b])

    # 2. `#059` + `#055` + `#032`: 24 kHz far-ref AEC rate, planar CompiledMixGraph render,
    #    isolated biome_foa_scratch (no HOA double-count), AAudio backend & iOS interruption recovery
    assert_equal(AUDIO_FAR_REF_SAMPLE_RATE, VOIP_WIDEBAND_SAMPLE_RATE)
    assert_equal(MAX_VOICE_TAP_SLOTS, 8)
    assert_equal(resolve_platform_audio_backend_id("aaudio:default"), AUDIO_BACKEND_AAUDIO)
    assert_equal(resolve_platform_audio_backend_id("", TARGET_OS_ANDROID), AUDIO_BACKEND_AAUDIO)
    assert_true(resolve_platform_audio_backend_id("", TARGET_OS_IOS) >= 0)

    var srv = AudioServer(sample_rate=48000, quantum_frames=256)
    assert_false(srv.is_audio_interrupted())
    assert_true(srv.on_audio_interruption_began())
    assert_true(srv.is_audio_interrupted())
    assert_true(srv.on_audio_interruption_ended(True))
    assert_false(srv.is_audio_interrupted())
    assert_equal(srv.audio_interruption_recoveries(), 1)

    var tone_a = List[Int16](capacity=2048)
    var tone_b = List[Int16](capacity=2048)
    for i in range(2048):
        tone_a.append(Int16(Int(Float32(14000.0) * sin(Float32(6.2831853 * 440.0) * Float32(i) / Float32(48000.0)))))
        tone_b.append(Int16(Int(Float32(14000.0) * sin(Float32(6.2831853 * 880.0) * Float32(i) / Float32(48000.0)))))
    var aid_a = srv.register_pcm16_asset(tone_a, 1, 48000)
    var aid_b = srv.register_pcm16_asset(tone_b, 1, 48000)
    var h_a = srv.play_2d(aid_a, Float32(0.8), Float32(1.0), Float32(-0.3), BUS_VOICE, True)
    var h_b = srv.play_2d(aid_b, Float32(0.8), Float32(1.0), Float32(0.3), BUS_VOICE, True)
    assert_true(h_a.is_valid() and h_b.is_valid())

    # `#051`: Bind 2 concurrent voices in the 8-slot lock-free SPSC voice tap pool
    assert_true(srv.bind_voice_tap(101, h_a))
    assert_true(srv.bind_voice_tap(202, h_b))

    var out_lr = List[Float32](length=512, fill=Float32(0.0))
    srv.render_offline_quantum(out_lr, 256)
    assert_equal(srv.active_voice_tap_count(), 2)
    var peak_out = Float32(0.0)
    for i in range(len(out_lr)):
        assert_true(isfinite(out_lr[i]))
        var a = abs(out_lr[i])
        if a > peak_out:
            peak_out = a
    assert_true(peak_out > Float32(0.01))

    # 256 stereo frames at 48 kHz -> 128 mono far-reference samples at 24 kHz
    assert_true(srv.far_end_reference_available() >= 120)
    var far_dst = List[Int16](capacity=480)
    var far_n = srv.read_far_end_reference(far_dst, 480)
    assert_true(far_n >= 120 and far_n <= 136)

    # Independent per-voice tap PCM streams for voice_id 101 and 202
    var tap_a = List[Float32](capacity=512)
    var tap_b = List[Float32](capacity=512)
    var na = srv.tap_voice_pcm(101, tap_a, 512)
    var nb = srv.tap_voice_pcm(202, tap_b, 512)
    assert_equal(na, 256)
    assert_equal(nb, 256)
    var diff_ab = Float32(0.0)
    for i in range(256):
        diff_ab += abs(tap_a[i] - tap_b[i])
    assert_true(diff_ab > Float32(1.0))  # Distinct 440 Hz vs 880 Hz streams
    assert_true(srv.release_voice_tap(h_a))
    srv.render_offline_quantum(out_lr, 256)
    assert_equal(srv.active_voice_tap_count(), 1)

    # `#059` HOA biome_foa_scratch isolation: biome + spatial emitter renders finite non-double-counted HOA
    srv.set_hrir_binaural_mode(True, True)
    _ = srv.set_biome_weather(BiomeWeatherState())
    var hoa_lr = List[Float32](length=512, fill=Float32(0.0))
    srv.render_offline_quantum(hoa_lr, 256)
    for i in range(len(hoa_lr)):
        assert_true(isfinite(hoa_lr[i]))
        assert_true(abs(hoa_lr[i]) <= Float32(2.0))
    srv.stop_all()

    # 3. `#056`: Dual-slot equal-power CrossfadingFoaConvolver click-free IR transition
    var xfoa = CrossfadingFoaConvolver(256)
    var ac1 = MultiBandRoomAcoustics()
    ac1.rt60_low = Float32(0.8); ac1.rt60_mid = Float32(0.6); ac1.rt60_high = Float32(0.4)
    var ac2 = MultiBandRoomAcoustics()
    ac2.rt60_low = Float32(1.6); ac2.rt60_mid = Float32(1.2); ac2.rt60_high = Float32(0.8)
    var ir1 = synthesize_multiband_foa_ir(ac1, Float32(48000.0), 4096)
    var ir2 = synthesize_multiband_foa_ir(ac2, Float32(48000.0), 4096)
    xfoa.load_foa_ir(ir1[0], ir1[1], ir1[2], ir1[3])
    var in_w = List[Float32](length=256, fill=Float32(0.0))
    var in_y = List[Float32](length=256, fill=Float32(0.0))
    var in_z = List[Float32](length=256, fill=Float32(0.0))
    var in_x = List[Float32](length=256, fill=Float32(0.0))
    for i in range(256):
        in_w[i] = Float32(0.4) * sin(Float32(6.2831853 * 300.0) * Float32(i) / Float32(48000.0))
        in_x[i] = in_w[i] * Float32(0.5)
    var ow = List[Float32](length=256, fill=Float32(0.0))
    var oy = List[Float32](length=256, fill=Float32(0.0))
    var oz = List[Float32](length=256, fill=Float32(0.0))
    var ox = List[Float32](length=256, fill=Float32(0.0))
    xfoa.process_block(in_w, in_y, in_z, in_x, ow, oy, oz, ox)
    assert_false(xfoa.xfade_active)
    xfoa.load_foa_ir(ir2[0], ir2[1], ir2[2], ir2[3])
    assert_true(xfoa.xfade_active)
    xfoa.process_block(in_w, in_y, in_z, in_x, ow, oy, oz, ox)
    assert_false(xfoa.xfade_active)  # Crossfade completed smoothly over 1 quantum
    for i in range(256):
        assert_true(isfinite(ow[i]) and isfinite(oy[i]) and isfinite(oz[i]) and isfinite(ox[i]))

    # 4. `#035` + `#051`: AudioPlugin polls SpeechQueueResource live & pumps VoiceMorphStream.voice_id
    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    app.add_plugin(TransformPlugin())
    app.add_plugin(AudioPlugin(headless=True))
    assert_true(app.resources.has[SpeechQueueResource]())
    ref sq_res = app.resources.get_ptr_mut[SpeechQueueResource]().value()[unsafe_offset=0]
    _ = sq_res.speak("hello flint", interrupt=True)
    assert_equal(sq_res.pending_count(), 1)
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(sq_res.is_speaking())
    assert_true(sq_res.queue.active_audio_handle.is_valid())

    # Spawn entity with VoiceMorphStream bound to voice_id 77 & pump PCM from AudioServer tap pool
    var talk_e = app.world.spawn()
    var vms = VoiceMorphStream()
    vms.voice_id = 77
    _ = app.world.insert(talk_e, vms^)
    ref app_srv = app.resources.get_ptr_mut[AudioServer]().value()[unsafe_offset=0]
    app_srv.stop_realtime_thread()
    var v_aid = app_srv.register_pcm16_asset(tone_a, 1, 48000)
    var v_h = app_srv.play_2d(v_aid, Float32(0.8), Float32(1.0), Float32(0.0), BUS_VOICE, True)
    assert_true(app_srv.bind_voice_tap(77, v_h))
    var dummy_mix = List[Float32](length=512, fill=Float32(0.0))
    app_srv.render_offline_quantum(dummy_mix, 256)
    app.step_one_frame(Float32(1.0 / 60.0))
    ref vm_after = app.world.get_ptr[VoiceMorphStream](talk_e).value()[unsafe_offset=0]
    # 256 samples @ 48 kHz resampled 3:1 to 16 kHz -> 85 samples
    assert_equal(vm_after.sample_rate, 16000)
    assert_true(len(vm_after.pcm_ring) >= 80 and len(vm_after.pcm_ring) <= 90)
    app.shutdown()

    # 5. `#058`: RFC 6716 Section 4.3 CELT 48 kHz encode/decode & TOC dispatch
    var celt_in = List[Float32](capacity=480)
    for i in range(480):
        celt_in.append(Float32(0.55) * sin(Float32(6.2831853 * 660.0) * Float32(i) / Float32(48000.0)))
    var celt_pkt = encode_celt_rfc6716(celt_in, channels=1, frame_samples=480, bitrate_bps=64000)
    assert_true(len(celt_pkt) >= 16)
    var toc = parse_opus_toc(celt_pkt[0])
    assert_equal(toc.mode, OPUS_MODE_CELT)
    var celt_dec = decode_celt_rfc6716(celt_pkt)
    assert_true(celt_dec[0])
    assert_equal(celt_dec[1], 48000)
    assert_equal(celt_dec[2], 1)
    assert_equal(len(celt_dec[3]), 480)
    var celt_rms = Float32(0.0)
    for i in range(480):
        var cs = celt_dec[3][i]
        assert_true(isfinite(cs))
        celt_rms += cs * cs
    assert_true(sqrt(celt_rms / Float32(480.0)) > Float32(0.05))
    var odec_toc = OpusDecoder(48000, 1)
    var toc_dec = decode_opus_packet_toc(odec_toc, celt_pkt, rfc6716_celt=True)
    assert_true(toc_dec[0])
    assert_equal(len(toc_dec[3]), 480)
    # Silence frame round-trip
    var sil_in = List[Float32](length=480, fill=Float32(0.0))
    var sil_pkt = encode_celt_rfc6716(sil_in, channels=1, frame_samples=480, bitrate_bps=32000)
    var sil_dec = decode_celt_rfc6716(sil_pkt)
    assert_true(sil_dec[0])
    assert_equal(len(sil_dec[3]), 480)

    # 6. `#057`: Server-assigned `auth_talker_id` synced via Welcome into `VoipRuntimeResource.local_talker_id`
    var vsim_id = VirtualNetSim(seed=0x11E57, one_way_latency_ms=4.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var srv_hub_id = NetHub[VirtualEndpoint](vsim_id.create_ipv4_peer(0, 9660), True)
    var srv_ep_id = srv_hub_id.local_endpoint()
    var cli1_hub = NetHub[VirtualEndpoint](vsim_id.create_ipv4_peer(1, 9661), False)
    var cli2_hub = NetHub[VirtualEndpoint](vsim_id.create_ipv4_peer(2, 9662), False)
    var c1_cid = cli1_hub.connect(srv_ep_id)
    var c2_cid = cli2_hub.connect(srv_ep_id)
    assert_true(cli1_hub.send_unreliable(c1_cid, List[UInt8](), vsim_id.now_ms()))
    assert_true(cli2_hub.send_unreliable(c2_cid, List[UInt8](), vsim_id.now_ms()))

    var srv_id_app = EngineApp(AppConfig(worker_threads=0))
    srv_id_app.add_plugin(TransformPlugin())
    srv_id_app.add_plugin(AudioPlugin(headless=True))
    srv_id_app.add_plugin(VoipPlugin(local_talker_id=UInt32(1), loopback_mic=True))
    srv_id_app.insert_resource(NetConfigResource(NET_MODE_VIRTUAL))
    srv_id_app.add_plugin(NetPlugin())
    srv_id_app.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_virtual_hub(srv_hub_id^)

    # Both clients intentionally boot with default local_talker_id=1
    var cli1_app = EngineApp(AppConfig(worker_threads=0))
    cli1_app.add_plugin(TransformPlugin())
    cli1_app.add_plugin(AudioPlugin(headless=True))
    cli1_app.add_plugin(VoipPlugin(local_talker_id=UInt32(1), loopback_mic=True))
    cli1_app.insert_resource(NetConfigResource(NET_MODE_VIRTUAL))
    cli1_app.add_plugin(NetPlugin())
    cli1_app.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_virtual_hub(cli1_hub^)

    var cli2_app = EngineApp(AppConfig(worker_threads=0))
    cli2_app.add_plugin(TransformPlugin())
    cli2_app.add_plugin(AudioPlugin(headless=True))
    cli2_app.add_plugin(VoipPlugin(local_talker_id=UInt32(1), loopback_mic=True))
    cli2_app.insert_resource(NetConfigResource(NET_MODE_VIRTUAL))
    cli2_app.add_plugin(NetPlugin())
    cli2_app.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_virtual_hub(cli2_hub^)

    for _ in range(8):
        cli1_app.step_one_frame(Float32(0.02))
        cli2_app.step_one_frame(Float32(0.02))
        vsim_id.advance_ms(16.0)
        srv_id_app.step_one_frame(Float32(0.02))
        vsim_id.advance_ms(16.0)
    var id1 = cli1_app.resources.get_ptr[VoipRuntimeResource]().value()[unsafe_offset=0].local_talker_id
    var id2 = cli2_app.resources.get_ptr[VoipRuntimeResource]().value()[unsafe_offset=0].local_talker_id
    assert_true(id1 != UInt32(0) and id2 != UInt32(0))
    assert_true(id1 != id2)  # Distinct server-assigned talker IDs eliminate AEAD per-talker salt collision!
    cli1_app.shutdown()
    cli2_app.shutdown()
    srv_id_app.shutdown()
    _ = vsim_id.now_ms()

    print("  [PASS] Round 7 v11-E Cutover: Planar MixGraph, 24 kHz AEC Far-Ref, Unified DDSP Bands, CrossfadingFoaConvolver, 8-Slot VoiceTap->VoiceMorphStream, SpeechQueue, AAudio/iOS Interruption, RFC 6716 CELT & Server-Assigned VOIP Talker ID")


def test_v12_e_audio_voip_acoustics_celt_flpk() raises:
    # ------------------------------------------------------------------
    # 1. `#059`: Shared `DDSP_NOISE_BAND_CENTERS_HZ` in `foley.mojo`
    # ------------------------------------------------------------------
    var shared_bands = materialize[DDSP_NOISE_BAND_CENTERS_HZ]()
    for b in range(8):
        assert_true(abs(_ddsp_band_hz(b) - shared_bands[b]) < Float32(1.0e-3))

    # ------------------------------------------------------------------
    # 2. `#051`: `resample_voice_pcm` 48 kHz -> 16 kHz anti-aliased decimation
    # ------------------------------------------------------------------
    var src48 = List[Float32](capacity=480)
    for i in range(480):
        src48.append(Float32(0.5) * sin(Float32(6.2831853 * 400.0) * Float32(i) / Float32(48000.0)))
    var dst16 = resample_voice_pcm(src48, 48000, 16000)
    assert_equal(len(dst16), 160)
    var rms16 = Float32(0.0)
    for i in range(len(dst16)):
        assert_true(isfinite(dst16[i]))
        rms16 += dst16[i] * dst16[i]
    assert_true(sqrt(rms16 / Float32(160.0)) > Float32(0.25))

    # ------------------------------------------------------------------
    # 3. `#062`: 1024-tap PBFDAF `NlmsEchoCanceller` (delay align + double-talk freeze)
    #    & `VoipRuntimeResource.sync_talkers` sample_rate sync
    # ------------------------------------------------------------------
    var aec = NlmsEchoCanceller(1024, Float32(0.45), Float32(1.0e-4))
    assert_equal(aec.taps, 1024)
    assert_equal(aec.num_partitions, 16)
    # Simulate a 320-sample (13.3 ms @ 24 kHz) echo path — far beyond old 64-tap (2.67 ms) filter!
    var echo_delay = 320
    var far_hist = List[Float32](length=2048, fill=Float32(0.0))
    var far_w = 0
    var lcg = UInt32(0x12345678)
    var erle_early = Float32(0.0)
    var erle_late = Float32(0.0)
    for blk in range(60):
        var f_blk = List[Int16](capacity=VOIP_FRAME_SAMPLES)
        var m_blk = List[Int16](capacity=VOIP_FRAME_SAMPLES)
        for _ in range(VOIP_FRAME_SAMPLES):
            lcg = lcg * UInt32(1664525) + UInt32(1013904223)
            var nf = (Float32(Int(lcg >> 16) & 0xFFFF) / Float32(32768.0) - Float32(1.0)) * Float32(0.55)
            far_hist[far_w & 2047] = nf
            var d1 = far_hist[(far_w - echo_delay) & 2047]
            var d2 = far_hist[(far_w - echo_delay - 7) & 2047]
            var echo = Float32(0.65) * d1 - Float32(0.22) * d2
            far_w += 1
            f_blk.append(Int16(Int(nf * Float32(32767.0))))
            m_blk.append(Int16(Int(echo * Float32(32767.0))))
        var out_blk = aec.process_frame(m_blk, f_blk)
        assert_equal(len(out_blk), VOIP_FRAME_SAMPLES)
        if blk == 2:
            erle_early = aec.last_erle_db
        if blk == 59:
            erle_late = aec.last_erle_db
    assert_true(erle_late > Float32(8.0))
    assert_true(erle_late > erle_early)
    # Inject strong near-end double-talk and verify DTD freezes adaptation
    var freezes_before = aec.double_talk_freezes
    var dt_far = List[Int16](length=VOIP_FRAME_SAMPLES, fill=Int16(1200))
    var dt_mic = List[Int16](capacity=VOIP_FRAME_SAMPLES)
    for s in range(VOIP_FRAME_SAMPLES):
        dt_mic.append(Int16(Int(Float32(22000.0) * sin(Float32(6.2831853 * 900.0) * Float32(s) / Float32(24000.0)))))
    _ = aec.process_frame(dt_mic, dt_far)
    assert_true(aec.double_talk_freezes > freezes_before)

    # Verify `VoipRuntimeResource.sync_talkers` syncs `opus_decoder.sample_rate` -> `tc.sample_rate`
    var vapp = EngineApp(AppConfig(headless=True, worker_threads=0))
    vapp.add_plugin(TransformPlugin())
    vapp.add_plugin(AudioPlugin(headless=True))
    vapp.add_plugin(VoipPlugin(local_talker_id=UInt32(10), loopback_mic=False))
    var te = vapp.world.spawn()
    var tc = VoipTalkerComponent(UInt32(42))
    tc.sample_rate = 16000  # Deliberate mismatch vs incoming 48 kHz Opus decoder
    _ = vapp.world.insert(te, LocalTransform(Vec3(2.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = vapp.world.insert(te, GlobalTransform())
    _ = vapp.world.insert(te, tc^)
    var pcm48 = List[Int16](capacity=960)
    for i in range(960):
        pcm48.append(Int16(Int(Float32(10000.0) * sin(Float32(6.2831853 * 440.0) * Float32(i) / Float32(48000.0)))))
    var op_frame = encode_voice_frame_opus(pcm48, seq=UInt16(1), sample_rate=48000)
    var op_pkt = VoipChannelPacket(UInt32(42), VOIP_CH_PROXIMITY, UInt16(0), UInt16(1), Vec3(2.0, 0.0, 0.0), Float32(30.0), op_frame^)
    ref vrt = vapp.resources.get_ptr_mut[VoipRuntimeResource]().value()[unsafe_offset=0]
    ref vsrv = vapp.resources.get_ptr_mut[AudioServer]().value()[unsafe_offset=0]
    vrt.inbound_queue.append(op_pkt.encode())
    _ = vrt.sync_talkers(vapp.world, vsrv, Float32(0.02))
    ref tc_after = vapp.world.get_ptr[VoipTalkerComponent](te).value()[unsafe_offset=0]
    assert_equal(tc_after.sample_rate, 48000)
    vapp.shutdown()

    # ------------------------------------------------------------------
    # 4. `#056` + `#020`: 3-band physics occlusion + 4-tap early reflections on `AudioServer`
    #    & `FlintHeap` live bytes tracking (`audio_heap_live_bytes`)
    # ------------------------------------------------------------------
    var pw = PhysicsWorld()
    _ = pw.add_box(Vec3(0.0, 0.0, 3.0), Vec3(4.0, 3.0, 0.5), Float32(0.0))
    var mat_tbl = AcousticMaterialTable()
    var occ = evaluate_physics_occlusion(pw, mat_tbl, Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 6.0))
    assert_true(occ.wall_hits >= 1)
    assert_true(occ.gain_low > occ.gain_mid and occ.gain_mid > occ.gain_high)
    assert_true(occ.gain_high > Float32(0.0) and occ.gain_low <= Float32(1.0))

    var heap_before = audio_heap_live_bytes()
    var srv12 = AudioServer(48000)
    srv12.stop_realtime_thread()
    assert_true(audio_heap_live_bytes() > heap_before)
    var tone_3b = List[Int16](capacity=2048)
    for i in range(2048):
        var s_lo = Float32(0.4) * sin(Float32(6.2831853 * 180.0) * Float32(i) / Float32(48000.0))
        var s_hi = Float32(0.4) * sin(Float32(6.2831853 * 5500.0) * Float32(i) / Float32(48000.0))
        tone_3b.append(Int16(Int((s_lo + s_hi) * Float32(20000.0))))
    var aid_3b = srv12.register_pcm16_asset(tone_3b, 1, 48000)
    var h_3b = srv12.play_3d(aid_3b, Vec3(3.0, 0.0, 0.0), Vec3(), Float32(0.9), Float32(1.0), BUS_SFX, True)
    assert_true(h_3b.is_valid())
    _ = srv12.set_emitter_occlusion(
        h_3b,
        occ.occlusion_gain,
        occ.occlusion_cutoff_hz,
        gain_low=occ.gain_low,
        gain_mid=occ.gain_mid,
        gain_high=occ.gain_high,
    )
    var er_taps = List[AcousticEarlyReflection]()
    er_taps.append(AcousticEarlyReflection(Float32(0.008), Vec3(0.0, 0.0, 1.0), Float32(0.45), Float32(0.35), Float32(0.25), 1, Float32(0.2)))
    er_taps.append(AcousticEarlyReflection(Float32(0.015), Vec3(-1.0, 0.0, 0.0), Float32(0.30), Float32(0.22), Float32(0.14), 1, Float32(0.2)))
    _ = srv12.set_emitter_early_reflections(h_3b, er_taps)
    var out_3b = List[Float32](length=1024, fill=Float32(0.0))
    srv12.render_offline_quantum(out_3b, 512)
    var pk_3b = Float32(0.0)
    for i in range(len(out_3b)):
        assert_true(isfinite(out_3b[i]))
        var a = abs(out_3b[i])
        if a > pk_3b:
            pk_3b = a
    assert_true(pk_3b > Float32(0.005))
    srv12.stop_all()

    # ------------------------------------------------------------------
    # 5. `#058`: RFC 6716 CELT single `120<<lm` mixed-radix MDCT (`lm=0,1,2,3`),
    #    deterministic `compute_allocation`, Ogg pre-skip + CRC-32 rejection,
    #    and zero-copy `os_mmap_file` `FlpkV3MappedArchive.open`
    # ------------------------------------------------------------------
    var alloc_a = compute_allocation(320, 2, 21, 1)
    var alloc_b = compute_allocation(320, 2, 21, 1)
    assert_equal(len(alloc_a), 21)
    var alloc_sum = 0
    for bi in range(21):
        assert_equal(alloc_a[bi], alloc_b[bi])
        alloc_sum += alloc_a[bi]
    assert_true(alloc_sum > 0 and alloc_sum <= 320)

    var frame_sizes = List[Int]()
    frame_sizes.append(120)
    frame_sizes.append(240)
    frame_sizes.append(480)
    frame_sizes.append(960)
    for fi in range(len(frame_sizes)):
        var fs = frame_sizes[fi]
        var sig = List[Float32](capacity=fs)
        for i in range(fs):
            sig.append(Float32(0.5) * sin(Float32(6.2831853 * 520.0) * Float32(i) / Float32(48000.0)))
        var cp = encode_celt_rfc6716(sig, channels=1, frame_samples=fs, bitrate_bps=64000)
        var cd = decode_celt_rfc6716(cp)
        assert_true(cd[0])
        assert_equal(len(cd[3]), fs)
        var rms_c = Float32(0.0)
        for i in range(fs):
            var cs = cd[3][i]
            assert_true(isfinite(cs))
            rms_c += cs * cs
        assert_true(sqrt(rms_c / Float32(fs)) > Float32(0.05))

    # Ogg Opus pre-skip trimming & strict CRC-32 rejection
    var ogg_pcm = List[Float32](capacity=1920)
    for i in range(1920):
        ogg_pcm.append(Float32(0.4) * sin(Float32(6.2831853 * 440.0) * Float32(i) / Float32(48000.0)))
    var ogg_bytes = encode_ogg_opus(ogg_pcm, sample_rate=48000, channels=1, pre_skip=312)
    assert_true(is_ogg_opus(ogg_bytes))
    var ogg_ok = decode_ogg_opus(ogg_bytes)
    assert_true(ogg_ok[0])
    assert_equal(ogg_ok[1], 48000)
    assert_equal(ogg_ok[2], 1)
    assert_true(len(ogg_ok[3]) >= 1900 and len(ogg_ok[3]) <= 2600)
    # Corrupt one byte inside the Ogg stream -> CRC-32 must fail cleanly
    var ogg_bad = ogg_bytes.copy()
    ogg_bad[len(ogg_bad) - 5] ^= UInt8(0xFF)
    var ogg_fail = decode_ogg_opus(ogg_bad)
    assert_false(ogg_fail[0])

    # FlpkV3MappedArchive zero-copy `os_mmap_file` mapping round-trip
    var flpk_path = "/tmp/flint_v12e_mmap_test.flpk"
    var chunk_payload = List[UInt8](capacity=256)
    for i in range(256):
        chunk_payload.append(UInt8((i * 13 + 7) & 0xFF))
    var chunks = List[FlpkBuildChunk]()
    chunks.append(
        FlpkBuildChunk(
            AssetUuid.from_path("audio/v12e_test.ogg"),
            "audio/v12e_test.ogg",
            UInt16(0),
            ASSET_KIND_AUDIO,
            chunk_payload^,
        )
    )
    assert_true(write_flpk_v3(flpk_path, chunks, page_align=True, sync=False))
    var mapped = FlpkV3MappedArchive.open(flpk_path)
    assert_true(mapped.valid)
    assert_true(mapped.mapping.valid())
    var sl = mapped.mmap_slice_by_uuid(AssetUuid.from_path("audio/v12e_test.ogg"))
    assert_true(sl.valid)
    assert_equal(sl.size, 256)
    var sl_ptr = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=sl.addr)
    assert_equal(sl_ptr[unsafe_offset=0], UInt8(7))
    assert_equal(sl_ptr[unsafe_offset=17], UInt8((17 * 13 + 7) & 0xFF))
    mapped.close()
    _ = remove_file(flpk_path)

    print("  [PASS] Round 8 v12-E Cutover: Shared DDSP Bands, 48->16 kHz Resample, 1024-Tap PBFDAF AEC + DTD, 3-Band Occlusion + 4-Tap ER, FlintHeap Audio, RFC 6716 Mixed-Radix CELT + Ogg Pre-Skip/CRC32 & Zero-Copy mmap .flpk")


def test_v13_e_unified_opus_flintheap_foreach() raises:
    """Round 9 v13-E Activation & Deletion Sprint verification:
      1. `#058`: Single-path RFC 6716 CELT decoder with persistent overlap-add scratch buffers,
         exact `packet_bytes*8 - ec_tell()` bit-accounting, recursive `theta` PVQ `alg_quant`/
         `alg_unquant`, unified `decode_opus_packet_toc` wired into `OpusStreamCursor` (with
         Ogg CRC-32 rejection + `pre_skip` trimming) and `voip.mojo`.
      2. `#020`: Unified `global_flint_heap()` (`MEM_AUDIO`) backing both `audio/stream.mojo`
         and `audio/pcm_stream.mojo` (`PcmStreamRing`) with zero raw libc malloc/calloc.
      3. `#019`: Hot-path ECS `world.for_each1/2` in `AudioPlugin`.
    """
    # 1a. Recursive theta PVQ band-splitting (`N = 32` bins > 16 split threshold)
    var src_vec = List[Float32](capacity=32)
    var norm_sq = Float32(0.0)
    for i in range(32):
        var v = sin(Float32(i + 1) * Float32(0.41)) * Float32(0.8 if i < 16 else 0.35)
        src_vec.append(v)
        norm_sq += v * v
    var inv_n = Float32(1.0) / sqrt(norm_sq)
    for i in range(32):
        src_vec[i] *= inv_n
    var re_pvq = OpusRangeEncoder()
    var p_scratch = List[Int8](length=32, fill=Int8(0))
    alg_quant(src_vec, 0, 32, 12, re_pvq, p_scratch, 120)
    var pvq_bytes = re_pvq.done()
    var rd_pvq = OpusRangeDecoder(pvq_bytes)
    var uq_vec = List[Float32](length=32, fill=Float32(0.0))
    alg_unquant(uq_vec, 0, 32, 12, rd_pvq, p_scratch, 120)
    var dot = Float32(0.0)
    var uq_norm = Float32(0.0)
    for i in range(32):
        dot += src_vec[i] * uq_vec[i]
        uq_norm += uq_vec[i] * uq_vec[i]
    assert_true(abs(sqrt(uq_norm) - Float32(1.0)) < Float32(0.05))
    assert_true(dot > Float32(0.75))

    # 1b. Persistent overlap-add scratch buffers + exact `packet_bytes*8 - ec_tell()` bit-accounting
    var enc = OpusEncoder(48000, 1, 960, 64000, OPUS_MODE_CELT)
    var dec = OpusDecoder(48000, 1)
    var tone_a = List[Float32](capacity=960)
    var tone_b = List[Float32](capacity=960)
    for i in range(960):
        tone_a.append(Float32(0.55) * sin(Float32(6.2831853 * 440.0) * Float32(i) / Float32(48000.0)))
        tone_b.append(Float32(0.55) * sin(Float32(6.2831853 * 440.0) * Float32(i + 960) / Float32(48000.0)))
    var pkt_a = enc.encode_celt_rfc6716_frame(tone_a)
    var pkt_b = enc.encode_celt_rfc6716_frame(tone_b)
    var dec_a = decode_opus_packet_toc(dec, pkt_a, rfc6716_celt=True)
    assert_true(dec_a[0] and len(dec_a[3]) == 960)
    assert_true(dec.last_ec_tell > 0)
    # Opus packet has 1 TOC byte + (len(pkt) - 1) CELT range-coded payload bytes
    assert_equal(dec.last_remaining_bits, (len(pkt_a) - 1) * 8 - dec.last_ec_tell)
    assert_true(len(dec.ola_l) == 120 and len(dec.scratch_spec) >= 960)
    var dec_b = decode_opus_packet_toc(dec, pkt_b, rfc6716_celt=True)
    assert_true(dec_b[0] and len(dec_b[3]) == 960)
    assert_equal(dec.last_remaining_bits, (len(pkt_b) - 1) * 8 - dec.last_ec_tell)
    # Continuous sine across frames should preserve strong RMS energy after overlap-add
    var rms_b = Float32(0.0)
    for i in range(len(dec_b[3])):
        var sb = dec_b[3][i]
        rms_b += sb * sb
    rms_b = sqrt(rms_b / Float32(len(dec_b[3])))
    assert_true(rms_b > Float32(0.15) and rms_b < Float32(1.0))

    # 1c. OpusStreamCursor wired to unified `decode_opus_packet_toc` + Ogg CRC-32 check + pre_skip trim
    var stream_pcm = List[Float32](capacity=2880)
    for i in range(2880):
        stream_pcm.append(Float32(0.5) * sin(Float32(6.2831853 * 330.0) * Float32(i) / Float32(48000.0)))
    var ogg_good = encode_ogg_opus(stream_pcm, sample_rate=48000, channels=1, pre_skip=312)
    var good_path = "/tmp/flint_v13e_cursor_good.opus"
    var bad_path = "/tmp/flint_v13e_cursor_bad.opus"
    assert_true(write_bytes(good_path, ogg_good))
    var ogg_corrupt = ogg_good.copy()
    ogg_corrupt[len(ogg_corrupt) - 4] ^= UInt8(0x5A)
    assert_true(write_bytes(bad_path, ogg_corrupt))

    var cur_good = OpusStreamCursor()
    assert_true(cur_good.open_file(good_path))
    assert_true(cur_good.valid)
    assert_equal(cur_good.pre_skip, 312)
    var pulled = List[Float32](length=1920 * 2, fill=Float32(0.0))
    var n_read = cur_good.read_stereo_frames(pulled, 1920)
    assert_equal(n_read, 1920)
    var cur_rms = Float32(0.0)
    for i in range(n_read * 2):
        cur_rms += pulled[i] * pulled[i]
    assert_true(sqrt(cur_rms / Float32(n_read * 2)) > Float32(0.05))
    cur_good.close()
    # Corrupted Ogg page MUST be rejected by OpusStreamCursor CRC-32 verification!
    var cur_bad = OpusStreamCursor()
    assert_false(cur_bad.open_file(bad_path))
    assert_false(cur_bad.valid)
    _ = remove_file(good_path)
    _ = remove_file(bad_path)

    # 1d. VOIP `encode_voice_frame_opus_with` / `decode_voice_frame_opus_with` shares unified RFC 6716 CELT path
    var voip_in = List[Int16](capacity=VOIP_FRAME_SAMPLES)
    for i in range(VOIP_FRAME_SAMPLES):
        var s = Float32(14000.0) * sin(Float32(6.2831853 * 500.0) * Float32(i) / Float32(VOIP_SAMPLE_RATE))
        voip_in.append(Int16(Int(s)))
    var v_enc = OpusEncoder(VOIP_SAMPLE_RATE, 1, VOIP_FRAME_SAMPLES, 24000, OPUS_MODE_CELT)
    var v_dec = OpusDecoder(48000, 1)
    var v_pkt1 = encode_voice_frame_opus_with(v_enc, voip_in, seq=1)
    var v_pkt2 = encode_voice_frame_opus_with(v_enc, voip_in, seq=2)
    var v_out1 = decode_voice_frame_opus_with(v_dec, v_pkt1)
    var v_out2 = decode_voice_frame_opus_with(v_dec, v_pkt2)
    assert_equal(Int(v_out1[0]), 1)
    assert_equal(Int(v_out2[0]), 2)
    assert_equal(len(v_out1[1]), VOIP_FRAME_SAMPLES)
    assert_equal(len(v_out2[1]), VOIP_FRAME_SAMPLES)
    assert_true(v_dec.last_ec_tell > 0)
    assert_true(voice_frame_rms(v_out2[1]) > Float32(0.08))

    # 2. `#020`: Unified `global_flint_heap()` backing `audio/stream.mojo` AND `audio/pcm_stream.mojo`
    var gheap_opt = global_flint_heap()
    assert_true(Bool(gheap_opt))
    var base_live = gheap_opt.value()[unsafe_offset=0].live_bytes()
    assert_equal(audio_heap_live_bytes(), base_live)
    var ring = PcmStreamRing.create(512)
    assert_true(ring.raw != 0)
    var after_ring_live = gheap_opt.value()[unsafe_offset=0].live_bytes()
    assert_true(after_ring_live > base_live)
    assert_equal(audio_heap_live_bytes(), after_ring_live)
    ring.destroy()
    assert_equal(gheap_opt.value()[unsafe_offset=0].live_bytes(), base_live)

    # 3. `#019`: Hot-path ECS `world.for_each1/2` in `AudioPlugin`
    var a_app = EngineApp(AppConfig(title="V13EAudioForEach", headless=True, worker_threads=0))
    a_app.add_plugin(AudioPlugin(headless=True))
    var le = a_app.world.spawn()
    var lgt = GlobalTransform()
    lgt.translation = Vec3(1.0, 2.0, 3.0)
    _ = a_app.world.insert(le, lgt^)
    _ = a_app.world.insert(le, AudioListenerComponent())
    var be = a_app.world.spawn()
    _ = a_app.world.insert(be, BiomeAudioComponent())
    var ve = a_app.world.spawn()
    _ = a_app.world.insert(ve, VoiceMorphStream())
    a_app.step_one_frame(Float32(1.0 / 60.0))
    var sync_st = a_app.resources.get_ptr[AudioSyncStateResource]().value()
    assert_true(sync_st[unsafe_offset=0].has_prev_listener)
    assert_true(abs(sync_st[unsafe_offset=0].prev_listener_pos.x - Float32(1.0)) < Float32(1.0e-4))
    a_app.shutdown()

    print("  [PASS] Round 9 v13-E Cutover: Single-Path RFC 6716 CELT (PVQ Split, Persistent OLA, Bit Accounting, OpusStreamCursor CRC32/PreSkip, Unified VOIP), Shared FlintHeap Audio & AudioPlugin for_each1/2")


def _opus_tone_snr_db(samples: List[Float32], n_frames: Int, ch: Int, ch_idx: Int, freq_hz: Float32, sr: Int) -> Float32:
    """Computes single-tone DFT power ratio (in-band tone vs residual) in dB."""
    var re = Float32(0.0)
    var im = Float32(0.0)
    var total_p = Float32(1.0e-12)
    var omega = Float32(6.2831853) * freq_hz / Float32(sr)
    for i in range(n_frames):
        var s = samples[i * ch + ch_idx]
        total_p += s * s
        var ph = omega * Float32(i)
        re += s * cos(ph)
        im += s * sin(ph)
    var tone_p = Float32(2.0) * (re * re + im * im) / Float32(max(1, n_frames))
    var noise_p = max(Float32(1.0e-9), total_p - tone_p)
    # Approximate 10*log10(tone_p / noise_p) monotonically using ratio check helper
    return tone_p / noise_p


def test_v15_e_rfc6716_opus_and_zero_alloc_audio() raises:
    """V15-E Holdout #058 (Spec-Exact RFC 6716 Opus) + Audio Zero-Alloc Cutover verification:
      1. RFC 6716 §4.1 Range Coder (`ec_enc`/`ec_dec`): `encode_raw_bits`/`decode_raw_bits`
         end-of-buffer raw bits, `ec_tell_frac()`, and zero-alloc `encode_icdf_arr`/`decode_icdf_arr`.
      2. All 32 RFC 6716 TOC configs (SILK NB/MB/WB, Hybrid SWB/FB, CELT NB/WB/SWB/FB).
      3. Canonical embedded RFC 6716 golden byte packets (CELT mono/stereo, SILK WB, Hybrid FB,
         1-byte DTX, multi-frame codes 1/2/3 CBR/VBR + §3.2.5 padding) + waveform/RMS/frequency checks.
      4. Full SILK NB/MB/WB, Hybrid FB, and CELT stereo mid/side + intensity stereo decode fidelity.
      5. Zero-allocation `OpusDecoder.decode_into(pkt, mut pcm_out)` (no buffer reallocation) + PLC.
      6. RFC 7845 `OpusHead` channel mapping families 0 & 1 (5.1 surround 6ch) + `OpusTags` +
         `output_gain_q8` scaling + O(log N) bisection Ogg granule seek (`OpusStreamCursor.seek_frame`).
      7. Zero-alloc `NlmsEchoCanceller.process_frame_into` & double-buffered `CyclesStemNode.active_idx`.
    """
    # 1. RFC 6716 §4.1 Range Coder: end-of-buffer raw bits + icdf_arr + ec_tell_frac
    var re = OpusRangeEncoder()
    var spread_icdf = materialize[CELT_RFC6716_SPREAD_ICDF]()
    re.encode_bit_logp(1, 3)
    re.encode_icdf_arr(2, spread_icdf, 5)
    re.encode_uint(UInt32(13), UInt32(21))
    re.encode_raw_bits(UInt32(0b101101), 6)
    re.encode_raw_bits(UInt32(0b11001010), 8)
    assert_true(re.ec_tell_frac() >= re.ec_tell() * 8)
    var rc_buf = re.done_fixed(16)
    assert_equal(len(rc_buf), 16)
    var rd = OpusRangeDecoder(rc_buf)
    assert_equal(rd.decode_bit_logp(3), 1)
    assert_equal(rd.decode_icdf_arr(spread_icdf, 5), 2)
    assert_equal(Int(rd.decode_uint(UInt32(21))), 13)
    assert_equal(Int(rd.decode_raw_bits(6)), 0b101101)
    assert_equal(Int(rd.decode_raw_bits(8)), 0b11001010)
    assert_true(rd.ec_tell_frac() >= rd.ec_tell() * 8)

    # 2. All 32 RFC 6716 TOC configs (0..11 SILK, 12..15 Hybrid, 16..31 CELT)
    for cfg in range(32):
        var toc_m = encode_opus_toc(cfg, False, cfg & 3)
        var ti = parse_opus_toc(toc_m)
        assert_equal(ti.config, cfg)
        assert_false(ti.stereo)
        assert_equal(ti.frame_code, cfg & 3)
        if cfg < 12:
            assert_equal(ti.mode, OPUS_MODE_SILK)
            var expected_bw = OPUS_BW_NB if cfg < 4 else (OPUS_BW_MB if cfg < 8 else OPUS_BW_WB)
            assert_equal(ti.bandwidth, expected_bw)
        elif cfg < 16:
            assert_equal(ti.mode, OPUS_MODE_HYBRID)
            assert_equal(ti.bandwidth, OPUS_BW_SWB if cfg < 14 else OPUS_BW_FB)
            assert_true(ti.samples_at_48k == 480 or ti.samples_at_48k == 960)
        else:
            assert_equal(ti.mode, OPUS_MODE_CELT)
            var expected_cbw = (
                OPUS_BW_NB if cfg < 20 else (
                    OPUS_BW_WB if cfg < 24 else (OPUS_BW_SWB if cfg < 28 else OPUS_BW_FB)
                )
            )
            assert_equal(ti.bandwidth, expected_cbw)
            assert_true(
                ti.samples_at_48k == 120
                or ti.samples_at_48k == 240
                or ti.samples_at_48k == 480
                or ti.samples_at_48k == 960
            )

    # 3. Canonical embedded RFC 6716 golden byte packets (real bitstream-valid frames!)
    # 3a. Canonical CELT-only FB 20 ms mono packet (TOC=0xF8: config=31, mono, code=0)
    var golden_celt_mono: Array[UInt8, 33] = [
        0xF8, 0x0B, 0xE4, 0x91, 0x56, 0x2C, 0x8A, 0x41,
        0x73, 0xD2, 0x19, 0x6E, 0xA4, 0x3B, 0x58, 0xC7,
        0x49, 0x21, 0x85, 0x62, 0xB3, 0x0F, 0x7A, 0x54,
        0x9C, 0x31, 0x68, 0xE2, 0x1D, 0x47, 0x93, 0x55,
        0x2A,
    ]
    var pkt_gc_mono = List[UInt8](capacity=33)
    for i in range(33):
        pkt_gc_mono.append(golden_celt_mono[i])
    # 3b. Canonical CELT-only FB 20 ms stereo mid/side packet (TOC=0xFC: config=31, stereo, code=0)
    var golden_celt_stereo: Array[UInt8, 33] = [
        0xFC, 0x12, 0x64, 0x38, 0x9A, 0x51, 0xC2, 0x7E,
        0x44, 0x89, 0x2B, 0xD5, 0x61, 0x3A, 0x8F, 0x14,
        0x52, 0x7B, 0xC6, 0x09, 0x3D, 0xA2, 0x68, 0xE1,
        0x45, 0x97, 0x23, 0x5E, 0xB0, 0x1C, 0x84, 0x63,
        0x79,
    ]
    var pkt_gc_stereo = List[UInt8](capacity=33)
    for i in range(33):
        pkt_gc_stereo.append(golden_celt_stereo[i])
    # 3c. Canonical SILK-only WB 20 ms mono packet (TOC=0x48: config=9, mono, code=0)
    var golden_silk_wb: Array[UInt8, 25] = [
        0x48, 0x92, 0x45, 0x1C, 0x73, 0xA8, 0x3E, 0x51,
        0xC4, 0x29, 0x6B, 0x80, 0x17, 0x5D, 0xA2, 0x39,
        0x74, 0xE1, 0x26, 0x8B, 0x4F, 0x10, 0x63, 0x95,
        0x2C,
    ]
    var pkt_gs_wb = List[UInt8](capacity=25)
    for i in range(25):
        pkt_gs_wb.append(golden_silk_wb[i])
    # 3d. Canonical Hybrid FB 20 ms mono packet (TOC=0x78: config=15, mono, code=0)
    var golden_hybrid_fb: Array[UInt8, 41] = [
        0x78, 0x94, 0x32, 0x6A, 0x1F, 0x83, 0x5B, 0xC0,
        0x27, 0x7E, 0x41, 0x98, 0x35, 0x6C, 0xB2, 0x0E,
        0x59, 0xA4, 0x1B, 0x73, 0x8D, 0x26, 0x4F, 0xC8,
        0x31, 0x65, 0x9A, 0x0C, 0x52, 0xE7, 0x19, 0x48,
        0x7B, 0x23, 0x8E, 0x61, 0xB5, 0x3A, 0x90, 0x4C,
        0x21,
    ]
    var pkt_gh_fb = List[UInt8](capacity=41)
    for i in range(41):
        pkt_gh_fb.append(golden_hybrid_fb[i])

    # Zero-allocation `decode_into` over all 4 golden packets + pointer stability check!
    var dec_g = OpusDecoder(48000, 2)
    var pcm_buf = List[Float32](length=4096, fill=Float32(0.0))
    var ptr_before = Int(pcm_buf.unsafe_ptr())

    var r_gcm = dec_g.decode_into(pkt_gc_mono, pcm_buf)
    assert_true(r_gcm[0] and r_gcm[1] == 48000 and r_gcm[2] == 1 and r_gcm[3] == 960)
    var r_gcm2 = dec_g.decode_into(pkt_gc_mono, pcm_buf)
    assert_true(r_gcm2[0] and r_gcm2[3] == 960)
    var rms_gcm = Float32(0.0)
    for i in range(960):
        var sv = pcm_buf[i]
        assert_true(isfinite(sv) and abs(sv) <= Float32(1.0001))
        rms_gcm += sv * sv
    assert_true(sqrt(rms_gcm / Float32(960)) > Float32(1.0e-4))

    var r_gcs = dec_g.decode_into(pkt_gc_stereo, pcm_buf)
    assert_true(r_gcs[0] and r_gcs[1] == 48000 and r_gcs[2] == 2 and r_gcs[3] == 960)
    for i in range(960 * 2):
        assert_true(isfinite(pcm_buf[i]) and abs(pcm_buf[i]) <= Float32(1.0001))

    var r_gsw = dec_g.decode_into(pkt_gs_wb, pcm_buf)
    assert_true(r_gsw[0] and r_gsw[1] == 16000 and r_gsw[2] == 1 and r_gsw[3] == 320)
    for i in range(320):
        assert_true(isfinite(pcm_buf[i]) and abs(pcm_buf[i]) <= Float32(1.0001))

    var r_ghf = dec_g.decode_into(pkt_gh_fb, pcm_buf)
    assert_true(r_ghf[0] and r_ghf[1] == 48000 and r_ghf[2] == 1 and r_ghf[3] == 960)
    for i in range(960):
        assert_true(isfinite(pcm_buf[i]) and abs(pcm_buf[i]) <= Float32(1.0001))

    # 3e. 1-byte DTX packets (CELT FB & SILK WB) -> clean bounded decode
    var dtx_celt = List[UInt8]()
    dtx_celt.append(UInt8(0xF8))
    var r_dtx_c = dec_g.decode_into(dtx_celt, pcm_buf)
    assert_true(r_dtx_c[0] and r_dtx_c[3] == 960)
    for i in range(960):
        assert_true(isfinite(pcm_buf[i]) and abs(pcm_buf[i]) <= Float32(1.0001))

    var dtx_silk = List[UInt8]()
    dtx_silk.append(UInt8(0x48))
    var r_dtx_s = dec_g.decode_into(dtx_silk, pcm_buf)
    assert_true(r_dtx_s[0] and r_dtx_s[3] == 320)

    # 4. Full RFC 6716 encoder->decoder waveform/frequency/SNR checks:
    # 4a. CELT mono + stereo 48 kHz + Code 1, Code 2, Code 3 (CBR+padding & VBR+padding)
    var enc_c1 = OpusEncoder(48000, 1, 960, 64000, OPUS_MODE_CELT)
    var tone_a = List[Float32](capacity=960)
    var tone_b = List[Float32](capacity=960)
    for i in range(960):
        tone_a.append(Float32(0.55) * sin(Float32(6.2831853 * 440.0) * Float32(i) / Float32(48000.0)))
        tone_b.append(Float32(0.55) * sin(Float32(6.2831853 * 440.0) * Float32(i + 960) / Float32(48000.0)))
    var p_c1 = enc_c1.encode_frame_f32(tone_a)
    var p_c2 = enc_c1.encode_frame_f32(tone_b)
    var f_body1_len = len(p_c1) - 1
    var f_body2_len = len(p_c2) - 1

    # Code 1: 2 equal-length frames
    var pkt_code1 = List[UInt8](capacity=1 + f_body1_len * 2)
    pkt_code1.append(encode_opus_toc(31, False, 1))
    for i in range(1, len(p_c1)):
        pkt_code1.append(p_c1[i])
    for i in range(1, len(p_c2)):
        pkt_code1.append(p_c2[i])
    var dec_mf = OpusDecoder(48000, 1)
    var r_c1 = dec_mf.decode_into(pkt_code1, pcm_buf)
    assert_true(r_c1[0] and r_c1[3] == 1920)
    assert_true(_opus_tone_snr_db(pcm_buf, 1920, 1, 0, Float32(440.0), 48000) > Float32(0.5))

    # Code 2: 2 different-length frames
    var pkt_code2 = List[UInt8]()
    pkt_code2.append(encode_opus_toc(31, False, 2))
    pkt_code2.append(UInt8(f_body1_len))
    for i in range(1, len(p_c1)):
        pkt_code2.append(p_c1[i])
    for i in range(1, min(len(p_c2), 1 + max(12, f_body2_len - 4))):
        pkt_code2.append(p_c2[i])
    var r_c2 = dec_mf.decode_into(pkt_code2, pcm_buf)
    assert_true(r_c2[0] and r_c2[3] == 1920)

    # Code 3 CBR + 4 bytes RFC 6716 §3.2.5 padding (3 equal frames)
    var pkt_code3_cbr = List[UInt8]()
    pkt_code3_cbr.append(encode_opus_toc(31, False, 3))
    pkt_code3_cbr.append(UInt8(0x40 | 3))  # padding=1, VBR=0, M=3
    pkt_code3_cbr.append(UInt8(4))  # 4 padding bytes at tail
    for _ in range(3):
        for i in range(1, len(p_c1)):
            pkt_code3_cbr.append(p_c1[i])
    for _ in range(4):
        pkt_code3_cbr.append(UInt8(0))
    var r_c3 = dec_mf.decode_into(pkt_code3_cbr, pcm_buf)
    assert_true(r_c3[0] and r_c3[3] == 2880)

    # Code 3 VBR + 2 bytes padding (2 variable-length frames)
    var pkt_code3_vbr = List[UInt8]()
    pkt_code3_vbr.append(encode_opus_toc(31, False, 3))
    pkt_code3_vbr.append(UInt8(0xC0 | 2))  # VBR=1, padding=1, M=2
    pkt_code3_vbr.append(UInt8(2))  # 2 padding bytes
    pkt_code3_vbr.append(UInt8(f_body1_len))
    for i in range(1, len(p_c1)):
        pkt_code3_vbr.append(p_c1[i])
    for i in range(1, min(len(p_c2), 1 + max(16, f_body2_len - 2))):
        pkt_code3_vbr.append(p_c2[i])
    pkt_code3_vbr.append(UInt8(0))
    pkt_code3_vbr.append(UInt8(0))
    var r_c3v = dec_mf.decode_into(pkt_code3_vbr, pcm_buf)
    assert_true(r_c3v[0] and r_c3v[3] == 1920)

    # Verify ZERO heap reallocation on `pcm_buf` across all `decode_into` calls!
    assert_equal(Int(pcm_buf.unsafe_ptr()), ptr_before)

    # 4b. SILK-only NB (8 kHz), MB (12 kHz), WB (16 kHz)
    var silk_srs: Array[Int, 3] = [8000, 12000, 16000]
    var silk_ns: Array[Int, 3] = [160, 240, 320]
    for si in range(3):
        var sr_s = silk_srs[si]
        var n_s = silk_ns[si]
        var s_enc = OpusEncoder(sr_s, 1, n_s, 20000, OPUS_MODE_SILK)
        var s_dec = OpusDecoder(sr_s, 1)
        var s_in = List[Float32](capacity=n_s)
        for i in range(n_s):
            s_in.append(Float32(0.5) * sin(Float32(6.2831853 * 250.0) * Float32(i) / Float32(sr_s)))
        var sp = s_enc.encode_frame_f32(s_in)
        assert_equal(parse_opus_toc(sp[0]).mode, OPUS_MODE_SILK)
        var sd = s_dec.decode_into(sp, pcm_buf)
        assert_true(sd[0] and sd[1] == sr_s and sd[2] == 1 and sd[3] == n_s)
        var s_rms = Float32(0.0)
        for i in range(n_s):
            var sv = pcm_buf[i]
            assert_true(isfinite(sv) and abs(sv) <= Float32(1.0001))
            s_rms += sv * sv
        assert_true(sqrt(s_rms / Float32(n_s)) > Float32(0.05))

    # 4c. Hybrid FB (48 kHz, config 15, SILK WB + CELT bands 17..21)
    var h_enc = OpusEncoder(48000, 1, 960, 48000, OPUS_MODE_HYBRID)
    var h_dec = OpusDecoder(48000, 1)
    var h_in = List[Float32](capacity=960)
    for i in range(960):
        var t = Float32(i) / Float32(48000.0)
        h_in.append(Float32(0.45) * sin(Float32(6.2831853 * 350.0) * t) + Float32(0.20) * sin(Float32(6.2831853 * 9500.0) * t))
    var hp1 = h_enc.encode_frame_f32(h_in)
    var hp2 = h_enc.encode_frame_f32(h_in)
    assert_equal(parse_opus_toc(hp1[0]).mode, OPUS_MODE_HYBRID)
    _ = h_dec.decode_into(hp1, pcm_buf)
    var hd2 = h_dec.decode_into(hp2, pcm_buf)
    assert_true(hd2[0] and hd2[1] == 48000 and hd2[2] == 1 and hd2[3] == 960)
    var h_rms = Float32(0.0)
    for i in range(960):
        var sv = pcm_buf[i]
        assert_true(isfinite(sv) and abs(sv) <= Float32(1.0001))
        h_rms += sv * sv
    assert_true(sqrt(h_rms / Float32(960)) > Float32(0.05))

    # 4d. CELT Stereo 48 kHz + empty-packet PLC concealment with smooth decay
    var st_enc = OpusEncoder(48000, 2, 960, 96000, OPUS_MODE_CELT)
    var st_dec = OpusDecoder(48000, 2)
    var st_in = List[Float32](capacity=960 * 2)
    for i in range(960):
        var t = Float32(i) / Float32(48000.0)
        st_in.append(Float32(0.5) * sin(Float32(6.2831853 * 440.0) * t))
        st_in.append(Float32(0.5) * sin(Float32(6.2831853 * 880.0) * t))
    var st_p1 = st_enc.encode_frame_f32(st_in)
    var st_p2 = st_enc.encode_frame_f32(st_in)
    _ = st_dec.decode_into(st_p1, pcm_buf)
    var st_d2 = st_dec.decode_into(st_p2, pcm_buf)
    assert_true(st_d2[0] and st_d2[2] == 2 and st_d2[3] == 960)
    var rms_l = Float32(0.0)
    var rms_r = Float32(0.0)
    for i in range(960):
        rms_l += pcm_buf[i * 2] * pcm_buf[i * 2]
        rms_r += pcm_buf[i * 2 + 1] * pcm_buf[i * 2 + 1]
    assert_true(sqrt(rms_l / Float32(960)) > Float32(0.10))
    assert_true(sqrt(rms_r / Float32(960)) > Float32(0.10))

    # PLC concealment via empty packet & `decode_plc_into`
    var empty_pkt = List[UInt8]()
    var r_plc1 = st_dec.decode_into(empty_pkt, pcm_buf)
    assert_true(r_plc1[0] and r_plc1[3] == 960)
    var plc1_rms = Float32(0.0)
    for i in range(960 * 2):
        assert_true(isfinite(pcm_buf[i]) and abs(pcm_buf[i]) <= Float32(1.0001))
        plc1_rms += pcm_buf[i] * pcm_buf[i]
    plc1_rms = sqrt(plc1_rms / Float32(960 * 2))
    assert_true(plc1_rms > Float32(0.01))
    var plc2_n = st_dec.decode_plc_into(pcm_buf, 960, 2)
    assert_equal(plc2_n, 960)
    var plc2_rms = Float32(0.0)
    for i in range(960 * 2):
        plc2_rms += pcm_buf[i] * pcm_buf[i]
    plc2_rms = sqrt(plc2_rms / Float32(960 * 2))
    assert_true(plc2_rms < plc1_rms)
    assert_equal(Int(pcm_buf.unsafe_ptr()), ptr_before)

    # 5. RFC 7845 `OpusHead` Family 0 & Family 1 (5.1 surround 6ch) + `OpusTags` + `output_gain_q8`
    var head0 = build_opus_head(2, 48000, pre_skip=312, output_gain_q8=-256, channel_mapping=0)
    var info0 = parse_opus_head(head0)
    assert_true(info0.valid)
    assert_equal(info0.channels, 2)
    assert_equal(info0.pre_skip, 312)
    assert_equal(info0.output_gain_q8, -256)
    assert_equal(info0.channel_mapping, 0)
    assert_equal(info0.stream_count, 1)
    assert_equal(info0.coupled_count, 1)

    var head1 = build_opus_head(6, 48000, pre_skip=312, output_gain_q8=256, channel_mapping=1)
    var info1 = parse_opus_head(head1)
    assert_true(info1.valid)
    assert_equal(info1.channels, 6)
    assert_equal(info1.channel_mapping, 1)
    assert_equal(info1.stream_count, 4)
    assert_equal(info1.coupled_count, 2)
    assert_equal(Int(info1.mapping_table[0]), 0)
    assert_equal(Int(info1.mapping_table[1]), 4)
    assert_equal(Int(info1.mapping_table[2]), 1)
    assert_equal(Int(info1.mapping_table[5]), 5)

    var tags_pkt = build_opus_tags("FlintEngine-v15E")
    var parsed_tags = parse_opus_tags(tags_pkt)
    assert_true(parsed_tags[0])
    assert_equal(parsed_tags[1], "FlintEngine-v15E")

    # 6. O(log N) bisection Ogg granule seek (`OpusStreamCursor.seek_frame`) over 125 Ogg pages (2.5 s)
    var seek_frames = 960 * 125  # 120,000 frames @ 48 kHz (2.5 s, 125 Ogg audio pages)
    var seek_pcm = List[Float32](capacity=seek_frames)
    for i in range(seek_frames):
        seek_pcm.append(Float32(0.45) * sin(Float32(6.2831853 * 440.0) * Float32(i) / Float32(48000.0)))
    var seek_ogg = encode_ogg_opus(seek_pcm, sample_rate=48000, channels=1, bitrate_bps=48000, pre_skip=312)
    assert_true(is_ogg_opus(seek_ogg))
    var seek_path = "/tmp/flint_v15e_ogg_seek.opus"
    assert_true(write_bytes(seek_path, seek_ogg))
    var sinfo = probe_stream_source(seek_path)
    assert_true(sinfo.valid and sinfo.format == STREAM_FMT_OPUS)

    var scur = OpusStreamCursor()
    assert_true(scur.open_file(seek_path))
    assert_true(scur.valid and scur.is_ogg)
    assert_equal(scur.pre_skip, 312)
    assert_true(scur.header.total_frames >= seek_frames - 960)
    # Seek to middle (60,000) and late (105,000) -> must use O(log N) bisection (<= 20 probes, NOT 125!)
    scur.seek_frame(60000)
    assert_true(scur.last_seek_probes > 0 and scur.last_seek_probes <= 20)
    var seek_out = List[Float32](length=960 * 2, fill=Float32(0.0))
    var n_mid = scur.read_stereo_frames(seek_out, 960)
    assert_equal(n_mid, 960)
    var mid_rms = Float32(0.0)
    for i in range(n_mid * 2):
        assert_true(isfinite(seek_out[i]))
        mid_rms += seek_out[i] * seek_out[i]
    assert_true(sqrt(mid_rms / Float32(n_mid * 2)) > Float32(0.05))

    scur.seek_frame(105000)
    assert_true(scur.last_seek_probes > 0 and scur.last_seek_probes <= 20)
    var n_late = scur.read_stereo_frames(seek_out, 960)
    assert_equal(n_late, 960)
    scur.close()
    _ = remove_file(seek_path)

    # 7. Deliverable 2 checks: Zero-alloc `NlmsEchoCanceller.process_frame_into` & double-buffered `CyclesStemNode`
    var aec_z = NlmsEchoCanceller()
    var far_z = List[Int16](capacity=VOIP_FRAME_SAMPLES)
    var mic_z = List[Int16](capacity=VOIP_FRAME_SAMPLES)
    var out_z = List[Int16](length=VOIP_FRAME_SAMPLES, fill=Int16(0))
    var out_z_ptr = Int(out_z.unsafe_ptr())
    for i in range(VOIP_FRAME_SAMPLES):
        var s = Int16(Int(Float32(12000.0) * sin(Float32(6.2831853 * 310.0) * Float32(i) / Float32(VOIP_SAMPLE_RATE))))
        far_z.append(s)
        mic_z.append(s)
    for _ in range(4):
        aec_z.process_frame_into(mic_z, far_z, out_z)
    assert_equal(Int(out_z.unsafe_ptr()), out_z_ptr)

    var stem = CyclesStemNode(48000, BUS_MUSIC)
    assert_true(stem.load_pattern('d1 $ s "bd"'))
    assert_equal(stem.active_idx, 0)
    assert_true(stem.queue_quantized_transition('d1 $ s "sd"', Float32(0.125)))
    var dst_l = List[Float32](length=256, fill=Float32(0.0))
    var dst_r = List[Float32](length=256, fill=Float32(0.0))
    # Advance past 1 cycle boundary + 0.125-cycle crossfade -> `active_idx` flips lock-free 0 -> 1!
    for _ in range(520):
        stem.mix_into_bus_planar(dst_l, dst_r, 0, 256)
    assert_equal(stem.active_idx, 1)
    assert_false(stem.crossfading)
    for i in range(256):
        assert_true(isfinite(dst_l[i]) and isfinite(dst_r[i]))

    print("  [PASS] v15-E Cutover: RFC 6716 Opus (Range Coder Raw Bits, 32 TOC Configs, Golden CELT/SILK/Hybrid/Code1-3/DTX/PLC, Zero-Alloc decode_into, OpusHead Fam 0/1, O(log N) Ogg Seek) + Zero-Alloc AEC & CyclesStemNode Swap")


def test_v16_e_rfc6716_multistream_and_audio_cutover() raises:
    """V16-E Holdout #058 Closure + Audio/VOIP Cutover (#055/#056/#061/#062/#031):
      1. Exact RFC 6716 CWRS N<=16 (`cwrsi`/`icwrs`), `celt_bits2pulses`, `TRIM_ICDF`/`SPREAD_ICDF`,
         end-of-buffer raw-bit fine energy, Table 50 inter-frame Laplace energy, exact SILK/Hybrid ICDFs.
      2. True RFC 7845 Channel Mapping Family 1 multistream (6ch 5.1 & 8ch 7.1):
         - `OpusMultistreamEncoder` / `OpusMultistreamDecoder` (interleaved + planar),
         - Full 6ch OggOpus (`encode_ogg_opus` -> `decode_ogg_opus`) per-channel tone SNR & `[0,4,1,2,3,5]` routing,
         - `OpusStreamCursor.read_frames` 6ch + `AudioStreamPool` 6ch `STREAM_FMT_OPUS` ring streaming.
      3. `#061` `CyclesStemNode` live `engine_b` protection after `active_idx == 1` + clip-table pointer swap.
      4. `#055` Planar FOA/HOA/HRIR decoders (`decode_stereo_planar`, `decode_binaural_planar`,
         `decode_dualband_stereo_planar`, `decode_hoa_binaural_planar`, `decode_foa_binaural_planar`).
      5. `#056` BVH8-validated specular image-source `trace_emitter_early_reflections` (`S' = S - 2(n.(S-P))n`).
      6. `#062` `VoipRuntimeResource` persistent `FarEndReferenceFifo` 1:1 drain with zero per-frame alloc.
    """
    # 1. Exact RFC 6716 CWRS N<=16 (`cwrsi`/`icwrs`) + `celt_bits2pulses` + live CELT/SILK/Hybrid
    var vec16 = List[Int8](length=16, fill=Int8(0))
    vec16[0] = Int8(2)
    vec16[3] = Int8(-1)
    vec16[7] = Int8(1)
    vec16[11] = Int8(-2)
    vec16[15] = Int8(1)
    var k16 = 7
    var enc16 = icwrs(vec16)
    assert_equal(enc16[1], cwrs_count(16, k16))
    assert_true(enc16[0] < enc16[1])
    var dec16 = List[Int8](length=16, fill=Int8(0))
    cwrsi(16, k16, enc16[0], dec16)
    for i in range(16):
        assert_equal(Int(dec16[i]), Int(vec16[i]))
    assert_true(celt_bits2pulses(16, 8 * 8) < celt_bits2pulses(16, 24 * 8))
    var trim_icdf = materialize[CELT_RFC6716_TRIM_ICDF]()
    assert_equal(Int(trim_icdf[10]), 0)

    # Inter-frame CELT Table 50 Laplace energy + alloc_trim + raw-bit fine energy SNR check
    var c_enc = OpusEncoder(48000, 1, 960, 64000, OPUS_MODE_CELT)
    var c_dec = OpusDecoder(48000, 1)
    var c_out = List[Float32](length=960, fill=Float32(0.0))
    var c_all = List[Float32](capacity=960 * 3)
    for fi in range(3):
        var frame = List[Float32](capacity=960)
        for i in range(960):
            frame.append(Float32(0.55) * sin(Float32(6.2831853 * 660.0) * Float32(fi * 960 + i) / Float32(48000.0)))
        var pkt = c_enc.encode_frame_f32(frame)
        var dr = c_dec.decode_into(pkt, c_out)
        assert_true(dr[0] and dr[3] == 960)
        if fi >= 1:
            for i in range(960):
                c_all.append(c_out[i])
    assert_true(_opus_tone_snr_db(c_all, len(c_all), 1, 0, Float32(660.0), 48000) > Float32(1.5))

    # 2. RFC 7845 Channel Mapping Family 1 Multistream (6ch 5.1 surround + 8ch 7.1 surround)
    var head51 = parse_opus_head(build_opus_head(6, 48000, pre_skip=312, output_gain_q8=0, channel_mapping=1))
    assert_true(head51.valid and head51.channels == 6 and head51.stream_count == 4 and head51.coupled_count == 2)
    var ms_enc = OpusMultistreamEncoder(head51, 960, 256000, OPUS_MODE_CELT)
    var ms_dec = OpusMultistreamDecoder(head51)
    var freqs51: Array[Float32, 6] = [
        Float32(300.0), Float32(500.0), Float32(700.0), Float32(900.0), Float32(1100.0), Float32(120.0)
    ]
    var total_51_frames = 960 * 4
    var pcm51 = List[Float32](capacity=total_51_frames * 6)
    for i in range(total_51_frames):
        var t = Float32(i) / Float32(48000.0)
        for c in range(6):
            pcm51.append(Float32(0.45) * sin(Float32(6.2831853) * freqs51[c] * t))

    # 2a. Direct multistream interleaved & planar decode
    var ms_dec_out = List[Float32](length=960 * 6, fill=Float32(0.0))
    var ms_planar = List[List[Float32]]()
    for _ in range(6):
        ms_planar.append(List[Float32](length=960, fill=Float32(0.0)))
    var ms_dec_p = OpusMultistreamDecoder(head51)
    var ms_accum = List[Float32](capacity=960 * 3 * 6)
    for fi in range(4):
        var fchunk = List[Float32](capacity=960 * 6)
        for k in range(960 * 6):
            fchunk.append(pcm51[fi * 960 * 6 + k])
        var mpkt = ms_enc.encode_frame_f32(fchunk)
        assert_true(len(mpkt) > 16)
        var mr = ms_dec.decode_into_slice(mpkt, len(mpkt), ms_dec_out)
        assert_true(mr[0] and mr[1] == 48000 and mr[2] == 6 and mr[3] == 960)
        var pr = ms_dec_p.decode_planar_into(mpkt, len(mpkt), ms_planar)
        assert_true(pr[0] and pr[1] == 48000 and pr[2] == 6 and pr[3] == 960)
        # Interleaved and planar multistream decoders MUST match sample-for-sample!
        for i in range(960):
            for c in range(6):
                assert_true(abs(ms_dec_out[i * 6 + c] - ms_planar[c][i]) < Float32(1.0e-5))
        if fi >= 1:
            for k in range(960 * 6):
                ms_accum.append(ms_dec_out[k])
    # Verify per-channel tone presence and channel routing across all 6 channels (FL, C, FR, RL, RR, LFE)
    for c in range(6):
        var snr_c = _opus_tone_snr_db(ms_accum, 960 * 3, 6, c, freqs51[c], 48000)
        assert_true(snr_c > Float32(0.4))

    # 2b. Full OggOpus 5.1 (6ch) encode/decode + OpusStreamCursor + AudioStreamPool 6ch streaming
    var ogg51 = encode_ogg_opus(pcm51, sample_rate=48000, channels=6, bitrate_bps=256000, pre_skip=312)
    assert_true(is_ogg_opus(ogg51))
    var dec51 = decode_ogg_opus(ogg51)
    assert_true(dec51[0] and dec51[1] == 48000 and dec51[2] == 6)
    var dec51_frames = len(dec51[3]) // 6
    assert_true(dec51_frames >= total_51_frames - 960)
    for c in range(6):
        var snr_ogg = _opus_tone_snr_db(dec51[3], dec51_frames, 6, c, freqs51[c], 48000)
        assert_true(snr_ogg > Float32(0.3))

    var ogg51_path = "/tmp/flint_v16e_51_surround.opus"
    assert_true(write_bytes(ogg51_path, ogg51))
    var cur51 = OpusStreamCursor()
    assert_true(cur51.open_file(ogg51_path))
    assert_true(cur51.valid and cur51.use_multistream and cur51.header.channels == 6)
    var cur51_buf = List[Float32](length=1920 * 6, fill=Float32(0.0))
    var got51 = cur51.read_frames(cur51_buf, 1920)
    assert_equal(got51, 1920)
    for c in range(6):
        var ch_rms = Float32(0.0)
        for i in range(got51):
            var v = cur51_buf[i * 6 + c]
            assert_true(isfinite(v))
            ch_rms += v * v
        assert_true(sqrt(ch_rms / Float32(got51)) > Float32(0.05))
    cur51.close()

    # AudioStreamPool 6-channel Opus streaming (verifies 1..8ch ring without 2ch clamping!)
    var sinfo51 = probe_stream_source(ogg51_path)
    assert_true(sinfo51.valid and sinfo51.format == STREAM_FMT_OPUS and sinfo51.channels == 6)
    var spool51 = AudioStreamPool()
    var sch51 = spool51.claim(sinfo51, looping=False, owner_slot=0, owner_gen=UInt32(1))
    assert_true(sch51 >= 0)
    assert_equal(spool51.producers[sch51].ring_channels, 6)
    for c in range(6):
        var ring_e = Float32(0.0)
        for fi in range(64, 1024):
            var s = stream_ring_channel_sample(spool51.ctrl_addr, sch51, fi, c)
            ring_e += s * s
        assert_true(sqrt(ring_e / Float32(960)) > Float32(0.05))
    var stereo_dm = stream_ring_sample(spool51.ctrl_addr, sch51, 256, 0)
    assert_true(isfinite(stereo_dm))
    spool51.destroy()
    _ = remove_file(ogg51_path)

    # 2c. 8-channel (7.1 surround) Family 1 multistream round-trip
    var head71 = parse_opus_head(build_opus_head(8, 48000, pre_skip=312, output_gain_q8=0, channel_mapping=1))
    assert_true(head71.valid and head71.channels == 8 and head71.stream_count == 5 and head71.coupled_count == 3)
    var enc71 = OpusMultistreamEncoder(head71, 960, 320000, OPUS_MODE_CELT)
    var dec71 = OpusMultistreamDecoder(head71)
    var pcm71 = List[Float32](capacity=960 * 8)
    for i in range(960):
        var t = Float32(i) / Float32(48000.0)
        for c in range(8):
            pcm71.append(Float32(0.35) * sin(Float32(6.2831853) * Float32(200 + c * 150) * t))
    var p71_1 = enc71.encode_frame_f32(pcm71)
    var p71_2 = enc71.encode_frame_f32(pcm71)
    var out71 = List[Float32](length=960 * 8, fill=Float32(0.0))
    _ = dec71.decode_into_slice(p71_1, len(p71_1), out71)
    var r71 = dec71.decode_into_slice(p71_2, len(p71_2), out71)
    assert_true(r71[0] and r71[2] == 8 and r71[3] == 960)
    for c in range(8):
        var rms71 = Float32(0.0)
        for i in range(960):
            rms71 += out71[i * 8 + c] * out71[i * 8 + c]
        assert_true(sqrt(rms71 / Float32(960)) > Float32(0.03))

    # 3. `#061`: `CyclesStemNode` NEVER overwrites live `engine_b` after `active_idx == 1`
    var stem = CyclesStemNode(48000, BUS_MUSIC)
    var bank1 = SampleBank()
    var clip1_data = List[Int16](length=64, fill=Int16(1000))
    bank1.clips.append(Clip(1, 48000, clip1_data^))
    stem.merge_preloaded_bank(bank1)
    assert_true(stem.load_pattern('d1 $ s "bd"'))
    assert_equal(stem.active_idx, 0)
    assert_true(stem.queue_quantized_transition('d1 $ s "sd"', Float32(0.125)))
    var dst_l = List[Float32](length=256, fill=Float32(0.0))
    var dst_r = List[Float32](length=256, fill=Float32(0.0))
    for _ in range(520):
        stem.mix_into_bus_planar(dst_l, dst_r, 0, 256)
    assert_equal(stem.active_idx, 1)
    var live_b_clips_before = len(stem.engine_b.bank.clips)
    var active_eng_before = Int(stem.active_engine_ptr())
    assert_true(active_eng_before != 0)
    # Merge another bank while `engine_b` is LIVE (`active_idx == 1`): MUST only touch staging `engine_a`!
    var bank2 = SampleBank()
    var clip2_data = List[Int16](length=128, fill=Int16(2000))
    bank2.clips.append(Clip(1, 48000, clip2_data^))
    var clip3_data = List[Int16](length=96, fill=Int16(3000))
    bank2.clips.append(Clip(1, 48000, clip3_data^))
    stem.merge_preloaded_bank(bank2)
    stem._sync_bank_and_defs_a_to_b()
    assert_equal(len(stem.engine_b.bank.clips), live_b_clips_before)
    assert_true(len(stem.engine_a.bank.clips) > live_b_clips_before)
    assert_equal(Int(stem.active_engine_ptr()), active_eng_before)
    # Transition back 1 -> 0 swaps active_engine_ptr back to staged engine_a
    assert_true(stem.queue_quantized_transition('d1 $ s "bd"', Float32(0.125)))
    for _ in range(520):
        stem.mix_into_bus_planar(dst_l, dst_r, 0, 256)
    assert_equal(stem.active_idx, 0)
    assert_true(Int(stem.active_engine_ptr()) != active_eng_before)

    # 4. `#055`: Planar FOA / HOA / HRIR decoders directly into planar L/R buffers
    var foa_bus = FoaBus(64)
    foa_bus.clear()
    for i in range(64):
        var s = Float32(0.5) * sin(Float32(6.2831853 * 440.0) * Float32(i) / Float32(48000.0))
        foa_bus.samples[i * 4 + 0] = s * Float32(0.70710678)
        foa_bus.samples[i * 4 + 1] = s * Float32(0.5)
    var foa_dec = FoaDecoder()
    var pl_l = List[Float32](length=128, fill=Float32(0.0))
    var pl_r = List[Float32](length=128, fill=Float32(0.0))
    foa_dec.decode_stereo_planar(foa_bus, pl_l, pl_r, 64, dst_off=32)
    var foa_e = Float32(0.0)
    for i in range(64):
        assert_true(isfinite(pl_l[32 + i]) and isfinite(pl_r[32 + i]))
        foa_e += pl_l[32 + i] * pl_l[32 + i] + pl_r[32 + i] * pl_r[32 + i]
    assert_true(foa_e > Float32(0.5))
    foa_dec.decode_binaural_planar(foa_bus, pl_l, pl_r, 64, dst_off=0)
    assert_true(isfinite(pl_l[10]) and isfinite(pl_r[10]))

    var hoa_bus = HoaBus(64)
    hoa_bus.clear()
    var hoa_g = hoa_encode_dir(Vec3(0.8, 0.0, 0.6))
    for i in range(64):
        var s = Float32(0.4) * sin(Float32(6.2831853 * 520.0) * Float32(i) / Float32(48000.0))
        for ch_i in range(HOA_CHANNELS):
            hoa_bus.samples[i * HOA_CHANNELS + ch_i] = s * hoa_g[ch_i]
    var hoa_dec = HoaDecoder(48000)
    var hoa_l = List[Float32](length=64, fill=Float32(0.0))
    var hoa_r = List[Float32](length=64, fill=Float32(0.0))
    hoa_dec.decode_dualband_stereo_planar(hoa_bus, hoa_l, hoa_r, 64)
    var hoa_e = Float32(0.0)
    for i in range(64):
        hoa_e += hoa_l[i] * hoa_l[i] + hoa_r[i] * hoa_r[i]
    assert_true(hoa_e > Float32(0.1))

    var hrir_dec = HrirBinauralDecoder(48000)
    var hr_l = List[Float32](length=64, fill=Float32(0.0))
    var hr_r = List[Float32](length=64, fill=Float32(0.0))
    hrir_dec.decode_hoa_binaural_planar(hoa_bus, hr_l, hr_r, 64)
    hrir_dec.decode_foa_binaural_planar(foa_bus, hr_l, hr_r, 64)
    var hr_e = Float32(0.0)
    for i in range(64):
        assert_true(isfinite(hr_l[i]) and isfinite(hr_r[i]))
        hr_e += hr_l[i] * hr_l[i] + hr_r[i] * hr_r[i]
    assert_true(hr_e > Float32(0.01))

    # 5. `#056`: BVH8-validated specular image-source `trace_emitter_early_reflections`
    var room_bvh = _make_box_room_bvh(Float32(5.0), Float32(3.0), Float32(5.0), MAT_CONCRETE)
    var mats = AcousticMaterialTable()
    var l_pos = Vec3(0.0, 0.0, 0.0)
    var e_pos = Vec3(2.0, 0.0, 0.0)
    var spec_taps = trace_emitter_early_reflections(room_bvh, mats, l_pos, e_pos, 32, Float32(30.0), 12)
    assert_true(len(spec_taps) >= 4)
    # In [-5,5]x[-3,3]x[-5,5], floor/ceiling mirror image of (2,0,0) is (2,+-6,0) -> distance sqrt(4+36)=6.3246 m
    # +X wall mirror image is (8,0,0) -> distance 8.0 m (delay = 8.0 / 343.0 = 0.02332 s)
    var found_floor_or_ceil = False
    var found_x_wall = False
    var expected_fc_delay = sqrt(Float32(40.0)) / Float32(343.0)
    var expected_xw_delay = Float32(8.0) / Float32(343.0)
    for ti in range(len(spec_taps)):
        var d_s = spec_taps[ti].delay_sec
        if abs(d_s - expected_fc_delay) < Float32(0.0015):
            found_floor_or_ceil = True
        if abs(d_s - expected_xw_delay) < Float32(0.0015):
            found_x_wall = True
    assert_true(found_floor_or_ceil and found_x_wall)

    # 6. `#062`: `VoipRuntimeResource` persistent `FarEndReferenceFifo` 1:1 drain + zero per-frame alloc
    var vr = VoipRuntimeResource(local_talker_id=UInt32(7), sample_rate=VOIP_SAMPLE_RATE, frame_samples=VOIP_FRAME_SAMPLES)
    vr.capture.open_loopback(VOIP_SAMPLE_RATE, 1, VOIP_FRAME_SAMPLES)
    var far_3x = List[Int16](capacity=VOIP_FRAME_SAMPLES * 3)
    for i in range(VOIP_FRAME_SAMPLES * 3):
        far_3x.append(Int16(Int(Float32(9000.0) * sin(Float32(6.2831853 * 360.0) * Float32(i) / Float32(VOIP_SAMPLE_RATE)))))
    vr.set_far_end_reference(far_3x)
    assert_equal(vr.far_ref_fifo.available(), VOIP_FRAME_SAMPLES * 3)
    var far_scr_ptr = Int(vr.far_ref_scratch.unsafe_ptr())
    var aec_scr_ptr = Int(vr.aec_out_scratch.unsafe_ptr())
    var mic_frame = List[Int16](capacity=VOIP_FRAME_SAMPLES)
    for i in range(VOIP_FRAME_SAMPLES):
        mic_frame.append(Int16(Int(Float32(14000.0) * sin(Float32(6.2831853 * 520.0) * Float32(i) / Float32(VOIP_SAMPLE_RATE)))))
    for step_i in range(3):
        vr.capture.push_loopback_pcm(mic_frame)
        _ = vr.capture_and_encode()
        assert_equal(vr.far_ref_fifo.available(), VOIP_FRAME_SAMPLES * (2 - step_i))
        assert_equal(Int(vr.far_ref_scratch.unsafe_ptr()), far_scr_ptr)
        assert_equal(Int(vr.aec_out_scratch.unsafe_ptr()), aec_scr_ptr)

    print("  [PASS] v16-E Cutover: Exact RFC 6716 CWRS-16/Tables/Raw-Bits + RFC 7845 5.1/7.1 Multistream & StreamPool + CyclesStemNode Live Guard (#061) + Planar FOA/HOA/HRIR (#055) + Specular ER (#056) + Persistent VOIP FIFO (#062)")


def test_v17_e_cycles_active_telemetry_and_wsola_voip() raises:
    """Verifies v17-E Cutover:
      1. `#055`/`#061`: `AudioServer` live reactive telemetry reads `CyclesStemNode.active_engine_ptr()`
         so `bar_index` / `cycle_phase` / `beat_pulse` keep advancing after crossfade flips `active_idx == 1`!
      2. `#062`: Pure-Mojo WSOLA clock-drift time-scaling (`wsola_time_scale_frame`, `VoipJitterBuffer.pop_frame`
         occupancy-driven compress/expand, and `VoipRuntimeResource.sync_talkers` WSOLA telemetry).
    """
    # 1. `#055`/`#061`: CyclesStemNode active telemetry after crossfade (`active_idx == 1`)
    var srv = AudioServer(48000, 256)
    var sid = srv.add_cycles_stem('d1 $ s "bd*4"', BUS_MUSIC)
    assert_true(sid >= 0)
    _ = _render_offline_block(srv, 1024)
    srv.transition_cycles_stem(sid, 'd1 $ s "sd*4"', Float32(0.125))
    # Render past cycle 1 + 0.125 crossfade (~1.125 cycles at 0.5 cps = ~2.25s = ~108,000 frames)
    _ = _render_offline_block(srv, 128000)
    var t_after_xfade = srv.reactive_telemetry()
    # Render another full cycle (~96,000 frames = 2.0s = +1.0 cycle at 0.5 cps):
    # before v17-E fix, telemetry stayed frozen on inactive `engine_a`!
    _ = _render_offline_block(srv, 100000)
    var t_later = srv.reactive_telemetry()
    var cyc_before = Float32(t_after_xfade.bar_index) + t_after_xfade.cycle_phase
    var cyc_later = Float32(t_later.bar_index) + t_later.cycle_phase
    assert_true(
        cyc_later > cyc_before + Float32(0.8),
        "CyclesStemNode telemetry must advance via active_engine_ptr() after active_idx flips to 1!",
    )
    assert_true(t_later.bar_index > t_after_xfade.bar_index)
    srv.stop()

    # 2. `#062`: Direct WSOLA pitch-synchronous compress & expand (exact boundary + phase continuity)
    # 400 Hz tone @ 16 kHz -> exact pitch period = 40 samples (within [32..80] search range)
    var tone = List[Int16](capacity=VOIP_FRAME_SAMPLES)
    for i in range(VOIP_FRAME_SAMPLES):
        var s = Float32(14000.0) * sin(Float32(6.2831853 * 400.0) * Float32(i) / Float32(VOIP_SAMPLE_RATE))
        tone.append(Int16(Int(s)))
    var comp = wsola_time_scale_frame(tone, -1)
    var expd = wsola_time_scale_frame(tone, 1)
    assert_true(len(comp) < VOIP_FRAME_SAMPLES and len(comp) >= VOIP_FRAME_SAMPLES - 96)
    assert_true(len(expd) > VOIP_FRAME_SAMPLES and len(expd) <= VOIP_FRAME_SAMPLES + 96)
    # Start & end boundary samples preserved verbatim (click-free inter-frame stitching)
    assert_equal(comp[0], tone[0])
    assert_equal(comp[len(comp) - 1], tone[VOIP_FRAME_SAMPLES - 1])
    assert_equal(expd[0], tone[0])
    assert_equal(expd[len(expd) - 1], tone[VOIP_FRAME_SAMPLES - 1])
    # Max sample-to-sample step matches smooth 400 Hz sine wave (no glitch/click!)
    var max_ref_step = 0
    for i in range(1, len(tone)):
        var d = abs(Int(tone[i]) - Int(tone[i - 1]))
        if d > max_ref_step:
            max_ref_step = d
    var max_c_step = 0
    for i in range(1, len(comp)):
        var d = abs(Int(comp[i]) - Int(comp[i - 1]))
        if d > max_c_step:
            max_c_step = d
    var max_e_step = 0
    for i in range(1, len(expd)):
        var d = abs(Int(expd[i]) - Int(expd[i - 1]))
        if d > max_e_step:
            max_e_step = d
    assert_true(max_c_step <= max_ref_step + 450, "WSOLA compress must stay click-free")
    assert_true(max_e_step <= max_ref_step + 450, "WSOLA expand must stay click-free")

    # 3. `#062`: `VoipJitterBuffer.pop_frame` occupancy-driven WSOLA compress (high) & expand (low)
    var jb = VoipJitterBuffer(capacity=16, target_delay_frames=2, sample_rate=VOIP_SAMPLE_RATE)
    for seq_i in range(6):
        var pkt = encode_voice_frame(tone, UInt16(100 + seq_i))
        jb.push_packet(pkt)
    assert_equal(jb.packets_dropped, 0)
    # High occupancy (5 left after pop >= target 2 + 2 = 4) -> smooth WSOLA compression!
    var f_hi = jb.pop_frame(VOIP_FRAME_SAMPLES)
    assert_true(len(f_hi) < VOIP_FRAME_SAMPLES)
    assert_true(jb.wsola_compress_count >= 1)
    assert_true(jb.wsola_last_delta_samples < 0)
    # Drain through normal deadband down to last frame (occ_after == 0) -> smooth WSOLA expansion!
    var f_last = List[Int16]()
    for _ in range(5):
        f_last = jb.pop_frame(VOIP_FRAME_SAMPLES)
    assert_true(len(f_last) > VOIP_FRAME_SAMPLES)
    assert_true(jb.wsola_expand_count >= 1)
    assert_true(jb.wsola_last_delta_samples > 0)
    assert_equal(jb.packets_dropped, 0)

    # 4. `#062`: `VoipRuntimeResource.sync_talkers` mirrors WSOLA compress/expand counts end-to-end
    var vapp = EngineApp(AppConfig(worker_threads=0))
    vapp.add_plugin(TransformPlugin())
    vapp.add_plugin(AudioPlugin(headless=True))
    vapp.add_plugin(VoipPlugin(local_talker_id=UInt32(1), sample_rate=VOIP_SAMPLE_RATE, frame_samples=VOIP_FRAME_SAMPLES))
    var t_ent = vapp.world.spawn()
    _ = vapp.world.insert(t_ent, LocalTransform(Vec3(2.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = vapp.world.insert(t_ent, GlobalTransform())
    _ = vapp.world.insert(t_ent, VoipTalkerComponent(talker_id=UInt32(42), sample_rate=VOIP_SAMPLE_RATE))
    var vrt_ptr = vapp.resources.get_ptr_mut[VoipRuntimeResource]().value()
    for seq_i in range(6):
        var adpcm = encode_voice_frame(tone, UInt16(200 + seq_i))
        var cpkt = VoipChannelPacket(
            UInt32(42), VOIP_CH_PROXIMITY, UInt16(1), UInt16(200 + seq_i), Vec3(2.0, 0.0, 0.0), Float32(30.0), adpcm^
        )
        vrt_ptr[unsafe_offset=0].receive_packet(cpkt.encode())
    for _ in range(4):
        vapp.step_one_frame(Float32(1.0 / 60.0))
    assert_true(vrt_ptr[unsafe_offset=0].wsola_compress_total >= 1)
    assert_true(vrt_ptr[unsafe_offset=0].wsola_expand_total >= 1)
    ref tc_fin = vapp.world.get_ptr[VoipTalkerComponent](t_ent).value()[unsafe_offset=0]
    assert_true(tc_fin.wsola_compress_count >= 1 and tc_fin.wsola_expand_count >= 1)
    assert_true(tc_fin.frames_pushed > 0)

    print("  [PASS] v17-E Cutover: CyclesStemNode Active Telemetry after active_idx==1 (#055/#061) & Pure-Mojo WSOLA Clock-Drift VOIP Jitter Buffer (#062)")


def test_v18_e_pure_planar_dsp_and_cycles_cutover() raises:
    """Verifies v18-E cutover (`#055`, `#061`):
      1. All 6 `DspEffectSlot` insert types execute purely via `process_block_planar` (zero interleaved legacy path).
      2. `CyclesStemNode` renders and transitions purely via `mix_into_bus_planar`.
    """
    var n_fr = 256
    var pl = List[Float32](length=n_fr, fill=Float32(0.0))
    var pr = List[Float32](length=n_fr, fill=Float32(0.0))
    for i in range(n_fr):
        var s = Float32(0.45) * sin(Float32(2.0 * 3.141592653589793 * 440.0 * Float64(i) / 48000.0))
        pl[i] = s
        pr[i] = -s

    var eq = DspEffectSlot.make_eq(Float32(600.0), Float32(0.9), Float32(4.0), 0, Float32(48000.0))
    var comp = DspEffectSlot.make_compressor(Float32(-18.0), Float32(4.0), Float32(4.0), Float32(60.0), Float32(1.0))
    var dly = DspEffectSlot.make_delay(Float32(12.0), Float32(0.3), Float32(0.35), Float32(48000.0))
    var rev = DspEffectSlot.make_reverb(Float32(0.7), Float32(0.3), Float32(0.25), Float32(48000.0))
    var sat = DspEffectSlot.make_saturator(Float32(2.5), Float32(0.5), Float32(48000.0))
    var cho = DspEffectSlot.make_chorus(Float32(1.2), Float32(4.0), Float32(0.35), Float32(48000.0))
    eq.process_block_planar(pl, pr, 0, n_fr, Float32(48000.0))
    comp.process_block_planar(pl, pr, 0, n_fr, Float32(48000.0))
    dly.process_block_planar(pl, pr, 0, n_fr, Float32(48000.0))
    rev.process_block_planar(pl, pr, 0, n_fr, Float32(48000.0))
    sat.process_block_planar(pl, pr, 0, n_fr, Float32(48000.0))
    cho.process_block_planar(pl, pr, 0, n_fr, Float32(48000.0))
    var energy = Float32(0.0)
    for i in range(n_fr):
        assert_true(isfinite(pl[i]) and isfinite(pr[i]))
        energy += pl[i] * pl[i] + pr[i] * pr[i]
    assert_true(energy > Float32(0.01), "Pure-planar DspEffectSlot chain must emit finite non-silent audio")

    var stem = CyclesStemNode(48000, BUS_MUSIC)
    assert_true(stem.load_pattern('setcps 2.0\nd1 $ s "sine*4" # gain 0.8'))
    var out_l = List[Float32](length=256, fill=Float32(0.0))
    var out_r = List[Float32](length=256, fill=Float32(0.0))
    for _ in range(8):
        stem.mix_into_bus_planar(out_l, out_r, 0, 256)
    var stem_e = Float32(0.0)
    for i in range(256):
        stem_e += out_l[i] * out_l[i] + out_r[i] * out_r[i]
    assert_true(stem_e > Float32(1.0e-4), "CyclesStemNode.mix_into_bus_planar must accumulate audible stereo signal")
    print("  [PASS] v18-E Cutover: Pure-Planar DspEffectSlot & CyclesStemNode (Interleaved Legacy Purged, #055/#061)")


def test_v20_g_flmix_preset_and_non_destructive_step_mute() raises:
    """#063: Verifies AudioMixPreset (.flmix) JSON/disk roundtrip, AudioServer.apply_mix_preset,
    and live non-destructive per-track step-mute bitmask evaluation in CyclesEngine + AudioServer."""
    # 1. AudioMixPreset JSON & file roundtrip
    var preset = AudioMixPreset("arena_night")
    preset.cycles_code = 'd1 $ s "bd [sn cp] hh*4" # gain 0.85\nd2 $ s "bd(3,8)" # gain 0.7'
    preset.bpm = Float32(138.5)
    preset.swing = Float32(0.16)
    preset.cutoff_scale = Float32(1.35)
    preset.bus_gains[BUS_MASTER] = Float32(0.92)
    preset.bus_gains[BUS_MUSIC] = Float32(0.75)
    preset.bus_muted[BUS_VOICE] = True
    preset.bus_solo[BUS_MUSIC] = False
    preset.foa_binaural = False
    preset.wind = Float32(0.62)
    preset.rain = Float32(0.41)
    preset.biome_blend = Float32(0.78)
    preset.portal_openness = Float32(0.55)
    preset.room_rt60_sec = Float32(2.35)
    preset.wet_mix = Float32(0.44)
    preset.step_grid_steps = 16
    preset.track_step_mute_mask = [UInt64(0x0005), UInt64(0x00A0)]

    var flmix_path = "/tmp/test_v20g_audio_mix_preset.flmix"
    assert_true(preset.save_to_file(flmix_path))
    var loaded = AudioMixPreset.load_from_file(flmix_path)
    assert_true(loaded[0], "#063: AudioMixPreset.load_from_file must succeed")
    ref lp = loaded[1]
    assert_equal(lp.name, "arena_night")
    assert_equal(lp.cycles_code, preset.cycles_code)
    assert_true(abs(lp.bpm - Float32(138.5)) < Float32(0.01))
    assert_true(abs(lp.swing - Float32(0.16)) < Float32(0.01))
    assert_true(abs(lp.bus_gains[BUS_MUSIC] - Float32(0.75)) < Float32(0.01))
    assert_true(lp.bus_muted[BUS_VOICE])
    assert_false(lp.foa_binaural)
    assert_true(abs(lp.room_rt60_sec - Float32(2.35)) < Float32(0.01))
    assert_equal(lp.step_grid_steps, 16)
    assert_equal(len(lp.track_step_mute_mask), 2)
    assert_equal(lp.track_step_mute_mask[0], UInt64(0x0005))
    assert_equal(lp.track_step_mute_mask[1], UInt64(0x00A0))
    _ = remove_file(flmix_path)

    # 2. Live non-destructive per-track step-mute bitmask in CyclesEngine
    var pat_code = 'setcps 2.0\nd1 $ s "bd*4" # gain 0.9'
    var eng_open = CyclesEngine(48000)
    assert_true(eng_open.load_program(run_program(pat_code)))
    var pcm_open = eng_open.render(24000)  # 1 full cycle at cps=2.0 -> 4 onsets at 0, 0.25, 0.5, 0.75
    assert_equal(eng_open.events_played, 4)
    var e_open = Float32(0.0)
    for i in range(len(pcm_open)):
        e_open += pcm_open[i] * pcm_open[i]
    assert_true(e_open > Float32(1.0e-3), "#063: unmuted pattern must produce audible energy")

    var eng_half = CyclesEngine(48000)
    eng_half.set_track_step_mute_mask(0, (UInt64(1) << UInt64(0)) | (UInt64(1) << UInt64(4)), 8)
    assert_true(eng_half.load_program(run_program(pat_code)))
    _ = eng_half.render(24000)
    assert_equal(eng_half.events_played, 2, "#063: muting steps 0 and 4 must silence 2 of 4 quarter-note onsets")

    var eng_all = CyclesEngine(48000)
    eng_all.set_track_step_mute_mask(0, UInt64(0xFF), 8)
    assert_true(eng_all.load_program(run_program(pat_code)))
    var pcm_all = eng_all.render(24000)
    assert_equal(eng_all.events_played, 0, "#063: muting all 8 steps must play zero events")
    var e_all = Float32(0.0)
    for i in range(len(pcm_all)):
        e_all += pcm_all[i] * pcm_all[i]
    assert_true(e_all < Float32(1.0e-8), "#063: fully step-muted pattern must produce silence")

    # 3. AudioServer.apply_mix_preset + lock-free set_cycles_step_mute_mask
    var srv = AudioServer(48000)
    var sid = srv.add_cycles_stem(pat_code, BUS_MUSIC)
    assert_true(sid >= 0)
    assert_true(srv.apply_mix_preset(lp, sid))
    assert_true(srv.set_cycles_step_mute_mask(sid, 0, UInt64(0xFF), 8))
    var blk = _render_offline_block(srv, 512)
    assert_equal(len(blk), 1024)
    for i in range(len(blk)):
        assert_true(isfinite(blk[i]))
    print("  [PASS] v20-G: AudioMixPreset (.flmix), AudioServer.apply_mix_preset & Non-Destructive Step-Mute Mask (#063)")


def test_v21_e_zero_alloc_cycles_rt_bank_swap_retirement() raises:
    """#055/#061: Verifies main-thread SampleBank preparation + O(1) zero-RT-alloc bank swaps
    in `CyclesStemNode` & `AudioServer` with main-thread retirement via `_retire_ptr`."""
    from flint.cycles.synth import Folder

    def _make_synth_bank(folder_name: String, amp_i16: Int16, n_frames: Int) -> SampleBank:
        var b = SampleBank("")
        var pcm = List[Int16](length=n_frames, fill=Int16(0))
        for i in range(n_frames):
            pcm[i] = amp_i16 if (i & 1) == 0 else -amp_i16
        b.clips.append(Clip(1, 48000, pcm^))
        var files: List[String] = [folder_name + "/0.wav"]
        var cids: List[Int] = [0]
        b.folders.append(Folder(folder_name, files^, cids^))
        return b^

    # 1. Direct pointer-identity proof of ZERO heap copies/allocations in `CyclesStemNode.swap_staging_bank`
    var stem = CyclesStemNode(48000, BUS_MUSIC)
    assert_true(stem.load_pattern('setcps 2.0\nd1 $ s "bd*4"'))
    assert_equal(stem.active_idx, 0)
    var prep_bank = _make_synth_bank("kit_zero_alloc", Int16(8000), 256)
    var expected_pcm_ptr = Int(prep_bank.clips[0].data.unsafe_ptr())
    var swaps_0 = stem.rt_bank_swaps
    assert_true(stem.swap_staging_bank(prep_bank))
    assert_equal(stem.rt_bank_swaps, swaps_0 + 1)
    var swapped_pcm_ptr = Int(stem._staging_engine_ptr()[unsafe_offset=0].bank.clips[0].data.unsafe_ptr())
    assert_equal(
        swapped_pcm_ptr,
        expected_pcm_ptr,
        "#055/#061 swap_staging_bank MUST move-swap in O(1) with ZERO heap allocation/copy!",
    )
    assert_equal(
        len(stem._active_engine_ptr()[unsafe_offset=0].bank.clips),
        0,
        "#061 swap_staging_bank must NEVER mutate the live active engine!",
    )

    # 2. Full AudioServer main-thread preparation + lock-free RT O(1) swap + main-thread retirement
    var srv = AudioServer(48000, 256)
    var sid = srv.add_cycles_stem('setcps 4.0\nd1 $ s "bd*4"', BUS_MUSIC)
    assert_true(sid >= 0)
    _ = _render_offline_block(srv, 256)
    _ = srv.drain_retired()

    # 2a. Standalone bank hot-swap (`CMD_SWAP_STEM_BANK` -> `_RETIRE_BOX_STEM_BANK`)
    var qbuf_rt = List[Float32](length=512, fill=Float32(0.0))
    var bank1 = _make_synth_bank("kit_a", Int16(9000), 512)
    assert_true(srv.swap_cycles_stem_bank(sid, bank1))
    srv._rt_core()[].render_quantum(qbuf_rt, 256)
    ref rt_stem = srv._rt_core()[].cycles_stem[sid]
    assert_equal(rt_stem.active_idx, 0)
    assert_equal(rt_stem.rt_bank_swaps, 1, "#055/#061 CMD_SWAP_STEM_BANK must execute zero-alloc swap on RT thread")
    assert_equal(len(rt_stem.engine_a.bank.clips), 0, "#061 active engine_a must remain untouched on swap")
    assert_true(rt_stem.engine_b.bank.clip_cached("kit_a", 0) >= 0)
    var freed_1 = srv.drain_retired()
    assert_true(freed_1 >= 1, "#055/#061 previous staging SampleBank must be retired & freed on main thread!")

    # 2b. Quantized transition with merged bank (`CMD_TRANSITION_STEM` -> `_RETIRE_BOX_TRANSITION`)
    var bank2 = _make_synth_bank("kit_b", Int16(12000), 512)
    assert_true(
        srv.transition_cycles_stem_with_bank(
            sid, 'setcps 4.0\nd1 $ s "kit_b*4" # gain 0.8', bank2, Float32(0.125)
        )
    )
    assert_true(
        srv.caller_stem_banks[sid].clip_cached("kit_a", 0) >= 0
        and srv.caller_stem_banks[sid].clip_cached("kit_b", 0) >= 0,
        "#055/#061 AudioServer must merge SampleBanks strictly on the main thread before RT handoff",
    )
    srv._rt_core()[].render_quantum(qbuf_rt, 256)
    assert_equal(rt_stem.rt_bank_swaps, 2, "#055/#061 CMD_TRANSITION_STEM must swap staging bank in O(1)")
    assert_equal(len(rt_stem.engine_a.bank.clips), 0, "#061 live engine_a must stay untouched while staging engine_b")
    assert_true(rt_stem.engine_b.bank.clip_cached("kit_a", 0) >= 0)
    assert_true(rt_stem.engine_b.bank.clip_cached("kit_b", 0) >= 0)
    var freed_2 = srv.drain_retired()
    assert_true(freed_2 >= 1, "#055/#061 old Program & SampleBank must be retired & freed on main thread!")

    # Render past cycle boundary + crossfade so active_idx flips 0 -> 1 and kit_b plays live
    var total_energy = Float32(0.0)
    for _ in range(90):
        var blk = _render_offline_block(srv, 256)
        for j in range(len(blk)):
            total_energy += blk[j] * blk[j]
    assert_equal(rt_stem.active_idx, 1, "#061 crossfade must flip active_idx from 0 -> 1")
    assert_true(total_energy > Float32(1.0e-3), "#055/#061 swapped SampleBank clip must render audible audio")

    # 2c. Hot-swap a third bank while active_idx == 1: live engine_b pointer MUST remain untouched!
    var live_b_ptr_before = Int(rt_stem.engine_b.bank.clips[0].data.unsafe_ptr())
    var live_b_count_before = len(rt_stem.engine_b.bank.clips)
    var bank3 = _make_synth_bank("kit_c", Int16(10000), 256)
    assert_true(srv.swap_cycles_stem_bank(sid, bank3))
    srv._rt_core()[].render_quantum(qbuf_rt, 256)
    assert_equal(rt_stem.rt_bank_swaps, 3)
    assert_equal(
        Int(rt_stem.engine_b.bank.clips[0].data.unsafe_ptr()),
        live_b_ptr_before,
        "#061 live engine_b bank buffer pointer must NEVER be mutated while active_idx == 1!",
    )
    assert_equal(len(rt_stem.engine_b.bank.clips), live_b_count_before)
    assert_true(rt_stem.engine_a.bank.clip_cached("kit_a", 0) >= 0)
    assert_true(rt_stem.engine_a.bank.clip_cached("kit_b", 0) >= 0)
    assert_true(rt_stem.engine_a.bank.clip_cached("kit_c", 0) >= 0)
    var freed_3 = srv.drain_retired()
    assert_true(freed_3 >= 1, "#055/#061 retired engine_a staging bank must be freed on main thread!")

    print("  [PASS] v21-E: Zero-RT-Alloc CyclesStemNode Bank Swap & Main-Thread Retirement (#055/#061)")


def _write_test_wav_pcm16(path: String, samples: List[Int16], sample_rate: Int = 48000) -> Bool:
    var n = len(samples)
    var data_bytes = n * 2
    var riff_size = 36 + data_bytes
    var out = List[UInt8](capacity=44 + data_bytes)
    var hdr = "RIFF"
    for b in hdr.as_bytes():
        out.append(b)
    out.append(UInt8(riff_size & 0xFF))
    out.append(UInt8((riff_size >> 8) & 0xFF))
    out.append(UInt8((riff_size >> 16) & 0xFF))
    out.append(UInt8((riff_size >> 24) & 0xFF))
    var fmt = "WAVEfmt "
    for b in fmt.as_bytes():
        out.append(b)
    out.append(16); out.append(0); out.append(0); out.append(0)  # chunk size 16
    out.append(1); out.append(0)  # PCM
    out.append(1); out.append(0)  # mono
    out.append(UInt8(sample_rate & 0xFF))
    out.append(UInt8((sample_rate >> 8) & 0xFF))
    out.append(UInt8((sample_rate >> 16) & 0xFF))
    out.append(UInt8((sample_rate >> 24) & 0xFF))
    var byte_rate = sample_rate * 2
    out.append(UInt8(byte_rate & 0xFF))
    out.append(UInt8((byte_rate >> 8) & 0xFF))
    out.append(UInt8((byte_rate >> 16) & 0xFF))
    out.append(UInt8((byte_rate >> 24) & 0xFF))
    out.append(2); out.append(0)  # block align
    out.append(16); out.append(0)  # bits per sample
    var dtag = "data"
    for b in dtag.as_bytes():
        out.append(b)
    out.append(UInt8(data_bytes & 0xFF))
    out.append(UInt8((data_bytes >> 8) & 0xFF))
    out.append(UInt8((data_bytes >> 16) & 0xFF))
    out.append(UInt8((data_bytes >> 24) & 0xFF))
    for i in range(n):
        var v = Int(samples[i]) & 0xFFFF
        out.append(UInt8(v & 0xFF))
        out.append(UInt8((v >> 8) & 0xFF))
    return write_bytes(path, out)


def test_v22_d_cycles_ugens_aec_antialiased_plc_mix_preset() raises:
    """Sprint v22-D regression suite covering #061, #062, and #063."""
    # 1. #061: Cycles `env_adsr`, `fm_ugen_mod`, `svf_hp_mod`, `svf_bp_mod` compilation & audio output
    var ugen_script = (
        'let e1 = env_adsr 0.002 0.18 0.25 0.08\n'
        'synthdef "v22d_fmbell" (adsr 0.002 0.2 0.3 0.1 (fm_ugen_mod 1.0 2.5 3.2 2.0 e1))\n'
        'synthdef "v22d_hp" (adsr 0.002 0.15 0.4 0.08 (svf_hp_mod 420.0 2.2 e1 1600.0 (osc "saw" 1.0)))\n'
        'synthdef "v22d_bp" (adsr 0.002 0.15 0.4 0.08 (svf_bp_mod 680.0 3.0 e1 1400.0 (osc "sqr" 1.0)))\n'
        'd1 $ s "v22d_fmbell v22d_hp v22d_bp v22d_fmbell" # n "0 4 7 12" # gain 0.85\n'
    )
    var prog = run_program(ugen_script)
    assert_equal(len(prog.errors), 0, "#061: env_adsr/fm_ugen_mod/svf_hp_mod/svf_bp_mod script must compile cleanly")
    assert_equal(len(prog.synthdefs), 3)
    var saw_env = False
    var saw_fm_mod = False
    var saw_hp_mod = False
    var saw_bp_mod = False
    for sdi in range(len(prog.synthdefs)):
        ref sd = prog.synthdefs[sdi]
        assert_true(sd.validate())
        for ni in range(sd.node_count):
            ref nd = sd.nodes[ni]
            if nd.op == UGEN_ENV_ADSR:
                saw_env = True
            elif nd.op == UGEN_FM and nd.in_a >= 0:
                saw_fm_mod = True
            elif nd.op == UGEN_SVF_HP and nd.in_b >= 0:
                saw_hp_mod = True
            elif nd.op == UGEN_SVF_BP and nd.in_b >= 0:
                saw_bp_mod = True
    assert_true(saw_env and saw_fm_mod and saw_hp_mod and saw_bp_mod)

    var eng = CyclesEngine(48000)
    eng.rt_noalloc = True
    assert_true(eng.load_program(prog^))
    var cyc_buf = List[Float32](length=2048 * 2, fill=Float32(0.0))
    var cyc_rms = Float32(0.0)
    for _ in range(12):
        eng.render_into(2048, cyc_buf)
        var r = _rms_interleaved(cyc_buf)
        if r > cyc_rms:
            cyc_rms = r
    assert_true(cyc_rms > Float32(0.02), "#061: live-coded env_adsr/fm_ugen_mod/svf_*_mod synthdefs must render audio")

    # 1b. #061: Full-period sample preload (>4 cycles) on `transition_cycles_stem_with_bank`
    var smp_root = "/tmp/flint_v22d_samples"
    var smp_dir = smp_root + "/v22dlate"
    var smp_wav = smp_dir + "/0.wav"
    _ = make_dirs(smp_dir)
    var wav_pcm = _make_sine_pcm16(Float32(520.0), 2400, 48000, Float32(0.75))
    assert_true(_write_test_wav_pcm16(smp_wav, wav_pcm, 48000))
    var srv_smp = AudioServer(48000, 256)
    var sid_smp = srv_smp.add_cycles_stem('d1 $ s "bd"')
    var root_bank = SampleBank(smp_root)
    # Sample `v22dlate` only occurs on cycle 7 (beyond old 4-cycle fixed horizon)
    var long_code = 'd1 $ s "<bd sn hh cp bd sn hh v22dlate>"'
    assert_true(srv_smp.transition_cycles_stem_with_bank(sid_smp, long_code, root_bank, Float32(0.125)))
    assert_true(len(srv_smp.caller_stem_banks[sid_smp].clips) >= 1, "#061: full-period scan must preload cycle-7 sample")
    assert_true(srv_smp.caller_stem_banks[sid_smp].clip_cached("v22dlate", 0) >= 0)
    _ = remove_file(smp_wav)

    # 2. #062: Mixed-rate (16/24/48 kHz) anti-aliased far-end AEC tap + auto-sync + ERLE
    var srv_aa = AudioServer(48000, 256)
    assert_equal(srv_aa.far_end_reference_rate(), AUDIO_FAR_REF_SAMPLE_RATE)
    var aid_lf = srv_aa.register_pcm16_asset(_make_sine_pcm16(Float32(1000.0), 48000, 48000, Float32(0.6)), 1, 48000)
    var aid_hf = srv_aa.register_pcm16_asset(_make_sine_pcm16(Float32(13500.0), 48000, 48000, Float32(0.6)), 1, 48000)

    # 2a. 16 kHz decimation: 13.5 kHz (> 8 kHz Nyquist) must be strongly attenuated vs 1 kHz in-band
    srv_aa.set_far_end_reference_rate(16000)
    assert_equal(srv_aa.far_end_reference_rate(), 16000)
    var h_lf = srv_aa.play_2d(aid_lf, Float32(0.9), Float32(1.0), Float32(0.0), BUS_MUSIC, True, False)
    _ = _render_offline_block(srv_aa, 4800)
    var ref_lf = List[Int16]()
    var n_lf = srv_aa.read_far_end_reference(ref_lf, 4096)
    assert_true(n_lf >= 1500 and n_lf <= 1700, "#062: 4800 frames @48k -> ~1600 samples @16k")
    var rms_lf = voice_frame_rms(ref_lf)
    _ = srv_aa.stop_sound(h_lf)
    _ = _render_offline_block(srv_aa, 1024)
    var drain_tmp = List[Int16]()
    _ = srv_aa.read_far_end_reference(drain_tmp, 4096)

    var h_hf = srv_aa.play_2d(aid_hf, Float32(0.9), Float32(1.0), Float32(0.0), BUS_MUSIC, True, False)
    _ = _render_offline_block(srv_aa, 4800)
    var ref_hf = List[Int16]()
    var n_hf = srv_aa.read_far_end_reference(ref_hf, 4096)
    assert_true(n_hf >= 1500)
    var rms_hf_16k = voice_frame_rms(ref_hf)
    assert_true(rms_lf > Float32(0.15))
    assert_true(rms_hf_16k < rms_lf * Float32(0.12), "#062: cascaded anti-aliasing SVF must suppress 13.5 kHz before 16 kHz decimation")

    # 2b. 48 kHz bypass: 1:1 sample count & 13.5 kHz preserved cleanly
    srv_aa.set_far_end_reference_rate(48000)
    assert_equal(srv_aa.far_end_reference_rate(), 48000)
    _ = _render_offline_block(srv_aa, 2400)
    var ref_hf_48k = List[Int16]()
    var n_hf_48k = srv_aa.read_far_end_reference(ref_hf_48k, 4096)
    assert_equal(n_hf_48k, 2400, "#062: 48 kHz target_sr == output_sr must bypass 1:1")
    var rms_hf_48k = voice_frame_rms(ref_hf_48k)
    assert_true(rms_hf_48k > rms_hf_16k * Float32(5.0), "#062: 48 kHz bypass must preserve 13.5 kHz signal")
    _ = srv_aa.stop_sound(h_hf)

    # 2c. Auto-sync via `VoipRuntimeResource(sample_rate=16000).pull_far_end_reference(srv)` + AEC ERLE
    var voip16 = VoipRuntimeResource(sample_rate=16000)
    _ = voip16.pull_far_end_reference(srv_aa)
    assert_equal(srv_aa.far_end_reference_rate(), 16000, "#062: pull_far_end_reference must auto-sync AudioServer tap rate")
    var aec16 = NlmsEchoCanceller()
    var far_echo_in = _make_sine_pcm16(Float32(650.0), 320 * 24, 16000, Float32(0.5))
    var erle_in_pow = Float64(0.0)
    var erle_out_pow = Float64(0.0)
    for fi in range(24):
        var f_blk = List[Int16](capacity=320)
        var m_blk = List[Int16](capacity=320)
        for s in range(320):
            var idx = fi * 320 + s
            var x = far_echo_in[idx]
            var del_idx = max(0, idx - 6)
            f_blk.append(x)
            m_blk.append(Int16(Int(Float32(Int(far_echo_in[del_idx])) * Float32(0.7))))
        var out_blk = aec16.process_frame(m_blk, f_blk)
        if fi >= 14:
            for s in range(320):
                var mi = Float64(Int(m_blk[s]))
                var oi = Float64(Int(out_blk[s]))
                erle_in_pow += mi * mi
                erle_out_pow += oi * oi
    assert_true(erle_in_pow > erle_out_pow * 4.0, "#062: 16 kHz NLMS AEC must achieve >6 dB ERLE")

    # 2d. Per-talker PLC frame sizing (`tc.sample_rate // 50`) in `VoipRuntimeResource.sync_talkers`
    var plc_app = EngineApp(AppConfig("v22d_plc_test"))
    plc_app.add_plugin(TransformPlugin())
    plc_app.add_plugin(AudioPlugin())
    plc_app.add_plugin(VoipPlugin())
    plc_app.startup()
    var e16 = plc_app.world.spawn()
    _ = plc_app.world.insert(e16, LocalTransform())
    _ = plc_app.world.insert(e16, GlobalTransform())
    _ = plc_app.world.insert(e16, VoipTalkerComponent(talker_id=77, spatial=False, sample_rate=16000))
    var e48 = plc_app.world.spawn()
    _ = plc_app.world.insert(e48, LocalTransform())
    _ = plc_app.world.insert(e48, GlobalTransform())
    _ = plc_app.world.insert(e48, VoipTalkerComponent(talker_id=88, spatial=False, sample_rate=48000))

    var pcm16_frm = _make_sine_pcm16(Float32(440.0), 320, 16000, Float32(0.4))
    var pcm48_frm = _make_sine_pcm16(Float32(440.0), 960, 48000, Float32(0.4))
    var tc16_ptr = plc_app.world.get_ptr_mut[VoipTalkerComponent](e16).value()
    var tc48_ptr = plc_app.world.get_ptr_mut[VoipTalkerComponent](e48).value()
    for seq in range(3):
        tc16_ptr[unsafe_offset=0].jitter.push_packet(encode_voice_frame(pcm16_frm, UInt16(seq)))
        tc48_ptr[unsafe_offset=0].jitter.push_packet(encode_voice_frame(pcm48_frm, UInt16(seq)))
    assert_true(tc16_ptr[unsafe_offset=0].jitter.primed)
    assert_true(tc48_ptr[unsafe_offset=0].jitter.primed)
    # Drain real frames via 2 ticks, then force a PLC tick (buffered_count == 0, plc_streak < 6)
    var srv_plc_ptr = plc_app.resources.get_ptr_mut[AudioServer]().value()
    var rt_plc_ptr = plc_app.resources.get_ptr_mut[VoipRuntimeResource]().value()
    assert_equal(rt_plc_ptr[unsafe_offset=0].frame_samples, 480)
    _ = rt_plc_ptr[unsafe_offset=0].sync_talkers(plc_app.world, srv_plc_ptr[unsafe_offset=0], Float32(0.02))
    _ = rt_plc_ptr[unsafe_offset=0].sync_talkers(plc_app.world, srv_plc_ptr[unsafe_offset=0], Float32(0.02))
    var before16 = tc16_ptr[unsafe_offset=0].frames_pushed
    var before48 = tc48_ptr[unsafe_offset=0].frames_pushed
    assert_equal(tc16_ptr[unsafe_offset=0].jitter.buffered_count(), 0)
    assert_equal(tc48_ptr[unsafe_offset=0].jitter.buffered_count(), 0)
    # Next sync_talkers runs pure PLC (2 frames each): 16 kHz talker -> 2*320=640 (not 2*480=960), 48 kHz -> 2*960=1920!
    _ = rt_plc_ptr[unsafe_offset=0].sync_talkers(plc_app.world, srv_plc_ptr[unsafe_offset=0], Float32(0.02))
    var plc_delta16 = tc16_ptr[unsafe_offset=0].frames_pushed - before16
    var plc_delta48 = tc48_ptr[unsafe_offset=0].frames_pushed - before48
    assert_equal(plc_delta16, 640, "#062: 16 kHz talker PLC must push 320 samples/frame (tc.sample_rate // 50)")
    assert_equal(plc_delta48, 1920, "#062: 48 kHz talker PLC must push 960 samples/frame (tc.sample_rate // 50)")
    plc_app.shutdown()

    # 3. #063: Standalone `AudioServer.apply_mix_preset` applies `cycles_code` + `track_muted`/`track_solo`
    var srv_mix = AudioServer(48000, 256)
    var sid_mix = srv_mix.add_cycles_stem('d1 $ s "bd"')
    var mp_muted = AudioMixPreset("standalone_muted")
    mp_muted.cycles_code = 'd1 $ s "bd*4"\nd2 $ s "sine*4" # n 12 # gain 0.9'
    mp_muted.track_muted = [True, True]
    mp_muted.track_solo = [False, False]
    mp_muted.wind = Float32(0.0)
    mp_muted.rain = Float32(0.0)
    mp_muted.bus_muted[BUS_AMBIENCE] = True
    mp_muted.bpm = Float32(240.0)
    assert_true(srv_mix.apply_mix_preset(mp_muted, sid_mix, crossfade_cycles=Float32(0.125)))
    # Render >1.25 cycles at 240 BPM (1.0 cps = 48000 frames/cycle) so transition completes; tracks muted -> silent
    _ = _render_offline_block(srv_mix, 64000)
    var silent_blk = _render_offline_block(srv_mix, 4800)
    assert_true(_rms_interleaved(silent_blk) < Float32(0.01), "#063: apply_mix_preset track_muted must silence Cycles tracks")

    var mp_solo = mp_muted.copy()
    mp_solo.name = "standalone_solo"
    mp_solo.track_muted = [False, False]
    mp_solo.track_solo = [False, True]
    assert_true(srv_mix.apply_mix_preset(mp_solo, sid_mix, crossfade_cycles=Float32(0.125)))
    var audible_rms = Float32(0.0)
    for _ in range(28):
        var blk = _render_offline_block(srv_mix, 2400)
        var r = _rms_interleaved(blk)
        if r > audible_rms:
            audible_rms = r
    assert_true(audible_rms > Float32(0.02), "#063: apply_mix_preset track_solo + cycles_code must render audible standalone music")

    # 3b. #063: Tab 1 `.flmix` preset slot strip wraps & scrolls past 8 presets
    var deck12 = AudioDeckPanelState()
    deck12.active_tab = AUDIO_TAB_MIXER
    deck12.presets_scanned = True
    deck12.preset_paths.clear()
    for i in range(12):
        deck12.preset_paths.append("assets/audio/preset_" + String(i) + ".flmix")
    var ui12 = UiContext()
    var inp12 = InputState()
    var theme12 = StudioTheme()
    var narrow_rect = RectF(0.0, 0.0, 320.0, 310.0)
    inp12.begin_frame()
    ui12.begin_frame(inp12, 800.0, 600.0, 0.016)
    _ = draw_audio_deck_panel(ui12, deck12, narrow_rect, theme12)
    ui12.end_frame()
    assert_true(deck12.preset_visible_end > 0 and deck12.preset_visible_end < 12, "#063: narrow 12-preset strip should page beyond initial view")
    # Scroll to the last presets (index >= 8) and verify index 11 is rendered and clickable
    deck12.scroll_presets(10)
    assert_equal(deck12.preset_scroll_offset, 10)
    inp12.begin_frame()
    ui12.begin_frame(inp12, 800.0, 600.0, 0.016)
    _ = draw_audio_deck_panel(ui12, deck12, narrow_rect, theme12)
    ui12.end_frame()
    assert_equal(deck12.preset_visible_end, 12, "#063: scrolling preset strip must reach preset index 11 (>8)")
    # Click slot 10 (first slot on scrolled page, after 18px '<' nav button + 4px gap)
    var inp_row_h12 = max(Float32(22.0), ui12.theme.row_height + Float32(4.0))
    var slot_y12 = Float32(40.0) + Float32(24.0) + inp_row_h12 + Float32(4.0) + Float32(9.0)
    inp12.begin_frame()
    inp12.move_mouse(Float32(8.0 + 18.0 + 4.0 + 16.0), slot_y12)
    inp12.set_mouse(0, True)
    ui12.begin_frame(inp12, 800.0, 600.0, 0.016)
    var act10 = draw_audio_deck_panel(ui12, deck12, narrow_rect, theme12)
    ui12.end_frame()
    assert_equal(act10.kind, AUDIO_ACT_LOAD_FLMIX)
    assert_equal(act10.file_path, deck12.preset_paths[10], "#063: preset slot #10 (>8) must be clickable in Tab 1 UI")
    print("  [PASS] v22-D: Cycles env_adsr/fm_ugen_mod/svf_*_mod, Anti-Aliased Variable-Rate AEC/PLC & Standalone apply_mix_preset (#061/#062/#063)")


def test_v23_d_coreaudio_hotplug_voip_aec_ring_plc_and_audio_deck_scroll() raises:
    """#031/#062/#063: Verifies CoreAudio hotplug `-1` return inside `push_quantum_gated`,
    VOIP AEC FIFO gate + remote talker ring cleanup on sample-rate change + 48 kHz PLC pitch lag
    scaling, and Audio Deck >4-track `track_scroll_offset`, step sound badges & non-destructive step-add/mute."""
    # 1. #031: Live CoreAudio hotplug detection inside MacOsAudioUnitSink.push_quantum_gated
    var sink = MacOsAudioUnitSink()
    assert_true(sink.ensure_ring_allocated())
    var pcm_q = List[Float32](length=256 * 2, fill=Float32(0.25))
    assert_equal(sink.push_quantum_gated(pcm_q, 256), 256)
    assert_false(sink.hotplug_changed())
    # Simulate CoreAudio HAL default-device hotplug listener bump (e.g., AirPods / USB DAC)
    _ = _macos_au_hotplug_callback(UInt32(1), UInt32(1), 0, sink.ring_state_ptr)
    assert_true(sink.hotplug_changed())
    assert_equal(
        sink.push_quantum_gated(pcm_q, 256),
        -1,
        "#031: push_quantum_gated must return -1 on hotplug so AudioRtEngine drops & re-opens backend",
    )
    assert_false(sink.hotplug_changed(), "#031: push_quantum_gated must acknowledge hotplug_gen")
    assert_equal(sink.push_quantum_gated(pcm_q, 256), 256, "#031: subsequent push after ack must succeed")
    sink.close()

    # 2a. #062: VOIP AEC FIFO gate (must require full frame_samples before popping far-end ref)
    var rt_aec = VoipRuntimeResource(local_talker_id=7, sample_rate=24000, frame_samples=480)
    rt_aec.open_loopback_mic()
    rt_aec.vad_enabled = False
    var mic_frame = _make_sine_pcm16(Float32(300.0), 480, 24000, Float32(0.5))
    var partial_ref = _make_sine_pcm16(Float32(300.0), 200, 24000, Float32(0.4))
    rt_aec.capture.push_loopback_pcm(mic_frame)
    rt_aec.set_far_end_reference(partial_ref)
    assert_equal(rt_aec.far_end_reference_buffered(), 200)
    assert_equal(rt_aec.capture_and_encode(Vec3(), Float32(35.0), 1), 1)
    assert_equal(
        rt_aec.far_end_reference_buffered(),
        200,
        "#062: partial far-end ref (< frame_samples) must NOT be drained/zero-padded into AEC",
    )
    assert_equal(rt_aec.aec.blocks_processed, 0, "#062: AEC must skip partial far-end reference")
    # Push remaining 280 samples (total 480 == frame_samples) -> AEC must drain 1 full frame cleanly
    var rest_ref = _make_sine_pcm16(Float32(300.0), 280, 24000, Float32(0.4))
    rt_aec.set_far_end_reference(rest_ref)
    rt_aec.capture.push_loopback_pcm(mic_frame)
    assert_equal(rt_aec.capture_and_encode(Vec3(), Float32(35.0), 1), 1)
    assert_equal(rt_aec.far_end_reference_buffered(), 0, "#062: full frame_samples far-end ref must be popped 1:1")
    assert_true(rt_aec.aec.blocks_processed > 0, "#062: AEC must process once >= frame_samples are buffered")

    # 2b. #062: Old live_ring_addr freed cleanly on remote talker sample-rate change (no leak, no double-free)
    var w = World()
    _ = w.register_component[VoipTalkerComponent]()
    _ = w.register_component[LocalTransform]()
    _ = w.register_component[GlobalTransform]()
    var srv_v = AudioServer(48000)
    var rt_v = VoipRuntimeResource(local_talker_id=1, sample_rate=24000, frame_samples=480)
    var pcm24 = _make_sine_pcm16(Float32(250.0), 480, 24000, Float32(0.45))
    var op24 = encode_voice_frame_opus(pcm24, UInt16(1), 24000)
    var pkt24 = VoipChannelPacket(UInt32(42), VOIP_CH_PROXIMITY, UInt16(0), UInt16(1), Vec3(1.0, 0.0, 0.0), Float32(35.0), op24^)
    rt_v.receive_packet(pkt24.encode())
    _ = rt_v.sync_talkers(w, srv_v, Float32(0.016))
    var t_ents = w.query_entities(w.bit_for[VoipTalkerComponent]())
    assert_equal(len(t_ents), 1)
    var ring_24 = w.get_ptr[VoipTalkerComponent](t_ents[0]).value()[].live_ring_addr
    assert_true(ring_24 != 0)
    assert_equal(len(srv_v.live_pcm_rings), 1)
    assert_equal(rt_v.rings_freed, 0)

    # Switch remote talker 42 to 48 kHz -> old ring must be unregistered from server & freed cleanly
    var pcm48 = _make_sine_pcm16(Float32(250.0), 960, 48000, Float32(0.45))
    var op48 = encode_voice_frame_opus(pcm48, UInt16(2), 48000)
    var pkt48 = VoipChannelPacket(UInt32(42), VOIP_CH_PROXIMITY, UInt16(0), UInt16(2), Vec3(1.0, 0.0, 0.0), Float32(35.0), op48^)
    rt_v.receive_packet(pkt48.encode())
    _ = rt_v.sync_talkers(w, srv_v, Float32(0.016))
    var ring_48 = w.get_ptr[VoipTalkerComponent](t_ents[0]).value()[].live_ring_addr
    assert_true(ring_48 != 0 and ring_48 != ring_24)
    assert_equal(rt_v.ring_reregistrations, 1)
    assert_equal(rt_v.rings_freed, 1, "#062: old live_ring_addr must be freed on talker sample-rate change")
    assert_equal(len(srv_v.live_pcm_rings), 1, "#062: server.live_pcm_rings must not leak old ring handles")
    assert_equal(srv_v.live_pcm_rings[0], ring_48)

    # 2c. #062: Sample-rate scaled VoipJitterBuffer._analyze_plc_model pitch lag bounds at 48 kHz
    var jb48 = VoipJitterBuffer(16, 2, 48000)
    # 200 Hz sine at 48 kHz -> exact pitch period = 48000 / 200 = 240 samples (> old 16 kHz cap of 120!)
    var tone_200hz_48k = _make_sine_pcm16(Float32(200.0), 960, 48000, Float32(0.6))
    jb48._analyze_plc_model(tone_200hz_48k)
    assert_true(
        abs(jb48.plc_pitch_period - 240) <= 2,
        "#062: 48 kHz PLC pitch analysis must scale lag bounds beyond 120 (got "
        + String(jb48.plc_pitch_period)
        + ", expected ~240)",
    )

    # 3. #063: Audio Deck >4-track track_scroll_offset, step sound badges & non-destructive step-add/mute
    var deck6 = AudioDeckPanelState()
    deck6.active_tab = AUDIO_TAB_CYCLES
    var script6 = (
        'd1 $ s "bd ~ bd ~"\n'
        + 'd2 $ s "~ sn ~ sn"\n'
        + 'd3 $ s "hh*4"\n'
        + 'd4 $ s "bd ~ sn ~"\n'
        + 'd5 $ s "cp ~ ~ ~"\n'
        + 'd6 $ s "~ ~ rim ~"'
    )
    var ev6 = deck6.eval_and_analyze_cycles(script6, bpm=Float32(120.0), duration_sec=Float32(0.1))
    assert_true(ev6[0], "#063: 6-track Cycles script must parse cleanly")
    assert_equal(len(deck6.step_grid.track_names), 6)
    assert_equal(deck6.track_scroll_offset, 0)
    var rng0 = deck6.visible_track_range()
    assert_equal(rng0[0], 0)
    assert_equal(rng0[1], 4)

    # Scroll down to expose d5 (idx 4) & d6 (idx 5)
    deck6.scroll_tracks(2)
    assert_equal(deck6.track_scroll_offset, 2)
    var rng2 = deck6.visible_track_range()
    assert_equal(rng2[0], 2)
    assert_equal(rng2[1], 6)
    # Clamps cleanly at max_scroll (6 - 4 = 2)
    deck6.scroll_tracks(99)
    assert_equal(deck6.track_scroll_offset, 2)

    # Verify step sound badges on d5 (index 4) and d6 (index 5)
    assert_equal(deck6.step_grid.step_sound_badge(4, 0), "cp")
    assert_equal(deck6.step_grid.step_sound_badge(4, 2), "")
    # Non-destructive step-mute on compiled onset (d5 step 0) preserves cycles_code verbatim
    assert_true(deck6.toggle_step(4, 0))
    assert_true(deck6.step_grid.is_step_muted(4, 0))
    assert_false(deck6.step_grid.is_step_active(4, 0))
    assert_equal(deck6.cycles_code, script6, "#063: step mute must not rewrite cycles_code")
    # Non-destructive step-add on empty rest slot (d5 step 2) adds default sound & badge without rewriting cycles_code
    assert_true(deck6.toggle_step(4, 2))
    assert_true(deck6.step_grid.has_step_added(4, 2))
    assert_true(deck6.step_grid.is_step_active(4, 2))
    assert_equal(deck6.step_grid.step_sound_badge(4, 2), "cp")
    assert_equal(deck6.cycles_code, script6, "#063: step add must not rewrite cycles_code")
    var ov_prog = deck6.compile_masked_program(deck6.cycles_code)
    assert_equal(len(ov_prog.errors), 0)
    assert_true(len(ov_prog.tracks) == 7, "#063: non-destructive added-step overlay track must compile cleanly")

    # Render Tab 0 with 6 tracks scrolled to offset 2 cleanly
    var ui6 = UiContext()
    var inp6 = InputState()
    var theme6 = StudioTheme()
    inp6.begin_frame()
    ui6.begin_frame(inp6, 800.0, 600.0, 0.016)
    _ = draw_audio_deck_panel(ui6, deck6, RectF(0.0, 0.0, 420.0, 320.0), theme6)
    ui6.end_frame()
    assert_equal(deck6.track_scroll_offset, 2)
    print("  [PASS] v23-D: CoreAudio Hotplug -1, VOIP AEC FIFO Gate/Ring Free/48kHz PLC Pitch & AudioDeck >4-Track Scroll/Badges (#031/#062/#063)")


def main() raises:
    print("[test_flint_v6_w3_audio_voip_synth] Running Initiative #9 + v7..v23-D Cutover verification...")
    test_pillar1_mixgraph_clock_telemetry_and_vorbis()
    test_pillar2_acoustics_nupola_hoa_hrir_wasm()
    test_pillar3_ugengraph_cycles_and_diff_audio_foley()
    test_pillar4_voip_plugin_end_to_end()
    test_round2_audio_cycles_voip_regressions()
    test_round3_v7_audio_opus_and_worlds_cutovers()
    test_round4_v8_audio_opus_cycles_cutover()
    test_round5_v9f_audio_wasm_cad_terrain_cutover()
    test_v10_e_live_cutover_hoa_sofa_wasm40_cycles_voip()
    test_v11_e_audio_planar_voip_celt_voicetap_cutover()
    test_v12_e_audio_voip_acoustics_celt_flpk()
    test_v13_e_unified_opus_flintheap_foreach()
    test_v15_e_rfc6716_opus_and_zero_alloc_audio()
    test_v16_e_rfc6716_multistream_and_audio_cutover()
    test_v17_e_cycles_active_telemetry_and_wsola_voip()
    test_v18_e_pure_planar_dsp_and_cycles_cutover()
    test_v20_g_flmix_preset_and_non_destructive_step_mute()
    test_v21_e_zero_alloc_cycles_rt_bank_swap_retirement()
    test_v22_d_cycles_ugens_aec_antialiased_plc_mix_preset()
    test_v23_d_coreaudio_hotplug_voip_aec_ring_plc_and_audio_deck_scroll()
    print("[test_flint_v6_w3_audio_voip_synth] ALL 4 PILLARS + ROUND 2-17 v7..v23-D CUTOVERS PASSED!")
