"""Flint v5 Audio Plugin & ECS Component Schemas (`flint.audio.plugin`).

Provides:
- `AudioSyncStateResource`: `Resource` holding headless/RT flags, previous listener
  velocity tracking, `AcousticMaterialTable`, and optional `Bvh8MeshCollider` for
  raycast emitter occlusion.
- `AudioListenerComponent` & `AudioEmitterComponent` implementing `SerializableComponent`
  with explicit `world.set_component_binary_hooks` for non-trivial structs.
- `register_audio_components(mut world: World)` & `register_audio_codecs(mut reg: ComponentRegistry)`.
- Optional physics occlusion provider: with `AudioPlugin(physics_occlusion=True)` every
  `occlusion_every_n_frames` frames each occlusion-enabled emitter is raycast from the
  listener through the `PhysicsWorld` (read-only `raycast_all`) and the accumulated
  per-material transmission loss feeds the emitter's occlusion gain / low-pass cutoff.
  A static `Bvh8MeshCollider` in `occlusion_bvh` (see `set_occlusion_geometry`) still wins.
- `AudioPlugin`: inserts `AudioServer` directly as a `Resource`, starts headless or
  interactive RT thread in `STAGE_STARTUP`, syncs `-Z` forward/`+X` right/`+Y` up
  listener and spatial emitters in `STAGE_LAST` (after `TransformPlugin`), and
  stops the RT thread cleanly in `STAGE_SHUTDOWN`.
"""
from std.collections import Dict, List
from std.ffi import external_call, _get_global
from std.math import abs, max, exp, isfinite
from std.sys import size_of
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FrameTime,
    Resource,
    Resources,
    STAGE_LAST,
    STAGE_PRE_UPDATE,
    STAGE_SHUTDOWN,
    STAGE_STARTUP,
)
from flint.anim.facial import VoiceMorphStream
from flint.assets.asset_ref import AssetRef
from flint.assets.flpk_v3 import ASSET_KIND_AUDIO
from flint.core.json import JsonDocument
from flint.core.json_write import json_quote
from flint.assets.server import AssetServer
from flint.audio.acoustics import (
    AcousticMaterialTable,
    AcousticOcclusionResult,
    AcousticPortal,
    CLEAR_CUTOFF_HZ,
    MultiBandRoomAcoustics,
    PortalDiffractionResult,
    RoomProbeResult,
    evaluate_emitter_acoustics,
    evaluate_portal_diffraction,
    probe_room_sabine_rt60,
    trace_emitter_early_reflections,
    trace_multiband_room_acoustics,
)
from flint.audio.biome_soundscape import (
    BiomeWeatherState,
    blend_biome_weather,
    extract_vehicle_audio_telemetry,
)
from flint.audio.design import SoundBank
from flint.audio.foley import FOLEY_MAT_STONE, FOLEY_MAT_WATER
from flint.audio.music_director import MusicDirectorPlugin, MusicDirectorResource
from flint.audio.server import (
    AUX_REVERB_ZONES,
    AudioServer,
    BUS_SFX,
    BUS_VOICE,
    MAX_VEHICLE_AUDIO_SLOTS,
    SoundHandle,
)
from flint.ml.kokoro import KokoroTTS
from flint.ml.phonemize import G2P
from flint.platform.os import close_fd, file_size
from flint.audio.speech import SpeechQueueResource, register_neural_tts_provider
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import (
    Entity,
    ParallelCommands,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.physics.bvh import Bvh8MeshCollider
from flint.physics.events import EVENT_HIT, EVENT_JOINT_BREAK, EVENT_WATER_ENTER
from flint.physics.plugin import (
    PhysicsEventsResource,
    PhysicsSyncStateResource,
    RigidBodyComponent,
    VehicleComponent,
)
from flint.physics.world import PhysicsWorld, SceneCastHit
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import GlobalTransform, SerializableComponent


# ---------------------------------------------------------------------------
# Automatic Kokoro-82M Neural TTS Registration (keeps `flint.platform.speech` free of `flint.ml`)
# ---------------------------------------------------------------------------

struct _KokoroAudioBackendSlot(Movable):
    var tts: Optional[KokoroTTS]
    var gb: Optional[G2P]
    var dir: String

    def __init__(out self):
        self.tts = None
        self.gb = None
        self.dir = String()


def _kokoro_backend_slot_init() -> Optional[Pointer[NoneType, MutUntrackedOrigin]]:
    var raw = external_call["calloc", Int](Int(1), max(64, size_of[_KokoroAudioBackendSlot]()))
    var p = Pointer[_KokoroAudioBackendSlot, MutAnyOrigin](unsafe_from_address=raw)
    __get_address_as_uninit_lvalue(p._mlir_value) = _KokoroAudioBackendSlot()
    return Pointer[NoneType, MutUntrackedOrigin](unsafe_from_address=raw)


def _kokoro_backend_slot_destroy(p: Optional[Pointer[NoneType, MutUntrackedOrigin]]):
    pass


def _kokoro_backend_slot() -> Pointer[_KokoroAudioBackendSlot, MutAnyOrigin]:
    var g = _get_global[
        "FLINT_AUDIO_KOKORO_BACKEND_SLOT",
        _kokoro_backend_slot_init,
        _kokoro_backend_slot_destroy,
    ]()
    return Pointer[_KokoroAudioBackendSlot, MutAnyOrigin](unsafe_from_address=Int(g.value()))


def _kokoro_blend_voice(mut tts: KokoroTTS, spec: String) raises:
    """Registers a weighted style blend `\"a*0.7+b*0.3\"` under its own name in `tts.voices`."""
    if spec in tts.voices:
        return
    var acc = List[Float32]()
    var total = Float32(0.0)
    for part in spec.split("+"):
        var p = String(part)
        var w = Float32(1.0)
        var name = p
        var star = p.find("*")
        if star >= 0:
            name = String(p[byte=0:star])
            w = Float32(Float64(String(p[byte=star + 1:])))
        var pack = tts.voice(name)
        if len(acc) == 0:
            acc = List[Float32](length=len(pack), fill=0.0)
        for k in range(min(len(acc), len(pack))):
            acc[k] += pack[k] * w
        total += w
    if total > Float32(0.0) and total != Float32(1.0):
        for k in range(len(acc)):
            acc[k] /= total
    tts.voices[spec] = acc^


def _kokoro_ensure_provider(dir: String, gpu: Bool) -> Bool:
    var b = _kokoro_backend_slot()
    if b[].tts and b[].dir == dir:
        return True
    b[].tts = None
    b[].gb = None
    b[].dir = dir
    try:
        var tts = KokoroTTS.load(dir, gpu)
        b[].tts = tts^
        if file_size(dir + "/lexicon/gb_gold.json") > 0:
            b[].gb = G2P.load(dir + "/lexicon", True)
        return True
    except e:
        print("[flint.audio] Kokoro failed to load from", dir, "(", e, "), using Klatt fallback")
        b[].tts = None
        return False


def _kokoro_synth_provider(
    text: String,
    voice: String,
    speed: Float64,
    british: Bool,
    out_ptr: Pointer[List[Float32], MutAnyOrigin],
) -> Bool:
    var b = _kokoro_backend_slot()
    if not b[].tts:
        return False
    try:
        ref tts = b[].tts.value()
        if voice.find("+") >= 0:
            _kokoro_blend_voice(tts, voice)
        var phonemes: String
        if british and b[].gb:
            phonemes = b[].gb.value().phonemize(text).phonemes
        else:
            phonemes = tts.g2p.phonemize(text).phonemes
        var sp = tts.speak_phonemes(phonemes, voice, speed)
        out_ptr[unsafe_offset=0] = sp.samples.copy()
        return len(out_ptr[unsafe_offset=0]) > 0
    except e:
        print("[flint.audio] Kokoro synthesis failed (", e, "), using Klatt fallback")
        return False


def register_kokoro_neural_tts():
    """Registers `flint.ml.kokoro.KokoroTTS` as the active neural TTS provider for `flint.platform.speech`."""
    register_neural_tts_provider(_kokoro_ensure_provider, _kokoro_synth_provider)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@always_inline
def _f32_s(v: Float32) -> String:
    return String(Float64(v))


def _vec3_json(v: Vec3) -> String:
    return "[" + _f32_s(v.x) + ", " + _f32_s(v.y) + ", " + _f32_s(v.z) + "]"


def _read_vec3_json(doc: JsonDocument, node: Int, fallback: Vec3 = Vec3()) -> Vec3:
    if doc.array_size(node) < 3:
        return fallback
    return Vec3(
        Float32(doc.number(doc.at(node, 0), Float64(fallback.x))),
        Float32(doc.number(doc.at(node, 1), Float64(fallback.y))),
        Float32(doc.number(doc.at(node, 2), Float64(fallback.z))),
    )


def _audio_bin_write[C: SerializableComponent](comp_addr: Int, writer_addr: Int):
    ref comp = Pointer[C, ImmutAnyOrigin](unsafe_from_address=comp_addr)[unsafe_offset=0]
    ref out = Pointer[BlobWriter, MutAnyOrigin](unsafe_from_address=writer_addr)[unsafe_offset=0]
    out.begin(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
    comp.write_bin(out)
    out.end()


def _audio_bin_read[C: SerializableComponent](comp_addr: Int, reader_addr: Int) -> Bool:
    ref reader = Pointer[BlobReader, MutAnyOrigin](unsafe_from_address=reader_addr)[unsafe_offset=0]
    try:
        var ver = reader.enter(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
        var val = C.read_bin(reader, ver)
        reader.leave()
        var dst = Pointer[C, MutAnyOrigin](unsafe_from_address=comp_addr)
        __get_address_as_uninit_lvalue(dst._mlir_value) = val^
        return True
    except:
        return False


def _register_non_trivial_audio[C: SerializableComponent](mut world: World):
    var tid = world.register_component[C]()
    comptime is_triv = C.__copy_ctor_is_trivial and C.__move_ctor_is_trivial and C.__del__is_trivial
    if not is_triv and tid >= 0 and not world.components[tid].has_custom_bin:
        world.set_component_binary_hooks(
            tid, _audio_bin_write[C], _audio_bin_read[C]
        )


def _register_audio_bin_hooks[C: SerializableComponent](mut world: World):
    var tid = world.register_component[C]()
    if tid >= 0 and not world.components[tid].has_custom_bin:
        world.set_component_binary_hooks(
            tid, _audio_bin_write[C], _audio_bin_read[C]
        )


# ---------------------------------------------------------------------------
# Resource
# ---------------------------------------------------------------------------

struct _TrackedAudioEmitter(Copyable, ImplicitlyCopyable, Movable):
    var entity_bits: UInt64
    var handle: SoundHandle
    var asset_id: Int

    def __init__(out self, entity_bits: UInt64 = 0, handle: SoundHandle = SoundHandle(), asset_id: Int = -1):
        self.entity_bits = entity_bits
        self.handle = handle
        self.asset_id = asset_id


struct AudioDesignResource(Resource, Movable):
    """ECS `Resource` wrapping `SoundBank` (events, RTPCs, mixer snapshots), ticked by `AudioPlugin`."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.audio.AudioDesignResource")
    var bank: SoundBank

    def __init__(out self):
        self.bank = SoundBank()

    def post_event(
        mut self, mut server: AudioServer, name: String, pos: Vec3 = Vec3(), vel: Vec3 = Vec3()
    ) -> SoundHandle:
        return self.bank.post_event(server, name, pos, vel)

    def stop_event(mut self, mut server: AudioServer, name: String, fade_seconds: Float32 = 0.0) -> Int:
        return self.bank.stop_event(server, name, fade_seconds)

    def set_parameter(mut self, name: String, value: Float32) -> Bool:
        return self.bank.set_parameter(name, value)

    def activate_snapshot(mut self, name: String, blend_seconds: Float32 = 0.0) -> Bool:
        return self.bank.activate_snapshot(name, blend_seconds)

    def deactivate_snapshot(mut self, blend_seconds: Float32 = 0.0):
        self.bank.deactivate_snapshot(blend_seconds)


struct AudioSyncStateResource(Resource, Movable):
    """Listener velocity tracking, headless mode flag, active emitters, and occlusion geometry."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.audio.AudioSyncStateResource")
    var headless: Bool
    var rt_started: Bool
    var prev_listener_pos: Vec3
    var prev_listener_bits: UInt64
    var has_prev_listener: Bool
    var material_table: AcousticMaterialTable
    var occlusion_bvh: List[Bvh8MeshCollider]
    var active_emitters: List[_TrackedAudioEmitter]
    var emitter_to_slot: Dict[UInt64, Int]
    var physics_occlusion: Bool
    var occlusion_every_n: Int
    var occlusion_frame: Int
    var occlusion_queries: Int
    # Live Sabine RT60 room probe state (`ACMD_SET_ROOM_PROBE`)
    var room_probe_enabled: Bool
    var room_probe_every_n: Int
    var room_probe_frame: Int
    var room_probe_count: Int
    var dynamic_reverb_zone: Int
    var last_room_probe_pos: Vec3
    var has_room_probe_pos: Bool
    var last_room_probe: RoomProbeResult
    # Live Physics -> SIMD8 Modal Foley bridge state
    var physics_foley_enabled: Bool
    var foley_event_cursor: Int
    var foley_cooldown_sec: Float32
    var foley_pair_cooldowns: Dict[UInt64, Float32]
    var foley_impacts_triggered: Int
    var foley_splashes_triggered: Int
    var foley_continuous_updates: Int
    # Live UPOLA convolution IR auto-update & portal/biome/vehicle sync counters
    var convolver_auto_ir: Bool
    var last_convolver_rt60: Float32
    var portal_diffractions_applied: Int
    var biome_sync_count: Int
    var vehicle_sync_count: Int

    def __init__(out self, headless: Bool = False):
        self.headless = headless
        self.rt_started = False
        self.prev_listener_pos = Vec3()
        self.prev_listener_bits = 0
        self.has_prev_listener = False
        self.material_table = AcousticMaterialTable()
        self.occlusion_bvh = List[Bvh8MeshCollider]()
        self.active_emitters = List[_TrackedAudioEmitter]()
        self.emitter_to_slot = Dict[UInt64, Int]()
        self.physics_occlusion = False
        self.occlusion_every_n = 4
        self.occlusion_frame = 0
        self.occlusion_queries = 0
        self.room_probe_enabled = True
        self.room_probe_every_n = 8
        self.room_probe_frame = 0
        self.room_probe_count = 0
        self.dynamic_reverb_zone = 3
        self.last_room_probe_pos = Vec3()
        self.has_room_probe_pos = False
        self.last_room_probe = RoomProbeResult()
        self.physics_foley_enabled = True
        self.foley_event_cursor = 0
        self.foley_cooldown_sec = Float32(0.045)
        self.foley_pair_cooldowns = Dict[UInt64, Float32]()
        self.foley_impacts_triggered = 0
        self.foley_splashes_triggered = 0
        self.foley_continuous_updates = 0
        self.convolver_auto_ir = True
        self.last_convolver_rt60 = Float32(-1.0)
        self.portal_diffractions_applied = 0
        self.biome_sync_count = 0
        self.vehicle_sync_count = 0

    def set_occlusion_geometry(mut self, var bvh: Bvh8MeshCollider):
        """Uses a static acoustic mesh for emitter occlusion (takes precedence over physics)."""
        self.occlusion_bvh.clear()
        self.occlusion_bvh.append(bvh^)

    def enable_physics_occlusion(mut self, every_n_frames: Int = 4):
        self.physics_occlusion = True
        self.occlusion_every_n = max(1, every_n_frames)

    def record_emitter(mut self, entity: Entity, handle: SoundHandle, asset_id: Int = -1):
        var bits = entity.to_bits()
        var found = self.emitter_to_slot.get(bits)
        if found:
            self.active_emitters[found.value()].handle = handle
            self.active_emitters[found.value()].asset_id = asset_id
        else:
            var idx = len(self.active_emitters)
            self.emitter_to_slot[bits] = idx
            self.active_emitters.append(_TrackedAudioEmitter(bits, handle, asset_id))


# ---------------------------------------------------------------------------
# 2 Serializable ECS Audio Components
# ---------------------------------------------------------------------------

struct AudioListenerComponent(SerializableComponent, ImplicitlyCopyable):
    """Spatial audio listener marker attached to an entity with `GlobalTransform`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.audio.AudioListenerComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "AudioListenerComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("ALIS")
    comptime SCHEMA_VERSION: Int = 1

    var active: Bool
    var priority: Int
    var volume_scale: Float32
    var enable_room_probe: Bool
    var has_prev_pos: Bool

    def __init__(
        out self,
        active: Bool = True,
        priority: Int = 0,
        volume_scale: Float32 = 1.0,
        enable_room_probe: Bool = False,
    ):
        self.active = active
        self.priority = priority
        self.volume_scale = volume_scale
        self.enable_room_probe = enable_room_probe
        self.has_prev_pos = False

    def write_bin(self, mut out: BlobWriter):
        out.boolean(self.active)
        out.integer(self.priority)
        out.f32(self.volume_scale)
        out.boolean(self.enable_room_probe)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var act = reader.boolean()
        var prio = reader.integer()
        var vol = reader.f32()
        var rp = reader.boolean()
        if reader.failed:
            raise Error("AudioListenerComponent: truncated blob")
        return Self(act, prio, vol, rp)

    def write_json(self) -> String:
        return (
            "{\"active\": " + ("true" if self.active else "false")
            + ", \"priority\": " + String(self.priority)
            + ", \"volume_scale\": " + _f32_s(self.volume_scale)
            + ", \"enable_room_probe\": " + ("true" if self.enable_room_probe else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var act = doc.boolean(doc.object_get(node, "active"), True)
        var prio = doc.integer(doc.object_get(node, "priority"), 0)
        var vol = Float32(doc.number(doc.object_get(node, "volume_scale"), 1.0))
        var rp = doc.boolean(doc.object_get(node, "enable_room_probe"), False)
        return Self(act, prio, vol, rp)


struct AudioEmitterComponent(SerializableComponent):
    """Spatial or 2D audio emitter component synced against `AudioServer`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.audio.AudioEmitterComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "AudioEmitterComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("AEMT")
    comptime SCHEMA_VERSION: Int = 3

    var asset_id: Int
    var asset_path: String
    var volume: Float32
    var pitch: Float32
    var bus_id: Int
    var looping: Bool
    var spatial: Bool
    var priority: Int
    var ref_dist: Float32
    var max_dist: Float32
    var play_on_spawn: Bool
    var playing: Bool
    var auto_play_pending: Bool
    var enable_occlusion: Bool
    var occlusion_gain: Float32
    var cutoff_hz: Float32
    var obstruction: Float32
    var occ_gain_low: Float32
    var occ_gain_mid: Float32
    var occ_gain_high: Float32
    var prev_pos: Vec3
    var has_prev_pos: Bool
    var handle: SoundHandle
    var audio_ref: AssetRef
    var streaming: Bool

    def __init__(
        out self,
        asset_id: Int = -1,
        asset_path: String = "",
        volume: Float32 = 1.0,
        pitch: Float32 = 1.0,
        bus_id: Int = BUS_SFX,
        looping: Bool = False,
        spatial: Bool = True,
        priority: Int = 1,
        ref_dist: Float32 = 15.0,
        max_dist: Float32 = 350.0,
        play_on_spawn: Bool = False,
        playing: Bool = False,
        auto_play_pending: Bool = False,
        enable_occlusion: Bool = False,
        occlusion_gain: Float32 = 1.0,
        cutoff_hz: Float32 = CLEAR_CUTOFF_HZ,
        obstruction: Float32 = 0.0,
        var audio_ref: AssetRef = AssetRef(),
        streaming: Bool = False,
    ):
        self.asset_id = asset_id
        self.asset_path = asset_path
        self.volume = volume
        self.pitch = pitch
        self.bus_id = bus_id
        self.looping = looping
        self.spatial = spatial
        self.priority = priority
        self.ref_dist = ref_dist
        self.max_dist = max_dist
        self.play_on_spawn = play_on_spawn
        self.playing = playing
        self.auto_play_pending = auto_play_pending or play_on_spawn
        self.enable_occlusion = enable_occlusion
        self.occlusion_gain = occlusion_gain
        self.cutoff_hz = cutoff_hz
        self.obstruction = obstruction
        self.occ_gain_low = occlusion_gain
        self.occ_gain_mid = occlusion_gain
        self.occ_gain_high = occlusion_gain
        self.prev_pos = Vec3()
        self.has_prev_pos = False
        self.handle = SoundHandle()
        self.audio_ref = audio_ref^
        self.streaming = streaming
        if self.audio_ref.is_empty() and self.asset_path.byte_length() > 0:
            self.audio_ref = AssetRef.from_path(self.asset_path, ASSET_KIND_AUDIO)
        elif self.asset_path.byte_length() == 0 and self.audio_ref.rel_path.byte_length() > 0:
            self.asset_path = self.audio_ref.rel_path

    def play(mut self):
        self.playing = True
        self.auto_play_pending = True

    def stop(mut self):
        self.playing = False
        self.auto_play_pending = False

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.asset_id)
        out.text(self.asset_path)
        out.f32(self.volume)
        out.f32(self.pitch)
        out.integer(self.bus_id)
        out.boolean(self.looping)
        out.boolean(self.spatial)
        out.integer(self.priority)
        out.f32(self.ref_dist)
        out.f32(self.max_dist)
        out.boolean(self.play_on_spawn)
        out.boolean(self.playing)
        out.boolean(self.auto_play_pending)
        out.boolean(self.enable_occlusion)
        out.f32(self.occlusion_gain)
        out.f32(self.cutoff_hz)
        out.f32(self.obstruction)
        out.vec3(self.prev_pos)
        out.boolean(self.has_prev_pos)
        self.audio_ref.write_bin(out)
        out.boolean(self.streaming)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var aid = reader.integer()
        var apath = reader.text()
        var vol = reader.f32()
        var pit = reader.f32()
        var bid = reader.integer()
        var loop = reader.boolean()
        var spat = reader.boolean()
        var prio = reader.integer()
        var rdist = reader.f32()
        var mdist = reader.f32()
        var pos_spawn = reader.boolean()
        var pl = reader.boolean()
        var pending = reader.boolean()
        var occ = reader.boolean()
        var ogain = reader.f32()
        var cut = reader.f32()
        var obs = reader.f32()
        var pp = reader.vec3()
        var hpp = reader.boolean()
        var aref = AssetRef()
        if version >= 2:
            aref = AssetRef.read_bin(reader, 1)
        var streaming = reader.boolean() if version >= 3 else False
        if reader.failed:
            raise Error("AudioEmitterComponent: truncated blob")
        if version < 2:
            if aref.is_empty() and apath.byte_length() > 0:
                aref = AssetRef.from_path(apath, ASSET_KIND_AUDIO)
            elif apath.byte_length() == 0 and aref.rel_path.byte_length() > 0:
                apath = aref.rel_path
        var out = Self(
            aid, apath, vol, pit, bid, loop, spat, prio, rdist, mdist,
            pos_spawn, pl, pending, occ, ogain, cut, obs,
        )
        out.asset_path = apath
        out.audio_ref = aref^
        out.streaming = streaming
        out.auto_play_pending = pending
        out.prev_pos = pp
        out.has_prev_pos = hpp
        out.handle = SoundHandle()
        return out^

    def write_json(self) -> String:
        return (
            "{\"asset_id\": " + String(self.asset_id)
            + ", \"asset_path\": " + json_quote(self.asset_path)
            + ", \"streaming\": " + ("true" if self.streaming else "false")
            + ", \"volume\": " + _f32_s(self.volume)
            + ", \"pitch\": " + _f32_s(self.pitch)
            + ", \"bus_id\": " + String(self.bus_id)
            + ", \"looping\": " + ("true" if self.looping else "false")
            + ", \"spatial\": " + ("true" if self.spatial else "false")
            + ", \"priority\": " + String(self.priority)
            + ", \"ref_dist\": " + _f32_s(self.ref_dist)
            + ", \"max_dist\": " + _f32_s(self.max_dist)
            + ", \"play_on_spawn\": " + ("true" if self.play_on_spawn else "false")
            + ", \"playing\": " + ("true" if self.playing else "false")
            + ", \"auto_play_pending\": " + ("true" if self.auto_play_pending else "false")
            + ", \"enable_occlusion\": " + ("true" if self.enable_occlusion else "false")
            + ", \"occlusion_gain\": " + _f32_s(self.occlusion_gain)
            + ", \"cutoff_hz\": " + _f32_s(self.cutoff_hz)
            + ", \"obstruction\": " + _f32_s(self.obstruction)
            + ", \"prev_pos\": " + _vec3_json(self.prev_pos)
            + ", \"has_prev_pos\": " + ("true" if self.has_prev_pos else "false")
            + ", \"audio_ref\": " + self.audio_ref.write_json()
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var aid = doc.integer(doc.object_get(node, "asset_id"), -1)
        var apath = doc.text(doc.object_get(node, "asset_path"), "")
        var vol = Float32(doc.number(doc.object_get(node, "volume"), 1.0))
        var pit = Float32(doc.number(doc.object_get(node, "pitch"), 1.0))
        var bid = doc.integer(doc.object_get(node, "bus_id"), BUS_SFX)
        var loop = doc.boolean(doc.object_get(node, "looping"), False)
        var spat = doc.boolean(doc.object_get(node, "spatial"), True)
        var prio = doc.integer(doc.object_get(node, "priority"), 1)
        var rdist = Float32(doc.number(doc.object_get(node, "ref_dist"), 15.0))
        var mdist = Float32(doc.number(doc.object_get(node, "max_dist"), 350.0))
        var pos_spawn = doc.boolean(doc.object_get(node, "play_on_spawn"), False)
        var pl = doc.boolean(doc.object_get(node, "playing"), False)
        var pending = doc.boolean(doc.object_get(node, "auto_play_pending"), pos_spawn)
        var occ = doc.boolean(doc.object_get(node, "enable_occlusion"), False)
        var ogain = Float32(doc.number(doc.object_get(node, "occlusion_gain"), 1.0))
        var cut = Float32(doc.number(doc.object_get(node, "cutoff_hz"), Float64(CLEAR_CUTOFF_HZ)))
        var obs = Float32(doc.number(doc.object_get(node, "obstruction"), 0.0))
        var pp = _read_vec3_json(doc, doc.object_get(node, "prev_pos"), Vec3())
        var hpp = doc.boolean(doc.object_get(node, "has_prev_pos"), False)
        var anode = doc.object_get(node, "audio_ref")
        var aref = AssetRef.read_json(doc, anode) if anode >= 0 else AssetRef()
        if aref.is_empty() and apath.byte_length() > 0:
            aref = AssetRef.from_path(apath, ASSET_KIND_AUDIO)
        elif apath.byte_length() == 0 and aref.rel_path.byte_length() > 0:
            apath = aref.rel_path
        var out = Self(
            aid, apath, vol, pit, bid, loop, spat, prio, rdist, mdist,
            pos_spawn, pl, pending, occ, ogain, cut, obs, aref^,
            streaming=doc.boolean(doc.object_get(node, "streaming"), False),
        )
        out.auto_play_pending = pending
        out.prev_pos = pp
        out.has_prev_pos = hpp
        return out^


struct FoleyMaterialComponent(SerializableComponent, ImplicitlyCopyable):
    """Acoustic material profile attaching zero-WAV SIMD8 modal foley (built-in or `.flfoley` asset ID) to a physics entity."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.audio.FoleyMaterialComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "FoleyMaterialComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("AFOL")
    comptime SCHEMA_VERSION: Int = 2

    var material_id: Int
    var mass_override_kg: Float32
    var scrape_gain: Float32
    var enabled: Bool
    var foley_asset_id: Int  # Optional `.flfoley` runtime ID (`>= FOLEY_MAT_COUNT`); `-1` uses built-in `material_id`

    def __init__(
        out self,
        material_id: Int = FOLEY_MAT_STONE,
        mass_override_kg: Float32 = 0.0,
        scrape_gain: Float32 = 1.0,
        enabled: Bool = True,
        foley_asset_id: Int = -1,
    ):
        self.material_id = material_id
        self.mass_override_kg = mass_override_kg
        self.scrape_gain = scrape_gain
        self.enabled = enabled
        self.foley_asset_id = foley_asset_id

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.material_id)
        out.f32(self.mass_override_kg)
        out.f32(self.scrape_gain)
        out.boolean(self.enabled)
        out.integer(self.foley_asset_id)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var mid = reader.integer()
        var mo = reader.f32()
        var sg = reader.f32()
        var en = reader.boolean()
        var faid = reader.integer() if version >= 2 else -1
        if reader.failed:
            raise Error("FoleyMaterialComponent: truncated blob")
        return Self(mid, mo, sg, en, faid)

    def write_json(self) -> String:
        return (
            "{\"material_id\": " + String(self.material_id)
            + ", \"mass_override_kg\": " + _f32_s(self.mass_override_kg)
            + ", \"scrape_gain\": " + _f32_s(self.scrape_gain)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + ", \"foley_asset_id\": " + String(self.foley_asset_id)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        return Self(
            material_id=doc.integer(doc.object_get(node, "material_id"), FOLEY_MAT_STONE),
            mass_override_kg=Float32(doc.number(doc.object_get(node, "mass_override_kg"), 0.0)),
            scrape_gain=Float32(doc.number(doc.object_get(node, "scrape_gain"), 1.0)),
            enabled=doc.boolean(doc.object_get(node, "enabled"), True),
            foley_asset_id=doc.integer(doc.object_get(node, "foley_asset_id"), -1),
        )


struct AcousticPortalComponent(SerializableComponent, ImplicitlyCopyable):
    """Dynamic doorway/window/corridor acoustic portal component (`APRT`) for UTD diffraction."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.audio.AcousticPortalComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "AcousticPortalComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("APRT")
    comptime SCHEMA_VERSION: Int = 1

    var half_width: Float32
    var half_height: Float32
    var openness: Float32
    var enabled: Bool

    def __init__(
        out self,
        half_width: Float32 = 0.85,
        half_height: Float32 = 1.15,
        openness: Float32 = 1.0,
        enabled: Bool = True,
    ):
        self.half_width = max(Float32(0.05), half_width)
        self.half_height = max(Float32(0.05), half_height)
        self.openness = max(Float32(0.0), min(Float32(1.0), openness))
        self.enabled = enabled

    def write_bin(self, mut out: BlobWriter):
        out.f32(self.half_width)
        out.f32(self.half_height)
        out.f32(self.openness)
        out.boolean(self.enabled)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var hw = reader.f32()
        var hh = reader.f32()
        var op = reader.f32()
        var en = reader.boolean()
        if reader.failed:
            raise Error("AcousticPortalComponent: truncated blob")
        return Self(hw, hh, op, en)

    def write_json(self) -> String:
        return (
            "{\"half_width\": " + _f32_s(self.half_width)
            + ", \"half_height\": " + _f32_s(self.half_height)
            + ", \"openness\": " + _f32_s(self.openness)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        return Self(
            half_width=Float32(doc.number(doc.object_get(node, "half_width"), 0.85)),
            half_height=Float32(doc.number(doc.object_get(node, "half_height"), 1.15)),
            openness=Float32(doc.number(doc.object_get(node, "openness"), 1.0)),
            enabled=doc.boolean(doc.object_get(node, "enabled"), True),
        )


struct BiomeAudioComponent(SerializableComponent, ImplicitlyCopyable):
    """Zero-WAV FOA biome weather soundscape component (`ABIO`) synced into `AudioServer`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.audio.BiomeAudioComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "BiomeAudioComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("ABIO")
    comptime SCHEMA_VERSION: Int = 2

    var weather: BiomeWeatherState
    var gain: Float32
    var enabled: Bool
    var radius_m: Float32
    var weight: Float32

    def __init__(
        out self,
        weather: BiomeWeatherState = BiomeWeatherState(),
        gain: Float32 = 1.0,
        enabled: Bool = True,
        radius_m: Float32 = 0.0,
        weight: Float32 = 1.0,
    ):
        self.weather = weather
        self.gain = max(Float32(0.0), gain)
        self.enabled = enabled
        self.radius_m = max(Float32(0.0), radius_m)
        self.weight = max(Float32(0.0), weight)

    def write_bin(self, mut out: BlobWriter):
        out.f32(self.weather.wind_speed_mps)
        out.vec3(self.weather.wind_dir)
        out.f32(self.weather.gustiness)
        out.f32(self.weather.rain_intensity)
        out.f32(self.weather.foliage_density)
        out.f32(self.weather.wetness)
        out.integer(self.weather.surface_material_id)
        out.f32(self.weather.time_of_day_01)
        out.f32(self.gain)
        out.boolean(self.enabled)
        out.f32(self.radius_m)
        out.f32(self.weight)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var ws = reader.f32()
        var wd = reader.vec3()
        var gu = reader.f32()
        var rn = reader.f32()
        var fo = reader.f32()
        var we = reader.f32()
        var sm = reader.integer()
        var td = reader.f32()
        var gn = reader.f32()
        var en = reader.boolean()
        var rad = Float32(0.0)
        var wt = Float32(1.0)
        if version >= 2:
            rad = reader.f32()
            wt = reader.f32()
        if reader.failed:
            raise Error("BiomeAudioComponent: truncated blob")
        return Self(BiomeWeatherState(ws, wd, gu, rn, fo, we, sm, td), gn, en, rad, wt)

    def write_json(self) -> String:
        return (
            "{\"wind_speed_mps\": " + _f32_s(self.weather.wind_speed_mps)
            + ", \"wind_dir\": " + _vec3_json(self.weather.wind_dir)
            + ", \"gustiness\": " + _f32_s(self.weather.gustiness)
            + ", \"rain_intensity\": " + _f32_s(self.weather.rain_intensity)
            + ", \"foliage_density\": " + _f32_s(self.weather.foliage_density)
            + ", \"wetness\": " + _f32_s(self.weather.wetness)
            + ", \"surface_material_id\": " + String(self.weather.surface_material_id)
            + ", \"time_of_day_01\": " + _f32_s(self.weather.time_of_day_01)
            + ", \"gain\": " + _f32_s(self.gain)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + ", \"radius_m\": " + _f32_s(self.radius_m)
            + ", \"weight\": " + _f32_s(self.weight)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var w = BiomeWeatherState(
            wind_speed_mps=Float32(doc.number(doc.object_get(node, "wind_speed_mps"), 4.5)),
            wind_dir=_read_vec3_json(doc, doc.object_get(node, "wind_dir"), Vec3(1.0, 0.0, 0.0)),
            gustiness=Float32(doc.number(doc.object_get(node, "gustiness"), 0.35)),
            rain_intensity=Float32(doc.number(doc.object_get(node, "rain_intensity"), 0.0)),
            foliage_density=Float32(doc.number(doc.object_get(node, "foliage_density"), 0.65)),
            wetness=Float32(doc.number(doc.object_get(node, "wetness"), 0.15)),
            surface_material_id=doc.integer(doc.object_get(node, "surface_material_id"), FOLEY_MAT_STONE),
            time_of_day_01=Float32(doc.number(doc.object_get(node, "time_of_day_01"), 0.5)),
        )
        return Self(
            weather=w,
            gain=Float32(doc.number(doc.object_get(node, "gain"), 1.0)),
            enabled=doc.boolean(doc.object_get(node, "enabled"), True),
            radius_m=Float32(doc.number(doc.object_get(node, "radius_m"), 0.0)),
            weight=Float32(doc.number(doc.object_get(node, "weight"), 1.0)),
        )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def register_audio_components(mut world: World):
    """Idempotently registers all audio ECS components (`ALIS`, `AEMT`, `AFOL`, `APRT`, `ABIO`)."""
    _register_audio_bin_hooks[AudioListenerComponent](world)
    _register_non_trivial_audio[AudioEmitterComponent](world)
    _register_audio_bin_hooks[FoleyMaterialComponent](world)
    _register_audio_bin_hooks[AcousticPortalComponent](world)
    _register_audio_bin_hooks[BiomeAudioComponent](world)


def register_audio_codecs(mut reg: ComponentRegistry):
    """Registers audio `SerializableComponent` codecs on `ComponentRegistry`."""
    reg.register[AudioListenerComponent]()
    reg.register[AudioEmitterComponent]()
    reg.register[FoleyMaterialComponent]()
    reg.register[AcousticPortalComponent]()
    reg.register[BiomeAudioComponent]()


# ---------------------------------------------------------------------------
# Physics occlusion provider
# ---------------------------------------------------------------------------

def evaluate_physics_occlusion(
    physics: PhysicsWorld,
    materials: AcousticMaterialTable,
    listener_pos: Vec3,
    emitter_pos: Vec3,
    emitter_body_id: Int = -1,
    listener_body_id: Int = -1,
    max_walls: Int = 4,
) -> AcousticOcclusionResult:
    """Read-only `PhysicsWorld.raycast_all` listener -> emitter. Every distinct blocking body
    (ignoring the emitter's and listener's own bodies) adds its material's transmission loss;
    gain = `10^(-loss/20)` (>= 0.01), low-pass cutoff = `20 kHz * exp(-0.165 * loss)` (>= 220 Hz)."""
    var res = AcousticOcclusionResult()
    var rel = emitter_pos - listener_pos
    var dist = rel.length()
    if not isfinite(dist) or dist < Float32(0.05):
        return res^
    var hits = physics.raycast_all(listener_pos, rel, dist)
    var total_db = Float32(0.0)
    var total_lo_db = Float32(0.0)
    var total_mid_db = Float32(0.0)
    var total_hi_db = Float32(0.0)
    var walls = 0
    var seen = List[Int]()
    for i in range(len(hits)):
        if walls >= max_walls:
            break
        var hb = hits[i].body_id
        if hb < 0 or hb == emitter_body_id or hb == listener_body_id:
            continue
        if hits[i].distance >= dist - Float32(0.01):
            continue
        var dup = False
        for k in range(len(seen)):
            if seen[k] == hb:
                dup = True
                break
        if dup:
            continue
        seen.append(hb)
        walls += 1
        var mat_id = hits[i].material_id
        var mat = materials.get(UInt16(mat_id) if mat_id >= 0 and mat_id < 65536 else UInt16(0))
        total_db += mat.transmission_loss_db
        total_lo_db += mat.transmission_loss_low_db
        total_mid_db += mat.transmission_loss_mid_db
        total_hi_db += mat.transmission_loss_high_db
    res.direct_blocked = walls > 0
    res.wall_hits = walls
    if walls == 0:
        return res^
    total_db = min(total_db, Float32(80.0))
    total_lo_db = min(total_lo_db, Float32(80.0))
    total_mid_db = min(total_mid_db, Float32(80.0))
    total_hi_db = min(total_hi_db, Float32(80.0))
    res.transmission_loss_db = total_db
    res.tl_low_db = total_lo_db
    res.tl_mid_db = total_mid_db
    res.tl_high_db = total_hi_db
    res.room_occlusion_factor = 1.0
    res.fan_open_rays = 0
    res.portal_openness = 0.0
    res.occlusion_gain = max(Float32(0.01), exp(-total_db * Float32(0.11512925465)))
    res.gain_low = max(Float32(0.01), exp(-total_lo_db * Float32(0.11512925465)))
    res.gain_mid = max(Float32(0.01), exp(-total_mid_db * Float32(0.11512925465)))
    res.gain_high = max(Float32(0.005), exp(-total_hi_db * Float32(0.11512925465)))
    res.occlusion_cutoff_hz = max(Float32(220.0), CLEAR_CUTOFF_HZ * exp(-total_hi_db * Float32(0.125)))
    return res^


def probe_physics_room_sabine_rt60(
    physics: PhysicsWorld,
    materials: AcousticMaterialTable,
    listener_pos: Vec3,
    ignore_body: Int = -1,
    max_dist: Float32 = 50.0,
) -> RoomProbeResult:
    """Casts 6 cardinal rays `(±X, ±Y, ±Z)` through `PhysicsWorld` from `listener_pos` to
    estimate enclosure volume `V`, material-weighted absorption `A`, and Sabine `RT60`."""
    var out = RoomProbeResult()
    if not (isfinite(listener_pos.x) and isfinite(listener_pos.y) and isfinite(listener_pos.z)):
        return out^
    var safe_max = max(Float32(0.35), min(Float32(1.0e6), max_dist)) if isfinite(max_dist) else Float32(50.0)
    var dirs = List[Vec3](capacity=6)
    dirs.append(Vec3(1.0, 0.0, 0.0))
    dirs.append(Vec3(-1.0, 0.0, 0.0))
    dirs.append(Vec3(0.0, 1.0, 0.0))
    dirs.append(Vec3(0.0, -1.0, 0.0))
    dirs.append(Vec3(0.0, 0.0, 1.0))
    dirs.append(Vec3(0.0, 0.0, -1.0))

    var dists = List[Float32](length=6, fill=safe_max)
    var alphas = List[Float32](length=6, fill=Float32(1.0))
    var hits = 0
    var dist_sum = Float64(0.0)

    for i in range(6):
        var ray_hits = physics.raycast_all(listener_pos, dirs[i], safe_max)
        var best_t = safe_max + Float32(1.0)
        var best_mat = UInt16(0)
        var found = False
        for hi in range(len(ray_hits)):
            ref rh = ray_hits[hi]
            if rh.body_id == ignore_body:
                continue
            if isfinite(rh.distance) and rh.distance > Float32(0.05) and rh.distance < best_t:
                best_t = rh.distance
                best_mat = UInt16(rh.material_id) if (rh.material_id >= 0 and rh.material_id < 65536) else UInt16(0)
                found = True
        if found:
            hits += 1
            var d = max(Float32(0.35), min(safe_max, best_t))
            dists[i] = d
            dist_sum += Float64(d)
            var mat = materials.get(best_mat)
            var ab = mat.absorption_mid if isfinite(mat.absorption_mid) else Float32(0.5)
            alphas[i] = max(Float32(0.02), min(Float32(0.99), ab))
        else:
            dist_sum += Float64(safe_max)

    out.hit_count = hits
    out.enclosure_factor = Float32(hits) / Float32(6.0)
    out.mean_distance_m = Float32(dist_sum / 6.0)
    if hits == 0:
        return out^

    var wx64 = max(1.0, Float64(dists[0]) + Float64(dists[1]))
    var wy64 = max(1.0, Float64(dists[2]) + Float64(dists[3]))
    var wz64 = max(1.0, Float64(dists[4]) + Float64(dists[5]))
    var vol64 = wx64 * wy64 * wz64
    out.estimated_volume_m3 = Float32(min(3.4e38, vol64)) if isfinite(vol64) else Float32(3.4e38)

    var area_yz64 = wy64 * wz64
    var area_xz64 = wx64 * wz64
    var area_xy64 = wx64 * wy64
    var total_abs64 = (
        area_yz64 * (Float64(alphas[0]) + Float64(alphas[1]))
        + area_xz64 * (Float64(alphas[2]) + Float64(alphas[3]))
        + area_xy64 * (Float64(alphas[4]) + Float64(alphas[5]))
    )
    var rt60_64 = 0.161 * vol64 / max(0.1, total_abs64)
    out.sabine_rt60_sec = Float32(max(0.08, min(6.5, rt60_64))) if isfinite(rt60_64) else Float32(6.5)
    var tau_mean = Float32(0.0432)
    var fb = exp(Float32(-6.907755) * tau_mean / out.sabine_rt60_sec)
    out.fdn_feedback = max(Float32(0.25), min(Float32(0.93), fb))
    out.wet_send = Float32(0.05) + out.enclosure_factor * Float32(0.28)
    return out^


def _resolve_foley_profile(
    world: World,
    phys_sync_opt: Optional[Pointer[PhysicsSyncStateResource, ImmutAnyOrigin]],
    physics_opt: Optional[Pointer[PhysicsWorld, ImmutAnyOrigin]],
    body_id: Int,
) -> Tuple[Int, Float32, Float32, Bool]:
    """Resolves `(material_id, mass_kg, scrape_gain, enabled)` for `body_id`."""
    var mat_id = FOLEY_MAT_STONE
    var mass = Float32(1.0)
    var scrape_gain = Float32(1.0)
    var enabled = True
    if physics_opt and body_id >= 0:
        ref phys = physics_opt.value()[unsafe_offset=0]
        var slot = phys.find_slot_by_id(body_id)
        if slot >= 0 and slot < len(phys.bodies):
            if phys.bodies[slot].mass > Float32(0.0):
                mass = phys.bodies[slot].mass
    if phys_sync_opt and body_id >= 0:
        ref psync = phys_sync_opt.value()[unsafe_offset=0]
        var ent_opt = psync.body_to_entity.get(body_id)
        if ent_opt:
            var e = Entity.from_bits(ent_opt.value())
            if world.is_alive(e):
                var fm_opt = world.get_ptr[FoleyMaterialComponent](e)
                if fm_opt:
                    ref fm = fm_opt.value()[unsafe_offset=0]
                    mat_id = fm.foley_asset_id if fm.foley_asset_id >= 0 else fm.material_id
                    if fm.mass_override_kg > Float32(0.0):
                        mass = fm.mass_override_kg
                    scrape_gain = fm.scrape_gain
                    enabled = fm.enabled
    return (mat_id, mass, scrape_gain, enabled)


@always_inline
def _foley_pair_key(a: Int, b: Int) -> UInt64:
    var lo = min(a, b)
    var hi = max(a, b)
    return (UInt64(lo & 0xFFFFFFFF) << UInt64(32)) | UInt64(hi & 0xFFFFFFFF)


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------

def _sys_audio_startup(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var srv_opt = resources.get_ptr_mut[AudioServer]()
    var sync_opt = resources.get_ptr_mut[AudioSyncStateResource]()
    if not srv_opt or not sync_opt:
        return
    ref server = srv_opt.value()[unsafe_offset=0]
    ref sync = sync_opt.value()[unsafe_offset=0]
    if server.rt_running:
        sync.rt_started = True
        return
    if sync.headless:
        sync.rt_started = server.start_headless_rt_thread()
    else:
        if not server.start_realtime_thread():
            sync.rt_started = server.start_headless_rt_thread()
        else:
            sync.rt_started = True


def _sys_audio_sync(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var srv_opt = resources.get_ptr_mut[AudioServer]()
    var sync_opt = resources.get_ptr_mut[AudioSyncStateResource]()
    if not srv_opt or not sync_opt:
        return
    ref server = srv_opt.value()[unsafe_offset=0]
    ref sync = sync_opt.value()[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt and ft_opt.value()[unsafe_offset=0].delta_seconds > Float32(1.0e-5):
        dt = ft_opt.value()[unsafe_offset=0].delta_seconds
    var inv_dt = Float32(1.0) / dt

    # 0. Stop active emitters whose entity was despawned or AudioEmitterComponent removed
    var keep_emitters = List[_TrackedAudioEmitter]()
    for i in range(len(sync.active_emitters)):
        var rec = sync.active_emitters[i]
        var e = Entity.from_bits(rec.entity_bits)
        var em_opt = world.get_ptr[AudioEmitterComponent](e)
        var alive_em = world.is_alive(e) and Bool(em_opt)
        if not alive_em:
            if rec.handle.is_valid():
                _ = server.stop_sound(rec.handle)
        else:
            ref em = em_opt.value()[unsafe_offset=0]
            if (not em.handle.is_valid()) or (not em.handle.equals(rec.handle)):
                if rec.handle.is_valid():
                    _ = server.stop_sound(rec.handle)
                if em.handle.is_valid():
                    keep_emitters.append(_TrackedAudioEmitter(rec.entity_bits, em.handle, em.asset_id))
            else:
                keep_emitters.append(rec)
    sync.active_emitters = keep_emitters^
    sync.emitter_to_slot.clear()
    for i in range(len(sync.active_emitters)):
        sync.emitter_to_slot[sync.active_emitters[i].entity_bits] = i

    # 1. Select single highest-priority active AudioListenerComponent (`-Z` forward, `+X` right, `+Y` up)
    var listener_pos = Vec3()
    var has_listener = False
    var best_prio = -2147483648
    var best_listener = Entity()

    def _pick_listener(
        e: Entity,
        lc_ptr: Pointer[AudioListenerComponent, MutAnyOrigin],
        _gt_ptr: Pointer[GlobalTransform, MutAnyOrigin],
    ) capturing:
        ref lc = lc_ptr[unsafe_offset=0]
        if not lc.active:
            return
        if (not has_listener) or lc.priority > best_prio:
            best_prio = lc.priority
            has_listener = True
            best_listener = e

    _ = world.for_each2[AudioListenerComponent, GlobalTransform, _pick_listener](read_only=True)

    def _clear_inactive_listeners(
        e: Entity, lc_ptr: Pointer[AudioListenerComponent, MutAnyOrigin]
    ) capturing:
        if (not has_listener) or e != best_listener:
            lc_ptr[unsafe_offset=0].has_prev_pos = False

    _ = world.for_each1[AudioListenerComponent, _clear_inactive_listeners]()

    if has_listener:
        var lc_mut = world.get_ptr_mut[AudioListenerComponent](best_listener)
        var gt_opt = world.get_ptr[GlobalTransform](best_listener)
        if lc_mut and gt_opt:
            ref best_lis = lc_mut.value()[unsafe_offset=0]
            ref gt = gt_opt.value()[unsafe_offset=0]
            listener_pos = gt.translation
            var listener_bits = best_listener.to_bits()
            var vel = Vec3()
            var rb_opt = world.get_ptr[RigidBodyComponent](best_listener)
            if rb_opt:
                vel = rb_opt.value()[unsafe_offset=0].linear_vel
            elif (
                sync.has_prev_listener
                and listener_bits == sync.prev_listener_bits
                and best_lis.has_prev_pos
            ):
                vel = (listener_pos - sync.prev_listener_pos) * inv_dt
            best_lis.has_prev_pos = True
            sync.prev_listener_pos = listener_pos
            sync.prev_listener_bits = listener_bits
            sync.has_prev_listener = True
            var fwd = gt.rotation.rotate(Vec3(0.0, 0.0, -1.0)).normalized()
            var right = gt.rotation.rotate(Vec3(1.0, 0.0, 0.0)).normalized()
            var up = gt.rotation.rotate(Vec3(0.0, 1.0, 0.0)).normalized()
            server.set_listener(listener_pos, vel, fwd, right, up)
    else:
        sync.has_prev_listener = False
        sync.prev_listener_bits = 0

    # 2. Live Sabine RT60 room probe (`ACMD_SET_ROOM_PROBE` every 8 frames or >0.35m movement)
    var phys_opt = resources.get_ptr[PhysicsWorld]()
    var listener_body = -1
    if has_listener:
        var lrb = world.get_ptr[RigidBodyComponent](best_listener)
        if lrb:
            listener_body = lrb.value()[unsafe_offset=0].body_id
        var lis_wants_probe = sync.room_probe_enabled
        var lc_probe_opt = world.get_ptr[AudioListenerComponent](best_listener)
        if lc_probe_opt and lc_probe_opt.value()[unsafe_offset=0].enable_room_probe:
            lis_wants_probe = True
        if lis_wants_probe and (len(sync.occlusion_bvh) > 0 or Bool(phys_opt)):
            var moved_enough = (not sync.has_room_probe_pos) or (
                (listener_pos - sync.last_room_probe_pos).length() > Float32(0.35)
            )
            var due_frame = (sync.room_probe_frame % max(1, sync.room_probe_every_n)) == 0
            sync.room_probe_frame += 1
            if moved_enough or due_frame:
                var has_mb = len(sync.occlusion_bvh) > 0
                # Listener-only diffuse room tail (`has_source=False`) so shared FOA room acoustics
                # never bias early reflections toward one arbitrary emitter.
                var mb_ac = (
                    trace_multiband_room_acoustics(
                        sync.occlusion_bvh[0],
                        sync.material_table,
                        listener_pos,
                        source_pos=listener_pos,
                        has_source=False,
                    )
                    if has_mb
                    else MultiBandRoomAcoustics()
                )
                var probe = (
                    mb_ac.to_room_probe_result()
                    if has_mb
                    else probe_physics_room_sabine_rt60(
                        phys_opt.value()[unsafe_offset=0],
                        sync.material_table,
                        listener_pos,
                        listener_body,
                    )
                )
                sync.last_room_probe = probe
                sync.last_room_probe_pos = listener_pos
                sync.has_room_probe_pos = True
                sync.room_probe_count += 1
                var use_convolver = sync.convolver_auto_ir and probe.hit_count > 0
                if use_convolver:
                    var fdn_probe = probe
                    if sync.dynamic_reverb_zone == 3:
                        # NUPOLA convolver renders zone-3 wet tail; mute zone-3 FDN wet send
                        # to avoid double-reverberating while keeping RT60 telemetry updated.
                        fdn_probe.wet_send = Float32(0.0)
                    _ = server.apply_room_probe_result(fdn_probe, zone=sync.dynamic_reverb_zone)
                    var wet_ir = max(Float32(0.08), min(Float32(0.35), probe.wet_send * Float32(0.85)))
                    if (
                        sync.last_convolver_rt60 < Float32(0.0)
                        or abs(probe.sabine_rt60_sec - sync.last_convolver_rt60) > Float32(0.18)
                    ):
                        if has_mb:
                            _ = server.install_foa_room_acoustics(mb_ac, wet_ir, 9001 + sync.room_probe_count)
                        else:
                            _ = server.install_procedural_room_ir(
                                probe.sabine_rt60_sec, Float32(10.0), wet_ir, 9001 + sync.room_probe_count
                            )
                        sync.last_convolver_rt60 = probe.sabine_rt60_sec
                    else:
                        _ = server.set_convolver_enabled(True, wet_ir, 3)
                else:
                    _ = server.apply_room_probe_result(probe, zone=sync.dynamic_reverb_zone)
                    if sync.last_convolver_rt60 >= Float32(0.0):
                        _ = server.set_convolver_enabled(False)
                        sync.last_convolver_rt60 = Float32(-1.0)

    # 2b. Gather live dynamic AcousticPortalComponent entities for UTD portal diffraction
    var active_portals = List[AcousticPortal]()

    def _gather_portal(
        _pe: Entity,
        pc_ptr: Pointer[AcousticPortalComponent, MutAnyOrigin],
        pgt_ptr: Pointer[GlobalTransform, MutAnyOrigin],
    ) capturing:
        ref pc = pc_ptr[unsafe_offset=0]
        if not pc.enabled:
            return
        ref pgt = pgt_ptr[unsafe_offset=0]
        var p_normal = pgt.rotation.rotate(Vec3(0.0, 0.0, 1.0))
        active_portals.append(
            AcousticPortal(pgt.translation, p_normal, pc.half_width, pc.half_height, pc.openness)
        )

    _ = world.for_each2[AcousticPortalComponent, GlobalTransform, _gather_portal](read_only=True)

    # 3. Sync AudioEmitterComponents (optionally refreshing BVH/physics/portal occlusion every N frames)
    var has_bvh_occ = has_listener and len(sync.occlusion_bvh) > 0
    var has_phys_occ = sync.physics_occlusion and has_listener and (not has_bvh_occ) and Bool(phys_opt)
    var do_occ_frame = False
    if has_bvh_occ or has_phys_occ:
        if sync.occlusion_frame % max(1, sync.occlusion_every_n) == 0:
            do_occ_frame = True
        sync.occlusion_frame += 1
    var do_bvh_occ = has_bvh_occ and do_occ_frame
    var do_phys_occ = has_phys_occ and do_occ_frame

    def _sync_emitter(
        e: Entity,
        em_ptr: Pointer[AudioEmitterComponent, MutAnyOrigin],
        gt_ptr: Pointer[GlobalTransform, MutAnyOrigin],
    ) capturing:
        ref em = em_ptr[unsafe_offset=0]
        var pos = gt_ptr[unsafe_offset=0].translation
        var vel = Vec3()
        var emitter_body = -1
        var rb_opt = world_ptr[unsafe_offset=0].get_ptr[RigidBodyComponent](e)
        if rb_opt:
            vel = rb_opt.value()[unsafe_offset=0].linear_vel
            emitter_body = rb_opt.value()[unsafe_offset=0].body_id
        elif em.has_prev_pos:
            vel = (pos - em.prev_pos) * inv_dt
        em.prev_pos = pos
        em.has_prev_pos = True

        if em.asset_id < 0 and (em.asset_path.byte_length() > 0 or not em.audio_ref.is_empty()):
            var resolved_aid = -1
            var cache_key = (
                em.asset_path
                if em.asset_path.byte_length() > 0
                else em.audio_ref.rel_path
            )
            if em.streaming:
                var asset_srv_opt = res_ptr[unsafe_offset=0].get_ptr[AssetServer]()
                if asset_srv_opt:
                    var info = asset_srv_opt.value()[].resolve_audio_stream(em.audio_ref)
                    if info.valid:
                        # resolve_audio_stream hands us a duplicate. The server retains
                        # its own descriptor per pack, even on a stream-cache hit.
                        var archive_fd = info.archive_fd
                        resolved_aid = server.register_stream_source(info^)
                        if archive_fd >= 0:
                            close_fd(archive_fd)
                if resolved_aid < 0 and em.asset_path.byte_length() > 0:
                    resolved_aid = server.register_stream_asset(em.asset_path)
            elif cache_key.byte_length() > 0:
                var cached = server.path_cache.get(cache_key)
                if cached:
                    resolved_aid = cached.value()
            if resolved_aid < 0 and not em.streaming:
                var asset_srv_opt = res_ptr[unsafe_offset=0].get_ptr_mut[AssetServer]()
                if asset_srv_opt:
                    ref asset_srv = asset_srv_opt.value()[unsafe_offset=0]
                    var auh = (
                        asset_srv.resolve_audio(em.audio_ref)
                        if not em.audio_ref.is_empty()
                        else asset_srv.load_audio(em.asset_path)
                    )
                    if asset_srv.audios.is_loaded(auh):
                        var dptr = asset_srv.audios.get_ptr(auh)
                        if dptr:
                            resolved_aid = server.register_pcm16_asset(
                                dptr.value()[].samples,
                                dptr.value()[].channels,
                                dptr.value()[].sample_rate,
                            )
                            if resolved_aid >= 0 and cache_key.byte_length() > 0:
                                server.path_cache[cache_key] = resolved_aid
                    if resolved_aid < 0 and cache_key.byte_length() > 0:
                        var rh = asset_srv.load_raw(cache_key)
                        if asset_srv.raws.is_loaded(rh):
                            var rptr = asset_srv.raws.get_ptr(rh)
                            if rptr and len(rptr.value()[].bytes) > 0:
                                resolved_aid = server.load_audio_bytes_cached(
                                    rptr.value()[].bytes.copy(), cache_key
                                )
            if resolved_aid < 0 and not em.streaming and em.asset_path.byte_length() > 0:
                resolved_aid = server.load_audio_cached(em.asset_path)
            if resolved_aid >= 0:
                em.asset_id = resolved_aid
                if em.asset_path.byte_length() == 0 and em.audio_ref.rel_path.byte_length() > 0:
                    em.asset_path = em.audio_ref.rel_path

        if em.playing and em.handle.is_valid():
            var tracked_slot = sync.emitter_to_slot.get(e.to_bits())
            if tracked_slot:
                var tracked_aid = sync.active_emitters[tracked_slot.value()].asset_id
                if tracked_aid >= 0 and em.asset_id >= 0 and tracked_aid != em.asset_id:
                    _ = server.stop_sound(em.handle)
                    em.handle = SoundHandle()
                    em.auto_play_pending = True

        if (em.auto_play_pending or (em.playing and not em.handle.is_valid())) and em.asset_id >= 0:
            if em.handle.is_valid():
                _ = server.stop_sound(em.handle)
            if em.spatial:
                em.handle = server.play_3d(
                    em.asset_id,
                    pos,
                    vel,
                    em.volume,
                    em.pitch,
                    em.bus_id,
                    em.looping,
                    em.priority,
                    em.ref_dist,
                    em.max_dist,
                )
            else:
                em.handle = server.play_2d(
                    em.asset_id,
                    em.volume,
                    em.pitch,
                    Float32(0.0),
                    em.bus_id,
                    em.looping,
                    False,
                )
            em.playing = True
            em.auto_play_pending = False

        if em.handle.is_valid():
            if em.playing:
                sync.record_emitter(e, em.handle, em.asset_id)
                if em.spatial:
                    _ = server.update_emitter(em.handle, pos, vel, em.volume, em.pitch)
                    if em.enable_occlusion:
                        var vpos = pos
                        var use_vpos = False
                        var occ_updated = False
                        if do_bvh_occ:
                            sync.occlusion_queries += 1
                            occ_updated = True
                            if len(active_portals) > 0:
                                var pd = evaluate_portal_diffraction(
                                    sync.occlusion_bvh[0],
                                    sync.material_table,
                                    active_portals,
                                    listener_pos,
                                    pos,
                                )
                                em.occlusion_gain = pd.diffraction_gain
                                em.cutoff_hz = pd.diffraction_cutoff_hz
                                em.obstruction = Float32(1.0) if pd.direct_blocked else Float32(0.0)
                                em.occ_gain_low = pd.gain_low
                                em.occ_gain_mid = pd.gain_mid
                                em.occ_gain_high = pd.gain_high
                                if pd.portal_index >= 0:
                                    vpos = pd.virtual_source_pos
                                    use_vpos = True
                                    sync.portal_diffractions_applied += 1
                            else:
                                var res = evaluate_emitter_acoustics(
                                    sync.occlusion_bvh[0],
                                    sync.material_table,
                                    listener_pos,
                                    pos,
                                )
                                em.occlusion_gain = res.occlusion_gain
                                em.cutoff_hz = res.occlusion_cutoff_hz
                                em.obstruction = res.obstruction_factor
                                em.occ_gain_low = res.gain_low
                                em.occ_gain_mid = res.gain_mid
                                em.occ_gain_high = res.gain_high
                                if (res.virtual_source_pos - pos).length() > Float32(0.05):
                                    vpos = res.virtual_source_pos
                                    use_vpos = True
                            var er_taps = trace_emitter_early_reflections(
                                sync.occlusion_bvh[0],
                                sync.material_table,
                                listener_pos,
                                pos,
                                num_rays=8,
                                max_ray_dist=Float32(32.0),
                                max_taps=4,
                            )
                            _ = server.set_emitter_early_reflections(em.handle, er_taps)
                        elif do_phys_occ and phys_opt:
                            var pres = evaluate_physics_occlusion(
                                phys_opt.value()[unsafe_offset=0],
                                sync.material_table,
                                listener_pos,
                                pos,
                                emitter_body,
                                listener_body,
                            )
                            sync.occlusion_queries += 1
                            occ_updated = True
                            em.occlusion_gain = pres.occlusion_gain
                            em.cutoff_hz = pres.occlusion_cutoff_hz
                            em.obstruction = pres.obstruction_factor
                            em.occ_gain_low = pres.gain_low
                            em.occ_gain_mid = pres.gain_mid
                            em.occ_gain_high = pres.gain_high
                            if pres.direct_blocked and len(active_portals) > 0:
                                var empty_bvh = Bvh8MeshCollider()
                                var best_db = pres.transmission_loss_db
                                for pi in range(len(active_portals)):
                                    var ap = active_portals[pi]
                                    if ap.openness <= Float32(0.01):
                                        continue
                                    var wp = ap.shortest_path_point(listener_pos, pos)
                                    var occ1 = evaluate_physics_occlusion(
                                        phys_opt.value()[unsafe_offset=0],
                                        sync.material_table,
                                        listener_pos,
                                        wp,
                                        -1,
                                        listener_body,
                                    )
                                    var occ2 = evaluate_physics_occlusion(
                                        phys_opt.value()[unsafe_offset=0],
                                        sync.material_table,
                                        wp,
                                        pos,
                                        emitter_body,
                                        -1,
                                    )
                                    if not occ1.direct_blocked and not occ2.direct_blocked:
                                        var s1 = wp - listener_pos
                                        var s2 = pos - wp
                                        var d1 = s1.length()
                                        var d2 = s2.length()
                                        var dd = max(Float32(0.25), (pos - listener_pos).length())
                                        if d1 > Float32(0.05) and d2 > Float32(0.05):
                                            var excess = max(Float32(0.0), (d1 + d2 - dd) / dd)
                                            var cdb = (Float32(1.0) - ap.openness) * Float32(18.0) + min(Float32(14.0), excess * Float32(8.0))
                                            if cdb < best_db:
                                                best_db = cdb
                                                vpos = wp
                                                use_vpos = True
                                                em.occlusion_gain = max(Float32(0.01), exp(-cdb * Float32(0.11512925465)))
                                                em.occ_gain_low = max(Float32(0.01), exp(-cdb * Float32(0.55) * Float32(0.11512925465)))
                                                em.occ_gain_mid = em.occlusion_gain
                                                em.occ_gain_high = max(Float32(0.005), exp(-cdb * Float32(1.45) * Float32(0.11512925465)))
                                                em.cutoff_hz = max(Float32(380.0), CLEAR_CUTOFF_HZ * exp(-(Float32(1.0) - ap.openness) * Float32(1.8)))
                                                sync.portal_diffractions_applied += 1
                                _ = empty_bvh
                        if occ_updated or not (has_bvh_occ or has_phys_occ):
                            _ = server.set_emitter_occlusion(
                                em.handle,
                                em.occlusion_gain,
                                em.cutoff_hz,
                                em.obstruction,
                                vpos,
                                use_vpos,
                                em.occ_gain_low,
                                em.occ_gain_mid,
                                em.occ_gain_high,
                            )
            else:
                _ = server.stop_sound(em.handle)
                em.handle = SoundHandle()

    _ = world.for_each2[AudioEmitterComponent, GlobalTransform, _sync_emitter]()

    # 4. Live Physics -> SIMD8 Modal Foley bridge (`PhysicsEventsResource` & `CachedContact` streams)
    if sync.physics_foley_enabled:
        # Decay active per-pair impact cooldowns
        var expired_keys = List[UInt64]()
        for kv in sync.foley_pair_cooldowns.items():
            var rem = kv.value - dt
            if rem <= Float32(0.0):
                expired_keys.append(kv.key)
            else:
                sync.foley_pair_cooldowns[kv.key] = rem
        for ki in range(len(expired_keys)):
            _ = sync.foley_pair_cooldowns.pop(expired_keys[ki], Float32(0.0))

        var has_bvh_for_foley = has_listener and len(sync.occlusion_bvh) > 0
        var phys_sync_opt = resources.get_ptr[PhysicsSyncStateResource]()
        var pev_opt = resources.get_ptr[PhysicsEventsResource]()
        if pev_opt:
            var new_events = pev_opt.value()[unsafe_offset=0].events.read_since(sync.foley_event_cursor)
            for ei in range(len(new_events)):
                ref ev = new_events[ei]
                var f_occ_g = Float32(1.0)
                var f_occ_cut = CLEAR_CUTOFF_HZ
                if has_bvh_for_foley:
                    var f_occ = evaluate_emitter_acoustics(
                        sync.occlusion_bvh[0], sync.material_table, listener_pos, ev.point
                    )
                    f_occ_g = f_occ.occlusion_gain
                    f_occ_cut = f_occ.occlusion_cutoff_hz
                if ev.kind == EVENT_WATER_ENTER:
                    var prof = _resolve_foley_profile(world, phys_sync_opt, phys_opt, ev.a)
                    if prof[3]:
                        var pkey = _foley_pair_key(ev.a, ev.b)
                        if server.trigger_foley_splash(
                            max(Float32(0.25), ev.impulse),
                            max(Float32(0.5), ev.speed),
                            prof[1],
                            ev.point,
                            has_listener,
                            Float32(0.0),
                            pkey,
                            f_occ_g,
                            f_occ_cut,
                        ):
                            sync.foley_splashes_triggered += 1
                elif ev.kind == EVENT_HIT or ev.kind == EVENT_JOINT_BREAK:
                    var pkey = _foley_pair_key(ev.a, ev.b)
                    if ev.kind == EVENT_HIT and pkey in sync.foley_pair_cooldowns:
                        continue
                    var prof_a = _resolve_foley_profile(world, phys_sync_opt, phys_opt, ev.a)
                    var prof_b = _resolve_foley_profile(world, phys_sync_opt, phys_opt, ev.b)
                    if not prof_a[3] and not prof_b[3]:
                        continue
                    var imp = max(Float32(2.5), ev.impulse) if ev.kind == EVENT_JOINT_BREAK else ev.impulse
                    if imp < Float32(0.18) and ev.speed < Float32(0.35):
                        continue
                    var spd = max(Float32(4.0), ev.speed) if ev.kind == EVENT_JOINT_BREAK else ev.speed
                    var mass = prof_a[1] * (Float32(0.6) if ev.kind == EVENT_JOINT_BREAK else Float32(1.0))
                    if server.trigger_foley_impact(
                        prof_a[0],
                        imp,
                        spd,
                        mass,
                        ev.point,
                        has_listener,
                        Float32(0.0),
                        prof_b[0],
                        pkey,
                        f_occ_g,
                        f_occ_cut,
                    ):
                        sync.foley_impacts_triggered += 1
                        sync.foley_pair_cooldowns[pkey] = sync.foley_cooldown_sec

        if phys_opt:
            ref phys = phys_opt.value()[unsafe_offset=0]
            var n_contacts = min(len(phys.cache.entries), 64)
            for ci in range(n_contacts):
                ref cc = phys.cache.entries[ci]
                if cc.impulse <= Float32(0.02):
                    continue
                var slot_a = phys.find_slot_by_id(cc.a)
                var slot_b = phys.find_slot_by_id(cc.b)
                var va = phys.bodies[slot_a].linear_vel if (slot_a >= 0 and slot_a < len(phys.bodies)) else Vec3()
                var vb = phys.bodies[slot_b].linear_vel if (slot_b >= 0 and slot_b < len(phys.bodies)) else Vec3()
                var wa = phys.bodies[slot_a].angular_vel if (slot_a >= 0 and slot_a < len(phys.bodies)) else Vec3()
                var wb = phys.bodies[slot_b].angular_vel if (slot_b >= 0 and slot_b < len(phys.bodies)) else Vec3()
                var rel_v = va - vb
                var vn = cc.normal * rel_v.dot(cc.normal)
                var slide_spd = (rel_v - vn).length()
                var roll_ang = max(wa.length(), wb.length())
                var prof_a = _resolve_foley_profile(world, phys_sync_opt, phys_opt, cc.a)
                if not prof_a[3]:
                    continue
                var c_pos = cc.anchor
                if slot_b >= 0 and slot_b < len(phys.bodies):
                    c_pos = phys.bodies[slot_b].pos + phys.bodies[slot_b].rot.rotate(cc.anchor)
                elif slot_a >= 0 and slot_a < len(phys.bodies):
                    c_pos = phys.bodies[slot_a].pos
                var c_occ_g = Float32(1.0)
                var c_occ_cut = CLEAR_CUTOFF_HZ
                if has_bvh_for_foley and (slide_spd >= Float32(0.15) or roll_ang >= Float32(0.35)):
                    var c_occ = evaluate_emitter_acoustics(
                        sync.occlusion_bvh[0], sync.material_table, listener_pos, c_pos
                    )
                    c_occ_g = c_occ.occlusion_gain
                    c_occ_cut = c_occ.occlusion_cutoff_hz
                var ckey = (UInt64(cc.id & 0xFFFFFFFF) << UInt64(16)) ^ _foley_pair_key(cc.a, cc.b)
                if slide_spd >= Float32(0.15) and prof_a[2] > Float32(0.01):
                    if server.update_foley_continuous(
                        ckey,
                        prof_a[0],
                        cc.impulse * prof_a[2],
                        slide_spd,
                        False,
                        prof_a[1],
                        c_pos,
                        has_listener,
                        Float32(0.0),
                        c_occ_g,
                        c_occ_cut,
                    ):
                        sync.foley_continuous_updates += 1
                if roll_ang >= Float32(0.35) and prof_a[2] > Float32(0.01):
                    if server.update_foley_continuous(
                        ckey ^ UInt64(0x9011),
                        prof_a[0],
                        cc.impulse * prof_a[2],
                        roll_ang,
                        True,
                        prof_a[1],
                        c_pos,
                        has_listener,
                        Float32(0.0),
                        c_occ_g,
                        c_occ_cut,
                    ):
                        sync.foley_continuous_updates += 1

    # 5. Live Multi-Zone Zero-WAV FOA BiomeAudioComponent blending via `blend_biome_weather`
    var blended_weather = BiomeWeatherState()
    var total_w = Float32(0.0)
    var blended_gain_num = Float32(0.0)
    var biome_seen = 0

    def _blend_biome(be: Entity, bc_ptr: Pointer[BiomeAudioComponent, MutAnyOrigin]) capturing:
        biome_seen += 1
        ref bc = bc_ptr[unsafe_offset=0]
        if not bc.enabled:
            return
        var zone_w = max(Float32(0.0), bc.weight)
        if bc.radius_m > Float32(0.0) and has_listener:
            var bgt_opt = world_ptr[unsafe_offset=0].get_ptr[GlobalTransform](be)
            if bgt_opt:
                var z_pos = bgt_opt.value()[unsafe_offset=0].translation
                var d = (z_pos - listener_pos).length()
                if d >= bc.radius_m:
                    return
                var falloff = Float32(1.0) - (d / bc.radius_m)
                zone_w *= falloff * falloff
        if zone_w <= Float32(1.0e-5):
            return
        if total_w <= Float32(1.0e-5):
            blended_weather = bc.weather
        else:
            var t_blend = zone_w / (total_w + zone_w)
            blended_weather = blend_biome_weather(blended_weather, bc.weather, t_blend)
        total_w += zone_w
        blended_gain_num += bc.gain * zone_w

    _ = world.for_each1[BiomeAudioComponent, _blend_biome](read_only=True)
    if biome_seen > 0:
        if total_w > Float32(1.0e-5):
            var eff_gain = blended_gain_num / total_w
            _ = server.set_biome_weather(blended_weather, True, eff_gain)
            sync.biome_sync_count += 1
        else:
            _ = server.set_biome_weather(BiomeWeatherState(), False, Float32(0.0))

    # 6. Live VehicleComponent -> VehicleSoundscapeGenerator FOA telemetry sync
    var v_slot = 0
    var first_vehicle = Entity()
    var has_any_vehicle = False

    def _sync_vehicle(ve: Entity, vc_ptr: Pointer[VehicleComponent, MutAnyOrigin]) capturing:
        if not has_any_vehicle:
            first_vehicle = ve
            has_any_vehicle = True
        if v_slot >= MAX_VEHICLE_AUDIO_SLOTS:
            return
        var vpos = Vec3()
        var vgt_opt = world_ptr[unsafe_offset=0].get_ptr[GlobalTransform](ve)
        if vgt_opt:
            vpos = vgt_opt.value()[unsafe_offset=0].translation
        else:
            vpos = vc_ptr[unsafe_offset=0].chassis.pos
        var tel = extract_vehicle_audio_telemetry(vc_ptr[unsafe_offset=0].chassis)
        _ = server.update_vehicle_audio(v_slot, tel, vpos, True, Float32(1.0))
        v_slot += 1
        sync.vehicle_sync_count += 1

    _ = world.for_each1[VehicleComponent, _sync_vehicle](read_only=True)
    if has_any_vehicle:
        var first_vc = world.get_ptr[VehicleComponent](first_vehicle)
        if first_vc:
            var idle_tel = extract_vehicle_audio_telemetry(first_vc.value()[unsafe_offset=0].chassis)
            for rem_slot in range(v_slot, MAX_VEHICLE_AUDIO_SLOTS):
                _ = server.update_vehicle_audio(
                    rem_slot,
                    idle_tel,
                    Vec3(),
                    False,
                    Float32(0.0),
                )


    # 7. Tick ECS-wired `SoundBank` (RTPCs, active event instances, mixer snapshot blends)
    var design_opt = resources.get_ptr_mut[AudioDesignResource]()
    if design_opt:
        design_opt.value()[unsafe_offset=0].bank.update(server, dt)

    # 8. Poll canonical `flint.platform.speech.SpeechQueueResource` live: clear finished `AudioServer` clips & flush `FormantTTS` (`#035`)
    var speech_opt = resources.get_ptr_mut[SpeechQueueResource]()
    if speech_opt:
        ref sq = speech_opt.value()[unsafe_offset=0]
        if sq.queue.speaking and sq.queue.active_audio_handle.is_valid():
            if not server.is_playing(sq.queue.active_audio_handle):
                sq.queue.mark_finished()
                sq.queue.active_audio_handle = SoundHandle()
        if sq.queue.pending_count() > 0:
            _ = sq.queue.flush_to_audio_server(
                server,
                allow_atspi2=sq.allow_atspi2,
                volume=Float32(0.9),
                bus_id=BUS_VOICE,
            )


def resample_voice_pcm(src: List[Float32], src_rate: Int, dst_rate: Int) -> List[Float32]:
    """Anti-aliased box-decimation / linear resampler for `AudioServer` -> `VoiceMorphStream` PCM (`#051`)."""
    var n = len(src)
    if n == 0 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return src.copy()
    var out_n = max(1, (n * dst_rate) // src_rate)
    var out = List[Float32](capacity=out_n)
    var ratio = Float64(src_rate) / Float64(dst_rate)
    if src_rate > dst_rate:
        for i in range(out_n):
            var s0 = Float64(i) * ratio
            var s1 = Float64(i + 1) * ratio
            var i0 = max(0, min(n - 1, Int(s0)))
            var i1 = max(i0 + 1, min(n, Int(s1 + 0.999999)))
            var acc = Float32(0.0)
            var cnt = 0
            for j in range(i0, i1):
                var v = src[j]
                if isfinite(v):
                    acc += v
                cnt += 1
            out.append(acc / Float32(max(1, cnt)))
    else:
        for i in range(out_n):
            var pos = Float64(i) * ratio
            var i0 = max(0, min(n - 1, Int(pos)))
            var i1 = min(n - 1, i0 + 1)
            var frac = Float32(pos - Float64(i0))
            var a = src[i0] if isfinite(src[i0]) else Float32(0.0)
            var b = src[i1] if isfinite(src[i1]) else Float32(0.0)
            out.append(a + (b - a) * frac)
    return out^


def _sys_audio_voice_tap_pump(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Pumps per-voice PCM from `AudioServer`'s 8-slot lock-free SPSC ring pool into each
    `VoiceMorphStream` keyed by `VoiceMorphStream.voice_id` before `FacialPlugin` runs (`#051`).
    Resamples 48 kHz `AudioServer` PCM to 16 kHz for `VoiceMorphStream` (or syncs `vm.sample_rate`)."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var srv_opt = resources.get_ptr[AudioServer]()
    if not srv_opt:
        return
    ref server = srv_opt.value()[unsafe_offset=0]
    var srv_sr = max(8000, server.sample_rate)
    var pcm_buf = List[Float32](capacity=1024)

    def _pump_voice_morph(e: Entity, vm_ptr: Pointer[VoiceMorphStream, MutAnyOrigin]) capturing:
        ref vm = vm_ptr[unsafe_offset=0]
        var vid = vm.voice_id
        if vid < 0:
            var em_opt = world_ptr[unsafe_offset=0].get_ptr[AudioEmitterComponent](e)
            if em_opt and em_opt.value()[unsafe_offset=0].handle.is_valid():
                var h = em_opt.value()[unsafe_offset=0].handle
                vid = Int(h.slot)
                vm.voice_id = vid
                _ = server.bind_voice_tap(vid, h)
        if vid >= 0:
            var got = server.tap_voice_pcm(vid, pcm_buf, 1024)
            if got > 0:
                if vm.sample_rate <= 0:
                    vm.sample_rate = srv_sr
                    vm.push_pcm(pcm_buf)
                elif srv_sr != vm.sample_rate:
                    var resampled = resample_voice_pcm(pcm_buf, srv_sr, vm.sample_rate)
                    vm.push_pcm(resampled)
                else:
                    vm.sample_rate = srv_sr
                    vm.push_pcm(pcm_buf)

    _ = world.for_each1[VoiceMorphStream, _pump_voice_morph]()


def _sys_audio_shutdown(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var srv_opt = resources.get_ptr_mut[AudioServer]()
    if srv_opt:
        srv_opt.value()[unsafe_offset=0].stop_realtime_thread()
    var sync_opt = resources.get_ptr_mut[AudioSyncStateResource]()
    if sync_opt:
        sync_opt.value()[unsafe_offset=0].rt_started = False


def _has_audio_system(app: EngineApp, stage: Int, name: StaticString) -> Bool:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


struct AudioPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers `AudioServer`, audio ECS components, and spatial sync/RT lifecycle."""
    var headless: Bool
    var sample_rate: Int
    var quantum_frames: Int
    var ring_capacity: Int
    var physics_occlusion: Bool
    var occlusion_every_n_frames: Int

    def __init__(
        out self,
        headless: Bool = False,
        sample_rate: Int = 48000,
        quantum_frames: Int = 256,
        ring_capacity: Int = 2048,
        physics_occlusion: Bool = True,
        occlusion_every_n_frames: Int = 4,
    ):
        self.headless = headless
        self.sample_rate = sample_rate
        self.quantum_frames = quantum_frames
        self.ring_capacity = ring_capacity
        self.physics_occlusion = physics_occlusion
        self.occlusion_every_n_frames = max(1, occlusion_every_n_frames)

    def build(self, mut app: EngineApp):
        register_kokoro_neural_tts()
        register_audio_components(app.world)
        var eff_headless = self.headless or app.config.headless
        if not app.resources.has[AudioServer]():
            app.insert_resource[AudioServer](
                AudioServer(
                    sample_rate=self.sample_rate,
                    quantum_frames=self.quantum_frames,
                    ring_capacity=self.ring_capacity,
                )
            )
        if not app.resources.has[AudioSyncStateResource]():
            app.insert_resource[AudioSyncStateResource](AudioSyncStateResource(eff_headless))
        if not app.resources.has[AudioDesignResource]():
            app.insert_resource[AudioDesignResource](AudioDesignResource())
        if not app.resources.has[SpeechQueueResource]():
            app.insert_resource[SpeechQueueResource](SpeechQueueResource(prefer_atspi2=not eff_headless))
        var sync_opt = app.resources.get_ptr_mut[AudioSyncStateResource]()
        if sync_opt:
            sync_opt.value()[unsafe_offset=0].occlusion_every_n = self.occlusion_every_n_frames
            if self.physics_occlusion:
                sync_opt.value()[unsafe_offset=0].enable_physics_occlusion(self.occlusion_every_n_frames)
        MusicDirectorPlugin().build(app)

        var b_gt = app.world.bit_for[GlobalTransform]()
        var b_lis = app.world.bit_for[AudioListenerComponent]()
        var b_emt = app.world.bit_for[AudioEmitterComponent]()
        var b_fol = app.world.bit_for[FoleyMaterialComponent]()
        var b_prt = app.world.bit_for[AcousticPortalComponent]()
        var b_bio = app.world.bit_for[BiomeAudioComponent]()
        var b_veh = app.world.bit_for[VehicleComponent]()
        var b_vm = app.world.bit_for[VoiceMorphStream]()

        if not _has_audio_system(app, STAGE_STARTUP, "flint.audio.startup"):
            _ = app.add_system(
                STAGE_STARTUP,
                "flint.audio.startup",
                _sys_audio_startup,
                exclusive=True,
            )
        if not _has_audio_system(app, STAGE_PRE_UPDATE, "flint.audio.voice_tap_pump"):
            var tap_r_reads = List[UInt64]()
            tap_r_reads.append(AudioServer.RESOURCE_ID)
            _ = app.add_system(
                STAGE_PRE_UPDATE,
                "flint.audio.voice_tap_pump",
                _sys_audio_voice_tap_pump,
                reads=b_emt,
                writes=b_vm,
                exclusive=False,
                res_reads=tap_r_reads,
            )
        if not _has_audio_system(app, STAGE_LAST, "flint.audio.sync"):
            var aud_r_reads = List[UInt64]()
            aud_r_reads.append(FrameTime.RESOURCE_ID)
            aud_r_reads.append(PhysicsWorld.RESOURCE_ID)
            aud_r_reads.append(PhysicsSyncStateResource.RESOURCE_ID)
            aud_r_reads.append(PhysicsEventsResource.RESOURCE_ID)
            var aud_r_writes = List[UInt64]()
            aud_r_writes.append(AudioServer.RESOURCE_ID)
            aud_r_writes.append(AudioSyncStateResource.RESOURCE_ID)
            aud_r_writes.append(AudioDesignResource.RESOURCE_ID)
            aud_r_writes.append(SpeechQueueResource.RESOURCE_ID)
            aud_r_writes.append(AssetServer.RESOURCE_ID)
            _ = app.add_system(
                STAGE_LAST,
                "flint.audio.sync",
                _sys_audio_sync,
                reads=b_gt.union(b_fol).union(b_prt).union(b_bio).union(b_veh),
                writes=b_lis.union(b_emt),
                exclusive=False,
                res_reads=aud_r_reads,
                res_writes=aud_r_writes,
            )
        if not _has_audio_system(app, STAGE_SHUTDOWN, "flint.audio.shutdown"):
            _ = app.add_system(
                STAGE_SHUTDOWN,
                "flint.audio.shutdown",
                _sys_audio_shutdown,
                exclusive=True,
            )
