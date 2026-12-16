"""Multithreaded Real-Time AudioServer, Lock-Free MPSC Ring, HRTF Virtualizer & Mastering (`flint.audio.server`).

Architecture:
  - `AudioCmd` (exact 64 bytes) & `AudioMpscRing`: 64-byte cache-line-isolated lock-free
    Vyukov bounded MPSC ring safe for concurrent `JobPool` worker threads.
  - Generational `SoundHandle`, `SpatialEmitter` (512 logical emitters -> 64 physical voices
    with click-free 128-sample steal crossfade).
  - Continuous per-quantum Woodworth spherical-head `ItdDelayLine` HRTF (`a = 0.082 m`,
    `~29.5` samples @ +90° right, 48 kHz), head-shadow ILD, rear/elevation pinna `CytomicSVF`,
    and 4-point Hermite cubic Doppler resampling (`listener_fwd`, `listener_right`, `listener_up`).
  - Topological post-order `AudioBus` DAG (`Master`, `SFX`, `Music`, `Voice`, `Ambience`, `UI` +
    custom buses) + 4 `StereoReverbFDN` aux zones, per-bus 3-band `CytomicSVF` EQ, RMS compressor,
    generalized sidechain ducking (`Voice` -> `Music`), ITU-R BS.1770-4 K-weighted LUFS meter,
    and 64-sample lookahead 4x-oversampled zero-overshoot true-peak limiter (`<= -0.1 dBFS`).
  - Zero-allocation `CyclesStemNode` routing `flint.cycles` patterns into buses with
    cycle-quantized equal-power stem crossfading.
  - Both dedicated RT `pthread` hardware output (`PulseClient` / ALSA) and deterministic
    headless `render_offline_quantum(mut out_lr, frames)`.
"""
from std.atomic import Atomic
from std.collections import Dict, List
from std.ffi import external_call
from std.math import sin, cos, tan, sqrt, exp, log10, floor, abs, atan2, isnan, isinf, isfinite
from std.memory import bitcast
from std.sys import size_of
from std.sys.info import CompilationTarget
from flint.core.math import Vec3
from flint.core.memory import MEM_AUDIO, MemCharge
from flint.app.engine_app import Resource
from flint.assets.json import parse_json
from flint.assets.json_write import json_quote
from flint.ecs.world import comp_hash64
from flint.platform.os import (
    close_fd,
    read_bytes,
    write_bytes,
    get_time,
    list_directory,
    file_size,
    os_join_thread,
    os_sleep_ms,
    os_spawn_thread,
    TARGET_OS_LINUX,
    TARGET_OS_WINDOWS,
    TARGET_OS_MACOS,
    TARGET_OS_ANDROID,
    TARGET_OS_IOS,
    current_target_os,
)
from flint.platform.pulse import PulseClient
from flint.platform.win32_audio import Win32WasapiSink, enumerate_wasapi_output_devices
from flint.platform.macos_audio import MacOsAudioUnitSink, enumerate_coreaudio_output_devices
from flint.platform.audio import (
    AAudioBackend,
    AV_AUDIO_SESSION_CATEGORY_PLAYBACK,
    AV_AUDIO_SESSION_OPTION_MIX_WITH_OTHERS,
    WavClip,
    alsa_open_pcm,
    alsa_write_interleaved,
    alsa_close_pcm,
    configure_ios_audio_session,
    decode_wav,
    set_audio_session_active,
    _alsa_configure_fd,
)
from flint.platform.dsp import (
    CytomicSVF,
    StereoReverbFDN,
    StereoChorus,
    ItdDelayLine,
    equal_power_gains,
    soft_clip_tanh,
    tube_saturate,
    DSP_PI,
    SPEED_OF_SOUND,
)
from flint.cycles.pattern import (
    Event,
    Frac,
    K_ALT,
    K_ALT_ABS,
    K_ATOM,
    K_CHOOSE,
    K_FAST,
    K_IRAND,
    K_ITER,
    K_RANDCAT,
    K_SIGNAL,
    K_SILENCE,
    K_UNION,
    Pattern,
)
from flint.cycles.synth import CyclesEngine, SampleBank, Voice, VK_NONE
from flint.cycles.script import Program, SynthDef, run_program
from flint.audio.qoa import QoaAsset, QoaStreamCursor
from flint.audio.acoustics import (
    AcousticEarlyReflection,
    CLEAR_CUTOFF_HZ,
    MultiBandRoomAcoustics,
    RoomProbeResult,
)
from flint.audio.ambisonics import (
    FoaBus,
    FoaDecoder,
    FoaRotator,
    HOA_CHANNELS,
    HoaBus,
    HoaDecoder,
    HoaRotator,
    HrirBinauralDecoder,
    foa_encode_dir,
    hoa_encode_dir,
)
from flint.audio.attenuation import AttenuationPreset
from flint.audio.biome_soundscape import (
    BiomeSoundscapeGenerator,
    BiomeWeatherState,
    VehicleAudioTelemetry,
    VehicleSoundscapeGenerator,
)
from flint.audio.convolution import (
    CrossfadingConvolver,
    CrossfadingFoaConvolver,
    PrebakedConvolutionIr,
    PrebakedFoaNupolaIr,
    PrebakedNupolaIr,
    fft_radix2,
    synthesize_multiband_foa_ir,
    synthesize_multiband_room_ir,
    synthesize_procedural_room_ir,
)
from flint.audio.foley import (
    FOLEY_MAT_COUNT,
    FOLEY_MAT_STONE,
    FOLEY_MAX_CONTINUOUS_VOICES,
    FOLEY_MAX_CUSTOM_PRESETS,
    FOLEY_MAX_IMPACT_VOICES,
    FoleyMaterialAsset,
    ModalFoleyBank,
)
from flint.audio.vorbis import is_ogg_vorbis, decode_ogg_vorbis
from flint.audio.pcm_stream import PcmStreamRing
from flint.audio.stream import (
    AudioStreamPool,
    StreamSourceInfo,
    audio_heap_calloc,
    audio_heap_free,
    probe_stream_source,
    stream_load,
    stream_store,
    stream_ring_sample,
    stream_frame_ready,
    stream_publish_read,
    _audio_stream_thread_entry,
    STREAM_MAX_CHANNELS,
    STREAM_FMT_WAV16,
    STREAM_FMT_QOA,
    STREAM_FMT_VORBIS,
    STREAM_STATE_ARMED,
    STREAM_STATE_ACTIVE,
    STREAM_STATE_RELEASING,
    STREAM_RING_FRAMES,
    STREAM_RING_MASK,
    _SC_STATE,
    _SC_WRITE,
    _SC_RING,
    _SC_RING_CH,
    _SC_OWNER_SLOT,
    _SC_OWNER_GEN,
    _SC_LOOP,
)

# Standard Mix Bus IDs
comptime BUS_MASTER: Int = 0
comptime BUS_SFX: Int = 1
comptime BUS_MUSIC: Int = 2
comptime BUS_VOICE: Int = 3
comptime BUS_AMBIENCE: Int = 4
comptime BUS_UI: Int = 5
comptime DEFAULT_BUS_COUNT: Int = 6
comptime AUX_REVERB_ZONES: Int = 4

# Capacities & DSP Constants
comptime MAX_LOGICAL_EMITTERS: Int = 512
comptime MAX_PHYSICAL_VOICES: Int = 64
comptime STEAL_XFADE_SAMPLES: Int = 128
comptime MAX_QUANTUM_FRAMES: Int = 2048
comptime MAX_RT_CLIPS: Int = 2048
comptime MAX_RT_QOA: Int = 1024
comptime MAX_AUDIO_BUSES: Int = 64
comptime MAX_CYCLES_STEMS: Int = 16
comptime MAX_RT_ATTEN: Int = 256
comptime CYCLES_PREBAKE_CYCLES: Int = 24
comptime CYCLES_PREBAKE_MAX_EVENTS: Int = 4096


@always_inline
def _sanitize_pitch(p: Float32) -> Float32:
    if isnan(p) or isinf(p):
        return Float32(1.0)
    return max(Float32(0.05), min(Float32(16.0), p))


@always_inline
def _wrap_loop_pos(pos: Float64, total_f: Float64) -> Float64:
    if total_f <= 0.0 or isnan(pos) or isinf(pos):
        return 0.0
    var wrapped = pos - floor(pos / total_f) * total_f
    if wrapped < 0.0 or wrapped >= total_f or isnan(wrapped):
        return 0.0
    return wrapped
comptime LIMITER_LOOKAHEAD: Int = 64
comptime WOODWORTH_HEAD_RADIUS_M: Float32 = 0.082  # 8.2 cm -> 29.50 samples @ +90 deg, 48 kHz

# AudioCmd opcodes
comptime ACMD_NONE: UInt32 = 0
comptime ACMD_PLAY: UInt32 = 1
comptime ACMD_STOP: UInt32 = 2
comptime ACMD_UPDATE_EMITTER: UInt32 = 3
comptime ACMD_SET_OCCLUSION: UInt32 = 4
comptime ACMD_SET_LISTENER_POS_VEL: UInt32 = 5
comptime ACMD_SET_LISTENER_BASIS_FWD_RIGHT: UInt32 = 6
comptime ACMD_SET_LISTENER_UP: UInt32 = 7
comptime ACMD_SET_BUS_GAIN: UInt32 = 8
comptime ACMD_SET_ROOM_PROBE: UInt32 = 9
comptime ACMD_STOP_ALL: UInt32 = 10
comptime CMD_INSTALL_CLIP: UInt32 = 11
comptime ACMD_INSTALL_CLIP: UInt32 = CMD_INSTALL_CLIP
comptime CMD_CONFIG_BUS: UInt32 = 12
comptime ACMD_CONFIG_BUS: UInt32 = CMD_CONFIG_BUS
comptime CMD_ADD_BUS: UInt32 = 13
comptime CMD_ADD_STEM: UInt32 = 14
comptime CMD_TRANSITION_STEM: UInt32 = 15
comptime CMD_CONFIG_MASTER: UInt32 = 16
comptime ACMD_PAUSE: UInt32 = 17
comptime ACMD_GLOBAL_PAUSE: UInt32 = 18
comptime ACMD_SET_VOICE_PARAMS: UInt32 = 19
comptime CMD_INSTALL_ATTEN: UInt32 = 20
comptime ACMD_SET_EMITTER_ATTEN: UInt32 = 21
comptime ACMD_SEEK_STREAM: UInt32 = 22
comptime ACMD_SET_CYCLES_CTRL: UInt32 = 23
comptime ACMD_SET_CYCLES_STEM_PARAMS: UInt32 = 24
comptime ACMD_FOLEY_IMPACT: UInt32 = 25
comptime ACMD_FOLEY_CONTINUOUS: UInt32 = 26
comptime ACMD_FOLEY_SPLASH: UInt32 = 27
comptime ACMD_SET_BIOME_WEATHER: UInt32 = 28
comptime ACMD_UPDATE_VEHICLE_AUDIO: UInt32 = 29
comptime ACMD_SET_FOA_DECODE_MODE: UInt32 = 30
comptime ACMD_INSTALL_CONVOLVER_IR: UInt32 = 31
comptime ACMD_SET_CONVOLVER_PARAMS: UInt32 = 32
comptime ACMD_INSTALL_NUPOLA_IR: UInt32 = 33
comptime ACMD_SWAP_MIX_GRAPH: UInt32 = 34
comptime ACMD_APPLY_MIX_SNAPSHOT: UInt32 = 35
comptime ACMD_CONFIG_BUS_FX: UInt32 = 36
comptime ACMD_SET_BUS_SEND: UInt32 = 37
comptime ACMD_SET_PORTAL_OPENNESS: UInt32 = 38
comptime ACMD_SET_CYCLES_SWING: UInt32 = 39
comptime ACMD_REGISTER_FOLEY_ASSET: UInt32 = 40
comptime ACMD_INSTALL_FOA_NUPOLA_IR: UInt32 = 41
comptime ACMD_SET_HRIR_BINAURAL_MODE: UInt32 = 42
comptime CMD_ADD_PCM_STREAM: UInt32 = 43
comptime ACMD_SET_VOICE_TAP: UInt32 = 44
comptime ACMD_SYNC_CYCLES_PHASE: UInt32 = 45
comptime ACMD_SET_CYCLES_TRACK_MASK: UInt32 = 46
comptime ACMD_SET_CYCLES_STEP_MUTE: UInt32 = 47
comptime CMD_SWAP_STEM_BANK: UInt32 = 48
comptime MAX_SNAP_FX_TARGETS: Int = 16
comptime MAX_VEHICLE_AUDIO_SLOTS: Int = 4
comptime MAX_BUS_FX_SLOTS: Int = 6
comptime MAX_BUS_SENDS: Int = 4
comptime MAX_VOICE_TAP_SLOTS: Int = 8
comptime AUDIO_FAR_REF_SAMPLE_RATE: Int = 24000  # Matches VOIP_WIDEBAND_SAMPLE_RATE (24 kHz AEC)
comptime LIVE_PCM_RING_FRAMES: Int = 16384
comptime LIVE_PCM_RING_MASK: Int = LIVE_PCM_RING_FRAMES - 1

# DspEffectSlot kinds for lock-free compiled MixGraph insert racks
comptime DSP_FX_NONE: Int = 0
comptime DSP_FX_EQ: Int = 1          # p0=freq_hz, p1=q, p2=gain_db, p3=band_mode(0=lp,1=bp,2=hp)
comptime DSP_FX_COMPRESSOR: Int = 2  # p0=thresh_db, p1=ratio, p2=attack_ms, p3=release_ms, p4=makeup
comptime DSP_FX_DELAY: Int = 3       # p0=delay_ms, p1=feedback, p2=wet_mix
comptime DSP_FX_REVERB: Int = 4      # p0=feedback, p1=damp, p2=wet_mix
comptime DSP_FX_SATURATOR: Int = 5   # p0=drive, p1=wet_mix
comptime DSP_FX_CHORUS: Int = 6      # p0=rate_hz, p1=depth_ms, p2=wet_mix

# Output backends (published in telemetry `_TELEM_BACKEND`)
comptime AUDIO_BACKEND_NONE: Int = 0
comptime AUDIO_BACKEND_PULSE: Int = 1
comptime AUDIO_BACKEND_ALSA: Int = 2
comptime AUDIO_BACKEND_HEADLESS: Int = 3
comptime AUDIO_BACKEND_COREAUDIO: Int = 4
comptime AUDIO_BACKEND_WASAPI: Int = 5
comptime AUDIO_BACKEND_AAUDIO: Int = 6


def default_platform_audio_backend() -> String:
    """Returns the native audio output stack selected for the active `CompilationTarget` / OS."""
    var os_id = current_target_os()
    if os_id == TARGET_OS_ANDROID:
        return "aaudio"
    if os_id == TARGET_OS_IOS or os_id == TARGET_OS_MACOS:
        return "coreaudio"
    if os_id == TARGET_OS_WINDOWS:
        return "wasapi"
    return "pulse_alsa"


def resolve_platform_audio_backend_id(preferred_device: String, target_os: Int = -1) -> Int:
    """Resolves the target `AUDIO_BACKEND_*` ID from `preferred_device` prefix or OS default."""
    if preferred_device.startswith("aaudio:"):
        return AUDIO_BACKEND_AAUDIO
    if preferred_device.startswith("wasapi:"):
        return AUDIO_BACKEND_WASAPI
    if preferred_device.startswith("coreaudio:"):
        return AUDIO_BACKEND_COREAUDIO
    if preferred_device.startswith("alsa:"):
        return AUDIO_BACKEND_ALSA
    if preferred_device.startswith("pulse:"):
        return AUDIO_BACKEND_PULSE
    var os_id = target_os if target_os > 0 else current_target_os()
    if os_id == TARGET_OS_ANDROID:
        return AUDIO_BACKEND_AAUDIO
    if os_id == TARGET_OS_WINDOWS:
        return AUDIO_BACKEND_WASAPI
    if os_id == TARGET_OS_MACOS or os_id == TARGET_OS_IOS:
        return AUDIO_BACKEND_COREAUDIO
    return AUDIO_BACKEND_PULSE
comptime RECONNECT_BACKOFF_MIN_MS: Int = 100
comptime RECONNECT_BACKOFF_MAX_MS: Int = 5000

# Fade constants
comptime PAUSE_FADE_FRAMES: Int = 256

# CMD_CONFIG_BUS sub-opcodes (carried in AudioCmd.flags)
comptime _BUS_CFG_GAIN_MUTE: UInt32 = 1
comptime _BUS_CFG_EQ_DB: UInt32 = 2
comptime _BUS_CFG_COMPRESSOR: UInt32 = 3
comptime _BUS_CFG_SIDECHAIN: UInt32 = 4
comptime _BUS_CFG_AUX_SEND: UInt32 = 5
comptime _BUS_CFG_PAUSE: UInt32 = 6

# CMD_CONFIG_MASTER sub-opcodes (carried in AudioCmd.flags)
comptime _MASTER_CFG_DC_BLOCKER: UInt32 = 1
comptime _MASTER_CFG_AUX_GAIN: UInt32 = 2
comptime _MASTER_CFG_LIMITER_CEIL: UInt32 = 3

# AudioCmd flags
comptime AFLAG_LOOPING: UInt32 = 1 << 0
comptime AFLAG_SPATIAL: UInt32 = 1 << 1
comptime AFLAG_DIRECT_STEREO: UInt32 = 1 << 2
comptime AFLAG_STREAM: UInt32 = 1 << 3  # stream channel index carried in flags bits 8..15
comptime AFLAG_PRIORITY_SHIFT: UInt32 = 16
comptime AFLAG_PRIORITY_MASK: UInt32 = 0xFF
comptime AFLAG_HAS_PRIORITY: UInt32 = 1 << 24
comptime AFLAG_SCHEDULED: UInt32 = 1 << 25  # p8/p9 carry Int64 target_sample_frame
comptime ASSET_KIND_STREAM: Int = 2
comptime ASSET_KIND_LIVE_PCM: Int = 3


def next_reconnect_backoff_ms(current_ms: Int) -> Int:
    """Exponential reconnect backoff: 100 ms doubling up to 5 s."""
    if current_ms < RECONNECT_BACKOFF_MIN_MS:
        return RECONNECT_BACKOFF_MIN_MS
    return min(RECONNECT_BACKOFF_MAX_MS, current_ms * 2)


@fieldwise_init
struct SoundHandle(Copyable, ImplicitlyCopyable, Movable):
    """Generational handle identifying a logical emitter in `AudioServer`."""
    var slot: Int32
    var generation: UInt32

    def __init__(out self):
        self.slot = -1
        self.generation = 0

    @always_inline
    def is_valid(self) -> Bool:
        return self.slot >= 0 and self.generation > 0

    @always_inline
    def equals(self, other: SoundHandle) -> Bool:
        return self.slot == other.slot and self.generation == other.generation


@fieldwise_init
struct AudioCmd(Copyable, ImplicitlyCopyable, Movable):
    """Exact 64-byte (`16 x 4B`) command packet for `AudioMpscRing`."""
    var kind: UInt32
    var flags: UInt32
    var slot: Int32
    var generation: UInt32
    var asset_id: Int32
    var bus_id: Int32
    var p0: Float32
    var p1: Float32
    var p2: Float32
    var p3: Float32
    var p4: Float32
    var p5: Float32
    var p6: Float32
    var p7: Float32
    var p8: Float32
    var p9: Float32

    def __init__(out self):
        self.kind = ACMD_NONE
        self.flags = 0
        self.slot = -1
        self.generation = 0
        self.asset_id = -1
        self.bus_id = Int32(BUS_SFX)
        self.p0 = 0.0
        self.p1 = 0.0
        self.p2 = 0.0
        self.p3 = 0.0
        self.p4 = 0.0
        self.p5 = 0.0
        self.p6 = 0.0
        self.p7 = 0.0
        self.p8 = 0.0
        self.p9 = 0.0

    @always_inline
    def set_target_sample_frame(mut self, target_frame: Int64):
        """Encodes a sample-accurate 64-bit RT clock target frame into `(p8, p9)` preserving 64B `AudioCmd`."""
        var u = UInt64(max(Int64(0), target_frame))
        self.flags |= AFLAG_SCHEDULED
        self.p8 = bitcast[DType.float32](UInt32(u & 0xFFFFFFFF))
        self.p9 = bitcast[DType.float32](UInt32((u >> 32) & 0xFFFFFFFF))

    @always_inline
    def target_sample_frame(self) -> Int64:
        if (self.flags & AFLAG_SCHEDULED) == 0:
            return Int64(0)
        var lo = UInt64(bitcast[DType.uint32](self.p8))
        var hi = UInt64(bitcast[DType.uint32](self.p9))
        return Int64(lo | (hi << 32))


# ==============================================================================
# 1. 64-Byte Cache-Line-Isolated Lock-Free Vyukov Bounded MPSC Command Ring
# ==============================================================================

comptime _MPSC_ENQ_OFFSET: Int = 0    # Cache line 0 (bytes 0..63): enqueue_pos + 56B pad
comptime _MPSC_DEQ_OFFSET: Int = 64   # Cache line 1 (bytes 64..127): dequeue_pos + 56B pad
comptime _MPSC_CELLS_OFFSET: Int = 128
comptime _MPSC_CELL_STRIDE: Int = 128  # 64B sequence line + 64B AudioCmd payload


struct AudioMpscRing(Copyable, ImplicitlyCopyable, Movable):
    """Lock-free Vyukov bounded MPSC ring with 64-byte cache-line isolation between
    `enqueue_pos`, `dequeue_pos`, and per-slot sequence counters.
    Safe to copy as a handle across `JobPool` worker threads; call `destroy()` once on owner teardown."""
    var raw_block: Int
    var aligned_addr: Int
    var capacity: Int
    var mask: Int

    def __init__(out self):
        self.raw_block = 0
        self.aligned_addr = 0
        self.capacity = 0
        self.mask = 0

    @staticmethod
    def create(requested_capacity: Int = 1024) -> Self:
        var ring = Self()
        var cap = 16
        while cap < requested_capacity:
            cap *= 2
        var total_bytes = _MPSC_CELLS_OFFSET + cap * _MPSC_CELL_STRIDE + 64
        var blk = audio_heap_calloc(total_bytes)
        if blk == 0:
            return ring^
        ring.raw_block = blk
        ring.aligned_addr = (blk + 63) & ~63
        ring.capacity = cap
        ring.mask = cap - 1
        for i in range(cap):
            ring._cell_seq_ptr(i)[unsafe_offset=0].store(Int64(i))
        return ring^

    def destroy(mut self):
        if self.raw_block != 0:
            audio_heap_free(self.raw_block)
            self.raw_block = 0
            self.aligned_addr = 0
            self.capacity = 0
            self.mask = 0

    @always_inline
    def allocated(self) -> Bool:
        return self.aligned_addr != 0

    @always_inline
    def enqueue_head_address(self) -> Int:
        return self.aligned_addr + _MPSC_ENQ_OFFSET

    @always_inline
    def dequeue_tail_address(self) -> Int:
        return self.aligned_addr + _MPSC_DEQ_OFFSET

    @always_inline
    def _enqueue_ptr(self) -> Pointer[Atomic[Int64], origin=MutAnyOrigin]:
        return Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=self.aligned_addr + _MPSC_ENQ_OFFSET)

    @always_inline
    def _dequeue_ptr(self) -> Pointer[Atomic[Int64], origin=MutAnyOrigin]:
        return Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=self.aligned_addr + _MPSC_DEQ_OFFSET)

    @always_inline
    def _cell_seq_ptr(self, pos: Int) -> Pointer[Atomic[Int64], origin=MutAnyOrigin]:
        var idx = pos & self.mask
        return Pointer[Atomic[Int64], origin=MutAnyOrigin](
            unsafe_from_address=self.aligned_addr + _MPSC_CELLS_OFFSET + idx * _MPSC_CELL_STRIDE
        )

    @always_inline
    def _cell_cmd_ptr(self, pos: Int) -> Pointer[AudioCmd, origin=MutAnyOrigin]:
        var idx = pos & self.mask
        return Pointer[AudioCmd, origin=MutAnyOrigin](
            unsafe_from_address=self.aligned_addr + _MPSC_CELLS_OFFSET + idx * _MPSC_CELL_STRIDE + 64
        )

    def push(self, cmd: AudioCmd) -> Bool:
        """Thread-safe lock-free multi-producer enqueue."""
        if self.aligned_addr == 0:
            return False
        var head = self._enqueue_ptr()
        var pos = Int(head[unsafe_offset=0].load())
        while True:
            var seq = Int(self._cell_seq_ptr(pos)[unsafe_offset=0].load())
            var dif = seq - pos
            if dif == 0:
                var expected = Int64(pos)
                if head[unsafe_offset=0].compare_exchange(expected, Int64(pos + 1)):
                    break
                pos = Int(head[unsafe_offset=0].load())
            elif dif < 0:
                return False
            else:
                pos = Int(head[unsafe_offset=0].load())
        self._cell_cmd_ptr(pos)[unsafe_offset=0] = cmd
        self._cell_seq_ptr(pos)[unsafe_offset=0].store(Int64(pos + 1))
        return True

    def pop(self, mut out_cmd: AudioCmd) -> Bool:
        """Single-consumer RT audio thread dequeue."""
        if self.aligned_addr == 0:
            return False
        var tail = self._dequeue_ptr()
        var pos = Int(tail[unsafe_offset=0].load())
        var seq = Int(self._cell_seq_ptr(pos)[unsafe_offset=0].load())
        if seq != pos + 1:
            return False
        out_cmd = self._cell_cmd_ptr(pos)[unsafe_offset=0]
        self._cell_seq_ptr(pos)[unsafe_offset=0].store(Int64(pos + self.capacity))
        tail[unsafe_offset=0].store(Int64(pos + 1))
        return True

    def approx_len(self) -> Int:
        if self.aligned_addr == 0:
            return 0
        var h = Int(self._enqueue_ptr()[unsafe_offset=0].load())
        var t = Int(self._dequeue_ptr()[unsafe_offset=0].load())
        return max(0, h - t)


# ==============================================================================
# 2. ITU-R BS.1770-4 K-Weighted LUFS Meter & Lookahead True-Peak Limiter
# ==============================================================================

struct _BiquadF64(Copyable, ImplicitlyCopyable, Movable):
    var b0: Float64
    var b1: Float64
    var b2: Float64
    var a1: Float64
    var a2: Float64
    var z1: Float64
    var z2: Float64

    def __init__(out self, b0: Float64 = 1.0, b1: Float64 = 0.0, b2: Float64 = 0.0, a1: Float64 = 0.0, a2: Float64 = 0.0):
        self.b0 = b0
        self.b1 = b1
        self.b2 = b2
        self.a1 = a1
        self.a2 = a2
        self.z1 = 0.0
        self.z2 = 0.0

    @always_inline
    def reset(mut self):
        self.z1 = 0.0
        self.z2 = 0.0

    @always_inline
    def process(mut self, x: Float64) -> Float64:
        var y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y


struct KWeightedLufsMeter(Copyable, Movable):
    """ITU-R BS.1770-4 K-weighted loudness meter (Stage 1 pre-filter shelf + Stage 2 RLB high-pass).
    Normalized to stereo full-scale so a 0 dBFS stereo sine reads `-3.01 LUFS` (`itu_multichannel_lufs`
    also exposes unnormalized channel-summed BS.1770 multichannel loudness)."""
    var pre_l: _BiquadF64
    var pre_r: _BiquadF64
    var rlb_l: _BiquadF64
    var rlb_r: _BiquadF64
    var block_frames_target: Int
    var cur_block_frames: Int
    var cur_sum_l: Float64
    var cur_sum_r: Float64
    var window_energy: Array[Float64, 16]  # 16 x 25 ms = 400 ms momentary window
    var window_idx: Int
    var window_filled: Int
    var integrated_energy_sum: Float64
    var integrated_samples: Int

    def __init__(out self, sample_rate: Int = 48000):
        # Sample-rate-aware ITU-R BS.1770-4 K-weighting biquad coefficients via
        # bilinear transform (exact Table 1 & Table 2 match at 48,000 Hz, and
        # accurate across 44.1 kHz / 88.2 kHz / 96 kHz / arbitrary rates).
        var fs = Float64(max(8000, sample_rate))
        var pi_f64 = Float64(3.14159265358979323846)

        # Stage 1: pre-filter high-shelf (+3.99984 dB, f0 = 1681.974 Hz, Q = 0.707175)
        var f0_pre = Float64(1681.974450955533)
        var q_pre = Float64(0.7071752369554196)
        var vh = Float64(1.5848647011308556)  # 10^(3.999843853973347 / 20)
        var vb = Float64(1.2587209302325617)  # vh^0.4996667741545416
        var k_pre = tan(pi_f64 * f0_pre / fs)
        var k_pre2 = k_pre * k_pre
        var a0_pre = Float64(1.0) + k_pre / q_pre + k_pre2
        var pre = _BiquadF64(
            (vh + vb * k_pre / q_pre + k_pre2) / a0_pre,
            Float64(2.0) * (k_pre2 - vh) / a0_pre,
            (vh - vb * k_pre / q_pre + k_pre2) / a0_pre,
            Float64(2.0) * (k_pre2 - Float64(1.0)) / a0_pre,
            (Float64(1.0) - k_pre / q_pre + k_pre2) / a0_pre,
        )

        # Stage 2: RLB 2nd-order high-pass (f0 = 38.135 Hz, Q = 0.500327)
        var f0_rlb = Float64(38.13547087602444)
        var q_rlb = Float64(0.5003270373238773)
        var k_rlb = tan(pi_f64 * f0_rlb / fs)
        var k_rlb2 = k_rlb * k_rlb
        var a0_rlb = Float64(1.0) + k_rlb / q_rlb + k_rlb2
        var rlb = _BiquadF64(
            Float64(1.0),
            Float64(-2.0),
            Float64(1.0),
            Float64(2.0) * (k_rlb2 - Float64(1.0)) / a0_rlb,
            (Float64(1.0) - k_rlb / q_rlb + k_rlb2) / a0_rlb,
        )
        self.pre_l = pre
        self.pre_r = pre
        self.rlb_l = rlb
        self.rlb_r = rlb
        self.block_frames_target = max(64, max(8000, sample_rate) // 40)  # 25 ms sub-blocks
        self.cur_block_frames = 0
        self.cur_sum_l = 0.0
        self.cur_sum_r = 0.0
        self.window_energy = Array[Float64, 16](fill=0.0)
        self.window_idx = 0
        self.window_filled = 0
        self.integrated_energy_sum = 0.0
        self.integrated_samples = 0

    def reset(mut self):
        self.pre_l.reset()
        self.pre_r.reset()
        self.rlb_l.reset()
        self.rlb_r.reset()
        self.cur_block_frames = 0
        self.cur_sum_l = 0.0
        self.cur_sum_r = 0.0
        for i in range(16):
            self.window_energy[i] = 0.0
        self.window_idx = 0
        self.window_filled = 0
        self.integrated_energy_sum = 0.0
        self.integrated_samples = 0

    @always_inline
    def process_frame(mut self, l: Float32, r: Float32):
        var sl = Float64(l) if isfinite(l) else Float64(0.0)
        var sr = Float64(r) if isfinite(r) else Float64(0.0)
        var kl = self.rlb_l.process(self.pre_l.process(sl))
        var kr = self.rlb_r.process(self.pre_r.process(sr))
        if not isfinite(kl):
            kl = 0.0
        if not isfinite(kr):
            kr = 0.0
        var e_pair = 0.5 * (kl * kl + kr * kr)
        self.cur_sum_l += kl * kl
        self.cur_sum_r += kr * kr
        self.cur_block_frames += 1

        # Skip initial 25 ms IIR filter settling transient in integrated accumulator
        if self.window_filled >= 1:
            self.integrated_energy_sum += e_pair
            self.integrated_samples += 1

        if self.cur_block_frames >= self.block_frames_target:
            var mean_e = 0.5 * (self.cur_sum_l + self.cur_sum_r) / Float64(self.cur_block_frames)
            self.window_energy[self.window_idx] = mean_e
            self.window_idx = (self.window_idx + 1) & 15
            if self.window_filled < 16:
                self.window_filled += 1
            self.cur_block_frames = 0
            self.cur_sum_l = 0.0
            self.cur_sum_r = 0.0

    def momentary_lufs(self) -> Float32:
        """400 ms momentary K-weighted loudness (`-3.01 LUFS` for full-scale stereo sine)."""
        if self.window_filled == 0:
            if self.cur_block_frames == 0:
                return -100.0
            var e0 = 0.5 * (self.cur_sum_l + self.cur_sum_r) / Float64(self.cur_block_frames)
            if e0 <= 1.0e-12:
                return -100.0
            return Float32(-0.691 + 10.0 * log10(e0))
        # Skip block 0 if more than 2 blocks exist so filter startup transient is excluded
        var sum_e = Float64(0.0)
        var cnt = self.window_filled
        for i in range(cnt):
            sum_e += self.window_energy[i]
        var mean_e = sum_e / Float64(cnt)
        if mean_e <= 1.0e-12:
            return -100.0
        return Float32(-0.691 + 10.0 * log10(mean_e))

    def integrated_lufs(self) -> Float32:
        if self.integrated_samples <= 0:
            return self.momentary_lufs()
        var mean_e = self.integrated_energy_sum / Float64(self.integrated_samples)
        if mean_e <= 1.0e-12:
            return -100.0
        return Float32(-0.691 + 10.0 * log10(mean_e))

    def itu_multichannel_lufs(self) -> Float32:
        return self.momentary_lufs() + Float32(3.0103)


struct TruePeakLimiter(Copyable, Movable):
    """64-sample lookahead zero-overshoot true-peak brickwall limiter with 4x Hermite
    inter-sample peak detection (`ceiling <= -0.1 dBFS` = `0.988553`)."""
    var delay_l: Array[Float32, LIMITER_LOOKAHEAD]
    var delay_r: Array[Float32, LIMITER_LOOKAHEAD]
    var peak_buf: Array[Float32, LIMITER_LOOKAHEAD]
    var write_idx: Int
    var ceiling: Float32
    var cur_gain: Float32
    var release_coeff: Float32
    var hist_l0: Float32
    var hist_l1: Float32
    var hist_l2: Float32
    var hist_r0: Float32
    var hist_r1: Float32
    var hist_r2: Float32

    def __init__(out self, ceiling_db: Float32 = -0.1, release_ms: Float32 = 80.0, sample_rate: Float32 = 48000.0):
        self.delay_l = Array[Float32, LIMITER_LOOKAHEAD](fill=0.0)
        self.delay_r = Array[Float32, LIMITER_LOOKAHEAD](fill=0.0)
        self.peak_buf = Array[Float32, LIMITER_LOOKAHEAD](fill=0.0)
        self.write_idx = 0
        var safe_cdb = min(Float32(0.0), ceiling_db) if isfinite(ceiling_db) else Float32(-0.1)
        var safe_rel = max(Float32(5.0), release_ms) if isfinite(release_ms) else Float32(80.0)
        var safe_sr = max(Float32(1000.0), sample_rate) if isfinite(sample_rate) else Float32(48000.0)
        self.ceiling = exp(safe_cdb * Float32(0.11512925465))
        if not isfinite(self.ceiling):
            self.ceiling = Float32(0.988553)
        self.cur_gain = 1.0
        self.release_coeff = exp(Float32(-1000.0) / (safe_rel * safe_sr))
        if not isfinite(self.release_coeff):
            self.release_coeff = Float32(0.0)
        self.hist_l0 = 0.0
        self.hist_l1 = 0.0
        self.hist_l2 = 0.0
        self.hist_r0 = 0.0
        self.hist_r1 = 0.0
        self.hist_r2 = 0.0

    def set_ceiling_db(mut self, ceiling_db: Float32):
        var safe_cdb = min(Float32(0.0), ceiling_db) if isfinite(ceiling_db) else Float32(-0.1)
        self.ceiling = exp(safe_cdb * Float32(0.11512925465))
        if not isfinite(self.ceiling):
            self.ceiling = Float32(0.988553)

    @staticmethod
    @always_inline
    def _hermite_4x_peak(xm2: Float32, xm1: Float32, x0: Float32, x1: Float32) -> Float32:
        var pk = max(abs(xm1), abs(x0))
        var c0 = xm1
        var c1 = Float32(0.5) * (x0 - xm2)
        var c2 = xm2 - Float32(2.5) * xm1 + Float32(2.0) * x0 - Float32(0.5) * x1
        var c3 = Float32(0.5) * (x1 - xm2) + Float32(1.5) * (xm1 - x0)
        # Evaluate 3 fractional inter-sample phases t = 0.25, 0.50, 0.75
        var t1 = Float32(0.25)
        var v1 = abs(((c3 * t1 + c2) * t1 + c1) * t1 + c0)
        var t2 = Float32(0.50)
        var v2 = abs(((c3 * t2 + c2) * t2 + c1) * t2 + c0)
        var t3 = Float32(0.75)
        var v3 = abs(((c3 * t3 + c2) * t3 + c1) * t3 + c0)
        return max(pk, max(v1, max(v2, v3)))

    @always_inline
    def process(mut self, in_l: Float32, in_r: Float32) -> Tuple[Float32, Float32]:
        var safe_l = in_l if isfinite(in_l) else Float32(0.0)
        var safe_r = in_r if isfinite(in_r) else Float32(0.0)
        var tp_l = max(abs(safe_l), Self._hermite_4x_peak(self.hist_l0, self.hist_l1, self.hist_l2, safe_l))
        var tp_r = max(abs(safe_r), Self._hermite_4x_peak(self.hist_r0, self.hist_r1, self.hist_r2, safe_r))
        if not isfinite(tp_l):
            tp_l = max(abs(safe_l), Float32(0.0))
        if not isfinite(tp_r):
            tp_r = max(abs(safe_r), Float32(0.0))
        self.hist_l0 = self.hist_l1
        self.hist_l1 = self.hist_l2
        self.hist_l2 = safe_l
        self.hist_r0 = self.hist_r1
        self.hist_r1 = self.hist_r2
        self.hist_r2 = safe_r

        var incoming_tp = max(tp_l, tp_r)

        # Read oldest delayed sample (exiting lookahead line now)
        var out_raw_l = self.delay_l[self.write_idx]
        var out_raw_r = self.delay_r[self.write_idx]
        var out_tp = max(self.peak_buf[self.write_idx], max(abs(out_raw_l), abs(out_raw_r)))

        # Store incoming sample at tail of lookahead line
        self.delay_l[self.write_idx] = safe_l
        self.delay_r[self.write_idx] = safe_r
        self.peak_buf[self.write_idx] = incoming_tp
        self.write_idx = (self.write_idx + 1) & (LIMITER_LOOKAHEAD - 1)

        # Lookahead gain trajectory: ensure smooth linear descent reaches every upcoming peak in time
        var min_target_gain = Float32(1.0)
        var max_slope_step = Float32(0.0)  # steepest required downward step per sample
        var ceil_v = self.ceiling

        if out_tp > ceil_v:
            var g_now = ceil_v / out_tp
            if g_now < self.cur_gain:
                self.cur_gain = g_now
            if g_now < min_target_gain:
                min_target_gain = g_now

        for d in range(LIMITER_LOOKAHEAD):
            var idx = (self.write_idx + d) & (LIMITER_LOOKAHEAD - 1)
            var pk = self.peak_buf[idx]
            if pk > ceil_v:
                var req_g = ceil_v / pk
                if req_g < min_target_gain:
                    min_target_gain = req_g
                if req_g < self.cur_gain:
                    var drop = (self.cur_gain - req_g) / Float32(d + 1)
                    if drop > max_slope_step:
                        max_slope_step = drop

        if max_slope_step > Float32(0.0):
            self.cur_gain = max(min_target_gain, self.cur_gain - max_slope_step)
        else:
            # Smooth exponential release toward 1.0 when horizon is clear
            self.cur_gain = Float32(1.0) - (Float32(1.0) - self.cur_gain) * self.release_coeff
            if self.cur_gain > Float32(0.99999):
                self.cur_gain = 1.0

        # Exact zero-overshoot guarantee
        var eff_g = self.cur_gain
        var raw_abs = max(abs(out_raw_l), abs(out_raw_r))
        if raw_abs * eff_g > ceil_v and raw_abs > Float32(1.0e-9):
            eff_g = ceil_v / raw_abs
            self.cur_gain = eff_g

        return (out_raw_l * eff_g, out_raw_r * eff_g)


# ==============================================================================
# 3. AudioAssets, SpatialEmitter, PhysicalVoice & Woodworth HRTF
# ==============================================================================

comptime ASSET_KIND_PCM16: Int = 0
comptime ASSET_KIND_QOA: Int = 1


# Lock-Free SPSC Live-PCM Ring Layout (heap-pinned, cache-line isolated)
# [0..63]: Atomic[Int64] write_pos
# [64..127]: Atomic[Int64] read_pos
# [128..191]: Int64 sample_rate | Int64 capacity_frames
# [192..]: Float32[LIVE_PCM_RING_FRAMES] mono sample ring
comptime _LPCM_WRITE_OFF: Int = 0
comptime _LPCM_READ_OFF: Int = 64
comptime _LPCM_SR_OFF: Int = 128
comptime _LPCM_DATA_OFF: Int = 192


def live_pcm_ring_alloc(sample_rate: Int = 16000) -> Int:
    """Allocates a cache-line-isolated lock-free SPSC live-PCM float ring for VOIP / live streams."""
    var total = _LPCM_DATA_OFF + LIVE_PCM_RING_FRAMES * 4 + 64
    var addr = audio_heap_calloc(total)
    if addr != 0:
        Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + _LPCM_SR_OFF)[unsafe_offset=0].store(
            Int64(max(8000, sample_rate))
        )
    return addr


def live_pcm_ring_free(addr: Int):
    if addr != 0:
        audio_heap_free(addr)


@always_inline
def live_pcm_available(addr: Int) -> Int:
    if addr == 0:
        return 0
    var wp = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + _LPCM_WRITE_OFF)[unsafe_offset=0].load()
    var rp = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + _LPCM_READ_OFF)[unsafe_offset=0].load()
    return max(0, Int(wp - rp))


def live_pcm_push(addr: Int, samples: List[Float32], count: Int = -1) -> Int:
    """PRODUCER (main/VOIP thread): pushes mono float samples lock-free into a live-PCM ring."""
    if addr == 0:
        return 0
    var n = len(samples) if count < 0 else min(len(samples), count)
    if n <= 0:
        return 0
    var wp_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + _LPCM_WRITE_OFF)
    var rp_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + _LPCM_READ_OFF)
    var wp = wp_ptr[unsafe_offset=0].load()
    var rp = rp_ptr[unsafe_offset=0].load()
    var free_slots = LIVE_PCM_RING_FRAMES - Int(wp - rp) - 4
    var push_n = min(n, max(0, free_slots))
    var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=addr + _LPCM_DATA_OFF)
    for i in range(push_n):
        var s = samples[i]
        dst[unsafe_offset=Int(wp + Int64(i)) & LIVE_PCM_RING_MASK] = s if isfinite(s) else Float32(0.0)
    wp_ptr[unsafe_offset=0].store(wp + Int64(push_n))
    return push_n


@always_inline
def live_pcm_push_sample(addr: Int, sample: Float32) -> Bool:
    """Pushes a single mono float sample lock-free into a live-PCM ring (zero alloc)."""
    if addr == 0:
        return False
    var wp_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + _LPCM_WRITE_OFF)
    var rp_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + _LPCM_READ_OFF)
    var wp = wp_ptr[unsafe_offset=0].load()
    var rp = rp_ptr[unsafe_offset=0].load()
    if Int(wp - rp) >= LIVE_PCM_RING_FRAMES - 4:
        return False
    var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=addr + _LPCM_DATA_OFF)
    dst[unsafe_offset=Int(wp) & LIVE_PCM_RING_MASK] = sample if isfinite(sample) else Float32(0.0)
    wp_ptr[unsafe_offset=0].store(wp + 1)
    return True


@always_inline
def live_pcm_pop_sample(addr: Int) -> Tuple[Bool, Float32]:
    """CONSUMER (RT thread): pops one mono float sample lock-free from a live-PCM ring."""
    if addr == 0:
        return (False, Float32(0.0))
    var wp_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + _LPCM_WRITE_OFF)
    var rp_ptr = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + _LPCM_READ_OFF)
    var wp = wp_ptr[unsafe_offset=0].load()
    var rp = rp_ptr[unsafe_offset=0].load()
    if rp >= wp:
        return (False, Float32(0.0))
    var src = Pointer[Float32, MutAnyOrigin](unsafe_from_address=addr + _LPCM_DATA_OFF)
    var val = src[unsafe_offset=Int(rp) & LIVE_PCM_RING_MASK]
    rp_ptr[unsafe_offset=0].store(rp + 1)
    return (True, val)


struct AudioAssetSlot(Copyable, Movable):
    var valid: Bool
    var kind: Int
    var channels: Int
    var sample_rate: Int
    var total_frames: Int
    var qoa_index: Int
    var live_pcm_ring_addr: Int
    var pcm: List[Int16]
    var qoa: QoaAsset

    def __init__(out self):
        self.valid = False
        self.kind = ASSET_KIND_PCM16
        self.channels = 1
        self.sample_rate = 48000
        self.total_frames = 0
        self.qoa_index = -1
        self.live_pcm_ring_addr = 0
        self.pcm = List[Int16]()
        self.qoa = QoaAsset()


comptime VOICE_ER_MAX_TAPS: Int = 4
comptime VOICE_ER_RING_LEN: Int = 8192  # Covers full 0.16 s early-reflection trace window @ 48 kHz (7680 samples, #056)
comptime VOICE_ER_RING_MASK: Int = VOICE_ER_RING_LEN - 1


struct SpatialEmitter(Copyable, ImplicitlyCopyable, Movable):
    """Logical emitter (up to 512 simultaneous instances; top 64 audible get physical voices)."""
    var active: Bool
    var generation: UInt32
    var asset_id: Int
    var bus_id: Int
    var looping: Bool
    var spatial: Bool
    var direct_stereo: Bool
    var priority: Int
    var pos: Vec3
    var vel: Vec3
    var volume: Float32
    var pitch: Float32
    var pan_2d: Float32
    var ref_dist: Float32
    var max_dist: Float32
    var occlusion_gain: Float32
    var occlusion_cutoff_hz: Float32
    var obstruction_factor: Float32
    var occ_gain_low: Float32
    var occ_gain_mid: Float32
    var occ_gain_high: Float32
    var occ_3band_active: Bool
    var er_count: Int
    var er_delay_sec: SIMD[DType.float32, 4]
    var er_dir_x: SIMD[DType.float32, 4]
    var er_dir_y: SIMD[DType.float32, 4]
    var er_dir_z: SIMD[DType.float32, 4]
    var er_gain_low: SIMD[DType.float32, 4]
    var er_gain_mid: SIMD[DType.float32, 4]
    var er_gain_high: SIMD[DType.float32, 4]
    var use_virtual_pos: Bool
    var virtual_pos: Vec3
    var virtual_frame_pos: Float64
    var audibility_score: Float32
    var assigned_voice: Int
    # Playback control: per-voice pause, fade-out stop, click-free pause envelope
    var paused: Bool
    var stopping: Bool
    var env_gain: Float32
    var stop_rate: Float32
    # Streaming channel (-1 = in-memory asset), attenuation preset & cone axis
    var stream_ch: Int
    var atten_id: Int
    var cone_dir: Vec3
    # Game-parameter (RTPC) modifiers
    var rtpc_gain: Float32
    var rtpc_pitch: Float32
    var user_cutoff_hz: Float32
    # Sample-accurate RT clock onset & live-PCM resampling state
    var start_sample_frame: Int64
    var live_pcm_frac: Float64
    var live_pcm_prev: Float32
    var live_pcm_cur: Float32

    def __init__(out self):
        self.active = False
        self.generation = 1
        self.asset_id = -1
        self.bus_id = BUS_SFX
        self.looping = False
        self.spatial = True
        self.direct_stereo = False
        self.priority = 1
        self.pos = Vec3()
        self.vel = Vec3()
        self.volume = 1.0
        self.pitch = 1.0
        self.pan_2d = 0.0
        self.ref_dist = 15.0
        self.max_dist = 350.0
        self.occlusion_gain = 1.0
        self.occlusion_cutoff_hz = CLEAR_CUTOFF_HZ
        self.obstruction_factor = 0.0
        self.occ_gain_low = 1.0
        self.occ_gain_mid = 1.0
        self.occ_gain_high = 1.0
        self.occ_3band_active = False
        self.er_count = 0
        self.er_delay_sec = SIMD[DType.float32, 4](Float32(0.01))
        self.er_dir_x = SIMD[DType.float32, 4](Float32(0.0))
        self.er_dir_y = SIMD[DType.float32, 4](Float32(0.0))
        self.er_dir_z = SIMD[DType.float32, 4](Float32(-1.0))
        self.er_gain_low = SIMD[DType.float32, 4](Float32(0.0))
        self.er_gain_mid = SIMD[DType.float32, 4](Float32(0.0))
        self.er_gain_high = SIMD[DType.float32, 4](Float32(0.0))
        self.use_virtual_pos = False
        self.virtual_pos = Vec3()
        self.virtual_frame_pos = 0.0
        self.audibility_score = 0.0
        self.assigned_voice = -1
        self.paused = False
        self.stopping = False
        self.env_gain = 1.0
        self.stop_rate = 1.0
        self.stream_ch = -1
        self.atten_id = -1
        self.cone_dir = Vec3()
        self.rtpc_gain = 1.0
        self.rtpc_pitch = 1.0
        self.user_cutoff_hz = CLEAR_CUTOFF_HZ
        self.start_sample_frame = 0
        self.live_pcm_frac = 0.0
        self.live_pcm_prev = 0.0
        self.live_pcm_cur = 0.0


struct PhysicalVoice(Copyable, Movable):
    """Real-time DSP voice with Woodworth `ItdDelayLine` HRTF, pinna `CytomicSVF`,
    3-band occlusion shelf `CytomicSVF`, 4-tap FOA early-reflection ring,
    streaming QOA ring cache, and 128-sample click-free steal crossfade."""
    var active: Bool
    var emitter_slot: Int
    var emitter_gen: UInt32
    var initialized_params: Bool
    var cur_gain_l: Float32
    var cur_gain_r: Float32
    var cur_delay_l: Float32
    var cur_delay_r: Float32
    var cur_step: Float64
    var cur_reverb_send: Float32
    var itd_l: ItdDelayLine
    var itd_r: ItdDelayLine
    var pinna_svf_l: CytomicSVF
    var pinna_svf_r: CytomicSVF
    var occ_svf_lo: CytomicSVF
    var occ_svf_hi: CytomicSVF
    var er_ring: Array[Float32, VOICE_ER_RING_LEN]
    var er_write_pos: Int
    var qoa_cursor: QoaStreamCursor
    var qoa_ring_l: Array[Float32, 64]
    var qoa_ring_r: Array[Float32, 64]
    var qoa_ring_head_frame: Int  # sample index of most recently decoded frame in ring + 1
    var steal_xfade_active: Bool
    var steal_xfade_pos: Int
    var steal_tail_bus_id: Int
    var steal_tail_l: Array[Float32, STEAL_XFADE_SAMPLES]
    var steal_tail_r: Array[Float32, STEAL_XFADE_SAMPLES]
    var lp_l: Float32
    var lp_r: Float32
    var lp_mono: Float32

    def __init__(out self):
        self.lp_l = 0.0
        self.lp_r = 0.0
        self.lp_mono = 0.0
        self.active = False
        self.emitter_slot = -1
        self.emitter_gen = 0
        self.initialized_params = False
        self.cur_gain_l = 0.0
        self.cur_gain_r = 0.0
        self.cur_delay_l = 0.0
        self.cur_delay_r = 0.0
        self.cur_step = 1.0
        self.cur_reverb_send = 0.0
        self.itd_l = ItdDelayLine()
        self.itd_r = ItdDelayLine()
        self.pinna_svf_l = CytomicSVF(18000.0, 0.707, 48000.0)
        self.pinna_svf_r = CytomicSVF(18000.0, 0.707, 48000.0)
        self.occ_svf_lo = CytomicSVF(350.0, 0.707, 48000.0)
        self.occ_svf_hi = CytomicSVF(2800.0, 0.707, 48000.0)
        self.er_ring = Array[Float32, VOICE_ER_RING_LEN](fill=Float32(0.0))
        self.er_write_pos = 0
        self.qoa_cursor = QoaStreamCursor()
        self.qoa_ring_l = Array[Float32, 64](fill=0.0)
        self.qoa_ring_r = Array[Float32, 64](fill=0.0)
        self.qoa_ring_head_frame = 0
        self.steal_xfade_active = False
        self.steal_xfade_pos = 0
        self.steal_tail_bus_id = BUS_SFX
        self.steal_tail_l = Array[Float32, STEAL_XFADE_SAMPLES](fill=0.0)
        self.steal_tail_r = Array[Float32, STEAL_XFADE_SAMPLES](fill=0.0)

    @always_inline
    def er_push(mut self, sample: Float32):
        self.er_ring[self.er_write_pos] = sample
        self.er_write_pos = (self.er_write_pos + 1) & VOICE_ER_RING_MASK

    @always_inline
    def er_read(self, delay_samples: Float32) -> Float32:
        var d = max(Float32(1.0), min(Float32(VOICE_ER_RING_LEN - 2), delay_samples))
        var d_int = Int(d)
        var frac = d - Float32(d_int)
        var i0 = (self.er_write_pos - 1 - d_int) & VOICE_ER_RING_MASK
        var i1 = (i0 - 1) & VOICE_ER_RING_MASK
        return self.er_ring[i0] + (self.er_ring[i1] - self.er_ring[i0]) * frac

    def reset_dsp_for_new_emitter(mut self, slot: Int, gen: UInt32):
        self.active = True
        self.emitter_slot = slot
        self.emitter_gen = gen
        self.initialized_params = False
        self.itd_l.reset()
        self.itd_r.reset()
        self.pinna_svf_l = CytomicSVF(18000.0, 0.707, 48000.0)
        self.pinna_svf_r = CytomicSVF(18000.0, 0.707, 48000.0)
        self.occ_svf_lo = CytomicSVF(350.0, 0.707, 48000.0)
        self.occ_svf_hi = CytomicSVF(2800.0, 0.707, 48000.0)
        for i in range(VOICE_ER_RING_LEN):
            self.er_ring[i] = Float32(0.0)
        self.er_write_pos = 0
        self.qoa_cursor = QoaStreamCursor()
        self.qoa_ring_head_frame = -1
        self.lp_l = 0.0
        self.lp_r = 0.0
        self.lp_mono = 0.0


@fieldwise_init
struct HrtfSpatialTargets(Copyable, ImplicitlyCopyable, Movable):
    var gain_l: Float32
    var gain_r: Float32
    var delay_l_samples: Float32
    var delay_r_samples: Float32
    var cutoff_l_hz: Float32
    var cutoff_r_hz: Float32
    var doppler_ratio: Float32
    var reverb_send: Float32


@always_inline
def _hrtf_fin_vec3(v: Vec3, fallback: Vec3 = Vec3()) -> Vec3:
    if isfinite(v.x) and isfinite(v.y) and isfinite(v.z):
        return v
    return fallback


@always_inline
def _hrtf_fin_f32(v: Float32, fallback: Float32) -> Float32:
    return v if isfinite(v) else fallback


def compute_woodworth_hrtf(
    listener_pos: Vec3,
    listener_vel: Vec3,
    listener_fwd: Vec3,
    listener_right: Vec3,
    listener_up: Vec3,
    emitter_pos: Vec3,
    emitter_vel: Vec3,
    ref_dist: Float32 = 15.0,
    max_dist: Float32 = 350.0,
    occlusion_gain: Float32 = 1.0,
    occlusion_cutoff_hz: Float32 = CLEAR_CUTOFF_HZ,
    sample_rate: Float32 = 48000.0,
    atten_override: Float32 = -1.0,
) -> HrtfSpatialTargets:
    """Computes physical Woodworth spherical-head ITD (`a = 0.082 m` -> `29.50` samples @ +90° right),
    frequency-dependent head-shadow ILD, rear/elevation pinna cutoffs (`listener_fwd`, `listener_up`),
    and exact wave-propagation radial Doppler shift (`f' = f * (c + v_l_toward) / (c + v_s_away)`)."""
    var occ_cut = max(Float32(300.0), _hrtf_fin_f32(occlusion_cutoff_hz, CLEAR_CUTOFF_HZ))
    var occ_gain = max(Float32(0.0), _hrtf_fin_f32(occlusion_gain, Float32(0.0)))
    if not (
        isfinite(listener_pos.x) and isfinite(listener_pos.y) and isfinite(listener_pos.z)
        and isfinite(emitter_pos.x) and isfinite(emitter_pos.y) and isfinite(emitter_pos.z)
    ):
        return HrtfSpatialTargets(0.0, 0.0, 0.0, 0.0, occ_cut, occ_cut, 1.0, 0.0)

    var l_vel = _hrtf_fin_vec3(listener_vel, Vec3())
    var e_vel = _hrtf_fin_vec3(emitter_vel, Vec3())
    var l_fwd = _hrtf_fin_vec3(listener_fwd, Vec3(0.0, 0.0, -1.0))
    var l_right = _hrtf_fin_vec3(listener_right, Vec3(1.0, 0.0, 0.0))
    var l_up = _hrtf_fin_vec3(listener_up, Vec3(0.0, 1.0, 0.0))
    var sr = max(Float32(8000.0), min(Float32(384000.0), _hrtf_fin_f32(sample_rate, Float32(48000.0))))

    var rel = emitter_pos - listener_pos
    var dist = rel.length()
    if not isfinite(dist):
        return HrtfSpatialTargets(0.0, 0.0, 0.0, 0.0, occ_cut, occ_cut, 1.0, 0.0)
    if dist < Float32(0.02):
        return HrtfSpatialTargets(
            Float32(0.70710678) * occ_gain,
            Float32(0.70710678) * occ_gain,
            0.0,
            0.0,
            occ_cut,
            occ_cut,
            1.0,
            0.08,
        )

    var inv_d = Float32(1.0) / dist
    var dir = rel * inv_d

    # 1. Inverse-distance rolloff with smooth horizon fade
    var rd = max(Float32(0.5), _hrtf_fin_f32(ref_dist, Float32(15.0)))
    var md = max(rd + Float32(5.0), _hrtf_fin_f32(max_dist, Float32(350.0)))
    var atten = rd / (rd + max(Float32(0.0), dist - rd))
    var horizon = Float32(1.0)
    if dist > md * Float32(0.8):
        horizon = max(Float32(0.0), Float32(1.0) - (dist - md * Float32(0.8)) / (md * Float32(0.2)))
    var base_amp = atten * horizon * occ_gain
    if atten_override >= Float32(0.0) and isfinite(atten_override):
        # Per-sound `AttenuationPreset` curve (distance + cone) replaces the default rolloff.
        base_amp = atten_override * occ_gain
    if not isfinite(base_amp):
        base_amp = Float32(0.0)

    # 2. Woodworth spherical-head ITD: tau = (a / c) * (|theta| + sin(|theta|))
    var sin_az = max(Float32(-1.0), min(Float32(1.0), _hrtf_fin_f32(dir.dot(l_right), Float32(0.0))))
    var abs_sin = abs(sin_az)
    var cos_az = sqrt(max(Float32(0.0), Float32(1.0) - abs_sin * abs_sin))
    var abs_theta = atan2(abs_sin, cos_az)
    var itd_samples = sr * (WOODWORTH_HEAD_RADIUS_M / SPEED_OF_SOUND) * (abs_theta + abs_sin)
    if not isfinite(itd_samples):
        itd_samples = Float32(0.0)

    var delay_l: Float32
    var delay_r: Float32
    if sin_az >= Float32(0.0):
        # Source on right: arrives at right ear first, left ear delayed by ITD
        delay_r = 0.0
        delay_l = itd_samples
    else:
        delay_l = 0.0
        delay_r = itd_samples

    # 3. Head-shadow ILD + constant-power near-field blend
    var near_ear = Float32(0.70710678) + Float32(0.29289322) * abs_sin
    var far_ear = Float32(0.70710678) * (Float32(1.0) - Float32(0.52) * abs_sin)
    var gain_l = (far_ear if sin_az >= Float32(0.0) else near_ear) * base_amp
    var gain_r = (near_ear if sin_az >= Float32(0.0) else far_ear) * base_amp

    # 4. Pinna rear-cone & elevation spectral filtering + head-shadow HF roll-off on far ear
    var fwd_dot = max(Float32(-1.0), min(Float32(1.0), _hrtf_fin_f32(dir.dot(l_fwd), Float32(0.0))))
    var up_dot = max(Float32(-1.0), min(Float32(1.0), _hrtf_fin_f32(dir.dot(l_up), Float32(0.0))))

    var dist_norm = max(Float32(0.0), min(Float32(1.0), (dist - rd) / (md - rd)))
    var air_cutoff = Float32(20000.0) - dist_norm * Float32(11000.0)
    var pinna_mul = Float32(1.0)
    if fwd_dot < Float32(0.0):
        # Rear head/pinna shadow
        pinna_mul *= Float32(1.0) + Float32(0.55) * fwd_dot
    # Subtle elevation cue (overhead sources retain brighter pinna notch ridge than below-chin)
    pinna_mul *= Float32(1.0) + Float32(0.12) * up_dot

    var base_cutoff = min(occ_cut, max(Float32(300.0), air_cutoff * pinna_mul))
    var shadow_cut = max(Float32(300.0), base_cutoff * (Float32(1.0) - Float32(0.58) * abs_sin))
    var cut_l = shadow_cut if sin_az >= Float32(0.0) else base_cutoff
    var cut_r = base_cutoff if sin_az >= Float32(0.0) else shadow_cut

    # 5. Exact radial acoustic Doppler: f' = f * (c + v_listener_toward) / (c + v_source_away)
    var v_l_toward = _hrtf_fin_f32(l_vel.dot(dir), Float32(0.0))
    var v_s_away = _hrtf_fin_f32(e_vel.dot(dir), Float32(0.0))
    var c_num = max(Float32(35.0), SPEED_OF_SOUND + v_l_toward)
    var c_den = max(Float32(35.0), SPEED_OF_SOUND + v_s_away)
    var doppler_raw = c_num / c_den
    var doppler = max(Float32(0.25), min(Float32(4.0), doppler_raw)) if isfinite(doppler_raw) else Float32(1.0)

    var rev_send = Float32(0.06) + dist_norm * Float32(0.28)
    return HrtfSpatialTargets(
        _hrtf_fin_f32(gain_l, Float32(0.0)),
        _hrtf_fin_f32(gain_r, Float32(0.0)),
        _hrtf_fin_f32(delay_l, Float32(0.0)),
        _hrtf_fin_f32(delay_r, Float32(0.0)),
        _hrtf_fin_f32(cut_l, occ_cut),
        _hrtf_fin_f32(cut_r, occ_cut),
        doppler,
        _hrtf_fin_f32(rev_send, Float32(0.06)),
    )


# ==============================================================================
# 4. Lock-Free Compiled MixGraph, DspEffectSlot Insert Racks, Pre/Post Sends & MixSnapshot
# ==============================================================================

comptime _FX_DELAY_LEN: Int = 8192
comptime _FX_DELAY_MASK: Int = _FX_DELAY_LEN - 1


@fieldwise_init
struct MixSend(Copyable, ImplicitlyCopyable, Movable):
    """Pre-fader or post-fader bus-to-bus routing send."""
    var target_bus: Int
    var gain: Float32
    var pre_fader: Bool

    def __init__(out self):
        self.target_bus = -1
        self.gain = 0.0
        self.pre_fader = False


struct DspEffectSlot(Copyable, Movable):
    """Modular per-bus insert DSP effect slot (EQ, compressor, delay, reverb, saturator, chorus)."""
    var kind: Int
    var enabled: Bool
    var p0: Float32
    var p1: Float32
    var p2: Float32
    var p3: Float32
    var p4: Float32
    var svf_l: CytomicSVF
    var svf_r: CytomicSVF
    var env_sq: Float32
    var delay_l: List[Float32]
    var delay_r: List[Float32]
    var delay_head: Int
    var sample_rate: Float32
    var reverb: StereoReverbFDN
    var chorus: StereoChorus

    def __init__(
        out self,
        kind: Int = DSP_FX_NONE,
        p0: Float32 = 0.0,
        p1: Float32 = 0.0,
        p2: Float32 = 0.0,
        p3: Float32 = 0.0,
        p4: Float32 = 0.0,
        sample_rate: Float32 = 48000.0,
    ):
        var sr = max(Float32(8000.0), sample_rate if isfinite(sample_rate) else Float32(48000.0))
        self.kind = kind
        self.enabled = kind != DSP_FX_NONE
        self.p0 = p0
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3
        self.p4 = p4
        var fc = max(Float32(20.0), min(sr * Float32(0.45), p0 if p0 > Float32(10.0) else Float32(1000.0)))
        var q = max(Float32(0.25), min(Float32(12.0), p1 if p1 > Float32(0.1) else Float32(0.707)))
        self.svf_l = CytomicSVF(fc, q, sr)
        self.svf_r = CytomicSVF(fc, q, sr)
        self.env_sq = 0.0
        if kind == DSP_FX_DELAY:
            self.delay_l = List[Float32](length=_FX_DELAY_LEN, fill=Float32(0.0))
            self.delay_r = List[Float32](length=_FX_DELAY_LEN, fill=Float32(0.0))
        else:
            self.delay_l = List[Float32]()
            self.delay_r = List[Float32]()
        self.delay_head = 0
        self.sample_rate = sr
        self.reverb = StereoReverbFDN(
            max(Float32(0.1), min(Float32(0.94), p0 if p0 > Float32(0.05) else Float32(0.72))),
            max(Float32(0.05), min(Float32(0.95), p1 if p1 > Float32(0.01) else Float32(0.35))),
        )
        var ch_rate = p0 if (kind == DSP_FX_CHORUS and p0 > Float32(0.01)) else Float32(0.85)
        self.chorus = StereoChorus(ch_rate, sr)

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.enabled = copy.enabled
        self.p0 = copy.p0
        self.p1 = copy.p1
        self.p2 = copy.p2
        self.p3 = copy.p3
        self.p4 = copy.p4
        self.svf_l = copy.svf_l
        self.svf_r = copy.svf_r
        self.env_sq = copy.env_sq
        self.delay_l = copy.delay_l.copy()
        self.delay_r = copy.delay_r.copy()
        self.delay_head = copy.delay_head
        var sr = max(Float32(8000.0), copy.sample_rate if isfinite(copy.sample_rate) else Float32(48000.0))
        self.sample_rate = sr
        self.reverb = StereoReverbFDN(copy.reverb.feedback, copy.reverb.damp)
        self.reverb.line0 = copy.reverb.line0.copy()
        self.reverb.line1 = copy.reverb.line1.copy()
        self.reverb.line2 = copy.reverb.line2.copy()
        self.reverb.line3 = copy.reverb.line3.copy()
        self.reverb.idx0 = copy.reverb.idx0
        self.reverb.idx1 = copy.reverb.idx1
        self.reverb.idx2 = copy.reverb.idx2
        self.reverb.idx3 = copy.reverb.idx3
        self.reverb.lp0 = copy.reverb.lp0
        self.reverb.lp1 = copy.reverb.lp1
        self.reverb.lp2 = copy.reverb.lp2
        self.reverb.lp3 = copy.reverb.lp3
        var ch_rate = copy.p0 if (copy.kind == DSP_FX_CHORUS and copy.p0 > Float32(0.01)) else Float32(0.85)
        self.chorus = StereoChorus(ch_rate, sr)
        self.chorus.buf_l = copy.chorus.buf_l.copy()
        self.chorus.buf_r = copy.chorus.buf_r.copy()
        self.chorus.write_idx = copy.chorus.write_idx
        self.chorus.lfo_phase = copy.chorus.lfo_phase
        self.chorus.lfo_inc = copy.chorus.lfo_inc

    @staticmethod
    def make_eq(freq_hz: Float32, q: Float32, gain_db: Float32, band_mode: Int = 1, sr: Float32 = 48000.0) -> Self:
        return Self(DSP_FX_EQ, freq_hz, q, gain_db, Float32(band_mode), 0.0, sr)

    @staticmethod
    def make_compressor(thresh_db: Float32 = -14.0, ratio: Float32 = 4.0, attack_ms: Float32 = 6.0, release_ms: Float32 = 90.0, makeup: Float32 = 1.0, sr: Float32 = 48000.0) -> Self:
        return Self(DSP_FX_COMPRESSOR, thresh_db, ratio, attack_ms, release_ms, makeup, sr)

    @staticmethod
    def make_delay(delay_ms: Float32 = 120.0, feedback: Float32 = 0.35, wet_mix: Float32 = 0.30, sr: Float32 = 48000.0) -> Self:
        return Self(DSP_FX_DELAY, delay_ms, feedback, wet_mix, 0.0, 0.0, sr)

    @staticmethod
    def make_reverb(feedback: Float32 = 0.78, damp: Float32 = 0.32, wet_mix: Float32 = 0.28, sr: Float32 = 48000.0) -> Self:
        return Self(DSP_FX_REVERB, feedback, damp, wet_mix, 0.0, 0.0, sr)

    @staticmethod
    def make_saturator(drive: Float32 = 2.5, wet_mix: Float32 = 1.0, sr: Float32 = 48000.0) -> Self:
        return Self(DSP_FX_SATURATOR, drive, wet_mix, 0.0, 0.0, 0.0, sr)

    @staticmethod
    def make_chorus(rate_hz: Float32 = 1.2, depth_ms: Float32 = 4.0, wet_mix: Float32 = 0.35, sr: Float32 = 48000.0) -> Self:
        return Self(DSP_FX_CHORUS, rate_hz, depth_ms, wet_mix, 0.0, 0.0, sr)

    def refresh_params(mut self, sr: Float32):
        """Updates internal filter/reverb coefficients after slewing `p0`/`p1`/`p2`."""
        if self.kind == DSP_FX_EQ:
            var fc = max(Float32(20.0), min(sr * Float32(0.45), self.p0 if self.p0 > Float32(10.0) else Float32(1000.0)))
            var q = max(Float32(0.25), min(Float32(12.0), self.p1 if self.p1 > Float32(0.1) else Float32(0.707)))
            self.svf_l.set_params(fc, q, sr)
            self.svf_r.set_params(fc, q, sr)
        elif self.kind == DSP_FX_REVERB:
            self.reverb.feedback = max(Float32(0.1), min(Float32(0.94), self.p0))
            self.reverb.damp = max(Float32(0.05), min(Float32(0.95), self.p1))

    def process_block_planar(
        mut self,
        mut planar_l: List[Float32],
        mut planar_r: List[Float32],
        offset: Int,
        n_frames: Int,
        sr: Float32,
    ):
        """Vectorized SIMD4 planar `(left[N], right[N])` in-place insert DSP (zero RT allocations)."""
        if not self.enabled or self.kind == DSP_FX_NONE or n_frames <= 0:
            return
        if self.kind == DSP_FX_SATURATOR:
            var drive = max(Float32(0.25), min(Float32(12.0), self.p0))
            var wet = max(Float32(0.0), min(Float32(1.0), self.p1))
            var dry = Float32(1.0) - wet
            var zero_bias = tube_saturate(Float32(0.0), drive)
            var v_dry = SIMD[DType.float32, 4](dry)
            var v_wet = SIMD[DType.float32, 4](wet)
            var v_bias = SIMD[DType.float32, 4](zero_bias)
            var f = 0
            var n_vec = n_frames & ~3
            while f < n_vec:
                var i0 = offset + f
                var xl = SIMD[DType.float32, 4](
                    planar_l[i0], planar_l[i0 + 1], planar_l[i0 + 2], planar_l[i0 + 3]
                )
                var xr = SIMD[DType.float32, 4](
                    planar_r[i0], planar_r[i0 + 1], planar_r[i0 + 2], planar_r[i0 + 3]
                )
                var sl = SIMD[DType.float32, 4](
                    tube_saturate(xl[0], drive),
                    tube_saturate(xl[1], drive),
                    tube_saturate(xl[2], drive),
                    tube_saturate(xl[3], drive),
                )
                var sr_v = SIMD[DType.float32, 4](
                    tube_saturate(xr[0], drive),
                    tube_saturate(xr[1], drive),
                    tube_saturate(xr[2], drive),
                    tube_saturate(xr[3], drive),
                )
                var ol = xl * v_dry + (sl - v_bias) * v_wet
                var or_v = xr * v_dry + (sr_v - v_bias) * v_wet
                planar_l[i0] = ol[0]; planar_l[i0 + 1] = ol[1]; planar_l[i0 + 2] = ol[2]; planar_l[i0 + 3] = ol[3]
                planar_r[i0] = or_v[0]; planar_r[i0 + 1] = or_v[1]; planar_r[i0 + 2] = or_v[2]; planar_r[i0 + 3] = or_v[3]
                f += 4
            while f < n_frames:
                var idx = offset + f
                var xl = planar_l[idx]
                var xr = planar_r[idx]
                planar_l[idx] = xl * dry + (tube_saturate(xl, drive) - zero_bias) * wet
                planar_r[idx] = xr * dry + (tube_saturate(xr, drive) - zero_bias) * wet
                f += 1
        elif self.kind == DSP_FX_EQ:
            var gain_lin = exp(self.p2 * Float32(0.11512925465))
            var delta = gain_lin - Float32(1.0)
            if abs(delta) <= Float32(1.0e-5):
                return
            var mode = Int(self.p3)
            for f in range(n_frames):
                var idx = offset + f
                var xl = planar_l[idx]
                var xr = planar_r[idx]
                _ = self.svf_l.process(xl)
                _ = self.svf_r.process(xr)
                if mode == 0:
                    xl += delta * self.svf_l.lp
                    xr += delta * self.svf_r.lp
                elif mode == 2:
                    xl += delta * self.svf_l.hp
                    xr += delta * self.svf_r.hp
                else:
                    xl += delta * (self.svf_l.k * self.svf_l.bp)
                    xr += delta * (self.svf_r.k * self.svf_r.bp)
                planar_l[idx] = xl
                planar_r[idx] = xr
        elif self.kind == DSP_FX_COMPRESSOR:
            var thresh = self.p0
            var ratio = max(Float32(1.0), self.p1)
            var att_c = exp(Float32(-1000.0) / (max(Float32(0.5), self.p2) * sr))
            var rel_c = exp(Float32(-1000.0) / (max(Float32(5.0), self.p3) * sr))
            var makeup = max(Float32(0.0), self.p4 if self.p4 > Float32(0.0) else Float32(1.0))
            for f in range(n_frames):
                var idx = offset + f
                var xl = planar_l[idx]
                var xr = planar_r[idx]
                var p_sq = Float32(0.5) * (xl * xl + xr * xr)
                var c = att_c if p_sq > self.env_sq else rel_c
                self.env_sq = p_sq + (self.env_sq - p_sq) * c
                var cg = makeup
                if self.env_sq > Float32(1.0e-10):
                    var env_db = Float32(10.0 * log10(Float64(self.env_sq)))
                    if env_db > thresh:
                        var gr_db = (thresh - env_db) * (Float32(1.0) - Float32(1.0) / ratio)
                        cg = exp(gr_db * Float32(0.11512925465)) * makeup
                planar_l[idx] = xl * cg
                planar_r[idx] = xr * cg
        elif self.kind == DSP_FX_DELAY:
            if len(self.delay_l) < _FX_DELAY_LEN:
                return
            var d_samp = max(1, min(_FX_DELAY_LEN - 2, Int(self.p0 * Float32(0.001) * sr)))
            var fb = max(Float32(0.0), min(Float32(0.92), self.p1))
            var wet = max(Float32(0.0), min(Float32(1.0), self.p2))
            var dry = Float32(1.0) - wet * Float32(0.5)
            for f in range(n_frames):
                var idx = offset + f
                var xl = planar_l[idx]
                var xr = planar_r[idx]
                var ridx = (self.delay_head - d_samp) & _FX_DELAY_MASK
                var dl = self.delay_l[ridx]
                var dr = self.delay_r[ridx]
                self.delay_l[self.delay_head] = xl + dr * fb
                self.delay_r[self.delay_head] = xr + dl * fb
                self.delay_head = (self.delay_head + 1) & _FX_DELAY_MASK
                planar_l[idx] = xl * dry + dl * wet
                planar_r[idx] = xr * dry + dr * wet
        elif self.kind == DSP_FX_REVERB:
            var wet = max(Float32(0.0), min(Float32(1.0), self.p2))
            var dry = Float32(1.0) - wet * Float32(0.4)
            for f in range(n_frames):
                var idx = offset + f
                var xl = planar_l[idx]
                var xr = planar_r[idx]
                var rv = self.reverb.process_send(xl, xr)
                planar_l[idx] = xl * dry + rv[0] * wet
                planar_r[idx] = xr * dry + rv[1] * wet
        elif self.kind == DSP_FX_CHORUS:
            var wet = max(Float32(0.0), min(Float32(1.0), self.p2))
            var dry = Float32(1.0) - wet * Float32(0.5)
            for f in range(n_frames):
                var idx = offset + f
                var xl = planar_l[idx]
                var xr = planar_r[idx]
                var ch = self.chorus.process(xl, xr)
                planar_l[idx] = xl * dry + ch[0] * wet
                planar_r[idx] = xr * dry + ch[1] * wet


struct MixNode(Copyable, Movable):
    """Compiled bus topology node in a lock-free `MixGraph`."""
    var bus_id: Int
    var name: String
    var parent_bus: Int
    var gain: Float32
    var muted: Bool
    var effect_slots: List[DspEffectSlot]
    var sends: List[MixSend]

    def __init__(out self, bus_id: Int = 0, name: String = "", parent_bus: Int = BUS_MASTER, gain: Float32 = 1.0):
        self.bus_id = bus_id
        self.name = name
        self.parent_bus = parent_bus
        self.gain = gain
        self.muted = False
        self.effect_slots = List[DspEffectSlot]()
        self.sends = List[MixSend]()

    def add_effect(mut self, var slot: DspEffectSlot):
        if len(self.effect_slots) < MAX_BUS_FX_SLOTS:
            self.effect_slots.append(slot^)

    def add_send(mut self, target_bus: Int, gain: Float32, pre_fader: Bool = False):
        if len(self.sends) < MAX_BUS_SENDS:
            self.sends.append(MixSend(target_bus, max(Float32(0.0), gain), pre_fader))


@fieldwise_init
struct MixFxSlewTarget(Copyable, ImplicitlyCopyable, Movable):
    """Per-bus FX parameter slew target carried by a `MixSnapshot` (`p0`, `p1`, `p2`)."""
    var bus_id: Int
    var slot_idx: Int
    var p0: Float32
    var p1: Float32
    var p2: Float32


struct MixSnapshot(Copyable, Movable):
    """Named mix state snapshot applied with equal-power (`cos`/`sin`) smooth bus & FX transitions."""
    var name: String
    var bus_gains: List[Float32]
    var bus_mutes: List[Bool]
    var fx_targets: List[MixFxSlewTarget]
    var transition_sec: Float32

    def __init__(out self, name: String = "default", transition_sec: Float32 = 0.25):
        self.name = name
        self.bus_gains = List[Float32](length=DEFAULT_BUS_COUNT, fill=Float32(1.0))
        self.bus_mutes = List[Bool](length=DEFAULT_BUS_COUNT, fill=False)
        self.fx_targets = List[MixFxSlewTarget]()
        self.transition_sec = max(Float32(0.0), transition_sec if isfinite(transition_sec) else Float32(0.25))

    def set_bus(mut self, bus_id: Int, gain: Float32, muted: Bool = False):
        if bus_id < 0 or bus_id >= MAX_AUDIO_BUSES:
            return
        while len(self.bus_gains) <= bus_id:
            self.bus_gains.append(Float32(1.0))
            self.bus_mutes.append(False)
        self.bus_gains[bus_id] = max(Float32(0.0), min(Float32(4.0), gain))
        self.bus_mutes[bus_id] = muted

    def set_bus_fx_target(
        mut self, bus_id: Int, slot_idx: Int, p0: Float32, p1: Float32, p2: Float32
    ):
        """Queues a smooth equal-power FX parameter slew target on `(bus_id, slot_idx)`."""
        if bus_id < 0 or bus_id >= MAX_AUDIO_BUSES or slot_idx < 0 or slot_idx >= MAX_BUS_FX_SLOTS:
            return
        for i in range(len(self.fx_targets)):
            if self.fx_targets[i].bus_id == bus_id and self.fx_targets[i].slot_idx == slot_idx:
                self.fx_targets[i] = MixFxSlewTarget(bus_id, slot_idx, p0, p1, p2)
                return
        if len(self.fx_targets) < MAX_SNAP_FX_TARGETS:
            self.fx_targets.append(MixFxSlewTarget(bus_id, slot_idx, p0, p1, p2))


struct MixGraph(Copyable, Movable):
    """Double-bufferable compiled mixing graph carrying ordered `MixNode`s, insert racks & pre/post sends."""
    var version: UInt64
    var nodes: List[MixNode]

    def __init__(out self):
        self.version = 1
        self.nodes = List[MixNode]()

    @staticmethod
    def create_default() -> Self:
        var g = Self()
        g.nodes.append(MixNode(BUS_MASTER, "Master", -1, 1.0))
        g.nodes.append(MixNode(BUS_SFX, "SFX", BUS_MASTER, 1.0))
        g.nodes.append(MixNode(BUS_MUSIC, "Music", BUS_MASTER, 1.0))
        g.nodes.append(MixNode(BUS_VOICE, "Voice", BUS_MASTER, 1.0))
        g.nodes.append(MixNode(BUS_AMBIENCE, "Ambience", BUS_MASTER, 1.0))
        g.nodes.append(MixNode(BUS_UI, "UI", BUS_MASTER, 1.0))
        return g^

    def node_mut(mut self, bus_id: Int) -> Int:
        for i in range(len(self.nodes)):
            if self.nodes[i].bus_id == bus_id:
                return i
        return -1


def _flmix_fmt_f32(v: Float32) -> String:
    var c = v if isfinite(v) else Float32(0.0)
    var neg = c < Float32(0.0)
    var av = -c if neg else c
    var scaled = Int(av * Float32(10000.0) + Float32(0.5))
    var frac = scaled % 10000
    var fs = String(frac)
    while fs.byte_length() < 4:
        fs = "0" + fs
    return ("-" if neg else "") + String(scaled // 10000) + "." + fs


struct AudioMixPreset(Copyable, Movable):
    """Serializable `.flmix` audio mix preset covering 6-bus gains/mutes/solos, FOA/biome
    soundscape, acoustic room/portal parameters, Cycles transport/code, and per-track step-mute masks (`#063`)."""
    var name: String
    var version: Int
    var cycles_code: String
    var bpm: Float32
    var swing: Float32
    var cutoff_scale: Float32
    var bus_gains: List[Float32]
    var bus_muted: List[Bool]
    var bus_solo: List[Bool]
    var foa_binaural: Bool
    var wind: Float32
    var rain: Float32
    var biome_blend: Float32
    var portal_openness: Float32
    var room_rt60_sec: Float32
    var wet_mix: Float32
    var track_muted: List[Bool]
    var track_solo: List[Bool]
    var step_grid_steps: Int
    var track_step_mute_mask: List[UInt64]

    def __init__(out self, name: String = "default"):
        self.name = name
        self.version = 1
        self.cycles_code = String('d1 $ s "bd sn hh*4" # gain 0.85')
        self.bpm = Float32(120.0)
        self.swing = Float32(0.0)
        self.cutoff_scale = Float32(1.0)
        self.bus_gains = List[Float32](length=DEFAULT_BUS_COUNT, fill=Float32(1.0))
        self.bus_muted = List[Bool](length=DEFAULT_BUS_COUNT, fill=False)
        self.bus_solo = List[Bool](length=DEFAULT_BUS_COUNT, fill=False)
        self.foa_binaural = True
        self.wind = Float32(0.35)
        self.rain = Float32(0.20)
        self.biome_blend = Float32(0.50)
        self.portal_openness = Float32(0.85)
        self.room_rt60_sec = Float32(1.25)
        self.wet_mix = Float32(0.30)
        self.track_muted = [False]
        self.track_solo = [False]
        self.step_grid_steps = 8
        self.track_step_mute_mask = [UInt64(0)]

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.version = copy.version
        self.cycles_code = copy.cycles_code
        self.bpm = copy.bpm
        self.swing = copy.swing
        self.cutoff_scale = copy.cutoff_scale
        self.bus_gains = copy.bus_gains.copy()
        self.bus_muted = copy.bus_muted.copy()
        self.bus_solo = copy.bus_solo.copy()
        self.foa_binaural = copy.foa_binaural
        self.wind = copy.wind
        self.rain = copy.rain
        self.biome_blend = copy.biome_blend
        self.portal_openness = copy.portal_openness
        self.room_rt60_sec = copy.room_rt60_sec
        self.wet_mix = copy.wet_mix
        self.track_muted = copy.track_muted.copy()
        self.track_solo = copy.track_solo.copy()
        self.step_grid_steps = copy.step_grid_steps
        self.track_step_mute_mask = copy.track_step_mute_mask.copy()

    def to_json(self) -> String:
        """Serializes this `.flmix` preset to canonical JSON."""
        var gains_s = String("[")
        for i in range(DEFAULT_BUS_COUNT):
            if i > 0:
                gains_s += ","
            var g = self.bus_gains[i] if i < len(self.bus_gains) else Float32(1.0)
            gains_s += _flmix_fmt_f32(g)
        gains_s += "]"

        var mutes_s = String("[")
        for i in range(DEFAULT_BUS_COUNT):
            if i > 0:
                mutes_s += ","
            var m = self.bus_muted[i] if i < len(self.bus_muted) else False
            mutes_s += "true" if m else "false"
        mutes_s += "]"

        var solos_s = String("[")
        for i in range(DEFAULT_BUS_COUNT):
            if i > 0:
                solos_s += ","
            var s = self.bus_solo[i] if i < len(self.bus_solo) else False
            solos_s += "true" if s else "false"
        solos_s += "]"

        var tm_s = String("[")
        for i in range(len(self.track_muted)):
            if i > 0:
                tm_s += ","
            tm_s += "true" if self.track_muted[i] else "false"
        tm_s += "]"

        var ts_s = String("[")
        for i in range(len(self.track_solo)):
            if i > 0:
                ts_s += ","
            ts_s += "true" if self.track_solo[i] else "false"
        ts_s += "]"

        var sm_s = String("[")
        for i in range(len(self.track_step_mute_mask)):
            if i > 0:
                sm_s += ","
            sm_s += String(self.track_step_mute_mask[i])
        sm_s += "]"

        return (
            '{"format":"flmix","version":' + String(self.version)
            + ',"name":' + json_quote(self.name)
            + ',"cycles_code":' + json_quote(self.cycles_code)
            + ',"bpm":' + _flmix_fmt_f32(self.bpm)
            + ',"swing":' + _flmix_fmt_f32(self.swing)
            + ',"cutoff_scale":' + _flmix_fmt_f32(self.cutoff_scale)
            + ',"bus_gains":' + gains_s
            + ',"bus_muted":' + mutes_s
            + ',"bus_solo":' + solos_s
            + ',"foa_binaural":' + ("true" if self.foa_binaural else "false")
            + ',"wind":' + _flmix_fmt_f32(self.wind)
            + ',"rain":' + _flmix_fmt_f32(self.rain)
            + ',"biome_blend":' + _flmix_fmt_f32(self.biome_blend)
            + ',"portal_openness":' + _flmix_fmt_f32(self.portal_openness)
            + ',"room_rt60_sec":' + _flmix_fmt_f32(self.room_rt60_sec)
            + ',"wet_mix":' + _flmix_fmt_f32(self.wet_mix)
            + ',"track_muted":' + tm_s
            + ',"track_solo":' + ts_s
            + ',"step_grid_steps":' + String(self.step_grid_steps)
            + ',"track_step_mute_mask":' + sm_s
            + "}"
        )

    @staticmethod
    def from_json(text: String) -> Tuple[Bool, AudioMixPreset]:
        """Deserializes a `.flmix` JSON payload into a validated `AudioMixPreset`."""
        var out = AudioMixPreset()
        if text.byte_length() == 0:
            return (False, out^)
        var raw = text.as_bytes()
        var buf = List[UInt8](capacity=len(raw))
        for i in range(len(raw)):
            buf.append(raw[i])
        var doc = parse_json(buf)
        if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
            return (False, out^)
        var root = doc.root
        var fmt = doc.text(doc.object_get(root, "format"), "")
        if fmt.byte_length() > 0 and fmt != "flmix":
            return (False, out^)
        out.version = max(1, doc.integer(doc.object_get(root, "version"), 1))
        out.name = doc.text(doc.object_get(root, "name"), "default")
        var cc_node = doc.object_get(root, "cycles_code")
        if cc_node >= 0:
            out.cycles_code = doc.text(cc_node, out.cycles_code)
        var bpm_v = Float32(doc.number(doc.object_get(root, "bpm"), 120.0))
        out.bpm = max(Float32(30.0), min(Float32(300.0), bpm_v if isfinite(bpm_v) else Float32(120.0)))
        var sw_v = Float32(doc.number(doc.object_get(root, "swing"), 0.0))
        out.swing = max(Float32(0.0), min(Float32(0.5), sw_v if isfinite(sw_v) else Float32(0.0)))
        var ct_v = Float32(doc.number(doc.object_get(root, "cutoff_scale"), 1.0))
        out.cutoff_scale = max(Float32(0.1), min(Float32(2.0), ct_v if isfinite(ct_v) else Float32(1.0)))

        var bg_node = doc.object_get(root, "bus_gains")
        if bg_node >= 0 and doc.nodes[bg_node].kind == 4:
            for i in range(min(DEFAULT_BUS_COUNT, doc.array_size(bg_node))):
                var gv = Float32(doc.number(doc.at(bg_node, i), 1.0))
                out.bus_gains[i] = max(Float32(0.0), min(Float32(2.0), gv if isfinite(gv) else Float32(1.0)))
        var bm_node = doc.object_get(root, "bus_muted")
        if bm_node >= 0 and doc.nodes[bm_node].kind == 4:
            for i in range(min(DEFAULT_BUS_COUNT, doc.array_size(bm_node))):
                out.bus_muted[i] = doc.boolean(doc.at(bm_node, i), False)
        var bs_node = doc.object_get(root, "bus_solo")
        if bs_node >= 0 and doc.nodes[bs_node].kind == 4:
            for i in range(min(DEFAULT_BUS_COUNT, doc.array_size(bs_node))):
                out.bus_solo[i] = doc.boolean(doc.at(bs_node, i), False)

        out.foa_binaural = doc.boolean(doc.object_get(root, "foa_binaural"), True)
        var w_v = Float32(doc.number(doc.object_get(root, "wind"), 0.35))
        out.wind = max(Float32(0.0), min(Float32(1.0), w_v if isfinite(w_v) else Float32(0.35)))
        var r_v = Float32(doc.number(doc.object_get(root, "rain"), 0.20))
        out.rain = max(Float32(0.0), min(Float32(1.0), r_v if isfinite(r_v) else Float32(0.20)))
        var b_v = Float32(doc.number(doc.object_get(root, "biome_blend"), 0.50))
        out.biome_blend = max(Float32(0.0), min(Float32(1.0), b_v if isfinite(b_v) else Float32(0.50)))
        var p_v = Float32(doc.number(doc.object_get(root, "portal_openness"), 0.85))
        out.portal_openness = max(Float32(0.0), min(Float32(1.0), p_v if isfinite(p_v) else Float32(0.85)))
        var rt_v = Float32(doc.number(doc.object_get(root, "room_rt60_sec"), 1.25))
        out.room_rt60_sec = max(Float32(0.08), min(Float32(6.5), rt_v if isfinite(rt_v) else Float32(1.25)))
        var wt_v = Float32(doc.number(doc.object_get(root, "wet_mix"), 0.30))
        out.wet_mix = max(Float32(0.0), min(Float32(1.0), wt_v if isfinite(wt_v) else Float32(0.30)))

        var tm_node = doc.object_get(root, "track_muted")
        if tm_node >= 0 and doc.nodes[tm_node].kind == 4:
            out.track_muted.clear()
            for i in range(min(32, doc.array_size(tm_node))):
                out.track_muted.append(doc.boolean(doc.at(tm_node, i), False))
        var ts_node = doc.object_get(root, "track_solo")
        if ts_node >= 0 and doc.nodes[ts_node].kind == 4:
            out.track_solo.clear()
            for i in range(min(32, doc.array_size(ts_node))):
                out.track_solo.append(doc.boolean(doc.at(ts_node, i), False))
        out.step_grid_steps = max(4, min(32, doc.integer(doc.object_get(root, "step_grid_steps"), 8)))
        var sm_node = doc.object_get(root, "track_step_mute_mask")
        if sm_node >= 0 and doc.nodes[sm_node].kind == 4:
            out.track_step_mute_mask.clear()
            for i in range(min(32, doc.array_size(sm_node))):
                var iv = doc.integer(doc.at(sm_node, i), 0)
                out.track_step_mute_mask.append(UInt64(max(0, iv)))
        return (True, out^)

    def save_to_file(self, path: String) -> Bool:
        """Persists this `.flmix` preset to disk at `path`."""
        if path.byte_length() == 0:
            return False
        var txt = self.to_json() + "\n"
        var raw = txt.as_bytes()
        var buf = List[UInt8](capacity=len(raw))
        for i in range(len(raw)):
            buf.append(raw[i])
        return write_bytes(path, buf)

    @staticmethod
    def load_from_file(path: String) -> Tuple[Bool, AudioMixPreset]:
        """Reads and parses a `.flmix` preset file from `path`."""
        var raw = read_bytes(path)
        if len(raw) == 0:
            return (False, AudioMixPreset())
        var txt = String(unsafe_from_utf8=raw)
        return AudioMixPreset.from_json(txt)


@always_inline
def _simd4_mix_add_scaled_ptr(dst_addr: Int, src_addr: Int, n_floats: Int, scale: Float32):
    """SIMD4 vectorized `dst[i] += src[i] * scale` over disjoint bus buffers (zero aliasing)."""
    var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=dst_addr)
    var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=src_addr)
    var v_scale = SIMD[DType.float32, 4](scale)
    var i = 0
    var n_vec = n_floats & ~3
    while i < n_vec:
        var d = SIMD[DType.float32, 4](
            dst[unsafe_offset=i], dst[unsafe_offset=i + 1], dst[unsafe_offset=i + 2], dst[unsafe_offset=i + 3]
        )
        var s = SIMD[DType.float32, 4](
            src[unsafe_offset=i], src[unsafe_offset=i + 1], src[unsafe_offset=i + 2], src[unsafe_offset=i + 3]
        )
        var r = d + s * v_scale
        dst[unsafe_offset=i] = r[0]
        dst[unsafe_offset=i + 1] = r[1]
        dst[unsafe_offset=i + 2] = r[2]
        dst[unsafe_offset=i + 3] = r[3]
        i += 4
    while i < n_floats:
        dst[unsafe_offset=i] += src[unsafe_offset=i] * scale
        i += 1


struct AudioBus(Copyable, Movable):
    """Mix bus node in `AudioServer`'s topological post-order DAG (with modular `DspEffectSlot` racks & pre/post sends)."""
    var id: Int
    var name: String
    var parent_bus: Int  # -1 for root (Master)
    var gain: Float32
    var muted: Bool
    var paused: Bool
    var pause_exempt: Bool  # keeps playing while the global (pause-menu) pause is active
    # 3-band CytomicSVF EQ (exact flat pass-through when gains == 1.0)
    var eq_low_gain: Float32
    var eq_mid_gain: Float32
    var eq_high_gain: Float32
    var svf_low_l: CytomicSVF
    var svf_low_r: CytomicSVF
    var svf_mid_l: CytomicSVF
    var svf_mid_r: CytomicSVF
    var svf_high_l: CytomicSVF
    var svf_high_r: CytomicSVF
    # RMS Compressor
    var comp_enabled: Bool
    var comp_threshold_db: Float32
    var comp_ratio: Float32
    var comp_makeup_gain: Float32
    var comp_env_sq: Float32
    var comp_attack_coeff: Float32
    var comp_release_coeff: Float32
    # Generalized Sidechain Ducking
    var sidechain_bus: Int  # -1 = disabled
    var duck_threshold_db: Float32
    var duck_amount_db: Float32
    var duck_env: Float32
    var duck_attack_coeff: Float32
    var duck_release_coeff: Float32
    # 4 Reverb Aux Zone sends + modular MixGraph insert effect rack & pre/post-fader bus sends
    var aux_sends: Array[Float32, AUX_REVERB_ZONES]
    var effect_slots: List[DspEffectSlot]
    var sends: List[MixSend]
    # Per-quantum RMS energy (used by sidechain followers & UI meters)
    var last_rms_db: Float32
    var last_peak: Float32
    # Planar 1-quantum feedback send carry (`MAX_QUANTUM_FRAMES` per channel)
    var feedback_l: List[Float32]
    var feedback_r: List[Float32]
    var has_feedback: Bool

    def __init__(out self, id: Int, name: String, parent_bus: Int = BUS_MASTER, sample_rate: Float32 = 48000.0):
        self.id = id
        self.name = name
        self.parent_bus = parent_bus
        self.gain = 1.0
        self.muted = False
        self.paused = False
        self.pause_exempt = False
        self.eq_low_gain = 1.0
        self.eq_mid_gain = 1.0
        self.eq_high_gain = 1.0
        self.svf_low_l = CytomicSVF(220.0, 0.707, sample_rate)
        self.svf_low_r = CytomicSVF(220.0, 0.707, sample_rate)
        self.svf_mid_l = CytomicSVF(1200.0, 0.9, sample_rate)
        self.svf_mid_r = CytomicSVF(1200.0, 0.9, sample_rate)
        self.svf_high_l = CytomicSVF(4500.0, 0.707, sample_rate)
        self.svf_high_r = CytomicSVF(4500.0, 0.707, sample_rate)
        self.comp_enabled = False
        self.comp_threshold_db = -14.0
        self.comp_ratio = 3.0
        self.comp_makeup_gain = 1.0
        self.comp_env_sq = 0.0
        self.comp_attack_coeff = exp(Float32(-1000.0) / (Float32(8.0) * sample_rate))
        self.comp_release_coeff = exp(Float32(-1000.0) / (Float32(120.0) * sample_rate))
        self.sidechain_bus = -1
        self.duck_threshold_db = -32.0
        self.duck_amount_db = -9.0
        self.duck_env = 1.0
        self.duck_attack_coeff = exp(Float32(-1000.0) / (Float32(12.0) * sample_rate))
        self.duck_release_coeff = exp(Float32(-1000.0) / (Float32(220.0) * sample_rate))
        self.aux_sends = Array[Float32, AUX_REVERB_ZONES](fill=0.0)
        self.effect_slots = List[DspEffectSlot](capacity=MAX_BUS_FX_SLOTS)
        self.sends = List[MixSend](capacity=MAX_BUS_SENDS)
        self.last_rms_db = -100.0
        self.last_peak = 0.0
        self.feedback_l = List[Float32](length=MAX_QUANTUM_FRAMES, fill=0.0)
        self.feedback_r = List[Float32](length=MAX_QUANTUM_FRAMES, fill=0.0)
        self.has_feedback = False

    def set_eq_db(mut self, low_db: Float32, mid_db: Float32, high_db: Float32):
        self.eq_low_gain = exp(low_db * Float32(0.11512925465))
        self.eq_mid_gain = exp(mid_db * Float32(0.11512925465))
        self.eq_high_gain = exp(high_db * Float32(0.11512925465))

    def configure_sidechain(mut self, source_bus: Int, threshold_db: Float32 = -32.0, amount_db: Float32 = -9.0):
        self.sidechain_bus = source_bus
        self.duck_threshold_db = threshold_db
        self.duck_amount_db = min(Float32(0.0), amount_db)


# ==============================================================================
# 5. Zero-Allocation Cycle-Quantized CyclesStemNode
# ==============================================================================


def _cycles_gcd(a: Int, b: Int) -> Int:
    var x = a if a >= 0 else -a
    var y = b if b >= 0 else -b
    while y != 0:
        var t = x % y
        x = y
        y = t
    return x if x > 0 else 1


def _cycles_lcm_clamped(a: Int, b: Int, cap: Int = 64) -> Int:
    if a <= 0 or b <= 0:
        return max(1, min(cap, max(a, b)))
    var g = _cycles_gcd(a, b)
    var q = a // g
    if q > cap // max(1, b):
        return cap
    return min(cap, q * b)


def _cycles_pattern_period(pat: Pattern, root: Int, max_cycles: Int = 64) -> Int:
    """Computes the full repeating cycle period (LCM across `K_ALT`/`K_CHOOSE`/`K_FAST`/`K_ITER`
    nodes reachable from `root`), clamped to `[4, max_cycles]` (`#061`)."""
    var n_nodes = len(pat.nodes)
    if root < 0 or root >= n_nodes:
        return 4
    var visited = List[Bool](length=n_nodes, fill=False)
    var stack = List[Int]()
    stack.append(root)
    var period = 1
    while len(stack) > 0:
        var nid = stack.pop()
        if nid < 0 or nid >= n_nodes or visited[nid]:
            continue
        visited[nid] = True
        ref nd = pat.nodes[nid]
        var k = nd.kind
        if k == K_ALT or k == K_ALT_ABS or k == K_RANDCAT:
            if nd.kid_count > 1:
                period = _cycles_lcm_clamped(period, nd.kid_count, max_cycles)
        elif k == K_CHOOSE:
            if nd.d > 1:
                period = _cycles_lcm_clamped(period, nd.d, max_cycles)
        elif k == K_ITER:
            if nd.c > 1:
                period = _cycles_lcm_clamped(period, nd.c, max_cycles)
        elif k == K_FAST:
            if nd.f.num > 0 and nd.f.den > nd.f.num:
                var slow_cyc = (nd.f.den + nd.f.num - 1) // nd.f.num
                period = _cycles_lcm_clamped(period, slow_cyc, max_cycles)
        if nd.a >= 0 and nd.a < n_nodes and k != K_ATOM and k != K_SILENCE and k != K_SIGNAL and k != K_IRAND:
            stack.append(nd.a)
        if nd.b >= 0 and nd.b < n_nodes and (k == K_UNION or k == K_CHOOSE):
            stack.append(nd.b)
        if nd.kid_count > 0:
            for ki in range(nd.kid_count):
                var kidx = nd.kid_start + ki
                if kidx >= 0 and kidx < len(pat.kids):
                    stack.append(pat.kids[kidx])
    return max(4, min(max_cycles, period))


def _preload_program_samples(prog: Program, mut bank: SampleBank, max_cycles: Int = 64):
    """Preloads all WAV clips across the full repeating pattern period of every track AND
    every sample folder referenced by sound atoms in `prog` on the main thread (`#061`)."""
    for ti in range(len(prog.tracks)):
        var root = prog.tracks[ti].root
        var period = _cycles_pattern_period(prog.pat, root, max_cycles)
        for c in range(period):
            var evs = prog.pat.query_node(root, Frac.of(c), Frac.of(c + 1))
            bank.preload_events(evs)
    var seen_folders = List[String]()
    for ai in range(len(prog.pat.atoms)):
        ref atom = prog.pat.atoms[ai]
        var cand = String("")
        if atom.has_sound and atom.sound.byte_length() > 0:
            cand = atom.sound
        elif atom.raw and atom.word.byte_length() > 0:
            cand = atom.word
        if cand.byte_length() == 0:
            continue
        var folder_name = cand
        var cb = cand.as_bytes()
        for ci in range(len(cb)):
            if cb[ci] == 58:  # ':'
                folder_name = String(cand[byte=0:ci])
                break
        if folder_name.byte_length() == 0:
            continue
        var dup = False
        for si in range(len(seen_folders)):
            if seen_folders[si] == folder_name:
                dup = True
                break
        if dup:
            continue
        seen_folders.append(folder_name)
        var fpath = bank.root + "/" + folder_name
        if len(list_directory(fpath)) == 0:
            continue
        var fi = bank.folder(folder_name)
        if fi >= 0 and fi < len(bank.folders):
            var n_files = min(64, len(bank.folders[fi].files))
            for fidx in range(n_files):
                _ = bank.clip(folder_name, fidx)


struct CyclesStemNode(Movable):
    """Dual-engine cycle-quantized crossfading live-coded `CyclesEngine` music stem.
    Preserves `SampleBank` and custom `SynthDef`s cleanly across transitions without
    whole-engine swaps or mutating the active RT engine after `active_idx` flips (`#061`)."""
    var active: Bool
    var bus_id: Int
    var gain: Float32
    var engine_a: CyclesEngine
    var engine_b: CyclesEngine
    var active_idx: Int  # 0 = engine_a active / engine_b staging, 1 = engine_b active / engine_a staging (#055/#061)
    var has_pending_transition: Bool
    var crossfading: Bool
    var transition_start_cycle: Int
    var crossfade_frames_total: Int
    var crossfade_frames_done: Int
    var scratch_a: List[Float32]
    var scratch_b: List[Float32]
    var track_mute_mask: UInt64
    var step_grid_steps: Int
    var track_step_mute_mask: List[UInt64]
    var rt_bank_swaps: Int

    def __init__(out self, sample_rate: Int = 48000, bus_id: Int = BUS_MUSIC):
        self.active = False
        self.bus_id = bus_id
        self.gain = 0.85
        self.engine_a = CyclesEngine(sample_rate)
        self.engine_b = CyclesEngine(sample_rate)
        self.engine_a.rt_noalloc = True
        self.engine_b.rt_noalloc = True
        self.active_idx = 0
        self.has_pending_transition = False
        self.crossfading = False
        self.transition_start_cycle = 0
        self.crossfade_frames_total = sample_rate
        self.crossfade_frames_done = 0
        self.scratch_a = List[Float32](length=MAX_QUANTUM_FRAMES * 2, fill=0.0)
        self.scratch_b = List[Float32](length=MAX_QUANTUM_FRAMES * 2, fill=0.0)
        self.track_mute_mask = ~UInt64(0)
        self.step_grid_steps = 8
        self.track_step_mute_mask = List[UInt64](length=32, fill=UInt64(0))
        self.rt_bank_swaps = 0

    @always_inline
    def active_engine_ptr(mut self) -> Pointer[CyclesEngine, MutAnyOrigin]:
        """Returns a mutable pointer to the currently active double-buffered `CyclesEngine` (`#055`)."""
        return self._active_engine_ptr()

    @always_inline
    def _active_engine_ptr(mut self) -> Pointer[CyclesEngine, MutAnyOrigin]:
        return Pointer[CyclesEngine, MutAnyOrigin](
            unsafe_from_address=Int(Pointer(to=self.engine_a)) if self.active_idx == 0 else Int(Pointer(to=self.engine_b))
        )

    @always_inline
    def _staging_engine_ptr(mut self) -> Pointer[CyclesEngine, MutAnyOrigin]:
        return Pointer[CyclesEngine, MutAnyOrigin](
            unsafe_from_address=Int(Pointer(to=self.engine_b)) if self.active_idx == 0 else Int(Pointer(to=self.engine_a))
        )

    def set_track_mute_mask(mut self, mask: UInt64):
        """Updates per-track audibility bitmask instantaneously on both `engine_a` and `engine_b` (`#063`)."""
        self.track_mute_mask = mask
        self.engine_a.set_track_mute_mask(mask)
        self.engine_b.set_track_mute_mask(mask)

    def set_track_step_mute_mask(mut self, track_idx: Int, mask: UInt64, num_steps: Int = -1):
        """Updates non-destructive per-track step-mute bitmask instantaneously on both engines (`#063`)."""
        if num_steps > 0:
            self.step_grid_steps = max(4, min(32, num_steps))
        if track_idx >= 0 and track_idx < len(self.track_step_mute_mask):
            self.track_step_mute_mask[track_idx] = mask
        self.engine_a.set_track_step_mute_mask(track_idx, mask, self.step_grid_steps)
        self.engine_b.set_track_step_mute_mask(track_idx, mask, self.step_grid_steps)

    def _sync_bank_and_defs_a_to_b(mut self):
        """Direction-safe bank/synthdef sync: ONLY populates the INACTIVE staging engine,
        NEVER overwriting live `engine_b` when `active_idx == 1` (`#061`)."""
        ref src_eng = self._active_engine_ptr()[unsafe_offset=0]
        ref dst_eng = self._staging_engine_ptr()[unsafe_offset=0]
        for i in range(len(src_eng.synthdefs)):
            _ = dst_eng.register_synthdef(src_eng.synthdefs[i].copy())
        if len(dst_eng.bank.clips) < len(src_eng.bank.clips):
            dst_eng.bank.root = src_eng.bank.root
            dst_eng.bank.folders.clear()
            for i in range(len(src_eng.bank.folders)):
                dst_eng.bank.folders.append(src_eng.bank.folders[i].copy())
            dst_eng.bank.clips.clear()
            for i in range(len(src_eng.bank.clips)):
                dst_eng.bank.clips.append(src_eng.bank.clips[i].copy())

    def load_pattern(mut self, code: String) -> Bool:
        var prog = run_program(code)
        if len(prog.errors) > 0:
            return False
        if self.active:
            # Never overwrite the currently live engine; stage onto the inactive engine & swap cleanly (`#061`).
            ref stg_eng = self._staging_engine_ptr()[unsafe_offset=0]
            _preload_program_samples(prog, stg_eng.bank)
            if not stg_eng.load_program(prog^):
                return False
            self.active_idx = 1 - self.active_idx
            self.has_pending_transition = False
            self.crossfading = False
            return True
        _preload_program_samples(prog, self.engine_a.bank)
        if not self.engine_a.load_program(prog^):
            return False
        self.active_idx = 0
        self._sync_bank_and_defs_a_to_b()
        self.active = True
        self.has_pending_transition = False
        self.crossfading = False
        return True

    def queue_quantized_transition_program_swap(
        mut self,
        mut prog: Program,
        crossfade_cycles: Float32 = 1.0,
    ) -> Bool:
        """Installs a pre-parsed `Program` into the inactive double-buffered `CyclesEngine` slot via
        move-swap so the previous `Program` is returned in `prog` for main-thread reclamation (`#055`)."""
        if len(prog.errors) > 0:
            return False
        ref act_eng = self._active_engine_ptr()[unsafe_offset=0]
        ref stg_eng = self._staging_engine_ptr()[unsafe_offset=0]
        if not self.active:
            if prog.cps_set:
                act_eng.set_cps(prog.cps)
            for i in range(len(prog.synthdefs)):
                _ = act_eng.register_synthdef(prog.synthdefs[i].copy())
            swap(act_eng.program, prog)
            self.active = True
            self.has_pending_transition = False
            self.crossfading = False
            return True
        if prog.cps_set:
            stg_eng.set_cps(prog.cps)
        for i in range(len(prog.synthdefs)):
            _ = stg_eng.register_synthdef(prog.synthdefs[i].copy())
        swap(stg_eng.program, prog)
        stg_eng.voices.clear()
        var now_f = act_eng.now().to_float()
        self.transition_start_cycle = Int(floor(now_f)) + 1
        var sec_per_cycle = Float32(1.0 / max(0.05, act_eng.cps))
        self.crossfade_frames_total = max(
            64,
            Int(max(Float32(0.125), crossfade_cycles) * sec_per_cycle * Float32(act_eng.sample_rate)),
        )
        self.crossfade_frames_done = 0
        self.has_pending_transition = True
        self.crossfading = False
        return True

    def queue_quantized_transition_program(
        mut self, var prog: Program, crossfade_cycles: Float32 = 1.0
    ) -> Bool:
        """Queues a pre-parsed `Program` on `engine_b` to crossfade strictly on the next integer cycle boundary."""
        if len(prog.errors) > 0:
            return False
        return self.queue_quantized_transition_program_swap(prog, crossfade_cycles)

    def queue_quantized_transition(mut self, code: String, crossfade_cycles: Float32 = 1.0) -> Bool:
        """Parses and queues `code` on `engine_b` (call from non-RT thread)."""
        return self.queue_quantized_transition_program(run_program(code), crossfade_cycles)

    def sync_phase_cycles(mut self, target_cycle: Float64, cps: Float32 = -1.0):
        """Phase-locks `CyclesStemNode` onto an external `MusicDirector` beat/bar cycle position."""
        var c = target_cycle if isfinite(target_cycle) else Float64(0.0)
        var f_cyc = Frac(Int(c * 10000.0 + 0.5), 10000)
        ref act_eng = self._active_engine_ptr()[unsafe_offset=0]
        ref stg_eng = self._staging_engine_ptr()[unsafe_offset=0]
        act_eng.base_cycle = f_cyc
        act_eng.frames_since = 0
        if isfinite(cps) and cps > Float32(0.01):
            act_eng.set_cps(Float64(cps))
        if self.crossfading:
            stg_eng.base_cycle = f_cyc
            stg_eng.frames_since = 0
            if isfinite(cps) and cps > Float32(0.01):
                stg_eng.set_cps(Float64(cps))

    def swap_staging_bank(mut self, mut prepared_bank: SampleBank) -> Bool:
        """RT-safe O(1) move-swap of a main-thread-prepared `SampleBank` strictly into the
        INACTIVE staging engine (`_staging_engine_ptr()` when active, `_active_engine_ptr()` when
        inactive). Performs ZERO heap allocations and ZERO frees on the RT thread; the previous
        bank is returned in `prepared_bank` for main-thread retirement via `_retire_ptr` (`#055`/`#061`)."""
        if len(prepared_bank.clips) == 0 and len(prepared_bank.folders) == 0:
            return False
        if not self.active:
            ref act_eng = self._active_engine_ptr()[unsafe_offset=0]
            act_eng.swap_bank(prepared_bank)
        else:
            ref stg_eng = self._staging_engine_ptr()[unsafe_offset=0]
            stg_eng.swap_bank(prepared_bank)
        self.rt_bank_swaps += 1
        return True

    def queue_quantized_transition_swap(
        mut self,
        mut prog: Program,
        mut prepared_bank: SampleBank,
        has_bank: Bool,
        mut prepared_synthdefs: List[SynthDef],
        has_synthdefs: Bool,
        crossfade_cycles: Float32 = 1.0,
    ) -> Bool:
        """Zero-RT-alloc transition installer: O(1) move-swaps main-thread-prepared `Program`,
        `SampleBank`, and `SynthDef` table strictly into the INACTIVE staging engine slot so the
        previous `Program`/`SampleBank`/`SynthDef`s are returned in-place for main-thread
        reclamation via `_retire_ptr` (`#055`/`#061`)."""
        if len(prog.errors) > 0:
            return False
        ref act_eng = self._active_engine_ptr()[unsafe_offset=0]
        ref stg_eng = self._staging_engine_ptr()[unsafe_offset=0]
        if not self.active:
            if has_bank:
                _ = self.swap_staging_bank(prepared_bank)
            if has_synthdefs:
                act_eng.swap_synthdefs(prepared_synthdefs)
            if prog.cps_set:
                act_eng.set_cps(prog.cps)
            swap(act_eng.program, prog)
            self.active = True
            self.has_pending_transition = False
            self.crossfading = False
            return True
        if has_bank:
            _ = self.swap_staging_bank(prepared_bank)
        if has_synthdefs:
            stg_eng.swap_synthdefs(prepared_synthdefs)
        if prog.cps_set:
            stg_eng.set_cps(prog.cps)
        swap(stg_eng.program, prog)
        stg_eng.voices.clear()
        var now_f = act_eng.now().to_float()
        self.transition_start_cycle = Int(floor(now_f)) + 1
        var sec_per_cycle = Float32(1.0 / max(0.05, act_eng.cps))
        self.crossfade_frames_total = max(
            64,
            Int(max(Float32(0.125), crossfade_cycles) * sec_per_cycle * Float32(act_eng.sample_rate)),
        )
        self.crossfade_frames_done = 0
        self.has_pending_transition = True
        self.crossfading = False
        return True

    def merge_preloaded_bank(mut self, preloaded: SampleBank):
        """Non-RT helper: merges off-thread preloaded `Clip`s strictly into the INACTIVE staging
        engine's `SampleBank` (NEVER overwriting the live RT engine). On the audio RT thread,
        `AudioServer` prepares & merges banks on the main thread and calls zero-alloc
        `swap_staging_bank` instead (`#055`/`#061`)."""
        if len(preloaded.clips) == 0:
            return
        if not self.active and len(self.engine_a.bank.clips) == 0 and len(self.engine_b.bank.clips) == 0:
            self.engine_a.bank.merge_from(preloaded)
            self._sync_bank_and_defs_a_to_b()
            return
        ref stg_eng = self._staging_engine_ptr()[unsafe_offset=0]
        stg_eng.bank.merge_from(preloaded)

    def mix_into_bus_planar(
        mut self,
        mut dst_l: List[Float32],
        mut dst_r: List[Float32],
        dst_off: Int,
        frames: Int,
    ):
        """Renders this double-buffered `CyclesStemNode` directly into planar `CompiledMixGraph` `(dst_l, dst_r)`
        with SIMD4 accumulation and zero-alloc `active_idx` pointer flip on crossfade completion (`#055`)."""
        if not self.active or frames <= 0:
            return
        ref act_eng = self._active_engine_ptr()[unsafe_offset=0]
        ref stg_eng = self._staging_engine_ptr()[unsafe_offset=0]
        if self.has_pending_transition and not self.crossfading:
            var cur_cyc = act_eng.now().to_float()
            if cur_cyc >= Float64(self.transition_start_cycle):
                stg_eng.base_cycle = act_eng.now()
                stg_eng.frames_since = 0
                self.crossfading = True
                self.has_pending_transition = False
                self.crossfade_frames_done = 0

        act_eng.render_into(frames, self.scratch_a)
        if not self.crossfading:
            var g4 = SIMD[DType.float32, 4](self.gain)
            var n4 = frames & ~3
            var f = 0
            while f < n4:
                var sl = SIMD[DType.float32, 4](
                    self.scratch_a[f * 2], self.scratch_a[(f + 1) * 2],
                    self.scratch_a[(f + 2) * 2], self.scratch_a[(f + 3) * 2],
                ) * g4
                var sr = SIMD[DType.float32, 4](
                    self.scratch_a[f * 2 + 1], self.scratch_a[(f + 1) * 2 + 1],
                    self.scratch_a[(f + 2) * 2 + 1], self.scratch_a[(f + 3) * 2 + 1],
                ) * g4
                var o = dst_off + f
                dst_l[o] += sl[0]; dst_l[o + 1] += sl[1]; dst_l[o + 2] += sl[2]; dst_l[o + 3] += sl[3]
                dst_r[o] += sr[0]; dst_r[o + 1] += sr[1]; dst_r[o + 2] += sr[2]; dst_r[o + 3] += sr[3]
                f += 4
            var g = self.gain
            while f < frames:
                dst_l[dst_off + f] += self.scratch_a[f * 2] * g
                dst_r[dst_off + f] += self.scratch_a[f * 2 + 1] * g
                f += 1
            return

        stg_eng.render_into(frames, self.scratch_b)
        var total = max(1, self.crossfade_frames_total)
        var g = self.gain
        for f in range(frames):
            var t = min(Float32(1.0), Float32(self.crossfade_frames_done) / Float32(total))
            var angle = t * (DSP_PI * Float32(0.5))
            var wa = cos(angle) * g
            var wb = sin(angle) * g
            dst_l[dst_off + f] += self.scratch_a[f * 2] * wa + self.scratch_b[f * 2] * wb
            dst_r[dst_off + f] += self.scratch_a[f * 2 + 1] * wa + self.scratch_b[f * 2 + 1] * wb
            if self.crossfade_frames_done < total:
                self.crossfade_frames_done += 1

        if self.crossfade_frames_done >= total:
            # Lock-free / zero-allocation double-buffer pointer flip (`#061`)
            self.active_idx = 1 - self.active_idx
            self.crossfading = False


def _mix_pcm_stream_ring_planar(
    ring: PcmStreamRing,
    mut dst_l: List[Float32],
    mut dst_r: List[Float32],
    dst_off: Int,
    frames: Int,
    gain: Float32,
):
    """Zero-alloc planar mix directly from a lock-free `PcmStreamRing` into `CompiledMixGraph`
    planar `(dst_l[dst_off..], dst_r[dst_off..])`, eliminating `scratch_interleaved_lr` (`#055`)."""
    if ring.base == 0 or frames <= 0:
        return
    var r = Int(ring._ctr(64)[unsafe_offset=0].load())
    var w = Int(ring._ctr(0)[unsafe_offset=0].load())
    var n = min(frames, max(0, w - r))
    var mask = ring.capacity - 1
    var d = ring._data()
    for i in range(n):
        var slot = ((r + i) & mask) * 2
        dst_l[dst_off + i] += d.unsafe_offset(slot).unsafe_load() * gain
        dst_r[dst_off + i] += d.unsafe_offset(slot + 1).unsafe_load() * gain
    ring._ctr(64)[unsafe_offset=0].store(Int64(r + n))
    if n < frames:
        _ = ring._ctr(128)[unsafe_offset=0].fetch_add(Int64(frames - n))


# ==============================================================================
# 6. Heap-Pinned Non-Moving `AudioRtEngine` Core & Race-Free `AudioServer`
# ==============================================================================

comptime _TELEM_QUANTUMS: Int = 0
comptime _TELEM_STOLEN: Int = 8
comptime _TELEM_LOGICAL: Int = 16
comptime _TELEM_PHYSICAL: Int = 24
comptime _TELEM_MOMENTARY_LUFS: Int = 32
comptime _TELEM_INTEGRATED_LUFS: Int = 40
comptime _TELEM_MUSIC_DUCK_ENV: Int = 48
comptime _TELEM_BACKEND: Int = 56
comptime _TELEM_RECONNECTS: Int = 64
comptime _TELEM_FAULT_INJECT: Int = 72
comptime _TELEM_STREAM_UNDERRUNS: Int = 80
comptime _TELEM_DEVICE_LOST: Int = 88
comptime _TELEM_RECONNECT_STATE: Int = 96
comptime _TELEM_BPM_PHASE: Int = 104
comptime _TELEM_CYCLE_PHASE: Int = 112
comptime _TELEM_BEAT_PULSE: Int = 120
comptime _TELEM_BAR_INDEX: Int = 128
comptime _TELEM_KICK_ENV: Int = 136
comptime _TELEM_SNARE_ENV: Int = 144
comptime _TELEM_HAT_ENV: Int = 152
comptime _TELEM_SUB_BAND: Int = 160
comptime _TELEM_MID_BAND: Int = 168
comptime _TELEM_HIGH_BAND: Int = 176
comptime _TELEM_RMS_LEVEL: Int = 184
comptime _TELEM_PEAK_LEVEL: Int = 192
comptime _TELEM_ACTIVE_RT60: Int = 200
comptime _TELEM_RT_SAMPLE_FRAME: Int = 208
comptime _TELEM_SAMPLE_RATE: Int = 216
comptime _TELEM_TRUE_PEAK_DBTP: Int = 224
comptime _TELEM_SPECTRAL_CENTROID: Int = 232
comptime _TELEM_BAND0: Int = 240  # 8 x 8B = 64B (240..296)
comptime _TELEM_BUS_PEAK0: Int = 304  # 6 x 8B = 48B (304..344)
comptime _TELEM_BUS_RMS0: Int = 352   # 6 x 8B = 48B (352..392)
comptime _TELEM_REVERB_FB0: Int = 400    # 4 x 8B (400..424)
comptime _TELEM_REVERB_DAMP0: Int = 432  # 4 x 8B (432..456)
comptime _TELEM_REVERB_WET0: Int = 464   # 4 x 8B (464..488)
comptime _TELEM_SWING: Int = 496
comptime _TELEM_PORTAL_OPENNESS: Int = 504
comptime _TELEM_CONVOLVER_WET: Int = 512
comptime _TELEM_MIX_GRAPH_VERSION: Int = 520
comptime _TELEM_TOPO_HAS_CYCLE: Int = 528
comptime _TELEM_TOPO_CYCLE_COUNT: Int = 536
comptime _TELEM_SLAB_BYTES: Int = 1024

# Atomic VoiceLivenessMask slab: 512 slots * 8B = 4096 bytes.
# Each Int64 packs: (active_bit << 32) | UInt64(generation)
comptime _LIVENESS_SLAB_BYTES: Int = MAX_LOGICAL_EMITTERS * 8


@fieldwise_init
struct AudioClockSnapshot(Copyable, ImplicitlyCopyable, Movable):
    """Atomic snapshot of `AudioServer`'s sample-accurate RT clock."""
    var rt_sample_frame: Int64
    var sample_rate: Int
    var time_seconds: Float64

    def __init__(out self, rt_sample_frame: Int64 = 0, sample_rate: Int = 48000):
        self.rt_sample_frame = rt_sample_frame
        self.sample_rate = max(8000, sample_rate)
        self.time_seconds = Float64(rt_sample_frame) / Float64(self.sample_rate)


@fieldwise_init
struct AudioReactiveTelemetry(Copyable, Movable):
    """Lock-free beat-sync, 8-band FFT spectrum, per-bus meter, drum envelope & loudness snapshot
    for shaders, particles, gameplay, Studio `AudioDeckPanel`, and TweakPanel UI."""
    var bpm_phase: Float32
    var cycle_phase: Float32
    var beat_pulse: Float32
    var bar_index: Int
    var kick_env: Float32
    var snare_env: Float32
    var hat_env: Float32
    var sub_band: Float32
    var mid_band: Float32
    var high_band: Float32
    var rms_level: Float32
    var peak_level: Float32
    var momentary_lufs: Float32
    var integrated_lufs: Float32
    var active_rt60_sec: Float32
    var rt_sample_frame: Int64
    var true_peak_dbtp: Float32
    var spectral_centroid_hz: Float32
    var band_energies: Array[Float32, 8]
    var bus_peaks: Array[Float32, DEFAULT_BUS_COUNT]
    var bus_rms_db: Array[Float32, DEFAULT_BUS_COUNT]

    def __init__(out self):
        self.bpm_phase = 0.0
        self.cycle_phase = 0.0
        self.beat_pulse = 0.0
        self.bar_index = 0
        self.kick_env = 0.0
        self.snare_env = 0.0
        self.hat_env = 0.0
        self.sub_band = 0.0
        self.mid_band = 0.0
        self.high_band = 0.0
        self.rms_level = 0.0
        self.peak_level = 0.0
        self.momentary_lufs = -100.0
        self.integrated_lufs = -100.0
        self.active_rt60_sec = 0.18
        self.rt_sample_frame = 0
        self.true_peak_dbtp = -100.0
        self.spectral_centroid_hz = 0.0
        self.band_energies = Array[Float32, 8](fill=Float32(0.0))
        self.bus_peaks = Array[Float32, DEFAULT_BUS_COUNT](fill=Float32(0.0))
        self.bus_rms_db = Array[Float32, DEFAULT_BUS_COUNT](fill=Float32(-100.0))

comptime _RECONNECT_IDLE: Int64 = 0
comptime _RECONNECT_REQUESTED: Int64 = 1
comptime _RECONNECT_READY: Int64 = 2


comptime _RETIRE_RAW_PTR: UInt32 = 1
comptime _RETIRE_BOX_CLIP: UInt32 = 2
comptime _RETIRE_BOX_BUS: UInt32 = 3
comptime _RETIRE_BOX_STEM: UInt32 = 4
comptime _RETIRE_BOX_TRANSITION: UInt32 = 5
comptime _RETIRE_BOX_ATTEN: UInt32 = 6
comptime _RETIRE_BOX_CONV_IR: UInt32 = 7
comptime _RETIRE_BOX_NUPOLA_IR: UInt32 = 8
comptime _RETIRE_BOX_MIX_GRAPH: UInt32 = 9
comptime _RETIRE_BOX_MIX_SNAPSHOT: UInt32 = 10
comptime _RETIRE_BOX_FX_SLOT: UInt32 = 11
comptime _RETIRE_BOX_FOLEY_ASSET: UInt32 = 12
comptime _RETIRE_BOX_FOA_NUPOLA_IR: UInt32 = 13
comptime _RETIRE_BOX_STEM_BANK: UInt32 = 14


struct _StemTransitionPayload(Movable):
    var program: Program
    var preloaded_bank: SampleBank
    var has_bank: Bool
    var synthdefs: List[SynthDef]
    var has_synthdefs: Bool
    var crossfade_cycles: Float32

    def __init__(
        out self,
        var program: Program,
        var preloaded_bank: SampleBank,
        has_bank: Bool,
        var synthdefs: List[SynthDef],
        has_synthdefs: Bool,
        crossfade_cycles: Float32,
    ):
        self.program = program^
        self.preloaded_bank = preloaded_bank^
        self.has_bank = has_bank
        self.synthdefs = synthdefs^
        self.has_synthdefs = has_synthdefs
        self.crossfade_cycles = crossfade_cycles

    def take_program(deinit self) -> Program:
        return self.program^


def _heap_box_alloc[
    T: Movable & Deinitable
](var val: T) -> Pointer[T, MutAnyOrigin]:
    var nbytes = max(64, size_of[T]())
    var raw = audio_heap_calloc(nbytes)
    var p = Pointer[T, MutAnyOrigin](unsafe_from_address=raw)
    __get_address_as_uninit_lvalue(p._mlir_value) = val^
    return p


def _heap_box_take_nofree[T: Movable & Deinitable](
    p: Pointer[T, MutAnyOrigin]
) -> T:
    """Moves `T` out of a heap box WITHOUT calling `free()`; caller must retire `Int(p)` to main thread."""
    var owned = __get_address_as_owned_value(p._mlir_value)
    return owned^


def _heap_box_put[T: Movable & Deinitable](
    p: Pointer[T, MutAnyOrigin], var val: T
):
    """Places a retired `T` into an already-emptied heap box for main-thread destruction + `free()`."""
    __get_address_as_uninit_lvalue(p._mlir_value) = val^


def _heap_box_free[T: Movable & Deinitable](p: Pointer[T, MutAnyOrigin]):
    var addr = Int(p)
    if addr != 0:
        var owned = __get_address_as_owned_value(p._mlir_value)
        _ = owned^
        audio_heap_free(addr)


@always_inline
def _pack_ptr_into_cmd(mut cmd: AudioCmd, addr: Int):
    var u = UInt64(addr)
    cmd.p0 = bitcast[DType.float32](UInt32(u & 0xFFFFFFFF))
    cmd.p1 = bitcast[DType.float32](UInt32((u >> 32) & 0xFFFFFFFF))


@always_inline
def _unpack_ptr_from_cmd(cmd: AudioCmd) -> Int:
    var lo = UInt64(bitcast[DType.uint32](cmd.p0))
    var hi = UInt64(bitcast[DType.uint32](cmd.p1))
    return Int(lo | (hi << 32))


def _try_elevate_rt_thread():
    """Best-effort real-time thread priority (`SCHED_FIFO` -> `SCHED_RR` on Linux);
    silently ignored if unprivileged (`EPERM`) or on non-Linux targets."""
    comptime if CompilationTarget.is_linux():
        var tid = external_call["pthread_self", UInt64]()
        var prio = Int32(10)
        # Linux SCHED_FIFO = 1, SCHED_RR = 2; struct sched_param is a single int32.
        var rc = external_call["pthread_setschedparam", Int32](
            tid, Int32(1), Pointer(to=prio)
        )
        if rc != 0:
            _ = external_call["pthread_setschedparam", Int32](
                tid, Int32(2), Pointer(to=prio)
            )
        _ = prio
    else:
        pass


def _audio_rt_thread_entry(rt_engine_addr: Int) abi("C") -> Int:
    _try_elevate_rt_thread()
    ref rt = Pointer[AudioRtEngine, MutAnyOrigin](
        unsafe_from_address=rt_engine_addr
    )[unsafe_offset=0]
    rt._rt_thread_loop()
    return 0


def _audio_recovery_thread_entry(rt_engine_addr: Int) abi("C") -> Int:
    ref rt = Pointer[AudioRtEngine, MutAnyOrigin](
        unsafe_from_address=rt_engine_addr
    )[unsafe_offset=0]
    rt._recovery_thread_loop()
    return 0


struct CompiledMixGraph(Copyable, Movable):
    """Double-buffered compiled planar SIMD4/SIMD8 mix graph executor (`#55`).
    Stores per-bus planar `(left[N], right[N])` bus banks (`max_buses * MAX_QUANTUM_FRAMES`),
    compiled topological execution order, and per-bus slew targets so `ACMD_SWAP_MIX_GRAPH`
    flips buffers cleanly without RT allocations."""
    var version: UInt64
    var bus_count: Int
    var max_buses: Int
    var order: List[Int]
    var target_gains: List[Float32]
    var muted: List[Bool]
    var bus_planar_l: List[Float32]
    var bus_planar_r: List[Float32]

    def __init__(out self, max_buses: Int = MAX_AUDIO_BUSES):
        var mb = max(1, max_buses)
        self.version = UInt64(1)
        self.bus_count = min(mb, 6)
        self.max_buses = mb
        self.order = List[Int](capacity=mb)
        self.target_gains = List[Float32](length=mb, fill=Float32(1.0))
        self.muted = List[Bool](length=mb, fill=False)
        self.bus_planar_l = List[Float32](length=mb * MAX_QUANTUM_FRAMES, fill=Float32(0.0))
        self.bus_planar_r = List[Float32](length=mb * MAX_QUANTUM_FRAMES, fill=Float32(0.0))

    def __init__(out self, *, copy: Self):
        self.version = copy.version
        self.bus_count = copy.bus_count
        self.max_buses = copy.max_buses
        self.order = copy.order.copy()
        self.target_gains = copy.target_gains.copy()
        self.muted = copy.muted.copy()
        self.bus_planar_l = copy.bus_planar_l.copy()
        self.bus_planar_r = copy.bus_planar_r.copy()

    @always_inline
    def bus_offset(self, bus_id: Int) -> Int:
        var b = max(0, min(self.max_buses - 1, bus_id))
        return b * MAX_QUANTUM_FRAMES

    @always_inline
    def clear_bus(mut self, bus_id: Int, n_frames: Int):
        var off = self.bus_offset(bus_id)
        for f in range(n_frames):
            self.bus_planar_l[off + f] = Float32(0.0)
            self.bus_planar_r[off + f] = Float32(0.0)

    @always_inline
    def meter_bus_planar(self, bus_id: Int, n_frames: Int) -> Tuple[Float32, Float32]:
        """Pure-planar SIMD4 `(sum_sq, peak)` bus meter (zero interleaving roundtrips)."""
        var off = self.bus_offset(bus_id)
        var sum_sq_v = SIMD[DType.float32, 4](0.0)
        var peak_v = SIMD[DType.float32, 4](0.0)
        var f = 0
        var n_vec = n_frames & ~3
        while f < n_vec:
            var xl = SIMD[DType.float32, 4](
                self.bus_planar_l[off + f],
                self.bus_planar_l[off + f + 1],
                self.bus_planar_l[off + f + 2],
                self.bus_planar_l[off + f + 3],
            )
            var xr = SIMD[DType.float32, 4](
                self.bus_planar_r[off + f],
                self.bus_planar_r[off + f + 1],
                self.bus_planar_r[off + f + 2],
                self.bus_planar_r[off + f + 3],
            )
            sum_sq_v += SIMD[DType.float32, 4](0.5) * (xl * xl + xr * xr)
            peak_v = max(peak_v, max(abs(xl), abs(xr)))
            f += 4
        var sum_sq = sum_sq_v.reduce_add()
        var peak = max(max(peak_v[0], peak_v[1]), max(peak_v[2], peak_v[3]))
        while f < n_frames:
            var xl = self.bus_planar_l[off + f]
            var xr = self.bus_planar_r[off + f]
            sum_sq += Float32(0.5) * (xl * xl + xr * xr)
            peak = max(peak, max(abs(xl), abs(xr)))
            f += 1
        return (sum_sq, peak)


@always_inline
def _simd4_planar_gain_ramp_inplace_and_meter(
    mut planar_l: List[Float32],
    mut planar_r: List[Float32],
    offset: Int,
    n_frames: Int,
    g_start: Float32,
    g_end: Float32,
) -> Tuple[Float32, Float32]:
    """Pure-planar SIMD4 linear gain slew `[g_start -> g_end]` + `(sum_sq, peak)` meter in-place
    directly on `CompiledMixGraph.(bus_planar_l, bus_planar_r)` (zero interleave/deinterleave)."""
    var inv_n = Float32(1.0) / Float32(max(1, n_frames))
    var dg = (g_end - g_start) * inv_n
    var sum_sq_v = SIMD[DType.float32, 4](0.0)
    var peak_v = SIMD[DType.float32, 4](0.0)
    var f = 0
    var n_vec = n_frames & ~3
    while f < n_vec:
        var o = offset + f
        var xl = SIMD[DType.float32, 4](
            planar_l[o + 0], planar_l[o + 1], planar_l[o + 2], planar_l[o + 3]
        )
        var xr = SIMD[DType.float32, 4](
            planar_r[o + 0], planar_r[o + 1], planar_r[o + 2], planar_r[o + 3]
        )
        var gv = SIMD[DType.float32, 4](
            g_start + dg * Float32(f),
            g_start + dg * Float32(f + 1),
            g_start + dg * Float32(f + 2),
            g_start + dg * Float32(f + 3),
        )
        xl *= gv
        xr *= gv
        planar_l[o + 0] = xl[0]; planar_l[o + 1] = xl[1]; planar_l[o + 2] = xl[2]; planar_l[o + 3] = xl[3]
        planar_r[o + 0] = xr[0]; planar_r[o + 1] = xr[1]; planar_r[o + 2] = xr[2]; planar_r[o + 3] = xr[3]
        sum_sq_v += SIMD[DType.float32, 4](0.5) * (xl * xl + xr * xr)
        peak_v = max(peak_v, max(abs(xl), abs(xr)))
        f += 4
    var sum_sq = sum_sq_v.reduce_add()
    var peak = max(max(peak_v[0], peak_v[1]), max(peak_v[2], peak_v[3]))
    while f < n_frames:
        var gf = g_start + dg * Float32(f)
        var xl = planar_l[offset + f] * gf
        var xr = planar_r[offset + f] * gf
        planar_l[offset + f] = xl
        planar_r[offset + f] = xr
        sum_sq += Float32(0.5) * (xl * xl + xr * xr)
        peak = max(peak, max(abs(xl), abs(xr)))
        f += 1
    return (sum_sq, peak)


struct AudioRtEngine(Movable):
    """Heap-pinned real-time mixer core whose memory address NEVER moves across
    `AudioServer.__moveinit__` relocations. Exclusively mutated by the RT mixer
    thread (or `render_offline_quantum` when no RT thread is running)."""
    var sample_rate: Int
    var sr_f: Float32
    var quantum_frames: Int

    var cmd_ring: AudioMpscRing
    var retire_ring: AudioMpscRing
    var retire_spill_ring: AudioMpscRing
    var retire_overflow: List[AudioCmd]
    var retire_overflow_head: Int
    var retire_overflow_cap: Int
    var rt_free_calls: Int
    var retire_deferred_overflow_count: Int
    var rt_clips: List[AudioAssetSlot]
    var rt_qoa: List[QoaAsset]
    var emitters: List[SpatialEmitter]
    var voices: List[PhysicalVoice]
    var buses: List[AudioBus]
    var post_order: List[Int]
    var bus_order_pos: List[Int]
    var topo_state: List[Int]
    var topo_stack_bus: List[Int]
    var topo_stack_phase: List[Int]
    var topo_has_cycle: Bool
    var topo_cycle_count: Int
    var topo_cycle_bus_a: Int
    var topo_cycle_bus_b: Int
    var far_ref_ring_addr: Int
    var far_ref_phase: Float64
    var far_ref_scratch: List[Float32]
    var far_ref_mono_scratch: List[Float32]
    var far_ref_aa_svf1: CytomicSVF
    var far_ref_aa_svf2: CytomicSVF
    var far_ref_aa_configured_sr: Int
    var voice_tap_ring_addrs: Array[Int, MAX_VOICE_TAP_SLOTS]
    var voice_tap_emitter_slots: Array[Int, MAX_VOICE_TAP_SLOTS]
    var voice_tap_generations: Array[UInt32, MAX_VOICE_TAP_SLOTS]
    var voice_tap_voice_ids: Array[Int, MAX_VOICE_TAP_SLOTS]
    var voice_tap_rr: Int
    var reverb_zones: List[StereoReverbFDN]
    var aux_gains: Array[Float32, AUX_REVERB_ZONES]
    var reverb_target_fb: Array[Float32, AUX_REVERB_ZONES]
    var reverb_target_damp: Array[Float32, AUX_REVERB_ZONES]
    var reverb_target_wet: Array[Float32, AUX_REVERB_ZONES]
    var reverb_slew_coeff: Float32
    var active_rt60_local: Float32
    var aux_send_l: List[Float32]
    var aux_send_r: List[Float32]
    var cycles_stem: List[CyclesStemNode]
    var pcm_streams: List[PcmStreamRing]
    var pcm_stream_bus: List[Int]
    var pcm_stream_gain: List[Float32]
    var foley_bank: ModalFoleyBank
    var foley_reverb_send: Float32
    var foley_reverb_zone: Int
    var foley_bus_id: Int
    # Per-voice foley Woodworth ITD delay & BVH8 occlusion LPF state (zero RT alloc)
    var foley_imp_itd_l: Array[ItdDelayLine, FOLEY_MAX_IMPACT_VOICES]
    var foley_imp_itd_r: Array[ItdDelayLine, FOLEY_MAX_IMPACT_VOICES]
    var foley_imp_lpf_l: Array[CytomicSVF, FOLEY_MAX_IMPACT_VOICES]
    var foley_imp_lpf_r: Array[CytomicSVF, FOLEY_MAX_IMPACT_VOICES]
    var foley_cont_itd_l: Array[ItdDelayLine, FOLEY_MAX_CONTINUOUS_VOICES]
    var foley_cont_itd_r: Array[ItdDelayLine, FOLEY_MAX_CONTINUOUS_VOICES]
    var foley_cont_lpf_l: Array[CytomicSVF, FOLEY_MAX_CONTINUOUS_VOICES]
    var foley_cont_lpf_r: Array[CytomicSVF, FOLEY_MAX_CONTINUOUS_VOICES]
    # Live FOA/HOA Ambisonics, MagLS HRIR Binaural, Amortized FOA NUPOLA Convolution, Planar CompiledMixGraph
    var foa_bus: FoaBus
    var foa_decoder: FoaDecoder
    var foa_binaural: Bool
    var hoa_bus: HoaBus
    var hoa_decoder: HoaDecoder
    var hrir_decoder: HrirBinauralDecoder
    var use_hrir_binaural: Bool
    var use_hoa_mode: Bool
    var foa_convolver: CrossfadingFoaConvolver
    var foa_convolver_enabled: Bool
    var foa_convolver_wet: Float32
    var biome_foa_scratch: FoaBus
    var foa_in_w: List[Float32]
    var foa_in_y: List[Float32]
    var foa_in_z: List[Float32]
    var foa_in_x: List[Float32]
    var foa_wet_w: List[Float32]
    var foa_wet_y: List[Float32]
    var foa_wet_z: List[Float32]
    var foa_wet_x: List[Float32]
    var compiled_graphs: List[CompiledMixGraph]
    var active_compiled_graph: Int
    var prev_bus_gains: List[Float32]
    var convolver: CrossfadingConvolver
    var convolver_enabled: Bool
    var convolver_zone: Int
    var biome_enabled: Bool
    var biome_gain: Float32
    var biome_weather: BiomeWeatherState
    var biome_gen: BiomeSoundscapeGenerator
    var vehicle_gens: List[VehicleSoundscapeGenerator]
    var vehicle_tels: Array[VehicleAudioTelemetry, MAX_VEHICLE_AUDIO_SLOTS]
    var vehicle_positions: Array[Vec3, MAX_VEHICLE_AUDIO_SLOTS]
    var vehicle_active: Array[Bool, MAX_VEHICLE_AUDIO_SLOTS]
    var vehicle_gains: Array[Float32, MAX_VEHICLE_AUDIO_SLOTS]
    var vehicle_mono_buf: List[Float32]
    var lufs_meter: KWeightedLufsMeter
    var limiter: TruePeakLimiter

    # Lock-free reactive beat-sync & 3-band spectral telemetry DSP
    var telem_sub_svf: CytomicSVF
    var telem_high_svf: CytomicSVF
    var telem_bpm_phase_local: Float32
    var telem_cycle_phase_local: Float32
    var telem_beat_pulse_local: Float32
    var telem_bar_index_local: Int
    var telem_kick_env_local: Float32
    var telem_snare_env_local: Float32
    var telem_hat_env_local: Float32
    var telem_sub_band_local: Float32
    var telem_mid_band_local: Float32
    var telem_high_band_local: Float32
    var telem_rms_local: Float32
    var telem_peak_local: Float32
    var telem_true_peak_dbtp_local: Float32
    var telem_spectral_centroid_local: Float32
    var telem_band_energies_local: Array[Float32, 8]
    var telem_fft_re: List[Float32]
    var telem_fft_im: List[Float32]
    var telem_fallback_beat_idx: Int
    var telem_sample_clock: Int64
    var rt_sample_frame: Int64
    var mix_graph_version: UInt64
    var portal_openness_local: Float32
    var cycles_swing_local: Float32
    # Equal-power MixSnapshot transition state (zero RT allocations)
    var snap_active: Bool
    var snap_elapsed_frames: Int
    var snap_total_frames: Int
    var snap_start_gains: List[Float32]
    var snap_target_gains: List[Float32]
    var snap_target_mutes: List[Bool]
    var snap_fx_count: Int
    var snap_fx_bus: Array[Int, MAX_SNAP_FX_TARGETS]
    var snap_fx_slot: Array[Int, MAX_SNAP_FX_TARGETS]
    var snap_fx_s0: Array[Float32, MAX_SNAP_FX_TARGETS]
    var snap_fx_s1: Array[Float32, MAX_SNAP_FX_TARGETS]
    var snap_fx_s2: Array[Float32, MAX_SNAP_FX_TARGETS]
    var snap_fx_t0: Array[Float32, MAX_SNAP_FX_TARGETS]
    var snap_fx_t1: Array[Float32, MAX_SNAP_FX_TARGETS]
    var snap_fx_t2: Array[Float32, MAX_SNAP_FX_TARGETS]

    var dc_enabled: Bool
    var dc_x_l: Float32
    var dc_y_l: Float32
    var dc_x_r: Float32
    var dc_y_r: Float32

    var listener_pos: Vec3
    var listener_vel: Vec3
    var listener_fwd: Vec3
    var listener_right: Vec3
    var listener_up: Vec3

    var quantums_rendered_local: UInt64
    var voices_stolen_local: UInt64
    var active_logical_local: Int
    var active_physical_local: Int

    var telemetry_atomic: Int
    var liveness_atomic: Int
    var running_atomic: Int

    var pulse: PulseClient
    var wasapi_sink: Win32WasapiSink
    var coreaudio_sink: MacOsAudioUnitSink
    var aaudio_sink: AAudioBackend
    var ios_session_interrupted: Bool
    var ios_interruption_recoveries: Int
    var alsa_fd: Int
    var alsa_period_frames: Int
    var alsa_pending_frames: Int
    var alsa_pending_offset: Int
    var alsa_xruns: Int
    var alsa_poll_buf: List[UInt8]
    var headless_rt_mode: Bool
    var rt_pcm_i16: List[Int16]
    var rt_float_lr: List[Float32]

    # Playback control / sound design / streaming
    var global_paused: Bool
    var bus_pause_eff: List[Bool]
    var rt_atten: List[AttenuationPreset]
    var stream_ctrl_addr: Int
    var stream_underruns_local: Int

    # Output robustness (backend state machine; blocking reconnect runs on recovery thread)
    var backend: Int
    var preferred_device: String
    var allow_alsa_fallback: Bool
    var backoff_ms: Int
    var next_attempt_s: Float64
    var reconnects_local: Int
    var device_lost_local: Int
    # Staged backend handed off atomically from recovery thread -> RT thread
    var staged_backend: Int
    var staged_pulse: PulseClient
    var staged_wasapi_sink: Win32WasapiSink
    var staged_coreaudio_sink: MacOsAudioUnitSink
    var staged_aaudio_sink: AAudioBackend
    var staged_alsa_fd: Int
    var staged_alsa_period_frames: Int

    def __init__(
        out self,
        sample_rate: Int = 48000,
        quantum_frames: Int = 256,
        ring_capacity: Int = 2048,
    ):
        self.sample_rate = max(8000, sample_rate)
        self.sr_f = Float32(self.sample_rate)
        self.quantum_frames = max(32, min(MAX_QUANTUM_FRAMES, quantum_frames))

        self.cmd_ring = AudioMpscRing.create(ring_capacity)
        var retire_cap = max(512, ring_capacity)
        self.retire_ring = AudioMpscRing.create(retire_cap)
        self.retire_spill_ring = AudioMpscRing.create(retire_cap * 4)
        self.retire_overflow = List[AudioCmd](capacity=retire_cap)
        self.retire_overflow_head = 0
        self.retire_overflow_cap = retire_cap
        self.rt_free_calls = 0
        self.retire_deferred_overflow_count = 0
        self.rt_clips = List[AudioAssetSlot](capacity=MAX_RT_CLIPS)
        self.rt_qoa = List[QoaAsset](capacity=MAX_RT_QOA)

        self.emitters = List[SpatialEmitter](capacity=MAX_LOGICAL_EMITTERS)
        for _ in range(MAX_LOGICAL_EMITTERS):
            self.emitters.append(SpatialEmitter())

        self.voices = List[PhysicalVoice](capacity=MAX_PHYSICAL_VOICES)
        for _ in range(MAX_PHYSICAL_VOICES):
            self.voices.append(PhysicalVoice())

        self.buses = List[AudioBus](capacity=MAX_AUDIO_BUSES)
        self.buses.append(AudioBus(BUS_MASTER, "Master", -1, self.sr_f))
        self.buses.append(AudioBus(BUS_SFX, "SFX", BUS_MASTER, self.sr_f))
        self.buses.append(AudioBus(BUS_MUSIC, "Music", BUS_MASTER, self.sr_f))
        self.buses.append(AudioBus(BUS_VOICE, "Voice", BUS_MASTER, self.sr_f))
        self.buses.append(
            AudioBus(BUS_AMBIENCE, "Ambience", BUS_MASTER, self.sr_f)
        )
        self.buses.append(AudioBus(BUS_UI, "UI", BUS_MASTER, self.sr_f))
        self.buses[BUS_MUSIC].configure_sidechain(BUS_VOICE, -32.0, -9.0)

        self.post_order = List[Int](capacity=MAX_AUDIO_BUSES)
        self.topo_state = List[Int](length=MAX_AUDIO_BUSES, fill=0)
        self.topo_stack_bus = List[Int](capacity=MAX_AUDIO_BUSES * 2)
        self.topo_stack_phase = List[Int](capacity=MAX_AUDIO_BUSES * 2)
        self.topo_has_cycle = False
        self.topo_cycle_count = 0
        self.topo_cycle_bus_a = -1
        self.topo_cycle_bus_b = -1
        self.bus_order_pos = List[Int](length=MAX_AUDIO_BUSES, fill=0)
        self.far_ref_ring_addr = live_pcm_ring_alloc(AUDIO_FAR_REF_SAMPLE_RATE)
        self.far_ref_phase = 0.0
        self.far_ref_scratch = List[Float32](length=MAX_QUANTUM_FRAMES * 2, fill=Float32(0.0))
        self.far_ref_mono_scratch = List[Float32](length=MAX_QUANTUM_FRAMES, fill=Float32(0.0))
        var init_aa_fc = Float32(AUDIO_FAR_REF_SAMPLE_RATE) * Float32(0.45)
        self.far_ref_aa_svf1 = CytomicSVF(init_aa_fc, Float32(0.5411961), self.sr_f)
        self.far_ref_aa_svf2 = CytomicSVF(init_aa_fc, Float32(1.3065630), self.sr_f)
        self.far_ref_aa_configured_sr = AUDIO_FAR_REF_SAMPLE_RATE if AUDIO_FAR_REF_SAMPLE_RATE < self.sample_rate else -1
        self.voice_tap_ring_addrs = Array[Int, MAX_VOICE_TAP_SLOTS](fill=0)
        for ti in range(MAX_VOICE_TAP_SLOTS):
            self.voice_tap_ring_addrs[ti] = live_pcm_ring_alloc(self.sample_rate)
        self.voice_tap_emitter_slots = Array[Int, MAX_VOICE_TAP_SLOTS](fill=-1)
        self.voice_tap_generations = Array[UInt32, MAX_VOICE_TAP_SLOTS](fill=UInt32(0))
        self.voice_tap_voice_ids = Array[Int, MAX_VOICE_TAP_SLOTS](fill=-1)
        self.voice_tap_rr = 0
        self.reverb_zones = List[StereoReverbFDN](capacity=AUX_REVERB_ZONES)
        self.reverb_zones.append(StereoReverbFDN(0.58, 0.48))
        self.reverb_zones.append(StereoReverbFDN(0.84, 0.28))
        self.reverb_zones.append(StereoReverbFDN(0.89, 0.20))
        self.reverb_zones.append(StereoReverbFDN(0.74, 0.34))
        self.aux_gains = Array[Float32, AUX_REVERB_ZONES](fill=0.35)
        self.reverb_target_fb = Array[Float32, AUX_REVERB_ZONES](fill=0.74)
        self.reverb_target_fb[0] = 0.58
        self.reverb_target_fb[1] = 0.84
        self.reverb_target_fb[2] = 0.89
        self.reverb_target_fb[3] = 0.74
        self.reverb_target_damp = Array[Float32, AUX_REVERB_ZONES](fill=0.34)
        self.reverb_target_damp[0] = 0.48
        self.reverb_target_damp[1] = 0.28
        self.reverb_target_damp[2] = 0.20
        self.reverb_target_damp[3] = 0.34
        self.reverb_target_wet = Array[Float32, AUX_REVERB_ZONES](fill=0.35)
        # Smooth ~35 ms per-sample one-pole parameter slew eliminates zipper noise on room probes
        self.reverb_slew_coeff = Float32(1.0) - exp(Float32(-1.0) / max(Float32(1.0), Float32(0.035) * self.sr_f))
        self.active_rt60_local = 0.18
        self.aux_send_l = List[Float32](
            length=AUX_REVERB_ZONES * MAX_QUANTUM_FRAMES, fill=0.0
        )
        self.aux_send_r = List[Float32](
            length=AUX_REVERB_ZONES * MAX_QUANTUM_FRAMES, fill=0.0
        )

        self.cycles_stem = List[CyclesStemNode](capacity=MAX_CYCLES_STEMS)
        self.pcm_streams = List[PcmStreamRing]()
        self.pcm_stream_bus = List[Int]()
        self.pcm_stream_gain = List[Float32]()
        self.foley_bank = ModalFoleyBank(self.sr_f)
        self.foley_reverb_send = Float32(0.22)
        self.foley_reverb_zone = 3
        self.foley_bus_id = BUS_SFX
        self.foley_imp_itd_l = Array[ItdDelayLine, FOLEY_MAX_IMPACT_VOICES](fill=ItdDelayLine())
        self.foley_imp_itd_r = Array[ItdDelayLine, FOLEY_MAX_IMPACT_VOICES](fill=ItdDelayLine())
        self.foley_imp_lpf_l = Array[CytomicSVF, FOLEY_MAX_IMPACT_VOICES](fill=CytomicSVF(CLEAR_CUTOFF_HZ, 0.707, self.sr_f))
        self.foley_imp_lpf_r = Array[CytomicSVF, FOLEY_MAX_IMPACT_VOICES](fill=CytomicSVF(CLEAR_CUTOFF_HZ, 0.707, self.sr_f))
        self.foley_cont_itd_l = Array[ItdDelayLine, FOLEY_MAX_CONTINUOUS_VOICES](fill=ItdDelayLine())
        self.foley_cont_itd_r = Array[ItdDelayLine, FOLEY_MAX_CONTINUOUS_VOICES](fill=ItdDelayLine())
        self.foley_cont_lpf_l = Array[CytomicSVF, FOLEY_MAX_CONTINUOUS_VOICES](fill=CytomicSVF(CLEAR_CUTOFF_HZ, 0.707, self.sr_f))
        self.foley_cont_lpf_r = Array[CytomicSVF, FOLEY_MAX_CONTINUOUS_VOICES](fill=CytomicSVF(CLEAR_CUTOFF_HZ, 0.707, self.sr_f))
        self.foa_bus = FoaBus(MAX_QUANTUM_FRAMES)
        self.foa_decoder = FoaDecoder(self.sr_f)
        self.foa_binaural = True
        self.hoa_bus = HoaBus(MAX_QUANTUM_FRAMES)
        self.hoa_decoder = HoaDecoder(self.sr_f)
        self.hrir_decoder = HrirBinauralDecoder(self.sr_f)
        self.use_hrir_binaural = True
        self.use_hoa_mode = False
        self.foa_convolver = CrossfadingFoaConvolver(self.quantum_frames, Float32(0.25), self.quantum_frames)
        self.foa_convolver_enabled = False
        self.foa_convolver_wet = Float32(0.25)
        self.biome_foa_scratch = FoaBus(MAX_QUANTUM_FRAMES)
        self.foa_in_w = List[Float32](length=MAX_QUANTUM_FRAMES, fill=Float32(0.0))
        self.foa_in_y = List[Float32](length=MAX_QUANTUM_FRAMES, fill=Float32(0.0))
        self.foa_in_z = List[Float32](length=MAX_QUANTUM_FRAMES, fill=Float32(0.0))
        self.foa_in_x = List[Float32](length=MAX_QUANTUM_FRAMES, fill=Float32(0.0))
        self.foa_wet_w = List[Float32](length=MAX_QUANTUM_FRAMES, fill=Float32(0.0))
        self.foa_wet_y = List[Float32](length=MAX_QUANTUM_FRAMES, fill=Float32(0.0))
        self.foa_wet_z = List[Float32](length=MAX_QUANTUM_FRAMES, fill=Float32(0.0))
        self.foa_wet_x = List[Float32](length=MAX_QUANTUM_FRAMES, fill=Float32(0.0))
        self.compiled_graphs = List[CompiledMixGraph](capacity=2)
        self.compiled_graphs.append(CompiledMixGraph(MAX_AUDIO_BUSES))
        self.compiled_graphs.append(CompiledMixGraph(MAX_AUDIO_BUSES))
        self.active_compiled_graph = 0
        self.prev_bus_gains = List[Float32](length=MAX_AUDIO_BUSES, fill=Float32(1.0))
        self.convolver = CrossfadingConvolver(256, Float32(0.25), 512)
        self.convolver_enabled = False
        self.convolver_zone = 3
        self.biome_enabled = False
        self.biome_gain = Float32(1.0)
        self.biome_weather = BiomeWeatherState()
        self.biome_gen = BiomeSoundscapeGenerator(self.sr_f)
        self.vehicle_gens = List[VehicleSoundscapeGenerator](capacity=MAX_VEHICLE_AUDIO_SLOTS)
        for _ in range(MAX_VEHICLE_AUDIO_SLOTS):
            self.vehicle_gens.append(VehicleSoundscapeGenerator(self.sr_f))
        self.vehicle_tels = Array[VehicleAudioTelemetry, MAX_VEHICLE_AUDIO_SLOTS](
            fill=VehicleAudioTelemetry(850.0, 0.0, 0.0, 0.0, 0.0, 0)
        )
        self.vehicle_positions = Array[Vec3, MAX_VEHICLE_AUDIO_SLOTS](fill=Vec3())
        self.vehicle_active = Array[Bool, MAX_VEHICLE_AUDIO_SLOTS](fill=False)
        self.vehicle_gains = Array[Float32, MAX_VEHICLE_AUDIO_SLOTS](fill=Float32(1.0))
        self.vehicle_mono_buf = List[Float32](length=MAX_QUANTUM_FRAMES, fill=Float32(0.0))
        self.lufs_meter = KWeightedLufsMeter(self.sample_rate)
        self.limiter = TruePeakLimiter(-0.1, 80.0, self.sr_f)

        self.telem_sub_svf = CytomicSVF(120.0, 0.707, self.sr_f)
        self.telem_high_svf = CytomicSVF(2400.0, 0.707, self.sr_f)
        self.telem_bpm_phase_local = 0.0
        self.telem_cycle_phase_local = 0.0
        self.telem_beat_pulse_local = 0.0
        self.telem_bar_index_local = 0
        self.telem_kick_env_local = 0.0
        self.telem_snare_env_local = 0.0
        self.telem_hat_env_local = 0.0
        self.telem_sub_band_local = 0.0
        self.telem_mid_band_local = 0.0
        self.telem_high_band_local = 0.0
        self.telem_rms_local = 0.0
        self.telem_peak_local = 0.0
        self.telem_true_peak_dbtp_local = -100.0
        self.telem_spectral_centroid_local = 0.0
        self.telem_band_energies_local = Array[Float32, 8](fill=Float32(0.0))
        self.telem_fft_re = List[Float32](length=256, fill=Float32(0.0))
        self.telem_fft_im = List[Float32](length=256, fill=Float32(0.0))
        self.telem_fallback_beat_idx = -1
        self.telem_sample_clock = 0
        self.rt_sample_frame = 0
        self.mix_graph_version = 1
        self.portal_openness_local = 1.0
        self.cycles_swing_local = 0.0
        self.snap_active = False
        self.snap_elapsed_frames = 0
        self.snap_total_frames = 0
        self.snap_start_gains = List[Float32](length=MAX_AUDIO_BUSES, fill=Float32(1.0))
        self.snap_target_gains = List[Float32](length=MAX_AUDIO_BUSES, fill=Float32(1.0))
        self.snap_target_mutes = List[Bool](length=MAX_AUDIO_BUSES, fill=False)
        self.snap_fx_count = 0
        self.snap_fx_bus = Array[Int, MAX_SNAP_FX_TARGETS](fill=-1)
        self.snap_fx_slot = Array[Int, MAX_SNAP_FX_TARGETS](fill=-1)
        self.snap_fx_s0 = Array[Float32, MAX_SNAP_FX_TARGETS](fill=Float32(0.0))
        self.snap_fx_s1 = Array[Float32, MAX_SNAP_FX_TARGETS](fill=Float32(0.0))
        self.snap_fx_s2 = Array[Float32, MAX_SNAP_FX_TARGETS](fill=Float32(0.0))
        self.snap_fx_t0 = Array[Float32, MAX_SNAP_FX_TARGETS](fill=Float32(0.0))
        self.snap_fx_t1 = Array[Float32, MAX_SNAP_FX_TARGETS](fill=Float32(0.0))
        self.snap_fx_t2 = Array[Float32, MAX_SNAP_FX_TARGETS](fill=Float32(0.0))

        self.dc_enabled = True
        self.dc_x_l = 0.0
        self.dc_y_l = 0.0
        self.dc_x_r = 0.0
        self.dc_y_r = 0.0

        self.listener_pos = Vec3(0.0, 0.0, 0.0)
        self.listener_vel = Vec3(0.0, 0.0, 0.0)
        self.listener_fwd = Vec3(0.0, 0.0, -1.0)
        self.listener_right = Vec3(1.0, 0.0, 0.0)
        self.listener_up = Vec3(0.0, 1.0, 0.0)

        self.quantums_rendered_local = 0
        self.voices_stolen_local = 0
        self.active_logical_local = 0
        self.active_physical_local = 0

        self.telemetry_atomic = audio_heap_calloc(_TELEM_SLAB_BYTES)
        self.liveness_atomic = audio_heap_calloc(_LIVENESS_SLAB_BYTES)
        self.running_atomic = audio_heap_calloc(64)

        self.pulse = PulseClient()
        self.wasapi_sink = Win32WasapiSink()
        self.coreaudio_sink = MacOsAudioUnitSink()
        self.aaudio_sink = AAudioBackend()
        self.ios_session_interrupted = False
        self.ios_interruption_recoveries = 0
        self.alsa_fd = -1
        self.alsa_period_frames = self.quantum_frames
        self.alsa_pending_frames = 0
        self.alsa_pending_offset = 0
        self.alsa_xruns = 0
        self.alsa_poll_buf = List[UInt8](length=8, fill=0)
        self.headless_rt_mode = False
        self.rt_pcm_i16 = List[Int16](length=MAX_QUANTUM_FRAMES * 2, fill=0)
        self.rt_float_lr = List[Float32](
            length=MAX_QUANTUM_FRAMES * 2, fill=0.0
        )

        self.global_paused = False
        self.bus_pause_eff = List[Bool](length=MAX_AUDIO_BUSES, fill=False)
        self.rt_atten = List[AttenuationPreset](capacity=MAX_RT_ATTEN)
        self.stream_ctrl_addr = 0
        self.stream_underruns_local = 0

        self.backend = AUDIO_BACKEND_NONE
        self.preferred_device = ""
        self.allow_alsa_fallback = True
        self.backoff_ms = RECONNECT_BACKOFF_MIN_MS
        self.next_attempt_s = 0.0
        self.reconnects_local = 0
        self.device_lost_local = 0
        self.staged_backend = AUDIO_BACKEND_NONE
        self.staged_pulse = PulseClient()
        self.staged_wasapi_sink = Win32WasapiSink()
        self.staged_coreaudio_sink = MacOsAudioUnitSink()
        self.staged_aaudio_sink = AAudioBackend()
        self.staged_alsa_fd = -1
        self.staged_alsa_period_frames = self.quantum_frames

        self.rebuild_topology()
        self._publish_telemetry()

    @always_inline
    def _running_ptr(self) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=self.running_atomic
        )

    @always_inline
    def _telem_ptr(self, byte_off: Int) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=self.telemetry_atomic + byte_off
        )

    def _publish_telemetry(self):
        if self.telemetry_atomic == 0:
            return
        self._telem_ptr(_TELEM_QUANTUMS)[unsafe_offset=0].store(
            Int64(self.quantums_rendered_local)
        )
        self._telem_ptr(_TELEM_STOLEN)[unsafe_offset=0].store(
            Int64(self.voices_stolen_local)
        )
        self._telem_ptr(_TELEM_LOGICAL)[unsafe_offset=0].store(
            Int64(self.active_logical_local)
        )
        self._telem_ptr(_TELEM_PHYSICAL)[unsafe_offset=0].store(
            Int64(self.active_physical_local)
        )
        var mom_bits = Int64(
            bitcast[DType.uint32](self.lufs_meter.momentary_lufs())
        )
        var int_bits = Int64(
            bitcast[DType.uint32](self.lufs_meter.integrated_lufs())
        )
        var duck_v = (
            self.buses[BUS_MUSIC].duck_env
            if len(self.buses) > BUS_MUSIC
            else Float32(1.0)
        )
        var duck_bits = Int64(bitcast[DType.uint32](duck_v))
        self._telem_ptr(_TELEM_MOMENTARY_LUFS)[unsafe_offset=0].store(mom_bits)
        self._telem_ptr(_TELEM_INTEGRATED_LUFS)[unsafe_offset=0].store(int_bits)
        self._telem_ptr(_TELEM_MUSIC_DUCK_ENV)[unsafe_offset=0].store(duck_bits)
        self._telem_ptr(_TELEM_STREAM_UNDERRUNS)[unsafe_offset=0].store(
            Int64(self.stream_underruns_local)
        )
        self._telem_ptr(_TELEM_BPM_PHASE)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_bpm_phase_local))
        )
        self._telem_ptr(_TELEM_CYCLE_PHASE)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_cycle_phase_local))
        )
        self._telem_ptr(_TELEM_BEAT_PULSE)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_beat_pulse_local))
        )
        self._telem_ptr(_TELEM_BAR_INDEX)[unsafe_offset=0].store(
            Int64(self.telem_bar_index_local)
        )
        self._telem_ptr(_TELEM_KICK_ENV)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_kick_env_local))
        )
        self._telem_ptr(_TELEM_SNARE_ENV)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_snare_env_local))
        )
        self._telem_ptr(_TELEM_HAT_ENV)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_hat_env_local))
        )
        self._telem_ptr(_TELEM_SUB_BAND)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_sub_band_local))
        )
        self._telem_ptr(_TELEM_MID_BAND)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_mid_band_local))
        )
        self._telem_ptr(_TELEM_HIGH_BAND)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_high_band_local))
        )
        self._telem_ptr(_TELEM_RMS_LEVEL)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_rms_local))
        )
        self._telem_ptr(_TELEM_PEAK_LEVEL)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_peak_local))
        )
        self._telem_ptr(_TELEM_ACTIVE_RT60)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.active_rt60_local))
        )
        self._telem_ptr(_TELEM_RT_SAMPLE_FRAME)[unsafe_offset=0].store(
            self.rt_sample_frame
        )
        self._telem_ptr(_TELEM_SAMPLE_RATE)[unsafe_offset=0].store(
            Int64(self.sample_rate)
        )
        self._telem_ptr(_TELEM_TRUE_PEAK_DBTP)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_true_peak_dbtp_local))
        )
        self._telem_ptr(_TELEM_SPECTRAL_CENTROID)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.telem_spectral_centroid_local))
        )
        for bi in range(8):
            self._telem_ptr(_TELEM_BAND0 + bi * 8)[unsafe_offset=0].store(
                Int64(bitcast[DType.uint32](self.telem_band_energies_local[bi]))
            )
        var nb_pub = min(DEFAULT_BUS_COUNT, len(self.buses))
        for b in range(nb_pub):
            self._telem_ptr(_TELEM_BUS_PEAK0 + b * 8)[unsafe_offset=0].store(
                Int64(bitcast[DType.uint32](self.buses[b].last_peak))
            )
            self._telem_ptr(_TELEM_BUS_RMS0 + b * 8)[unsafe_offset=0].store(
                Int64(bitcast[DType.uint32](self.buses[b].last_rms_db))
            )
        for z in range(AUX_REVERB_ZONES):
            self._telem_ptr(_TELEM_REVERB_FB0 + z * 8)[unsafe_offset=0].store(
                Int64(bitcast[DType.uint32](self.reverb_zones[z].feedback))
            )
            self._telem_ptr(_TELEM_REVERB_DAMP0 + z * 8)[unsafe_offset=0].store(
                Int64(bitcast[DType.uint32](self.reverb_zones[z].damp))
            )
            self._telem_ptr(_TELEM_REVERB_WET0 + z * 8)[unsafe_offset=0].store(
                Int64(bitcast[DType.uint32](self.aux_gains[z]))
            )
        self._telem_ptr(_TELEM_SWING)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.cycles_swing_local))
        )
        self._telem_ptr(_TELEM_PORTAL_OPENNESS)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.portal_openness_local))
        )
        self._telem_ptr(_TELEM_CONVOLVER_WET)[unsafe_offset=0].store(
            Int64(bitcast[DType.uint32](self.convolver.wet_mix))
        )
        self._telem_ptr(_TELEM_MIX_GRAPH_VERSION)[unsafe_offset=0].store(
            Int64(self.mix_graph_version)
        )
        self._telem_ptr(_TELEM_TOPO_HAS_CYCLE)[unsafe_offset=0].store(
            Int64(1) if self.topo_has_cycle else Int64(0)
        )
        self._telem_ptr(_TELEM_TOPO_CYCLE_COUNT)[unsafe_offset=0].store(
            Int64(self.topo_cycle_count)
        )

    @always_inline
    def _liveness_ptr(self, slot: Int) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=self.liveness_atomic + slot * 8
        )

    def _publish_liveness(self):
        """Publishes atomic per-slot `(active << 32) | generation` so main-thread `allocate_handle`
        and `is_playing` never read unsynchronized mutable `AudioRtEngine` memory."""
        if self.liveness_atomic == 0:
            return
        for s in range(MAX_LOGICAL_EMITTERS):
            var act = Int64(1) if self.emitters[s].active else Int64(0)
            var packed = (act << Int64(32)) | Int64(self.emitters[s].generation)
            self._liveness_ptr(s)[unsafe_offset=0].store(packed)

    def _push_topo_node_dedup(mut self, node: Int):
        """Pushes `node` (phase 0) onto the DFS stack while eliminating any prior pending duplicate
        so stack depth stays bounded by `MAX_AUDIO_BUSES` and exact post-order is preserved."""
        var k = len(self.topo_stack_bus) - 1
        while k >= 0:
            if self.topo_stack_bus[k] == node and self.topo_stack_phase[k] == 0:
                _ = self.topo_stack_bus.pop(k)
                _ = self.topo_stack_phase.pop(k)
                break
            k -= 1
        if len(self.topo_stack_bus) < MAX_AUDIO_BUSES * 2:
            self.topo_stack_bus.append(node)
            self.topo_stack_phase.append(0)

    def rebuild_topology(mut self):
        """Computes topological post-order of `AudioBus` DAG using pre-allocated scratch (zero RT allocs)
        and detects/reports any mix-graph cycles cleanly without deadlocking or corrupting `post_order`."""
        self.post_order.clear()
        self.topo_has_cycle = False
        self.topo_cycle_count = 0
        self.topo_cycle_bus_a = -1
        self.topo_cycle_bus_b = -1
        var n = min(len(self.buses), len(self.topo_state))
        for i in range(n):
            self.topo_state[i] = 0

        for root in range(n):
            if self.topo_state[root] != 0:
                continue
            self.topo_stack_bus.clear()
            self.topo_stack_phase.clear()
            self.topo_stack_bus.append(root)
            self.topo_stack_phase.append(0)

            while len(self.topo_stack_bus) > 0:
                var top_i = len(self.topo_stack_bus) - 1
                var b = self.topo_stack_bus[top_i]
                var ph = self.topo_stack_phase[top_i]
                if ph == 0:
                    if self.topo_state[b] == 2:
                        _ = self.topo_stack_bus.pop()
                        _ = self.topo_stack_phase.pop()
                        continue
                    self.topo_state[b] = 1
                    self.topo_stack_phase[top_i] = 1
                    var sc = self.buses[b].sidechain_bus
                    if sc >= 0 and sc < n:
                        if sc == b or self.topo_state[sc] == 1:
                            self.topo_has_cycle = True
                            self.topo_cycle_count += 1
                            if self.topo_cycle_bus_a < 0:
                                self.topo_cycle_bus_a = b
                                self.topo_cycle_bus_b = sc
                        elif self.topo_state[sc] == 0:
                            self._push_topo_node_dedup(sc)
                    for child in range(n - 1, -1, -1):
                        if self.buses[child].parent_bus == b:
                            if child == b or self.topo_state[child] == 1:
                                self.topo_has_cycle = True
                                self.topo_cycle_count += 1
                                if self.topo_cycle_bus_a < 0:
                                    self.topo_cycle_bus_a = b
                                    self.topo_cycle_bus_b = child
                            elif self.topo_state[child] == 0:
                                self._push_topo_node_dedup(child)
                    # Include MixSend edges: any bus `src` sending into `b` must run before `b`
                    for src in range(n - 1, -1, -1):
                        var sends_to_b = False
                        for si in range(len(self.buses[src].sends)):
                            var snd = self.buses[src].sends[si]
                            if snd.target_bus == b and snd.gain > Float32(1.0e-5):
                                sends_to_b = True
                                break
                        if not sends_to_b:
                            continue
                        if src == b or self.topo_state[src] == 1:
                            self.topo_has_cycle = True
                            self.topo_cycle_count += 1
                            if self.topo_cycle_bus_a < 0:
                                self.topo_cycle_bus_a = b
                                self.topo_cycle_bus_b = src
                        elif self.topo_state[src] == 0:
                            self._push_topo_node_dedup(src)
                else:
                    _ = self.topo_stack_bus.pop()
                    _ = self.topo_stack_phase.pop()
                    if self.topo_state[b] != 2:
                        self.topo_state[b] = 2
                        if len(self.post_order) < MAX_AUDIO_BUSES:
                            self.post_order.append(b)
        if self.telemetry_atomic != 0:
            self._telem_ptr(_TELEM_TOPO_HAS_CYCLE)[unsafe_offset=0].store(
                Int64(1) if self.topo_has_cycle else Int64(0)
            )
            self._telem_ptr(_TELEM_TOPO_CYCLE_COUNT)[unsafe_offset=0].store(
                Int64(self.topo_cycle_count)
            )
        for i in range(len(self.bus_order_pos)):
            self.bus_order_pos[i] = -1
        for i in range(len(self.post_order)):
            var bid = self.post_order[i]
            if bid >= 0 and bid < len(self.bus_order_pos):
                self.bus_order_pos[bid] = i
        if self.active_compiled_graph >= 0 and self.active_compiled_graph < len(self.compiled_graphs):
            var cg_i = self.active_compiled_graph
            self.compiled_graphs[cg_i].bus_count = len(self.buses)
            self.compiled_graphs[cg_i].order.clear()
            for i in range(len(self.post_order)):
                self.compiled_graphs[cg_i].order.append(self.post_order[i])
            for b in range(min(len(self.buses), self.compiled_graphs[cg_i].max_buses)):
                self.compiled_graphs[cg_i].target_gains[b] = self.buses[b].gain
                self.compiled_graphs[cg_i].muted[b] = self.buses[b].muted

    @staticmethod
    def _free_retired_cmd(rcmd: AudioCmd):
        var ptr_addr = _unpack_ptr_from_cmd(rcmd)
        if ptr_addr == 0:
            return
        if rcmd.kind == _RETIRE_RAW_PTR:
            audio_heap_free(ptr_addr)
        elif rcmd.kind == _RETIRE_BOX_CLIP:
            _heap_box_free[AudioAssetSlot](
                Pointer[AudioAssetSlot, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )
        elif rcmd.kind == _RETIRE_BOX_BUS:
            _heap_box_free[AudioBus](
                Pointer[AudioBus, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )
        elif rcmd.kind == _RETIRE_BOX_STEM:
            _heap_box_free[CyclesStemNode](
                Pointer[CyclesStemNode, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )
        elif rcmd.kind == _RETIRE_BOX_TRANSITION:
            _heap_box_free[_StemTransitionPayload](
                Pointer[_StemTransitionPayload, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )
        elif rcmd.kind == _RETIRE_BOX_ATTEN:
            _heap_box_free[AttenuationPreset](
                Pointer[AttenuationPreset, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )
        elif rcmd.kind == _RETIRE_BOX_CONV_IR:
            _heap_box_free[PrebakedConvolutionIr](
                Pointer[PrebakedConvolutionIr, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )
        elif rcmd.kind == _RETIRE_BOX_NUPOLA_IR:
            _heap_box_free[PrebakedNupolaIr](
                Pointer[PrebakedNupolaIr, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )
        elif rcmd.kind == _RETIRE_BOX_MIX_GRAPH:
            _heap_box_free[MixGraph](
                Pointer[MixGraph, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )
        elif rcmd.kind == _RETIRE_BOX_MIX_SNAPSHOT:
            _heap_box_free[MixSnapshot](
                Pointer[MixSnapshot, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )
        elif rcmd.kind == _RETIRE_BOX_FX_SLOT:
            _heap_box_free[DspEffectSlot](
                Pointer[DspEffectSlot, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )
        elif rcmd.kind == _RETIRE_BOX_FOLEY_ASSET:
            _heap_box_free[FoleyMaterialAsset](
                Pointer[FoleyMaterialAsset, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )
        elif rcmd.kind == _RETIRE_BOX_FOA_NUPOLA_IR:
            _heap_box_free[PrebakedFoaNupolaIr](
                Pointer[PrebakedFoaNupolaIr, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )
        elif rcmd.kind == _RETIRE_BOX_STEM_BANK:
            _heap_box_free[SampleBank](
                Pointer[SampleBank, MutAnyOrigin](
                    unsafe_from_address=ptr_addr
                )
            )

    def _flush_retire_overflow(mut self):
        """Drains staged RT retirements into `retire_ring` without allocating."""
        while self.retire_overflow_head < len(self.retire_overflow):
            if not self.retire_ring.push(self.retire_overflow[self.retire_overflow_head]):
                break
            self.retire_overflow_head += 1
        if self.retire_overflow_head >= len(self.retire_overflow):
            self.retire_overflow.clear()
            self.retire_overflow_head = 0
        elif self.retire_overflow_head > 0 and self.retire_overflow_head * 2 >= len(self.retire_overflow):
            var rem = len(self.retire_overflow) - self.retire_overflow_head
            for i in range(rem):
                self.retire_overflow[i] = self.retire_overflow[self.retire_overflow_head + i]
            self.retire_overflow.resize(rem, AudioCmd())
            self.retire_overflow_head = 0

    @always_inline
    def _retire_ptr(mut self, kind: UInt32, addr: Int):
        """Queues a raw pointer or boxed payload for main-thread reclamation (checks `retire_ring`,
        pre-allocated `retire_overflow`, and lock-free `retire_spill_ring` — NEVER calls `free()` on RT thread)."""
        if addr == 0:
            return
        self._flush_retire_overflow()
        var rcmd = AudioCmd()
        rcmd.kind = kind
        _pack_ptr_into_cmd(rcmd, addr)
        if self.retire_overflow_head == len(self.retire_overflow):
            if self.retire_ring.push(rcmd):
                return
        # Ring is full: stage in pre-allocated overflow buffer (zero RT alloc / zero RT free).
        if len(self.retire_overflow) >= self.retire_overflow_cap and self.retire_overflow_head > 0:
            var rem = len(self.retire_overflow) - self.retire_overflow_head
            for i in range(rem):
                self.retire_overflow[i] = self.retire_overflow[self.retire_overflow_head + i]
            self.retire_overflow.resize(rem, AudioCmd())
            self.retire_overflow_head = 0
        if len(self.retire_overflow) < self.retire_overflow_cap:
            self.retire_overflow.append(rcmd)
            return
        # Secondary lock-free spill ring drained on main/control thread (never calls free() on RT thread!).
        if self.retire_spill_ring.push(rcmd):
            return
        self.retire_deferred_overflow_count += 1

    def drain_retired_main_thread(mut self) -> Int:
        """Called ONLY from the main/caller thread (or after RT thread joins) to free retired payloads."""
        var freed = 0
        var rcmd = AudioCmd()
        while self.retire_ring.pop(rcmd):
            if _unpack_ptr_from_cmd(rcmd) == 0:
                continue
            Self._free_retired_cmd(rcmd)
            freed += 1
        while self.retire_spill_ring.pop(rcmd):
            if _unpack_ptr_from_cmd(rcmd) == 0:
                continue
            Self._free_retired_cmd(rcmd)
            freed += 1
        return freed

    def _drain_commands(mut self):
        self._flush_retire_overflow()
        var cmd = AudioCmd()
        while self.cmd_ring.pop(cmd):
            var k = cmd.kind
            if k == CMD_INSTALL_CLIP:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var p = Pointer[AudioAssetSlot, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                    var slot = _heap_box_take_nofree[AudioAssetSlot](p)
                    var aid = max(0, Int(cmd.asset_id))
                    if aid >= MAX_RT_CLIPS:
                        _heap_box_put[AudioAssetSlot](p, slot^)
                        self._retire_ptr(_RETIRE_BOX_CLIP, ptr_addr)
                        continue
                    while len(self.rt_clips) <= aid:
                        self.rt_clips.append(AudioAssetSlot())
                    if slot.kind == ASSET_KIND_QOA and slot.valid:
                        if len(self.rt_qoa) < MAX_RT_QOA:
                            var q_idx = len(self.rt_qoa)
                            self.rt_qoa.append(slot.qoa^)
                            slot.qoa = QoaAsset()
                            slot.qoa_index = q_idx
                        else:
                            slot.valid = False
                    # Move-swap old slot out into `slot` (zero deep-copy, zero RT free).
                    swap(self.rt_clips[aid], slot)
                    if slot.valid or len(slot.pcm) > 0 or len(slot.qoa.bytes) > 0:
                        _heap_box_put[AudioAssetSlot](p, slot^)
                        self._retire_ptr(_RETIRE_BOX_CLIP, ptr_addr)
                    else:
                        self._retire_ptr(_RETIRE_RAW_PTR, ptr_addr)
            elif k == CMD_ADD_BUS:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var p = Pointer[AudioBus, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                    var new_bus = _heap_box_take_nofree[AudioBus](p)
                    var bid = max(0, Int(cmd.bus_id))
                    if bid >= MAX_AUDIO_BUSES or bid > len(self.buses):
                        _heap_box_put[AudioBus](p, new_bus^)
                        self._retire_ptr(_RETIRE_BOX_BUS, ptr_addr)
                        continue
                    if bid == len(self.buses):
                        self.buses.append(new_bus^)
                        self._retire_ptr(_RETIRE_RAW_PTR, ptr_addr)
                    else:
                        swap(self.buses[bid], new_bus)
                        _heap_box_put[AudioBus](p, new_bus^)
                        self._retire_ptr(_RETIRE_BOX_BUS, ptr_addr)
                    self.rebuild_topology()
            elif k == CMD_CONFIG_BUS:
                var b = Int(cmd.bus_id)
                if b >= 0 and b < len(self.buses):
                    var sub = cmd.flags
                    if sub == _BUS_CFG_GAIN_MUTE:
                        if cmd.p0 >= Float32(0.0):
                            self.buses[b].gain = cmd.p0
                            self.compiled_graphs[self.active_compiled_graph].target_gains[b] = cmd.p0
                        if cmd.p1 >= Float32(0.0):
                            var is_m = cmd.p1 > Float32(0.5)
                            self.buses[b].muted = is_m
                            self.compiled_graphs[self.active_compiled_graph].muted[b] = is_m
                    elif sub == _BUS_CFG_EQ_DB:
                        self.buses[b].set_eq_db(cmd.p0, cmd.p1, cmd.p2)
                    elif sub == _BUS_CFG_COMPRESSOR:
                        self.buses[b].comp_enabled = cmd.p0 > Float32(0.5)
                        self.buses[b].comp_threshold_db = cmd.p1
                        self.buses[b].comp_ratio = max(Float32(1.0), cmd.p2)
                        self.buses[b].comp_makeup_gain = max(
                            Float32(0.0), cmd.p3
                        )
                    elif sub == _BUS_CFG_SIDECHAIN:
                        self.buses[b].configure_sidechain(
                            Int(cmd.slot), cmd.p0, cmd.p1
                        )
                        self.rebuild_topology()
                    elif sub == _BUS_CFG_AUX_SEND:
                        var z = Int(cmd.slot)
                        if z >= 0 and z < AUX_REVERB_ZONES:
                            self.buses[b].aux_sends[z] = max(
                                Float32(0.0), cmd.p0
                            )
                    elif sub == _BUS_CFG_PAUSE:
                        if cmd.p0 >= Float32(0.0):
                            self.buses[b].paused = cmd.p0 > Float32(0.5)
                        if cmd.p1 >= Float32(0.0):
                            self.buses[b].pause_exempt = cmd.p1 > Float32(0.5)
            elif k == CMD_CONFIG_MASTER:
                var sub = cmd.flags
                if sub == _MASTER_CFG_DC_BLOCKER:
                    self.dc_enabled = cmd.p0 > Float32(0.5)
                elif sub == _MASTER_CFG_AUX_GAIN:
                    var z = Int(cmd.slot)
                    if z >= 0 and z < AUX_REVERB_ZONES:
                        var g = max(Float32(0.0), cmd.p0)
                        self.aux_gains[z] = g
                        self.reverb_target_wet[z] = g
                elif sub == _MASTER_CFG_LIMITER_CEIL:
                    self.limiter.set_ceiling_db(cmd.p0)
            elif k == CMD_ADD_PCM_STREAM:
                var ring = PcmStreamRing()
                ring.base = _unpack_ptr_from_cmd(cmd)
                ring.capacity = Int(cmd.slot)
                var found = -1
                for pi in range(len(self.pcm_streams)):
                    if self.pcm_streams[pi].base == ring.base:
                        found = pi
                if found < 0:
                    self.pcm_streams.append(ring)
                    self.pcm_stream_bus.append(Int(cmd.bus_id))
                    self.pcm_stream_gain.append(cmd.p2)
                else:
                    self.pcm_stream_bus[found] = Int(cmd.bus_id)
                    self.pcm_stream_gain[found] = cmd.p2
            elif k == CMD_ADD_STEM:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var p = Pointer[CyclesStemNode, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                    var node = _heap_box_take_nofree[CyclesStemNode](p)
                    var sid = max(0, Int(cmd.slot))
                    if sid >= MAX_CYCLES_STEMS or sid > len(self.cycles_stem):
                        _heap_box_put[CyclesStemNode](p, node^)
                        self._retire_ptr(_RETIRE_BOX_STEM, ptr_addr)
                        continue
                    if sid == len(self.cycles_stem):
                        self.cycles_stem.append(node^)
                        self._retire_ptr(_RETIRE_RAW_PTR, ptr_addr)
                    else:
                        swap(self.cycles_stem[sid], node)
                        _heap_box_put[CyclesStemNode](p, node^)
                        self._retire_ptr(_RETIRE_BOX_STEM, ptr_addr)
            elif k == CMD_TRANSITION_STEM:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var sid = Int(cmd.slot)
                    if sid >= 0 and sid < len(self.cycles_stem):
                        var p = Pointer[_StemTransitionPayload, MutAnyOrigin](
                            unsafe_from_address=ptr_addr
                        )
                        var tr = _heap_box_take_nofree[_StemTransitionPayload](p)
                        var xfade = tr.crossfade_cycles
                        # Zero-alloc RT-thread swap: O(1) move-swap of main-thread-prepared
                        # Program, SampleBank, and SynthDefs; old objects retired to main thread (#055/#061)
                        _ = self.cycles_stem[sid].queue_quantized_transition_swap(
                            tr.program,
                            tr.preloaded_bank,
                            tr.has_bank,
                            tr.synthdefs,
                            tr.has_synthdefs,
                            xfade,
                        )
                        _heap_box_put[_StemTransitionPayload](p, tr^)
                        self._retire_ptr(_RETIRE_BOX_TRANSITION, ptr_addr)
                    else:
                        self._retire_ptr(_RETIRE_BOX_TRANSITION, ptr_addr)
            elif k == CMD_SWAP_STEM_BANK:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var sid = Int(cmd.slot)
                    if sid >= 0 and sid < len(self.cycles_stem):
                        var p = Pointer[SampleBank, MutAnyOrigin](
                            unsafe_from_address=ptr_addr
                        )
                        var staged_bank = _heap_box_take_nofree[SampleBank](p)
                        _ = self.cycles_stem[sid].swap_staging_bank(staged_bank)
                        _heap_box_put[SampleBank](p, staged_bank^)
                        self._retire_ptr(_RETIRE_BOX_STEM_BANK, ptr_addr)
                    else:
                        self._retire_ptr(_RETIRE_BOX_STEM_BANK, ptr_addr)
            elif k == ACMD_PLAY:
                var s = Int(cmd.slot)
                if (
                    s >= 0
                    and s < MAX_LOGICAL_EMITTERS
                    and cmd.asset_id >= 0
                    and Int(cmd.asset_id) < len(self.rt_clips)
                ):
                    ref em = self.emitters[s]
                    em.active = True
                    em.generation = cmd.generation
                    em.asset_id = Int(cmd.asset_id)
                    em.bus_id = max(
                        0, min(len(self.buses) - 1, Int(cmd.bus_id))
                    )
                    em.looping = (cmd.flags & AFLAG_LOOPING) != 0
                    em.spatial = (cmd.flags & AFLAG_SPATIAL) != 0
                    em.direct_stereo = (cmd.flags & AFLAG_DIRECT_STEREO) != 0
                    if em.spatial:
                        em.pos = Vec3(cmd.p0, cmd.p1, cmd.p2)
                        em.vel = Vec3(cmd.p3, cmd.p4, cmd.p5)
                        em.ref_dist = max(Float32(0.5), cmd.p8)
                        if (cmd.flags & AFLAG_HAS_PRIORITY) != 0:
                            em.max_dist = max(em.ref_dist + Float32(5.0), cmd.p9)
                            em.priority = max(
                                1,
                                Int((cmd.flags >> AFLAG_PRIORITY_SHIFT) & AFLAG_PRIORITY_MASK),
                            )
                        else:
                            em.max_dist = max(
                                em.ref_dist + Float32(5.0), floor(cmd.p9)
                            )
                            em.priority = max(
                                1,
                                Int(
                                    (cmd.p9 - floor(cmd.p9)) * Float32(1000.0)
                                    + Float32(0.5)
                                ),
                            )
                    else:
                        em.pan_2d = cmd.p0
                        if (cmd.flags & AFLAG_HAS_PRIORITY) != 0:
                            em.priority = max(
                                1,
                                Int((cmd.flags >> AFLAG_PRIORITY_SHIFT) & AFLAG_PRIORITY_MASK),
                            )
                        else:
                            em.priority = 2
                    em.volume = max(Float32(0.0), cmd.p6) if not (isnan(cmd.p6) or isinf(cmd.p6)) else Float32(1.0)
                    em.pitch = _sanitize_pitch(cmd.p7)
                    em.occlusion_gain = 1.0
                    em.occlusion_cutoff_hz = CLEAR_CUTOFF_HZ
                    em.obstruction_factor = 0.0
                    em.use_virtual_pos = False
                    em.virtual_pos = Vec3()
                    em.virtual_frame_pos = 0.0
                    em.paused = False
                    em.stopping = False
                    em.env_gain = 1.0
                    em.stop_rate = 1.0
                    em.atten_id = -1
                    em.cone_dir = Vec3()
                    em.rtpc_gain = 1.0
                    em.rtpc_pitch = 1.0
                    em.user_cutoff_hz = CLEAR_CUTOFF_HZ
                    em.start_sample_frame = cmd.target_sample_frame()
                    em.live_pcm_frac = 0.0
                    em.live_pcm_prev = 0.0
                    em.live_pcm_cur = 0.0
                    em.stream_ch = -1
                    if (cmd.flags & AFLAG_STREAM) != 0 and self.stream_ctrl_addr != 0:
                        var sch = Int((cmd.flags >> 8) & 0xFF)
                        if sch < STREAM_MAX_CHANNELS:
                            var st = stream_load(self.stream_ctrl_addr, sch, _SC_STATE)
                            if st == STREAM_STATE_ARMED:
                                stream_store(self.stream_ctrl_addr, sch, _SC_STATE, STREAM_STATE_ACTIVE)
                                em.stream_ch = sch
            elif k == ACMD_SEEK_STREAM:
                var s = Int(cmd.slot)
                var ch = Int(cmd.asset_id)
                if ch >= 0 and ch < STREAM_MAX_CHANNELS and self.stream_ctrl_addr != 0:
                    if (
                        s >= 0 and s < MAX_LOGICAL_EMITTERS and self.emitters[s].active
                        and self.emitters[s].generation == cmd.generation and self.emitters[s].stream_ch >= 0
                    ):
                        self.emitters[s].virtual_frame_pos = Float64(cmd.flags)
                        self.emitters[s].stream_ch = ch
                        stream_store(self.stream_ctrl_addr, ch, _SC_STATE, STREAM_STATE_ACTIVE)
                    else:
                        stream_store(self.stream_ctrl_addr, ch, _SC_STATE, STREAM_STATE_RELEASING)
            elif k == ACMD_STOP:
                var s = Int(cmd.slot)
                if s >= 0 and s < MAX_LOGICAL_EMITTERS:
                    if self.emitters[s].generation == cmd.generation:
                        var fade_s = cmd.p0
                        if fade_s > Float32(1.0e-4) and isfinite(fade_s) and self.emitters[s].active:
                            self.emitters[s].stopping = True
                            self.emitters[s].stop_rate = Float32(1.0) / max(Float32(1.0), fade_s * self.sr_f)
                        else:
                            self.emitters[s].active = False
            elif k == ACMD_PAUSE:
                var s = Int(cmd.slot)
                if (
                    s >= 0
                    and s < MAX_LOGICAL_EMITTERS
                    and self.emitters[s].generation == cmd.generation
                ):
                    self.emitters[s].paused = cmd.p0 > Float32(0.5)
            elif k == ACMD_GLOBAL_PAUSE:
                self.global_paused = cmd.p0 > Float32(0.5)
            elif k == ACMD_SET_VOICE_PARAMS:
                var s = Int(cmd.slot)
                if (
                    s >= 0
                    and s < MAX_LOGICAL_EMITTERS
                    and self.emitters[s].active
                    and self.emitters[s].generation == cmd.generation
                ):
                    if cmd.p0 >= Float32(0.0) and isfinite(cmd.p0):
                        self.emitters[s].rtpc_gain = min(Float32(16.0), cmd.p0)
                    if cmd.p1 > Float32(0.0) and isfinite(cmd.p1):
                        self.emitters[s].rtpc_pitch = _sanitize_pitch(cmd.p1)
                    if cmd.p2 > Float32(0.0) and isfinite(cmd.p2):
                        self.emitters[s].user_cutoff_hz = max(Float32(20.0), min(CLEAR_CUTOFF_HZ, cmd.p2))
            elif k == CMD_INSTALL_ATTEN:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var p = Pointer[AttenuationPreset, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                    var preset = _heap_box_take_nofree[AttenuationPreset](p)
                    var pid = max(0, Int(cmd.asset_id))
                    if pid >= MAX_RT_ATTEN:
                        _heap_box_put[AttenuationPreset](p, preset^)
                        self._retire_ptr(_RETIRE_BOX_ATTEN, ptr_addr)
                        continue
                    while len(self.rt_atten) <= pid:
                        self.rt_atten.append(AttenuationPreset())
                    self.rt_atten[pid] = preset^
                    self._retire_ptr(_RETIRE_RAW_PTR, ptr_addr)
            elif k == ACMD_SET_EMITTER_ATTEN:
                var s = Int(cmd.slot)
                if (
                    s >= 0
                    and s < MAX_LOGICAL_EMITTERS
                    and self.emitters[s].generation == cmd.generation
                ):
                    var pid = Int(cmd.asset_id)
                    if pid >= 0 and pid < len(self.rt_atten):
                        self.emitters[s].atten_id = pid
                        self.emitters[s].ref_dist = self.rt_atten[pid].min_dist
                        self.emitters[s].max_dist = self.rt_atten[pid].max_dist
                    else:
                        self.emitters[s].atten_id = -1
                    self.emitters[s].cone_dir = Vec3(cmd.p0, cmd.p1, cmd.p2)
            elif k == ACMD_UPDATE_EMITTER:
                var s = Int(cmd.slot)
                if (
                    s >= 0
                    and s < MAX_LOGICAL_EMITTERS
                    and self.emitters[s].active
                    and self.emitters[s].generation == cmd.generation
                ):
                    self.emitters[s].pos = Vec3(cmd.p0, cmd.p1, cmd.p2)
                    self.emitters[s].vel = Vec3(cmd.p3, cmd.p4, cmd.p5)
                    if cmd.p6 >= Float32(0.0) and not (isnan(cmd.p6) or isinf(cmd.p6)):
                        self.emitters[s].volume = cmd.p6
                    if cmd.p7 > Float32(0.0) and not isnan(cmd.p7):
                        self.emitters[s].pitch = _sanitize_pitch(cmd.p7)
            elif k == ACMD_SET_OCCLUSION:
                var s = Int(cmd.slot)
                if (
                    s >= 0
                    and s < MAX_LOGICAL_EMITTERS
                    and self.emitters[s].active
                    and self.emitters[s].generation == cmd.generation
                ):
                    if (cmd.flags & UInt32(4)) != 0:
                        if (cmd.flags & UInt32(8)) != 0:
                            self.emitters[s].er_count = 0
                        var tidx = Int(cmd.asset_id)
                        if tidx >= 0 and tidx < VOICE_ER_MAX_TAPS:
                            var d_sec = cmd.p0 if isfinite(cmd.p0) else Float32(0.01)
                            self.emitters[s].er_delay_sec[tidx] = max(Float32(0.001), min(Float32(0.084), d_sec))
                            self.emitters[s].er_dir_x[tidx] = cmd.p1 if isfinite(cmd.p1) else Float32(0.0)
                            self.emitters[s].er_dir_y[tidx] = cmd.p2 if isfinite(cmd.p2) else Float32(0.0)
                            self.emitters[s].er_dir_z[tidx] = cmd.p3 if isfinite(cmd.p3) else Float32(-1.0)
                            self.emitters[s].er_gain_low[tidx] = max(Float32(0.0), min(Float32(2.0), cmd.p4 if isfinite(cmd.p4) else Float32(0.0)))
                            self.emitters[s].er_gain_mid[tidx] = max(Float32(0.0), min(Float32(2.0), cmd.p5 if isfinite(cmd.p5) else Float32(0.0)))
                            self.emitters[s].er_gain_high[tidx] = max(Float32(0.0), min(Float32(2.0), cmd.p6 if isfinite(cmd.p6) else Float32(0.0)))
                            if tidx + 1 > self.emitters[s].er_count:
                                self.emitters[s].er_count = tidx + 1
                    else:
                        self.emitters[s].occlusion_gain = max(
                            Float32(0.0), min(Float32(1.0), cmd.p0)
                        )
                        self.emitters[s].occlusion_cutoff_hz = max(
                            Float32(120.0), min(CLEAR_CUTOFF_HZ, cmd.p1)
                        )
                        self.emitters[s].obstruction_factor = max(
                            Float32(0.0), min(Float32(1.0), cmd.p2)
                        )
                        if (cmd.flags & UInt32(1)) != 0:
                            self.emitters[s].use_virtual_pos = True
                            self.emitters[s].virtual_pos = Vec3(cmd.p3, cmd.p4, cmd.p5)
                        else:
                            self.emitters[s].use_virtual_pos = False
                        if (cmd.flags & UInt32(2)) != 0:
                            self.emitters[s].occ_gain_low = max(Float32(0.0), min(Float32(2.0), cmd.p6 if isfinite(cmd.p6) else self.emitters[s].occlusion_gain))
                            self.emitters[s].occ_gain_mid = max(Float32(0.0), min(Float32(2.0), cmd.p7 if isfinite(cmd.p7) else self.emitters[s].occlusion_gain))
                            self.emitters[s].occ_gain_high = max(Float32(0.0), min(Float32(2.0), cmd.p8 if isfinite(cmd.p8) else self.emitters[s].occlusion_gain))
                            self.emitters[s].occ_3band_active = True
                        else:
                            self.emitters[s].occ_3band_active = False
            elif k == ACMD_SET_LISTENER_POS_VEL:
                self.listener_pos = Vec3(cmd.p0, cmd.p1, cmd.p2)
                self.listener_vel = Vec3(cmd.p3, cmd.p4, cmd.p5)
            elif k == ACMD_SET_LISTENER_BASIS_FWD_RIGHT:
                var fwd_v = Vec3(cmd.p0, cmd.p1, cmd.p2)
                var right_v = Vec3(cmd.p3, cmd.p4, cmd.p5)
                var up_v = Vec3(cmd.p6, cmd.p7, cmd.p8)
                if fwd_v.length_squared() > Float32(1.0e-6):
                    self.listener_fwd = fwd_v.normalized()
                if right_v.length_squared() > Float32(1.0e-6):
                    self.listener_right = right_v.normalized()
                if up_v.length_squared() > Float32(1.0e-6):
                    self.listener_up = up_v.normalized()
            elif k == ACMD_SET_BUS_GAIN:
                var b = Int(cmd.bus_id)
                if b >= 0 and b < len(self.buses):
                    var g = max(Float32(0.0), cmd.p0)
                    self.buses[b].gain = g
                    self.compiled_graphs[self.active_compiled_graph].target_gains[b] = g
            elif k == ACMD_SET_ROOM_PROBE:
                var z = max(0, min(AUX_REVERB_ZONES - 1, Int(cmd.slot)))
                var fb_in = cmd.p0 if isfinite(cmd.p0) else self.reverb_target_fb[z]
                var dp_in = cmd.p1 if isfinite(cmd.p1) else self.reverb_target_damp[z]
                var wt_in = cmd.p2 if isfinite(cmd.p2) else self.reverb_target_wet[z]
                var tgt_fb = max(Float32(0.1), min(Float32(0.93), fb_in))
                var tgt_dp = max(Float32(0.05), min(Float32(0.95), dp_in))
                var tgt_wt = max(Float32(0.0), min(Float32(1.5), wt_in))
                self.reverb_target_fb[z] = tgt_fb
                self.reverb_target_damp[z] = tgt_dp
                self.reverb_target_wet[z] = tgt_wt
                if isfinite(cmd.p3) and cmd.p3 > Float32(0.0):
                    self.active_rt60_local = max(Float32(0.05), min(Float32(12.0), cmd.p3))
                else:
                    # Estimate RT60 from FDN feedback: g = exp(-6.907755 * 0.0432 / RT60)
                    var ln_fb = log10(Float64(max(Float32(0.05), tgt_fb))) * 2.302585093
                    if ln_fb < -1.0e-5:
                        self.active_rt60_local = Float32(max(0.08, min(12.0, -0.298415 / ln_fb)))
            elif k == ACMD_SET_CYCLES_CTRL:
                var stem_i = Int(cmd.slot)
                var cslot = Int(cmd.flags)
                var cval = cmd.p0
                if stem_i < 0:
                    for si in range(len(self.cycles_stem)):
                        self.cycles_stem[si].engine_a.set_ctrl(cslot, cval)
                        self.cycles_stem[si].engine_b.set_ctrl(cslot, cval)
                elif stem_i < len(self.cycles_stem):
                    self.cycles_stem[stem_i].engine_a.set_ctrl(cslot, cval)
                    self.cycles_stem[stem_i].engine_b.set_ctrl(cslot, cval)
            elif k == ACMD_SET_CYCLES_STEM_PARAMS:
                var stem_i = Int(cmd.slot)
                for si in range(len(self.cycles_stem)):
                    if stem_i >= 0 and si != stem_i:
                        continue
                    if isfinite(cmd.p0) and cmd.p0 >= Float32(0.0):
                        self.cycles_stem[si].gain = min(Float32(4.0), cmd.p0)
                    if isfinite(cmd.p1) and cmd.p1 > Float32(0.0):
                        self.cycles_stem[si].engine_a.set_cps(Float64(cmd.p1))
                        self.cycles_stem[si].engine_b.set_cps(Float64(cmd.p1))
                    if isfinite(cmd.p2) and cmd.p2 > Float32(0.0):
                        self.cycles_stem[si].engine_a.set_live_modulation(-1.0, cmd.p2)
                        self.cycles_stem[si].engine_b.set_live_modulation(-1.0, cmd.p2)
            elif k == ACMD_FOLEY_IMPACT:
                var mat_id = Int(cmd.slot)
                var other_mat = Int(cmd.asset_id)
                var imp = cmd.p0 if isfinite(cmd.p0) else Float32(0.0)
                var spd = cmd.p1 if isfinite(cmd.p1) else Float32(2.0)
                var mass = cmd.p2 if (isfinite(cmd.p2) and cmd.p2 > Float32(0.0)) else Float32(1.0)
                var pan = cmd.p3 if isfinite(cmd.p3) else Float32(0.0)
                var is_spatial = (cmd.flags & UInt32(1)) != 0
                var occ_g = cmd.p7 if (isfinite(cmd.p7) and cmd.p7 > Float32(0.0)) else Float32(1.0)
                var occ_cut = cmd.p8 if (isfinite(cmd.p8) and cmd.p8 > Float32(0.0)) else CLEAR_CUTOFF_HZ
                var pkey = UInt64(cmd.generation)
                var fslot = self.foley_bank.trigger_impact(
                    mat_id, imp, spd, mass, pan, other_mat, pkey
                )
                if fslot >= 0 and is_spatial:
                    var wp = Vec3(
                        cmd.p4 if isfinite(cmd.p4) else Float32(0.0),
                        cmd.p5 if isfinite(cmd.p5) else Float32(0.0),
                        cmd.p6 if isfinite(cmd.p6) else Float32(0.0),
                    )
                    self.foley_bank.set_impact_spatial(fslot, wp, True, occ_g, occ_cut)
            elif k == ACMD_FOLEY_CONTINUOUS:
                var mat_id = Int(cmd.slot)
                var norm_imp = cmd.p0 if isfinite(cmd.p0) else Float32(0.0)
                var spd = cmd.p1 if isfinite(cmd.p1) else Float32(0.0)
                var mass = cmd.p2 if (isfinite(cmd.p2) and cmd.p2 > Float32(0.0)) else Float32(1.0)
                var pan = cmd.p3 if isfinite(cmd.p3) else Float32(0.0)
                var is_spatial = (cmd.flags & UInt32(1)) != 0
                var occ_g = cmd.p7 if (isfinite(cmd.p7) and cmd.p7 > Float32(0.0)) else Float32(1.0)
                var occ_cut = cmd.p8 if (isfinite(cmd.p8) and cmd.p8 > Float32(0.0)) else CLEAR_CUTOFF_HZ
                var ckey = UInt64(cmd.generation)
                var is_roll = (cmd.flags & UInt32(2)) != 0
                var cslot = (
                    self.foley_bank.update_roll(ckey, mat_id, norm_imp, spd, mass, pan)
                    if is_roll
                    else self.foley_bank.update_scrape(ckey, mat_id, norm_imp, spd, mass, pan)
                )
                if cslot >= 0 and is_spatial:
                    var wp = Vec3(
                        cmd.p4 if isfinite(cmd.p4) else Float32(0.0),
                        cmd.p5 if isfinite(cmd.p5) else Float32(0.0),
                        cmd.p6 if isfinite(cmd.p6) else Float32(0.0),
                    )
                    self.foley_bank.set_cont_spatial(cslot, wp, True, occ_g, occ_cut)
            elif k == ACMD_FOLEY_SPLASH:
                var imp = cmd.p0 if isfinite(cmd.p0) else Float32(0.0)
                var spd = cmd.p1 if isfinite(cmd.p1) else Float32(3.0)
                var mass = cmd.p2 if (isfinite(cmd.p2) and cmd.p2 > Float32(0.0)) else Float32(1.0)
                var pan = cmd.p3 if isfinite(cmd.p3) else Float32(0.0)
                var is_spatial = (cmd.flags & UInt32(1)) != 0
                var occ_g = cmd.p7 if (isfinite(cmd.p7) and cmd.p7 > Float32(0.0)) else Float32(1.0)
                var occ_cut = cmd.p8 if (isfinite(cmd.p8) and cmd.p8 > Float32(0.0)) else CLEAR_CUTOFF_HZ
                var sslot = self.foley_bank.trigger_splash(
                    imp, spd, mass, pan, UInt64(cmd.generation)
                )
                if sslot >= 0 and is_spatial:
                    var wp = Vec3(
                        cmd.p4 if isfinite(cmd.p4) else Float32(0.0),
                        cmd.p5 if isfinite(cmd.p5) else Float32(0.0),
                        cmd.p6 if isfinite(cmd.p6) else Float32(0.0),
                    )
                    self.foley_bank.set_cont_spatial(sslot, wp, True, occ_g, occ_cut)
            elif k == ACMD_REGISTER_FOLEY_ASSET:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var p = Pointer[FoleyMaterialAsset, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                    var asset = _heap_box_take_nofree[FoleyMaterialAsset](p)
                    _ = self.foley_bank.register_foley_asset_at(Int(cmd.slot), asset)
                    _heap_box_put[FoleyMaterialAsset](p, asset^)
                    self._retire_ptr(_RETIRE_BOX_FOLEY_ASSET, ptr_addr)
            elif k == ACMD_INSTALL_FOA_NUPOLA_IR:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var p = Pointer[PrebakedFoaNupolaIr, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                    var pre = _heap_box_take_nofree[PrebakedFoaNupolaIr](p)
                    self.foa_convolver.swap_prebaked_ir(pre)
                    self.foa_convolver_wet = pre.wet_mix
                    self.foa_convolver_enabled = self.foa_convolver.has_ir()
                    _heap_box_put[PrebakedFoaNupolaIr](p, pre^)
                    self._retire_ptr(_RETIRE_BOX_FOA_NUPOLA_IR, ptr_addr)
            elif k == ACMD_SET_HRIR_BINAURAL_MODE:
                self.use_hrir_binaural = (cmd.flags & UInt32(1)) != 0
                self.use_hoa_mode = (cmd.flags & UInt32(2)) != 0
            elif k == ACMD_SET_BIOME_WEATHER:
                self.biome_enabled = (cmd.flags & UInt32(1)) != 0
                var mat_id = Int(cmd.slot)
                var w = BiomeWeatherState()
                w.wind_speed_mps = cmd.p0 if isfinite(cmd.p0) else Float32(0.0)
                w.wind_dir = Vec3(
                    cmd.p1 if isfinite(cmd.p1) else Float32(1.0),
                    cmd.p2 if isfinite(cmd.p2) else Float32(0.0),
                    cmd.p3 if isfinite(cmd.p3) else Float32(0.0),
                )
                w.gustiness = cmd.p4 if isfinite(cmd.p4) else Float32(0.0)
                w.rain_intensity = cmd.p5 if isfinite(cmd.p5) else Float32(0.0)
                w.foliage_density = cmd.p6 if isfinite(cmd.p6) else Float32(0.0)
                w.wetness = cmd.p7 if isfinite(cmd.p7) else Float32(0.0)
                w.time_of_day_01 = cmd.p8 if isfinite(cmd.p8) else Float32(0.5)
                w.surface_material_id = mat_id if mat_id >= 0 else FOLEY_MAT_STONE
                self.biome_weather = w
                if isfinite(cmd.p9) and cmd.p9 >= Float32(0.0):
                    self.biome_gain = min(Float32(4.0), cmd.p9)
            elif k == ACMD_UPDATE_VEHICLE_AUDIO:
                var vs = Int(cmd.slot)
                if vs >= 0 and vs < MAX_VEHICLE_AUDIO_SLOTS:
                    self.vehicle_active[vs] = (cmd.flags & UInt32(1)) != 0
                    var grounded = Int(cmd.asset_id)
                    self.vehicle_tels[vs] = VehicleAudioTelemetry(
                        cmd.p0 if isfinite(cmd.p0) else Float32(850.0),
                        cmd.p1 if isfinite(cmd.p1) else Float32(0.0),
                        cmd.p2 if isfinite(cmd.p2) else Float32(0.0),
                        cmd.p3 if isfinite(cmd.p3) else Float32(0.0),
                        cmd.p4 if isfinite(cmd.p4) else Float32(0.0),
                        max(0, grounded),
                    )
                    self.vehicle_positions[vs] = Vec3(
                        cmd.p5 if isfinite(cmd.p5) else Float32(0.0),
                        cmd.p6 if isfinite(cmd.p6) else Float32(0.0),
                        cmd.p7 if isfinite(cmd.p7) else Float32(0.0),
                    )
                    if isfinite(cmd.p8) and cmd.p8 >= Float32(0.0):
                        self.vehicle_gains[vs] = min(Float32(4.0), cmd.p8)
            elif k == ACMD_SET_FOA_DECODE_MODE:
                self.foa_binaural = (cmd.flags & UInt32(1)) != 0
            elif k == ACMD_INSTALL_CONVOLVER_IR:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var p = Pointer[PrebakedConvolutionIr, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                    var pre = _heap_box_take_nofree[PrebakedConvolutionIr](p)
                    self.convolver.swap_prebaked_ir(pre)
                    self.convolver_enabled = self.convolver.has_ir()
                    _heap_box_put[PrebakedConvolutionIr](p, pre^)
                    self._retire_ptr(_RETIRE_BOX_CONV_IR, ptr_addr)
            elif k == ACMD_SET_CONVOLVER_PARAMS:
                self.convolver_enabled = (cmd.flags & UInt32(1)) != 0
                if isfinite(cmd.p0) and cmd.p0 >= Float32(0.0):
                    self.convolver.wet_mix = min(Float32(1.0), cmd.p0)
                var z = Int(cmd.slot)
                if z >= 0 and z < AUX_REVERB_ZONES:
                    self.convolver_zone = z
            elif k == ACMD_INSTALL_NUPOLA_IR:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var p = Pointer[PrebakedNupolaIr, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                    var pre = _heap_box_take_nofree[PrebakedNupolaIr](p)
                    self.convolver.swap_prebaked_nupola_ir(pre)
                    self.convolver_enabled = self.convolver.has_ir()
                    _heap_box_put[PrebakedNupolaIr](p, pre^)
                    self._retire_ptr(_RETIRE_BOX_NUPOLA_IR, ptr_addr)
            elif k == ACMD_SWAP_MIX_GRAPH:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var p = Pointer[MixGraph, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                    var mg = _heap_box_take_nofree[MixGraph](p)
                    self.mix_graph_version = mg.version
                    var next_slot = 1 - self.active_compiled_graph
                    self.compiled_graphs[next_slot].version = mg.version
                    self.compiled_graphs[next_slot].bus_count = len(self.buses)
                    for b_init in range(min(len(self.buses), self.compiled_graphs[next_slot].max_buses)):
                        self.compiled_graphs[next_slot].target_gains[b_init] = self.buses[b_init].gain
                        self.compiled_graphs[next_slot].muted[b_init] = self.buses[b_init].muted
                    for ni in range(len(mg.nodes)):
                        var bid = mg.nodes[ni].bus_id
                        if bid >= 0 and bid < len(self.buses):
                            var ng = max(Float32(0.0), mg.nodes[ni].gain)
                            self.buses[bid].parent_bus = mg.nodes[ni].parent_bus
                            self.buses[bid].gain = ng
                            self.buses[bid].muted = mg.nodes[ni].muted
                            self.compiled_graphs[next_slot].target_gains[bid] = ng
                            self.compiled_graphs[next_slot].muted[bid] = mg.nodes[ni].muted
                            swap(self.buses[bid].effect_slots, mg.nodes[ni].effect_slots)
                            swap(self.buses[bid].sends, mg.nodes[ni].sends)
                    self.active_compiled_graph = next_slot
                    self.rebuild_topology()
                    _heap_box_put[MixGraph](p, mg^)
                    self._retire_ptr(_RETIRE_BOX_MIX_GRAPH, ptr_addr)
            elif k == ACMD_APPLY_MIX_SNAPSHOT:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var p = Pointer[MixSnapshot, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                    var snap = _heap_box_take_nofree[MixSnapshot](p)
                    var nb = min(len(self.buses), len(snap.bus_gains))
                    var tot_f = Int(snap.transition_sec * self.sr_f)
                    if tot_f <= 0:
                        self.snap_active = False
                        self.snap_fx_count = 0
                        var cg_cur = self.active_compiled_graph
                        for b in range(nb):
                            self.buses[b].gain = snap.bus_gains[b]
                            self.buses[b].muted = snap.bus_mutes[b]
                            self.compiled_graphs[cg_cur].target_gains[b] = snap.bus_gains[b]
                            self.compiled_graphs[cg_cur].muted[b] = snap.bus_mutes[b]
                        for fi in range(len(snap.fx_targets)):
                            var ft = snap.fx_targets[fi]
                            if ft.bus_id >= 0 and ft.bus_id < len(self.buses) and ft.slot_idx >= 0 and ft.slot_idx < len(self.buses[ft.bus_id].effect_slots):
                                self.buses[ft.bus_id].effect_slots[ft.slot_idx].p0 = ft.p0
                                self.buses[ft.bus_id].effect_slots[ft.slot_idx].p1 = ft.p1
                                self.buses[ft.bus_id].effect_slots[ft.slot_idx].p2 = ft.p2
                                self.buses[ft.bus_id].effect_slots[ft.slot_idx].refresh_params(self.sr_f)
                    else:
                        self.snap_active = True
                        self.snap_elapsed_frames = 0
                        self.snap_total_frames = tot_f
                        for b in range(len(self.buses)):
                            self.snap_start_gains[b] = self.buses[b].gain
                            if b < nb:
                                self.snap_target_gains[b] = snap.bus_gains[b]
                                self.snap_target_mutes[b] = snap.bus_mutes[b]
                            else:
                                self.snap_target_gains[b] = self.buses[b].gain
                                self.snap_target_mutes[b] = self.buses[b].muted
                        self.snap_fx_count = 0
                        for fi in range(min(MAX_SNAP_FX_TARGETS, len(snap.fx_targets))):
                            var ft = snap.fx_targets[fi]
                            if ft.bus_id >= 0 and ft.bus_id < len(self.buses) and ft.slot_idx >= 0 and ft.slot_idx < len(self.buses[ft.bus_id].effect_slots):
                                var k_fx = self.snap_fx_count
                                self.snap_fx_bus[k_fx] = ft.bus_id
                                self.snap_fx_slot[k_fx] = ft.slot_idx
                                self.snap_fx_s0[k_fx] = self.buses[ft.bus_id].effect_slots[ft.slot_idx].p0
                                self.snap_fx_s1[k_fx] = self.buses[ft.bus_id].effect_slots[ft.slot_idx].p1
                                self.snap_fx_s2[k_fx] = self.buses[ft.bus_id].effect_slots[ft.slot_idx].p2
                                self.snap_fx_t0[k_fx] = ft.p0
                                self.snap_fx_t1[k_fx] = ft.p1
                                self.snap_fx_t2[k_fx] = ft.p2
                                self.snap_fx_count += 1
                    _heap_box_put[MixSnapshot](p, snap^)
                    self._retire_ptr(_RETIRE_BOX_MIX_SNAPSHOT, ptr_addr)
            elif k == ACMD_CONFIG_BUS_FX:
                var ptr_addr = _unpack_ptr_from_cmd(cmd)
                if ptr_addr != 0:
                    var p = Pointer[DspEffectSlot, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                    var fx = _heap_box_take_nofree[DspEffectSlot](p)
                    var b = Int(cmd.bus_id)
                    var slot_i = Int(cmd.slot)
                    if b >= 0 and b < len(self.buses):
                        if slot_i < 0:
                            if len(self.buses[b].effect_slots) < MAX_BUS_FX_SLOTS:
                                self.buses[b].effect_slots.append(fx^)
                                self._retire_ptr(_RETIRE_RAW_PTR, ptr_addr)
                                continue
                        elif slot_i < len(self.buses[b].effect_slots):
                            swap(self.buses[b].effect_slots[slot_i], fx)
                    _heap_box_put[DspEffectSlot](p, fx^)
                    self._retire_ptr(_RETIRE_BOX_FX_SLOT, ptr_addr)
            elif k == ACMD_SET_BUS_SEND:
                var b = Int(cmd.bus_id)
                var dst_b = Int(cmd.slot)
                var sg = max(Float32(0.0), cmd.p0) if isfinite(cmd.p0) else Float32(0.0)
                var pre_f = (cmd.flags & UInt32(1)) != 0
                if b >= 0 and b < len(self.buses) and dst_b >= 0 and dst_b < len(self.buses) and dst_b != b:
                    var updated = False
                    for si in range(len(self.buses[b].sends)):
                        if self.buses[b].sends[si].target_bus == dst_b and self.buses[b].sends[si].pre_fader == pre_f:
                            self.buses[b].sends[si].gain = sg
                            updated = True
                            break
                    if not updated and len(self.buses[b].sends) < MAX_BUS_SENDS:
                        self.buses[b].sends.append(MixSend(dst_b, sg, pre_f))
                    self.rebuild_topology()
            elif k == ACMD_SET_PORTAL_OPENNESS:
                if isfinite(cmd.p0):
                    self.portal_openness_local = max(Float32(0.0), min(Float32(1.0), cmd.p0))
            elif k == ACMD_SET_VOICE_TAP:
                var eslot = Int(cmd.slot)
                var egen = cmd.generation
                var vid = Int(cmd.asset_id)
                var clear_slot = (cmd.flags & UInt32(1)) != 0 or eslot < 0
                if clear_slot:
                    for ti in range(MAX_VOICE_TAP_SLOTS):
                        if (
                            (eslot >= 0 and self.voice_tap_emitter_slots[ti] == eslot and (egen == 0 or self.voice_tap_generations[ti] == egen))
                            or (vid >= 0 and self.voice_tap_voice_ids[ti] == vid)
                            or (eslot < 0 and vid < 0)
                        ):
                            self.voice_tap_emitter_slots[ti] = -1
                            self.voice_tap_generations[ti] = UInt32(0)
                            self.voice_tap_voice_ids[ti] = -1
                else:
                    var chosen = -1
                    for ti in range(MAX_VOICE_TAP_SLOTS):
                        if (
                            (self.voice_tap_emitter_slots[ti] == eslot and self.voice_tap_generations[ti] == egen)
                            or (vid >= 0 and self.voice_tap_voice_ids[ti] == vid)
                        ):
                            chosen = ti
                            break
                    if chosen < 0:
                        for ti in range(MAX_VOICE_TAP_SLOTS):
                            var cur_es = self.voice_tap_emitter_slots[ti]
                            if cur_es < 0 or cur_es >= MAX_LOGICAL_EMITTERS or not self.emitters[cur_es].active:
                                chosen = ti
                                break
                    if chosen < 0:
                        chosen = self.voice_tap_rr
                        self.voice_tap_rr = (self.voice_tap_rr + 1) % MAX_VOICE_TAP_SLOTS
                    self.voice_tap_emitter_slots[chosen] = eslot
                    self.voice_tap_generations[chosen] = egen
                    self.voice_tap_voice_ids[chosen] = vid if vid >= 0 else eslot
            elif k == ACMD_SYNC_CYCLES_PHASE:
                var sid = Int(cmd.slot)
                var tgt_cyc = Float64(cmd.p0) if isfinite(cmd.p0) else Float64(0.0)
                var tgt_cps = cmd.p1 if isfinite(cmd.p1) else Float32(-1.0)
                if sid < 0:
                    for si in range(len(self.cycles_stem)):
                        self.cycles_stem[si].sync_phase_cycles(tgt_cyc, tgt_cps)
                elif sid < len(self.cycles_stem):
                    self.cycles_stem[sid].sync_phase_cycles(tgt_cyc, tgt_cps)
            elif k == ACMD_SET_CYCLES_TRACK_MASK:
                var sid = Int(cmd.slot)
                var lo = UInt64(bitcast[DType.uint32](cmd.p0))
                var hi = UInt64(bitcast[DType.uint32](cmd.p1))
                var mask = lo | (hi << UInt64(32))
                if sid < 0:
                    for si in range(len(self.cycles_stem)):
                        self.cycles_stem[si].set_track_mute_mask(mask)
                elif sid < len(self.cycles_stem):
                    self.cycles_stem[sid].set_track_mute_mask(mask)
            elif k == ACMD_SET_CYCLES_STEP_MUTE:
                var sid = Int(cmd.slot)
                var tid = Int(cmd.asset_id)
                var nst = Int(cmd.flags) if cmd.flags >= UInt32(4) else 8
                var lo = UInt64(bitcast[DType.uint32](cmd.p0))
                var hi = UInt64(bitcast[DType.uint32](cmd.p1))
                var smask = lo | (hi << UInt64(32))
                if sid < 0:
                    for si in range(len(self.cycles_stem)):
                        self.cycles_stem[si].set_track_step_mute_mask(tid, smask, nst)
                elif sid < len(self.cycles_stem):
                    self.cycles_stem[sid].set_track_step_mute_mask(tid, smask, nst)
            elif k == ACMD_SET_CYCLES_SWING:
                if isfinite(cmd.p0):
                    self.cycles_swing_local = max(Float32(0.0), min(Float32(0.5), cmd.p0))
            elif k == ACMD_STOP_ALL and cmd.p0 > Float32(1.0e-4) and isfinite(cmd.p0):
                var rate = Float32(1.0) / max(Float32(1.0), cmd.p0 * self.sr_f)
                for i in range(MAX_LOGICAL_EMITTERS):
                    if self.emitters[i].active:
                        self.emitters[i].stopping = True
                        self.emitters[i].stop_rate = rate
            elif k == ACMD_STOP_ALL:
                for i in range(MAX_LOGICAL_EMITTERS):
                    self.emitters[i].active = False
                for v in range(MAX_PHYSICAL_VOICES):
                    self.voices[v].active = False
                self.active_logical_local = 0
                self.active_physical_local = 0
                self._telem_ptr(_TELEM_LOGICAL)[unsafe_offset=0].store(0)
                self._telem_ptr(_TELEM_PHYSICAL)[unsafe_offset=0].store(0)
        self._publish_liveness()

    def _free_unconsumed_ring_payloads(mut self):
        var cmd = AudioCmd()
        while self.cmd_ring.pop(cmd):
            var ptr_addr = _unpack_ptr_from_cmd(cmd)
            if ptr_addr == 0:
                continue
            if cmd.kind == CMD_INSTALL_CLIP:
                _heap_box_free[AudioAssetSlot](
                    Pointer[AudioAssetSlot, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )
            elif cmd.kind == CMD_ADD_BUS:
                _heap_box_free[AudioBus](
                    Pointer[AudioBus, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )
            elif cmd.kind == CMD_ADD_STEM:
                _heap_box_free[CyclesStemNode](
                    Pointer[CyclesStemNode, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )
            elif cmd.kind == CMD_TRANSITION_STEM:
                _heap_box_free[_StemTransitionPayload](
                    Pointer[_StemTransitionPayload, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )
            elif cmd.kind == CMD_SWAP_STEM_BANK:
                _heap_box_free[SampleBank](
                    Pointer[SampleBank, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )
            elif cmd.kind == CMD_INSTALL_ATTEN:
                _heap_box_free[AttenuationPreset](
                    Pointer[AttenuationPreset, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )
            elif cmd.kind == ACMD_INSTALL_CONVOLVER_IR:
                _heap_box_free[PrebakedConvolutionIr](
                    Pointer[PrebakedConvolutionIr, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )
            elif cmd.kind == ACMD_INSTALL_NUPOLA_IR:
                _heap_box_free[PrebakedNupolaIr](
                    Pointer[PrebakedNupolaIr, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )
            elif cmd.kind == ACMD_SWAP_MIX_GRAPH:
                _heap_box_free[MixGraph](
                    Pointer[MixGraph, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )
            elif cmd.kind == ACMD_APPLY_MIX_SNAPSHOT:
                _heap_box_free[MixSnapshot](
                    Pointer[MixSnapshot, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )
            elif cmd.kind == ACMD_CONFIG_BUS_FX:
                _heap_box_free[DspEffectSlot](
                    Pointer[DspEffectSlot, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )
            elif cmd.kind == ACMD_REGISTER_FOLEY_ASSET:
                _heap_box_free[FoleyMaterialAsset](
                    Pointer[FoleyMaterialAsset, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )
            elif cmd.kind == ACMD_INSTALL_FOA_NUPOLA_IR:
                _heap_box_free[PrebakedFoaNupolaIr](
                    Pointer[PrebakedFoaNupolaIr, MutAnyOrigin](
                        unsafe_from_address=ptr_addr
                    )
                )

    def destroy_engine_allocations(mut self):
        self._free_unconsumed_ring_payloads()
        _ = self.drain_retired_main_thread()
        for i in range(self.retire_overflow_head, len(self.retire_overflow)):
            Self._free_retired_cmd(self.retire_overflow[i])
        self.retire_overflow.clear()
        self.retire_overflow_head = 0
        self.staged_pulse.close()
        if self.staged_alsa_fd >= 0:
            alsa_close_pcm(self.staged_alsa_fd)
            self.staged_alsa_fd = -1
        self.cmd_ring.destroy()
        self.retire_ring.destroy()
        self.retire_spill_ring.destroy()
        if self.telemetry_atomic != 0:
            audio_heap_free(self.telemetry_atomic)
            self.telemetry_atomic = 0
        if self.liveness_atomic != 0:
            audio_heap_free(self.liveness_atomic)
            self.liveness_atomic = 0
        if self.running_atomic != 0:
            audio_heap_free(self.running_atomic)
            self.running_atomic = 0
        if self.far_ref_ring_addr != 0:
            live_pcm_ring_free(self.far_ref_ring_addr)
            self.far_ref_ring_addr = 0
        for ti in range(MAX_VOICE_TAP_SLOTS):
            if self.voice_tap_ring_addrs[ti] != 0:
                live_pcm_ring_free(self.voice_tap_ring_addrs[ti])
                self.voice_tap_ring_addrs[ti] = 0

    @staticmethod
    @always_inline
    def _pcm_at(
        asset: AudioAssetSlot, idx: Int, ch: Int, looping: Bool
    ) -> Float32:
        var n = asset.total_frames
        if n <= 0:
            return 0.0
        var c = min(ch, asset.channels - 1)
        var f = idx
        if looping:
            f = f % n
            if f < 0:
                f += n
        else:
            if f < 0:
                f = 0
            elif f >= n:
                return 0.0
        return Float32(asset.pcm[f * asset.channels + c]) * Float32(
            1.0 / 32768.0
        )

    @staticmethod
    @always_inline
    def _sample_pcm_hermite(
        asset: AudioAssetSlot, pos: Float64, ch: Int, looping: Bool
    ) -> Float32:
        var ipos = Int(floor(pos))
        var frac = Float32(pos - Float64(ipos))
        var ym1 = Self._pcm_at(asset, ipos - 1, ch, looping)
        var y0 = Self._pcm_at(asset, ipos, ch, looping)
        var y1 = Self._pcm_at(asset, ipos + 1, ch, looping)
        var y2 = Self._pcm_at(asset, ipos + 2, ch, looping)
        var c0 = y0
        var c1 = Float32(0.5) * (y1 - ym1)
        var c2 = ym1 - Float32(2.5) * y0 + Float32(2.0) * y1 - Float32(0.5) * y2
        var c3 = Float32(0.5) * (y2 - ym1) + Float32(1.5) * (y0 - y1)
        return ((c3 * frac + c2) * frac + c1) * frac + c0

    @staticmethod
    def _ensure_qoa_ring(
        mut pv: PhysicalVoice,
        qoa_bytes: List[UInt8],
        total_frames: Int,
        needed_frame: Int,
        looping: Bool,
    ):
        """Streams QOA slices into `pv.qoa_ring_l/r` with zero heap allocations."""
        var total = total_frames
        if total <= 0:
            return
        var target = needed_frame + 2
        if not looping and target > total:
            target = total

        if (
            pv.qoa_ring_head_frame < 0
            or needed_frame - 2 < pv.qoa_ring_head_frame - 60
            or needed_frame > pv.qoa_ring_head_frame + 64
        ):
            var start_f = max(0, needed_frame - 2)
            if looping:
                start_f = start_f % total
            _ = pv.qoa_cursor.seek(qoa_bytes, start_f)
            # Ring head must name the frame the cursor will decode next (it was `needed - 2`
            # even when clamped to 0, shifting playback by 2 frames); clear stale history.
            pv.qoa_ring_head_frame = max(0, needed_frame - 2)
            for i in range(64):
                pv.qoa_ring_l[i] = 0.0
                pv.qoa_ring_r[i] = 0.0

        while pv.qoa_ring_head_frame <= target:
            var l16 = Int16(0)
            var r16 = Int16(0)
            if not pv.qoa_cursor.read_next_frame_i16(qoa_bytes, l16, r16):
                if looping:
                    _ = pv.qoa_cursor.seek(qoa_bytes, 0)
                    if not pv.qoa_cursor.read_next_frame_i16(
                        qoa_bytes, l16, r16
                    ):
                        break
                else:
                    var slot = pv.qoa_ring_head_frame & 63
                    pv.qoa_ring_l[slot] = 0.0
                    pv.qoa_ring_r[slot] = 0.0
                    pv.qoa_ring_head_frame += 1
                    continue
            var slot = pv.qoa_ring_head_frame & 63
            pv.qoa_ring_l[slot] = Float32(l16) * Float32(1.0 / 32768.0)
            pv.qoa_ring_r[slot] = Float32(r16) * Float32(1.0 / 32768.0)
            pv.qoa_ring_head_frame += 1

    @staticmethod
    @always_inline
    def _sample_qoa_hermite(
        mut pv: PhysicalVoice,
        qoa_bytes: List[UInt8],
        total_frames: Int,
        pos: Float64,
        looping: Bool,
    ) -> Tuple[Float32, Float32]:
        var ipos = Int(floor(pos))
        Self._ensure_qoa_ring(pv, qoa_bytes, total_frames, ipos, looping)
        var frac = Float32(pos - Float64(ipos))
        var i0 = (ipos - 1) & 63
        var i1 = ipos & 63
        var i2 = (ipos + 1) & 63
        var i3 = (ipos + 2) & 63

        var lm1 = pv.qoa_ring_l[i0]
        var l0 = pv.qoa_ring_l[i1]
        var l1 = pv.qoa_ring_l[i2]
        var l2 = pv.qoa_ring_l[i3]
        var lc0 = l0
        var lc1 = Float32(0.5) * (l1 - lm1)
        var lc2 = (
            lm1 - Float32(2.5) * l0 + Float32(2.0) * l1 - Float32(0.5) * l2
        )
        var lc3 = Float32(0.5) * (l2 - lm1) + Float32(1.5) * (l0 - l1)
        var out_l = ((lc3 * frac + lc2) * frac + lc1) * frac + lc0

        var rm1 = pv.qoa_ring_r[i0]
        var r0 = pv.qoa_ring_r[i1]
        var r1 = pv.qoa_ring_r[i2]
        var r2 = pv.qoa_ring_r[i3]
        var rc0 = r0
        var rc1 = Float32(0.5) * (r1 - rm1)
        var rc2 = (
            rm1 - Float32(2.5) * r0 + Float32(2.0) * r1 - Float32(0.5) * r2
        )
        var rc3 = Float32(0.5) * (r2 - rm1) + Float32(1.5) * (r0 - r1)
        var out_r = ((rc3 * frac + rc2) * frac + rc1) * frac + rc0
        return (out_l, out_r)

    @staticmethod
    @always_inline
    def _stream_at(ring: Int, wp: Int, total: Int, looping: Bool, idx: Int, lr: Int, ring_ch: Int = 2) -> Float32:
        if ring == 0 or idx < 0 or idx >= wp or idx < wp - STREAM_RING_FRAMES:
            return 0.0
        if not looping and idx >= total:
            return 0.0
        var rch = max(2, ring_ch)
        var ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ring)
        var base = (idx & STREAM_RING_MASK) * rch
        if rch <= 2:
            return ptr[unsafe_offset=base + lr]
        if rch == 4:
            return ptr[unsafe_offset=base + lr] + ptr[unsafe_offset=base + 2 + lr] * Float32(0.70710678)
        var fl_or_fr = ptr[unsafe_offset=base + (0 if lr == 0 else 2)]
        var center = ptr[unsafe_offset=base + 1] * Float32(0.70710678)
        var rear = ptr[unsafe_offset=base + (3 if lr == 0 else 4)] * Float32(0.70710678)
        return (fl_or_fr + center + rear) * Float32(0.70710678)

    @staticmethod
    @always_inline
    def _sample_stream_hermite(
        ring: Int, wp: Int, total: Int, looping: Bool, pos: Float64, ring_ch: Int = 2
    ) -> Tuple[Float32, Float32]:
        var ipos = Int(floor(pos))
        var frac = Float32(pos - Float64(ipos))
        var lm1 = Self._stream_at(ring, wp, total, looping, ipos - 1, 0, ring_ch)
        var l0 = Self._stream_at(ring, wp, total, looping, ipos, 0, ring_ch)
        var l1 = Self._stream_at(ring, wp, total, looping, ipos + 1, 0, ring_ch)
        var l2 = Self._stream_at(ring, wp, total, looping, ipos + 2, 0, ring_ch)
        var rm1 = Self._stream_at(ring, wp, total, looping, ipos - 1, 1, ring_ch)
        var r0 = Self._stream_at(ring, wp, total, looping, ipos, 1, ring_ch)
        var r1 = Self._stream_at(ring, wp, total, looping, ipos + 1, 1, ring_ch)
        var r2 = Self._stream_at(ring, wp, total, looping, ipos + 2, 1, ring_ch)
        var lc1 = Float32(0.5) * (l1 - lm1)
        var lc2 = lm1 - Float32(2.5) * l0 + Float32(2.0) * l1 - Float32(0.5) * l2
        var lc3 = Float32(0.5) * (l2 - lm1) + Float32(1.5) * (l0 - l1)
        var rc1 = Float32(0.5) * (r1 - rm1)
        var rc2 = rm1 - Float32(2.5) * r0 + Float32(2.0) * r1 - Float32(0.5) * r2
        var rc3 = Float32(0.5) * (r2 - rm1) + Float32(1.5) * (r0 - r1)
        return (
            ((lc3 * frac + lc2) * frac + lc1) * frac + l0,
            ((rc3 * frac + rc2) * frac + rc1) * frac + r0,
        )

    def _compute_bus_pause(mut self):
        """Resolves hierarchical bus pause + global (pause-menu) pause with per-bus exemption."""
        var n = len(self.buses)
        if len(self.bus_pause_eff) < n:
            self.bus_pause_eff.resize(n, False)
        for b in range(n):
            var paused = False
            var exempt = False
            var cur = b
            var guard = 0
            while cur >= 0 and cur < n and guard < 32:
                if self.buses[cur].paused:
                    paused = True
                if self.buses[cur].pause_exempt:
                    exempt = True
                cur = self.buses[cur].parent_bus
                guard += 1
            self.bus_pause_eff[b] = paused or (self.global_paused and not exempt)

    @always_inline
    def _emitter_paused(self, s: Int) -> Bool:
        var b = self.emitters[s].bus_id
        var bp = False
        if b >= 0 and b < len(self.buses) and b < len(self.bus_pause_eff):
            bp = self.bus_pause_eff[b]
        return self.emitters[s].paused or bp

    @always_inline
    def _emitter_frozen(self, s: Int) -> Bool:
        return (
            self._emitter_paused(s)
            and not self.emitters[s].stopping
            and self.emitters[s].env_gain <= Float32(0.0)
        )

    def _emitter_atten(self, s: Int) -> Float32:
        """Preset attenuation (distance curve x cone) or `-1` when the emitter uses the default curve."""
        var pid = self.emitters[s].atten_id
        if pid < 0 or pid >= len(self.rt_atten):
            return -1.0
        return self.rt_atten[pid].evaluate(
            self.emitters[s].pos, self.emitters[s].cone_dir, self.listener_pos
        )

    def _release_dead_streams(mut self):
        """Marks stream channels whose owning emitter stopped/was replaced as RELEASING."""
        var ctrl = self.stream_ctrl_addr
        if ctrl == 0:
            return
        for c in range(STREAM_MAX_CHANNELS):
            if stream_load(ctrl, c, _SC_STATE) != STREAM_STATE_ACTIVE:
                continue
            var os = Int(stream_load(ctrl, c, _SC_OWNER_SLOT))
            var og = UInt32(stream_load(ctrl, c, _SC_OWNER_GEN))
            var keep = (
                os >= 0
                and os < MAX_LOGICAL_EMITTERS
                and self.emitters[os].active
                and self.emitters[os].generation == og
                and self.emitters[os].stream_ch == c
            )
            if not keep:
                stream_store(ctrl, c, _SC_STATE, STREAM_STATE_RELEASING)

    def _capture_steal_tail(mut self, v_idx: Int):
        """Renders 128 samples of an outgoing physical voice into `steal_tail_l/r` before voice steal."""
        ref pv = self.voices[v_idx]
        var es = pv.emitter_slot
        if not pv.active or es < 0 or es >= MAX_LOGICAL_EMITTERS:
            return
        ref em = self.emitters[es]
        if (
            em.asset_id < 0
            or em.asset_id >= len(self.rt_clips)
            or not self.rt_clips[em.asset_id].valid
        ):
            return
        ref asset = self.rt_clips[em.asset_id]

        var pos = em.virtual_frame_pos
        var step = pv.cur_step
        var gl = pv.cur_gain_l * em.env_gain
        var gr = pv.cur_gain_r * em.env_gain
        var dl = pv.cur_delay_l
        var dr = pv.cur_delay_r
        var s_ctrl = self.stream_ctrl_addr
        var s_ch = em.stream_ch
        var s_ring = 0
        var s_wp = 0
        var s_total = asset.total_frames
        if s_ch >= 0 and s_ctrl != 0:
            s_ring = Int(stream_load(s_ctrl, s_ch, _SC_RING))
            s_wp = Int(stream_load(s_ctrl, s_ch, _SC_WRITE))

        for i in range(STEAL_XFADE_SAMPLES):
            var raw_l: Float32
            var raw_r: Float32
            if asset.kind == ASSET_KIND_STREAM:
                var sr2 = Self._sample_stream_hermite(s_ring, s_wp, s_total, em.looping, pos)
                raw_l = sr2[0]
                raw_r = sr2[1]
            elif (
                asset.kind == ASSET_KIND_QOA
                and asset.qoa_index >= 0
                and asset.qoa_index < len(self.rt_qoa)
            ):
                var qr = Self._sample_qoa_hermite(
                    pv,
                    self.rt_qoa[asset.qoa_index].bytes,
                    asset.total_frames,
                    pos,
                    em.looping,
                )
                raw_l = qr[0]
                raw_r = qr[1]
            else:
                raw_l = Self._sample_pcm_hermite(asset, pos, 0, em.looping)
                raw_r = (
                    Self._sample_pcm_hermite(asset, pos, 1, em.looping)
                    if asset.channels > 1
                    else raw_l
                )
            pos += step

            if em.spatial:
                var mono = (
                    (raw_l + raw_r) * Float32(0.5)
                    if asset.channels > 1
                    else raw_l
                )
                pv.itd_l.push(mono)
                pv.itd_r.push(mono)
                var sl = (
                    pv.itd_l.read_delayed(dl) * gl
                    if em.occ_3band_active
                    else pv.pinna_svf_l.process(pv.itd_l.read_delayed(dl)) * gl
                )
                var sr = (
                    pv.itd_r.read_delayed(dr) * gr
                    if em.occ_3band_active
                    else pv.pinna_svf_r.process(pv.itd_r.read_delayed(dr)) * gr
                )
                pv.steal_tail_l[i] = sl
                pv.steal_tail_r[i] = sr
            else:
                pv.steal_tail_l[i] = raw_l * gl
                pv.steal_tail_r[i] = raw_r * gr

        pv.steal_xfade_active = True
        pv.steal_xfade_pos = 0
        pv.steal_tail_bus_id = em.bus_id

    def _virtualize_voices(mut self, frames: Int):
        """Scores up to 512 logical emitters, maps top 64 audible emitters to physical voices
        (with 128-sample click-free steal crossfade and true active-voice hysteresis), and advances virtualized clocks."""
        var currently_phys = Array[Bool, MAX_LOGICAL_EMITTERS](fill=False)
        for v in range(MAX_PHYSICAL_VOICES):
            if not self.voices[v].active:
                continue
            var es = self.voices[v].emitter_slot
            if (
                es < 0
                or es >= MAX_LOGICAL_EMITTERS
                or not self.emitters[es].active
                or self.emitters[es].generation != self.voices[v].emitter_gen
            ):
                self.voices[v].active = False
                self.voices[v].emitter_slot = -1
            else:
                currently_phys[es] = True

        self._compute_bus_pause()
        var top_slots = Array[Int, MAX_PHYSICAL_VOICES](fill=-1)
        var top_scores = Array[Float32, MAX_PHYSICAL_VOICES](fill=-1.0)
        var top_count = 0
        var active_log = 0

        for s in range(MAX_LOGICAL_EMITTERS):
            self.emitters[s].assigned_voice = -1
            if not self.emitters[s].active:
                continue
            var aid = self.emitters[s].asset_id
            if (
                aid < 0
                or aid >= len(self.rt_clips)
                or not self.rt_clips[aid].valid
            ):
                self.emitters[s].active = False
                continue
            if not self.emitters[s].looping and self.emitters[
                s
            ].virtual_frame_pos >= Float64(self.rt_clips[aid].total_frames):
                self.emitters[s].active = False
                continue
            if self.rt_clips[aid].kind == ASSET_KIND_STREAM and self.emitters[s].stream_ch < 0:
                # Streamed asset without a stream channel (pool exhausted): nothing to play.
                self.emitters[s].active = False
                continue

            active_log += 1
            if self._emitter_frozen(s):
                # Fully faded-out paused emitter: keeps its position, holds no physical voice.
                self.emitters[s].audibility_score = 0.0
                continue
            var score = self.emitters[s].volume * self.emitters[s].rtpc_gain * Float32(
                max(1, self.emitters[s].priority)
            )
            if self.emitters[s].spatial:
                var d = (self.emitters[s].pos - self.listener_pos).length()
                var preset_att = self._emitter_atten(s)
                var att: Float32
                if preset_att >= Float32(0.0):
                    att = preset_att
                else:
                    var rd = max(Float32(0.5), self.emitters[s].ref_dist)
                    att = rd / (rd + max(Float32(0.0), d - rd))
                score *= att * self.emitters[s].occlusion_gain
                if d >= self.emitters[s].max_dist:
                    score = 0.0
            self.emitters[s].audibility_score = score

            if score <= Float32(1.0e-5):
                continue

            # Apply 5% hysteresis strictly to emitters currently occupying an active physical voice
            # so voice retention is independent of logical slot order.
            var eff_score = score * Float32(1.05) if currently_phys[s] else score

            if top_count < MAX_PHYSICAL_VOICES:
                top_slots[top_count] = s
                top_scores[top_count] = eff_score
                top_count += 1
            else:
                var min_i = 0
                var min_sc = top_scores[0]
                for k in range(1, MAX_PHYSICAL_VOICES):
                    if top_scores[k] < min_sc:
                        min_sc = top_scores[k]
                        min_i = k
                if eff_score > min_sc:
                    top_slots[min_i] = s
                    top_scores[min_i] = eff_score

        self.active_logical_local = active_log

        var selected_in_top = Array[Bool, MAX_PHYSICAL_VOICES](fill=False)
        var voice_kept = Array[Bool, MAX_PHYSICAL_VOICES](fill=False)

        for k in range(top_count):
            var es = top_slots[k]
            for v in range(MAX_PHYSICAL_VOICES):
                if (
                    self.voices[v].active
                    and self.voices[v].emitter_slot == es
                    and self.voices[v].emitter_gen
                    == self.emitters[es].generation
                ):
                    selected_in_top[k] = True
                    voice_kept[v] = True
                    self.emitters[es].assigned_voice = v
                    break

        for k in range(top_count):
            if selected_in_top[k]:
                continue
            var es = top_slots[k]
            var chosen_v = -1
            for v in range(MAX_PHYSICAL_VOICES):
                if not self.voices[v].active:
                    chosen_v = v
                    break
            if chosen_v < 0:
                for v in range(MAX_PHYSICAL_VOICES):
                    if not voice_kept[v]:
                        chosen_v = v
                        break
            if chosen_v >= 0:
                if self.voices[chosen_v].active:
                    self._capture_steal_tail(chosen_v)
                    self.voices_stolen_local += 1
                self.voices[chosen_v].reset_dsp_for_new_emitter(
                    es, self.emitters[es].generation
                )
                voice_kept[chosen_v] = True
                self.emitters[es].assigned_voice = chosen_v

        var phys_cnt = 0
        for v in range(MAX_PHYSICAL_VOICES):
            if self.voices[v].active and not voice_kept[v]:
                self._capture_steal_tail(v)
                self.voices[v].active = False
                self.voices[v].emitter_slot = -1
            if self.voices[v].active:
                phys_cnt += 1
        self.active_physical_local = phys_cnt

        for s in range(MAX_LOGICAL_EMITTERS):
            if (
                not self.emitters[s].active
                or self.emitters[s].assigned_voice >= 0
            ):
                continue
            if self._emitter_frozen(s):
                continue
            if self.emitters[s].stopping:
                self.emitters[s].env_gain -= self.emitters[s].stop_rate * Float32(frames)
                if self.emitters[s].env_gain <= Float32(0.0):
                    self.emitters[s].env_gain = 0.0
                    self.emitters[s].active = False
                    continue
            elif self._emitter_paused(s):
                self.emitters[s].env_gain = 0.0  # inaudible anyway: freeze immediately
                continue
            else:
                self.emitters[s].env_gain = 1.0
            ref asset = self.rt_clips[self.emitters[s].asset_id]
            var step = (
                Float64(self.emitters[s].pitch * self.emitters[s].rtpc_pitch)
                * Float64(asset.sample_rate)
                / Float64(self.sample_rate)
            )
            self.emitters[s].virtual_frame_pos += step * Float64(frames)
            var sch = self.emitters[s].stream_ch
            if sch >= 0 and self.stream_ctrl_addr != 0:
                # Streams keep a monotonic position (the producer maps it into the file).
                stream_publish_read(self.stream_ctrl_addr, sch, self.emitters[s].virtual_frame_pos)
                if not self.emitters[s].looping and self.emitters[s].virtual_frame_pos >= Float64(asset.total_frames):
                    self.emitters[s].active = False
            elif self.emitters[s].looping and asset.total_frames > 0:
                self.emitters[s].virtual_frame_pos = _wrap_loop_pos(
                    self.emitters[s].virtual_frame_pos,
                    Float64(asset.total_frames),
                )
            elif self.emitters[s].virtual_frame_pos >= Float64(
                asset.total_frames
            ):
                self.emitters[s].active = False

    def render_quantum(mut self, mut out_lr: List[Float32], frames: Int = 256):
        """Renders `frames` stereo frames deterministically into `out_lr` (`frames * 2` floats)."""
        var n_frames = max(1, min(MAX_QUANTUM_FRAMES, frames))
        if len(out_lr) < n_frames * 2:
            out_lr.resize(n_frames * 2, 0.0)

        self._drain_commands()
        self._virtualize_voices(n_frames)

        var n_buses = len(self.buses)
        var cg_idx = self.active_compiled_graph
        for b in range(n_buses):
            var b_off = self.compiled_graphs[cg_idx].bus_offset(b)
            if self.buses[b].has_feedback:
                for f in range(n_frames):
                    self.compiled_graphs[cg_idx].bus_planar_l[b_off + f] = self.buses[b].feedback_l[f]
                    self.compiled_graphs[cg_idx].bus_planar_r[b_off + f] = self.buses[b].feedback_r[f]
                    self.buses[b].feedback_l[f] = Float32(0.0)
                    self.buses[b].feedback_r[f] = Float32(0.0)
                self.buses[b].has_feedback = False
            else:
                self.compiled_graphs[cg_idx].clear_bus(b, n_frames)
        for z in range(AUX_REVERB_ZONES):
            var z_off = z * MAX_QUANTUM_FRAMES
            for f in range(n_frames):
                self.aux_send_l[z_off + f] = 0.0
                self.aux_send_r[z_off + f] = 0.0
        # Unconditionally clear FOA bus at start of quantum so spatial emitters, foley, biome & vehicles all feed it
        self.foa_bus.clear_frames(n_frames)
        if self.use_hoa_mode:
            self.hoa_bus.clear_frames(n_frames)
        var foa_has_signal = False
        var hoa_has_signal = False

        var inv_frames = Float32(1.0) / Float32(n_frames)

        for v in range(MAX_PHYSICAL_VOICES):
            if not self.voices[v].active:
                if self.voices[v].steal_xfade_active and n_buses > 0:
                    var tail_bus = max(
                        0, min(n_buses - 1, self.voices[v].steal_tail_bus_id)
                    )
                    var tail_off = self.compiled_graphs[cg_idx].bus_offset(tail_bus)
                    for f in range(n_frames):
                        var xp = self.voices[v].steal_xfade_pos
                        if xp >= STEAL_XFADE_SAMPLES:
                            self.voices[v].steal_xfade_active = False
                            break
                        var fade = Float32(1.0) - (
                            Float32(xp) + Float32(0.5)
                        ) / Float32(STEAL_XFADE_SAMPLES)
                        self.compiled_graphs[cg_idx].bus_planar_l[tail_off + f] += (
                            self.voices[v].steal_tail_l[xp] * fade
                        )
                        self.compiled_graphs[cg_idx].bus_planar_r[tail_off + f] += (
                            self.voices[v].steal_tail_r[xp] * fade
                        )
                        self.voices[v].steal_xfade_pos = xp + 1
                continue

            var es = self.voices[v].emitter_slot
            var preset_att = self._emitter_atten(es)
            var em_paused = self._emitter_paused(es)
            var s_ctrl = self.stream_ctrl_addr
            ref em = self.emitters[es]
            ref asset = self.rt_clips[em.asset_id]
            var bus_idx = max(0, min(n_buses - 1, em.bus_id))
            var is_stream = asset.kind == ASSET_KIND_STREAM and em.stream_ch >= 0 and s_ctrl != 0
            var is_live_pcm = asset.kind == ASSET_KIND_LIVE_PCM and asset.live_pcm_ring_addr != 0
            var s_ring = 0
            var s_wp = 0
            var s_rch = 2
            if is_stream:
                s_ring = Int(stream_load(s_ctrl, em.stream_ch, _SC_RING))
                s_wp = Int(stream_load(s_ctrl, em.stream_ch, _SC_WRITE))
                s_rch = max(2, Int(stream_load(s_ctrl, em.stream_ch, _SC_RING_CH)))

            # Sample-accurate RT clock scheduling: defer onset until exact `start_sample_frame`
            var q_start_sf = self.rt_sample_frame
            var q_end_sf = q_start_sf + Int64(n_frames)
            if em.start_sample_frame >= q_end_sf:
                continue
            var f_onset = 0
            if em.start_sample_frame > q_start_sf:
                f_onset = Int(em.start_sample_frame - q_start_sf)
                em.start_sample_frame = 0
            elif em.start_sample_frame > 0:
                em.start_sample_frame = 0

            # Click-free envelope: pause/resume ramps over PAUSE_FADE_FRAMES, stop over the fade time.
            var env = em.env_gain
            var env_tgt = Float32(0.0) if (em.stopping or em_paused) else Float32(1.0)
            var env_rate = em.stop_rate if em.stopping else Float32(1.0 / Float64(PAUSE_FADE_FRAMES))
            var lp_a = Float32(-1.0)
            if em.user_cutoff_hz < Float32(19000.0):
                lp_a = Float32(1.0) - exp(Float32(-2.0) * DSP_PI * em.user_cutoff_hz / self.sr_f)

            var tgt_gl: Float32
            var tgt_gr: Float32
            var tgt_dl = Float32(0.0)
            var tgt_dr = Float32(0.0)
            var tgt_step = (
                Float64(em.pitch * em.rtpc_pitch)
                * Float64(asset.sample_rate)
                / Float64(self.sample_rate)
            )
            var tgt_rev = Float32(0.0)
            var em_foa_coeffs = SIMD[DType.float32, 4](0.0)
            var em_hoa_coeffs = Array[Float32, HOA_CHANNELS](fill=Float32(0.0))
            var em_hoa_gain = Float32(0.0)

            if em.spatial:
                var eff_pos = em.virtual_pos if em.use_virtual_pos else em.pos
                # Apply narrow-pillar obstruction_factor to direct dry path & HF cutoff while preserving diffuse reverb send
                var obs = max(Float32(0.0), min(Float32(1.0), em.obstruction_factor))
                var eff_occ_gain = em.occlusion_gain * (Float32(1.0) - obs * Float32(0.35))
                var eff_occ_cut = em.occlusion_cutoff_hz * (Float32(1.0) - obs * Float32(0.45))
                var hrtf = compute_woodworth_hrtf(
                    self.listener_pos,
                    self.listener_vel,
                    self.listener_fwd,
                    self.listener_right,
                    self.listener_up,
                    eff_pos,
                    em.vel,
                    em.ref_dist,
                    em.max_dist,
                    eff_occ_gain,
                    Float32(20000.0) if em.occ_3band_active else max(Float32(220.0), eff_occ_cut),
                    self.sr_f,
                    preset_att,
                )
                tgt_gl = hrtf.gain_l * em.volume
                tgt_gr = hrtf.gain_r * em.volume
                tgt_dl = hrtf.delay_l_samples
                tgt_dr = hrtf.delay_r_samples
                tgt_step *= Float64(hrtf.doppler_ratio)
                # Obstruction diffracts around pillars into diffuse room reverb (keep reverb send alive)
                tgt_rev = max(hrtf.reverb_send, obs * Float32(0.18))
                var em_dvec = eff_pos - self.listener_pos
                var em_dir = em_dvec if em_dvec.length_squared() > Float32(1.0e-6) else self.listener_fwd
                var em_foa_send = max(tgt_rev, Float32(0.12)) * Float32(0.5) * (tgt_gl + tgt_gr) * em.rtpc_gain
                em_foa_coeffs = foa_encode_dir(em_dir) * em_foa_send
                if self.use_hoa_mode:
                    em_hoa_coeffs = hoa_encode_dir(em_dir)
                    em_hoa_gain = em_foa_send
                self.voices[v].pinna_svf_l.set_params(
                    hrtf.cutoff_l_hz, 0.707, self.sr_f
                )
                self.voices[v].pinna_svf_r.set_params(
                    hrtf.cutoff_r_hz, 0.707, self.sr_f
                )
                if em.occ_3band_active:
                    self.voices[v].occ_svf_lo.set_params(Float32(350.0), Float32(0.707), self.sr_f)
                    self.voices[v].occ_svf_hi.set_params(Float32(2800.0), Float32(0.707), self.sr_f)
            elif em.direct_stereo:
                tgt_gl = em.volume
                tgt_gr = em.volume
            else:
                var pg = equal_power_gains(em.pan_2d)
                tgt_gl = pg[0] * em.volume
                tgt_gr = pg[1] * em.volume
            tgt_gl *= em.rtpc_gain
            tgt_gr *= em.rtpc_gain

            if not self.voices[v].initialized_params:
                self.voices[v].cur_gain_l = tgt_gl
                self.voices[v].cur_gain_r = tgt_gr
                self.voices[v].cur_delay_l = tgt_dl
                self.voices[v].cur_delay_r = tgt_dr
                self.voices[v].cur_step = tgt_step
                self.voices[v].cur_reverb_send = tgt_rev
                self.voices[v].initialized_params = True

            var gl = self.voices[v].cur_gain_l
            var gr = self.voices[v].cur_gain_r
            var dl = self.voices[v].cur_delay_l
            var dr = self.voices[v].cur_delay_r
            var stp = self.voices[v].cur_step

            var d_gl = (tgt_gl - gl) * inv_frames
            var d_gr = (tgt_gr - gr) * inv_frames
            var d_dl = (tgt_dl - dl) * inv_frames
            var d_dr = (tgt_dr - dr) * inv_frames
            var d_stp = (tgt_step - stp) * Float64(inv_frames)

            var pos = em.virtual_frame_pos
            var rev_z3_off = 3 * MAX_QUANTUM_FRAMES
            var total_f = Float64(asset.total_frames)
            var bus_poff_v = self.compiled_graphs[cg_idx].bus_offset(bus_idx)
            var matched_tap_ring = 0
            for ti in range(MAX_VOICE_TAP_SLOTS):
                if (
                    self.voice_tap_ring_addrs[ti] != 0
                    and self.voice_tap_emitter_slots[ti] == es
                    and (self.voice_tap_generations[ti] == UInt32(0) or em.generation == self.voice_tap_generations[ti])
                ):
                    matched_tap_ring = self.voice_tap_ring_addrs[ti]
                    break

            # Precompute 3-band occlusion shelf relative tilts & 4-tap early reflection FOA/stereo weights (`#056`)
            var use_3band = em.spatial and em.occ_3band_active
            var inv_occ_base = Float32(1.0) / max(Float32(0.01), em.occlusion_gain)
            var occ_rel_lo = min(Float32(4.0), em.occ_gain_low * inv_occ_base)
            var occ_rel_mid = min(Float32(4.0), em.occ_gain_mid * inv_occ_base)
            var occ_rel_hi = min(Float32(4.0), em.occ_gain_high * inv_occ_base)
            var er_n = em.er_count if em.spatial else 0
            if er_n > VOICE_ER_MAX_TAPS:
                er_n = VOICE_ER_MAX_TAPS
            var er_d_samp = Array[Float32, VOICE_ER_MAX_TAPS](fill=Float32(64.0))
            var er_foa_taps = Array[SIMD[DType.float32, 4], VOICE_ER_MAX_TAPS](fill=SIMD[DType.float32, 4](0.0))
            var er_pan_l = Array[Float32, VOICE_ER_MAX_TAPS](fill=Float32(0.0))
            var er_pan_r = Array[Float32, VOICE_ER_MAX_TAPS](fill=Float32(0.0))
            for ti in range(er_n):
                er_d_samp[ti] = max(Float32(1.0), min(Float32(VOICE_ER_RING_LEN - 2), em.er_delay_sec[ti] * self.sr_f))
                var tap_dir = Vec3(em.er_dir_x[ti], em.er_dir_y[ti], em.er_dir_z[ti])
                var tap_g = (em.er_gain_low[ti] + em.er_gain_mid[ti] + em.er_gain_high[ti]) * Float32(0.33333334) * em.volume * em.rtpc_gain
                er_foa_taps[ti] = foa_encode_dir(tap_dir) * tap_g
                var pan_er = max(Float32(-1.0), min(Float32(1.0), tap_dir.dot(self.listener_right)))
                var er_pg = equal_power_gains(pan_er)
                er_pan_l[ti] = er_pg[0] * tap_g * Float32(0.45)
                er_pan_r[ti] = er_pg[1] * tap_g * Float32(0.45)

            for f in range(n_frames):
                var out_l = Float32(0.0)
                var out_r = Float32(0.0)

                if f < f_onset:
                    gl += d_gl
                    gr += d_gr
                    dl += d_dl
                    dr += d_dr
                    stp += d_stp
                    continue

                var hold = env <= Float32(0.0) and env_tgt <= Float32(0.0) and not em.stopping
                if (is_live_pcm or em.looping or pos < total_f) and not hold:
                    var raw_l: Float32
                    var raw_r: Float32
                    if is_live_pcm:
                        em.live_pcm_frac += stp
                        while em.live_pcm_frac >= 1.0:
                            em.live_pcm_frac -= 1.0
                            em.live_pcm_prev = em.live_pcm_cur
                            var popped = live_pcm_pop_sample(asset.live_pcm_ring_addr)
                            em.live_pcm_cur = popped[1] if popped[0] else (em.live_pcm_prev * Float32(0.85))
                        var frac32 = Float32(em.live_pcm_frac)
                        raw_l = em.live_pcm_prev + (em.live_pcm_cur - em.live_pcm_prev) * frac32
                        raw_r = raw_l
                    elif is_stream:
                        var ip = Int(floor(pos)) + 2
                        if ip >= s_wp and (em.looping or ip < asset.total_frames):
                            self.stream_underruns_local += 1
                        var sr3 = Self._sample_stream_hermite(
                            s_ring, s_wp, asset.total_frames, em.looping, pos, s_rch
                        )
                        raw_l = sr3[0]
                        raw_r = sr3[1]
                    elif (
                        asset.kind == ASSET_KIND_QOA
                        and asset.qoa_index >= 0
                        and asset.qoa_index < len(self.rt_qoa)
                    ):
                        var qr = Self._sample_qoa_hermite(
                            self.voices[v],
                            self.rt_qoa[asset.qoa_index].bytes,
                            asset.total_frames,
                            pos,
                            em.looping,
                        )
                        raw_l = qr[0]
                        raw_r = qr[1]
                    else:
                        raw_l = Self._sample_pcm_hermite(
                            asset, pos, 0, em.looping
                        )
                        raw_r = (
                            Self._sample_pcm_hermite(asset, pos, 1, em.looping)
                            if asset.channels > 1
                            else raw_l
                        )

                    var em_mono_for_foa = Float32(0.0)
                    var em_dry_mono = Float32(0.0)
                    if em.spatial:
                        var mono = (
                            (raw_l + raw_r) * Float32(0.5)
                            if asset.channels > 1
                            else raw_l
                        )
                        em_dry_mono = mono
                        if use_3band:
                            var band_lo = self.voices[v].occ_svf_lo.process(mono)
                            var band_rest = mono - band_lo
                            var band_mid = self.voices[v].occ_svf_hi.process(band_rest)
                            var band_hi = band_rest - band_mid
                            mono = band_lo * occ_rel_lo + band_mid * occ_rel_mid + band_hi * occ_rel_hi
                        em_mono_for_foa = mono
                        self.voices[v].itd_l.push(mono)
                        self.voices[v].itd_r.push(mono)
                        if use_3band:
                            # 3-band occlusion shelf already shapes HF attenuation; bypass pinna SVF cutoff (#055)
                            out_l = self.voices[v].itd_l.read_delayed(dl) * gl
                            out_r = self.voices[v].itd_r.read_delayed(dr) * gr
                        else:
                            out_l = (
                                self.voices[v].pinna_svf_l.process(
                                    self.voices[v].itd_l.read_delayed(dl)
                                )
                                * gl
                            )
                            out_r = (
                                self.voices[v].pinna_svf_r.process(
                                    self.voices[v].itd_r.read_delayed(dr)
                                )
                                * gr
                            )
                    else:
                        out_l = raw_l * gl
                        out_r = raw_r * gr

                    if lp_a > Float32(0.0):
                        self.voices[v].lp_l += lp_a * (out_l - self.voices[v].lp_l)
                        self.voices[v].lp_r += lp_a * (out_r - self.voices[v].lp_r)
                        self.voices[v].lp_mono += lp_a * (em_mono_for_foa - self.voices[v].lp_mono)
                        out_l = self.voices[v].lp_l
                        out_r = self.voices[v].lp_r
                        em_mono_for_foa = self.voices[v].lp_mono
                    out_l *= env
                    out_r *= env
                    if em.spatial:
                        if er_n > 0:
                            self.voices[v].er_push(em_dry_mono * env)
                            for ti in range(er_n):
                                var er_s = self.voices[v].er_read(er_d_samp[ti])
                                self.foa_bus.add_frame(f, er_foa_taps[ti] * er_s)
                                out_l += er_s * er_pan_l[ti]
                                out_r += er_s * er_pan_r[ti]
                        if tgt_rev > Float32(0.001):
                            self.aux_send_l[rev_z3_off + f] += out_l * tgt_rev
                            self.aux_send_r[rev_z3_off + f] += out_r * tgt_rev
                        # Feed FOA / true 3rd-order HOA bus POST-occlusion LPF
                        self.foa_bus.add_frame(f, em_foa_coeffs * (em_mono_for_foa * env))
                        foa_has_signal = True
                        if self.use_hoa_mode:
                            var h_sig = em_mono_for_foa * env * em_hoa_gain
                            var hb = f * HOA_CHANNELS
                            for hch in range(HOA_CHANNELS):
                                self.hoa_bus.samples[hb + hch] += em_hoa_coeffs[hch] * h_sig
                            hoa_has_signal = True

                    pos += stp
                    if em.looping and total_f > 0.0 and not is_stream:
                        pos = _wrap_loop_pos(pos, total_f)

                if env < env_tgt:
                    env = min(env_tgt, env + env_rate)
                elif env > env_tgt:
                    env = max(env_tgt, env - env_rate)

                if self.voices[v].steal_xfade_active:
                    var xp = self.voices[v].steal_xfade_pos
                    if xp < STEAL_XFADE_SAMPLES:
                        var w_new = (Float32(xp) + Float32(0.5)) / Float32(
                            STEAL_XFADE_SAMPLES
                        )
                        var w_old = Float32(1.0) - w_new
                        var tail_bus = max(
                            0, min(n_buses - 1, self.voices[v].steal_tail_bus_id)
                        )
                        if tail_bus == bus_idx:
                            out_l = (
                                self.voices[v].steal_tail_l[xp] * w_old
                                + out_l * w_new
                            )
                            out_r = (
                                self.voices[v].steal_tail_r[xp] * w_old
                                + out_r * w_new
                            )
                        else:
                            var t_off = self.compiled_graphs[cg_idx].bus_offset(tail_bus)
                            self.compiled_graphs[cg_idx].bus_planar_l[t_off + f] += (
                                self.voices[v].steal_tail_l[xp] * w_old
                            )
                            self.compiled_graphs[cg_idx].bus_planar_r[t_off + f] += (
                                self.voices[v].steal_tail_r[xp] * w_old
                            )
                            out_l *= w_new
                            out_r *= w_new
                        self.voices[v].steal_xfade_pos = xp + 1
                    else:
                        self.voices[v].steal_xfade_active = False

                self.compiled_graphs[cg_idx].bus_planar_l[bus_poff_v + f] += out_l
                self.compiled_graphs[cg_idx].bus_planar_r[bus_poff_v + f] += out_r
                if matched_tap_ring != 0:
                    _ = live_pcm_push_sample(matched_tap_ring, (out_l + out_r) * Float32(0.5))

                gl += d_gl
                gr += d_gr
                dl += d_dl
                dr += d_dr
                stp += d_stp

            em.virtual_frame_pos = pos
            em.env_gain = env
            if is_stream:
                stream_publish_read(s_ctrl, em.stream_ch, pos)
            if not is_live_pcm and not em.looping and pos >= total_f:
                em.active = False
                self.voices[v].active = False
            elif em.stopping and env <= Float32(0.0):
                em.active = False
                self.voices[v].active = False

            self.voices[v].cur_gain_l = tgt_gl
            self.voices[v].cur_gain_r = tgt_gr
            self.voices[v].cur_delay_l = tgt_dl
            self.voices[v].cur_delay_r = tgt_dr
            self.voices[v].cur_step = tgt_step
            self.voices[v].cur_reverb_send = tgt_rev

        for si in range(len(self.cycles_stem)):
            var sb = max(0, min(n_buses - 1, self.cycles_stem[si].bus_id))
            var sb_off = self.compiled_graphs[cg_idx].bus_offset(sb)
            self.cycles_stem[si].mix_into_bus_planar(
                self.compiled_graphs[cg_idx].bus_planar_l,
                self.compiled_graphs[cg_idx].bus_planar_r,
                sb_off,
                n_frames,
            )
        for pi in range(len(self.pcm_streams)):
            var pb = max(0, min(n_buses - 1, self.pcm_stream_bus[pi]))
            var pb_off = self.compiled_graphs[cg_idx].bus_offset(pb)
            _mix_pcm_stream_ring_planar(
                self.pcm_streams[pi],
                self.compiled_graphs[cg_idx].bus_planar_l,
                self.compiled_graphs[cg_idx].bus_planar_r,
                pb_off,
                n_frames,
                self.pcm_stream_gain[pi],
            )

        # Mix zero-WAV SIMD8 Modal Foley into BUS_SFX with per-voice Woodworth ITD + BVH8 occlusion LPF + FOA wet send
        var active_foley_imp = self.foley_bank.active_impact_count()
        var active_foley_cont = self.foley_bank.active_continuous_count()
        var total_active_foley = active_foley_imp + active_foley_cont
        if total_active_foley > 0:
            var fb = max(0, min(n_buses - 1, self.foley_bus_id))
            var fb_off = self.compiled_graphs[cg_idx].bus_offset(fb)
            var fz = max(0, min(AUX_REVERB_ZONES - 1, self.foley_reverb_zone))
            var fz_off = fz * MAX_QUANTUM_FRAMES
            var frev = max(Float32(0.0), min(Float32(1.0), self.foley_reverb_send))
            var target_fnorm = Float32(1.0) / sqrt(max(Float32(1.0), Float32(total_active_foley) * Float32(0.5)))
            self.foley_bank.energy_norm += (target_fnorm - self.foley_bank.energy_norm) * Float32(0.1)
            var f_scale = self.foley_bank.master_gain * self.foley_bank.energy_norm

            # Per-voice impact foley (Woodworth ITD delay + BVH8 occlusion LPF + FOA bus)
            for iv in range(FOLEY_MAX_IMPACT_VOICES):
                if not self.foley_bank.impact_voices[iv].active:
                    continue
                var is_sp = self.foley_bank.impact_voices[iv].has_world_pos
                var f_gl = self.foley_bank.impact_voices[iv].pan_l * f_scale
                var f_gr = self.foley_bank.impact_voices[iv].pan_r * f_scale
                var f_dl = Float32(0.0)
                var f_dr = Float32(0.0)
                var f_foa_c = foa_encode_dir(self.listener_fwd) * (max(frev, Float32(0.15)) * f_scale)
                var f_hoa_c = Array[Float32, HOA_CHANNELS](fill=Float32(0.0))
                var f_hoa_g = max(frev, Float32(0.15)) * f_scale
                if self.use_hoa_mode:
                    f_hoa_c = hoa_encode_dir(self.listener_fwd)
                if is_sp:
                    var wp = self.foley_bank.impact_voices[iv].world_pos
                    var hrtf = compute_woodworth_hrtf(
                        self.listener_pos,
                        self.listener_vel,
                        self.listener_fwd,
                        self.listener_right,
                        self.listener_up,
                        wp,
                        Vec3(),
                        Float32(1.5),
                        Float32(60.0),
                        self.foley_bank.impact_voices[iv].occlusion_gain,
                        self.foley_bank.impact_voices[iv].occlusion_cutoff_hz,
                        self.sr_f,
                    )
                    f_gl = hrtf.gain_l * f_scale
                    f_gr = hrtf.gain_r * f_scale
                    f_dl = hrtf.delay_l_samples
                    f_dr = hrtf.delay_r_samples
                    self.foley_imp_lpf_l[iv].set_params(hrtf.cutoff_l_hz, 0.707, self.sr_f)
                    self.foley_imp_lpf_r[iv].set_params(hrtf.cutoff_r_hz, 0.707, self.sr_f)
                    var dvec = wp - self.listener_pos
                    var fdir = dvec if dvec.length_squared() > Float32(1.0e-6) else self.listener_fwd
                    f_hoa_g = max(frev, hrtf.reverb_send) * Float32(0.5) * (f_gl + f_gr)
                    f_foa_c = foa_encode_dir(fdir) * f_hoa_g
                    if self.use_hoa_mode:
                        f_hoa_c = hoa_encode_dir(fdir)
                for f in range(n_frames):
                    if not self.foley_bank.impact_voices[iv].active:
                        break
                    var ms = self.foley_bank.impact_voices[iv].step()
                    var fl: Float32
                    var fr: Float32
                    var foa_ms = ms
                    if is_sp:
                        self.foley_imp_itd_l[iv].push(ms)
                        self.foley_imp_itd_r[iv].push(ms)
                        var lp_fl = self.foley_imp_lpf_l[iv].process(self.foley_imp_itd_l[iv].read_delayed(f_dl))
                        var lp_fr = self.foley_imp_lpf_r[iv].process(self.foley_imp_itd_r[iv].read_delayed(f_dr))
                        foa_ms = Float32(0.5) * (lp_fl + lp_fr)
                        fl = soft_clip_tanh(lp_fl * f_gl)
                        fr = soft_clip_tanh(lp_fr * f_gr)
                    else:
                        fl = soft_clip_tanh(ms * f_gl)
                        fr = soft_clip_tanh(ms * f_gr)
                    self.compiled_graphs[cg_idx].bus_planar_l[fb_off + f] += fl
                    self.compiled_graphs[cg_idx].bus_planar_r[fb_off + f] += fr
                    if frev > Float32(1.0e-4):
                        self.aux_send_l[fz_off + f] += fl * frev
                        self.aux_send_r[fz_off + f] += fr * frev
                    self.foa_bus.add_frame(f, f_foa_c * foa_ms)
                    foa_has_signal = True
                    if self.use_hoa_mode:
                        var h_sig = foa_ms * f_hoa_g
                        var hb = f * HOA_CHANNELS
                        for hch in range(HOA_CHANNELS):
                            self.hoa_bus.samples[hb + hch] += f_hoa_c[hch] * h_sig
                        hoa_has_signal = True

            # Per-voice continuous scrape/roll/splash foley (Woodworth ITD delay + BVH8 occlusion LPF + FOA/HOA bus)
            for cv in range(FOLEY_MAX_CONTINUOUS_VOICES):
                if not self.foley_bank.cont_voices[cv].active:
                    continue
                var is_sp = self.foley_bank.cont_voices[cv].has_world_pos
                var f_gl = self.foley_bank.cont_voices[cv].pan_l * f_scale
                var f_gr = self.foley_bank.cont_voices[cv].pan_r * f_scale
                var f_dl = Float32(0.0)
                var f_dr = Float32(0.0)
                var f_foa_c = foa_encode_dir(self.listener_fwd) * (max(frev, Float32(0.15)) * f_scale)
                var f_hoa_c = Array[Float32, HOA_CHANNELS](fill=Float32(0.0))
                var f_hoa_g = max(frev, Float32(0.15)) * f_scale
                if self.use_hoa_mode:
                    f_hoa_c = hoa_encode_dir(self.listener_fwd)
                if is_sp:
                    var wp = self.foley_bank.cont_voices[cv].world_pos
                    var hrtf = compute_woodworth_hrtf(
                        self.listener_pos,
                        self.listener_vel,
                        self.listener_fwd,
                        self.listener_right,
                        self.listener_up,
                        wp,
                        Vec3(),
                        Float32(1.5),
                        Float32(60.0),
                        self.foley_bank.cont_voices[cv].occlusion_gain,
                        self.foley_bank.cont_voices[cv].occlusion_cutoff_hz,
                        self.sr_f,
                    )
                    f_gl = hrtf.gain_l * f_scale
                    f_gr = hrtf.gain_r * f_scale
                    f_dl = hrtf.delay_l_samples
                    f_dr = hrtf.delay_r_samples
                    self.foley_cont_lpf_l[cv].set_params(hrtf.cutoff_l_hz, 0.707, self.sr_f)
                    self.foley_cont_lpf_r[cv].set_params(hrtf.cutoff_r_hz, 0.707, self.sr_f)
                    var dvec = wp - self.listener_pos
                    var fdir = dvec if dvec.length_squared() > Float32(1.0e-6) else self.listener_fwd
                    f_hoa_g = max(frev, hrtf.reverb_send) * Float32(0.5) * (f_gl + f_gr)
                    f_foa_c = foa_encode_dir(fdir) * f_hoa_g
                    if self.use_hoa_mode:
                        f_hoa_c = hoa_encode_dir(fdir)
                for f in range(n_frames):
                    if not self.foley_bank.cont_voices[cv].active:
                        break
                    var ms = self.foley_bank.cont_voices[cv].step()
                    var fl: Float32
                    var fr: Float32
                    var foa_ms = ms
                    if is_sp:
                        self.foley_cont_itd_l[cv].push(ms)
                        self.foley_cont_itd_r[cv].push(ms)
                        var lp_fl = self.foley_cont_lpf_l[cv].process(self.foley_cont_itd_l[cv].read_delayed(f_dl))
                        var lp_fr = self.foley_cont_lpf_r[cv].process(self.foley_cont_itd_r[cv].read_delayed(f_dr))
                        foa_ms = Float32(0.5) * (lp_fl + lp_fr)
                        fl = soft_clip_tanh(lp_fl * f_gl)
                        fr = soft_clip_tanh(lp_fr * f_gr)
                    else:
                        fl = soft_clip_tanh(ms * f_gl)
                        fr = soft_clip_tanh(ms * f_gr)
                    self.compiled_graphs[cg_idx].bus_planar_l[fb_off + f] += fl
                    self.compiled_graphs[cg_idx].bus_planar_r[fb_off + f] += fr
                    if frev > Float32(1.0e-4):
                        self.aux_send_l[fz_off + f] += fl * frev
                        self.aux_send_r[fz_off + f] += fr * frev
                    self.foa_bus.add_frame(f, f_foa_c * foa_ms)
                    foa_has_signal = True
                    if self.use_hoa_mode:
                        var h_sig = foa_ms * f_hoa_g
                        var hb = f * HOA_CHANNELS
                        for hch in range(HOA_CHANNELS):
                            self.hoa_bus.samples[hb + hch] += f_hoa_c[hch] * h_sig
                        hoa_has_signal = True

        # Mix zero-WAV FOA/HOA Biome Weather, Spatialized Vehicle Soundscapes & Room Acoustics into BUS_AMBIENCE
        var any_vehicle = False
        for vi in range(MAX_VEHICLE_AUDIO_SLOTS):
            if self.vehicle_active[vi]:
                any_vehicle = True
                break
        var foa_dry_has_signal = self.biome_enabled or any_vehicle
        if foa_dry_has_signal:
            if self.biome_enabled:
                # Isolate biome_gen in a dedicated FOA scratch buffer so emitters/foley already in foa_bus
                # are NEVER double-counted when copying 1st-order biome channels into hoa_bus[0..3] (`#059`).
                self.biome_foa_scratch.clear_frames(n_frames)
                self.biome_gen.render_foa_frames(
                    self.biome_weather, self.biome_foa_scratch, n_frames, self.biome_gain
                )
                for f in range(n_frames):
                    var fr = self.biome_foa_scratch.get_frame(f)
                    self.foa_bus.add_frame(f, fr)
                    if self.use_hoa_mode:
                        var hb = f * HOA_CHANNELS
                        self.hoa_bus.samples[hb + 0] += fr[0]
                        self.hoa_bus.samples[hb + 1] += fr[1]
                        self.hoa_bus.samples[hb + 2] += fr[2]
                        self.hoa_bus.samples[hb + 3] += fr[3]
                if self.use_hoa_mode:
                    hoa_has_signal = True
            if any_vehicle:
                for vi in range(MAX_VEHICLE_AUDIO_SLOTS):
                    if not self.vehicle_active[vi]:
                        continue
                    var tel = self.vehicle_tels[vi]
                    for f in range(n_frames):
                        self.vehicle_mono_buf[f] = self.vehicle_gens[vi].step_telemetry(tel)
                    var dvec = self.vehicle_positions[vi] - self.listener_pos
                    var dist = dvec.length()
                    var atten = Float32(3.5) / max(Float32(3.5), dist)
                    var dir_w = dvec if dist > Float32(1.0e-3) else self.listener_fwd
                    var vgain = self.vehicle_gains[vi] * atten
                    self.foa_bus.encode_mono_frames(
                        self.vehicle_mono_buf,
                        n_frames,
                        dir_w,
                        vgain,
                    )
                    if self.use_hoa_mode:
                        self.hoa_bus.encode_mono_frames(
                            self.vehicle_mono_buf,
                            n_frames,
                            dir_w,
                            vgain,
                        )
                        hoa_has_signal = True
            foa_has_signal = True

        if foa_has_signal or hoa_has_signal or self.foa_convolver_enabled:
            if self.use_hoa_mode:
                # True 3rd-order HOA: single world->listener rotation via HoaRotator.from_basis over all 16 channels
                var hrot = HoaRotator.from_basis(
                    self.listener_fwd, self.listener_right, self.listener_up
                )
                hrot.rotate_bus_frames(self.hoa_bus, n_frames)
                if self.foa_convolver_enabled and n_frames <= MAX_QUANTUM_FRAMES:
                    for f in range(n_frames):
                        var hb = f * HOA_CHANNELS
                        self.foa_in_w[f] = self.hoa_bus.samples[hb + 0]
                        self.foa_in_y[f] = self.hoa_bus.samples[hb + 1]
                        self.foa_in_z[f] = self.hoa_bus.samples[hb + 2]
                        self.foa_in_x[f] = self.hoa_bus.samples[hb + 3]
                    self.foa_convolver.process_block(
                        self.foa_in_w, self.foa_in_y, self.foa_in_z, self.foa_in_x,
                        self.foa_wet_w, self.foa_wet_y, self.foa_wet_z, self.foa_wet_x,
                    )
                    var fw = self.foa_convolver_wet
                    for f in range(n_frames):
                        var hb = f * HOA_CHANNELS
                        self.hoa_bus.samples[hb + 0] += self.foa_wet_w[f] * fw
                        self.hoa_bus.samples[hb + 1] += self.foa_wet_y[f] * fw
                        self.hoa_bus.samples[hb + 2] += self.foa_wet_z[f] * fw
                        self.hoa_bus.samples[hb + 3] += self.foa_wet_x[f] * fw
                if hoa_has_signal or foa_dry_has_signal or self.foa_convolver_enabled:
                    var amb_bus = min(n_buses - 1, BUS_AMBIENCE)
                    var amb_off = self.compiled_graphs[cg_idx].bus_offset(amb_bus)
                    if self.foa_binaural and self.use_hrir_binaural:
                        self.hrir_decoder.decode_hoa_binaural_planar(
                            self.hoa_bus,
                            self.compiled_graphs[cg_idx].bus_planar_l,
                            self.compiled_graphs[cg_idx].bus_planar_r,
                            n_frames,
                            additive=True,
                            dst_off=amb_off,
                        )
                    else:
                        self.hoa_decoder.decode_dualband_stereo_planar(
                            self.hoa_bus,
                            self.compiled_graphs[cg_idx].bus_planar_l,
                            self.compiled_graphs[cg_idx].bus_planar_r,
                            n_frames,
                            additive=True,
                            dst_off=amb_off,
                        )
            else:
                # 1st-order FOA path: single head-orientation rotation
                var rot = FoaRotator.from_basis(
                    self.listener_fwd, self.listener_right, self.listener_up
                )
                rot.rotate_bus_frames(self.foa_bus, n_frames)
                # Amortized 4-channel FOA NUPOLA convolution (diffuse 3D tail, zero `ir[0]` spike)
                if self.foa_convolver_enabled and n_frames <= MAX_QUANTUM_FRAMES:
                    for f in range(n_frames):
                        var fr = self.foa_bus.get_frame(f)
                        self.foa_in_w[f] = fr[0]
                        self.foa_in_y[f] = fr[1]
                        self.foa_in_z[f] = fr[2]
                        self.foa_in_x[f] = fr[3]
                    self.foa_convolver.process_block(
                        self.foa_in_w, self.foa_in_y, self.foa_in_z, self.foa_in_x,
                        self.foa_wet_w, self.foa_wet_y, self.foa_wet_z, self.foa_wet_x,
                    )
                    var fw = self.foa_convolver_wet
                    for f in range(n_frames):
                        var wet_v = SIMD[DType.float32, 4](
                            self.foa_wet_w[f] * fw,
                            self.foa_wet_y[f] * fw,
                            self.foa_wet_z[f] * fw,
                            self.foa_wet_x[f] * fw,
                        )
                        if foa_dry_has_signal:
                            self.foa_bus.add_frame(f, wet_v)
                        else:
                            # Emitters/foley already rendered dry binaural direct path on BUS_SFX;
                            # emit pure wet 3D FOA room tail on BUS_AMBIENCE without doubling dry sound.
                            self.foa_bus.set_frame(f, wet_v)
                if foa_dry_has_signal or self.foa_convolver_enabled:
                    var amb_bus = min(n_buses - 1, BUS_AMBIENCE)
                    var amb_off = self.compiled_graphs[cg_idx].bus_offset(amb_bus)
                    if self.foa_binaural and self.use_hrir_binaural:
                        self.hrir_decoder.decode_foa_binaural_planar(
                            self.foa_bus,
                            self.compiled_graphs[cg_idx].bus_planar_l,
                            self.compiled_graphs[cg_idx].bus_planar_r,
                            n_frames,
                            additive=True,
                            dst_off=amb_off,
                        )
                    elif self.foa_binaural:
                        self.foa_decoder.decode_binaural_planar(
                            self.foa_bus,
                            self.compiled_graphs[cg_idx].bus_planar_l,
                            self.compiled_graphs[cg_idx].bus_planar_r,
                            n_frames,
                            additive=True,
                            dst_off=amb_off,
                        )
                    else:
                        self.foa_decoder.decode_stereo_planar(
                            self.foa_bus,
                            self.compiled_graphs[cg_idx].bus_planar_l,
                            self.compiled_graphs[cg_idx].bus_planar_r,
                            n_frames,
                            additive=True,
                            dst_off=amb_off,
                        )

        # Advance equal-power MixSnapshot bus transition (cos/sin curve)
        if self.snap_active:
            self.snap_elapsed_frames += n_frames
            var u = min(Float32(1.0), Float32(self.snap_elapsed_frames) / Float32(max(1, self.snap_total_frames)))
            var ang = u * Float32(DSP_PI) * Float32(0.5)
            var w_old = cos(ang)
            var w_new = sin(ang)
            var eq_norm = Float32(1.0) / max(Float32(0.7071), w_old + w_new)
            for b in range(len(self.buses)):
                var g0 = self.snap_start_gains[b]
                var g1 = self.snap_target_gains[b]
                # Equal-power crossfade preserves perceived loudness across transitions
                var g_cur = (g0 * w_old + g1 * w_new) * (Float32(1.0) if abs(g0 - g1) < Float32(1.0e-4) else eq_norm)
                self.buses[b].gain = g_cur
                self.compiled_graphs[cg_idx].target_gains[b] = g_cur
                if u >= Float32(1.0):
                    self.buses[b].gain = g1
                    self.buses[b].muted = self.snap_target_mutes[b]
                    self.compiled_graphs[cg_idx].target_gains[b] = g1
                    self.compiled_graphs[cg_idx].muted[b] = self.snap_target_mutes[b]
            for fi in range(self.snap_fx_count):
                var fb = self.snap_fx_bus[fi]
                var fs = self.snap_fx_slot[fi]
                if fb >= 0 and fb < len(self.buses) and fs >= 0 and fs < len(self.buses[fb].effect_slots):
                    if u >= Float32(1.0):
                        self.buses[fb].effect_slots[fs].p0 = self.snap_fx_t0[fi]
                        self.buses[fb].effect_slots[fs].p1 = self.snap_fx_t1[fi]
                        self.buses[fb].effect_slots[fs].p2 = self.snap_fx_t2[fi]
                    else:
                        self.buses[fb].effect_slots[fs].p0 = self.snap_fx_s0[fi] + (self.snap_fx_t0[fi] - self.snap_fx_s0[fi]) * u
                        self.buses[fb].effect_slots[fs].p1 = self.snap_fx_s1[fi] + (self.snap_fx_t1[fi] - self.snap_fx_s1[fi]) * u
                        self.buses[fb].effect_slots[fs].p2 = self.snap_fx_s2[fi] + (self.snap_fx_t2[fi] - self.snap_fx_s2[fi]) * u
                    self.buses[fb].effect_slots[fs].refresh_params(self.sr_f)
            if u >= Float32(1.0):
                self.snap_active = False
                self.snap_fx_count = 0

        var eq_active_eps = Float32(1.0e-5)
        var pl_base = Int(self.compiled_graphs[cg_idx].bus_planar_l.unsafe_ptr())
        var pr_base = Int(self.compiled_graphs[cg_idx].bus_planar_r.unsafe_ptr())
        var use_cg_order = len(self.compiled_graphs[cg_idx].order) > 0
        var order_len = len(self.compiled_graphs[cg_idx].order) if use_cg_order else len(self.post_order)
        for po_i in range(order_len):
            var b = self.compiled_graphs[cg_idx].order[po_i] if use_cg_order else self.post_order[po_i]
            if b < 0 or b >= n_buses:
                continue
            var bus_poff = self.compiled_graphs[cg_idx].bus_offset(b)
            # Pre-fader bus-to-bus MixGraph sends (pure-planar SIMD4; feedback cycles carry to next quantum)
            for si in range(len(self.buses[b].sends)):
                var snd = self.buses[b].sends[si]
                if snd.pre_fader and snd.gain > Float32(1.0e-5) and snd.target_bus >= 0 and snd.target_bus < n_buses and snd.target_bus != b:
                    var dst_pos = self.bus_order_pos[snd.target_bus] if snd.target_bus < len(self.bus_order_pos) else -1
                    if dst_pos > po_i:
                        var dst_poff = self.compiled_graphs[cg_idx].bus_offset(snd.target_bus)
                        _simd4_mix_add_scaled_ptr(
                            pl_base + dst_poff * 4,
                            pl_base + bus_poff * 4,
                            n_frames,
                            snd.gain,
                        )
                        _simd4_mix_add_scaled_ptr(
                            pr_base + dst_poff * 4,
                            pr_base + bus_poff * 4,
                            n_frames,
                            snd.gain,
                        )
                    else:
                        _simd4_mix_add_scaled_ptr(
                            Int(self.buses[snd.target_bus].feedback_l.unsafe_ptr()),
                            pl_base + bus_poff * 4,
                            n_frames,
                            snd.gain,
                        )
                        _simd4_mix_add_scaled_ptr(
                            Int(self.buses[snd.target_bus].feedback_r.unsafe_ptr()),
                            pr_base + bus_poff * 4,
                            n_frames,
                            snd.gain,
                        )
                        self.buses[snd.target_bus].has_feedback = True

            if b == BUS_MASTER:
                var rev_slew = self.reverb_slew_coeff
                for z in range(AUX_REVERB_ZONES):
                    var z_off = z * MAX_QUANTUM_FRAMES
                    var tgt_fb = self.reverb_target_fb[z]
                    var tgt_dp = self.reverb_target_damp[z]
                    var tgt_wt = self.reverb_target_wet[z]
                    if self.aux_gains[z] <= Float32(1.0e-5) and tgt_wt <= Float32(1.0e-5):
                        # Still smoothly track feedback/damp even when wet send is muted
                        var blk_slew = min(Float32(1.0), rev_slew * Float32(n_frames))
                        self.reverb_zones[z].feedback += (tgt_fb - self.reverb_zones[z].feedback) * blk_slew
                        self.reverb_zones[z].damp += (tgt_dp - self.reverb_zones[z].damp) * blk_slew
                        continue
                    for f in range(n_frames):
                        # Smooth per-sample Sabine RT60 / damp / wet slew (zero zipper noise)
                        self.reverb_zones[z].feedback += (tgt_fb - self.reverb_zones[z].feedback) * rev_slew
                        self.reverb_zones[z].damp += (tgt_dp - self.reverb_zones[z].damp) * rev_slew
                        self.aux_gains[z] += (tgt_wt - self.aux_gains[z]) * rev_slew
                        var zg = self.aux_gains[z]
                        var sl = self.aux_send_l[z_off + f]
                        var sr = self.aux_send_r[z_off + f]
                        var wet = self.reverb_zones[z].process_send(sl, sr)
                        self.compiled_graphs[cg_idx].bus_planar_l[bus_poff + f] += wet[0] * zg
                        self.compiled_graphs[cg_idx].bus_planar_r[bus_poff + f] += wet[1] * zg
                if self.convolver_enabled and self.convolver.has_ir():
                    var cz = max(0, min(AUX_REVERB_ZONES - 1, self.convolver_zone))
                    var cz_off = cz * MAX_QUANTUM_FRAMES
                    self.convolver.process_wet_frames_additive_planar(
                        self.aux_send_l,
                        self.aux_send_r,
                        cz_off,
                        self.compiled_graphs[cg_idx].bus_planar_l,
                        self.compiled_graphs[cg_idx].bus_planar_r,
                        bus_poff,
                        n_frames,
                        Float32(1.0),
                    )

            var cg_muted = (
                self.compiled_graphs[cg_idx].muted[b]
                if b < len(self.compiled_graphs[cg_idx].muted)
                else self.buses[b].muted
            )
            var cg_gain = (
                self.compiled_graphs[cg_idx].target_gains[b]
                if b < len(self.compiled_graphs[cg_idx].target_gains)
                else self.buses[b].gain
            )
            var bus_gain = Float32(0.0) if cg_muted else cg_gain
            var use_eq = (
                abs(self.buses[b].eq_low_gain - Float32(1.0)) > eq_active_eps
                or abs(self.buses[b].eq_mid_gain - Float32(1.0))
                > eq_active_eps
                or abs(self.buses[b].eq_high_gain - Float32(1.0))
                > eq_active_eps
            )

            var target_duck = Float32(1.0)
            var sc_id = self.buses[b].sidechain_bus
            if sc_id >= 0 and sc_id < n_buses:
                var sc_db = self.buses[sc_id].last_rms_db
                if sc_db > self.buses[b].duck_threshold_db:
                    var over = min(
                        Float32(1.0),
                        (sc_db - self.buses[b].duck_threshold_db)
                        / Float32(18.0),
                    )
                    target_duck = exp(
                        (self.buses[b].duck_amount_db * over)
                        * Float32(0.11512925465)
                    )

            var sum_sq = Float32(0.0)
            var peak_b = Float32(0.0)
            var low_d = self.buses[b].eq_low_gain - Float32(1.0)
            var mid_d = self.buses[b].eq_mid_gain - Float32(1.0)
            var high_d = self.buses[b].eq_high_gain - Float32(1.0)
            var g_start = self.prev_bus_gains[b] if b < len(self.prev_bus_gains) else bus_gain
            if b < len(self.prev_bus_gains):
                self.prev_bus_gains[b] = bus_gain

            if not use_eq and not self.buses[b].comp_enabled and sc_id < 0:
                # Pure-planar SIMD4 vectorized gain-slew ramp + meter in-place (zero interleave roundtrip)
                var pm = _simd4_planar_gain_ramp_inplace_and_meter(
                    self.compiled_graphs[cg_idx].bus_planar_l,
                    self.compiled_graphs[cg_idx].bus_planar_r,
                    bus_poff,
                    n_frames,
                    g_start,
                    bus_gain,
                )
                sum_sq = pm[0]
                peak_b = pm[1]
            else:
                var dg_slew = (bus_gain - g_start) * inv_frames
                for f in range(n_frames):
                    var g_cur = g_start + dg_slew * Float32(f)
                    var xl = self.compiled_graphs[cg_idx].bus_planar_l[bus_poff + f] * g_cur
                    var xr = self.compiled_graphs[cg_idx].bus_planar_r[bus_poff + f] * g_cur

                    if use_eq:
                        _ = self.buses[b].svf_low_l.process(xl)
                        _ = self.buses[b].svf_low_r.process(xr)
                        xl += low_d * self.buses[b].svf_low_l.lp
                        xr += low_d * self.buses[b].svf_low_r.lp

                        _ = self.buses[b].svf_mid_l.process(xl)
                        _ = self.buses[b].svf_mid_r.process(xr)
                        xl += mid_d * (
                            self.buses[b].svf_mid_l.k * self.buses[b].svf_mid_l.bp
                        )
                        xr += mid_d * (
                            self.buses[b].svf_mid_r.k * self.buses[b].svf_mid_r.bp
                        )

                        _ = self.buses[b].svf_high_l.process(xl)
                        _ = self.buses[b].svf_high_r.process(xr)
                        xl += high_d * self.buses[b].svf_high_l.hp
                        xr += high_d * self.buses[b].svf_high_r.hp

                    if self.buses[b].comp_enabled:
                        var p_sq = Float32(0.5) * (xl * xl + xr * xr)
                        var c_coef = (
                            self.buses[b].comp_attack_coeff
                            if p_sq > self.buses[b].comp_env_sq
                            else self.buses[b].comp_release_coeff
                        )
                        self.buses[b].comp_env_sq = (
                            p_sq + (self.buses[b].comp_env_sq - p_sq) * c_coef
                        )
                        if self.buses[b].comp_env_sq > Float32(1.0e-10):
                            var env_db = Float32(
                                10.0 * log10(Float64(self.buses[b].comp_env_sq))
                            )
                            if env_db > self.buses[b].comp_threshold_db:
                                var gr_db = (
                                    self.buses[b].comp_threshold_db - env_db
                                ) * (
                                    Float32(1.0)
                                    - Float32(1.0)
                                    / max(Float32(1.0), self.buses[b].comp_ratio)
                                )
                                var cg = (
                                    exp(gr_db * Float32(0.11512925465))
                                    * self.buses[b].comp_makeup_gain
                                )
                                xl *= cg
                                xr *= cg
                            else:
                                xl *= self.buses[b].comp_makeup_gain
                                xr *= self.buses[b].comp_makeup_gain

                    if sc_id >= 0:
                        var d_coef = (
                            self.buses[b].duck_attack_coeff
                            if target_duck < self.buses[b].duck_env
                            else self.buses[b].duck_release_coeff
                        )
                        self.buses[b].duck_env = (
                            target_duck
                            + (self.buses[b].duck_env - target_duck) * d_coef
                        )
                        xl *= self.buses[b].duck_env
                        xr *= self.buses[b].duck_env

                    self.compiled_graphs[cg_idx].bus_planar_l[bus_poff + f] = xl
                    self.compiled_graphs[cg_idx].bus_planar_r[bus_poff + f] = xr

                    var sq = Float32(0.5) * (xl * xl + xr * xr)
                    sum_sq += sq
                    var pk = max(abs(xl), abs(xr))
                    if pk > peak_b:
                        peak_b = pk

            # Execute modular DspEffectSlot insert rack directly on planar CompiledMixGraph banks (zero roundtrips!)
            if len(self.buses[b].effect_slots) > 0:
                for fx_i in range(len(self.buses[b].effect_slots)):
                    if self.buses[b].effect_slots[fx_i].enabled:
                        self.buses[b].effect_slots[fx_i].process_block_planar(
                            self.compiled_graphs[cg_idx].bus_planar_l,
                            self.compiled_graphs[cg_idx].bus_planar_r,
                            bus_poff,
                            n_frames,
                            self.sr_f,
                        )
                var post_m = self.compiled_graphs[cg_idx].meter_bus_planar(b, n_frames)
                sum_sq = post_m[0]
                peak_b = post_m[1]

            var mean_sq = sum_sq * inv_frames
            self.buses[b].last_rms_db = (
                Float32(10.0 * log10(Float64(mean_sq)))
                if mean_sq > Float32(1.0e-10)
                else Float32(-100.0)
            )
            self.buses[b].last_peak = peak_b

            # Post-fader bus-to-bus MixGraph sends (pure-planar SIMD4; feedback cycles carry to next quantum)
            for si in range(len(self.buses[b].sends)):
                var snd = self.buses[b].sends[si]
                if not snd.pre_fader and snd.gain > Float32(1.0e-5) and snd.target_bus >= 0 and snd.target_bus < n_buses and snd.target_bus != b:
                    var dst_pos = self.bus_order_pos[snd.target_bus] if snd.target_bus < len(self.bus_order_pos) else -1
                    if dst_pos > po_i:
                        var dst_poff = self.compiled_graphs[cg_idx].bus_offset(snd.target_bus)
                        _simd4_mix_add_scaled_ptr(
                            pl_base + dst_poff * 4,
                            pl_base + bus_poff * 4,
                            n_frames,
                            snd.gain,
                        )
                        _simd4_mix_add_scaled_ptr(
                            pr_base + dst_poff * 4,
                            pr_base + bus_poff * 4,
                            n_frames,
                            snd.gain,
                        )
                    else:
                        _simd4_mix_add_scaled_ptr(
                            Int(self.buses[snd.target_bus].feedback_l.unsafe_ptr()),
                            pl_base + bus_poff * 4,
                            n_frames,
                            snd.gain,
                        )
                        _simd4_mix_add_scaled_ptr(
                            Int(self.buses[snd.target_bus].feedback_r.unsafe_ptr()),
                            pr_base + bus_poff * 4,
                            n_frames,
                            snd.gain,
                        )
                        self.buses[snd.target_bus].has_feedback = True

            if b != BUS_MASTER:
                for z in range(AUX_REVERB_ZONES):
                    var s_gain = self.buses[b].aux_sends[z]
                    if s_gain > Float32(1.0e-5):
                        var z_off = z * MAX_QUANTUM_FRAMES
                        for f in range(n_frames):
                            self.aux_send_l[z_off + f] += (
                                self.compiled_graphs[cg_idx].bus_planar_l[bus_poff + f] * s_gain
                            )
                            self.aux_send_r[z_off + f] += (
                                self.compiled_graphs[cg_idx].bus_planar_r[bus_poff + f] * s_gain
                            )

                var parent = self.buses[b].parent_bus
                if parent >= 0 and parent < n_buses:
                    var p_off = self.compiled_graphs[cg_idx].bus_offset(parent)
                    _simd4_mix_add_scaled_ptr(
                        pl_base + p_off * 4,
                        pl_base + bus_poff * 4,
                        n_frames,
                        Float32(1.0),
                    )
                    _simd4_mix_add_scaled_ptr(
                        pr_base + p_off * 4,
                        pr_base + bus_poff * 4,
                        n_frames,
                        Float32(1.0),
                    )

        var master_off = self.compiled_graphs[cg_idx].bus_offset(BUS_MASTER)
        var dc_r = Float32(0.9995)
        var sub_sq = Float32(0.0)
        var mid_sq = Float32(0.0)
        var high_sq = Float32(0.0)
        var master_sq = Float32(0.0)
        var master_pk = Float32(0.0)
        for f in range(n_frames):
            var ml = self.compiled_graphs[cg_idx].bus_planar_l[master_off + f]
            var mr = self.compiled_graphs[cg_idx].bus_planar_r[master_off + f]

            if isnan(ml) or isinf(ml):
                ml = 0.0
            if isnan(mr) or isinf(mr):
                mr = 0.0

            if self.dc_enabled:
                var yl = ml - self.dc_x_l + dc_r * self.dc_y_l
                self.dc_x_l = ml
                self.dc_y_l = yl
                ml = yl

                var yr = mr - self.dc_x_r + dc_r * self.dc_y_r
                self.dc_x_r = mr
                self.dc_y_r = yr
                mr = yr

            self.lufs_meter.process_frame(ml, mr)
            var lim = self.limiter.process(ml, mr)
            var fl = lim[0]
            var fr = lim[1]
            if isnan(fl) or isinf(fl):
                fl = 0.0
            if isnan(fr) or isinf(fr):
                fr = 0.0
            out_lr[f * 2] = fl
            out_lr[f * 2 + 1] = fr

            var mono = (fl + fr) * Float32(0.5)
            var sub_s = self.telem_sub_svf.process(mono)
            var rem = mono - sub_s
            _ = self.telem_high_svf.process(rem)
            var mid_s = self.telem_high_svf.lp
            var high_s = self.telem_high_svf.hp
            sub_sq += sub_s * sub_s
            mid_sq += mid_s * mid_s
            high_sq += high_s * high_s
            master_sq += Float32(0.5) * (fl * fl + fr * fr)
            var pk = max(abs(fl), abs(fr))
            if pk > master_pk:
                master_pk = pk

        # Tap final mixed stereo output (downmixed & anti-aliased variable-rate resampled for VOIP AEC `#062`)
        if self.far_ref_ring_addr != 0 and n_frames > 0:
            var target_sr = max(
                8000,
                min(
                    96000,
                    Int(
                        Pointer[Atomic[Int64], MutAnyOrigin](
                            unsafe_from_address=self.far_ref_ring_addr + _LPCM_SR_OFF
                        )[unsafe_offset=0].load()
                    ),
                ),
            )
            for i in range(n_frames):
                self.far_ref_mono_scratch[i] = Float32(0.5) * (out_lr[i * 2] + out_lr[i * 2 + 1])
            if target_sr == self.sample_rate:
                if self.far_ref_aa_configured_sr != target_sr:
                    self.far_ref_aa_configured_sr = target_sr
                    self.far_ref_phase = 0.0
                _ = live_pcm_push(self.far_ref_ring_addr, self.far_ref_mono_scratch, n_frames)
            else:
                if target_sr < self.sample_rate:
                    if self.far_ref_aa_configured_sr != target_sr:
                        var aa_fc = Float32(target_sr) * Float32(0.45)
                        # 4th-order Butterworth cascade (two CytomicSVF LP stages tuned to 0.45 * target_sr)
                        self.far_ref_aa_svf1 = CytomicSVF(aa_fc, Float32(0.5411961), self.sr_f)
                        self.far_ref_aa_svf2 = CytomicSVF(aa_fc, Float32(1.3065630), self.sr_f)
                        self.far_ref_aa_configured_sr = target_sr
                        self.far_ref_phase = 0.0
                    for i in range(n_frames):
                        _ = self.far_ref_aa_svf1.process(self.far_ref_mono_scratch[i])
                        _ = self.far_ref_aa_svf2.process(self.far_ref_aa_svf1.lp)
                        self.far_ref_mono_scratch[i] = self.far_ref_aa_svf2.lp
                elif self.far_ref_aa_configured_sr != target_sr:
                    self.far_ref_aa_configured_sr = target_sr
                    self.far_ref_phase = 0.0
                var step = Float64(self.sample_rate) / Float64(target_sr)
                var ref_n = 0
                var ph = self.far_ref_phase
                while ph < Float64(n_frames):
                    var i0 = Int(ph)
                    var i1 = min(n_frames - 1, i0 + 1)
                    var frac = Float32(ph - Float64(i0))
                    var m0 = self.far_ref_mono_scratch[i0]
                    var m1 = self.far_ref_mono_scratch[i1]
                    self.far_ref_scratch[ref_n] = m0 + (m1 - m0) * frac
                    ref_n += 1
                    ph += step
                    if ref_n >= len(self.far_ref_scratch):
                        _ = live_pcm_push(self.far_ref_ring_addr, self.far_ref_scratch, ref_n)
                        ref_n = 0
                self.far_ref_phase = ph - Float64(n_frames)
                if ref_n > 0:
                    _ = live_pcm_push(self.far_ref_ring_addr, self.far_ref_scratch, ref_n)

        var q_sub = sqrt(max(Float32(0.0), sub_sq * inv_frames))
        var q_mid = sqrt(max(Float32(0.0), mid_sq * inv_frames))
        var q_high = sqrt(max(Float32(0.0), high_sq * inv_frames))
        var q_rms = sqrt(max(Float32(0.0), master_sq * inv_frames))
        # Fast attack / smooth release spectral & loudness telemetry envelopes
        self.telem_sub_band_local = max(q_sub, self.telem_sub_band_local * Float32(0.75) + q_sub * Float32(0.25))
        self.telem_mid_band_local = max(q_mid, self.telem_mid_band_local * Float32(0.75) + q_mid * Float32(0.25))
        self.telem_high_band_local = max(q_high, self.telem_high_band_local * Float32(0.75) + q_high * Float32(0.25))
        self.telem_rms_local = self.telem_rms_local * Float32(0.6) + q_rms * Float32(0.4)
        self.telem_peak_local = max(master_pk, self.telem_peak_local * Float32(0.72))
        self.telem_true_peak_dbtp_local = (
            Float32(20.0 * log10(Float64(self.telem_peak_local)))
            if self.telem_peak_local > Float32(1.0e-5)
            else Float32(-100.0)
        )

        # Live zero-alloc 256-pt Hann FFT for 8-band spectrum + spectral centroid telemetry mirror
        var fft_n = 256
        var fft_copy = min(fft_n, n_frames)
        var two_pi_n = Float32(2.0) * Float32(DSP_PI) / Float32(fft_n)
        for k in range(fft_copy):
            var mono = Float32(0.5) * (out_lr[k * 2] + out_lr[k * 2 + 1])
            var hann = Float32(0.5) * (Float32(1.0) - cos(two_pi_n * Float32(k)))
            self.telem_fft_re[k] = mono * hann
            self.telem_fft_im[k] = Float32(0.0)
        for k in range(fft_copy, fft_n):
            self.telem_fft_re[k] = Float32(0.0)
            self.telem_fft_im[k] = Float32(0.0)
        fft_radix2(self.telem_fft_re, self.telem_fft_im, False)
        var bin_hz = self.sr_f / Float32(fft_n)
        var inv_fft = Float32(1.0) / Float32(fft_n)
        var b_pow = Array[Float32, 8](fill=Float32(0.0))
        var mag_sum = Float32(0.0)
        var hz_sum = Float32(0.0)
        var edges = Array[Float32, 9](fill=Float32(20000.0))
        edges[0] = 20.0; edges[1] = 60.0; edges[2] = 250.0; edges[3] = 500.0
        edges[4] = 2000.0; edges[5] = 4000.0; edges[6] = 6000.0; edges[7] = 12000.0; edges[8] = 24000.0
        for b_i in range(1, fft_n // 2):
            var re = self.telem_fft_re[b_i]
            var im = self.telem_fft_im[b_i]
            var mag = sqrt(re * re + im * im) * inv_fft
            var hz = Float32(b_i) * bin_hz
            mag_sum += mag
            hz_sum += mag * hz
            for bi in range(8):
                if hz >= edges[bi] and hz < edges[bi + 1]:
                    b_pow[bi] += mag * mag
                    break
        if mag_sum > Float32(1.0e-7):
            self.telem_spectral_centroid_local = hz_sum / mag_sum
        for bi in range(8):
            var lv = min(Float32(1.0), sqrt(b_pow[bi]) * Float32(12.0))
            self.telem_band_energies_local[bi] = max(lv, self.telem_band_energies_local[bi] * Float32(0.76) + lv * Float32(0.24))

        self.telem_sample_clock += Int64(n_frames)
        self.rt_sample_frame += Int64(n_frames)
        var found_stem = False
        var max_kick = Float32(0.0)
        var max_snare = Float32(0.0)
        var max_hat = Float32(0.0)
        var max_pulse = Float32(0.0)
        for si in range(len(self.cycles_stem)):
            if not self.cycles_stem[si].active:
                continue
            ref eng = self.cycles_stem[si].active_engine_ptr()[unsafe_offset=0]
            if not found_stem:
                found_stem = True
                var cyc = eng.now().to_float()
                if isfinite(cyc):
                    var cyc_floor = floor(cyc)
                    self.telem_bar_index_local = Int(cyc_floor)
                    self.telem_cycle_phase_local = Float32(cyc - cyc_floor)
                    var beat_f = cyc * 4.0
                    self.telem_bpm_phase_local = Float32(beat_f - floor(beat_f))
            max_kick = max(max_kick, eng.kick_env)
            max_snare = max(max_snare, eng.snare_env)
            max_hat = max(max_hat, eng.hat_env)
            max_pulse = max(max_pulse, eng.beat_pulse)
        if found_stem:
            self.telem_kick_env_local = max_kick
            self.telem_snare_env_local = max_snare
            self.telem_hat_env_local = max_hat
            self.telem_beat_pulse_local = max_pulse
        else:
            # Fallback 120 BPM master clock (0.5 cycles/sec, 2 beats/sec)
            var t_sec = Float64(self.telem_sample_clock) / Float64(self.sample_rate)
            var cyc = t_sec * 0.5
            var beat_f = cyc * 4.0
            self.telem_bar_index_local = Int(floor(cyc))
            self.telem_cycle_phase_local = Float32(cyc - floor(cyc))
            self.telem_bpm_phase_local = Float32(beat_f - floor(beat_f))
            var beat_i = Int(floor(beat_f))
            if beat_i != self.telem_fallback_beat_idx:
                self.telem_fallback_beat_idx = beat_i
                self.telem_beat_pulse_local = Float32(1.0)
            else:
                self.telem_beat_pulse_local *= exp(-Float32(n_frames) / self.sr_f * Float32(8.0))
            self.telem_kick_env_local = max(self.telem_sub_band_local, self.telem_kick_env_local * Float32(0.82))
            self.telem_snare_env_local = max(self.telem_mid_band_local, self.telem_snare_env_local * Float32(0.80))
            self.telem_hat_env_local = max(self.telem_high_band_local, self.telem_hat_env_local * Float32(0.75))

        self._release_dead_streams()
        self.quantums_rendered_local += 1
        self._publish_liveness()
        self._publish_telemetry()

    def _publish_backend(self):
        if self.telemetry_atomic == 0:
            return
        self._telem_ptr(_TELEM_BACKEND)[unsafe_offset=0].store(Int64(self.backend))
        self._telem_ptr(_TELEM_RECONNECTS)[unsafe_offset=0].store(Int64(self.reconnects_local))
        self._telem_ptr(_TELEM_DEVICE_LOST)[unsafe_offset=0].store(Int64(self.device_lost_local))

    def _drop_backend(mut self):
        """Closes the failed output and signals the off-RT recovery thread to reconnect with backoff."""
        if self.backend == AUDIO_BACKEND_PULSE or self.pulse.connected():
            self.pulse.close()
        if self.backend == AUDIO_BACKEND_WASAPI or self.wasapi_sink.connected():
            self.wasapi_sink.close()
        if self.backend == AUDIO_BACKEND_COREAUDIO or self.coreaudio_sink.connected():
            self.coreaudio_sink.close()
        if self.backend == AUDIO_BACKEND_AAUDIO or self.aaudio_sink.is_open():
            self.aaudio_sink.close()
        if self.alsa_fd >= 0:
            alsa_close_pcm(self.alsa_fd)
            self.alsa_fd = -1
        self.alsa_pending_frames = 0
        self.alsa_pending_offset = 0
        self.backend = AUDIO_BACKEND_NONE
        self.device_lost_local += 1
        self.backoff_ms = RECONNECT_BACKOFF_MIN_MS
        self.next_attempt_s = get_time() + Float64(self.backoff_ms) * 0.001
        self._publish_backend()
        if self.telemetry_atomic != 0:
            self._telem_ptr(_TELEM_RECONNECT_STATE)[unsafe_offset=0].store(
                _RECONNECT_REQUESTED
            )

    def try_open_backend(mut self) -> Bool:
        """Opens the platform-native output (`wasapi:*` on Windows, `coreaudio:*` on macOS,
        `pulse:*` / `alsa:*` on Linux, or headless RT mode). Called on the control thread."""
        if self.headless_rt_mode:
            self.backend = AUDIO_BACKEND_HEADLESS
            self._publish_backend()
            return True
        var pref = self.preferred_device
        var target_backend = resolve_platform_audio_backend_id(pref)
        if target_backend == AUDIO_BACKEND_WASAPI:
            self.wasapi_sink.close()
            if self.wasapi_sink.open(self.sample_rate, self.quantum_frames, pref):
                self.backend = AUDIO_BACKEND_WASAPI
                self._publish_backend()
                return True
            self.wasapi_sink.close()
            self.backend = AUDIO_BACKEND_NONE
            self._publish_backend()
            return False
        if target_backend == AUDIO_BACKEND_AAUDIO:
            self.aaudio_sink.close()
            if self.aaudio_sink.open(self.sample_rate, 2, self.quantum_frames, True, False):
                self.backend = AUDIO_BACKEND_AAUDIO
                self._publish_backend()
                return True
            self.aaudio_sink.close()
            self.backend = AUDIO_BACKEND_NONE
            self._publish_backend()
            return False
        if target_backend == AUDIO_BACKEND_COREAUDIO:
            if current_target_os() == TARGET_OS_IOS:
                _ = configure_ios_audio_session(
                    AV_AUDIO_SESSION_CATEGORY_PLAYBACK,
                    AV_AUDIO_SESSION_OPTION_MIX_WITH_OTHERS,
                    Float64(self.sample_rate),
                    Float64(self.quantum_frames) / Float64(max(8000, self.sample_rate)),
                )
                _ = set_audio_session_active(True)
            self.coreaudio_sink.close()
            if self.coreaudio_sink.open(self.sample_rate, self.quantum_frames, pref):
                self.backend = AUDIO_BACKEND_COREAUDIO
                self._publish_backend()
                return True
            self.coreaudio_sink.close()
            self.backend = AUDIO_BACKEND_NONE
            self._publish_backend()
            return False
        var block_bytes = self.quantum_frames * 4
        var alsa_only = pref.startswith("alsa:")
        if not alsa_only:
            var sink = String("")
            if pref.startswith("pulse:"):
                sink = String(pref[byte=6:])
            self.pulse.close()
            if self.pulse.connect(self.sample_rate, block_bytes, sink):
                self.backend = AUDIO_BACKEND_PULSE
                self._publish_backend()
                return True
            self.pulse.close()
        if alsa_only or self.allow_alsa_fallback:
            var out_period = self.quantum_frames
            var out_buffer = self.quantum_frames * 4
            var fd: Int
            if alsa_only:
                fd = _alsa_open_node(String(pref[byte=5:]), self.sample_rate, self.quantum_frames, out_period, out_buffer)
            else:
                fd = alsa_open_pcm(self.sample_rate, self.quantum_frames, out_period, out_buffer)
            if fd >= 0:
                self.alsa_fd = fd
                self.alsa_period_frames = out_period
                self.alsa_pending_frames = 0
                self.alsa_pending_offset = 0
                self.backend = AUDIO_BACKEND_ALSA
                self._publish_backend()
                return True
        self.backend = AUDIO_BACKEND_NONE
        self._publish_backend()
        return False

    def _try_open_staged_backend(mut self) -> Bool:
        """Runs on the non-RT recovery thread to reopen WASAPI/CoreAudio/PulseAudio/ALSA without blocking RT."""
        self.staged_pulse.close()
        self.staged_wasapi_sink.close()
        self.staged_coreaudio_sink.close()
        self.staged_aaudio_sink.close()
        if self.staged_alsa_fd >= 0:
            alsa_close_pcm(self.staged_alsa_fd)
            self.staged_alsa_fd = -1
        self.staged_backend = AUDIO_BACKEND_NONE
        if self.headless_rt_mode:
            self.staged_backend = AUDIO_BACKEND_HEADLESS
            return True
        var pref = self.preferred_device
        var target_backend = resolve_platform_audio_backend_id(pref)
        if target_backend == AUDIO_BACKEND_AAUDIO:
            if self.staged_aaudio_sink.open(self.sample_rate, 2, self.quantum_frames, True, False):
                self.staged_backend = AUDIO_BACKEND_AAUDIO
                return True
            self.staged_aaudio_sink.close()
            return False
        if target_backend == AUDIO_BACKEND_WASAPI:
            if self.staged_wasapi_sink.open(self.sample_rate, self.quantum_frames, pref):
                self.staged_backend = AUDIO_BACKEND_WASAPI
                return True
            self.staged_wasapi_sink.close()
            return False
        if target_backend == AUDIO_BACKEND_COREAUDIO:
            if current_target_os() == TARGET_OS_IOS:
                _ = configure_ios_audio_session(
                    AV_AUDIO_SESSION_CATEGORY_PLAYBACK,
                    AV_AUDIO_SESSION_OPTION_MIX_WITH_OTHERS,
                    Float64(self.sample_rate),
                    Float64(self.quantum_frames) / Float64(max(8000, self.sample_rate)),
                )
                _ = set_audio_session_active(True)
            if self.staged_coreaudio_sink.open(self.sample_rate, self.quantum_frames, pref):
                self.staged_backend = AUDIO_BACKEND_COREAUDIO
                return True
            self.staged_coreaudio_sink.close()
            return False
        var block_bytes = self.quantum_frames * 4
        var alsa_only = pref.startswith("alsa:")
        if not alsa_only:
            var sink = String("")
            if pref.startswith("pulse:"):
                sink = String(pref[byte=6:])
            if self.staged_pulse.connect(self.sample_rate, block_bytes, sink):
                self.staged_backend = AUDIO_BACKEND_PULSE
                return True
            self.staged_pulse.close()
        if alsa_only or self.allow_alsa_fallback:
            var out_period = self.quantum_frames
            var out_buffer = self.quantum_frames * 4
            var fd: Int
            if alsa_only:
                fd = _alsa_open_node(String(pref[byte=5:]), self.sample_rate, self.quantum_frames, out_period, out_buffer)
            else:
                fd = alsa_open_pcm(self.sample_rate, self.quantum_frames, out_period, out_buffer)
            if fd >= 0:
                self.staged_alsa_fd = fd
                self.staged_alsa_period_frames = out_period
                self.staged_backend = AUDIO_BACKEND_ALSA
                return True
        return False

    def _recovery_thread_loop(mut self):
        """Background control/recovery thread: handles blocking backend reconnects with exponential
        backoff so the RT mixing loop never stalls on PulseAudio/ALSA/WASAPI/CoreAudio handshakes."""
        while self._running_ptr()[unsafe_offset=0].load() != 0:
            var st = self._telem_ptr(_TELEM_RECONNECT_STATE)[unsafe_offset=0].load()
            if st == _RECONNECT_REQUESTED:
                if get_time() >= self.next_attempt_s:
                    if self._try_open_staged_backend():
                        self.backoff_ms = RECONNECT_BACKOFF_MIN_MS
                        self._telem_ptr(_TELEM_RECONNECT_STATE)[unsafe_offset=0].store(
                            _RECONNECT_READY
                        )
                    else:
                        self.backoff_ms = next_reconnect_backoff_ms(self.backoff_ms)
                        self.next_attempt_s = get_time() + Float64(self.backoff_ms) * 0.001
            _rt_sleep_ns(5_000_000)

    def _adopt_staged_backend(mut self) -> Bool:
        """Non-blocking handoff on the RT thread once recovery thread sets `_RECONNECT_READY`."""
        if self.telemetry_atomic == 0:
            return False
        if self._telem_ptr(_TELEM_RECONNECT_STATE)[unsafe_offset=0].load() != _RECONNECT_READY:
            return False
        if self.staged_backend == AUDIO_BACKEND_PULSE:
            swap(self.pulse, self.staged_pulse)
            self.backend = AUDIO_BACKEND_PULSE
        elif self.staged_backend == AUDIO_BACKEND_WASAPI:
            swap(self.wasapi_sink, self.staged_wasapi_sink)
            self.backend = AUDIO_BACKEND_WASAPI
        elif self.staged_backend == AUDIO_BACKEND_COREAUDIO:
            swap(self.coreaudio_sink, self.staged_coreaudio_sink)
            self.backend = AUDIO_BACKEND_COREAUDIO
        elif self.staged_backend == AUDIO_BACKEND_AAUDIO:
            swap(self.aaudio_sink, self.staged_aaudio_sink)
            self.backend = AUDIO_BACKEND_AAUDIO
        elif self.staged_backend == AUDIO_BACKEND_ALSA:
            self.alsa_fd = self.staged_alsa_fd
            self.staged_alsa_fd = -1
            self.alsa_period_frames = self.staged_alsa_period_frames
            self.alsa_pending_frames = 0
            self.alsa_pending_offset = 0
            self.backend = AUDIO_BACKEND_ALSA
        elif self.staged_backend == AUDIO_BACKEND_HEADLESS:
            self.backend = AUDIO_BACKEND_HEADLESS
        else:
            self.backend = AUDIO_BACKEND_NONE
        self.staged_backend = AUDIO_BACKEND_NONE
        self.reconnects_local += 1
        self._publish_backend()
        self._telem_ptr(_TELEM_RECONNECT_STATE)[unsafe_offset=0].store(_RECONNECT_IDLE)
        return self.backend != AUDIO_BACKEND_NONE

    def _quantum_to_i16(mut self, float_lr: List[Float32], qf: Int):
        for i in range(qf * 2):
            var s = max(Float32(-1.0), min(Float32(1.0), float_lr[i]))
            self.rt_pcm_i16[i] = Int16(Int(s * Float32(32767.0)))

    def _rt_thread_loop(mut self):
        var qf = self.quantum_frames
        var float_lr = List[Float32](length=MAX_QUANTUM_FRAMES * 2, fill=0.0)
        if len(self.rt_pcm_i16) != qf * 2:
            self.rt_pcm_i16.resize(qf * 2, 0)
        var quantum_ns = Int(Float64(qf) * 1.0e9 / Float64(self.sample_rate))
        while self._running_ptr()[unsafe_offset=0].load() != 0:
            if self._telem_ptr(_TELEM_FAULT_INJECT)[unsafe_offset=0].load() != 0:
                self._telem_ptr(_TELEM_FAULT_INJECT)[unsafe_offset=0].store(0)
                if self.backend != AUDIO_BACKEND_NONE:
                    self._drop_backend()

            if self.backend == AUDIO_BACKEND_NONE:
                if self._adopt_staged_backend():
                    continue
                if self._telem_ptr(_TELEM_RECONNECT_STATE)[unsafe_offset=0].load() == _RECONNECT_IDLE:
                    self._telem_ptr(_TELEM_RECONNECT_STATE)[unsafe_offset=0].store(_RECONNECT_REQUESTED)
                # Output lost: keep the mixer clock (voices, fades, streams) running in real time
                # without blocking on PulseAudio/ALSA reconnect syscalls.
                self.render_quantum(float_lr, qf)
                _rt_sleep_ns(quantum_ns)
                continue

            if self.backend == AUDIO_BACKEND_HEADLESS:
                self.render_quantum(float_lr, qf)
                _rt_sleep_ns(1_000_000)  # 1.0 ms deterministic headless RT cadence
                continue

            if self.backend == AUDIO_BACKEND_PULSE:
                self.pulse.pump()
                if not self.pulse.connected():
                    self._drop_backend()
                    continue
                if self.pulse.has_pending_write():
                    if not self.pulse.flush_pending():
                        self._drop_backend()
                        continue
                var frame_bytes = qf * 4
                if not self.pulse.has_pending_write() and self.pulse.requested_bytes >= frame_bytes:
                    self.render_quantum(float_lr, qf)
                    self._quantum_to_i16(float_lr, qf)
                    _ = self.pulse.write_samples(self.rt_pcm_i16)
                    if not self.pulse.connected():
                        self._drop_backend()
                else:
                    _ = self.pulse.wait_io(10)
                    if not self.pulse.connected():
                        self._drop_backend()
            elif self.backend == AUDIO_BACKEND_ALSA:
                if self.alsa_fd < 0:
                    self._drop_backend()
                    continue
                if self.alsa_pending_frames <= 0:
                    self.render_quantum(float_lr, qf)
                    self._quantum_to_i16(float_lr, qf)
                    self.alsa_pending_frames = qf
                    self.alsa_pending_offset = 0
                var written = alsa_write_interleaved(
                    self.alsa_fd,
                    Int(self.rt_pcm_i16.unsafe_ptr().unsafe_offset(self.alsa_pending_offset * 2)),
                    self.alsa_pending_frames,
                    self.alsa_xruns,
                )
                if written > 0:
                    self.alsa_pending_offset += written
                    self.alsa_pending_frames -= written
                elif written == 0:
                    var fd32 = UInt32(self.alsa_fd)
                    self.alsa_poll_buf[0] = UInt8(fd32 & 0xFF)
                    self.alsa_poll_buf[1] = UInt8((fd32 >> 8) & 0xFF)
                    self.alsa_poll_buf[2] = UInt8((fd32 >> 16) & 0xFF)
                    self.alsa_poll_buf[3] = UInt8((fd32 >> 24) & 0xFF)
                    self.alsa_poll_buf[4] = 0x04  # POLLOUT
                    self.alsa_poll_buf[5] = 0
                    self.alsa_poll_buf[6] = 0
                    self.alsa_poll_buf[7] = 0
                    comptime if CompilationTarget.is_linux():
                        _ = external_call["poll", Int32](self.alsa_poll_buf.unsafe_ptr(), UInt64(1), Int32(10))
                    else:
                        os_sleep_ms(2)
                else:
                    self._drop_backend()
            elif self.backend == AUDIO_BACKEND_WASAPI:
                if not self.wasapi_sink.connected():
                    self._drop_backend()
                    continue
                if self.wasapi_sink.wait_buffer_ready(20):
                    self.render_quantum(float_lr, qf)
                    var wrote = self.wasapi_sink.write_float_frames(float_lr, qf)
                    if wrote < 0:
                        self._drop_backend()
                elif self.wasapi_sink.device_invalidated:
                    self._drop_backend()
            elif self.backend == AUDIO_BACKEND_COREAUDIO:
                if not self.coreaudio_sink.connected():
                    self._drop_backend()
                    continue
                if self.coreaudio_sink.writable_frames() < qf:
                    _rt_sleep_ns(quantum_ns // 2)
                    continue
                self.render_quantum(float_lr, qf)
                var pushed = self.coreaudio_sink.push_quantum_gated(float_lr, qf)
                if pushed < 0:
                    self._drop_backend()
                elif pushed == 0:
                    _rt_sleep_ns(quantum_ns // 2)
            elif self.backend == AUDIO_BACKEND_AAUDIO:
                if not self.aaudio_sink.is_open():
                    self._drop_backend()
                    continue
                self.render_quantum(float_lr, qf)
                var wrote = self.aaudio_sink.write_pcm_f32(float_lr, qf)
                if wrote < 0:
                    self._drop_backend()
                elif wrote == 0:
                    _rt_sleep_ns(quantum_ns // 2)
            else:
                self._drop_backend()


def _rt_sleep_ns(ns: Int):
    var ms = (ns + 999_999) // 1_000_000
    os_sleep_ms(max(1, ms))


@always_inline
def _thread_entry_addr(entry: def(Int) thin abi("C") -> Int) -> Int:
    var slot = entry
    return Pointer(to=slot).unsafe_bitcast[Int]()[unsafe_offset=0]


def _alsa_open_node(path: String, rate: Int, preferred_period: Int, mut out_period: Int, mut out_buffer: Int) -> Int:
    """Opens one specific ALSA playback node (e.g. `/dev/snd/pcmC1D0p`), or `-1`."""
    comptime if CompilationTarget.is_linux():
        if not path.startswith("/dev/snd/pcm"):
            return -1
        var owned = path
        var fd = Int(external_call["openat", Int32](Int32(-100), owned.as_c_string_span(), Int32(1 | 2048 | 0x80000), Int32(0)))
        if fd < 0:
            return -1
        if _alsa_configure_fd(fd, rate, preferred_period, out_period, out_buffer):
            return fd
        close_fd(fd)
        return -1
    else:
        return -1


struct AudioDeviceInfo(Copyable, Movable):
    """One selectable output device. `id` is passed to `AudioServer.select_output_device`."""
    var id: String
    var name: String
    var description: String
    var backend: String

    def __init__(out self, id: String, name: String, description: String, backend: String):
        self.id = id
        self.name = name
        self.description = description
        self.backend = backend


def enumerate_output_devices() -> List[AudioDeviceInfo]:
    """Enumerates platform-native audio output devices (`CompilationTarget` dispatched:
    PulseAudio/PipeWire + ALSA on Linux, CoreAudio `AudioObjectGetPropertyData` on macOS, WASAPI on Windows)."""
    var out = List[AudioDeviceInfo]()
    comptime if CompilationTarget.is_macos():
        var devs = enumerate_coreaudio_output_devices()
        for i in range(len(devs)):
            out.append(AudioDeviceInfo(devs[i].id, devs[i].name, devs[i].description, "coreaudio"))
        return out^
    elif not CompilationTarget.is_linux():
        var devs = enumerate_wasapi_output_devices()
        for i in range(len(devs)):
            out.append(AudioDeviceInfo(devs[i].id, devs[i].name, devs[i].description, "wasapi"))
        return out^
    else:
        var probe = PulseClient()
        var sinks = probe.list_sinks()
        for i in range(len(sinks)):
            out.append(AudioDeviceInfo("pulse:" + sinks[i].name, sinks[i].name, sinks[i].description, "pulse"))
        probe.close()
        var names = list_directory("/dev/snd")
        for i in range(len(names)):
            var n = names[i]
            if n.startswith("pcmC") and n.endswith("p"):
                var node = "/dev/snd/" + n
                out.append(AudioDeviceInfo("alsa:" + node, n, "ALSA playback " + n, "alsa"))
        return out^


struct AudioServer(Resource, Movable):
    """Multithreaded real-time Flint v5 AudioServer backed by a heap-pinned
    `AudioRtEngine` (`rt_core_addr`). Moving `AudioServer` moves ONLY the 8-byte
    `rt_core_addr` pointer and caller-side handle/ID counters, never invalidating
    the RT pthread's `AudioRtEngine*` address or racing with RT mixer state."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.audio.AudioServer")
    var rt_core_addr: Int
    var sample_rate: Int
    var sr_f: Float32
    var quantum_frames: Int
    var rt_thread_handle: UInt64
    var rt_running: Bool
    var recovery_thread_handle: UInt64
    var recovery_thread_running: Bool

    # Main-thread-only handle & ID allocators (zero RT-thread contention!)
    var caller_next_slot: Int
    var caller_next_gen: UInt32
    var caller_slot_in_use: List[Bool]
    var caller_slot_gen: List[UInt32]
    var caller_slot_looping: List[Bool]
    var caller_slot_priority: List[Int]
    var caller_next_asset_id: Int
    var caller_next_bus_id: Int
    var caller_next_stem_id: Int
    var caller_stem_banks: List[SampleBank]
    var caller_stem_synthdefs: List[List[SynthDef]]
    # Registered clips remain resident for the lifetime of this server.
    var clip_memory: MemCharge
    var path_cache: Dict[String, Int]
    # Disk streaming (heap-pinned pool shared with the streamer pthread)
    var stream_pool_addr: Int
    var stream_thread_handle: UInt64
    var stream_thread_running: Bool
    var stream_assets: Dict[Int, StreamSourceInfo]
    var stream_archive_fds: Dict[String, Int]
    var stream_channel_assets: List[Int]
    var caller_next_atten_id: Int
    var caller_next_foley_mat_id: Int
    var live_pcm_rings: List[Int]

    def __init__(
        out self,
        sample_rate: Int = 48000,
        quantum_frames: Int = 256,
        ring_capacity: Int = 2048,
    ):
        var sr_clean = max(8000, sample_rate)
        var qf_clean = max(32, min(MAX_QUANTUM_FRAMES, quantum_frames))
        self.rt_core_addr = Int(
            _heap_box_alloc[AudioRtEngine](
                AudioRtEngine(sr_clean, qf_clean, ring_capacity)
            )
        )
        self.sample_rate = sr_clean
        self.sr_f = Float32(sr_clean)
        self.quantum_frames = qf_clean
        self.rt_thread_handle = 0
        self.rt_running = False
        self.recovery_thread_handle = 0
        self.recovery_thread_running = False

        self.caller_next_slot = 0
        self.caller_next_gen = 1
        self.caller_slot_in_use = List[Bool](length=MAX_LOGICAL_EMITTERS, fill=False)
        self.caller_slot_gen = List[UInt32](length=MAX_LOGICAL_EMITTERS, fill=0)
        self.caller_slot_looping = List[Bool](length=MAX_LOGICAL_EMITTERS, fill=False)
        self.caller_slot_priority = List[Int](length=MAX_LOGICAL_EMITTERS, fill=0)
        self.caller_next_asset_id = 0
        self.caller_next_bus_id = DEFAULT_BUS_COUNT
        self.caller_next_stem_id = 0
        self.caller_stem_banks = List[SampleBank]()
        self.caller_stem_synthdefs = List[List[SynthDef]]()
        self.clip_memory = MemCharge(MEM_AUDIO, 0, 0)
        self.path_cache = Dict[String, Int]()
        self.stream_pool_addr = Int(_heap_box_alloc[AudioStreamPool](AudioStreamPool()))
        self.stream_thread_handle = 0
        self.stream_thread_running = False
        self.stream_assets = Dict[Int, StreamSourceInfo]()
        self.stream_archive_fds = Dict[String, Int]()
        self.stream_channel_assets = List[Int](length=STREAM_MAX_CHANNELS, fill=-1)
        self.caller_next_atten_id = 0
        self.caller_next_foley_mat_id = FOLEY_MAT_COUNT
        self.live_pcm_rings = List[Int]()
        self._rt_core()[].stream_ctrl_addr = self._stream_pool()[].ctrl_addr
        self._rt_core()[]._publish_liveness()
        self._rt_core()[]._publish_telemetry()

    def __moveinit__(out self, deinit existing: Self):
        """Relocates ONLY the 8-byte `rt_core_addr` pointer and caller counters;
        the heap-pinned `AudioRtEngine` address observed by the RT pthread never moves."""
        self.rt_core_addr = existing.rt_core_addr
        self.sample_rate = existing.sample_rate
        self.sr_f = existing.sr_f
        self.quantum_frames = existing.quantum_frames
        self.rt_thread_handle = existing.rt_thread_handle
        self.rt_running = existing.rt_running
        self.recovery_thread_handle = existing.recovery_thread_handle
        self.recovery_thread_running = existing.recovery_thread_running
        self.caller_next_slot = existing.caller_next_slot
        self.caller_next_gen = existing.caller_next_gen
        self.caller_slot_in_use = existing.caller_slot_in_use^
        self.caller_slot_gen = existing.caller_slot_gen^
        self.caller_slot_looping = existing.caller_slot_looping^
        self.caller_slot_priority = existing.caller_slot_priority^
        self.caller_next_asset_id = existing.caller_next_asset_id
        self.caller_next_bus_id = existing.caller_next_bus_id
        self.caller_next_stem_id = existing.caller_next_stem_id
        self.caller_stem_banks = existing.caller_stem_banks^
        self.caller_stem_synthdefs = existing.caller_stem_synthdefs^
        self.clip_memory = existing.clip_memory^
        self.path_cache = existing.path_cache^
        self.stream_pool_addr = existing.stream_pool_addr
        self.stream_thread_handle = existing.stream_thread_handle
        self.stream_thread_running = existing.stream_thread_running
        self.stream_assets = existing.stream_assets^
        self.stream_archive_fds = existing.stream_archive_fds^
        self.stream_channel_assets = existing.stream_channel_assets^
        self.caller_next_atten_id = existing.caller_next_atten_id
        self.caller_next_foley_mat_id = existing.caller_next_foley_mat_id
        self.live_pcm_rings = existing.live_pcm_rings^

    @always_inline
    def _rt_core(self) -> Pointer[AudioRtEngine, MutAnyOrigin]:
        return Pointer[AudioRtEngine, MutAnyOrigin](
            unsafe_from_address=self.rt_core_addr
        )

    @always_inline
    def _stream_pool(self) -> Pointer[AudioStreamPool, MutAnyOrigin]:
        return Pointer[AudioStreamPool, MutAnyOrigin](
            unsafe_from_address=self.stream_pool_addr
        )

    def __deinit__(deinit self):
        if self.rt_core_addr != 0:
            # 1. Signal `running_atomic = 0` and `pthread_join` RT thread FIRST!
            self.stop_realtime_thread()
            # 2. Only AFTER the RT thread has joined, destroy ring/atomics & free `AudioRtEngine`.
            var p = self._rt_core()
            p[].destroy_engine_allocations()
            _heap_box_free[AudioRtEngine](p)
        if self.stream_pool_addr != 0:
            var sp = self._stream_pool()
            sp[].destroy()
            _heap_box_free[AudioStreamPool](sp)
        for fd in self.stream_archive_fds.values():
            close_fd(fd)
        for i in range(len(self.live_pcm_rings)):
            live_pcm_ring_free(self.live_pcm_rings[i])

    @always_inline
    def rt_engine_address(self) -> Int:
        return self.rt_core_addr

    def set_far_end_reference_rate(mut self, target_sr: Int):
        """Configures the target sample rate (e.g. 16000, 24000, 48000 Hz) of the anti-aliased
        far-end AEC reference tap (`#062`). Defaults to `AUDIO_FAR_REF_SAMPLE_RATE` (24000 Hz)."""
        if self.rt_core_addr == 0:
            return
        var addr = self._rt_core()[].far_ref_ring_addr
        if addr == 0:
            return
        var clamped = max(8000, min(96000, target_sr))
        Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + _LPCM_SR_OFF)[unsafe_offset=0].store(
            Int64(clamped)
        )

    def far_end_reference_rate(self) -> Int:
        """Returns the current target sample rate (Hz) of the far-end AEC reference tap (`#062`)."""
        if self.rt_core_addr == 0:
            return AUDIO_FAR_REF_SAMPLE_RATE
        var addr = self._rt_core()[].far_ref_ring_addr
        if addr == 0:
            return AUDIO_FAR_REF_SAMPLE_RATE
        return Int(
            Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=addr + _LPCM_SR_OFF)[unsafe_offset=0].load()
        )

    def far_end_reference_available(self) -> Int:
        """Returns number of mono far-end AEC reference samples queued from `render_quantum`."""
        if self.rt_core_addr == 0:
            return 0
        var addr = self._rt_core()[].far_ref_ring_addr
        if addr == 0:
            return 0
        return live_pcm_available(addr)

    def read_far_end_reference(self, mut dst: List[Int16], max_samples: Int = 480) -> Int:
        """Pops up to `max_samples` 24 kHz mono Int16 samples from the lock-free master mix tap
        for `VoipRuntimeResource.set_far_end_reference` (NLMS acoustic echo cancellation)."""
        dst.clear()
        if self.rt_core_addr == 0 or max_samples <= 0:
            return 0
        var addr = self._rt_core()[].far_ref_ring_addr
        if addr == 0:
            return 0
        var got = 0
        while got < max_samples:
            var popped = live_pcm_pop_sample(addr)
            if not popped[0]:
                break
            var s = max(Float32(-1.0), min(Float32(1.0), popped[1]))
            dst.append(Int16(Int(s * Float32(32767.0))))
            got += 1
        return got

    def drain_retired(mut self) -> Int:
        """Reclaims payloads retired by the RT thread on the caller/main thread."""
        if self.rt_core_addr == 0:
            return 0
        return self._rt_core()[].drain_retired_main_thread()

    def _enqueue_guaranteed(mut self, cmd: AudioCmd):
        """Enqueues a command (including heap-owned payloads) without loss."""
        if self.rt_core_addr == 0:
            return
        _ = self.drain_retired()
        while not self._rt_core()[].cmd_ring.push(cmd):
            if self.rt_running:
                comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
                    _ = external_call["sched_yield", Int32]()
                else:
                    os_sleep_ms(1)
            else:
                self._rt_core()[]._drain_commands()
                _ = self.drain_retired()

    def enable_voice_pcm_tap(self, handle: SoundHandle, voice_id: Int = -1) -> Bool:
        """Binds one of the 8 lock-free per-voice SPSC tap rings onto `(handle.slot, handle.generation)`
        for `VoiceMorphStream` lip-sync (`#051`)."""
        if self.rt_core_addr == 0 or not handle.is_valid():
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_VOICE_TAP
        cmd.slot = Int32(handle.slot)
        cmd.generation = handle.generation
        cmd.asset_id = Int32(voice_id if voice_id >= 0 else Int(handle.slot))
        cmd.flags = UInt32(0)
        return self._rt_core()[].cmd_ring.push(cmd)

    def bind_voice_tap(self, voice_id: Int, handle: SoundHandle) -> Bool:
        """Binds an explicit `VoiceMorphStream.voice_id` to `handle` in the 8-slot SPSC tap pool."""
        return self.enable_voice_pcm_tap(handle, voice_id)

    def release_voice_tap(self, handle: SoundHandle) -> Bool:
        """Releases any voice tap slot bound to `handle`."""
        if self.rt_core_addr == 0 or not handle.is_valid():
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_VOICE_TAP
        cmd.slot = Int32(handle.slot)
        cmd.generation = handle.generation
        cmd.asset_id = Int32(-1)
        cmd.flags = UInt32(1)
        return self._rt_core()[].cmd_ring.push(cmd)

    def active_voice_tap_count(self) -> Int:
        """Returns how many of the 8 lock-free voice tap slots are currently bound."""
        if self.rt_core_addr == 0:
            return 0
        ref rt = self._rt_core()[unsafe_offset=0]
        var cnt = 0
        for ti in range(MAX_VOICE_TAP_SLOTS):
            if rt.voice_tap_emitter_slots[ti] >= 0:
                cnt += 1
        return cnt

    def _drain_voice_tap_ring(self, addr: Int, mut dst: List[Float32], max_samples: Int) -> Int:
        dst.clear()
        if addr == 0 or max_samples <= 0:
            return 0
        var got = 0
        while got < max_samples:
            var popped = live_pcm_pop_sample(addr)
            if not popped[0]:
                break
            dst.append(popped[1])
            got += 1
        return got

    def tap_voice_pcm(self, mut dst: List[Float32], max_samples: Int = 1024) -> Int:
        """Drains up to `max_samples` mono Float32 samples from the first bound per-voice tap ring."""
        dst.clear()
        if self.rt_core_addr == 0 or max_samples <= 0:
            return 0
        ref rt = self._rt_core()[unsafe_offset=0]
        for ti in range(MAX_VOICE_TAP_SLOTS):
            if rt.voice_tap_emitter_slots[ti] >= 0 and rt.voice_tap_ring_addrs[ti] != 0:
                return self._drain_voice_tap_ring(rt.voice_tap_ring_addrs[ti], dst, max_samples)
        return self._drain_voice_tap_ring(rt.voice_tap_ring_addrs[0], dst, max_samples)

    def tap_voice_pcm(
        self, voice_id: Int, mut dst: List[Float32], max_samples: Int = 1024
    ) -> Int:
        """Drains up to `max_samples` mono Float32 samples from the 8-slot SPSC voice tap ring assigned
        to `voice_id` (matching `voice_tap_voice_ids[s]` or `voice_tap_emitter_slots[s]`)."""
        dst.clear()
        if self.rt_core_addr == 0 or max_samples <= 0 or voice_id < 0:
            return 0
        ref rt = self._rt_core()[unsafe_offset=0]
        for ti in range(MAX_VOICE_TAP_SLOTS):
            if rt.voice_tap_emitter_slots[ti] >= 0 and (
                rt.voice_tap_voice_ids[ti] == voice_id or rt.voice_tap_emitter_slots[ti] == voice_id
            ):
                return self._drain_voice_tap_ring(rt.voice_tap_ring_addrs[ti], dst, max_samples)
        return 0

    def tap_voice_pcm(
        self, handle: SoundHandle, mut dst: List[Float32], max_samples: Int = 1024
    ) -> Int:
        """Ensures a slot in the 8-slot SPSC pool tracks `(handle.slot, handle.generation)` and drains it."""
        dst.clear()
        if self.rt_core_addr == 0 or max_samples <= 0 or not handle.is_valid():
            return 0
        ref rt = self._rt_core()[unsafe_offset=0]
        for ti in range(MAX_VOICE_TAP_SLOTS):
            if (
                rt.voice_tap_emitter_slots[ti] == Int(handle.slot)
                and (rt.voice_tap_generations[ti] == UInt32(0) or rt.voice_tap_generations[ti] == handle.generation)
            ):
                return self._drain_voice_tap_ring(rt.voice_tap_ring_addrs[ti], dst, max_samples)
        _ = self.enable_voice_pcm_tap(handle)
        return 0

    # ---- Lock-Free Atomic Telemetry Getters ----

    @always_inline
    def quantums_rendered(self) -> UInt64:
        if self.rt_core_addr == 0:
            return 0
        return UInt64(
            self._rt_core()[]._telem_ptr(_TELEM_QUANTUMS)[
                unsafe_offset=0
            ].load()
        )

    @always_inline
    def voices_stolen_count(self) -> UInt64:
        if self.rt_core_addr == 0:
            return 0
        return UInt64(
            self._rt_core()[]._telem_ptr(_TELEM_STOLEN)[unsafe_offset=0].load()
        )

    @always_inline
    def active_logical_count(self) -> Int:
        if self.rt_core_addr == 0:
            return 0
        return Int(
            self._rt_core()[]._telem_ptr(_TELEM_LOGICAL)[
                unsafe_offset=0
            ].load()
        )

    @always_inline
    def active_physical_count(self) -> Int:
        if self.rt_core_addr == 0:
            return 0
        return Int(
            self._rt_core()[]._telem_ptr(_TELEM_PHYSICAL)[
                unsafe_offset=0
            ].load()
        )

    @always_inline
    def has_topology_cycle(self) -> Bool:
        if self.rt_core_addr == 0:
            return False
        ref core = self._rt_core()[]
        if core.telemetry_atomic == 0:
            return False
        return core._telem_ptr(_TELEM_TOPO_HAS_CYCLE)[unsafe_offset=0].load() != 0

    @always_inline
    def topology_cycle_count(self) -> Int:
        if self.rt_core_addr == 0:
            return 0
        ref core = self._rt_core()[]
        if core.telemetry_atomic == 0:
            return 0
        return Int(core._telem_ptr(_TELEM_TOPO_CYCLE_COUNT)[unsafe_offset=0].load())

    @always_inline
    def momentary_lufs(self) -> Float32:
        if self.rt_core_addr == 0:
            return -100.0
        var bits = UInt32(
            self._rt_core()[]._telem_ptr(_TELEM_MOMENTARY_LUFS)[
                unsafe_offset=0
            ].load()
            & 0xFFFFFFFF
        )
        return bitcast[DType.float32](bits)

    @always_inline
    def integrated_lufs(self) -> Float32:
        if self.rt_core_addr == 0:
            return -100.0
        var bits = UInt32(
            self._rt_core()[]._telem_ptr(_TELEM_INTEGRATED_LUFS)[
                unsafe_offset=0
            ].load()
            & 0xFFFFFFFF
        )
        return bitcast[DType.float32](bits)

    @always_inline
    def music_duck_env(self) -> Float32:
        if self.rt_core_addr == 0:
            return 1.0
        var bits = UInt32(
            self._rt_core()[]._telem_ptr(_TELEM_MUSIC_DUCK_ENV)[
                unsafe_offset=0
            ].load()
            & 0xFFFFFFFF
        )
        return bitcast[DType.float32](bits)

    @always_inline
    def _read_telem_f32(self, byte_off: Int, fallback: Float32 = 0.0) -> Float32:
        if self.rt_core_addr == 0:
            return fallback
        var bits = UInt32(
            self._rt_core()[]._telem_ptr(byte_off)[unsafe_offset=0].load()
            & 0xFFFFFFFF
        )
        return bitcast[DType.float32](bits)

    @always_inline
    def rt_sample_frame(self) -> Int64:
        """Atomic RT sample frame counter (`AudioClock`) incremented by every rendered quantum."""
        if self.rt_core_addr == 0:
            return Int64(0)
        return self._rt_core()[]._telem_ptr(_TELEM_RT_SAMPLE_FRAME)[unsafe_offset=0].load()

    @always_inline
    def audio_clock(self) -> AudioClockSnapshot:
        """Lock-free snapshot of the RT audio timeline `(rt_sample_frame, sample_rate, time_seconds)`."""
        return AudioClockSnapshot(self.rt_sample_frame(), self.sample_rate)

    @always_inline
    def mix_graph_version(self) -> UInt64:
        if self.rt_core_addr == 0:
            return 0
        return UInt64(self._rt_core()[]._telem_ptr(_TELEM_MIX_GRAPH_VERSION)[unsafe_offset=0].load())

    def reactive_telemetry(self) -> AudioReactiveTelemetry:
        """Reads a lock-free beat-sync, 8-band FFT spectrum, per-bus meter, drum envelope & LUFS snapshot."""
        var out = AudioReactiveTelemetry()
        if self.rt_core_addr == 0:
            return out^
        out.bpm_phase = self._read_telem_f32(_TELEM_BPM_PHASE, 0.0)
        out.cycle_phase = self._read_telem_f32(_TELEM_CYCLE_PHASE, 0.0)
        out.beat_pulse = self._read_telem_f32(_TELEM_BEAT_PULSE, 0.0)
        out.bar_index = Int(
            self._rt_core()[]._telem_ptr(_TELEM_BAR_INDEX)[unsafe_offset=0].load()
        )
        out.kick_env = self._read_telem_f32(_TELEM_KICK_ENV, 0.0)
        out.snare_env = self._read_telem_f32(_TELEM_SNARE_ENV, 0.0)
        out.hat_env = self._read_telem_f32(_TELEM_HAT_ENV, 0.0)
        out.sub_band = self._read_telem_f32(_TELEM_SUB_BAND, 0.0)
        out.mid_band = self._read_telem_f32(_TELEM_MID_BAND, 0.0)
        out.high_band = self._read_telem_f32(_TELEM_HIGH_BAND, 0.0)
        out.rms_level = self._read_telem_f32(_TELEM_RMS_LEVEL, 0.0)
        out.peak_level = self._read_telem_f32(_TELEM_PEAK_LEVEL, 0.0)
        out.momentary_lufs = self.momentary_lufs()
        out.integrated_lufs = self.integrated_lufs()
        out.active_rt60_sec = self._read_telem_f32(_TELEM_ACTIVE_RT60, 0.18)
        out.rt_sample_frame = self.rt_sample_frame()
        out.true_peak_dbtp = self._read_telem_f32(_TELEM_TRUE_PEAK_DBTP, -100.0)
        out.spectral_centroid_hz = self._read_telem_f32(_TELEM_SPECTRAL_CENTROID, 0.0)
        for bi in range(8):
            out.band_energies[bi] = self._read_telem_f32(_TELEM_BAND0 + bi * 8, 0.0)
        for b in range(DEFAULT_BUS_COUNT):
            out.bus_peaks[b] = self._read_telem_f32(_TELEM_BUS_PEAK0 + b * 8, 0.0)
            out.bus_rms_db[b] = self._read_telem_f32(_TELEM_BUS_RMS0 + b * 8, -100.0)
        return out^

    def set_room_probe(
        self,
        zone: Int,
        feedback: Float32,
        damp: Float32,
        wet_gain: Float32,
        rt60_sec: Float32 = 0.0,
    ) -> Bool:
        """Queues a smooth, zero-zipper Sabine RT60 room-probe update (`ACMD_SET_ROOM_PROBE`)
        to `StereoReverbFDN` aux zone `zone`."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_ROOM_PROBE
        cmd.slot = Int32(max(0, min(AUX_REVERB_ZONES - 1, zone)))
        cmd.p0 = feedback
        cmd.p1 = damp
        cmd.p2 = wet_gain
        cmd.p3 = rt60_sec
        return self._rt_core()[].cmd_ring.push(cmd)

    def apply_room_probe_result(
        self, probe: RoomProbeResult, zone: Int = 3, damp: Float32 = -1.0
    ) -> Bool:
        """Applies a `probe_room_sabine_rt60` `RoomProbeResult` smoothly to a reverb aux zone."""
        var target_damp = damp
        if not isfinite(target_damp) or target_damp < Float32(0.0):
            # Larger, more reflective enclosures have less HF damping (brighter tails)
            var enc = max(Float32(0.0), min(Float32(1.0), probe.enclosure_factor))
            target_damp = max(Float32(0.14), min(Float32(0.72), Float32(0.58) - enc * Float32(0.32)))
        return self.set_room_probe(
            zone,
            probe.fdn_feedback,
            target_damp,
            probe.wet_send,
            probe.sabine_rt60_sec,
        )

    def reverb_zone_params(self, zone: Int) -> Tuple[Float32, Float32, Float32]:
        """Lock-free atomic mirror snapshot of smoothed `(feedback, damp, wet_gain)` for aux zone `zone`."""
        if self.rt_core_addr == 0:
            return (Float32(0.0), Float32(0.0), Float32(0.0))
        var z = max(0, min(AUX_REVERB_ZONES - 1, zone))
        return (
            self._read_telem_f32(_TELEM_REVERB_FB0 + z * 8, 0.0),
            self._read_telem_f32(_TELEM_REVERB_DAMP0 + z * 8, 0.0),
            self._read_telem_f32(_TELEM_REVERB_WET0 + z * 8, 0.0),
        )

    def set_cycles_ctrl(self, stem_idx: Int, ctrl_slot: Int, value: Float32) -> Bool:
        """Updates a lock-free reactive control float (`ctrl_slot` in `0..15`) on a `CyclesStemNode`
        (`stem_idx < 0` broadcasts to all stems)."""
        if self.rt_core_addr == 0 or ctrl_slot < 0 or ctrl_slot >= 16:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_CYCLES_CTRL
        cmd.slot = Int32(stem_idx)
        cmd.flags = UInt32(ctrl_slot)
        cmd.p0 = value
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_cycles_stem_params(
        self,
        stem_idx: Int,
        gain: Float32 = -1.0,
        cps: Float32 = -1.0,
        cutoff_scale: Float32 = -1.0,
    ) -> Bool:
        """Updates live stem `gain`, tempo `cps`, and filter `cutoff_scale` without re-parsing
        (negative values leave a parameter unchanged; `stem_idx < 0` broadcasts to all stems)."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_CYCLES_STEM_PARAMS
        cmd.slot = Int32(stem_idx)
        cmd.p0 = gain
        cmd.p1 = cps
        cmd.p2 = cutoff_scale
        return self._rt_core()[].cmd_ring.push(cmd)

    def sync_cycles_stem_phase(
        self, stem_idx: Int, cycle_pos: Float64, cps: Float32 = -1.0
    ) -> Bool:
        """Phase-locks `CyclesStemNode` `stem_idx` (or all stems when `< 0`) to `cycle_pos` and `cps`."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SYNC_CYCLES_PHASE
        cmd.slot = Int32(stem_idx)
        cmd.p0 = Float32(cycle_pos)
        cmd.p1 = cps
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_cycles_track_mute_mask(self, stem_idx: Int, mask: UInt64) -> Bool:
        """Sets per-track audibility bitmask on `CyclesStemNode` `stem_idx` (or all stems when `< 0`)
        lock-free and instantaneously without re-parsing or crossfading (`#063`)."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_CYCLES_TRACK_MASK
        cmd.slot = Int32(stem_idx)
        cmd.p0 = bitcast[DType.float32](UInt32(mask & UInt64(0xFFFFFFFF)))
        cmd.p1 = bitcast[DType.float32](UInt32((mask >> UInt64(32)) & UInt64(0xFFFFFFFF)))
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_cycles_step_mute_mask(
        self,
        stem_idx: Int,
        track_idx: Int,
        mask: UInt64,
        num_steps: Int = 8,
    ) -> Bool:
        """Sets non-destructive per-track step-mute bitmask on `CyclesStemNode` `stem_idx`
        (or all stems when `< 0`) lock-free without rewriting or re-parsing Tidal syntax (`#063`)."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_CYCLES_STEP_MUTE
        cmd.slot = Int32(stem_idx)
        cmd.asset_id = Int32(track_idx)
        cmd.flags = UInt32(max(4, min(32, num_steps)))
        cmd.p0 = bitcast[DType.float32](UInt32(mask & UInt64(0xFFFFFFFF)))
        cmd.p1 = bitcast[DType.float32](UInt32((mask >> UInt64(32)) & UInt64(0xFFFFFFFF)))
        return self._rt_core()[].cmd_ring.push(cmd)

    def apply_mix_preset(
        mut self,
        preset: AudioMixPreset,
        stem_idx: Int = -1,
        crossfade_cycles: Float32 = 0.25,
        apply_cycles_code: Bool = True,
    ) -> Bool:
        """Applies an `AudioMixPreset` (`.flmix`) lock-free to 6-bus mixer gains/mutes/solos,
        FOA/biome weather, acoustic portal/RT60/convolver, and Cycles pattern/track-mute/step-mute
        state so standalone non-Studio game callers get full `.flmix` preset switching (`#063`)."""
        if self.rt_core_addr == 0:
            return False
        var any_solo = False
        for b in range(DEFAULT_BUS_COUNT):
            if b < len(preset.bus_solo) and preset.bus_solo[b]:
                any_solo = True
                break
        for b in range(DEFAULT_BUS_COUNT):
            var g = preset.bus_gains[b] if b < len(preset.bus_gains) else Float32(1.0)
            var m = preset.bus_muted[b] if b < len(preset.bus_muted) else False
            var s = preset.bus_solo[b] if b < len(preset.bus_solo) else False
            var eff_mute = m or (any_solo and b != BUS_MASTER and not s)
            _ = self.set_bus_gain(b, g)
            _ = self.set_bus_mute(b, eff_mute)
        _ = self.set_foa_binaural(preset.foa_binaural)
        _ = self.set_portal_openness(preset.portal_openness)
        var rt = max(Float32(0.08), min(Float32(6.5), preset.room_rt60_sec))
        var fdn_fb = max(Float32(0.22), min(Float32(0.93), exp(Float32(-6.907755) * Float32(0.0432) / rt)))
        var fdn_damp = max(Float32(0.14), min(Float32(0.75), Float32(0.60) - rt * Float32(0.09)))
        _ = self.set_room_probe(3, fdn_fb, fdn_damp, preset.wet_mix, rt)
        _ = self.set_convolver_enabled(preset.wet_mix > Float32(0.01), preset.wet_mix, 3)
        var weather = BiomeWeatherState()
        weather.wind_speed_mps = preset.wind * Float32(25.0)
        weather.rain_intensity = preset.rain
        weather.foliage_density = preset.biome_blend
        weather.wetness = min(Float32(1.0), preset.rain * Float32(0.85))
        var amb_g = preset.bus_gains[BUS_AMBIENCE] if BUS_AMBIENCE < len(preset.bus_gains) else Float32(1.0)
        _ = self.set_biome_weather(weather, enabled=True, gain=amb_g)
        _ = self.set_cycles_swing(preset.swing)
        # Compute Cycles per-track audibility bitmask from `track_muted` / `track_solo` (`#063`)
        var n_tr = min(64, max(len(preset.track_muted), len(preset.track_solo)))
        var any_track_solo = False
        for ti in range(n_tr):
            if ti < len(preset.track_solo) and preset.track_solo[ti]:
                any_track_solo = True
                break
        var track_mask = UInt64(0) if any_track_solo else ~UInt64(0)
        for ti in range(n_tr):
            var muted = preset.track_muted[ti] if ti < len(preset.track_muted) else False
            var solo = preset.track_solo[ti] if ti < len(preset.track_solo) else False
            if any_track_solo:
                if (not muted) and solo:
                    track_mask |= UInt64(1) << UInt64(ti)
            else:
                if muted:
                    track_mask &= ~(UInt64(1) << UInt64(ti))
        _ = self.set_cycles_track_mute_mask(stem_idx, track_mask)
        var n_masks = min(32, len(preset.track_step_mute_mask))
        for ti in range(n_masks):
            _ = self.set_cycles_step_mute_mask(
                stem_idx, ti, preset.track_step_mute_mask[ti], preset.step_grid_steps
            )
        if stem_idx >= 0:
            if apply_cycles_code and preset.cycles_code.byte_length() > 0:
                self.transition_cycles_stem(stem_idx, preset.cycles_code, crossfade_cycles)
            var mus_g = preset.bus_gains[BUS_MUSIC] if BUS_MUSIC < len(preset.bus_gains) else Float32(1.0)
            _ = self.set_cycles_stem_params(
                stem_idx, mus_g, preset.bpm / Float32(240.0), preset.cutoff_scale
            )
        return True

    # ---- Lock-Free SIMD8 Modal Foley Bus (`ACMD_FOLEY_*`) ----

    def trigger_foley_impact(
        self,
        material_id: Int,
        impulse: Float32,
        rel_speed: Float32 = 2.0,
        mass_kg: Float32 = 1.0,
        world_pos: Vec3 = Vec3(),
        spatial: Bool = False,
        pan: Float32 = 0.0,
        other_material_id: Int = -1,
        pair_key: UInt64 = 0,
        occlusion_gain: Float32 = 1.0,
        occlusion_cutoff_hz: Float32 = CLEAR_CUTOFF_HZ,
    ) -> Bool:
        """Queues a zero-WAV SIMD8 modal foley impact into `AudioRtEngine` (`BUS_SFX`)."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_FOLEY_IMPACT
        cmd.slot = Int32(material_id)
        cmd.asset_id = Int32(other_material_id)
        cmd.flags = UInt32(1) if spatial else UInt32(0)
        cmd.generation = UInt32(pair_key & UInt64(0xFFFFFFFF))
        cmd.p0 = impulse
        cmd.p1 = rel_speed
        cmd.p2 = mass_kg
        cmd.p3 = pan
        cmd.p4 = world_pos.x
        cmd.p5 = world_pos.y
        cmd.p6 = world_pos.z
        cmd.p7 = occlusion_gain
        cmd.p8 = occlusion_cutoff_hz
        return self._rt_core()[].cmd_ring.push(cmd)

    def update_foley_continuous(
        self,
        contact_key: UInt64,
        material_id: Int,
        normal_impulse: Float32,
        speed: Float32,
        is_roll: Bool = False,
        mass_kg: Float32 = 1.0,
        world_pos: Vec3 = Vec3(),
        spatial: Bool = False,
        pan: Float32 = 0.0,
        occlusion_gain: Float32 = 1.0,
        occlusion_cutoff_hz: Float32 = CLEAR_CUTOFF_HZ,
    ) -> Bool:
        """Queues a continuous tangential scrape or angular roll foley update into `AudioRtEngine`."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_FOLEY_CONTINUOUS
        cmd.slot = Int32(material_id)
        cmd.flags = (UInt32(1) if spatial else UInt32(0)) | (UInt32(2) if is_roll else UInt32(0))
        cmd.generation = UInt32(contact_key & UInt64(0xFFFFFFFF))
        cmd.p0 = normal_impulse
        cmd.p1 = speed
        cmd.p2 = mass_kg
        cmd.p3 = pan
        cmd.p4 = world_pos.x
        cmd.p5 = world_pos.y
        cmd.p6 = world_pos.z
        cmd.p7 = occlusion_gain
        cmd.p8 = occlusion_cutoff_hz
        return self._rt_core()[].cmd_ring.push(cmd)

    def trigger_foley_splash(
        self,
        impulse: Float32,
        entry_speed: Float32 = 3.0,
        mass_kg: Float32 = 1.0,
        world_pos: Vec3 = Vec3(),
        spatial: Bool = False,
        pan: Float32 = 0.0,
        pair_key: UInt64 = 0,
        occlusion_gain: Float32 = 1.0,
        occlusion_cutoff_hz: Float32 = CLEAR_CUTOFF_HZ,
    ) -> Bool:
        """Queues a Minnaert-bubble + spray water splash into `AudioRtEngine`."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_FOLEY_SPLASH
        cmd.flags = UInt32(1) if spatial else UInt32(0)
        cmd.generation = UInt32(pair_key & UInt64(0xFFFFFFFF))
        cmd.p0 = impulse
        cmd.p1 = entry_speed
        cmd.p2 = mass_kg
        cmd.p3 = pan
        cmd.p4 = world_pos.x
        cmd.p5 = world_pos.y
        cmd.p6 = world_pos.z
        cmd.p7 = occlusion_gain
        cmd.p8 = occlusion_cutoff_hz
        return self._rt_core()[].cmd_ring.push(cmd)

    def foley_active_voices(self) -> Int:
        if self.rt_core_addr == 0:
            return 0
        ref fb = self._rt_core()[].foley_bank
        return fb.active_impact_count() + fb.active_continuous_count()

    def foley_trigger_count(self) -> Int:
        if self.rt_core_addr == 0:
            return 0
        return self._rt_core()[].foley_bank.trigger_count

    # ---- Race-Free Asset Registration (`CMD_INSTALL_CLIP`) ----

    def register_pcm16_asset(
        mut self,
        pcm: List[Int16],
        channels: Int = 1,
        sample_rate: Int = 48000,
    ) -> Int:
        var aid = self.caller_next_asset_id
        self.caller_next_asset_id += 1

        var slot = AudioAssetSlot()
        slot.valid = len(pcm) >= max(1, channels) and channels >= 1
        slot.kind = ASSET_KIND_PCM16
        slot.channels = max(1, channels)
        slot.sample_rate = max(1, sample_rate)
        slot.total_frames = len(pcm) // max(1, channels)
        slot.pcm = pcm.copy()
        if len(slot.pcm) > 0:
            self.clip_memory.add(len(slot.pcm) * 2, 1)

        var boxed = _heap_box_alloc[AudioAssetSlot](slot^)
        var cmd = AudioCmd()
        cmd.kind = CMD_INSTALL_CLIP
        cmd.asset_id = Int32(aid)
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return aid

    def register_wav_asset(mut self, wav: WavClip, path: String = "") -> Int:
        if path.byte_length() > 0:
            var cached = self.path_cache.get(path)
            if cached:
                return cached.value()
        if not wav.valid:
            var aid = self.caller_next_asset_id
            self.caller_next_asset_id += 1
            var boxed = _heap_box_alloc[AudioAssetSlot](AudioAssetSlot())
            var cmd = AudioCmd()
            cmd.kind = CMD_INSTALL_CLIP
            cmd.asset_id = Int32(aid)
            _pack_ptr_into_cmd(cmd, Int(boxed))
            self._enqueue_guaranteed(cmd)
            return aid
        var aid = self.register_pcm16_asset(
            wav.samples, wav.channels, wav.sample_rate
        )
        if path.byte_length() > 0:
            self.path_cache[path] = aid
        return aid

    def register_qoa_asset(mut self, var qoa_bytes: List[UInt8], path: String = "") -> Int:
        if path.byte_length() > 0:
            var cached = self.path_cache.get(path)
            if cached:
                return cached.value()
        var aid = self.caller_next_asset_id
        self.caller_next_asset_id += 1

        var slot = AudioAssetSlot()
        var qa = QoaAsset.from_bytes(qoa_bytes^)
        var is_ok = qa.valid
        if qa.valid:
            slot.valid = True
            slot.kind = ASSET_KIND_QOA
            slot.channels = qa.channels
            slot.sample_rate = qa.sample_rate
            slot.total_frames = qa.samples_per_channel
            self.clip_memory.add(len(qa.bytes), 1)
            slot.qoa = qa^

        var boxed = _heap_box_alloc[AudioAssetSlot](slot^)
        var cmd = AudioCmd()
        cmd.kind = CMD_INSTALL_CLIP
        cmd.asset_id = Int32(aid)
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        if is_ok and path.byte_length() > 0:
            self.path_cache[path] = aid
        return aid

    def load_audio_bytes_cached(mut self, var raw: List[UInt8], path: String = "") -> Int:
        """Decodes and caches raw `.wav`, `.qoa` or Ogg Vorbis (`.ogg`/`.oga`) audio bytes,
        returning `-1` on failure. Vorbis is decoded once into 16-bit PCM."""
        if len(raw) == 0:
            return -1
        if path.byte_length() > 0:
            var cached = self.path_cache.get(path)
            if cached:
                return cached.value()
        if is_ogg_vorbis(raw):
            var clip = decode_ogg_vorbis(raw)
            if not clip.valid or clip.samples_per_channel <= 0:
                return -1
            var vid = self.register_pcm16_asset(clip.samples, clip.channels, clip.sample_rate)
            if path.byte_length() > 0:
                self.path_cache[path] = vid
            return vid
        var is_qoa = (
            path.endswith(".qoa")
            or path.endswith(".QOA")
            or (len(raw) >= 4 and raw[0] == 113 and raw[1] == 111 and raw[2] == 97 and raw[3] == 102)
        )
        if is_qoa:
            var probe = QoaAsset.from_bytes(raw.copy())
            if not probe.valid:
                return -1
            return self.register_qoa_asset(raw^, path)
        var wav = decode_wav(raw)
        if not wav.valid:
            return -1
        return self.register_wav_asset(wav, path)

    def register_stream_asset(mut self, path: String) -> Int:
        """Registers a 16-bit PCM `.wav` or `.qoa` file for bounded-memory disk streaming:
        only the header is parsed now; samples are read in chunks while the sound plays.
        Returns `-1` if the file is missing or not streamable."""
        if path.byte_length() == 0:
            return -1
        var key = "stream:" + path
        var cached = self.path_cache.get(key)
        if cached:
            return cached.value()
        return self.register_stream_source(probe_stream_source(path))

    def register_stream_source(mut self, var info: StreamSourceInfo) -> Int:
        """Keep one descriptor per mounted pack generation so replacement or unmount cannot retarget playing clips."""
        var key = "stream:" + info.path
        if info.archive_fd >= 0:
            key = "pack-stream:" + info.archive_key + ":" + String(info.data_offset)
        var cached = self.path_cache.get(key)
        if cached:
            return cached.value()
        if not info.valid or info.total_frames <= 0:
            return -1
        if info.archive_fd >= 0:
            var retained = self.stream_archive_fds.get(info.archive_key)
            if retained:
                info.archive_fd = retained.value()
            else:
                var fd = -1
                comptime if CompilationTarget.is_linux():
                    fd = Int(external_call["fcntl", Int32](Int32(info.archive_fd), Int32(1030), Int32(0)))
                elif CompilationTarget.is_macos():
                    fd = Int(external_call["fcntl", Int32](Int32(info.archive_fd), Int32(67), Int32(0)))
                if fd < 0:
                    return -1
                info.archive_fd = fd
                self.stream_archive_fds[info.archive_key] = fd
        var aid = self.caller_next_asset_id
        self.caller_next_asset_id += 1
        var slot = AudioAssetSlot()
        slot.valid = True
        slot.kind = ASSET_KIND_STREAM
        slot.channels = min(2, info.channels)
        slot.sample_rate = info.sample_rate
        slot.total_frames = info.total_frames
        var boxed = _heap_box_alloc[AudioAssetSlot](slot^)
        var cmd = AudioCmd()
        cmd.kind = CMD_INSTALL_CLIP
        cmd.asset_id = Int32(aid)
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        self.stream_assets[aid] = info^
        self.path_cache[key] = aid
        return aid

    def is_stream_asset(self, asset_id: Int) -> Bool:
        return asset_id in self.stream_assets

    def load_audio_cached(mut self, path: String, stream: Bool = False) -> Int:
        """Loads and caches a `.wav`, `.qoa` or `.ogg` audio asset by file path, returning `-1` on failure.
        `stream=True` streams it from disk instead of decoding it into memory (long music / VO)."""
        if path.byte_length() == 0:
            return -1
        if stream:
            var sid = self.register_stream_asset(path)
            if sid >= 0 or not (path.endswith(".ogg") or path.endswith(".oga")):
                return sid
            # Fallback to in-memory decode only if the Vorbis stream header could not be probed.
        var cached = self.path_cache.get(path)
        if cached:
            return cached.value()
        var raw = read_bytes(path)
        if len(raw) == 0:
            return -1
        return self.load_audio_bytes_cached(raw^, path)

    # ---- Race-Free Bus & Stem Configuration (`CMD_ADD_BUS`, `CMD_CONFIG_BUS`) ----

    def add_bus(mut self, name: String, parent_bus: Int = BUS_MASTER) -> Int:
        var id = self.caller_next_bus_id
        self.caller_next_bus_id += 1
        var parent = (
            parent_bus if (parent_bus >= 0 and parent_bus < id) else BUS_MASTER
        )
        var boxed = _heap_box_alloc[AudioBus](
            AudioBus(id, name, parent, self.sr_f)
        )
        var cmd = AudioCmd()
        cmd.kind = CMD_ADD_BUS
        cmd.bus_id = Int32(id)
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return id

    def set_bus_gain(self, bus_id: Int, gain: Float32) -> Bool:
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = CMD_CONFIG_BUS
        cmd.flags = _BUS_CFG_GAIN_MUTE
        cmd.bus_id = Int32(bus_id)
        cmd.p0 = max(Float32(0.0), gain)
        cmd.p1 = -1.0
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_bus_mute(self, bus_id: Int, muted: Bool) -> Bool:
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = CMD_CONFIG_BUS
        cmd.flags = _BUS_CFG_GAIN_MUTE
        cmd.bus_id = Int32(bus_id)
        cmd.p0 = -1.0
        cmd.p1 = Float32(1.0) if muted else Float32(0.0)
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_bus_eq_db(
        self, bus_id: Int, low_db: Float32, mid_db: Float32, high_db: Float32
    ) -> Bool:
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = CMD_CONFIG_BUS
        cmd.flags = _BUS_CFG_EQ_DB
        cmd.bus_id = Int32(bus_id)
        cmd.p0 = low_db
        cmd.p1 = mid_db
        cmd.p2 = high_db
        return self._rt_core()[].cmd_ring.push(cmd)

    def configure_bus_compressor(
        self,
        bus_id: Int,
        enabled: Bool,
        threshold_db: Float32 = -14.0,
        ratio: Float32 = 3.0,
        makeup_gain: Float32 = 1.0,
    ) -> Bool:
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = CMD_CONFIG_BUS
        cmd.flags = _BUS_CFG_COMPRESSOR
        cmd.bus_id = Int32(bus_id)
        cmd.p0 = Float32(1.0) if enabled else Float32(0.0)
        cmd.p1 = threshold_db
        cmd.p2 = ratio
        cmd.p3 = makeup_gain
        return self._rt_core()[].cmd_ring.push(cmd)

    def configure_bus_sidechain(
        self,
        bus_id: Int,
        source_bus: Int,
        threshold_db: Float32 = -32.0,
        amount_db: Float32 = -9.0,
    ) -> Bool:
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = CMD_CONFIG_BUS
        cmd.flags = _BUS_CFG_SIDECHAIN
        cmd.bus_id = Int32(bus_id)
        cmd.slot = Int32(source_bus)
        cmd.p0 = threshold_db
        cmd.p1 = amount_db
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_bus_aux_send(
        self, bus_id: Int, zone: Int, send_gain: Float32
    ) -> Bool:
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = CMD_CONFIG_BUS
        cmd.flags = _BUS_CFG_AUX_SEND
        cmd.bus_id = Int32(bus_id)
        cmd.slot = Int32(zone)
        cmd.p0 = send_gain
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_dc_blocker(self, enabled: Bool) -> Bool:
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = CMD_CONFIG_MASTER
        cmd.flags = _MASTER_CFG_DC_BLOCKER
        cmd.p0 = Float32(1.0) if enabled else Float32(0.0)
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_aux_gain(self, zone: Int, gain: Float32) -> Bool:
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = CMD_CONFIG_MASTER
        cmd.flags = _MASTER_CFG_AUX_GAIN
        cmd.slot = Int32(zone)
        cmd.p0 = gain
        return self._rt_core()[].cmd_ring.push(cmd)

    def add_cycles_stem(
        mut self, code: String, bus_id: Int = BUS_MUSIC
    ) -> Int:
        var sid = self.caller_next_stem_id
        self.caller_next_stem_id += 1
        var node = CyclesStemNode(self.sample_rate, bus_id)
        _ = node.load_pattern(code)
        while len(self.caller_stem_banks) <= sid:
            self.caller_stem_banks.append(SampleBank(node.engine_a.bank.root))
        self.caller_stem_banks[sid] = node.engine_a.bank.clone()
        while len(self.caller_stem_synthdefs) <= sid:
            self.caller_stem_synthdefs.append(List[SynthDef]())
        var defs_copy = List[SynthDef](capacity=len(node.engine_a.synthdefs))
        for di in range(len(node.engine_a.synthdefs)):
            defs_copy.append(node.engine_a.synthdefs[di].copy())
        self.caller_stem_synthdefs[sid] = defs_copy^
        var boxed = _heap_box_alloc[CyclesStemNode](node^)
        var cmd = AudioCmd()
        cmd.kind = CMD_ADD_STEM
        cmd.slot = Int32(sid)
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return sid

    def add_pcm_stream(mut self, ring: PcmStreamRing, bus_id: Int = BUS_MUSIC, gain: Float32 = 1.0):
        """Mixes a producer-fed `PcmStreamRing` (e.g. `flint.ml.magenta_rt` music) into `bus_id`;
        calling it again for the same ring changes its bus and gain."""
        var cmd = AudioCmd()
        cmd.kind = CMD_ADD_PCM_STREAM
        cmd.slot = Int32(ring.capacity)
        cmd.bus_id = Int32(bus_id)
        cmd.p2 = gain
        _pack_ptr_into_cmd(cmd, ring.base)
        self._enqueue_guaranteed(cmd)

    def _prepare_stem_bank_main_thread(
        mut self, stem_idx: Int, extra: SampleBank, mut out_bank: SampleBank
    ) -> Bool:
        """Merges `extra` into the main-thread accumulated `SampleBank` for `stem_idx` and clones
        a complete staging snapshot into `out_bank` for zero-alloc O(1) RT swap (`#055`/`#061`)."""
        if stem_idx < 0:
            var has = len(extra.clips) > 0 or len(extra.folders) > 0
            if has:
                out_bank = extra.clone()
            return has
        while len(self.caller_stem_banks) <= stem_idx:
            self.caller_stem_banks.append(SampleBank(extra.root))
        self.caller_stem_banks[stem_idx].merge_from(extra)
        var has_any = (
            len(self.caller_stem_banks[stem_idx].clips) > 0
            or len(self.caller_stem_banks[stem_idx].folders) > 0
        )
        if not has_any:
            return False
        out_bank = self.caller_stem_banks[stem_idx].clone()
        return True

    def _prepare_stem_synthdefs_main_thread(
        mut self, stem_idx: Int, prog_defs: List[SynthDef], mut out_defs: List[SynthDef]
    ) -> Bool:
        """Merges `prog_defs` into the main-thread `SynthDef` table for `stem_idx` and clones a
        complete snapshot into `out_defs` for zero-alloc O(1) RT swap (`#055`/`#061`)."""
        if len(prog_defs) == 0:
            return False
        if stem_idx < 0:
            out_defs = List[SynthDef](capacity=len(prog_defs))
            for i in range(len(prog_defs)):
                if prog_defs[i].validate():
                    out_defs.append(prog_defs[i].copy())
            return len(out_defs) > 0
        while len(self.caller_stem_synthdefs) <= stem_idx:
            self.caller_stem_synthdefs.append(List[SynthDef]())
        ref dst_defs = self.caller_stem_synthdefs[stem_idx]
        for i in range(len(prog_defs)):
            if not prog_defs[i].validate():
                continue
            var replaced = False
            for j in range(len(dst_defs)):
                if dst_defs[j].name == prog_defs[i].name:
                    dst_defs[j] = prog_defs[i].copy()
                    replaced = True
                    break
            if not replaced:
                dst_defs.append(prog_defs[i].copy())
        out_defs = List[SynthDef](capacity=len(dst_defs))
        for j in range(len(dst_defs)):
            out_defs.append(dst_defs[j].copy())
        return True

    def swap_cycles_stem_bank(
        mut self,
        stem_idx: Int,
        bank: SampleBank,
    ) -> Bool:
        """Prepares & merges `bank` on the main thread and queues a zero-alloc O(1) RT bank swap
        on `CyclesStemNode` `stem_idx`; the previous RT staging bank is retired to the main thread
        via `_retire_ptr` (`#055`/`#061`)."""
        if stem_idx < 0 or (len(bank.clips) == 0 and len(bank.folders) == 0):
            return False
        var staged_bank = SampleBank(bank.root)
        if not self._prepare_stem_bank_main_thread(stem_idx, bank, staged_bank):
            return False
        var boxed = _heap_box_alloc[SampleBank](staged_bank^)
        var cmd = AudioCmd()
        cmd.kind = CMD_SWAP_STEM_BANK
        cmd.slot = Int32(stem_idx)
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return True

    def transition_cycles_stem_with_bank(
        mut self,
        stem_idx: Int,
        code: String,
        extra_bank: SampleBank,
        crossfade_cycles: Float32 = 1.0,
    ) -> Bool:
        """Main-thread transition preparation: parses `code`, preloads full-period & referenced-folder
        clips, merges `extra_bank` and `prog.synthdefs` strictly on the main thread, and dispatches
        a zero-RT-alloc O(1) swap payload (`CMD_TRANSITION_STEM`, `#055`/`#061`)."""
        var prog = run_program(code)
        if len(prog.errors) > 0:
            return False
        var preloaded = (
            SampleBank(extra_bank.root)
            if extra_bank.root.byte_length() > 0
            else SampleBank()
        )
        _preload_program_samples(prog, preloaded)
        preloaded.merge_from(extra_bank)
        var staged_bank = SampleBank(preloaded.root)
        var has_bank = self._prepare_stem_bank_main_thread(stem_idx, preloaded, staged_bank)
        var staged_defs = List[SynthDef]()
        var has_defs = self._prepare_stem_synthdefs_main_thread(stem_idx, prog.synthdefs, staged_defs)
        var boxed = _heap_box_alloc[_StemTransitionPayload](
            _StemTransitionPayload(
                prog^, staged_bank^, has_bank, staged_defs^, has_defs, crossfade_cycles
            )
        )
        var cmd = AudioCmd()
        cmd.kind = CMD_TRANSITION_STEM
        cmd.slot = Int32(stem_idx)
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return True

    def transition_cycles_stem(
        mut self,
        stem_idx: Int,
        code: String,
        crossfade_cycles: Float32 = 1.0,
    ):
        var empty_bank = SampleBank("")
        _ = self.transition_cycles_stem_with_bank(stem_idx, code, empty_bank, crossfade_cycles)

    # ---- Command Submission API (Main-Thread-Only Handle Allocator + Lock-Free MPSC) ----

    def allocate_handle(mut self, looping: Bool = False, priority: Int = 1) -> SoundHandle:
        """Reserves a generational emitter handle using a liveness- and priority-aware freelist:
        1) First reclaims unused or finished/stopped emitter slots;
        2) If all 512 slots are live, evicts the lowest-priority non-looping one-shot so looping
           music/ambience is never silently killed by modulo-512 wraparound;
        3) Only if all 512 slots are active looping sounds, steals the lowest-priority slot."""
        var chosen = -1
        var has_rt = self.rt_core_addr != 0
        # Pass 1: find an unused slot or a slot whose RT emitter has finished/stopped
        for step in range(MAX_LOGICAL_EMITTERS):
            var s = (self.caller_next_slot + step) % MAX_LOGICAL_EMITTERS
            if not self.caller_slot_in_use[s]:
                chosen = s
                break
            if has_rt:
                var packed = self._rt_core()[]._liveness_ptr(s)[unsafe_offset=0].load()
                var act = (packed >> Int64(32)) != 0
                var rt_gen = UInt32(packed & Int64(0xFFFFFFFF))
                if not act and rt_gen == self.caller_slot_gen[s]:
                    self.caller_slot_in_use[s] = False
                    chosen = s
                    break

        # Pass 2: all 512 slots busy -> evict lowest-priority non-looping one-shot
        if chosen < 0:
            var best_pri = 1000000
            for step in range(MAX_LOGICAL_EMITTERS):
                var s = (self.caller_next_slot + step) % MAX_LOGICAL_EMITTERS
                if not self.caller_slot_looping[s]:
                    var p = self.caller_slot_priority[s]
                    if p < best_pri:
                        best_pri = p
                        chosen = s

        # Pass 3: all 512 slots are active looping -> steal lowest-priority slot
        if chosen < 0:
            var best_pri = 1000000
            for step in range(MAX_LOGICAL_EMITTERS):
                var s = (self.caller_next_slot + step) % MAX_LOGICAL_EMITTERS
                var p = self.caller_slot_priority[s]
                if p < best_pri:
                    best_pri = p
                    chosen = s
            if chosen < 0:
                chosen = self.caller_next_slot

        var gen = self.caller_next_gen
        var next_g = gen + 1
        if next_g == 0:
            next_g = 1
        self.caller_next_gen = next_g
        self.caller_slot_in_use[chosen] = True
        self.caller_slot_gen[chosen] = gen
        self.caller_slot_looping[chosen] = looping
        self.caller_slot_priority[chosen] = priority
        self.caller_next_slot = (chosen + 1) % MAX_LOGICAL_EMITTERS
        return SoundHandle(Int32(chosen), gen)

    def _attach_stream(mut self, mut cmd: AudioCmd, asset_id: Int, h: SoundHandle, looping: Bool) -> Int:
        """Claims + prefills a stream channel for a streamed asset (main thread). Returns the
        channel or -1; the RT thread drops a streamed PLAY that carries no channel."""
        var info_opt = self.stream_assets.get(asset_id)
        if not info_opt or self.stream_pool_addr == 0:
            return -1
        var ch = self._stream_pool()[].claim(info_opt.value(), looping, Int(h.slot), h.generation)
        if ch >= 0:
            self.stream_channel_assets[ch] = asset_id
            cmd.flags |= AFLAG_STREAM | (UInt32(ch) << 8)
        return ch

    def _push_play(mut self, cmd: AudioCmd, stream_ch: Int) -> Bool:
        var ok = self._rt_core()[].cmd_ring.push(cmd)
        if not ok and stream_ch >= 0:
            self._stream_pool()[].release_from_main(stream_ch)
        return ok

    def play_3d(
        mut self,
        asset_id: Int,
        pos: Vec3,
        vel: Vec3 = Vec3(),
        volume: Float32 = 1.0,
        pitch: Float32 = 1.0,
        bus_id: Int = BUS_SFX,
        looping: Bool = False,
        priority: Int = 1,
        ref_dist: Float32 = 15.0,
        max_dist: Float32 = 350.0,
        attenuation_id: Int = -1,
        cone_dir: Vec3 = Vec3(),
    ) -> SoundHandle:
        var eff_pri = max(1, min(255, priority))
        var h = self.allocate_handle(looping=looping, priority=eff_pri)
        var cmd = AudioCmd()
        cmd.kind = ACMD_PLAY
        cmd.flags = (
            AFLAG_SPATIAL
            | (AFLAG_LOOPING if looping else UInt32(0))
            | AFLAG_HAS_PRIORITY
            | ((UInt32(eff_pri) & AFLAG_PRIORITY_MASK) << AFLAG_PRIORITY_SHIFT)
        )
        cmd.slot = h.slot
        cmd.generation = h.generation
        cmd.asset_id = Int32(asset_id)
        cmd.bus_id = Int32(bus_id)
        cmd.p0 = pos.x
        cmd.p1 = pos.y
        cmd.p2 = pos.z
        cmd.p3 = vel.x
        cmd.p4 = vel.y
        cmd.p5 = vel.z
        cmd.p6 = volume
        cmd.p7 = pitch
        cmd.p8 = ref_dist
        cmd.p9 = max_dist
        var sch = self._attach_stream(cmd, asset_id, h, looping)
        _ = self._push_play(cmd, sch)
        if attenuation_id >= 0:
            _ = self.set_emitter_attenuation(h, attenuation_id, cone_dir)
        return h

    def play_2d(
        mut self,
        asset_id: Int,
        volume: Float32 = 1.0,
        pitch: Float32 = 1.0,
        pan: Float32 = 0.0,
        bus_id: Int = BUS_SFX,
        looping: Bool = False,
        direct_stereo: Bool = False,
        priority: Int = 2,
    ) -> SoundHandle:
        var eff_pri = max(1, min(255, priority if (bus_id != BUS_MUSIC or priority != 2) else 10))
        var h = self.allocate_handle(looping=looping, priority=eff_pri)
        var cmd = AudioCmd()
        cmd.kind = ACMD_PLAY
        cmd.flags = (
            (AFLAG_LOOPING if looping else UInt32(0))
            | (AFLAG_DIRECT_STEREO if direct_stereo else UInt32(0))
            | AFLAG_HAS_PRIORITY
            | ((UInt32(eff_pri) & AFLAG_PRIORITY_MASK) << AFLAG_PRIORITY_SHIFT)
        )
        cmd.slot = h.slot
        cmd.generation = h.generation
        cmd.asset_id = Int32(asset_id)
        cmd.bus_id = Int32(bus_id)
        cmd.p0 = pan
        cmd.p6 = volume
        cmd.p7 = pitch
        var sch = self._attach_stream(cmd, asset_id, h, looping)
        _ = self._push_play(cmd, sch)
        return h

    def seek_stream(mut self, handle: SoundHandle, frame: Int) -> Bool:
        """Prefill a replacement ring at an absolute source frame, switching on the next mix quantum."""
        if not handle.is_valid() or self.stream_pool_addr == 0:
            return False
        ref pool = self._stream_pool()[]
        for old in range(STREAM_MAX_CHANNELS):
            var state = pool.state(old)
            if state != STREAM_STATE_ARMED and state != STREAM_STATE_ACTIVE:
                continue
            if (
                stream_load(pool.ctrl_addr, old, _SC_OWNER_SLOT) != Int64(handle.slot)
                or stream_load(pool.ctrl_addr, old, _SC_OWNER_GEN) != Int64(handle.generation)
            ):
                continue
            var aid = self.stream_channel_assets[old]
            var info = self.stream_assets.get(aid)
            if not info:
                return False
            var looping = stream_load(pool.ctrl_addr, old, _SC_LOOP) != 0
            var ch = pool.claim(info.value(), looping, Int(handle.slot), handle.generation, frame)
            if ch < 0:
                return False
            self.stream_channel_assets[ch] = aid
            var cmd = AudioCmd()
            cmd.kind = ACMD_SEEK_STREAM
            cmd.slot = handle.slot
            cmd.generation = handle.generation
            cmd.asset_id = Int32(ch)
            cmd.flags = UInt32(frame)
            return self._push_play(cmd, ch)
        return False

    def play_2d_at(
        mut self,
        asset_id: Int,
        target_sample_frame: Int64,
        volume: Float32 = 1.0,
        pitch: Float32 = 1.0,
        pan: Float32 = 0.0,
        bus_id: Int = BUS_SFX,
        looping: Bool = False,
        direct_stereo: Bool = True,
        priority: Int = 2,
    ) -> SoundHandle:
        """Schedules a sample-accurate 2D voice to start on exact RT `target_sample_frame`."""
        var eff_pri = max(1, min(255, priority if (bus_id != BUS_MUSIC or priority != 2) else 10))
        var h = self.allocate_handle(looping=looping, priority=eff_pri)
        var cmd = AudioCmd()
        cmd.kind = ACMD_PLAY
        cmd.flags = (
            (AFLAG_LOOPING if looping else UInt32(0))
            | (AFLAG_DIRECT_STEREO if direct_stereo else UInt32(0))
            | AFLAG_HAS_PRIORITY
            | ((UInt32(eff_pri) & AFLAG_PRIORITY_MASK) << AFLAG_PRIORITY_SHIFT)
        )
        cmd.slot = h.slot
        cmd.generation = h.generation
        cmd.asset_id = Int32(asset_id)
        cmd.bus_id = Int32(bus_id)
        cmd.p0 = pan
        cmd.p6 = volume
        cmd.p7 = pitch
        if target_sample_frame > Int64(0):
            cmd.set_target_sample_frame(target_sample_frame)
        var sch = self._attach_stream(cmd, asset_id, h, looping)
        _ = self._push_play(cmd, sch)
        return h

    def is_playing(self, handle: SoundHandle) -> Bool:
        """True while the voice exists (playing, paused or fading out). Strictly lock-free atomic
        read of `VoiceLivenessMask` — never touches unsynchronized `AudioRtEngine` memory."""
        if not handle.is_valid() or self.rt_core_addr == 0:
            return False
        var s = Int(handle.slot)
        if s < 0 or s >= MAX_LOGICAL_EMITTERS:
            return False
        var packed = self._rt_core()[]._liveness_ptr(s)[unsafe_offset=0].load()
        var act = (packed >> Int64(32)) != 0
        var rt_gen = UInt32(packed & Int64(0xFFFFFFFF))
        return act and rt_gen == handle.generation

    def stop_sound(self, handle: SoundHandle, fade_seconds: Float32 = 0.0) -> Bool:
        """Stops a sound; `fade_seconds > 0` fades it out (linear) before releasing the voice."""
        if not handle.is_valid() or self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_STOP
        cmd.slot = handle.slot
        cmd.generation = handle.generation
        cmd.p0 = max(Float32(0.0), fade_seconds) if isfinite(fade_seconds) else Float32(0.0)
        return self._rt_core()[].cmd_ring.push(cmd)

    def _set_paused(self, handle: SoundHandle, paused: Bool) -> Bool:
        if not handle.is_valid() or self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_PAUSE
        cmd.slot = handle.slot
        cmd.generation = handle.generation
        cmd.p0 = Float32(1.0) if paused else Float32(0.0)
        return self._rt_core()[].cmd_ring.push(cmd)

    def pause_sound(self, handle: SoundHandle) -> Bool:
        """Pauses one voice (click-free ~5 ms fade); its position is kept for `resume_sound`."""
        return self._set_paused(handle, True)

    def resume_sound(self, handle: SoundHandle) -> Bool:
        return self._set_paused(handle, False)

    def _set_global_pause(self, paused: Bool) -> Bool:
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_GLOBAL_PAUSE
        cmd.p0 = Float32(1.0) if paused else Float32(0.0)
        return self._rt_core()[].cmd_ring.push(cmd)

    def pause_all(self) -> Bool:
        """Global (pause-menu) pause of every bus except those marked `set_bus_pause_exempt`."""
        return self._set_global_pause(True)

    def resume_all(self) -> Bool:
        return self._set_global_pause(False)

    def set_bus_paused(self, bus_id: Int, paused: Bool) -> Bool:
        """Pauses/resumes every voice routed into `bus_id` or any of its child buses."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = CMD_CONFIG_BUS
        cmd.flags = _BUS_CFG_PAUSE
        cmd.bus_id = Int32(bus_id)
        cmd.p0 = Float32(1.0) if paused else Float32(0.0)
        cmd.p1 = -1.0
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_bus_pause_exempt(self, bus_id: Int, exempt: Bool) -> Bool:
        """Marks a bus (and its children) as still playing during `pause_all` (e.g. UI / menu music)."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = CMD_CONFIG_BUS
        cmd.flags = _BUS_CFG_PAUSE
        cmd.bus_id = Int32(bus_id)
        cmd.p0 = -1.0
        cmd.p1 = Float32(1.0) if exempt else Float32(0.0)
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_voice_params(
        self,
        handle: SoundHandle,
        gain: Float32 = -1.0,
        pitch: Float32 = -1.0,
        lowpass_hz: Float32 = -1.0,
    ) -> Bool:
        """Game-parameter (RTPC) modifiers multiplied onto a voice: `gain` (linear), `pitch`
        (ratio) and a one-pole low-pass cutoff. Negative values leave a field unchanged."""
        if not handle.is_valid() or self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_VOICE_PARAMS
        cmd.slot = handle.slot
        cmd.generation = handle.generation
        cmd.p0 = gain
        cmd.p1 = pitch
        cmd.p2 = lowpass_hz
        return self._rt_core()[].cmd_ring.push(cmd)

    def register_attenuation(mut self, preset: AttenuationPreset) -> Int:
        """Installs a per-sound `AttenuationPreset` on the mixer and returns its id."""
        var pid = self.caller_next_atten_id
        self.caller_next_atten_id += 1
        var boxed = _heap_box_alloc[AttenuationPreset](preset.copy())
        var cmd = AudioCmd()
        cmd.kind = CMD_INSTALL_ATTEN
        cmd.asset_id = Int32(pid)
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return pid

    def set_emitter_attenuation(self, handle: SoundHandle, preset_id: Int, cone_dir: Vec3 = Vec3()) -> Bool:
        """Binds an attenuation preset (`-1` = default inverse curve) and cone axis to a voice."""
        if not handle.is_valid() or self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_EMITTER_ATTEN
        cmd.slot = handle.slot
        cmd.generation = handle.generation
        cmd.asset_id = Int32(preset_id)
        cmd.p0 = cone_dir.x
        cmd.p1 = cone_dir.y
        cmd.p2 = cone_dir.z
        return self._rt_core()[].cmd_ring.push(cmd)

    def stop_all(mut self, fade_seconds: Float32 = 0.0):
        """Stops all active logical emitters and physical voices immediately (`active_logical_count() == 0`),
        or fades them all out over `fade_seconds`."""
        if self.rt_core_addr == 0:
            return
        if fade_seconds <= Float32(1.0e-4) or not isfinite(fade_seconds):
            for s in range(MAX_LOGICAL_EMITTERS):
                self.caller_slot_in_use[s] = False
                self.caller_slot_looping[s] = False
        var cmd = AudioCmd()
        cmd.kind = ACMD_STOP_ALL
        if fade_seconds > Float32(1.0e-4) and isfinite(fade_seconds):
            cmd.p0 = fade_seconds
            self._enqueue_guaranteed(cmd)
            return
        self._enqueue_guaranteed(cmd)
        if self.rt_running:
            if self._rt_core()[].headless_rt_mode:
                var target_q = self.quantums_rendered() + 2
                for _ in range(30):
                    if self.quantums_rendered() >= target_q:
                        break
                    os_sleep_ms(1)
        else:
            self._rt_core()[]._drain_commands()
        self._rt_core()[].active_logical_local = 0
        self._rt_core()[].active_physical_local = 0
        self._rt_core()[]._telem_ptr(_TELEM_LOGICAL)[unsafe_offset=0].store(0)
        self._rt_core()[]._telem_ptr(_TELEM_PHYSICAL)[unsafe_offset=0].store(0)

    # ---- Disk streaming service & telemetry ----

    def service_streams(mut self) -> Bool:
        """Refills stream rings on the calling thread. Only does work when the background
        streamer pthread is not running (offline / headless-without-RT renders)."""
        if self.stream_pool_addr == 0 or self.stream_thread_running:
            return False
        var did = False
        for _ in range(4):
            if not self._stream_pool()[].service_all():
                break
            did = True
        return did

    def active_stream_count(self) -> Int:
        if self.stream_pool_addr == 0:
            return 0
        return self._stream_pool()[].active_count()

    def stream_underruns(self) -> Int:
        if self.rt_core_addr == 0:
            return 0
        return Int(self._rt_core()[]._telem_ptr(_TELEM_STREAM_UNDERRUNS)[unsafe_offset=0].load())

    def _start_stream_thread(mut self) -> Bool:
        if self.stream_thread_running or self.stream_pool_addr == 0:
            return self.stream_thread_running
        var run_addr = self._stream_pool()[].running_addr
        Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=run_addr)[unsafe_offset=0].store(1)
        var tid = os_spawn_thread(
            _thread_entry_addr(_audio_stream_thread_entry),
            self.stream_pool_addr,
        )
        if tid == UInt64(0):
            Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=run_addr)[unsafe_offset=0].store(0)
            return False
        self.stream_thread_handle = tid
        self.stream_thread_running = True
        return True

    def _stop_stream_thread(mut self):
        if not self.stream_thread_running or self.stream_pool_addr == 0:
            return
        var run_addr = self._stream_pool()[].running_addr
        Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=run_addr)[unsafe_offset=0].store(0)
        _ = os_join_thread(self.stream_thread_handle)
        self.stream_thread_handle = 0
        self.stream_thread_running = False

    def update_emitter(
        self,
        handle: SoundHandle,
        pos: Vec3,
        vel: Vec3 = Vec3(),
        volume: Float32 = -1.0,
        pitch: Float32 = -1.0,
    ) -> Bool:
        if not handle.is_valid() or self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_UPDATE_EMITTER
        cmd.slot = handle.slot
        cmd.generation = handle.generation
        cmd.p0 = pos.x
        cmd.p1 = pos.y
        cmd.p2 = pos.z
        cmd.p3 = vel.x
        cmd.p4 = vel.y
        cmd.p5 = vel.z
        cmd.p6 = volume
        cmd.p7 = pitch
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_emitter_occlusion(
        self,
        handle: SoundHandle,
        occlusion_gain: Float32,
        cutoff_hz: Float32,
        obstruction: Float32 = 0.0,
        virtual_pos: Vec3 = Vec3(),
        use_virtual_pos: Bool = False,
        gain_low: Float32 = -1.0,
        gain_mid: Float32 = -1.0,
        gain_high: Float32 = -1.0,
    ) -> Bool:
        if not handle.is_valid() or self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_OCCLUSION
        var fl: UInt32 = UInt32(1) if use_virtual_pos else UInt32(0)
        if gain_low >= Float32(0.0) and gain_mid >= Float32(0.0) and gain_high >= Float32(0.0):
            fl |= UInt32(2)
            cmd.p6 = gain_low
            cmd.p7 = gain_mid
            cmd.p8 = gain_high
        cmd.flags = fl
        cmd.slot = handle.slot
        cmd.generation = handle.generation
        cmd.p0 = occlusion_gain
        cmd.p1 = cutoff_hz
        cmd.p2 = obstruction
        cmd.p3 = virtual_pos.x
        cmd.p4 = virtual_pos.y
        cmd.p5 = virtual_pos.z
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_emitter_early_reflections(
        self,
        handle: SoundHandle,
        taps: List[AcousticEarlyReflection],
    ) -> Bool:
        """Forwards up to 4 per-emitter directional early-reflection taps over `ACMD_SET_OCCLUSION` (`#056`)."""
        if not handle.is_valid() or self.rt_core_addr == 0:
            return False
        var n = min(VOICE_ER_MAX_TAPS, len(taps))
        if n == 0:
            var clear_cmd = AudioCmd()
            clear_cmd.kind = ACMD_SET_OCCLUSION
            clear_cmd.flags = UInt32(4) | UInt32(8)
            clear_cmd.slot = handle.slot
            clear_cmd.generation = handle.generation
            clear_cmd.asset_id = Int32(-1)
            return self._rt_core()[].cmd_ring.push(clear_cmd)
        var ok_all = True
        for i in range(n):
            ref t = taps[i]
            var cmd = AudioCmd()
            cmd.kind = ACMD_SET_OCCLUSION
            cmd.flags = (UInt32(4) | UInt32(8)) if i == 0 else UInt32(4)
            cmd.slot = handle.slot
            cmd.generation = handle.generation
            cmd.asset_id = Int32(i)
            cmd.p0 = t.delay_sec
            cmd.p1 = t.direction.x
            cmd.p2 = t.direction.y
            cmd.p3 = t.direction.z
            cmd.p4 = t.gain_low
            cmd.p5 = t.gain_mid
            cmd.p6 = t.gain_high
            cmd.p7 = t.scattering
            if not self._rt_core()[].cmd_ring.push(cmd):
                ok_all = False
        return ok_all

    def set_biome_weather(
        self,
        weather: BiomeWeatherState,
        enabled: Bool = True,
        gain: Float32 = 1.0,
    ) -> Bool:
        """Queues live zero-WAV FOA biome weather synthesis parameters into `AudioRtEngine`."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_BIOME_WEATHER
        cmd.flags = UInt32(1) if enabled else UInt32(0)
        cmd.slot = Int32(weather.surface_material_id)
        cmd.p0 = weather.wind_speed_mps
        cmd.p1 = weather.wind_dir.x
        cmd.p2 = weather.wind_dir.y
        cmd.p3 = weather.wind_dir.z
        cmd.p4 = weather.gustiness
        cmd.p5 = weather.rain_intensity
        cmd.p6 = weather.foliage_density
        cmd.p7 = weather.wetness
        cmd.p8 = weather.time_of_day_01
        cmd.p9 = gain
        return self._rt_core()[].cmd_ring.push(cmd)

    def update_vehicle_audio(
        self,
        slot: Int,
        tel: VehicleAudioTelemetry,
        world_pos: Vec3 = Vec3(),
        active: Bool = True,
        gain: Float32 = 1.0,
    ) -> Bool:
        """Queues live physics-coupled vehicle engine/tire-slip soundscape telemetry into `AudioRtEngine`."""
        if self.rt_core_addr == 0 or slot < 0 or slot >= MAX_VEHICLE_AUDIO_SLOTS:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_UPDATE_VEHICLE_AUDIO
        cmd.flags = UInt32(1) if active else UInt32(0)
        cmd.slot = Int32(slot)
        cmd.asset_id = Int32(tel.grounded_wheels)
        cmd.p0 = tel.engine_rpm
        cmd.p1 = tel.throttle_load
        cmd.p2 = tel.vehicle_speed_mps
        cmd.p3 = tel.max_tire_slip
        cmd.p4 = tel.suspension_jolt
        cmd.p5 = world_pos.x
        cmd.p6 = world_pos.y
        cmd.p7 = world_pos.z
        cmd.p8 = gain
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_foa_binaural(self, binaural: Bool) -> Bool:
        """Switches `AudioRtEngine`'s FOA Ambisonic decoder between binaural (`True`) and stereo (`False`)."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_FOA_DECODE_MODE
        cmd.flags = UInt32(1) if binaural else UInt32(0)
        return self._rt_core()[].cmd_ring.push(cmd)

    def install_convolver_ir(
        mut self,
        ir_l: List[Float32],
        ir_r: List[Float32],
        wet_mix: Float32 = 0.25,
    ) -> Bool:
        """Pre-bakes stereo UPOLA FFT partition spectra on the caller thread and hands them off
        lock-free to `AudioRtEngine`'s equal-power `CrossfadingConvolver` (zero RT allocs)."""
        if self.rt_core_addr == 0:
            return False
        var pre = PrebakedConvolutionIr.bake(ir_l, ir_r, 256, wet_mix)
        var boxed = _heap_box_alloc[PrebakedConvolutionIr](pre^)
        var cmd = AudioCmd()
        cmd.kind = ACMD_INSTALL_CONVOLVER_IR
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return True

    def install_nupola_convolver_ir(
        mut self,
        ir_l: List[Float32],
        ir_r: List[Float32],
        wet_mix: Float32 = 0.25,
    ) -> Bool:
        """Pre-bakes 1-4+ second stereo 3-tier NUPOLA partition spectra off-RT and swaps them
        lock-free into `AudioRtEngine`'s equal-power `CrossfadingConvolver`."""
        if self.rt_core_addr == 0:
            return False
        var pre = PrebakedNupolaIr.bake(ir_l, ir_r, 256, wet_mix)
        var boxed = _heap_box_alloc[PrebakedNupolaIr](pre^)
        var cmd = AudioCmd()
        cmd.kind = ACMD_INSTALL_NUPOLA_IR
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return True

    def install_multiband_room_ir(
        mut self,
        acoustics: MultiBandRoomAcoustics,
        wet_mix: Float32 = -1.0,
        seed: Int = 9001,
    ) -> Bool:
        """Synthesizes a full-length 1-4 s 3-band stereo IR from `MultiBandRoomAcoustics` and installs
        it lock-free via NUPOLA into `AudioRtEngine`'s `CrossfadingConvolver`."""
        var sr = Float32(self.sample_rate)
        var ir_pair = synthesize_multiband_room_ir(acoustics, sr, 192000, seed)
        var wm = wet_mix if (isfinite(wet_mix) and wet_mix >= Float32(0.0)) else acoustics.wet_send
        return self.install_nupola_convolver_ir(ir_pair[0], ir_pair[1], wm)

    def install_foa_room_acoustics(
        mut self,
        acoustics: MultiBandRoomAcoustics,
        wet_mix: Float32 = 0.25,
        seed: Int = 9001,
    ) -> Bool:
        """Synthesizes a 3-band `CytomicSVF` 4-channel ACN/SN3D FOA room IR (zero `ir[0]` spike)
        and pre-bakes `PrebakedFoaNupolaIr` off-RT, handing it lock-free over `AudioMpscRing`."""
        if self.rt_core_addr == 0:
            return False
        var sr = Float32(self.sample_rate)
        var foa_ir = synthesize_multiband_foa_ir(acoustics, sr, 96000, seed)
        var pre = PrebakedFoaNupolaIr.bake(
            foa_ir[0], foa_ir[1], foa_ir[2], foa_ir[3], self.quantum_frames, wet_mix
        )
        var boxed = _heap_box_alloc[PrebakedFoaNupolaIr](pre^)
        var cmd = AudioCmd()
        cmd.kind = ACMD_INSTALL_FOA_NUPOLA_IR
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return True

    def set_hrir_binaural_mode(mut self, enabled: Bool, use_hoa: Bool = False):
        """Selects live MagLS SH-HRIR binaural decoding (`HrirBinauralDecoder`) lock-free over `AudioMpscRing`."""
        if self.rt_core_addr == 0:
            return
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_HRIR_BINAURAL_MODE
        cmd.flags = (UInt32(1) if enabled else UInt32(0)) | (UInt32(2) if use_hoa else UInt32(0))
        self._enqueue_guaranteed(cmd)

    def register_foley_asset(mut self, asset: FoleyMaterialAsset) -> Int:
        """Registers a `.flfoley` / `diff_audio` material with 8-band SIMD8 DDSP noise lock-free
        via `ACMD_REGISTER_FOLEY_ASSET`, returning a deterministic runtime `material_id >= FOLEY_MAT_COUNT`."""
        if self.rt_core_addr == 0:
            return -1
        var max_id = FOLEY_MAT_COUNT + FOLEY_MAX_CUSTOM_PRESETS - 1
        var mid = min(max_id, self.caller_next_foley_mat_id)
        if self.caller_next_foley_mat_id <= max_id:
            self.caller_next_foley_mat_id += 1
        var asset_copy = asset.copy()
        asset_copy.preset.material_id = mid
        var boxed = _heap_box_alloc[FoleyMaterialAsset](asset_copy^)
        var cmd = AudioCmd()
        cmd.kind = ACMD_REGISTER_FOLEY_ASSET
        cmd.slot = Int32(mid)
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return mid

    def install_procedural_room_ir(
        mut self,
        rt60_sec: Float32,
        predelay_ms: Float32 = 12.0,
        wet_mix: Float32 = 0.25,
        seed: Int = 9001,
        max_len_samples: Int = 96000,
    ) -> Bool:
        """Synthesizes full-length (1-4 s via NUPOLA) decorrelated stereo room IRs matching Sabine `RT60`
        and installs them lock-free into `AudioRtEngine`'s `CrossfadingConvolver`."""
        var sr = Float32(self.sample_rate)
        var cap = max(256, min(192000, max_len_samples))
        var ir_l = synthesize_procedural_room_ir(rt60_sec, predelay_ms, sr, cap, seed)
        var ir_r = synthesize_procedural_room_ir(rt60_sec, predelay_ms + Float32(1.7), sr, cap, seed + 1337)
        if max(len(ir_l), len(ir_r)) > 4096:
            return self.install_nupola_convolver_ir(ir_l, ir_r, wet_mix)
        return self.install_convolver_ir(ir_l, ir_r, wet_mix)

    def install_mix_graph(mut self, var graph: MixGraph) -> Bool:
        """Lock-free double-buffered `MixGraph` swap into `AudioRtEngine` (old graph retired to main thread)."""
        if self.rt_core_addr == 0:
            return False
        var boxed = _heap_box_alloc[MixGraph](graph^)
        var cmd = AudioCmd()
        cmd.kind = ACMD_SWAP_MIX_GRAPH
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return True

    def apply_mix_snapshot(mut self, var snap: MixSnapshot) -> Bool:
        """Applies a `MixSnapshot` with equal-power (`cos`/`sin`) smooth bus transitions."""
        if self.rt_core_addr == 0:
            return False
        var boxed = _heap_box_alloc[MixSnapshot](snap^)
        var cmd = AudioCmd()
        cmd.kind = ACMD_APPLY_MIX_SNAPSHOT
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return True

    def add_bus_effect(mut self, bus_id: Int, var slot: DspEffectSlot, slot_index: Int = -1) -> Bool:
        """Attaches or replaces a modular `DspEffectSlot` on `bus_id` lock-free."""
        if self.rt_core_addr == 0 or bus_id < 0 or bus_id >= MAX_AUDIO_BUSES:
            return False
        var boxed = _heap_box_alloc[DspEffectSlot](slot^)
        var cmd = AudioCmd()
        cmd.kind = ACMD_CONFIG_BUS_FX
        cmd.bus_id = Int32(bus_id)
        cmd.slot = Int32(slot_index)
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return True

    def set_bus_send(self, src_bus: Int, dst_bus: Int, gain: Float32, pre_fader: Bool = False) -> Bool:
        """Configures a pre-fader or post-fader SIMD4 bus-to-bus send."""
        if self.rt_core_addr == 0 or src_bus < 0 or dst_bus < 0 or src_bus == dst_bus:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_BUS_SEND
        cmd.bus_id = Int32(src_bus)
        cmd.slot = Int32(dst_bus)
        cmd.flags = UInt32(1) if pre_fader else UInt32(0)
        cmd.p0 = max(Float32(0.0), gain) if isfinite(gain) else Float32(0.0)
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_portal_openness(self, openness: Float32) -> Bool:
        """Publishes acoustic portal openness `[0..1]` into `AudioRtEngine` telemetry & spatial routing."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_PORTAL_OPENNESS
        cmd.p0 = max(Float32(0.0), min(Float32(1.0), openness if isfinite(openness) else Float32(1.0)))
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_cycles_swing(self, swing: Float32) -> Bool:
        """Publishes Cycles swing `[0..0.5]` into `AudioRtEngine` telemetry & live stems."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_CYCLES_SWING
        cmd.p0 = max(Float32(0.0), min(Float32(0.5), swing if isfinite(swing) else Float32(0.0)))
        return self._rt_core()[].cmd_ring.push(cmd)

    def register_live_pcm_ring(mut self, sample_rate: Int = 16000) -> Tuple[Int, Int]:
        """Registers a lock-free SPSC live-PCM mono stream asset (for `VoipPlugin` spatial talkers).
        Returns `(asset_id, ring_addr)` where producer pushes float samples via `live_pcm_push`."""
        if self.rt_core_addr == 0:
            return (-1, 0)
        var ring_addr = live_pcm_ring_alloc(sample_rate)
        if ring_addr == 0:
            return (-1, 0)
        self.live_pcm_rings.append(ring_addr)
        var aid = self.caller_next_asset_id
        self.caller_next_asset_id += 1
        var slot = AudioAssetSlot()
        slot.valid = True
        slot.kind = ASSET_KIND_LIVE_PCM
        slot.channels = 1
        slot.sample_rate = max(8000, sample_rate)
        slot.total_frames = LIVE_PCM_RING_FRAMES
        slot.live_pcm_ring_addr = ring_addr
        var boxed = _heap_box_alloc[AudioAssetSlot](slot^)
        var cmd = AudioCmd()
        cmd.kind = CMD_INSTALL_CLIP
        cmd.asset_id = Int32(aid)
        _pack_ptr_into_cmd(cmd, Int(boxed))
        self._enqueue_guaranteed(cmd)
        return (aid, ring_addr)

    def set_convolver_enabled(self, enabled: Bool, wet_mix: Float32 = -1.0, zone: Int = -1) -> Bool:
        """Enables/disables `AudioRtEngine`'s UPOLA `CrossfadingConvolver` and optionally adjusts wet mix."""
        if self.rt_core_addr == 0:
            return False
        var cmd = AudioCmd()
        cmd.kind = ACMD_SET_CONVOLVER_PARAMS
        cmd.flags = UInt32(1) if enabled else UInt32(0)
        cmd.slot = Int32(zone)
        cmd.p0 = wet_mix
        return self._rt_core()[].cmd_ring.push(cmd)

    def set_listener(
        self,
        pos: Vec3,
        vel: Vec3,
        fwd: Vec3,
        right: Vec3,
        up: Vec3 = Vec3(0.0, 1.0, 0.0),
    ):
        if self.rt_core_addr == 0:
            return
        var c1 = AudioCmd()
        c1.kind = ACMD_SET_LISTENER_POS_VEL
        c1.p0 = pos.x
        c1.p1 = pos.y
        c1.p2 = pos.z
        c1.p3 = vel.x
        c1.p4 = vel.y
        c1.p5 = vel.z
        _ = self._rt_core()[].cmd_ring.push(c1)

        var c2 = AudioCmd()
        c2.kind = ACMD_SET_LISTENER_BASIS_FWD_RIGHT
        c2.p0 = fwd.x
        c2.p1 = fwd.y
        c2.p2 = fwd.z
        c2.p3 = right.x
        c2.p4 = right.y
        c2.p5 = right.z
        c2.p6 = up.x
        c2.p7 = up.y
        c2.p8 = up.z
        _ = self._rt_core()[].cmd_ring.push(c2)

    # ---- Deterministic Offline Quantum Render (Only when no RT thread is running!) ----

    def render_offline_quantum(
        mut self, mut out_lr: List[Float32], frames: Int = 256
    ):
        """Renders `frames` stereo frames deterministically when no RT thread is active
        (also services disk streams synchronously, so offline renders are deterministic)."""
        if self.rt_core_addr == 0 or self.rt_running:
            return
        self._rt_core()[].render_quantum(out_lr, frames)
        _ = self.drain_retired()
        _ = self.service_streams()

    # ---- Output devices, reconnect & robustness ----

    def audio_backend_name(self) -> String:
        """Returns the active RT output backend: `'headless'`, `'pulse'`, `'alsa'`,
        `'reconnecting'` (running, output lost, retrying with backoff) or `'none'`."""
        if self.rt_core_addr == 0 or not self.rt_running:
            return "none"
        var b = Int(self._rt_core()[]._telem_ptr(_TELEM_BACKEND)[unsafe_offset=0].load())
        if b == AUDIO_BACKEND_HEADLESS:
            return "headless"
        if b == AUDIO_BACKEND_PULSE:
            return "pulse"
        if b == AUDIO_BACKEND_ALSA:
            return "alsa"
        if b == AUDIO_BACKEND_COREAUDIO:
            return "coreaudio"
        if b == AUDIO_BACKEND_WASAPI:
            return "wasapi"
        if b == AUDIO_BACKEND_AAUDIO:
            return "aaudio"
        return "reconnecting"

    def on_audio_interruption_began(mut self) -> Bool:
        """Mobile lifecycle hook (iOS `AVAudioSessionInterruptionTypeBegan` / Android audio focus loss):
        pauses global audio, deactivates iOS `AVAudioSession`, and pauses active `AAudioBackend`."""
        if self.rt_core_addr == 0:
            return False
        ref rt = self._rt_core()[unsafe_offset=0]
        rt.ios_session_interrupted = True
        _ = self.pause_all()
        if rt.backend == AUDIO_BACKEND_AAUDIO and rt.aaudio_sink.is_open():
            _ = rt.aaudio_sink.pause()
        _ = set_audio_session_active(False, notify_others_on_deactivation=True)
        return True

    def on_audio_interruption_ended(mut self, should_resume: Bool = True) -> Bool:
        """Mobile lifecycle hook (iOS `AVAudioSessionInterruptionTypeEnded` / Android focus regain):
        re-configures & reactivates `AVAudioSession`, resumes `AAudioBackend`, and resumes playback."""
        if self.rt_core_addr == 0:
            return False
        ref rt = self._rt_core()[unsafe_offset=0]
        var was_interrupted = rt.ios_session_interrupted
        rt.ios_session_interrupted = False
        if should_resume:
            _ = configure_ios_audio_session(
                AV_AUDIO_SESSION_CATEGORY_PLAYBACK,
                AV_AUDIO_SESSION_OPTION_MIX_WITH_OTHERS,
                Float64(self.sample_rate),
                Float64(self.quantum_frames) / Float64(max(8000, self.sample_rate)),
            )
            _ = set_audio_session_active(True, notify_others_on_deactivation=False)
            if rt.backend == AUDIO_BACKEND_AAUDIO and rt.aaudio_sink.is_open():
                if not rt.aaudio_sink.resume():
                    _ = self.simulate_device_loss()
            _ = self.resume_all()
            if was_interrupted:
                rt.ios_interruption_recoveries += 1
        return True

    def is_audio_interrupted(self) -> Bool:
        if self.rt_core_addr == 0:
            return False
        return self._rt_core()[unsafe_offset=0].ios_session_interrupted

    def audio_interruption_recoveries(self) -> Int:
        if self.rt_core_addr == 0:
            return 0
        return self._rt_core()[unsafe_offset=0].ios_interruption_recoveries

    def reconnect_count(self) -> Int:
        """Successful output re-opens after a device loss."""
        if self.rt_core_addr == 0:
            return 0
        return Int(self._rt_core()[]._telem_ptr(_TELEM_RECONNECTS)[unsafe_offset=0].load())

    def device_lost_count(self) -> Int:
        if self.rt_core_addr == 0:
            return 0
        return Int(self._rt_core()[]._telem_ptr(_TELEM_DEVICE_LOST)[unsafe_offset=0].load())

    def simulate_device_loss(self) -> Bool:
        """Test hook: makes the RT thread treat its output as disconnected (exercises the
        reconnect-with-backoff path, also in headless mode)."""
        if self.rt_core_addr == 0 or not self.rt_running:
            return False
        self._rt_core()[]._telem_ptr(_TELEM_FAULT_INJECT)[unsafe_offset=0].store(1)
        return True

    def list_output_devices(self) -> List[AudioDeviceInfo]:
        """PulseAudio/PipeWire sinks (`pulse:<name>`) and ALSA nodes (`alsa:/dev/snd/pcmC*D*p`)."""
        return enumerate_output_devices()

    def output_device(self) -> String:
        if self.rt_core_addr == 0:
            return ""
        return self._rt_core()[].preferred_device

    def set_alsa_fallback(mut self, enabled: Bool):
        """Whether a failed PulseAudio connection falls back to raw ALSA (applies on next open)."""
        if self.rt_core_addr == 0:
            return
        var was_running = self.rt_running
        if was_running:
            self.stop_realtime_thread()
        self._rt_core()[].allow_alsa_fallback = enabled
        if was_running:
            _ = self.start_realtime_thread()

    def select_output_device(mut self, device_id: String) -> Bool:
        """Selects an output (`""` = system default). When the realtime thread is running it
        is restarted on the new device; returns whether output is running afterwards."""
        if self.rt_core_addr == 0:
            return False
        var was_running = self.rt_running
        var was_headless = self._rt_core()[].headless_rt_mode
        if was_running:
            self.stop_realtime_thread()
        self._rt_core()[].preferred_device = device_id
        if not was_running:
            return True
        if was_headless:
            return self.start_headless_rt_thread()
        return self.start_realtime_thread()

    # ---- Dedicated RT Thread Lifecycle (PulseAudio / PipeWire / Headless RT Pthread) ----

    def _spawn_rt_thread(mut self) -> Bool:
        self._rt_core()[]._telem_ptr(_TELEM_RECONNECT_STATE)[unsafe_offset=0].store(
            _RECONNECT_IDLE
        )
        self._rt_core()[]._running_ptr()[unsafe_offset=0].store(1)
        var tid = os_spawn_thread(
            _thread_entry_addr(_audio_rt_thread_entry),
            self.rt_core_addr,
        )
        if tid == UInt64(0):
            self._rt_core()[]._running_ptr()[unsafe_offset=0].store(0)
            return False
        self.rt_thread_handle = tid
        self.rt_running = True
        var rtid = os_spawn_thread(
            _thread_entry_addr(_audio_recovery_thread_entry),
            self.rt_core_addr,
        )
        if rtid != UInt64(0):
            self.recovery_thread_handle = rtid
            self.recovery_thread_running = True
        _ = self._start_stream_thread()
        return True

    def start_realtime_thread(mut self) -> Bool:
        """Connects to `PulseClient` (or falls back to Linux ALSA `/dev/snd/pcmC*D*p`) and spawns the
        dedicated RT mixing pthread. If the device later disappears the RT thread keeps the mixer
        clock running and reconnects with exponential backoff (PulseAudio first, then ALSA)."""
        if (
            self.rt_running
            or self.rt_core_addr == 0
            or self._rt_core()[].running_atomic == 0
        ):
            return self.rt_running
        self._rt_core()[].headless_rt_mode = False
        if not self._rt_core()[].try_open_backend():
            return False
        if not self._spawn_rt_thread():
            self._rt_core()[].pulse.close()
            if self._rt_core()[].alsa_fd >= 0:
                alsa_close_pcm(self._rt_core()[].alsa_fd)
                self._rt_core()[].alsa_fd = -1
            self._rt_core()[].backend = AUDIO_BACKEND_NONE
            self._rt_core()[]._publish_backend()
            return False
        return True

    def start_headless_rt_thread(mut self) -> Bool:
        """Spawns the dedicated RT mixing pthread in headless hardware-free mode for CI/server verification."""
        if (
            self.rt_running
            or self.rt_core_addr == 0
            or self._rt_core()[].running_atomic == 0
        ):
            return self.rt_running
        self._rt_core()[].headless_rt_mode = True
        _ = self._rt_core()[].try_open_backend()
        if not self._spawn_rt_thread():
            self._rt_core()[].backend = AUDIO_BACKEND_NONE
            self._rt_core()[]._publish_backend()
            return False
        return True

    def stop_realtime_thread(mut self):
        if self.rt_core_addr == 0:
            return
        if self.rt_running or self.recovery_thread_running:
            self._rt_core()[]._running_ptr()[unsafe_offset=0].store(0)
        if self.rt_running:
            _ = os_join_thread(self.rt_thread_handle)
            self.rt_thread_handle = 0
            self.rt_running = False
        if self.recovery_thread_running:
            _ = os_join_thread(self.recovery_thread_handle)
            self.recovery_thread_handle = 0
            self.recovery_thread_running = False
        self._stop_stream_thread()
        self._rt_core()[].pulse.close()
        self._rt_core()[].staged_pulse.close()
        self._rt_core()[].wasapi_sink.close()
        self._rt_core()[].staged_wasapi_sink.close()
        self._rt_core()[].coreaudio_sink.close()
        self._rt_core()[].staged_coreaudio_sink.close()
        self._rt_core()[].aaudio_sink.close()
        self._rt_core()[].staged_aaudio_sink.close()
        _ = self.drain_retired()
        if self._rt_core()[].alsa_fd >= 0:
            alsa_close_pcm(self._rt_core()[].alsa_fd)
            self._rt_core()[].alsa_fd = -1
        if self._rt_core()[].staged_alsa_fd >= 0:
            alsa_close_pcm(self._rt_core()[].staged_alsa_fd)
            self._rt_core()[].staged_alsa_fd = -1
        self._rt_core()[].staged_backend = AUDIO_BACKEND_NONE
        self._rt_core()[].backend = AUDIO_BACKEND_NONE
        self._rt_core()[]._publish_backend()

    def stop(mut self):
        self.stop_realtime_thread()
