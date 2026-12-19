"""Pure-Mojo macOS CoreAudio / AudioToolbox (`AudioUnit` HALOutput/DefaultOutput) backend (`flint.platform.macos_audio`).

Zero C/C++ wrapper libraries: unifies `AudioBackend` (non-`Copyable` RAII) and low-latency
`AudioServer` playback directly on `MacOsAudioUnitSink` (`AudioUnit` pull-sink, lock-free SPSC
Float32 stereo ring, `AudioObjectGetPropertyData` device enumeration, and CoreAudio HAL hotplug
listener). Legacy `AudioQueue` (`MacOsAudio`) was retired in v22-D (`#031`).
"""
from std.atomic import Atomic, Ordering
from std.collections import List
from std.ffi import external_call
from std.math import isfinite, sin
from std.memory import bitcast
from std.sys.defines import is_defined
from std.sys.info import CompilationTarget
from flint.platform.audio import configure_coreaudio_buffer_frame_size
from flint.platform.dsp import soft_clip_tanh
from flint.platform.dynlib import dl_open, dl_sym, dl_close
from flint.platform.traits import AudioBackend

comptime MACOS_ASBD_BYTES: Int = 40
comptime MACOS_AUDIO_SAMPLE_RATE: Int = 48000
comptime MACOS_AUDIO_MAX_VOICES: Int = 8

comptime K_AUDIO_FORMAT_LINEAR_PCM: UInt32 = 0x6C70636D  # 'lpcm'
comptime K_AUDIO_FORMAT_FLAG_IS_FLOAT: UInt32 = 1
comptime K_AUDIO_FORMAT_FLAG_IS_SIGNED_INTEGER: UInt32 = 4
comptime K_AUDIO_FORMAT_FLAG_IS_PACKED: UInt32 = 8
comptime K_AUDIO_FORMAT_FLAGS_S16_PACKED: UInt32 = (
    K_AUDIO_FORMAT_FLAG_IS_SIGNED_INTEGER | K_AUDIO_FORMAT_FLAG_IS_PACKED
)  # 12
comptime K_AUDIO_FORMAT_FLAGS_F32_PACKED: UInt32 = (
    K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED
)  # 9

# CoreAudio AudioUnit & CoreAudio HAL property constants (v6 pull-sink + hotplug)
comptime MACOS_AUDIO_COMPONENT_DESC_BYTES: Int = 20
comptime MACOS_AUDIO_OBJECT_PROP_ADDR_BYTES: Int = 12
comptime MACOS_AU_RENDER_CALLBACK_STRUCT_BYTES: Int = 16
comptime MACOS_AU_RING_FRAMES: Int = 4096
comptime MACOS_AU_RING_MASK: Int = MACOS_AU_RING_FRAMES - 1

comptime _IS_APPLE_AUDIO: Bool = (
    CompilationTarget.is_macos()
    or is_defined["TARGET_OS_IPHONE"]()
    or is_defined["FLINT_TARGET_IOS"]()
    or is_defined["__APPLE__"]()
)

comptime K_AUDIO_UNIT_TYPE_OUTPUT: UInt32 = 0x61756F75          # 'auou'
comptime K_AUDIO_UNIT_SUBTYPE_DEFAULT_OUTPUT: UInt32 = 0x64656620  # 'def '
comptime K_AUDIO_UNIT_SUBTYPE_HAL_OUTPUT: UInt32 = 0x6168616C      # 'ahal'
comptime K_AUDIO_UNIT_SUBTYPE_REMOTE_IO: UInt32 = 0x72696F63       # 'rioc' (iOS)
comptime K_AUDIO_UNIT_MANUFACTURER_APPLE: UInt32 = 0x6170706C   # 'appl'
comptime K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT: UInt32 = 8
comptime K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK: UInt32 = 23
comptime K_AUDIO_OUTPUT_UNIT_PROPERTY_CURRENT_DEVICE: UInt32 = 2000
comptime K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO: UInt32 = 2003
comptime K_AUDIO_UNIT_SCOPE_GLOBAL: UInt32 = 0
comptime K_AUDIO_UNIT_SCOPE_INPUT: UInt32 = 1
comptime K_AUDIO_UNIT_SCOPE_OUTPUT: UInt32 = 2
comptime K_CF_STRING_ENCODING_UTF8: UInt32 = 0x08000100

comptime K_AUDIO_OBJECT_SYSTEM_OBJECT: UInt32 = 1
comptime K_AUDIO_HARDWARE_PROPERTY_DEVICES: UInt32 = 0x64657623          # 'dev#'
comptime K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE: UInt32 = 0x644F7574  # 'dOut'
comptime K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL: UInt32 = 0x676C6F62       # 'glob'
comptime K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT: UInt32 = 0x6F757470       # 'outp'
comptime K_AUDIO_DEVICE_PROPERTY_STREAMS: UInt32 = 0x73746D23            # 'stm#'
comptime K_AUDIO_OBJECT_PROPERTY_NAME: UInt32 = 0x6C6E616D               # 'lnam'


@always_inline
def _ma_put32(mut buf: List[UInt8], off: Int, val: UInt32):
    buf[off] = UInt8(val & 0xFF)
    buf[off + 1] = UInt8((val >> 8) & 0xFF)
    buf[off + 2] = UInt8((val >> 16) & 0xFF)
    buf[off + 3] = UInt8((val >> 24) & 0xFF)


@always_inline
def _ma_put64(mut buf: List[UInt8], off: Int, val: UInt64):
    for i in range(8):
        buf[off + i] = UInt8((val >> UInt64(i * 8)) & 0xFF)


@always_inline
def _ma_get32(buf: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << 8)
        | (UInt32(buf[off + 2]) << 16)
        | (UInt32(buf[off + 3]) << 24)
    )


@always_inline
def _ma_get64(buf: List[UInt8], off: Int) -> UInt64:
    var out = UInt64(0)
    for i in range(8):
        out |= UInt64(buf[off + i]) << UInt64(i * 8)
    return out


def macos_pack_asbd(
    sample_rate: Float64 = 48000.0,
    channels: UInt32 = 2,
    bits_per_channel: UInt32 = 16,
    is_float: Bool = False,
) -> List[UInt8]:
    """Packs a 40-byte CoreAudio `AudioStreamBasicDescription` (`'lpcm'`)."""
    var bytes_per_frame = channels * (bits_per_channel // 8)
    var flags = K_AUDIO_FORMAT_FLAGS_F32_PACKED if is_float else K_AUDIO_FORMAT_FLAGS_S16_PACKED
    var buf = List[UInt8](length=MACOS_ASBD_BYTES, fill=0)
    _ma_put64(buf, 0, bitcast[DType.uint64](sample_rate))  # mSampleRate
    _ma_put32(buf, 8, K_AUDIO_FORMAT_LINEAR_PCM)         # mFormatID ('lpcm')
    _ma_put32(buf, 12, flags)                            # mFormatFlags
    _ma_put32(buf, 16, bytes_per_frame)                  # mBytesPerPacket
    _ma_put32(buf, 20, 1)                                # mFramesPerPacket
    _ma_put32(buf, 24, bytes_per_frame)                  # mBytesPerFrame
    _ma_put32(buf, 28, channels)                         # mChannelsPerFrame
    _ma_put32(buf, 32, bits_per_channel)                 # mBitsPerChannel
    _ma_put32(buf, 36, 0)                                # mReserved
    return buf^


@fieldwise_init
struct _MacSynthVoice(Copyable, ImplicitlyCopyable, Movable):
    var active: Bool
    var clip_id: Int
    var phase: Float64
    var freq_hz: Float64
    var gain: Float32
    var age_samples: Int
    var duration_samples: Int

    def __init__(out self):
        self.active = False
        self.clip_id = 0
        self.phase = 0.0
        self.freq_hz = 220.0
        self.gain = 0.0
        self.age_samples = 0
        self.duration_samples = 0


# ==============================================================================
# Production CoreAudio `AudioUnit` (`HALOutput` / `DefaultOutput`) Pull-Sink
# & `AudioObjectGetPropertyData` Device Enumerator / Hotplug Listener (`#031`)
# ==============================================================================


def macos_pack_audio_component_desc(
    comp_type: UInt32 = K_AUDIO_UNIT_TYPE_OUTPUT,
    sub_type: UInt32 = K_AUDIO_UNIT_SUBTYPE_DEFAULT_OUTPUT,
    manufacturer: UInt32 = K_AUDIO_UNIT_MANUFACTURER_APPLE,
) -> List[UInt8]:
    """Packs a 20-byte CoreAudio `AudioComponentDescription`."""
    var buf = List[UInt8](length=MACOS_AUDIO_COMPONENT_DESC_BYTES, fill=0)
    _ma_put32(buf, 0, comp_type)
    _ma_put32(buf, 4, sub_type)
    _ma_put32(buf, 8, manufacturer)
    _ma_put32(buf, 12, 0)  # componentFlags
    _ma_put32(buf, 16, 0)  # componentFlagsMask
    return buf^


def macos_pack_audio_object_property_address(
    selector: UInt32,
    scope: UInt32 = K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
    element: UInt32 = 0,
) -> List[UInt8]:
    """Packs a 12-byte CoreAudio HAL `AudioObjectPropertyAddress`."""
    var buf = List[UInt8](length=MACOS_AUDIO_OBJECT_PROP_ADDR_BYTES, fill=0)
    _ma_put32(buf, 0, selector)
    _ma_put32(buf, 4, scope)
    _ma_put32(buf, 8, element)
    return buf^


def macos_pack_au_render_callback(input_proc_ptr: UInt64, ref_con: UInt64) -> List[UInt8]:
    """Packs a 16-byte CoreAudio `AURenderCallbackStruct` (`inputProc`, `inputProcRefCon`)."""
    var buf = List[UInt8](length=MACOS_AU_RENDER_CALLBACK_STRUCT_BYTES, fill=0)
    _ma_put64(buf, 0, input_proc_ptr)
    _ma_put64(buf, 8, ref_con)
    return buf^


# Heap-pinned lock-free SPSC ring header layout (64 bytes + 4096 * 2 * 4 = 32832 bytes):
# [0..3]:   Atomic[Int32] write_pos (frames)
# [4..7]:   Atomic[Int32] read_pos  (frames)
# [8..11]:  Atomic[Int32] hotplug_gen
# [12..15]: Atomic[Int32] underrun_count
# [16..19]: Atomic[Int32] format_s16 (0 = Float32 interleaved, 1 = S16LE interleaved)
# [64..]:   Float32 interleaved stereo samples [MACOS_AU_RING_FRAMES * 2]
comptime _MACOS_AU_RING_HDR_BYTES: Int = 64
comptime _MACOS_AU_RING_TOTAL_BYTES: Int = _MACOS_AU_RING_HDR_BYTES + MACOS_AU_RING_FRAMES * 2 * 4


def _macos_au_pull_into_f32(state_ptr: Int, dst_ptr: Int, frames: Int):
    """Lock-free SPSC consumer pull used by `_macos_au_render_callback` and unit tests."""
    if state_ptr == 0 or dst_ptr == 0 or frames <= 0:
        return
    var w_ptr = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=state_ptr + 0)
    var r_ptr = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=state_ptr + 4)
    var u_ptr = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=state_ptr + 12)
    var ring_f32 = Pointer[Float32, origin=ImmutAnyOrigin](unsafe_from_address=state_ptr + _MACOS_AU_RING_HDR_BYTES)
    var out_f32 = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=dst_ptr)
    var w = Int(w_ptr[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
    var r = Int(r_ptr[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
    var avail = w - r
    if avail < 0:
        avail = 0
    var take = min(frames, avail)
    for f in range(take):
        var slot = ((r + f) & MACOS_AU_RING_MASK) * 2
        out_f32[unsafe_offset=f * 2] = ring_f32[unsafe_offset=slot]
        out_f32[unsafe_offset=f * 2 + 1] = ring_f32[unsafe_offset=slot + 1]
    if take < frames:
        for f in range(take, frames):
            out_f32[unsafe_offset=f * 2] = 0.0
            out_f32[unsafe_offset=f * 2 + 1] = 0.0
        _ = u_ptr[unsafe_offset=0].fetch_add(Int32(1))
    r_ptr[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(r + take))


def _macos_au_render_callback(
    ref_con: Int,
    io_action_flags: Int,
    in_time_stamp: Int,
    in_bus_number: UInt32,
    in_number_frames: UInt32,
    io_data: Int,
) abi("C") -> Int32:
    """CoreAudio `AURenderCallback` (`abi("C")`): pulls stereo Float32 from SPSC ring into `AudioBufferList`."""
    _ = io_action_flags
    _ = in_time_stamp
    _ = in_bus_number
    if ref_con == 0 or io_data == 0:
        return 0
    # 64-bit AudioBufferList: mNumberBuffers (u32 @0), pad (u32 @4),
    # mBuffers[0]: mNumberChannels (u32 @8), mDataByteSize (u32 @12), mData (void* @16)
    var n_bufs = Pointer[UInt32, origin=ImmutAnyOrigin](unsafe_from_address=io_data)[unsafe_offset=0]
    if n_bufs == 0:
        return 0
    var data_ptr = Pointer[Int, origin=ImmutAnyOrigin](unsafe_from_address=io_data + 16)[unsafe_offset=0]
    if data_ptr == 0:
        return 0
    _macos_au_pull_into_f32(ref_con, data_ptr, Int(in_number_frames))
    return 0


def _macos_au_hotplug_callback(
    in_object_id: UInt32,
    in_number_addresses: UInt32,
    in_addresses: Int,
    in_client_data: Int,
) abi("C") -> Int32:
    """CoreAudio `AudioObjectPropertyListenerProc`: atomically bumps `hotplug_gen` on device change."""
    _ = in_object_id
    _ = in_number_addresses
    _ = in_addresses
    if in_client_data != 0:
        _ = Pointer[Atomic[Int32], origin=MutAnyOrigin](
            unsafe_from_address=in_client_data + 8
        )[unsafe_offset=0].fetch_add(Int32(1))
    return 0


@fieldwise_init
struct MacOsAudioDeviceDesc(Copyable, Movable):
    """CoreAudio HAL output device descriptor from `AudioObjectGetPropertyData`."""
    var id: String
    var device_id: UInt32
    var name: String
    var description: String
    var is_default: Bool


def macos_parse_coreaudio_device_id(device_id: String) -> UInt32:
    """Parses `'coreaudio:<id>'` or `'<id>'` into a CoreAudio `AudioDeviceID` (0 for default/invalid)."""
    var raw = device_id
    if raw.startswith("coreaudio:"):
        var tail = String(raw[byte=10:])
        raw = tail^
    if raw.byte_length() == 0 or raw == "default":
        return UInt32(0)
    var b = raw.as_bytes()
    var val = UInt64(0)
    for i in range(len(b)):
        if b[i] < 48 or b[i] > 57:
            return UInt32(0)
        val = val * 10 + UInt64(b[i] - 48)
        if val > UInt64(0xFFFFFFFF):
            return UInt32(0)
    return UInt32(val)


def _macos_read_device_name(
    ca_fn_data: Int,
    cf_fn_get_cstr: Int,
    cf_fn_release: Int,
    did: UInt32,
) -> String:
    """Reads `kAudioObjectPropertyName` (`CFStringRef`) for a CoreAudio device via CoreFoundation."""
    comptime if CompilationTarget.is_macos():
        if ca_fn_data == 0 or cf_fn_get_cstr == 0:
            return String()
        comptime PropDataFn = def(UInt32, Int, UInt32, Int, Int, Int) thin abi("C") -> Int32
        comptime CfGetCStrFn = def(Int, Int, Int, UInt32) thin abi("C") -> UInt8
        comptime CfReleaseFn = def(Int) thin abi("C") -> None
        var addr_name = macos_pack_audio_object_property_address(
            K_AUDIO_OBJECT_PROPERTY_NAME,
            K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
            0,
        )
        var cf_str = 0
        var sz: UInt32 = 8
        var rc = Pointer(to=ca_fn_data).unsafe_bitcast[PropDataFn]()[unsafe_offset=0](
            did, Int(addr_name.unsafe_ptr()), 0, 0, Int(Pointer(to=sz)), Int(Pointer(to=cf_str))
        )
        _ = len(addr_name)
        if rc != 0 or cf_str == 0:
            return String()
        var buf = List[UInt8](length=256, fill=0)
        var ok = Pointer(to=cf_fn_get_cstr).unsafe_bitcast[CfGetCStrFn]()[unsafe_offset=0](
            cf_str, Int(buf.unsafe_ptr()), 256, K_CF_STRING_ENCODING_UTF8
        )
        if cf_fn_release != 0:
            Pointer(to=cf_fn_release).unsafe_bitcast[CfReleaseFn]()[unsafe_offset=0](cf_str)
        if ok == 0:
            return String()
        var out_b = List[UInt8]()
        for i in range(len(buf)):
            if buf[i] == 0:
                break
            out_b.append(buf[i])
        return String(unsafe_from_utf8=out_b)
    else:
        _ = ca_fn_data
        _ = cf_fn_get_cstr
        _ = cf_fn_release
        _ = did
        return String()


def enumerate_coreaudio_output_devices() -> List[MacOsAudioDeviceDesc]:
    """Enumerates CoreAudio output devices via `AudioObjectGetPropertyData` (with safe non-macOS default)."""
    var out = List[MacOsAudioDeviceDesc]()
    comptime if CompilationTarget.is_macos():
        var ca_lib = dl_open("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        var cf_lib = dl_open("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        if ca_lib != 0:
            var fn_size = dl_sym(ca_lib, "AudioObjectGetPropertyDataSize")
            var fn_data = dl_sym(ca_lib, "AudioObjectGetPropertyData")
            var fn_cf_cstr = dl_sym(cf_lib, "CFStringGetCString") if cf_lib != 0 else 0
            var fn_cf_rel = dl_sym(cf_lib, "CFRelease") if cf_lib != 0 else 0
            if fn_size != 0 and fn_data != 0:
                comptime PropSizeFn = def(UInt32, Int, UInt32, Int, Int) thin abi("C") -> Int32
                comptime PropDataFn = def(UInt32, Int, UInt32, Int, Int, Int) thin abi("C") -> Int32
                var addr_def = macos_pack_audio_object_property_address(
                    K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
                    K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
                    0,
                )
                var def_id: UInt32 = 0
                var def_sz: UInt32 = 4
                _ = Pointer(to=fn_data).unsafe_bitcast[PropDataFn]()[unsafe_offset=0](
                    K_AUDIO_OBJECT_SYSTEM_OBJECT,
                    Int(addr_def.unsafe_ptr()),
                    0,
                    0,
                    Int(Pointer(to=def_sz)),
                    Int(Pointer(to=def_id)),
                )
                _ = len(addr_def)
                var addr_devs = macos_pack_audio_object_property_address(
                    K_AUDIO_HARDWARE_PROPERTY_DEVICES,
                    K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
                    0,
                )
                var byte_sz: UInt32 = 0
                if Pointer(to=fn_size).unsafe_bitcast[PropSizeFn]()[unsafe_offset=0](
                    K_AUDIO_OBJECT_SYSTEM_OBJECT,
                    Int(addr_devs.unsafe_ptr()),
                    0,
                    0,
                    Int(Pointer(to=byte_sz)),
                ) == 0 and byte_sz >= 4:
                    var count = min(64, Int(byte_sz // 4))
                    var dev_ids = List[UInt32](length=count, fill=0)
                    var read_sz = UInt32(count * 4)
                    if Pointer(to=fn_data).unsafe_bitcast[PropDataFn]()[unsafe_offset=0](
                        K_AUDIO_OBJECT_SYSTEM_OBJECT,
                        Int(addr_devs.unsafe_ptr()),
                        0,
                        0,
                        Int(Pointer(to=read_sz)),
                        Int(dev_ids.unsafe_ptr()),
                    ) == 0:
                        var addr_streams = macos_pack_audio_object_property_address(
                            K_AUDIO_DEVICE_PROPERTY_STREAMS,
                            K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                            0,
                        )
                        for i in range(count):
                            var did = dev_ids[i]
                            var s_sz: UInt32 = 0
                            if Pointer(to=fn_size).unsafe_bitcast[PropSizeFn]()[unsafe_offset=0](
                                did, Int(addr_streams.unsafe_ptr()), 0, 0, Int(Pointer(to=s_sz))
                            ) == 0 and s_sz > 0:
                                var is_def = did == def_id
                                var tag = "coreaudio:default" if is_def else ("coreaudio:" + String(Int(did)))
                                var real_name = _macos_read_device_name(fn_data, fn_cf_cstr, fn_cf_rel, did)
                                var label = (
                                    real_name
                                    if real_name.byte_length() > 0
                                    else ("Default Output" if is_def else ("CoreAudio Device " + String(Int(did))))
                                )
                                out.append(MacOsAudioDeviceDesc(tag, did, label, "CoreAudio HALOutput Device", is_def))
                        _ = len(addr_streams)
                _ = len(addr_devs)
            _ = dl_close(ca_lib)
        if cf_lib != 0:
            _ = dl_close(cf_lib)
    if len(out) == 0:
        out.append(
            MacOsAudioDeviceDesc(
                "coreaudio:default",
                0,
                "Default Output",
                "CoreAudio AudioUnit Default Output",
                True,
            )
        )
    return out^


struct MacOsAudioUnitSink(AudioBackend):
    """Production Pure-Mojo CoreAudio `AudioUnit` (`HALOutput` / `DefaultOutput`) pull-sink
    implementing `AudioBackend` with non-`Copyable` RAII ownership (`#031`).

    - Lock-free SPSC Float32 stereo ring buffer pulled by `AURenderCallback`
    - `AudioComponentFindNext` / `AudioComponentInstanceNew` / `AudioUnitSetProperty`
    - `AudioObjectAddPropertyListener` default-output hotplug detection
    - Deterministic polyphonic voice + ambient drone mixer for `AudioBackend` callers
    """
    var sample_rate: Int
    var channels: Int
    var quantum_frames: Int
    var active_flag: Bool
    var toolbox_lib: Int
    var coreaudio_lib: Int
    var audio_unit: Int
    var ring_state_ptr: Int
    var hotplug_listener_registered: Bool
    var last_hotplug_gen: Int32
    var frames_written: UInt64
    var device_id: String
    var selected_hal_device_id: UInt32
    var uses_hal_output: Bool
    var buffer_frame_size_configured: Bool
    var mixed_blocks: Int
    var drone_level: Float32
    var drone_gain: Float32
    var drone_phase: Float64
    var voices: List[_MacSynthVoice]
    var voice_cursor: Int
    var mix_scratch_lr: List[Float32]

    def __init__(out self):
        self.sample_rate = MACOS_AUDIO_SAMPLE_RATE
        self.channels = 2
        self.quantum_frames = 256
        self.active_flag = False
        self.toolbox_lib = 0
        self.coreaudio_lib = 0
        self.audio_unit = 0
        self.ring_state_ptr = 0
        self.hotplug_listener_registered = False
        self.last_hotplug_gen = 0
        self.frames_written = 0
        self.device_id = "coreaudio:default"
        self.selected_hal_device_id = UInt32(0)
        self.uses_hal_output = False
        self.buffer_frame_size_configured = False
        self.mixed_blocks = 0
        self.drone_level = 0.0
        self.drone_gain = 0.0
        self.drone_phase = 0.0
        self.voices = List[_MacSynthVoice](length=MACOS_AUDIO_MAX_VOICES, fill=_MacSynthVoice())
        self.voice_cursor = 0
        self.mix_scratch_lr = List[Float32]()

    def __moveinit__(out self, deinit existing: Self):
        self.sample_rate = existing.sample_rate
        self.channels = existing.channels
        self.quantum_frames = existing.quantum_frames
        self.active_flag = existing.active_flag
        self.toolbox_lib = existing.toolbox_lib
        self.coreaudio_lib = existing.coreaudio_lib
        self.audio_unit = existing.audio_unit
        self.ring_state_ptr = existing.ring_state_ptr
        self.hotplug_listener_registered = existing.hotplug_listener_registered
        self.last_hotplug_gen = existing.last_hotplug_gen
        self.frames_written = existing.frames_written
        self.device_id = existing.device_id^
        self.selected_hal_device_id = existing.selected_hal_device_id
        self.uses_hal_output = existing.uses_hal_output
        self.buffer_frame_size_configured = existing.buffer_frame_size_configured
        self.mixed_blocks = existing.mixed_blocks
        self.drone_level = existing.drone_level
        self.drone_gain = existing.drone_gain
        self.drone_phase = existing.drone_phase
        self.voices = existing.voices^
        self.voice_cursor = existing.voice_cursor
        self.mix_scratch_lr = existing.mix_scratch_lr^
        existing.active_flag = False
        existing.toolbox_lib = 0
        existing.coreaudio_lib = 0
        existing.audio_unit = 0
        existing.ring_state_ptr = 0
        existing.hotplug_listener_registered = False
        existing.selected_hal_device_id = UInt32(0)
        existing.uses_hal_output = False
        existing.buffer_frame_size_configured = False

    def __deinit__(deinit self):
        self.close()

    def initialize(mut self) -> Bool:
        """`AudioBackend` lifecycle open: opens the CoreAudio `AudioUnit` pull-sink (`#031`)."""
        var dev = self.device_id.copy()
        return self.open(self.sample_rate, self.quantum_frames, dev)

    def trigger(mut self, clip_id: Int, pitch: Float32, gain: Float32):
        """`AudioBackend` polyphonic voice trigger with NaN/Inf guards."""
        var slot = self.voice_cursor % MACOS_AUDIO_MAX_VOICES
        self.voice_cursor += 1
        var base_hz = 196.0 + Float64(abs(clip_id) % 12) * 32.0
        var safe_pitch = Float64(pitch) if isfinite(pitch) else Float64(1.0)
        var p = max(Float64(0.25), min(Float64(4.0), safe_pitch))
        var safe_gain = gain if isfinite(gain) else Float32(0.0)
        self.voices[slot] = _MacSynthVoice(
            True,
            clip_id,
            0.0,
            base_hz * p,
            max(Float32(0.0), min(Float32(2.0), safe_gain)),
            0,
            self.sample_rate // 4,
        )

    def set_ambient_drone(mut self, level: Float32):
        """`AudioBackend` ambient drone level setter with NaN/Inf guard."""
        var safe_level = level if isfinite(level) else Float32(0.0)
        self.drone_level = max(Float32(0.0), min(Float32(1.0), safe_level))

    def mix_block(mut self, master_gain: Float32, frames: Int):
        """Renders `frames` interleaved Float32 stereo samples and pushes to the SPSC ring when connected."""
        var safe_mg = master_gain if isfinite(master_gain) else Float32(0.0)
        var mg = max(Float32(0.0), min(Float32(2.0), safe_mg))
        var count = max(1, min(MACOS_AU_RING_FRAMES, frames))
        if len(self.mix_scratch_lr) != count * 2:
            self.mix_scratch_lr = List[Float32](length=count * 2, fill=Float32(0.0))
        var two_pi = 6.283185307179586
        var inv_sr = 1.0 / Float64(max(8000, self.sample_rate))
        for f in range(count):
            var mix_l = Float32(0.0)
            var mix_r = Float32(0.0)
            self.drone_gain += (self.drone_level - self.drone_gain) * Float32(0.002)
            if self.drone_gain > Float32(1e-5):
                var d = Float32(sin(self.drone_phase * two_pi)) * self.drone_gain * Float32(0.22)
                mix_l += d
                mix_r += d * Float32(0.96)
                self.drone_phase += 55.0 * inv_sr
                if self.drone_phase >= 1.0:
                    self.drone_phase -= 1.0
            for v in range(MACOS_AUDIO_MAX_VOICES):
                if not self.voices[v].active:
                    continue
                var age = self.voices[v].age_samples
                var dur = max(1, self.voices[v].duration_samples)
                var env = Float32(1.0 - Float64(age) / Float64(dur))
                var sig = Float32(sin(self.voices[v].phase * two_pi)) * self.voices[v].gain * env * Float32(0.35)
                var pan = Float32(((self.voices[v].clip_id % 5) - 2)) * Float32(0.15)
                mix_l += sig * (Float32(1.0) - max(Float32(0.0), pan))
                mix_r += sig * (Float32(1.0) + min(Float32(0.0), pan))
                self.voices[v].phase += self.voices[v].freq_hz * inv_sr
                if self.voices[v].phase >= 1.0:
                    self.voices[v].phase -= 1.0
                self.voices[v].age_samples += 1
                if self.voices[v].age_samples >= dur:
                    self.voices[v].active = False
            self.mix_scratch_lr[f * 2] = soft_clip_tanh(mix_l * mg)
            self.mix_scratch_lr[f * 2 + 1] = soft_clip_tanh(mix_r * mg)
        self.mixed_blocks += 1
        if self.connected():
            var block_copy = self.mix_scratch_lr.copy()
            _ = self.write_float_frames(block_copy, count)

    def pump(mut self, master_gain: Float32):
        """`AudioBackend` per-frame audio pump: mixes one `quantum_frames` block into the AudioUnit sink."""
        self.mix_block(master_gain, self.quantum_frames)

    def last_mixed_slot(self) -> List[Int16]:
        """Returns the last mixed stereo block quantized to signed 16-bit PCM."""
        if self.mixed_blocks == 0 or len(self.mix_scratch_lr) == 0:
            return List[Int16]()
        var out = List[Int16](capacity=len(self.mix_scratch_lr))
        for i in range(len(self.mix_scratch_lr)):
            var s = max(Float32(-1.0), min(Float32(1.0), self.mix_scratch_lr[i]))
            out.append(Int16(Int(s * Float32(32767.0))))
        return out^

    def shutdown(mut self):
        """`AudioBackend` idempotent shutdown: stops & disposes the CoreAudio `AudioUnit`."""
        self.close()

    def connected(self) -> Bool:
        return self.active_flag and self.ring_state_ptr != 0

    def ensure_ring_allocated(mut self) -> Bool:
        if self.ring_state_ptr != 0:
            return True
        self.ring_state_ptr = external_call["calloc", Int](Int(1), Int(_MACOS_AU_RING_TOTAL_BYTES))
        return self.ring_state_ptr != 0

    def writable_frames(self) -> Int:
        """Returns free frames available in the lock-free SPSC ring without overwriting unread PCM."""
        if self.ring_state_ptr == 0:
            return 0
        var w_ptr = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.ring_state_ptr + 0)
        var r_ptr = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.ring_state_ptr + 4)
        var w = Int(w_ptr[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        var r = Int(r_ptr[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        return max(0, MACOS_AU_RING_FRAMES - (w - r))

    def push_quantum_gated(mut self, samples_lr: List[Float32], frames: Int) -> Int:
        """Atomically pushes a full quantum only when `writable_frames() >= frames` (zero partial drop).
        Detects CoreAudio default-output hotplug (`hotplug_changed()`), acknowledges `hotplug_gen`,
        and returns `-1` so `AudioRtEngine` drops and re-opens the new default CoreAudio device (`#031`)."""
        if self.hotplug_changed():
            self.acknowledge_hotplug()
            return -1
        var req = min(max(0, frames), len(samples_lr) // 2)
        if req <= 0 or self.writable_frames() < req:
            return 0
        return self.push_ring_frames(samples_lr, req)

    def push_ring_frames(mut self, samples_lr: List[Float32], frames: Int) -> Int:
        """Lock-free SPSC producer push into the heap-pinned ring buffer (testable on all platforms)."""
        if self.ring_state_ptr == 0:
            return -1
        var count = min(max(0, frames), len(samples_lr) // 2)
        if count <= 0:
            return 0
        var w_ptr = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.ring_state_ptr + 0)
        var r_ptr = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.ring_state_ptr + 4)
        var ring_f32 = Pointer[Float32, origin=MutAnyOrigin](
            unsafe_from_address=self.ring_state_ptr + _MACOS_AU_RING_HDR_BYTES
        )
        var w = Int(w_ptr[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
        var r = Int(r_ptr[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        var free_frames = MACOS_AU_RING_FRAMES - (w - r)
        if free_frames <= 0:
            return 0
        var put = min(count, free_frames)
        for f in range(put):
            var slot = ((w + f) & MACOS_AU_RING_MASK) * 2
            var l = samples_lr[f * 2]
            var rv = samples_lr[f * 2 + 1]
            ring_f32[unsafe_offset=slot] = max(Float32(-1.0), min(Float32(1.0), l)) if isfinite(l) else Float32(0.0)
            ring_f32[unsafe_offset=slot + 1] = max(Float32(-1.0), min(Float32(1.0), rv)) if isfinite(rv) else Float32(0.0)
        w_ptr[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(w + put))
        self.frames_written += UInt64(put)
        return put

    def pull_ring_frames(mut self, mut out_lr: List[Float32], frames: Int):
        """Pulls `frames` stereo Float32 samples via the exact same path as `_macos_au_render_callback`."""
        if self.ring_state_ptr == 0 or frames <= 0:
            return
        if len(out_lr) < frames * 2:
            out_lr.resize(frames * 2, Float32(0.0))
        _macos_au_pull_into_f32(self.ring_state_ptr, Int(out_lr.unsafe_ptr()), frames)

    def ring_underruns(self) -> Int:
        if self.ring_state_ptr == 0:
            return 0
        return Int(
            Pointer[Atomic[Int32], origin=MutAnyOrigin](
                unsafe_from_address=self.ring_state_ptr + 12
            )[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
        )

    def hotplug_changed(self) -> Bool:
        if self.ring_state_ptr == 0:
            return False
        var gen = Pointer[Atomic[Int32], origin=MutAnyOrigin](
            unsafe_from_address=self.ring_state_ptr + 8
        )[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
        return gen != self.last_hotplug_gen

    def acknowledge_hotplug(mut self):
        if self.ring_state_ptr != 0:
            self.last_hotplug_gen = Pointer[Atomic[Int32], origin=MutAnyOrigin](
                unsafe_from_address=self.ring_state_ptr + 8
            )[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()

    def open(mut self, sample_rate: Int = 48000, quantum_frames: Int = 256, device_id: String = "") -> Bool:
        self.close()
        self.sample_rate = max(8000, sample_rate)
        self.quantum_frames = max(64, quantum_frames)
        self.device_id = device_id if device_id.byte_length() > 0 else String("coreaudio:default")
        self.selected_hal_device_id = macos_parse_coreaudio_device_id(self.device_id)
        self.uses_hal_output = False
        self.buffer_frame_size_configured = False
        comptime if _IS_APPLE_AUDIO:
            self.toolbox_lib = dl_open("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox")
            self.coreaudio_lib = dl_open("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
            if self.toolbox_lib == 0:
                self.close()
                return False
            var fn_find = dl_sym(self.toolbox_lib, "AudioComponentFindNext")
            var fn_new = dl_sym(self.toolbox_lib, "AudioComponentInstanceNew")
            var fn_set_prop = dl_sym(self.toolbox_lib, "AudioUnitSetProperty")
            var fn_init = dl_sym(self.toolbox_lib, "AudioUnitInitialize")
            var fn_start = dl_sym(self.toolbox_lib, "AudioOutputUnitStart")
            if fn_find == 0 or fn_new == 0 or fn_set_prop == 0 or fn_init == 0 or fn_start == 0:
                self.close()
                return False
            if not self.ensure_ring_allocated():
                self.close()
                return False

            comptime FindFn = def(Int, Int) thin abi("C") -> Int
            # Prefer `kAudioUnitSubType_HALOutput` on macOS, else `DefaultOutput`, else iOS `RemoteIO`.
            var hal_desc = macos_pack_audio_component_desc(
                K_AUDIO_UNIT_TYPE_OUTPUT,
                K_AUDIO_UNIT_SUBTYPE_HAL_OUTPUT,
                K_AUDIO_UNIT_MANUFACTURER_APPLE,
            )
            var comp = Pointer(to=fn_find).unsafe_bitcast[FindFn]()[unsafe_offset=0](0, Int(hal_desc.unsafe_ptr()))
            _ = len(hal_desc)
            var using_hal = comp != 0
            if comp == 0:
                var def_desc = macos_pack_audio_component_desc(
                    K_AUDIO_UNIT_TYPE_OUTPUT,
                    K_AUDIO_UNIT_SUBTYPE_DEFAULT_OUTPUT,
                    K_AUDIO_UNIT_MANUFACTURER_APPLE,
                )
                comp = Pointer(to=fn_find).unsafe_bitcast[FindFn]()[unsafe_offset=0](0, Int(def_desc.unsafe_ptr()))
                _ = len(def_desc)
            if comp == 0:
                var rio_desc = macos_pack_audio_component_desc(
                    K_AUDIO_UNIT_TYPE_OUTPUT,
                    K_AUDIO_UNIT_SUBTYPE_REMOTE_IO,
                    K_AUDIO_UNIT_MANUFACTURER_APPLE,
                )
                comp = Pointer(to=fn_find).unsafe_bitcast[FindFn]()[unsafe_offset=0](0, Int(rio_desc.unsafe_ptr()))
                _ = len(rio_desc)
            if comp == 0:
                self.close()
                return False

            var unit = 0
            comptime NewFn = def(Int, Int) thin abi("C") -> Int32
            if Pointer(to=fn_new).unsafe_bitcast[NewFn]()[unsafe_offset=0](comp, Int(Pointer(to=unit))) != 0 or unit == 0:
                self.close()
                return False
            self.audio_unit = unit
            self.uses_hal_output = using_hal

            comptime SetPropFn = def(Int, UInt32, UInt32, UInt32, Int, UInt32) thin abi("C") -> Int32
            var target_dev = self.selected_hal_device_id
            if target_dev == UInt32(0) and self.coreaudio_lib != 0:
                var fn_ca_data = dl_sym(self.coreaudio_lib, "AudioObjectGetPropertyData")
                if fn_ca_data != 0:
                    comptime PropDataFn = def(UInt32, Int, UInt32, Int, Int, Int) thin abi("C") -> Int32
                    var addr_def = macos_pack_audio_object_property_address(
                        K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
                        K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
                        0,
                    )
                    var def_sz: UInt32 = 4
                    _ = Pointer(to=fn_ca_data).unsafe_bitcast[PropDataFn]()[unsafe_offset=0](
                        K_AUDIO_OBJECT_SYSTEM_OBJECT,
                        Int(addr_def.unsafe_ptr()),
                        0,
                        0,
                        Int(Pointer(to=def_sz)),
                        Int(Pointer(to=target_dev)),
                    )
                    _ = len(addr_def)
            if using_hal:
                var enable_out: UInt32 = 1
                var disable_in: UInt32 = 0
                _ = Pointer(to=fn_set_prop).unsafe_bitcast[SetPropFn]()[unsafe_offset=0](
                    self.audio_unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                    K_AUDIO_UNIT_SCOPE_OUTPUT,
                    0,
                    Int(Pointer(to=enable_out)),
                    UInt32(4),
                )
                _ = Pointer(to=fn_set_prop).unsafe_bitcast[SetPropFn]()[unsafe_offset=0](
                    self.audio_unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                    K_AUDIO_UNIT_SCOPE_INPUT,
                    1,
                    Int(Pointer(to=disable_in)),
                    UInt32(4),
                )
                if target_dev != UInt32(0):
                    if Pointer(to=fn_set_prop).unsafe_bitcast[SetPropFn]()[unsafe_offset=0](
                        self.audio_unit,
                        K_AUDIO_OUTPUT_UNIT_PROPERTY_CURRENT_DEVICE,
                        K_AUDIO_UNIT_SCOPE_GLOBAL,
                        0,
                        Int(Pointer(to=target_dev)),
                        UInt32(4),
                    ) != 0:
                        self.close()
                        return False
                    self.selected_hal_device_id = target_dev
            if target_dev != UInt32(0):
                # Align CoreAudio HAL callback quantum with the engine's mix block (#031).
                self.buffer_frame_size_configured = configure_coreaudio_buffer_frame_size(
                    target_dev, UInt32(self.quantum_frames)
                )

            var asbd = macos_pack_asbd(Float64(self.sample_rate), UInt32(self.channels), 32, True)
            if Pointer(to=fn_set_prop).unsafe_bitcast[SetPropFn]()[unsafe_offset=0](
                self.audio_unit,
                K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
                K_AUDIO_UNIT_SCOPE_INPUT,
                0,
                Int(asbd.unsafe_ptr()),
                UInt32(MACOS_ASBD_BYTES),
            ) != 0:
                _ = len(asbd)
                self.close()
                return False
            _ = len(asbd)

            comptime RenderCbFn = def(Int, Int, Int, UInt32, UInt32, Int) thin abi("C") -> Int32
            var cb: RenderCbFn = _macos_au_render_callback
            var cb_addr = UInt64(Pointer(to=cb).unsafe_bitcast[Int]()[unsafe_offset=0])
            var cb_struct = macos_pack_au_render_callback(cb_addr, UInt64(self.ring_state_ptr))
            if Pointer(to=fn_set_prop).unsafe_bitcast[SetPropFn]()[unsafe_offset=0](
                self.audio_unit,
                K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK,
                K_AUDIO_UNIT_SCOPE_INPUT,
                0,
                Int(cb_struct.unsafe_ptr()),
                UInt32(MACOS_AU_RENDER_CALLBACK_STRUCT_BYTES),
            ) != 0:
                _ = len(cb_struct)
                self.close()
                return False
            _ = len(cb_struct)

            comptime UnitOpFn = def(Int) thin abi("C") -> Int32
            if Pointer(to=fn_init).unsafe_bitcast[UnitOpFn]()[unsafe_offset=0](self.audio_unit) != 0:
                self.close()
                return False
            if Pointer(to=fn_start).unsafe_bitcast[UnitOpFn]()[unsafe_offset=0](self.audio_unit) != 0:
                self.close()
                return False

            # Register default-output hotplug listener on CoreAudio HAL
            if self.coreaudio_lib != 0:
                var fn_add_l = dl_sym(self.coreaudio_lib, "AudioObjectAddPropertyListener")
                if fn_add_l != 0:
                    comptime HotplugCbFn = def(UInt32, UInt32, Int, Int) thin abi("C") -> Int32
                    var hp_cb: HotplugCbFn = _macos_au_hotplug_callback
                    var hp_addr = Pointer(to=hp_cb).unsafe_bitcast[Int]()[unsafe_offset=0]
                    var prop_addr = macos_pack_audio_object_property_address(
                        K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
                        K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
                        0,
                    )
                    comptime AddListFn = def(UInt32, Int, Int, Int) thin abi("C") -> Int32
                    if Pointer(to=fn_add_l).unsafe_bitcast[AddListFn]()[unsafe_offset=0](
                        K_AUDIO_OBJECT_SYSTEM_OBJECT,
                        Int(prop_addr.unsafe_ptr()),
                        hp_addr,
                        self.ring_state_ptr,
                    ) == 0:
                        self.hotplug_listener_registered = True
                    _ = len(prop_addr)

            self.active_flag = True
            return True
        else:
            return False

    def write_float_frames(mut self, samples_lr: List[Float32], frames: Int) -> Int:
        if not self.connected():
            return -1
        if self.hotplug_changed():
            self.acknowledge_hotplug()
            return -1  # Trigger AudioRtEngine seamless device re-open
        return self.push_ring_frames(samples_lr, frames)

    def close(mut self):
        comptime if _IS_APPLE_AUDIO:
            if self.hotplug_listener_registered and self.coreaudio_lib != 0 and self.ring_state_ptr != 0:
                var fn_rem_l = dl_sym(self.coreaudio_lib, "AudioObjectRemovePropertyListener")
                if fn_rem_l != 0:
                    comptime HotplugCbFn = def(UInt32, UInt32, Int, Int) thin abi("C") -> Int32
                    var hp_cb: HotplugCbFn = _macos_au_hotplug_callback
                    var hp_addr = Pointer(to=hp_cb).unsafe_bitcast[Int]()[unsafe_offset=0]
                    var prop_addr = macos_pack_audio_object_property_address(
                        K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
                        K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
                        0,
                    )
                    comptime RemListFn = def(UInt32, Int, Int, Int) thin abi("C") -> Int32
                    _ = Pointer(to=fn_rem_l).unsafe_bitcast[RemListFn]()[unsafe_offset=0](
                        K_AUDIO_OBJECT_SYSTEM_OBJECT,
                        Int(prop_addr.unsafe_ptr()),
                        hp_addr,
                        self.ring_state_ptr,
                    )
                    _ = len(prop_addr)
            if self.audio_unit != 0 and self.toolbox_lib != 0:
                var fn_stop = dl_sym(self.toolbox_lib, "AudioOutputUnitStop")
                var fn_uninit = dl_sym(self.toolbox_lib, "AudioUnitUninitialize")
                var fn_disp = dl_sym(self.toolbox_lib, "AudioComponentInstanceDispose")
                comptime UnitOpFn = def(Int) thin abi("C") -> Int32
                if fn_stop != 0:
                    _ = Pointer(to=fn_stop).unsafe_bitcast[UnitOpFn]()[unsafe_offset=0](self.audio_unit)
                if fn_uninit != 0:
                    _ = Pointer(to=fn_uninit).unsafe_bitcast[UnitOpFn]()[unsafe_offset=0](self.audio_unit)
                if fn_disp != 0:
                    _ = Pointer(to=fn_disp).unsafe_bitcast[UnitOpFn]()[unsafe_offset=0](self.audio_unit)
            _ = dl_close(self.coreaudio_lib)
            _ = dl_close(self.toolbox_lib)
        if self.ring_state_ptr != 0:
            external_call["free", NoneType](self.ring_state_ptr)
            self.ring_state_ptr = 0
        self.active_flag = False
        self.hotplug_listener_registered = False
        self.last_hotplug_gen = 0
        self.toolbox_lib = 0
        self.coreaudio_lib = 0
        self.audio_unit = 0
        self.buffer_frame_size_configured = False
