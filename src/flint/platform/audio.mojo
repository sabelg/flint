"""Original WAV playback, CPU mixing, and direct Linux PCM output.

The decoder handles uncompressed RIFF/WAVE PCM without external codecs. Playback
uses the documented ALSA kernel interface directly; no audio client library is
loaded or linked. Failure to open or configure a device leaves the game silent.
"""
from std.atomic import Atomic, Ordering
from std.ffi import external_call, _Global
from std.math import floor, cos, sin, abs, isfinite, sqrt
from std.sys.info import CompilationTarget
from flint.core.math import Vec3
from flint.platform.dynlib import dl_close, dl_open, dl_sym
from flint.platform.os import read_bytes, close_fd, env_value
from flint.platform.pulse import PulseClient, PulseCaptureClient
from flint.platform.dsp import (
    StereoReverbFDN,
    compute_spatial_3d,
    equal_power_gains,
    soft_clip_tanh,
)


def wav_u16(data: List[UInt8], offset: Int) -> Int:
    if offset < 0 or offset + 2 > len(data):
        return 0
    return Int(data[offset]) | (Int(data[offset + 1]) << 8)


def wav_u32(data: List[UInt8], offset: Int) -> Int:
    if offset < 0 or offset + 4 > len(data):
        return 0
    return Int(data[offset]) | (Int(data[offset + 1]) << 8) | (Int(data[offset + 2]) << 16) | (Int(data[offset + 3]) << 24)


def audio_put32(mut data: List[UInt8], offset: Int, value: Int):
    var bits = UInt32(value)
    data[offset] = UInt8(bits & 255)
    data[offset + 1] = UInt8((bits >> 8) & 255)
    data[offset + 2] = UInt8((bits >> 16) & 255)
    data[offset + 3] = UInt8((bits >> 24) & 255)


def audio_put64(mut data: List[UInt8], offset: Int, value: UInt64):
    audio_put32(data, offset, Int(value & 0xFFFFFFFF))
    audio_put32(data, offset + 4, Int((value >> 32) & 0xFFFFFFFF))


def audio_i64(data: List[UInt8], offset: Int) -> Int:
    var value = UInt64(wav_u32(data, offset)) | (UInt64(wav_u32(data, offset + 4)) << 32)
    return Int(value)


def riff_tag(data: List[UInt8], offset: Int, a: UInt8, b: UInt8, c: UInt8, d: UInt8) -> Bool:
    return offset + 4 <= len(data) and data[offset] == a and data[offset + 1] == b and data[offset + 2] == c and data[offset + 3] == d


struct WavClip:
    var valid: Bool
    var channels: Int
    var sample_rate: Int
    var samples: List[Int16]

    def __init__(out self):
        self.valid = False
        self.channels = 0
        self.sample_rate = 0
        self.samples = List[Int16]()

    def frame_count(self) -> Int:
        if self.channels <= 0:
            return 0
        return len(self.samples) // self.channels


def decode_wav(data: List[UInt8]) -> WavClip:
    var clip = WavClip()
    if len(data) < 12 or not riff_tag(data, 0, 82, 73, 70, 70) or not riff_tag(data, 8, 87, 65, 86, 69):
        return clip^
    var declared_size = wav_u32(data, 4)
    if declared_size + 8 > len(data) or declared_size < 4:
        return clip^
    var encoding = 0
    var bits = 0
    var block_align = 0
    var payload = List[UInt8]()
    var offset = 12
    var limit = min(len(data), declared_size + 8)
    while offset + 8 <= limit:
        var chunk_size = wav_u32(data, offset + 4)
        var chunk_start = offset + 8
        if chunk_size > limit - chunk_start:
            return clip^
        if riff_tag(data, offset, 102, 109, 116, 32):
            if chunk_size < 16:
                return clip^
            encoding = wav_u16(data, chunk_start)
            clip.channels = wav_u16(data, chunk_start + 2)
            clip.sample_rate = wav_u32(data, chunk_start + 4)
            block_align = wav_u16(data, chunk_start + 12)
            bits = wav_u16(data, chunk_start + 14)
        elif riff_tag(data, offset, 100, 97, 116, 97):
            if len(payload) == 0:
                for index in range(chunk_size):
                    payload.append(data[chunk_start + index])
        offset = chunk_start + chunk_size + (chunk_size & 1)
    if encoding != 1 or clip.channels < 1 or clip.channels > 2 or clip.sample_rate < 1:
        return WavClip()
    if bits != 8 and bits != 16 and bits != 24 and bits != 32:
        return WavClip()
    var bytes_per_sample = bits // 8
    var expected_align = bytes_per_sample * clip.channels
    if block_align != expected_align or len(payload) < expected_align:
        return WavClip()
    var frames = len(payload) // expected_align
    if frames < 1 or frames > 100000000:
        return WavClip()
    clip.samples.reserve(frames * clip.channels)
    for frame in range(frames):
        for channel in range(clip.channels):
            var at = (frame * clip.channels + channel) * bytes_per_sample
            var sample: Int
            if bits == 8:
                sample = (Int(payload[at]) - 128) << 8
            elif bits == 16:
                sample = wav_u16(payload, at)
                if sample >= 32768:
                    sample -= 65536
            elif bits == 24:
                sample = Int(payload[at]) | (Int(payload[at + 1]) << 8) | (Int(payload[at + 2]) << 16)
                if sample >= 8388608:
                    sample -= 16777216
                sample >>= 8
            else:
                var unsigned = wav_u32(payload, at)
                sample = unsigned - 4294967296 if unsigned >= 2147483648 else unsigned
                sample >>= 16
            clip.samples.append(Int16(max(-32768, min(32767, sample))))
    clip.valid = True
    return clip^


def load_wav(path: String) -> WavClip:
    return decode_wav(read_bytes(path))


# ==============================================================================
# Direct Linux ALSA Kernel PCM Helpers (`/dev/snd/pcmC*D*p`, zero libasound)
# ==============================================================================

comptime SNDRV_PCM_IOCTL_HW_REFINE: UInt64 = 0xC2604110
comptime SNDRV_PCM_IOCTL_HW_PARAMS: UInt64 = 0xC2604111
comptime SNDRV_PCM_IOCTL_SW_PARAMS: UInt64 = 0xC0884113
comptime SNDRV_PCM_IOCTL_PREPARE: UInt64 = 0x4140
comptime SNDRV_PCM_IOCTL_DROP: UInt64 = 0x4143
comptime SNDRV_PCM_IOCTL_RESUME: UInt64 = 0x4147
comptime SNDRV_PCM_IOCTL_WRITEI_FRAMES: UInt64 = 0x40184150
comptime SNDRV_PCM_IOCTL_READI_FRAMES: UInt64 = 0x80184151

comptime SNDRV_PCM_FORMAT_S16_LE: Int = 2
comptime SNDRV_PCM_FORMAT_S32_LE: Int = 10

comptime _ALSA_FD_FMT_SLOTS: Int = 4096
comptime _ALSA_FD_FMT_KEY: StaticString = "FLINT_ALSA_FD_FMT"
comptime _ALSA_CONV_CHUNK_FRAMES: Int = 512


def _alsa_fd_fmt_on_exit(ptr: Int):
    if ptr != 0:
        external_call["free", NoneType](ptr)


def _init_alsa_fd_fmt_table() -> Int:
    var tbl = external_call["calloc", Int](Int(_ALSA_FD_FMT_SLOTS), Int(4))
    if tbl != 0:
        _ = external_call["__cxa_atexit", Int32](_alsa_fd_fmt_on_exit, tbl, Int(0))
    return tbl


comptime _ALSA_FD_FMT_GLOBAL = _Global["FLINT_ALSA_FD_FMT", _init_alsa_fd_fmt_table]


@always_inline
def _alsa_fd_fmt_table_addr() -> Int:
    var slot = external_call["KGEN_CompilerRT_GetGlobalOrNull", Int](
        Int(_ALSA_FD_FMT_KEY.unsafe_ptr()), _ALSA_FD_FMT_KEY.byte_length()
    )
    if slot == 0:
        return 0
    return Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=slot)[unsafe_offset=0]


@always_inline
def _alsa_fd_fmt_table_addr_or_create() -> Int:
    try:
        return _ALSA_FD_FMT_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
    except:
        return 0


def _alsa_set_fd_format(fd: Int, pcm_format: Int):
    if fd < 0 or fd >= _ALSA_FD_FMT_SLOTS:
        return
    var tbl = _alsa_fd_fmt_table_addr_or_create()
    if tbl == 0:
        return
    Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=tbl + fd * 4)[unsafe_offset=0].store[
        ordering=Ordering.RELEASE
    ](Int32(pcm_format))


def _alsa_clear_fd_format(fd: Int):
    if fd < 0 or fd >= _ALSA_FD_FMT_SLOTS:
        return
    var tbl = _alsa_fd_fmt_table_addr()
    if tbl == 0:
        return
    Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=tbl + fd * 4)[unsafe_offset=0].store[
        ordering=Ordering.RELEASE
    ](Int32(0))


def alsa_fd_format(fd: Int) -> Int:
    """Returns the negotiated ALSA PCM format (`SNDRV_PCM_FORMAT_S16_LE` or `SNDRV_PCM_FORMAT_S32_LE`) for `fd`."""
    if fd < 0 or fd >= _ALSA_FD_FMT_SLOTS:
        return SNDRV_PCM_FORMAT_S16_LE
    var tbl = _alsa_fd_fmt_table_addr()
    if tbl == 0:
        return SNDRV_PCM_FORMAT_S16_LE
    var v = Int(
        Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=tbl + fd * 4)[unsafe_offset=0].load[
            ordering=Ordering.ACQUIRE
        ]()
    )
    return v if v != 0 else SNDRV_PCM_FORMAT_S16_LE


@always_inline
def s16_to_s32_sample(sample: Int16) -> Int32:
    """Widens one signed 16-bit PCM sample to signed 32-bit little-endian PCM."""
    return Int32(UInt32(Int32(sample)) << 16)


@always_inline
def f32_to_s32_sample(sample: Float32) -> Int32:
    """Converts one normalized `[-1.0, 1.0]` Float32 sample to signed 32-bit PCM."""
    if not isfinite(sample):
        return Int32(0)
    var clamped = max(Float64(-1.0), min(Float64(1.0), Float64(sample)))
    return Int32(Int(clamped * Float64(2147483647.0)))


def convert_s16_to_s32(src_ptr: Int, dst_ptr: Int, sample_count: Int):
    """Converts `sample_count` interleaved `Int16` samples at `src_ptr` into `Int32` at `dst_ptr`."""
    if src_ptr == 0 or dst_ptr == 0 or sample_count <= 0:
        return
    var src = Pointer[Int16, origin=MutAnyOrigin](unsafe_from_address=src_ptr)
    var dst = Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=dst_ptr)
    for i in range(sample_count):
        dst[unsafe_offset=i] = s16_to_s32_sample(src[unsafe_offset=i])


def convert_f32_to_s32(src_ptr: Int, dst_ptr: Int, sample_count: Int):
    """Converts `sample_count` interleaved `Float32` samples at `src_ptr` into `Int32` at `dst_ptr`."""
    if src_ptr == 0 or dst_ptr == 0 or sample_count <= 0:
        return
    var src = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=src_ptr)
    var dst = Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=dst_ptr)
    for i in range(sample_count):
        dst[unsafe_offset=i] = f32_to_s32_sample(src[unsafe_offset=i])


def convert_f32_to_s16(src_ptr: Int, dst_ptr: Int, sample_count: Int):
    """Converts `sample_count` interleaved `Float32` samples at `src_ptr` into `Int16` at `dst_ptr`."""
    if src_ptr == 0 or dst_ptr == 0 or sample_count <= 0:
        return
    var src = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=src_ptr)
    var dst = Pointer[Int16, origin=MutAnyOrigin](unsafe_from_address=dst_ptr)
    for i in range(sample_count):
        var x = src[unsafe_offset=i]
        if not isfinite(x):
            dst[unsafe_offset=i] = Int16(0)
        else:
            var clamped = max(Float32(-1.0), min(Float32(1.0), x))
            dst[unsafe_offset=i] = Int16(Int(clamped * Float32(32767.0)))


def _alsa_try_hw_params(
    fd: Int,
    rate: Int,
    p_min: Int,
    p_max: Int,
    b_min: Int,
    b_max: Int,
    pcm_format: Int,
    mut out_period: Int,
    mut out_buffer: Int,
) -> Bool:
    """Attempts `HW_REFINE` + `HW_PARAMS` for stereo RW_INTERLEAVED with `pcm_format`."""
    var params = List[UInt8](length=608, fill=0)
    for interval in range(12):
        var at = 260 + interval * 12
        audio_put32(params, at, 0)
        audio_put32(params, at + 4, Int(0xFFFFFFFF))
    # RW interleaved (1 << 3), format mask (1 << pcm_format), standard subformat (1)
    audio_put32(params, 4, 1 << 3)
    audio_put32(params, 4 + 32, 1 << pcm_format)
    audio_put32(params, 4 + 64, 1)

    # Parameter 10: channels = 2
    var at_ch = 260 + (10 - 8) * 12
    audio_put32(params, at_ch, 2)
    audio_put32(params, at_ch + 4, 2)
    audio_put32(params, at_ch + 8, 4)
    # Parameter 11: sample rate = rate
    var at_sr = 260 + (11 - 8) * 12
    audio_put32(params, at_sr, rate)
    audio_put32(params, at_sr + 4, rate)
    audio_put32(params, at_sr + 8, 4)
    # Parameter 13: period_size in [p_min, p_max]
    var at_ps = 260 + (13 - 8) * 12
    audio_put32(params, at_ps, p_min)
    audio_put32(params, at_ps + 4, p_max)
    audio_put32(params, at_ps + 8, 4)
    # Parameter 17: buffer_size in [b_min, b_max]
    var at_bs = 260 + (17 - 8) * 12
    audio_put32(params, at_bs, b_min)
    audio_put32(params, at_bs + 4, b_max)
    audio_put32(params, at_bs + 8, 4)

    audio_put32(params, 512, 0x000FFFFF)
    if external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_HW_REFINE, params.unsafe_ptr()) != 0:
        return False
    if external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_HW_PARAMS, params.unsafe_ptr()) != 0:
        return False
    var pf = wav_u32(params, at_ps)
    var bf = wav_u32(params, at_bs)
    if pf < 64 or pf > 32768 or bf < pf:
        return False
    out_period = pf
    out_buffer = bf
    return True


def _alsa_configure_fd(fd: Int, rate: Int, preferred_period: Int, mut out_period: Int, mut out_buffer: Int) -> Bool:
    """Configures an open ALSA playback fd for stereo RW_INTERLEAVED at `rate` Hz,
    trying `S16_LE` first and falling back to `S32_LE` when hardware rejects `S16_LE`."""
    var p_min = max(64, preferred_period)
    var p_max = max(p_min, 1024)
    var b_min = p_min * 4
    var b_max = p_max * 4
    var pf = 0
    var bf = 0
    var negotiated_fmt = SNDRV_PCM_FORMAT_S16_LE
    if not _alsa_try_hw_params(fd, rate, p_min, p_max, b_min, b_max, SNDRV_PCM_FORMAT_S16_LE, pf, bf):
        negotiated_fmt = SNDRV_PCM_FORMAT_S32_LE
        if not _alsa_try_hw_params(fd, rate, p_min, p_max, b_min, b_max, SNDRV_PCM_FORMAT_S32_LE, pf, bf):
            _alsa_clear_fd_format(fd)
            return False

    var software = List[UInt8](length=136, fill=0)
    audio_put32(software, 4, 1)  # period_step
    audio_put64(software, 16, UInt64(pf))  # avail_min
    audio_put64(software, 24, 1)  # xfer_align
    audio_put64(software, 32, UInt64(pf))  # start_threshold
    audio_put64(software, 40, UInt64(bf))  # stop_threshold
    audio_put64(software, 64, UInt64(0x4000000000000000))  # boundary
    if external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_SW_PARAMS, software.unsafe_ptr()) != 0:
        _alsa_clear_fd_format(fd)
        return False
    var dummy = UInt8(0)
    if external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_PREPARE, Pointer(to=dummy)) != 0:
        _alsa_clear_fd_format(fd)
        return False
    _alsa_set_fd_format(fd, negotiated_fmt)
    out_period = pf
    out_buffer = bf
    return True


def alsa_open_pcm(rate: Int, preferred_period: Int, mut out_period: Int, mut out_buffer: Int) -> Int:
    """Opens and configures the first available Linux ALSA playback node (`/dev/snd/pcmC*D*p`),
    or returns `-1` when no hardware PCM device is available."""
    var requested = env_value("FLINT_AUDIO_DEVICE")
    if requested.byte_length() > 0:
        var owned = requested
        var fd = Int(external_call["openat", Int32](Int32(-100), owned.as_c_string_span(), Int32(1 | 2048 | 0x80000), Int32(0)))
        if fd >= 0:
            if _alsa_configure_fd(fd, rate, preferred_period, out_period, out_buffer):
                return fd
            close_fd(fd)
        return -1

    for card in range(4):
        for dev in range(4):
            var path = "/dev/snd/pcmC" + String(card) + "D" + String(dev) + "p"
            var fd = Int(external_call["openat", Int32](Int32(-100), path.as_c_string_span(), Int32(1 | 2048 | 0x80000), Int32(0)))
            if fd < 0:
                continue
            if _alsa_configure_fd(fd, rate, preferred_period, out_period, out_buffer):
                return fd
            close_fd(fd)
    return -1


def _alsa_write_raw_frames(fd: Int, buf_ptr: Int, frames: Int, mut xruns: Int) -> Int:
    """Submits one raw `SNDRV_PCM_IOCTL_WRITEI_FRAMES` write in the fd's negotiated format.
    Returns frames written (>0), 0 on EAGAIN/EPIPE/ESTRPIPE-recovered, or -1 on fatal error."""
    var transfer = Array[UInt64, 3](fill=0)
    transfer[1] = UInt64(buf_ptr)
    transfer[2] = UInt64(frames)
    var rc = external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_WRITEI_FRAMES, Pointer(to=transfer))
    var written = Int(transfer[0])
    if rc == 0 and written > 0:
        return min(frames, written)
    var err = Int(external_call["__errno_location", Pointer[Int32, origin=MutAnyOrigin]]()[unsafe_offset=0])
    if err == 11 or err == 4:  # EAGAIN / EINTR
        return 0
    if err == 32:  # EPIPE underrun -> prepare and retry
        xruns += 1
        _ = external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_PREPARE, Pointer(to=transfer))
        return 0
    if err == 86:  # ESTRPIPE suspend -> resume or re-prepare and retry cleanly
        xruns += 1
        var resume_rc = external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_RESUME, Pointer(to=transfer))
        if resume_rc != 0:
            var resume_err = Int(external_call["__errno_location", Pointer[Int32, origin=MutAnyOrigin]]()[unsafe_offset=0])
            if resume_err != 11 and resume_err != 4:
                _ = external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_PREPARE, Pointer(to=transfer))
        return 0
    return -1


def alsa_write_interleaved(fd: Int, pcm_ptr: Int, frames: Int, mut xruns: Int) -> Int:
    """Non-blocking `SNDRV_PCM_IOCTL_WRITEI_FRAMES` write for stereo interleaved `Int16` PCM.
    Automatically converts `S16_LE` -> `S32_LE` using a zero-alloc stack buffer when `S32_LE`
    was negotiated for `fd`.
    Returns frames written (>0), 0 on EAGAIN/EPIPE/ESTRPIPE-recovered, or -1 on fatal error."""
    if fd < 0 or pcm_ptr == 0 or frames <= 0:
        return -1
    if alsa_fd_format(fd) != SNDRV_PCM_FORMAT_S32_LE:
        return _alsa_write_raw_frames(fd, pcm_ptr, frames, xruns)
    var s32_chunk = Array[Int32, _ALSA_CONV_CHUNK_FRAMES * 2](fill=0)
    var total_written = 0
    while total_written < frames:
        var chunk = min(frames - total_written, _ALSA_CONV_CHUNK_FRAMES)
        var src_addr = pcm_ptr + total_written * 4
        var dst_addr = Int(Pointer(to=s32_chunk))
        convert_s16_to_s32(src_addr, dst_addr, chunk * 2)
        var rc = _alsa_write_raw_frames(fd, dst_addr, chunk, xruns)
        _ = s32_chunk[0]
        if rc > 0:
            total_written += rc
            if rc < chunk:
                break
        elif rc == 0:
            break
        else:
            return -1
    return total_written


def alsa_write_interleaved_f32(fd: Int, pcm_f32_ptr: Int, frames: Int, mut xruns: Int) -> Int:
    """Non-blocking `SNDRV_PCM_IOCTL_WRITEI_FRAMES` write for stereo interleaved `Float32` PCM.
    Converts directly to the fd's negotiated format (`S32_LE` or `S16_LE`) using a zero-alloc
    stack buffer.
    Returns frames written (>0), 0 on EAGAIN/EPIPE/ESTRPIPE-recovered, or -1 on fatal error."""
    if fd < 0 or pcm_f32_ptr == 0 or frames <= 0:
        return -1
    var total_written = 0
    if alsa_fd_format(fd) == SNDRV_PCM_FORMAT_S32_LE:
        var s32_chunk = Array[Int32, _ALSA_CONV_CHUNK_FRAMES * 2](fill=0)
        while total_written < frames:
            var chunk = min(frames - total_written, _ALSA_CONV_CHUNK_FRAMES)
            var src_addr = pcm_f32_ptr + total_written * 8
            var dst_addr = Int(Pointer(to=s32_chunk))
            convert_f32_to_s32(src_addr, dst_addr, chunk * 2)
            var rc = _alsa_write_raw_frames(fd, dst_addr, chunk, xruns)
            _ = s32_chunk[0]
            if rc > 0:
                total_written += rc
                if rc < chunk:
                    break
            elif rc == 0:
                break
            else:
                return -1
    else:
        var s16_chunk = Array[Int16, _ALSA_CONV_CHUNK_FRAMES * 2](fill=0)
        while total_written < frames:
            var chunk = min(frames - total_written, _ALSA_CONV_CHUNK_FRAMES)
            var src_addr = pcm_f32_ptr + total_written * 8
            var dst_addr = Int(Pointer(to=s16_chunk))
            convert_f32_to_s16(src_addr, dst_addr, chunk * 2)
            var rc = _alsa_write_raw_frames(fd, dst_addr, chunk, xruns)
            _ = s16_chunk[0]
            if rc > 0:
                total_written += rc
                if rc < chunk:
                    break
            elif rc == 0:
                break
            else:
                return -1
    return total_written


def alsa_close_pcm(fd: Int):
    if fd >= 0:
        _alsa_clear_fd_format(fd)
        var dummy = UInt8(0)
        _ = external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_DROP, Pointer(to=dummy))
        close_fd(fd)


def clip_sample(clip: WavClip, position: Float64, channel: Int, looping: Bool = False) -> Float32:
    var frames = clip.frame_count()
    if (
        not clip.valid
        or clip.channels <= 0
        or frames <= 0
        or len(clip.samples) < frames * clip.channels
        or not isfinite(position)
    ):
        return Float32(0.0)
    var source_channel = max(0, min(channel, clip.channels - 1))
    var base: Int
    var following: Int
    var fraction: Float32
    if looping:
        var f_f64 = Float64(frames)
        var wrapped = position - floor(position / f_f64) * f_f64
        if wrapped < 0.0:
            wrapped += f_f64
        if wrapped >= f_f64 or not isfinite(wrapped):
            wrapped = 0.0
        var fl = floor(wrapped)
        base = max(0, min(frames - 1, Int(fl)))
        following = (base + 1) % frames
        fraction = Float32(max(0.0, min(1.0, wrapped - fl)))
    else:
        var clamped = max(0.0, min(Float64(frames - 1), position))
        var fl = floor(clamped)
        base = max(0, min(frames - 1, Int(fl)))
        following = min(base + 1, frames - 1)
        fraction = Float32(max(0.0, min(1.0, clamped - fl)))
    var first = Float32(clip.samples[base * clip.channels + source_channel]) / 32768.0
    var second = Float32(clip.samples[following * clip.channels + source_channel]) / 32768.0
    return first + (second - first) * fraction


# Package 3.15: the mixer's buses. Each has its own volume from the options;
# the gain is applied while mixing, so a change reaches sounds already playing.
comptime BUS_EFFECTS: Int = 0
comptime BUS_SPEECH: Int = 1
comptime BUS_MUSIC: Int = 2
comptime BUS_COUNT: Int = 3

comptime AUDIO_CMD_NONE: Int = 0
comptime AUDIO_CMD_PLAY: Int = 1
comptime AUDIO_CMD_STOP: Int = 2
comptime AUDIO_CMD_SET_BUS: Int = 3
comptime AUDIO_CMD_SET_LISTENER: Int = 4


struct AudioCommand(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var sound_id: Int
    var bus: Int
    var volume: Float32
    var pitch: Float32
    var pan: Float32
    var pos_x: Float32
    var pos_y: Float32
    var pos_z: Float32

    def __init__(out self):
        self.kind = AUDIO_CMD_NONE
        self.sound_id = -1
        self.bus = 0
        self.volume = 1.0
        self.pitch = 1.0
        self.pan = 0.0
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.pos_z = 0.0

    def __init__(
        out self,
        kind: Int,
        sound_id: Int = -1,
        bus: Int = 0,
        volume: Float32 = 1.0,
        pitch: Float32 = 1.0,
        pan: Float32 = 0.0,
        pos_x: Float32 = 0.0,
        pos_y: Float32 = 0.0,
        pos_z: Float32 = 0.0,
    ):
        self.kind = kind
        self.sound_id = sound_id
        self.bus = bus
        self.volume = volume
        self.pitch = pitch
        self.pan = pan
        self.pos_x = pos_x
        self.pos_y = pos_y
        self.pos_z = pos_z


struct AudioSpscQueue(Movable):
    """Lock-free single-producer single-consumer ring buffer transferring
    audio commands from gameplay thread to dedicated audio mixing thread."""
    var capacity: Int
    var commands: List[AudioCommand]
    var _indices: List[Int64]

    def __init__(out self, capacity: Int = 1024):
        var cap = max(2, capacity)
        self.capacity = cap
        self.commands = List[AudioCommand]()
        for _ in range(cap):
            self.commands.append(AudioCommand())
        self._indices = List[Int64](length=2, fill=0)

    @always_inline
    def _head_ptr(self) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(self._indices.unsafe_ptr()))

    @always_inline
    def _tail_ptr(self) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(self._indices.unsafe_ptr()) + 8)

    @always_inline
    def is_empty(self) -> Bool:
        return self._head_ptr()[unsafe_offset=0].load() == self._tail_ptr()[unsafe_offset=0].load()

    @always_inline
    def is_full(self) -> Bool:
        var h = Int(self._head_ptr()[unsafe_offset=0].load())
        var t = Int(self._tail_ptr()[unsafe_offset=0].load())
        return ((h + 1) % self.capacity) == t

    @always_inline
    def readable_frames(self) -> Int:
        var h = Int(self._head_ptr()[unsafe_offset=0].load())
        var t = Int(self._tail_ptr()[unsafe_offset=0].load())
        return (h - t + self.capacity) % self.capacity

    @always_inline
    def writable_frames(self) -> Int:
        """Returns how many commands can be pushed before hitting ring backpressure."""
        return max(0, (self.capacity - 1) - self.readable_frames())

    def push(mut self, cmd: AudioCommand) -> Bool:
        var h = Int(self._head_ptr()[unsafe_offset=0].load())
        var t = Int(self._tail_ptr()[unsafe_offset=0].load())
        var next_head = (h + 1) % self.capacity
        if next_head == t:
            return False  # Queue full
        self.commands[h] = cmd
        self._head_ptr()[unsafe_offset=0].store(Int64(next_head))
        return True

    def pop(mut self, mut cmd: AudioCommand) -> Bool:
        var h = Int(self._head_ptr()[unsafe_offset=0].load())
        var t = Int(self._tail_ptr()[unsafe_offset=0].load())
        if h == t:
            return False  # Queue empty
        cmd = self.commands[t]
        self._tail_ptr()[unsafe_offset=0].store(Int64((t + 1) % self.capacity))
        return True

# Package 3.24: the low hum. The sonar ping (clip 3: a 501 Hz tone that rings
# for a second) read slowly, so it sounds near 100 Hz, from the middle of its
# ring, by two read heads half a loop apart, each under a raised-cosine
# window: the windows add up to one, so the loop has no seam to click at.
comptime DRONE_CLIP: Int = 3
comptime DRONE_START: Float32 = 0.12   # of the clip: after the ping's attack
comptime DRONE_SPAN: Float32 = 0.55    # of the clip: the part that is looped
comptime DRONE_PITCH: Float32 = 0.19   # at level 0; 501 Hz becomes about 95 Hz
comptime DRONE_PITCH_RISE: Float32 = 0.025  # more at level 1 (about a tone higher)
comptime DRONE_GAIN: Float32 = 0.60    # at level 1, before the effects bus
comptime DRONE_EASE_SECONDS: Float32 = 0.4
comptime DRONE_LOW_PASS: Float32 = 0.08  # one-pole coefficient: takes the ping's edge off


struct AudioVoice:
    var active: Bool
    var clip: Int
    var position: Float64
    var pitch: Float32
    var volume: Float32
    var pan: Float32
    var lpf_coeff: Float32
    var lp_l: Float32
    var lp_r: Float32
    var reverb_send: Float32
    var priority: Int
    var order: UInt64
    var bank: Int  # the 2.5 sound bank it plays for, or -1
    var bus: Int   # BUS_EFFECTS or BUS_SPEECH (package 3.15)
    var elevation: Float32  # V10 Binaural HRTF pinna elevation (-1..+1)
    var hull_conducted: Bool  # V10 True for internal airframe/cockpit vibration (bypasses vacuum exterior muffle)

    def __init__(out self):
        self.bus = BUS_EFFECTS
        self.active = False
        self.clip = -1
        self.position = 0
        self.pitch = 1
        self.volume = 1
        self.pan = 0.0
        self.lpf_coeff = 1.0
        self.lp_l = 0.0
        self.lp_r = 0.0
        self.reverb_send = 0.08
        self.priority = 0
        self.order = 0
        self.bank = -1
        self.elevation = 0.0
        self.hull_conducted = False


struct NativeAudio(Movable):
    var clips: List[WavClip]
    var voices: List[AudioVoice]
    var music: WavClip
    var music_loaded: Bool
    var music_position: Float64
    var music_pitch: Float32
    var music_volume: Float32
    var music_pitch_follow: Bool
    var fd: Int
    var ready: Bool
    var output_rate: Int
    var period_frames: Int
    var buffer_frames: Int
    var alsa_format: Int
    var pending: List[Int16]
    var alsa_s32_buf: List[Int32]
    var pulse: PulseClient
    var frames_submitted: UInt64
    var xruns: Int
    var last_error: String
    var next_order: UInt64
    var events_accepted: UInt64
    var events_dropped: UInt64
    var voices_stolen: UInt64
    var bank_limited: UInt64  # plays a bank's voice limit dropped (2.5)
    var bus_volume: List[Float32]  # per BUS_* (package 3.15)
    var mono: Bool                 # both channels carry (L+R)/2 (package 3.15)
    var output_name: String        # the sound server sink in use; empty: the default
    # Package 3.24: the low hum, a looping drone made from an existing clip.
    var drone_clip: Int            # which clip it is made from (DRONE_CLIP)
    var drone_level: Float32       # what the game asked for, 0 to 1
    var drone_gain: Float32        # the gain now, eased toward the level's
    var drone_phase: Float64       # where the first read head is in the loop, 0 to 1
    var drone_low: Float32         # the low-pass filter's state (L)
    var drone_low_r: Float32       # the low-pass filter's state (R)
    var reverb: StereoReverbFDN    # live 4x4 Householder FDN spatial reverb bus
    var reverb_enabled: Bool
    var speech_duck: Float32       # smooth sidechain auto-ducking multiplier while BUS_SPEECH is active
    var hrtf_enabled: Bool         # V10 Woodworth ITD interaural delay + head-shadow + pinna elevation cue
    var vacuum_mix: Float32        # V10 0.0 = atmosphere, 1.0 = orbital space vacuum muffling for external SFX
    var queue: AudioSpscQueue      # Lock-free SPSC command ring buffer
    var listener_pos: Vec3         # Listener position updated via AUDIO_CMD_SET_LISTENER
    var mix_buf: List[Float32]     # Reusable stereo mix scratch buffer (zero per-quantum alloc)
    var rev_send_buf: List[Float32]  # Reusable stereo reverb send buffer (zero per-quantum alloc)

    def __init__(out self):
        self.queue = AudioSpscQueue(1024)
        self.listener_pos = Vec3()
        self.mix_buf = List[Float32](length=4096 * 2, fill=0.0)
        self.rev_send_buf = List[Float32](length=4096 * 2, fill=0.0)
        self.drone_clip = DRONE_CLIP
        self.drone_level = 0
        self.drone_gain = 0
        self.drone_phase = 0
        self.drone_low = 0
        self.drone_low_r = 0
        self.reverb = StereoReverbFDN(feedback=0.74, damp=0.36)
        self.reverb_enabled = True
        self.speech_duck = 1.0
        self.hrtf_enabled = True
        self.vacuum_mix = 0.0
        self.bus_volume = List[Float32](length=BUS_COUNT, fill=1)
        self.mono = False
        self.output_name = String()
        self.clips = List[WavClip]()
        self.voices = List[AudioVoice]()
        for _ in range(32):
            self.voices.append(AudioVoice())
        self.music = WavClip()
        self.music_loaded = False
        self.music_position = 0
        self.music_pitch = 1
        self.music_volume = 0.24
        self.music_pitch_follow = True
        self.fd = -1
        self.ready = False
        self.output_rate = 48000
        self.period_frames = 1024
        self.buffer_frames = 4096
        self.alsa_format = SNDRV_PCM_FORMAT_S16_LE
        self.pending = List[Int16]()
        self.alsa_s32_buf = List[Int32]()
        self.pulse = PulseClient()
        self.frames_submitted = 0
        self.xruns = 0
        self.last_error = ""
        self.next_order = 1
        self.events_accepted = 0
        self.events_dropped = 0
        self.voices_stolen = 0
        self.bank_limited = 0

    def __moveinit__(out self, deinit existing: Self):
        self.clips = existing.clips^
        self.voices = existing.voices^
        self.music = existing.music^
        self.music_loaded = existing.music_loaded
        self.music_position = existing.music_position
        self.music_pitch = existing.music_pitch
        self.music_volume = existing.music_volume
        self.music_pitch_follow = existing.music_pitch_follow
        self.fd = existing.fd
        self.ready = existing.ready
        self.output_rate = existing.output_rate
        self.period_frames = existing.period_frames
        self.buffer_frames = existing.buffer_frames
        self.alsa_format = existing.alsa_format
        self.pending = existing.pending^
        self.alsa_s32_buf = existing.alsa_s32_buf^
        self.pulse = existing.pulse^
        self.frames_submitted = existing.frames_submitted
        self.xruns = existing.xruns
        self.last_error = existing.last_error^
        self.next_order = existing.next_order
        self.events_accepted = existing.events_accepted
        self.events_dropped = existing.events_dropped
        self.voices_stolen = existing.voices_stolen
        self.bank_limited = existing.bank_limited
        self.bus_volume = existing.bus_volume^
        self.mono = existing.mono
        self.output_name = existing.output_name^
        self.drone_clip = existing.drone_clip
        self.drone_level = existing.drone_level
        self.drone_gain = existing.drone_gain
        self.drone_phase = existing.drone_phase
        self.drone_low = existing.drone_low
        self.drone_low_r = existing.drone_low_r
        self.reverb = existing.reverb^
        self.reverb_enabled = existing.reverb_enabled
        self.speech_duck = existing.speech_duck
        self.hrtf_enabled = existing.hrtf_enabled
        self.vacuum_mix = existing.vacuum_mix
        self.queue = existing.queue^
        self.listener_pos = existing.listener_pos
        self.mix_buf = existing.mix_buf^
        self.rev_send_buf = existing.rev_send_buf^
        existing.fd = -1
        existing.ready = False
        existing.alsa_format = SNDRV_PCM_FORMAT_S16_LE

    def __deinit__(deinit self):
        self.close()

    def load_assets(mut self):
        var paths = [
            "assets/audio/punch.wav", "assets/audio/stone.wav", "assets/audio/collect.wav",
            "assets/audio/sonar.wav", "assets/audio/transform.wav", "assets/audio/explosion.wav",
            "assets/audio/hurt.wav", "assets/audio/jump.wav",
            # 8 splash, 9 crumble, 10 launch; 11 is intentionally empty so menu sounds keep ids 12-15.
            "assets/audio/splash.wav", "assets/audio/crumble.wav",
            "assets/audio/launch.wav", "",
            # 12-15: menu move, confirm, back, refused.
            "assets/audio/menu_move.wav", "assets/audio/menu_confirm.wav",
            "assets/audio/menu_back.wav", "assets/audio/menu_error.wav",
        ]
        self.clips.clear()
        for path in paths:
            self.clips.append(load_wav(path))
        self.music = load_wav("assets/audio/depth-theme.wav")
        self.music_loaded = self.music.valid
        self.music_position = 0

    def load_clips(mut self, paths: List[String]) -> Int:
        """Appends clips after the fixed sounds (package 2.5: the sound banks'
        variations) and returns the first one's index. A file that does not
        load stays an invalid clip, which plays as silence."""
        var first = len(self.clips)
        for path in paths:
            self.clips.append(load_wav(path))
        return first

    def send_command(mut self, cmd: AudioCommand) -> Bool:
        return self.queue.push(cmd)

    def process_commands(mut self):
        var cmd = AudioCommand()
        while self.queue.pop(cmd):
            if cmd.kind == AUDIO_CMD_PLAY:
                if cmd.sound_id >= 0 and cmd.sound_id < len(self.clips):
                    self.play_sound(cmd.sound_id, cmd.pitch, cmd.volume)
            elif cmd.kind == AUDIO_CMD_STOP:
                for i in range(len(self.voices)):
                    self.voices[i].active = False
            elif cmd.kind == AUDIO_CMD_SET_BUS:
                if cmd.bus >= 0 and cmd.bus < len(self.bus_volume):
                    var vol = cmd.volume if isfinite(cmd.volume) else Float32(0.0)
                    self.bus_volume[cmd.bus] = max(Float32(0.0), min(Float32(1.0), vol))
            elif cmd.kind == AUDIO_CMD_SET_LISTENER:
                if isfinite(cmd.pos_x) and isfinite(cmd.pos_y) and isfinite(cmd.pos_z):
                    self.listener_pos = Vec3(cmd.pos_x, cmd.pos_y, cmd.pos_z)

    def errno(self) -> Int:
        var pointer = external_call["__errno_location", Pointer[Int32, origin=MutAnyOrigin]]()
        return Int(pointer[unsafe_offset=0])

    def configure_device(mut self) -> Bool:
        # Try S16_LE first; fall back to S32_LE if rejected by modern HDA/USB DAC hardware.
        var pf = 0
        var bf = 0
        var negotiated_fmt = SNDRV_PCM_FORMAT_S16_LE
        if not _alsa_try_hw_params(self.fd, self.output_rate, 1024, 1024, 4096, 4096, SNDRV_PCM_FORMAT_S16_LE, pf, bf):
            negotiated_fmt = SNDRV_PCM_FORMAT_S32_LE
            if not _alsa_try_hw_params(self.fd, self.output_rate, 1024, 1024, 4096, 4096, SNDRV_PCM_FORMAT_S32_LE, pf, bf):
                self.last_error = "PCM HW_PARAMS errno " + String(self.errno())
                _alsa_clear_fd_format(self.fd)
                return False
        self.period_frames = pf
        self.buffer_frames = bf

        # Linux UAPI struct snd_pcm_sw_params, 136 bytes on 64-bit Linux.
        var software = List[UInt8](length=136, fill=0)
        audio_put32(software, 4, 1)  # period_step
        audio_put64(software, 16, UInt64(self.period_frames))  # avail_min
        audio_put64(software, 24, 1)  # obsolete xfer_align must be one
        audio_put64(software, 32, UInt64(self.period_frames))  # start_threshold
        audio_put64(software, 40, UInt64(self.buffer_frames))  # stop_threshold
        audio_put64(software, 64, UInt64(0x4000000000000000))  # boundary
        var result = external_call["ioctl", Int32](Int32(self.fd), SNDRV_PCM_IOCTL_SW_PARAMS, software.unsafe_ptr())
        if result != 0:
            self.last_error = "PCM SW_PARAMS errno " + String(self.errno())
            _alsa_clear_fd_format(self.fd)
            return False
        var dummy = UInt8(0)
        result = external_call["ioctl", Int32](Int32(self.fd), SNDRV_PCM_IOCTL_PREPARE, Pointer(to=dummy))
        if result != 0:
            self.last_error = "PCM PREPARE errno " + String(self.errno())
            _alsa_clear_fd_format(self.fd)
            return False
        self.alsa_format = negotiated_fmt
        _alsa_set_fd_format(self.fd, negotiated_fmt)
        return True

    def open_device(mut self, path: String) -> Bool:
        if self.fd >= 0:
            _alsa_clear_fd_format(self.fd)
            close_fd(self.fd)
        self.fd = -1
        self.ready = False
        self.alsa_format = SNDRV_PCM_FORMAT_S16_LE
        self.pending.clear()
        var owned = path
        self.fd = Int(external_call["openat", Int32](Int32(-100), owned.as_c_string_span(), Int32(1 | 2048), Int32(0)))
        if self.fd < 0:
            self.last_error = "cannot open " + path + " errno " + String(self.errno())
            return False
        if not self.configure_device():
            _alsa_clear_fd_format(self.fd)
            close_fd(self.fd)
            self.fd = -1
            return False
        self.ready = True
        self.last_error = ""
        return True

    def initialize(mut self) -> Bool:
        self.load_assets()
        var requested = env_value("FLINT_AUDIO_DEVICE")
        if requested.byte_length() > 0:
            return self.open_device(requested)
        # The desktop's sound server comes first: it shares the output with other
        # programs and follows the user's chosen device.
        self.period_frames = 1024
        if self.pulse.connect(self.output_rate, self.period_frames * 4):
            self.ready = True
            self.last_error = ""
            return True
        self.last_error = self.pulse.error
        for card in range(4):
            if self.open_device("/dev/snd/pcmC" + String(card) + "D0p"):
                return True
        return False

    def close(mut self):
        self.pulse.close()
        if self.fd >= 0:
            _alsa_clear_fd_format(self.fd)
            var unused = UInt8(0)
            _ = external_call["ioctl", Int32](Int32(self.fd), SNDRV_PCM_IOCTL_DROP, Pointer(to=unused))  # DROP
            close_fd(self.fd)
        self.fd = -1
        self.ready = False
        self.alsa_format = SNDRV_PCM_FORMAT_S16_LE
        self.pending.clear()
        self.alsa_s32_buf.clear()
        for index in range(len(self.voices)):
            self.voices[index].active = False

    def play_sound(mut self, sound_id: Int, pitch: Float32 = 1, volume: Float32 = 0.7, priority: Int = 1):
        self.play_voice(sound_id, pitch, volume, priority, -1, 0)

    def play_speech(mut self, sound_id: Int, pitch: Float32 = 1, volume: Float32 = 1, priority: Int = 2):
        """A clip on the speech bus (package 3.15; the narrator's voice, 3.28)."""
        self.play_voice(sound_id, pitch, volume, priority, -1, 0, BUS_SPEECH)

    def stop_speech(mut self):
        """Cleanly stops any currently playing voice on `BUS_SPEECH` so new tactical guidance never overlaps."""
        for index in range(len(self.voices)):
            if self.voices[index].active and self.voices[index].bus == BUS_SPEECH:
                self.voices[index].active = False

    def is_speech_playing(self) -> Bool:
        """True while any voice on `BUS_SPEECH` is actively playing."""
        for index in range(len(self.voices)):
            if self.voices[index].active and self.voices[index].bus == BUS_SPEECH:
                return True
        return False

    def speech_rms_level(self) -> Float32:
        """Returns real-time `[0.0, 1.0]` peak envelope at the active `BUS_SPEECH` read head for HUD voice oscilloscopes."""
        var best = Float32(0.0)
        for index in range(len(self.voices)):
            if not self.voices[index].active or self.voices[index].bus != BUS_SPEECH:
                continue
            var cid = self.voices[index].clip
            if cid < 0 or cid >= len(self.clips) or not self.clips[cid].valid:
                continue
            var pos = Int(floor(self.voices[index].position))
            var n_frames = self.clips[cid].frame_count()
            var ch = self.clips[cid].channels
            var span = min(256, max(0, n_frames - pos))
            var peak = Float32(0.0)
            for k in range(0, span, 4):
                var s = abs(Float32(self.clips[cid].samples[(pos + k) * ch]) / Float32(32768.0))
                if s > peak:
                    peak = s
            if peak > best:
                best = peak
        return min(Float32(1.0), best * Float32(1.35))

    def set_music_clip(
        mut self,
        var clip: WavClip,
        volume: Float32 = 0.24,
        pitch_follow: Bool = False,
    ):
        """Assigns an in-memory `WavClip` to the stereo looping `BUS_MUSIC` channel."""
        self.music = clip^
        self.music_loaded = self.music.valid
        self.music_position = 0
        self.music_pitch = 1.0
        var safe_vol = volume if isfinite(volume) else Float32(0.0)
        self.music_volume = max(Float32(0.0), min(Float32(1.0), safe_vol))
        self.music_pitch_follow = pitch_follow

    def set_bus_volumes(mut self, effects: Float32, speech: Float32, music: Float32):
        """The options' three volumes, each 0 to 1."""
        var e = effects if isfinite(effects) else Float32(0.0)
        var s = speech if isfinite(speech) else Float32(0.0)
        var m = music if isfinite(music) else Float32(0.0)
        self.bus_volume[BUS_EFFECTS] = max(Float32(0), min(Float32(1), e))
        self.bus_volume[BUS_SPEECH] = max(Float32(0), min(Float32(1), s))
        self.bus_volume[BUS_MUSIC] = max(Float32(0), min(Float32(1), m))

    def set_drone(mut self, level: Float32):
        """The low hum's level, 0 (silent) to 1 (package 3.24). The gain
        follows it over DRONE_EASE_SECONDS while mixing."""
        var safe_lvl = level if isfinite(level) else Float32(0.0)
        self.drone_level = max(Float32(0), min(Float32(1), safe_lvl))

    def mix_drone(mut self, mut mixed: List[Float32], count: Int):
        """Adds the stereo throttle-coupled turbine/ambient hum to a mixed block."""
        if self.drone_level <= 0 and self.drone_gain < 1.0e-5:
            self.drone_gain = 0
            self.drone_low = 0
            self.drone_low_r = 0
            return
        if self.drone_clip < 0 or self.drone_clip >= len(self.clips) or not self.clips[self.drone_clip].valid:
            return
        var frames = self.clips[self.drone_clip].frame_count()
        var start = Float64(Float32(frames) * DRONE_START)
        var span = Float64(Float32(frames) * DRONE_SPAN)
        if span < 16:
            return
        var pitch = DRONE_PITCH + DRONE_PITCH_RISE * self.drone_level
        var step = Float64(pitch) * Float64(self.clips[self.drone_clip].sample_rate) / Float64(self.output_rate) / span
        var ease = 1.0 / (DRONE_EASE_SECONDS * Float32(self.output_rate))
        var target = DRONE_GAIN * self.drone_level
        var lp_coeff = min(Float32(0.55), DRONE_LOW_PASS + self.drone_level * Float32(0.28))
        var bus = self.bus_volume[BUS_EFFECTS] * (Float32(0.45) + Float32(0.55) * self.speech_duck)
        var phase = self.drone_phase
        var gain = self.drone_gain
        var low_l = self.drone_low
        var low_r = self.drone_low_r
        for frame in range(count):
            var other = phase + 0.5
            if other >= 1:
                other -= 1
            var w = Float32(0.5 - 0.5 * cos(phase * 6.283185307179586))
            var al = clip_sample(self.clips[self.drone_clip], start + phase * span, 0)
            var bl = clip_sample(self.clips[self.drone_clip], start + other * span, 0)
            var ar = clip_sample(self.clips[self.drone_clip], start + phase * span, 1)
            var br = clip_sample(self.clips[self.drone_clip], start + other * span, 1)
            low_l += (al * w + bl * (1 - w) - low_l) * lp_coeff
            low_r += (ar * w + br * (1 - w) - low_r) * lp_coeff
            gain += (target - gain) * ease
            var g = gain * bus
            mixed[frame * 2] += low_l * g
            mixed[frame * 2 + 1] += low_r * g
            phase += step
            if phase >= 1:
                phase -= 1
        self.drone_phase = phase
        self.drone_gain = gain
        self.drone_low = low_l
        self.drone_low_r = low_r

    def set_mono(mut self, on: Bool):
        self.mono = on

    def list_outputs(mut self) -> List[String]:
        """The sound server's outputs by description, in its order (empty
        without a server). `output_names` gives the names to pass to
        `set_output`, in the same order."""
        var out = List[String]()
        for sink in self.pulse.list_sinks():
            out.append(sink.description)
        return out^

    def output_names(mut self) -> List[String]:
        var out = List[String]()
        for sink in self.pulse.list_sinks():
            out.append(sink.name)
        return out^

    def set_output(mut self, name: String) -> Bool:
        """Plays through the sink named `name` (empty: the default). Only the
        sound server path can choose; on failure it goes back to the default
        output and returns False."""
        if name == self.output_name and self.pulse.connected():
            return True
        if self.fd >= 0 and not self.pulse.connected():
            return name.byte_length() == 0  # a raw ALSA device has no choice
        self.pulse.close()
        self.pulse = PulseClient()
        self.pending.clear()
        if self.pulse.connect(self.output_rate, self.period_frames * 4, name):
            self.output_name = name
            self.ready = True
            self.last_error = ""
            return True
        var why = self.pulse.error
        self.pulse.close()
        self.pulse = PulseClient()
        self.output_name = String()
        self.ready = self.pulse.connect(self.output_rate, self.period_frames * 4)
        self.last_error = "output " + name + ": " + why
        return False

    def bank_voices(self, bank: Int) -> Int:
        var count = 0
        for index in range(len(self.voices)):
            if self.voices[index].active and self.voices[index].bank == bank:
                count += 1
        return count

    def set_hrtf(mut self, enabled: Bool):
        """Enable or disable V10 Binaural HRTF (Woodworth ITD sample delay + head-shadow + pinna elevation)."""
        self.hrtf_enabled = enabled

    def set_vacuum_acoustics(mut self, mix: Float32):
        """Set orbital vacuum acoustic muffling (0.0 = full atmosphere, 1.0 = deep space sub-bass conduction)."""
        var safe_mix = mix if isfinite(mix) else Float32(0.0)
        self.vacuum_mix = max(Float32(0.0), min(Float32(1.0), safe_mix))

    def play_voice(
        mut self,
        sound_id: Int,
        pitch: Float32,
        volume: Float32,
        priority: Int,
        bank: Int,
        limit: Int,
        bus: Int = BUS_EFFECTS,
        pan: Float32 = 0.0,
        lpf_coeff: Float32 = 1.0,
        reverb_send: Float32 = 0.08,
        elevation: Float32 = 0.0,
        hull_conducted: Bool = False,
    ):
        """Starts a clip. A bank play (bank >= 0) with `limit` of the bank's
        voices already sounding takes the bank's lowest-priority, oldest voice
        if that is of no higher priority, else it is dropped; otherwise a free
        voice, else the lowest-priority oldest voice of lower priority."""
        if sound_id < 0 or sound_id >= len(self.clips) or not self.clips[sound_id].valid:
            self.events_dropped += 1
            return
        var selected = -1
        if bank >= 0 and limit > 0 and self.bank_voices(bank) >= limit:
            var lowest = 2147483647
            var oldest = self.next_order
            for index in range(len(self.voices)):
                ref voice = self.voices[index]
                if not voice.active or voice.bank != bank:
                    continue
                if voice.priority < lowest or (voice.priority == lowest and voice.order < oldest):
                    lowest = voice.priority
                    oldest = voice.order
                    selected = index
            if selected < 0 or lowest > priority:
                self.events_dropped += 1
                self.bank_limited += 1
                return
            self.voices_stolen += 1
        if selected < 0:
            for index in range(len(self.voices)):
                if not self.voices[index].active:
                    selected = index
                    break
        if selected < 0:
            var lowest = 2147483647
            var oldest = self.next_order
            for index in range(len(self.voices)):
                if self.voices[index].priority < lowest or (self.voices[index].priority == lowest and self.voices[index].order < oldest):
                    lowest = self.voices[index].priority
                    oldest = self.voices[index].order
                    selected = index
            if lowest >= priority:
                self.events_dropped += 1
                return
            self.voices_stolen += 1
        var safe_pitch = pitch if isfinite(pitch) else Float32(1.0)
        var safe_vol = volume if isfinite(volume) else Float32(0.0)
        var safe_pan = pan if isfinite(pan) else Float32(0.0)
        var safe_lpf = lpf_coeff if isfinite(lpf_coeff) else Float32(1.0)
        var safe_rev = reverb_send if isfinite(reverb_send) else Float32(0.0)
        var safe_elev = elevation if isfinite(elevation) else Float32(0.0)
        self.voices[selected].active = True
        self.voices[selected].clip = sound_id
        self.voices[selected].position = 0
        self.voices[selected].pitch = max(Float32(0.25), min(Float32(4), safe_pitch))
        self.voices[selected].volume = max(Float32(0), min(Float32(1.25), safe_vol))
        self.voices[selected].pan = max(Float32(-1.0), min(Float32(1.0), safe_pan))
        self.voices[selected].lpf_coeff = max(Float32(0.04), min(Float32(1.0), safe_lpf))
        self.voices[selected].lp_l = 0.0
        self.voices[selected].lp_r = 0.0
        self.voices[selected].reverb_send = max(Float32(0.0), min(Float32(0.65), safe_rev))
        self.voices[selected].priority = priority
        self.voices[selected].order = self.next_order
        self.voices[selected].bank = bank
        self.voices[selected].bus = bus if bus == BUS_SPEECH else BUS_EFFECTS
        self.voices[selected].elevation = max(Float32(-1.0), min(Float32(1.0), safe_elev))
        self.voices[selected].hull_conducted = hull_conducted
        self.next_order += 1
        self.events_accepted += 1

    def play_spatial(
        mut self,
        sound_id: Int,
        pitch: Float32 = 1.0,
        volume: Float32 = 0.75,
        pan: Float32 = 0.0,
        lpf_coeff: Float32 = 1.0,
        reverb_send: Float32 = 0.14,
        priority: Int = 2,
        bank: Int = -1,
        limit: Int = 0,
        elevation: Float32 = 0.0,
        hull_conducted: Bool = False,
    ):
        self.play_voice(
            sound_id,
            pitch,
            volume,
            priority,
            bank,
            limit,
            BUS_EFFECTS,
            pan,
            lpf_coeff,
            reverb_send,
            elevation,
            hull_conducted,
        )

    def play_sound_3d(
        mut self,
        sound_id: Int,
        listener_pos: Vec3,
        listener_vel: Vec3,
        listener_right: Vec3,
        source_pos: Vec3,
        source_vel: Vec3 = Vec3(0.0, 0.0, 0.0),
        base_pitch: Float32 = 1.0,
        base_volume: Float32 = 0.85,
        ref_dist: Float32 = 24.0,
        max_dist: Float32 = 420.0,
        doppler_scale: Float32 = 0.65,
        priority: Int = 2,
        bank: Int = -1,
        limit: Int = 0,
        listener_up: Vec3 = Vec3(0.0, 1.0, 0.0),
        hull_conducted: Bool = False,
    ):
        """Plays a 3D spatialized sound with Binaural HRTF (ITD + pinna elevation), inverse-distance
        rolloff, radial-velocity Doppler pitch shift, HF air/vacuum absorption, and FDN reverb send."""
        var sp = compute_spatial_3d(
            listener_pos,
            listener_vel,
            listener_right,
            source_pos,
            source_vel,
            ref_dist,
            max_dist,
            doppler_scale,
        )
        var final_vol = base_volume * sp.gain
        if not isfinite(final_vol) or final_vol < Float32(0.012):
            return
        var rel = source_pos - listener_pos
        var dist = sqrt(rel.x * rel.x + rel.y * rel.y + rel.z * rel.z)
        var up_dot = rel.x * listener_up.x + rel.y * listener_up.y + rel.z * listener_up.z
        var elev_raw = up_dot / max(Float32(0.5), dist)
        var elev = max(Float32(-1.0), min(Float32(1.0), elev_raw)) if isfinite(elev_raw) else Float32(0.0)
        self.play_voice(
            sound_id,
            base_pitch * sp.doppler_pitch,
            final_vol,
            priority,
            bank,
            limit,
            BUS_EFFECTS,
            sp.pan,
            sp.lpf_coeff,
            sp.reverb_send,
            elev,
            hull_conducted,
        )

    def mix_stereo(mut self, frames: Int) -> List[Int16]:
        var count = max(0, min(32768, frames))
        var needed = count * 2
        if len(self.mix_buf) < needed:
            self.mix_buf.resize(needed, 0.0)
        if len(self.rev_send_buf) < needed:
            self.rev_send_buf.resize(needed, 0.0)
        if needed > 0:
            _ = external_call["memset", Int](Int(self.mix_buf.unsafe_ptr()), Int32(0), needed * 4)
            _ = external_call["memset", Int](Int(self.rev_send_buf.unsafe_ptr()), Int32(0), needed * 4)
        var has_rev_send = False
        var speech_active = self.is_speech_playing()
        var duck_goal = Float32(0.38) if speech_active else Float32(1.0)
        var duck_rate = Float32(0.0012) if speech_active else Float32(0.00018)
        if self.music_loaded:
            var position = self.music_position
            var step = Float64(self.music_pitch) * Float64(self.music.sample_rate) / Float64(self.output_rate)
            var music_frames = self.music.frame_count()
            var base_music_gain = self.music_volume * self.bus_volume[BUS_MUSIC]
            var duck = self.speech_duck
            for frame in range(count):
                duck += (duck_goal - duck) * duck_rate
                var music_gain = base_music_gain * duck
                for channel in range(2):
                    self.mix_buf[frame * 2 + channel] += clip_sample(self.music, position, channel, True) * music_gain
                position += step
                if position >= Float64(music_frames):
                    position -= Float64(music_frames)
            self.music_position = position
            self.speech_duck = duck
        else:
            for _ in range(count):
                self.speech_duck += (duck_goal - self.speech_duck) * duck_rate
        for voice_index in range(len(self.voices)):
            if not self.voices[voice_index].active:
                continue
            var clip_index = self.voices[voice_index].clip
            if clip_index < 0 or clip_index >= len(self.clips) or not self.clips[clip_index].valid:
                self.voices[voice_index].active = False
                continue
            var position = self.voices[voice_index].position
            var step = Float64(self.voices[voice_index].pitch) * Float64(self.clips[clip_index].sample_rate) / Float64(self.output_rate)
            var volume = self.voices[voice_index].volume * self.bus_volume[self.voices[voice_index].bus]
            var pan = self.voices[voice_index].pan
            var abs_pan = abs(pan)
            var elev = self.voices[voice_index].elevation
            var is_sfx = self.voices[voice_index].bus == BUS_EFFECTS
            var hull_cond = self.voices[voice_index].hull_conducted
            var vac = self.vacuum_mix if is_sfx else Float32(0.0)
            var vac_gain = Float32(1.0)
            var lpf = self.voices[voice_index].lpf_coeff
            if vac > Float32(0.005):
                if hull_cond:
                    # Internal airframe/cockpit vibration resonates cleanly with warm low-mid body
                    lpf = max(Float32(0.18), lpf * (Float32(1.0) - Float32(0.28) * vac))
                else:
                    # External space vacuum: air-borne HF vanishes, leaving deep shockwave sub-bass thump
                    lpf = max(Float32(0.032), lpf * (Float32(1.0) - Float32(0.88) * vac))
                    vac_gain = Float32(1.0) - Float32(0.56) * vac
            if elev < Float32(-0.05) and is_sfx:
                lpf = max(Float32(0.032), lpf * (Float32(1.0) + elev * Float32(0.24)))
            var ep = equal_power_gains(pan)
            var gain_l = ep[0] * Float32(1.41421356) * volume * vac_gain
            var gain_r = ep[1] * Float32(1.41421356) * volume * vac_gain
            var use_hrtf = self.hrtf_enabled and not self.mono and is_sfx and abs_pan > Float32(0.02)
            var itd_clip_frames = (
                Float64(abs_pan) * 0.00062 * Float64(self.voices[voice_index].pitch) * Float64(self.clips[clip_index].sample_rate)
                if use_hrtf
                else Float64(0.0)
            )
            var lpf_l = max(Float32(0.03), lpf * (Float32(1.0) - Float32(0.54) * pan)) if (use_hrtf and pan > Float32(0.0)) else lpf
            var lpf_r = max(Float32(0.03), lpf * (Float32(1.0) + Float32(0.54) * pan)) if (use_hrtf and pan < Float32(0.0)) else lpf
            var pinna_shelf = max(Float32(0.0), elev) * Float32(0.22) if (use_hrtf and vac < Float32(0.5)) else Float32(0.0)
            var lp_l = self.voices[voice_index].lp_l
            var lp_r = self.voices[voice_index].lp_r
            var rsend = (
                self.voices[voice_index].reverb_send * (Float32(1.0) - Float32(0.75) * vac)
                if is_sfx
                else Float32(0.03)
            )
            if rsend > Float32(0.005):
                has_rev_send = True
            var clip_ch = self.clips[clip_index].channels
            var clip_frames = self.clips[clip_index].frame_count()
            for frame in range(count):
                if position >= Float64(clip_frames):
                    break
                var pos_l = max(Float64(0.0), position - itd_clip_frames) if pan > Float32(0.02) else position
                var pos_r = max(Float64(0.0), position - itd_clip_frames) if pan < Float32(-0.02) else position
                var sl = clip_sample(self.clips[clip_index], pos_l, 0)
                var sr = clip_sample(self.clips[clip_index], pos_r, 0 if clip_ch == 1 else 1)
                # Fold opposite stereo energy slightly when panned hard so stereo SFX stay full
                if clip_ch == 2 and pan < Float32(-0.05):
                    sl += sr * (-pan) * Float32(0.35)
                elif clip_ch == 2 and pan > Float32(0.05):
                    sr += sl * pan * Float32(0.35)
                var raw_l = sl
                var raw_r = sr
                if lpf_l < Float32(0.995) or pinna_shelf > Float32(0.001):
                    lp_l += (sl - lp_l) * lpf_l
                    sl = lp_l + (raw_l - lp_l) * pinna_shelf
                if lpf_r < Float32(0.995) or pinna_shelf > Float32(0.001):
                    lp_r += (sr - lp_r) * lpf_r
                    sr = lp_r + (raw_r - lp_r) * pinna_shelf
                var out_l = sl * gain_l
                var out_r = sr * gain_r
                self.mix_buf[frame * 2] += out_l
                self.mix_buf[frame * 2 + 1] += out_r
                if rsend > Float32(0.005):
                    self.rev_send_buf[frame * 2] += out_l * rsend
                    self.rev_send_buf[frame * 2 + 1] += out_r * rsend
                position += step
            self.voices[voice_index].position = position
            self.voices[voice_index].lp_l = lp_l
            self.voices[voice_index].lp_r = lp_r
            if position >= Float64(clip_frames):
                self.voices[voice_index].active = False
        if self.reverb_enabled and has_rev_send:
            for frame in range(count):
                var wet = self.reverb.process_send(self.rev_send_buf[frame * 2], self.rev_send_buf[frame * 2 + 1])
                self.mix_buf[frame * 2] += wet[0]
                self.mix_buf[frame * 2 + 1] += wet[1]
        var drone_buf = self.mix_buf^
        self.mix_buf = List[Float32]()
        self.mix_drone(drone_buf, count)
        self.mix_buf = drone_buf^
        if self.mono:
            for frame in range(count):
                var both = (self.mix_buf[frame * 2] + self.mix_buf[frame * 2 + 1]) * 0.5
                self.mix_buf[frame * 2] = both
                self.mix_buf[frame * 2 + 1] = both
        var output = List[Int16](length=needed, fill=0)
        for index in range(needed):
            var x = self.mix_buf[index]
            if not isfinite(x):
                output[index] = Int16(0)
                continue
            # Transparent below 0.72, smooth Padé tanh studio soft-knee ceiling above 0.72
            var sample: Float32
            if x > Float32(0.72):
                sample = Float32(0.72) + Float32(0.28) * soft_clip_tanh((x - Float32(0.72)) * Float32(2.6))
            elif x < Float32(-0.72):
                sample = Float32(-0.72) + Float32(0.28) * soft_clip_tanh((x + Float32(0.72)) * Float32(2.6))
            else:
                sample = x
            if not isfinite(sample):
                output[index] = Int16(0)
                continue
            output[index] = Int16(Int(max(Float32(-1.0), min(Float32(1.0), sample)) * Float32(32767.0)))
        return output^

    def submit_pending(mut self):
        if not self.ready or len(self.pending) == 0:
            return
        var sample_count = len(self.pending)
        var frames = sample_count // 2
        var transfer = Array[UInt64, 3](fill=0)
        if self.alsa_format == SNDRV_PCM_FORMAT_S32_LE:
            if len(self.alsa_s32_buf) < sample_count:
                self.alsa_s32_buf.resize(sample_count, Int32(0))
            convert_s16_to_s32(Int(self.pending.unsafe_ptr()), Int(self.alsa_s32_buf.unsafe_ptr()), sample_count)
            transfer[1] = UInt64(Int(self.alsa_s32_buf.unsafe_ptr()))
        else:
            transfer[1] = UInt64(Int(self.pending.unsafe_ptr()))
        transfer[2] = UInt64(frames)
        var result = external_call["ioctl", Int32](Int32(self.fd), SNDRV_PCM_IOCTL_WRITEI_FRAMES, Pointer(to=transfer))
        var written = Int(transfer[0])
        if result == 0 and written > 0:
            var consumed = min(frames, written)
            self.frames_submitted += UInt64(consumed)
            if consumed == frames:
                self.pending.clear()
            else:
                var remaining = List[Int16]()
                remaining.reserve((frames - consumed) * 2)
                for index in range(consumed * 2, len(self.pending)):
                    remaining.append(self.pending[index])
                self.pending = remaining^
            return
        var error = self.errno()
        if error == 11 or error == 4:  # EAGAIN / EINTR: keep the exact mixed block for the next update.
            return
        if error == 32:  # EPIPE: recover from an underrun and resubmit later.
            self.xruns += 1
            _ = external_call["ioctl", Int32](Int32(self.fd), SNDRV_PCM_IOCTL_PREPARE, Pointer(to=transfer))
            return
        if error == 86:  # ESTRPIPE: recover from suspend via resume/prepare and resubmit later.
            self.xruns += 1
            var resume_rc = external_call["ioctl", Int32](Int32(self.fd), SNDRV_PCM_IOCTL_RESUME, Pointer(to=transfer))
            if resume_rc != 0:
                var resume_err = self.errno()
                if resume_err != 11 and resume_err != 4:
                    _ = external_call["ioctl", Int32](Int32(self.fd), SNDRV_PCM_IOCTL_PREPARE, Pointer(to=transfer))
            return
        self.last_error = "PCM WRITEI_FRAMES errno " + String(error)
        self.ready = False

    def update_pulse(mut self):
        """Mix exactly what the sound server asked for, one period at a time."""
        self.pulse.pump()
        if not self.pulse.connected():
            self.last_error = self.pulse.error
            self.ready = False
            return
        var block_bytes = self.period_frames * 4
        while self.pulse.requested_bytes >= block_bytes:
            if len(self.pending) == 0:
                self.pending = self.mix_stereo(self.period_frames)
            if not self.pulse.write_samples(self.pending):
                return
            self.frames_submitted += UInt64(self.period_frames)
            self.pending.clear()

    def update(mut self, intensity: Float32):
        if not self.ready:
            return
        var amount = max(Float32(0), min(Float32(1), intensity))
        if self.music_pitch_follow:
            self.music_pitch = 0.96 + amount * 0.10
            self.music_volume = 0.20 + amount * 0.10
        if self.pulse.connected():
            self.update_pulse()
            return
        if len(self.pending) == 0:
            self.pending = self.mix_stereo(self.period_frames)
        self.submit_pending()


# ==============================================================================
# Pure-Mojo OS Microphone Capture (PulseAudio / ALSA Capture / Headless Loopback)
# ==============================================================================

comptime CAPTURE_BACKEND_NONE: Int = 0
comptime CAPTURE_BACKEND_PULSE: Int = 1
comptime CAPTURE_BACKEND_ALSA: Int = 2
comptime CAPTURE_BACKEND_LOOPBACK: Int = 3
comptime CAPTURE_LOOPBACK_CAP: Int = 32768


def _alsa_try_capture_hw_params(
    fd: Int,
    rate: Int,
    channels: Int,
    p_min: Int,
    p_max: Int,
    b_min: Int,
    b_max: Int,
    pcm_format: Int,
    mut out_period: Int,
    mut out_buffer: Int,
) -> Bool:
    var params = List[UInt8](length=608, fill=0)
    for interval in range(12):
        var at = 260 + interval * 12
        audio_put32(params, at, 0)
        audio_put32(params, at + 4, Int(0xFFFFFFFF))
    audio_put32(params, 4, 1 << 3)              # RW_INTERLEAVED
    audio_put32(params, 4 + 32, 1 << pcm_format)
    audio_put32(params, 4 + 64, 1)              # standard subformat
    var at_ch = 260 + (10 - 8) * 12
    audio_put32(params, at_ch, channels)
    audio_put32(params, at_ch + 4, channels)
    audio_put32(params, at_ch + 8, 4)
    var at_sr = 260 + (11 - 8) * 12
    audio_put32(params, at_sr, rate)
    audio_put32(params, at_sr + 4, rate)
    audio_put32(params, at_sr + 8, 4)
    var at_ps = 260 + (13 - 8) * 12
    audio_put32(params, at_ps, p_min)
    audio_put32(params, at_ps + 4, p_max)
    audio_put32(params, at_ps + 8, 4)
    var at_bs = 260 + (17 - 8) * 12
    audio_put32(params, at_bs, b_min)
    audio_put32(params, at_bs + 4, b_max)
    audio_put32(params, at_bs + 8, 4)
    audio_put32(params, 512, 0x000FFFFF)
    if external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_HW_REFINE, params.unsafe_ptr()) != 0:
        return False
    if external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_HW_PARAMS, params.unsafe_ptr()) != 0:
        return False
    var pf = wav_u32(params, at_ps)
    var bf = wav_u32(params, at_bs)
    if pf < 64 or pf > 32768 or bf < pf:
        return False
    out_period = pf
    out_buffer = bf
    return True


def alsa_open_capture_pcm(
    rate: Int,
    channels: Int,
    preferred_period: Int,
    mut out_period: Int,
    mut out_buffer: Int,
) -> Int:
    """Opens the first available Linux ALSA capture node (`/dev/snd/pcmC*D*c`, zero libasound)."""
    var ch = max(1, min(2, channels))
    var p_min = max(64, preferred_period)
    var p_max = max(p_min, 1024)
    var b_min = p_min * 4
    var b_max = p_max * 4
    for card in range(4):
        for dev in range(4):
            var path = "/dev/snd/pcmC" + String(card) + "D" + String(dev) + "c"
            # O_RDONLY(0) | O_NONBLOCK(2048) | O_CLOEXEC(0x80000)
            var fd = Int(external_call["openat", Int32](Int32(-100), path.as_c_string_span(), Int32(2048 | 0x80000), Int32(0)))
            if fd < 0:
                continue
            var pf = 0
            var bf = 0
            if _alsa_try_capture_hw_params(fd, rate, ch, p_min, p_max, b_min, b_max, SNDRV_PCM_FORMAT_S16_LE, pf, bf):
                var sw = List[UInt8](length=136, fill=0)
                audio_put32(sw, 4, 1)
                audio_put64(sw, 16, UInt64(pf))
                audio_put64(sw, 24, 1)
                audio_put64(sw, 32, UInt64(1))
                audio_put64(sw, 40, UInt64(bf))
                audio_put64(sw, 64, UInt64(0x4000000000000000))
                var dummy = UInt8(0)
                if (
                    external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_SW_PARAMS, sw.unsafe_ptr()) == 0
                    and external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_PREPARE, Pointer(to=dummy)) == 0
                ):
                    out_period = pf
                    out_buffer = bf
                    return fd
            close_fd(fd)
    return -1


def alsa_read_interleaved(fd: Int, pcm_ptr: Int, frames: Int, mut xruns: Int) -> Int:
    """Non-blocking `SNDRV_PCM_IOCTL_READI_FRAMES` read for S16_LE capture PCM."""
    if fd < 0 or pcm_ptr == 0 or frames <= 0:
        return -1
    var transfer = Array[UInt64, 3](fill=0)
    transfer[1] = UInt64(pcm_ptr)
    transfer[2] = UInt64(frames)
    var rc = external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_READI_FRAMES, Pointer(to=transfer))
    var nread = Int(transfer[0])
    if rc == 0 and nread > 0:
        return min(frames, nread)
    var err = Int(external_call["__errno_location", Pointer[Int32, origin=MutAnyOrigin]]()[unsafe_offset=0])
    if err == 11 or err == 4:  # EAGAIN / EINTR
        return 0
    if err == 32:  # EPIPE overrun
        xruns += 1
        _ = external_call["ioctl", Int32](Int32(fd), SNDRV_PCM_IOCTL_PREPARE, Pointer(to=transfer))
        return 0
    return -1


struct AudioCaptureBackend(Movable):
    """Unified Pure-Mojo microphone capture interface (PulseAudio/PipeWire, ALSA capture, or headless loopback)."""

    var kind: Int
    var sample_rate: Int
    var channels: Int
    var frame_samples: Int
    var pulse: PulseCaptureClient
    var alsa_fd: Int
    var alsa_period: Int
    var alsa_buffer: Int
    var xruns: Int
    var loopback_ring: List[Int16]
    var lb_read: Int
    var lb_write: Int
    var lb_count: Int
    var alsa_scratch: List[Int16]
    var muted: Bool

    def __init__(out self, sample_rate: Int = 16000, channels: Int = 1, frame_samples: Int = 320):
        self.kind = CAPTURE_BACKEND_NONE
        self.sample_rate = max(8000, min(96000, sample_rate))
        self.channels = max(1, min(2, channels))
        self.frame_samples = max(64, min(4096, frame_samples))
        self.pulse = PulseCaptureClient()
        self.alsa_fd = -1
        self.alsa_period = 0
        self.alsa_buffer = 0
        self.xruns = 0
        self.loopback_ring = List[Int16](length=CAPTURE_LOOPBACK_CAP, fill=Int16(0))
        self.lb_read = 0
        self.lb_write = 0
        self.lb_count = 0
        self.alsa_scratch = List[Int16](length=4096, fill=Int16(0))
        self.muted = False

    def __deinit__(deinit self):
        self.close()

    def is_open(self) -> Bool:
        return self.kind != CAPTURE_BACKEND_NONE

    def close(mut self):
        if self.kind == CAPTURE_BACKEND_PULSE:
            self.pulse.close()
        if self.alsa_fd >= 0:
            close_fd(self.alsa_fd)
            self.alsa_fd = -1
        self.kind = CAPTURE_BACKEND_NONE
        self.lb_read = 0
        self.lb_write = 0
        self.lb_count = 0

    def open_system(mut self, rate: Int = 16000, channels: Int = 1, frame_samples: Int = 320, source: String = "") -> Bool:
        """Opens PulseAudio/PipeWire capture first, falling back to direct Linux ALSA capture."""
        self.close()
        self.sample_rate = max(8000, min(96000, rate))
        self.channels = max(1, min(2, channels))
        self.frame_samples = max(64, min(4096, frame_samples))
        if self.pulse.connect(self.sample_rate, self.channels, self.frame_samples, source):
            self.kind = CAPTURE_BACKEND_PULSE
            return True
        var pf = 0
        var bf = 0
        var fd = alsa_open_capture_pcm(self.sample_rate, self.channels, self.frame_samples, pf, bf)
        if fd >= 0:
            self.alsa_fd = fd
            self.alsa_period = pf
            self.alsa_buffer = bf
            self.kind = CAPTURE_BACKEND_ALSA
            return True
        return False

    def open_loopback(mut self, rate: Int = 16000, channels: Int = 1, frame_samples: Int = 320):
        """Opens a deterministic headless synthetic/loopback microphone ring for offline testing."""
        self.close()
        self.sample_rate = max(8000, min(96000, rate))
        self.channels = max(1, min(2, channels))
        self.frame_samples = max(64, min(4096, frame_samples))
        self.kind = CAPTURE_BACKEND_LOOPBACK

    def push_loopback_pcm(mut self, samples: List[Int16]):
        """Injects mono `Int16` microphone samples into the loopback capture ring."""
        for i in range(len(samples)):
            self.loopback_ring[self.lb_write] = samples[i]
            self.lb_write = (self.lb_write + 1) % CAPTURE_LOOPBACK_CAP
            if self.lb_count < CAPTURE_LOOPBACK_CAP:
                self.lb_count += 1
            else:
                self.lb_read = (self.lb_read + 1) % CAPTURE_LOOPBACK_CAP

    def push_loopback_sine(mut self, freq_hz: Float32, amplitude: Float32, num_samples: Int, phase0: Float32 = 0.0):
        """Generates a deterministic sine-wave speech test signal directly into the loopback ring."""
        var sr_f = Float32(max(1, self.sample_rate))
        var amp = max(Float32(0.0), min(Float32(1.0), amplitude))
        for i in range(max(0, num_samples)):
            var s = sin(Float32(6.2831853) * freq_hz * Float32(i) / sr_f + phase0) * amp
            var q = Int16(Int(max(Float32(-1.0), min(Float32(1.0), s)) * Float32(32767.0)))
            self.loopback_ring[self.lb_write] = q
            self.lb_write = (self.lb_write + 1) % CAPTURE_LOOPBACK_CAP
            if self.lb_count < CAPTURE_LOOPBACK_CAP:
                self.lb_count += 1
            else:
                self.lb_read = (self.lb_read + 1) % CAPTURE_LOOPBACK_CAP

    def available_samples(mut self) -> Int:
        if self.kind == CAPTURE_BACKEND_LOOPBACK:
            return self.lb_count
        if self.kind == CAPTURE_BACKEND_PULSE:
            self.pulse.pump()
            return self.pulse.available_samples()
        if self.kind == CAPTURE_BACKEND_ALSA:
            return self.frame_samples
        return 0

    def read_frame(mut self, mut out_pcm: List[Int16], count: Int = -1) -> Int:
        """Reads up to `count` mono `Int16` samples into `out_pcm` (zero-filled if muted)."""
        var want = self.frame_samples if count <= 0 else count
        out_pcm.clear()
        if self.kind == CAPTURE_BACKEND_NONE or want <= 0:
            return 0
        if self.kind == CAPTURE_BACKEND_LOOPBACK:
            var take = min(want, self.lb_count)
            for _ in range(take):
                var s = Int16(0) if self.muted else self.loopback_ring[self.lb_read]
                out_pcm.append(s)
                self.lb_read = (self.lb_read + 1) % CAPTURE_LOOPBACK_CAP
            self.lb_count -= take
            return take
        if self.kind == CAPTURE_BACKEND_PULSE:
            var got = self.pulse.read_samples(out_pcm, want)
            if self.muted:
                for i in range(len(out_pcm)):
                    out_pcm[i] = Int16(0)
            return got
        if self.kind == CAPTURE_BACKEND_ALSA and self.alsa_fd >= 0:
            var n_want = min(want, len(self.alsa_scratch) // max(1, self.channels))
            var got = alsa_read_interleaved(
                self.alsa_fd, Int(self.alsa_scratch.unsafe_ptr()), n_want, self.xruns
            )
            if got <= 0:
                return 0
            for i in range(got):
                var s = self.alsa_scratch[i * self.channels]
                out_pcm.append(Int16(0) if self.muted else s)
            return got
        return 0


# ==============================================================================
# Pure-Mojo Android AAudio (`libaaudio.so`, NDK API 26+) Output Backend
# ==============================================================================

comptime AAUDIO_OK: Int32 = 0
comptime AAUDIO_DIRECTION_OUTPUT: Int32 = 0
comptime AAUDIO_DIRECTION_INPUT: Int32 = 1
comptime AAUDIO_FORMAT_PCM_I16: Int32 = 1
comptime AAUDIO_FORMAT_PCM_FLOAT: Int32 = 2
comptime AAUDIO_SHARING_MODE_EXCLUSIVE: Int32 = 0
comptime AAUDIO_SHARING_MODE_SHARED: Int32 = 1
comptime AAUDIO_PERFORMANCE_MODE_NONE: Int32 = 10
comptime AAUDIO_PERFORMANCE_MODE_POWER_SAVING: Int32 = 11
comptime AAUDIO_PERFORMANCE_MODE_LOW_LATENCY: Int32 = 12
comptime AAUDIO_STREAM_STATE_UNINITIALIZED: Int32 = 0
comptime AAUDIO_STREAM_STATE_OPEN: Int32 = 2
comptime AAUDIO_STREAM_STATE_STARTED: Int32 = 4
comptime AAUDIO_STREAM_STATE_PAUSED: Int32 = 6
comptime AAUDIO_STREAM_STATE_STOPPED: Int32 = 10
comptime AAUDIO_STREAM_STATE_CLOSED: Int32 = 13


struct AAudioStreamBuilder(Movable):
    """Pure-Mojo `libaaudio.so` `AAudioStreamBuilder` wrapper (zero C/C++ glue)."""
    var lib: Int
    var builder_ptr: UInt64
    var direction: Int32
    var sample_rate: Int32
    var channel_count: Int32
    var pcm_format: Int32
    var sharing_mode: Int32
    var performance_mode: Int32
    var frames_per_burst: Int32
    var fn_create_builder: Int
    var fn_set_direction: Int
    var fn_set_sample_rate: Int
    var fn_set_channel_count: Int
    var fn_set_format: Int
    var fn_set_sharing_mode: Int
    var fn_set_perf_mode: Int
    var fn_set_frames_cb: Int
    var fn_open_stream: Int
    var fn_delete_builder: Int
    var last_error: String

    def __init__(out self):
        self.lib = 0
        self.builder_ptr = 0
        self.direction = AAUDIO_DIRECTION_OUTPUT
        self.sample_rate = 48000
        self.channel_count = 2
        self.pcm_format = AAUDIO_FORMAT_PCM_FLOAT
        self.sharing_mode = AAUDIO_SHARING_MODE_SHARED
        self.performance_mode = AAUDIO_PERFORMANCE_MODE_LOW_LATENCY
        self.frames_per_burst = 256
        self.fn_create_builder = 0
        self.fn_set_direction = 0
        self.fn_set_sample_rate = 0
        self.fn_set_channel_count = 0
        self.fn_set_format = 0
        self.fn_set_sharing_mode = 0
        self.fn_set_perf_mode = 0
        self.fn_set_frames_cb = 0
        self.fn_open_stream = 0
        self.fn_delete_builder = 0
        self.last_error = ""

    def __moveinit__(out self, deinit existing: Self):
        self.lib = existing.lib
        self.builder_ptr = existing.builder_ptr
        self.direction = existing.direction
        self.sample_rate = existing.sample_rate
        self.channel_count = existing.channel_count
        self.pcm_format = existing.pcm_format
        self.sharing_mode = existing.sharing_mode
        self.performance_mode = existing.performance_mode
        self.frames_per_burst = existing.frames_per_burst
        self.fn_create_builder = existing.fn_create_builder
        self.fn_set_direction = existing.fn_set_direction
        self.fn_set_sample_rate = existing.fn_set_sample_rate
        self.fn_set_channel_count = existing.fn_set_channel_count
        self.fn_set_format = existing.fn_set_format
        self.fn_set_sharing_mode = existing.fn_set_sharing_mode
        self.fn_set_perf_mode = existing.fn_set_perf_mode
        self.fn_set_frames_cb = existing.fn_set_frames_cb
        self.fn_open_stream = existing.fn_open_stream
        self.fn_delete_builder = existing.fn_delete_builder
        self.last_error = existing.last_error^
        existing.lib = 0
        existing.builder_ptr = 0

    def __deinit__(deinit self):
        self.destroy()

    def load_library(mut self) -> Bool:
        if self.lib != 0:
            return True
        comptime if CompilationTarget.is_linux():
            self.lib = dl_open("libaaudio.so")
            if self.lib == 0:
                self.last_error = "libaaudio.so unavailable"
                return False
            self.fn_create_builder = dl_sym(self.lib, "AAudio_createStreamBuilder")
            self.fn_set_direction = dl_sym(self.lib, "AAudioStreamBuilder_setDirection")
            self.fn_set_sample_rate = dl_sym(self.lib, "AAudioStreamBuilder_setSampleRate")
            self.fn_set_channel_count = dl_sym(self.lib, "AAudioStreamBuilder_setChannelCount")
            self.fn_set_format = dl_sym(self.lib, "AAudioStreamBuilder_setFormat")
            self.fn_set_sharing_mode = dl_sym(self.lib, "AAudioStreamBuilder_setSharingMode")
            self.fn_set_perf_mode = dl_sym(self.lib, "AAudioStreamBuilder_setPerformanceMode")
            self.fn_set_frames_cb = dl_sym(self.lib, "AAudioStreamBuilder_setFramesPerDataCallback")
            self.fn_open_stream = dl_sym(self.lib, "AAudioStreamBuilder_openStream")
            self.fn_delete_builder = dl_sym(self.lib, "AAudioStreamBuilder_delete")
            if self.fn_create_builder == 0 or self.fn_open_stream == 0 or self.fn_delete_builder == 0:
                self.last_error = "libaaudio.so missing required AAudioStreamBuilder symbols"
                _ = dl_close(self.lib)
                self.lib = 0
                return False
            return True
        else:
            self.last_error = "libaaudio.so only supported on Android/Linux"
            return False

    def create(mut self) -> Bool:
        if self.builder_ptr != 0:
            return True
        if not self.load_library():
            return False
        var out_ptr = UInt64(0)
        comptime CreateFn = def(Int) thin abi("C") -> Int32
        var rc = Pointer(to=self.fn_create_builder).unsafe_bitcast[CreateFn]()[unsafe_offset=0](
            Int(Pointer(to=out_ptr))
        )
        if rc != AAUDIO_OK or out_ptr == 0:
            self.last_error = "AAudio_createStreamBuilder failed (" + String(Int(rc)) + ")"
            return False
        self.builder_ptr = out_ptr
        self._apply_config()
        return True

    def _set_i32(self, fn_addr: Int, value: Int32):
        if self.builder_ptr == 0 or fn_addr == 0:
            return
        comptime SetI32Fn = def(UInt64, Int32) thin abi("C") -> None
        Pointer(to=fn_addr).unsafe_bitcast[SetI32Fn]()[unsafe_offset=0](self.builder_ptr, value)

    def _apply_config(self):
        self._set_i32(self.fn_set_direction, self.direction)
        self._set_i32(self.fn_set_sample_rate, self.sample_rate)
        self._set_i32(self.fn_set_channel_count, self.channel_count)
        self._set_i32(self.fn_set_format, self.pcm_format)
        self._set_i32(self.fn_set_sharing_mode, self.sharing_mode)
        self._set_i32(self.fn_set_perf_mode, self.performance_mode)
        if self.frames_per_burst > 0:
            self._set_i32(self.fn_set_frames_cb, self.frames_per_burst)

    def configure(
        mut self,
        sample_rate: Int = 48000,
        channel_count: Int = 2,
        pcm_format: Int32 = AAUDIO_FORMAT_PCM_FLOAT,
        sharing_mode: Int32 = AAUDIO_SHARING_MODE_SHARED,
        performance_mode: Int32 = AAUDIO_PERFORMANCE_MODE_LOW_LATENCY,
        frames_per_burst: Int = 256,
        direction: Int32 = AAUDIO_DIRECTION_OUTPUT,
    ):
        self.direction = direction
        self.sample_rate = Int32(max(8000, min(192000, sample_rate)))
        self.channel_count = Int32(max(1, min(8, channel_count)))
        self.pcm_format = pcm_format
        self.sharing_mode = sharing_mode
        self.performance_mode = performance_mode
        self.frames_per_burst = Int32(max(32, min(4096, frames_per_burst)))
        if self.builder_ptr != 0:
            self._apply_config()

    def open_stream(mut self) -> UInt64:
        if self.builder_ptr == 0 and not self.create():
            return UInt64(0)
        var stream_ptr = UInt64(0)
        comptime OpenFn = def(UInt64, Int) thin abi("C") -> Int32
        var rc = Pointer(to=self.fn_open_stream).unsafe_bitcast[OpenFn]()[unsafe_offset=0](
            self.builder_ptr, Int(Pointer(to=stream_ptr))
        )
        if rc != AAUDIO_OK or stream_ptr == 0:
            self.last_error = "AAudioStreamBuilder_openStream failed (" + String(Int(rc)) + ")"
            return UInt64(0)
        return stream_ptr

    def destroy(mut self):
        if self.builder_ptr != 0 and self.fn_delete_builder != 0:
            comptime DelFn = def(UInt64) thin abi("C") -> Int32
            _ = Pointer(to=self.fn_delete_builder).unsafe_bitcast[DelFn]()[unsafe_offset=0](self.builder_ptr)
        self.builder_ptr = 0
        if self.lib != 0:
            _ = dl_close(self.lib)
            self.lib = 0


struct AAudioBackend(Movable):
    """Pure-Mojo Android `libaaudio.so` low-latency PCM output backend."""
    var lib: Int
    var stream_ptr: UInt64
    var sample_rate: Int
    var channels: Int
    var pcm_format: Int32
    var frames_per_burst: Int
    var paused: Bool
    var active_flag: Bool
    var frames_written: UInt64
    var fn_request_start: Int
    var fn_request_pause: Int
    var fn_request_flush: Int
    var fn_request_stop: Int
    var fn_close: Int
    var fn_write: Int
    var fn_get_sample_rate: Int
    var fn_get_channels: Int
    var fn_get_burst: Int
    var fn_get_xruns: Int
    var fn_get_state: Int
    var last_error: String

    def __init__(out self):
        self.lib = 0
        self.stream_ptr = 0
        self.sample_rate = 48000
        self.channels = 2
        self.pcm_format = AAUDIO_FORMAT_PCM_FLOAT
        self.frames_per_burst = 256
        self.paused = False
        self.active_flag = False
        self.frames_written = 0
        self.fn_request_start = 0
        self.fn_request_pause = 0
        self.fn_request_flush = 0
        self.fn_request_stop = 0
        self.fn_close = 0
        self.fn_write = 0
        self.fn_get_sample_rate = 0
        self.fn_get_channels = 0
        self.fn_get_burst = 0
        self.fn_get_xruns = 0
        self.fn_get_state = 0
        self.last_error = ""

    def __moveinit__(out self, deinit existing: Self):
        self.lib = existing.lib
        self.stream_ptr = existing.stream_ptr
        self.sample_rate = existing.sample_rate
        self.channels = existing.channels
        self.pcm_format = existing.pcm_format
        self.frames_per_burst = existing.frames_per_burst
        self.paused = existing.paused
        self.active_flag = existing.active_flag
        self.frames_written = existing.frames_written
        self.fn_request_start = existing.fn_request_start
        self.fn_request_pause = existing.fn_request_pause
        self.fn_request_flush = existing.fn_request_flush
        self.fn_request_stop = existing.fn_request_stop
        self.fn_close = existing.fn_close
        self.fn_write = existing.fn_write
        self.fn_get_sample_rate = existing.fn_get_sample_rate
        self.fn_get_channels = existing.fn_get_channels
        self.fn_get_burst = existing.fn_get_burst
        self.fn_get_xruns = existing.fn_get_xruns
        self.fn_get_state = existing.fn_get_state
        self.last_error = existing.last_error^
        existing.lib = 0
        existing.stream_ptr = 0
        existing.active_flag = False

    def __deinit__(deinit self):
        self.close()

    def is_open(self) -> Bool:
        return self.active_flag and self.stream_ptr != 0

    def open(
        mut self,
        sample_rate: Int = 48000,
        channels: Int = 2,
        frames_per_burst: Int = 256,
        use_float: Bool = True,
        exclusive: Bool = False,
    ) -> Bool:
        self.close()
        var builder = AAudioStreamBuilder()
        var fmt = AAUDIO_FORMAT_PCM_FLOAT if use_float else AAUDIO_FORMAT_PCM_I16
        var share = AAUDIO_SHARING_MODE_EXCLUSIVE if exclusive else AAUDIO_SHARING_MODE_SHARED
        builder.configure(
            sample_rate=sample_rate,
            channel_count=channels,
            pcm_format=fmt,
            sharing_mode=share,
            performance_mode=AAUDIO_PERFORMANCE_MODE_LOW_LATENCY,
            frames_per_burst=frames_per_burst,
        )
        var st = builder.open_stream()
        if st == 0:
            self.last_error = builder.last_error
            builder.destroy()
            return False
        comptime if CompilationTarget.is_linux():
            self.lib = dl_open("libaaudio.so")
        builder.destroy()
        if self.lib == 0:
            self.last_error = "libaaudio.so handle unavailable after open"
            return False
        self.stream_ptr = st
        self.fn_request_start = dl_sym(self.lib, "AAudioStream_requestStart")
        self.fn_request_pause = dl_sym(self.lib, "AAudioStream_requestPause")
        self.fn_request_flush = dl_sym(self.lib, "AAudioStream_requestFlush")
        self.fn_request_stop = dl_sym(self.lib, "AAudioStream_requestStop")
        self.fn_close = dl_sym(self.lib, "AAudioStream_close")
        self.fn_write = dl_sym(self.lib, "AAudioStream_write")
        self.fn_get_sample_rate = dl_sym(self.lib, "AAudioStream_getSampleRate")
        self.fn_get_channels = dl_sym(self.lib, "AAudioStream_getChannelCount")
        self.fn_get_burst = dl_sym(self.lib, "AAudioStream_getFramesPerBurst")
        self.fn_get_xruns = dl_sym(self.lib, "AAudioStream_getXRunCount")
        self.fn_get_state = dl_sym(self.lib, "AAudioStream_getState")
        comptime GetI32Fn = def(UInt64) thin abi("C") -> Int32
        if self.fn_get_sample_rate != 0:
            var sr = Int(Pointer(to=self.fn_get_sample_rate).unsafe_bitcast[GetI32Fn]()[unsafe_offset=0](self.stream_ptr))
            if sr > 0:
                self.sample_rate = sr
        else:
            self.sample_rate = sample_rate
        if self.fn_get_channels != 0:
            var ch = Int(Pointer(to=self.fn_get_channels).unsafe_bitcast[GetI32Fn]()[unsafe_offset=0](self.stream_ptr))
            if ch > 0:
                self.channels = ch
        else:
            self.channels = channels
        if self.fn_get_burst != 0:
            var bp = Int(Pointer(to=self.fn_get_burst).unsafe_bitcast[GetI32Fn]()[unsafe_offset=0](self.stream_ptr))
            if bp > 0:
                self.frames_per_burst = bp
        else:
            self.frames_per_burst = frames_per_burst
        self.pcm_format = fmt
        self.paused = False
        self.active_flag = True
        return self.start()

    def _call_stream_op(self, fn_addr: Int) -> Bool:
        if self.stream_ptr == 0 or fn_addr == 0:
            return False
        comptime OpFn = def(UInt64) thin abi("C") -> Int32
        return Pointer(to=fn_addr).unsafe_bitcast[OpFn]()[unsafe_offset=0](self.stream_ptr) == AAUDIO_OK

    def start(mut self) -> Bool:
        if self._call_stream_op(self.fn_request_start):
            self.paused = False
            return True
        return False

    def pause(mut self) -> Bool:
        self.paused = True
        var ok = self._call_stream_op(self.fn_request_pause)
        _ = self._call_stream_op(self.fn_request_flush)
        return ok

    def resume(mut self) -> Bool:
        return self.start()

    def write_pcm_f32(mut self, samples: List[Float32], frames: Int, timeout_ns: Int64 = 10_000_000) -> Int:
        if not self.is_open() or self.fn_write == 0 or frames <= 0 or len(samples) < frames * self.channels:
            return -1
        comptime WriteFn = def(UInt64, Int, Int32, Int64) thin abi("C") -> Int32
        var rc = Int(
            Pointer(to=self.fn_write).unsafe_bitcast[WriteFn]()[unsafe_offset=0](
                self.stream_ptr, Int(samples.unsafe_ptr()), Int32(frames), timeout_ns
            )
        )
        _ = len(samples)
        if rc > 0:
            self.frames_written += UInt64(rc)
        return rc

    def write_pcm_i16(mut self, samples: List[Int16], frames: Int, timeout_ns: Int64 = 10_000_000) -> Int:
        if not self.is_open() or self.fn_write == 0 or frames <= 0 or len(samples) < frames * self.channels:
            return -1
        comptime WriteFn = def(UInt64, Int, Int32, Int64) thin abi("C") -> Int32
        var rc = Int(
            Pointer(to=self.fn_write).unsafe_bitcast[WriteFn]()[unsafe_offset=0](
                self.stream_ptr, Int(samples.unsafe_ptr()), Int32(frames), timeout_ns
            )
        )
        _ = len(samples)
        if rc > 0:
            self.frames_written += UInt64(rc)
        return rc

    def xrun_count(self) -> Int:
        if self.stream_ptr == 0 or self.fn_get_xruns == 0:
            return 0
        comptime GetI32Fn = def(UInt64) thin abi("C") -> Int32
        return max(0, Int(Pointer(to=self.fn_get_xruns).unsafe_bitcast[GetI32Fn]()[unsafe_offset=0](self.stream_ptr)))

    def stream_state(self) -> Int32:
        if self.stream_ptr == 0 or self.fn_get_state == 0:
            return AAUDIO_STREAM_STATE_CLOSED
        comptime GetI32Fn = def(UInt64) thin abi("C") -> Int32
        return Pointer(to=self.fn_get_state).unsafe_bitcast[GetI32Fn]()[unsafe_offset=0](self.stream_ptr)

    def close(mut self):
        if self.stream_ptr != 0:
            _ = self._call_stream_op(self.fn_request_stop)
            _ = self._call_stream_op(self.fn_close)
            self.stream_ptr = 0
        if self.lib != 0:
            _ = dl_close(self.lib)
            self.lib = 0
        self.active_flag = False
        self.paused = False


# ==============================================================================
# Pure-Mojo Darwin iOS `AVAudioSession` Lifecycle & Category Hooks
# ==============================================================================

comptime AV_AUDIO_SESSION_CATEGORY_AMBIENT: String = "AVAudioSessionCategoryAmbient"
comptime AV_AUDIO_SESSION_CATEGORY_SOLO_AMBIENT: String = "AVAudioSessionCategorySoloAmbient"
comptime AV_AUDIO_SESSION_CATEGORY_PLAYBACK: String = "AVAudioSessionCategoryPlayback"
comptime AV_AUDIO_SESSION_CATEGORY_PLAY_AND_RECORD: String = "AVAudioSessionCategoryPlayAndRecord"

comptime AV_AUDIO_SESSION_OPTION_MIX_WITH_OTHERS: Int = 1
comptime AV_AUDIO_SESSION_OPTION_DUCK_OTHERS: Int = 2
comptime AV_AUDIO_SESSION_SET_ACTIVE_NOTIFY_OTHERS: Int = 1


def _darwin_objc_sel(fn_sel_reg: Int, name: String) -> Int:
    var owned = name
    comptime SelFn = def(Int) thin abi("C") -> Int
    var s = Pointer(to=fn_sel_reg).unsafe_bitcast[SelFn]()[unsafe_offset=0](
        Int(owned.as_c_string_span().ptr())
    )
    _ = owned.byte_length()
    return s


def _darwin_objc_cls(fn_get_cls: Int, name: String) -> UInt64:
    var owned = name
    comptime ClsFn = def(Int) thin abi("C") -> UInt64
    var c = Pointer(to=fn_get_cls).unsafe_bitcast[ClsFn]()[unsafe_offset=0](
        Int(owned.as_c_string_span().ptr())
    )
    _ = owned.byte_length()
    return c


def configure_ios_audio_session(
    category: String = AV_AUDIO_SESSION_CATEGORY_PLAYBACK,
    options: Int = AV_AUDIO_SESSION_OPTION_MIX_WITH_OTHERS,
    preferred_sample_rate: Float64 = 48000.0,
    preferred_io_buffer_sec: Float64 = 0.005333,
) -> Bool:
    """Configures Darwin iOS `AVAudioSession.sharedInstance` category, options, sample rate & I/O buffer duration.
    Returns `False` gracefully on non-iOS hosts where `AVAudioSession` is absent."""
    comptime if CompilationTarget.is_macos():
        var objc = dl_open("/usr/lib/libobjc.A.dylib")
        if objc == 0:
            return False
        var avfaudio = dl_open("/System/Library/Frameworks/AVFAudio.framework/AVFAudio")
        if avfaudio == 0:
            avfaudio = dl_open("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
        var fn_cls = dl_sym(objc, "objc_getClass")
        var fn_sel = dl_sym(objc, "sel_registerName")
        var fn_msg = dl_sym(objc, "objc_msgSend")
        var ok = False
        if fn_cls != 0 and fn_sel != 0 and fn_msg != 0:
            var av_cls = _darwin_objc_cls(fn_cls, "AVAudioSession")
            var ns_cls = _darwin_objc_cls(fn_cls, "NSString")
            if av_cls != 0 and ns_cls != 0:
                comptime Msg0Fn = def(UInt64, Int) thin abi("C") -> UInt64
                var session = Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](
                    av_cls, _darwin_objc_sel(fn_sel, "sharedInstance")
                )
                if session != 0:
                    var cat_owned = category
                    comptime StrFn = def(UInt64, Int, Int) thin abi("C") -> UInt64
                    var ns_cat = Pointer(to=fn_msg).unsafe_bitcast[StrFn]()[unsafe_offset=0](
                        ns_cls,
                        _darwin_objc_sel(fn_sel, "stringWithUTF8String:"),
                        Int(cat_owned.as_c_string_span().ptr()),
                    )
                    _ = cat_owned.byte_length()
                    var err_out = UInt64(0)
                    if ns_cat != 0:
                        comptime SetCatFn = def(UInt64, Int, UInt64, UInt64, Int) thin abi("C") -> UInt8
                        ok = Pointer(to=fn_msg).unsafe_bitcast[SetCatFn]()[unsafe_offset=0](
                            session,
                            _darwin_objc_sel(fn_sel, "setCategory:withOptions:error:"),
                            ns_cat,
                            UInt64(max(0, options)),
                            Int(Pointer(to=err_out)),
                        ) != UInt8(0)
                    comptime SetF64ErrFn = def(UInt64, Int, Float64, Int) thin abi("C") -> UInt8
                    if preferred_sample_rate >= Float64(8000.0):
                        _ = Pointer(to=fn_msg).unsafe_bitcast[SetF64ErrFn]()[unsafe_offset=0](
                            session,
                            _darwin_objc_sel(fn_sel, "setPreferredSampleRate:error:"),
                            preferred_sample_rate,
                            Int(Pointer(to=err_out)),
                        )
                    if preferred_io_buffer_sec > Float64(0.0):
                        _ = Pointer(to=fn_msg).unsafe_bitcast[SetF64ErrFn]()[unsafe_offset=0](
                            session,
                            _darwin_objc_sel(fn_sel, "setPreferredIOBufferDuration:error:"),
                            preferred_io_buffer_sec,
                            Int(Pointer(to=err_out)),
                        )
        if avfaudio != 0:
            _ = dl_close(avfaudio)
        _ = dl_close(objc)
        return ok
    else:
        _ = category
        _ = options
        _ = preferred_sample_rate
        _ = preferred_io_buffer_sec
        return False


def set_audio_session_active(active: Bool, notify_others_on_deactivation: Bool = True) -> Bool:
    """Activates or deactivates Darwin iOS `AVAudioSession.sharedInstance` on lifecycle pause/resume."""
    comptime if CompilationTarget.is_macos():
        var objc = dl_open("/usr/lib/libobjc.A.dylib")
        if objc == 0:
            return False
        var avfaudio = dl_open("/System/Library/Frameworks/AVFAudio.framework/AVFAudio")
        if avfaudio == 0:
            avfaudio = dl_open("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
        var fn_cls = dl_sym(objc, "objc_getClass")
        var fn_sel = dl_sym(objc, "sel_registerName")
        var fn_msg = dl_sym(objc, "objc_msgSend")
        var ok = False
        if fn_cls != 0 and fn_sel != 0 and fn_msg != 0:
            var av_cls = _darwin_objc_cls(fn_cls, "AVAudioSession")
            if av_cls != 0:
                comptime Msg0Fn = def(UInt64, Int) thin abi("C") -> UInt64
                var session = Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](
                    av_cls, _darwin_objc_sel(fn_sel, "sharedInstance")
                )
                if session != 0:
                    var err_out = UInt64(0)
                    var opts = UInt64(AV_AUDIO_SESSION_SET_ACTIVE_NOTIFY_OTHERS) if (not active and notify_others_on_deactivation) else UInt64(0)
                    comptime SetActFn = def(UInt64, Int, UInt8, UInt64, Int) thin abi("C") -> UInt8
                    ok = Pointer(to=fn_msg).unsafe_bitcast[SetActFn]()[unsafe_offset=0](
                        session,
                        _darwin_objc_sel(fn_sel, "setActive:withOptions:error:"),
                        UInt8(1) if active else UInt8(0),
                        opts,
                        Int(Pointer(to=err_out)),
                    ) != UInt8(0)
        if avfaudio != 0:
            _ = dl_close(avfaudio)
        _ = dl_close(objc)
        return ok
    else:
        _ = active
        _ = notify_others_on_deactivation
        return False


# ==============================================================================
# CoreAudio Output Buffer Frame Size & SPSC Ring Backpressure Gating
# ==============================================================================

comptime K_AUDIO_DEVICE_PROPERTY_BUFFER_FRAME_SIZE: UInt32 = 0x6673697A  # 'fsiz'
comptime K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT: UInt32 = 0x6F757470       # 'outp'
comptime K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN: UInt32 = 0


def configure_coreaudio_buffer_frame_size(device_id: UInt32, buffer_frames: UInt32) -> Bool:
    """Sets `kAudioDevicePropertyBufferFrameSize` (`'fsiz'`) on a macOS CoreAudio output device
    via `AudioObjectSetPropertyData` so the HAL callback quantum matches the engine's mix block.
    Returns `False` gracefully on non-macOS hosts or when `device_id == 0`."""
    if device_id == UInt32(0) or buffer_frames < UInt32(32) or buffer_frames > UInt32(8192):
        return False
    comptime if CompilationTarget.is_macos():
        var ca = dl_open("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        if ca == 0:
            return False
        var fn_set = dl_sym(ca, "AudioObjectSetPropertyData")
        var ok = False
        if fn_set != 0:
            var addr = Array[UInt32, 3](fill=UInt32(0))
            addr[0] = K_AUDIO_DEVICE_PROPERTY_BUFFER_FRAME_SIZE
            addr[1] = K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT
            addr[2] = K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN
            var frames_val = buffer_frames
            comptime SetPropFn = def(UInt32, Int, UInt32, Int, UInt32, Int) thin abi("C") -> Int32
            var status = Pointer(to=fn_set).unsafe_bitcast[SetPropFn]()[unsafe_offset=0](
                device_id,
                Int(Pointer(to=addr)),
                UInt32(0),
                0,
                UInt32(4),
                Int(Pointer(to=frames_val)),
            )
            _ = addr[0]
            ok = status == Int32(0)
        _ = dl_close(ca)
        return ok
    else:
        return False


struct CoreAudioOutputRing(Movable):
    """Lock-free stereo Float32 PCM SPSC ring buffer with explicit `writable_frames()` backpressure
    gating for CoreAudio output render/synthesis (preventing overrun drops) and
    `kAudioDevicePropertyBufferFrameSize` quantum tracking."""
    var capacity_frames: Int
    var channels: Int
    var buffer_frame_size: UInt32
    var samples: List[Float32]
    var render_scratch: List[Float32]
    var _indices: List[Int64]
    var underruns: Int
    var backpressure_waits: Int
    var overrun_skips: Int
    var frames_rendered: UInt64

    def __init__(out self, capacity_frames: Int = 2048, channels: Int = 2, buffer_frame_size: UInt32 = 256):
        var cap = max(64, capacity_frames)
        var ch = max(1, min(8, channels))
        self.capacity_frames = cap
        self.channels = ch
        self.buffer_frame_size = max(UInt32(32), min(UInt32(8192), buffer_frame_size))
        self.samples = List[Float32](length=cap * ch, fill=Float32(0.0))
        self.render_scratch = List[Float32](length=Int(self.buffer_frame_size) * ch, fill=Float32(0.0))
        self._indices = List[Int64](length=2, fill=0)
        self.underruns = 0
        self.backpressure_waits = 0
        self.overrun_skips = 0
        self.frames_rendered = 0

    @always_inline
    def _write_ptr(self) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(self._indices.unsafe_ptr()))

    @always_inline
    def _read_ptr(self) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(self._indices.unsafe_ptr()) + 8)

    @always_inline
    def readable_frames(self) -> Int:
        var w = Int(self._write_ptr()[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        var r = Int(self._read_ptr()[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        return max(0, min(self.capacity_frames, w - r))

    @always_inline
    def writable_frames(self) -> Int:
        """Returns free frames available to write without overwriting unread CoreAudio PCM."""
        return max(0, self.capacity_frames - self.readable_frames())

    @always_inline
    def can_render_quantum(self, quantum_frames: Int = 0) -> Bool:
        """Returns True iff SPSC ring `writable_frames()` can accept a full output quantum without overrun."""
        var qf = quantum_frames if quantum_frames > 0 else Int(self.buffer_frame_size)
        return qf > 0 and self.writable_frames() >= qf

    def apply_device_buffer_size(mut self, device_id: UInt32, frames: UInt32) -> Bool:
        """Records `buffer_frame_size` and applies `kAudioDevicePropertyBufferFrameSize` on macOS."""
        self.buffer_frame_size = max(UInt32(32), min(UInt32(8192), frames))
        var need = Int(self.buffer_frame_size) * self.channels
        if len(self.render_scratch) < need:
            self.render_scratch.resize(need, Float32(0.0))
        return configure_coreaudio_buffer_frame_size(device_id, self.buffer_frame_size)

    def write_frames(mut self, src: List[Float32], frames: Int) -> Int:
        """Writes up to `min(frames, writable_frames())` interleaved frames. Never overwrites unread PCM."""
        var max_src = len(src) // self.channels
        var req = min(max(0, frames), max_src)
        var avail = self.writable_frames()
        if req <= 0 or avail <= 0:
            if req > 0 and avail <= 0:
                self.backpressure_waits += 1
            return 0
        var n = min(req, avail)
        var w = Int(self._write_ptr()[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
        for f in range(n):
            var slot = (w + f) % self.capacity_frames
            var dst_off = slot * self.channels
            var src_off = f * self.channels
            for c in range(self.channels):
                var s = src[src_off + c]
                self.samples[dst_off + c] = s if isfinite(s) else Float32(0.0)
        self._write_ptr()[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(w + n))
        return n

    def write_quantum_gated(mut self, src: List[Float32], frames: Int) -> Int:
        """Atomically writes a whole quantum only when `writable_frames() >= frames`; otherwise skips
        and records backpressure so zero tail samples are silently truncated/dropped."""
        var max_src = len(src) // self.channels
        var req = min(max(0, frames), max_src)
        if req <= 0:
            return 0
        if self.writable_frames() < req:
            self.backpressure_waits += 1
            self.overrun_skips += 1
            return 0
        return self.write_frames(src, req)

    def render_gated_from_native(mut self, mut native: NativeAudio, quantum_frames: Int = 0) -> Int:
        """Gates CoreAudio synthesis/mixing from `NativeAudio` on `writable_frames()` SPSC capacity.
        Skips mixing (preserving voice/music phase with zero dropped frames) whenever the ring cannot
        hold the full quantum."""
        var qf = quantum_frames if quantum_frames > 0 else Int(self.buffer_frame_size)
        if qf <= 0 or self.channels < 1:
            return 0
        if self.writable_frames() < qf:
            self.backpressure_waits += 1
            self.overrun_skips += 1
            return 0
        var mixed_i16 = native.mix_stereo(qf)
        var inv_s16 = Float32(1.0 / 32768.0)
        var w = Int(self._write_ptr()[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
        for f in range(qf):
            var l = Float32(mixed_i16[f * 2]) * inv_s16 if (f * 2 < len(mixed_i16)) else Float32(0.0)
            var r = Float32(mixed_i16[f * 2 + 1]) * inv_s16 if (f * 2 + 1 < len(mixed_i16)) else l
            var slot = (w + f) % self.capacity_frames
            var dst_off = slot * self.channels
            self.samples[dst_off] = l if isfinite(l) else Float32(0.0)
            if self.channels >= 2:
                self.samples[dst_off + 1] = r if isfinite(r) else Float32(0.0)
            for c in range(2, self.channels):
                self.samples[dst_off + c] = Float32(0.0)
        self._write_ptr()[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(w + qf))
        self.frames_rendered += UInt64(qf)
        return qf

    def read_frames(mut self, mut dst: List[Float32], frames: Int) -> Int:
        """Reads up to `frames` interleaved frames into `dst`, zero-filling remainder on underrun."""
        var req = max(0, frames)
        var needed = req * self.channels
        if len(dst) < needed:
            dst.resize(needed, Float32(0.0))
        var avail = self.readable_frames()
        var n = min(req, avail)
        var r = Int(self._read_ptr()[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
        for f in range(n):
            var slot = (r + f) % self.capacity_frames
            var src_off = slot * self.channels
            var dst_off = f * self.channels
            for c in range(self.channels):
                dst[dst_off + c] = self.samples[src_off + c]
        if n < req:
            self.underruns += 1
            for i in range(n * self.channels, needed):
                dst[i] = Float32(0.0)
        self._read_ptr()[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(r + n))
        return n
