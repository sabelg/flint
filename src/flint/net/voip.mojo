"""Pure-Mojo Spatial VOIP Codec (IMA-ADPCM 4:1), VAD & Jitter Buffer (`flint.net.voip`).

Zero-C-dependency voice communication stack for multiplayer lobbies & proximity voice:
  - 4:1 IMA-ADPCM speech frame encoder/decoder (`encode_voice_frame` / `decode_voice_frame`):
    encodes 16-bit PCM frames into 4-bit nibbles with per-frame predictor/step header (`~32 kbps`
    at 16 kHz, 4x bandwidth reduction).
  - Energy-based Voice Activity Detection (`voice_frame_has_speech`) suppressing silent packets.
  - Sequence-ordered `VoipJitterBuffer` absorbing out-of-order / dropped UDP datagrams.
  - `SpatialVoipMixer`: 3D distance-attenuated stereo pan & proximity voice summing.
"""
from std.collections import List
from std.math import abs, cos, isfinite, log10, max, min, sqrt
from std.memory import bitcast

from flint.audio.convolution import fft_radix2
from flint.audio.opus import (
    OPUS_MODE_CELT,
    OpusDecoder,
    OpusEncoder,
    _opus_resample_interleaved,
    decode_opus_packet_toc,
)
from flint.core.math import Vec3
from flint.net.crypto import (
    AEAD_TAG_BYTES,
    AeadKey,
    aead_open_raw,
    aead_seal_raw,
)

comptime VOIP_SAMPLE_RATE: Int = 16000
comptime VOIP_WIDEBAND_SAMPLE_RATE: Int = 24000
comptime VOIP_FRAME_SAMPLES: Int = 320  # 20 ms at 16 kHz
comptime VOIP_WIDEBAND_FRAME_SAMPLES: Int = 480  # 20 ms at 24 kHz
comptime VOIP_MAX_FRAME_SAMPLES: Int = 4096
comptime VOIP_MAX_JITTER_CAPACITY: Int = 256
comptime VOIP_FRAME_MAGIC_OPUS: UInt8 = 0xE0
comptime VOIP_FRAME_MAGIC_OPUS_AEAD: UInt8 = 0xE1

comptime VOIP_CH_PROXIMITY: UInt8 = 0
comptime VOIP_CH_TEAM: UInt8 = 1
comptime VOIP_CH_RADIO: UInt8 = 2
comptime VOIP_PKT_MAGIC: UInt8 = 0x56  # 'V'
comptime VOIP_PKT_VERSION: UInt8 = 1
comptime VOIP_PKT_HEADER_BYTES: Int = 27

comptime _IMA_INDEX_TABLE: Array[Int, 16] = [
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8,
]

comptime _IMA_STEP_TABLE: Array[Int, 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31,
    34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143,
    157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658,
    724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024,
    3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
]


def voice_frame_rms(pcm: List[Int16]) -> Float32:
    if len(pcm) == 0:
        return Float32(0.0)
    var acc = Float64(0.0)
    for i in range(len(pcm)):
        var s = Float64(Int(pcm[i])) / 32768.0
        acc += s * s
    return Float32(sqrt(acc / Float64(len(pcm))))


def voice_frame_has_speech(pcm: List[Int16], vad_threshold: Float32 = 0.015) -> Bool:
    """Energy-based Voice Activity Detector (VAD) gating silence before packet transmission."""
    return voice_frame_rms(pcm) >= max(Float32(0.001), vad_threshold)


def encode_voice_frame(pcm: List[Int16], seq: UInt16 = 0) -> List[UInt8]:
    """Encodes a mono `Int16` PCM voice frame to a 4:1 IMA-ADPCM packet (`[seq:2 | n:2 | pred:2 | idx:1 | nibbles...]`)."""
    var n = len(pcm)
    var out = List[UInt8](capacity=7 + (n + 1) // 2)
    out.append(UInt8(seq & UInt16(0xFF)))
    out.append(UInt8((seq >> UInt16(8)) & UInt16(0xFF)))
    out.append(UInt8(n & 0xFF))
    out.append(UInt8((n >> 8) & 0xFF))
    if n == 0:
        out.append(UInt8(0))
        out.append(UInt8(0))
        out.append(UInt8(0))
        return out^

    var step_tbl = materialize[_IMA_STEP_TABLE]()
    var idx_tbl = materialize[_IMA_INDEX_TABLE]()
    var pred = Int(pcm[0])
    var step_idx = 0
    if n > 1:
        var init_diff = abs(Int(pcm[1]) - pred)
        while step_idx < 88 and step_tbl[step_idx] < init_diff:
            step_idx += 1
    out.append(UInt8(pred & 0xFF))
    out.append(UInt8((pred >> 8) & 0xFF))
    out.append(UInt8(step_idx))

    var packed = UInt8(0)
    var high_nibble = False
    for i in range(1, n):
        var sample = Int(pcm[i])
        var step = step_tbl[step_idx]
        var diff = sample - pred
        var code = 0
        if diff < 0:
            code = 8
            diff = -diff
        var vpdiff = step >> 3
        if diff >= step:
            code |= 4
            diff -= step
            vpdiff += step
        if diff >= (step >> 1):
            code |= 2
            diff -= step >> 1
            vpdiff += step >> 1
        if diff >= (step >> 2):
            code |= 1
            vpdiff += step >> 2
        if (code & 8) != 0:
            pred = max(-32768, pred - vpdiff)
        else:
            pred = min(32767, pred + vpdiff)
        step_idx = max(0, min(88, step_idx + idx_tbl[code]))
        if not high_nibble:
            packed = UInt8(code & 0x0F)
            high_nibble = True
        else:
            packed |= UInt8((code & 0x0F) << 4)
            out.append(packed)
            packed = UInt8(0)
            high_nibble = False
    if high_nibble:
        out.append(packed)
    return out^


def encode_voice_frame_opus_with(
    mut enc: OpusEncoder,
    pcm: List[Int16],
    seq: UInt16 = 0,
    aead_key: Optional[AeadKey] = None,
    nonce_salt: UInt32 = 0,
) -> List[UInt8]:
    """Encodes a mono `Int16` voice frame using a caller-owned persistent `OpusEncoder`
    (preserving MDCT overlap-add state across consecutive packets) with optional AEAD encryption."""
    var sr = enc.sample_rate
    var opus_bytes = enc.encode_frame_i16(pcm)
    var use_aead = Bool(aead_key)
    var hdr = List[UInt8](capacity=4)
    hdr.append(UInt8(seq & UInt16(0xFF)))
    hdr.append(UInt8((seq >> UInt16(8)) & UInt16(0xFF)))
    hdr.append(UInt8(sr // 1000))
    hdr.append(VOIP_FRAME_MAGIC_OPUS_AEAD if use_aead else VOIP_FRAME_MAGIC_OPUS)
    var out = List[UInt8](capacity=4 + len(opus_bytes) + (AEAD_TAG_BYTES if use_aead else 0))
    for i in range(4):
        out.append(hdr[i])
    if use_aead:
        var ct_tag = List[UInt8](capacity=len(opus_bytes) + AEAD_TAG_BYTES)
        aead_seal_raw(
            aead_key.value(),
            nonce_salt,
            UInt32(0),
            UInt32(seq),
            Int(hdr.unsafe_ptr()),
            4,
            Int(opus_bytes.unsafe_ptr()),
            len(opus_bytes),
            ct_tag,
        )
        _ = hdr[0]
        _ = opus_bytes[0]
        for i in range(len(ct_tag)):
            out.append(ct_tag[i])
    else:
        for i in range(len(opus_bytes)):
            out.append(opus_bytes[i])
    return out^


def encode_voice_frame_opus(
    pcm: List[Int16],
    seq: UInt16 = 0,
    sample_rate: Int = VOIP_WIDEBAND_SAMPLE_RATE,
    aead_key: Optional[AeadKey] = None,
    nonce_salt: UInt32 = 0,
    bitrate_bps: Int = 48000,
) -> List[UInt8]:
    """Convenience wrapper encoding a single mono wideband `Int16` voice frame using unified RFC 6716 Opus."""
    var sr = sample_rate if (sample_rate == 16000 or sample_rate == 24000 or sample_rate == 48000) else 24000
    # 320-sample VOIP frames (VOIP_FRAME_SAMPLES) correspond to 20 ms @ 16 kHz in RFC 6716 CELT WB
    if len(pcm) == VOIP_FRAME_SAMPLES and sr == VOIP_WIDEBAND_SAMPLE_RATE:
        sr = VOIP_SAMPLE_RATE
    var enc = OpusEncoder(sr, 1, max(64, len(pcm)), bitrate_bps, OPUS_MODE_CELT)
    return encode_voice_frame_opus_with(enc, pcm, seq, aead_key, nonce_salt)


def _extract_voip_opus_payload(
    packet: List[UInt8],
    aead_key: Optional[AeadKey] = None,
    nonce_salt: UInt32 = 0,
) -> Tuple[Bool, UInt16, Int, List[UInt8]]:
    """Validates and (if AEAD) decrypts an Opus VOIP frame header without advancing stateful `OpusDecoder`."""
    if len(packet) < 6:
        return (False, UInt16(0), 0, List[UInt8]())
    var seq = UInt16(packet[0]) | (UInt16(packet[1]) << UInt16(8))
    var sr = Int(packet[2]) * 1000
    var magic = packet[3]
    var opus_payload = List[UInt8]()
    if magic == VOIP_FRAME_MAGIC_OPUS_AEAD:
        if not aead_key or len(packet) < 4 + AEAD_TAG_BYTES + 2:
            return (False, seq, sr, List[UInt8]())
        var ct_len = len(packet) - 4 - AEAD_TAG_BYTES
        var ok = aead_open_raw(
            aead_key.value(),
            nonce_salt,
            UInt32(0),
            UInt32(seq),
            Int(packet.unsafe_ptr()),
            4,
            Int(packet.unsafe_ptr()) + 4,
            ct_len,
            Int(packet.unsafe_ptr()) + 4 + ct_len,
            opus_payload,
        )
        _ = packet[0]
        if not ok or len(opus_payload) < 2:
            return (False, seq, sr, List[UInt8]())
    elif magic == VOIP_FRAME_MAGIC_OPUS:
        opus_payload = List[UInt8](capacity=len(packet) - 4)
        for i in range(4, len(packet)):
            opus_payload.append(packet[i])
        if len(opus_payload) < 2:
            return (False, seq, sr, List[UInt8]())
    else:
        return (False, seq, sr, List[UInt8]())
    return (True, seq, sr, opus_payload^)


def _decode_opus_payload_to_i16(
    mut dec: OpusDecoder,
    opus_payload: List[UInt8],
    sr: Int,
) -> List[Int16]:
    """Decodes an extracted RFC 6716 Opus payload through stateful `dec` and converts to `Int16` PCM."""
    if sr > 0 and dec.sample_rate != sr:
        dec.sample_rate = sr
    var res = decode_opus_packet_toc(dec, opus_payload, rfc6716_celt=True)
    if not res[0]:
        return List[Int16]()
    var f32_pcm = (
        _opus_resample_interleaved(res[3], res[2], res[1], dec.sample_rate)
        if (dec.sample_rate > 0 and res[1] != dec.sample_rate)
        else res[3].copy()
    )
    var out = List[Int16](capacity=len(f32_pcm))
    for i in range(len(f32_pcm)):
        var q = Int(max(Float32(-1.0), min(Float32(1.0), f32_pcm[i])) * Float32(32767.0))
        out.append(Int16(q))
    return out^


def decode_voice_frame_opus_with(
    mut dec: OpusDecoder,
    packet: List[UInt8],
    aead_key: Optional[AeadKey] = None,
    nonce_salt: UInt32 = 0,
) -> Tuple[UInt16, List[Int16]]:
    """Decodes an RFC 6716 Opus (optionally AEAD-encrypted) VOIP frame through the unified
    `decode_opus_packet_toc` RFC 6716 CELT decoder path using a persistent `OpusDecoder` (`#058`)."""
    var ext = _extract_voip_opus_payload(packet, aead_key, nonce_salt)
    if not ext[0]:
        return (ext[1], List[Int16]())
    var out = _decode_opus_payload_to_i16(dec, ext[3], ext[2])
    return (ext[1], out^)


def decode_voice_frame_opus(
    packet: List[UInt8],
    aead_key: Optional[AeadKey] = None,
    nonce_salt: UInt32 = 0,
) -> Tuple[UInt16, List[Int16]]:
    """Convenience wrapper decoding a single RFC 6716 Opus (optionally AEAD-encrypted) VOIP frame."""
    var sr = Int(packet[2]) * 1000 if len(packet) >= 4 else 24000
    var dec = OpusDecoder(sr if sr > 0 else 24000, 1)
    return decode_voice_frame_opus_with(dec, packet, aead_key, nonce_salt)


def decode_voice_frame(
    packet: List[UInt8],
    aead_key: Optional[AeadKey] = None,
    nonce_salt: UInt32 = 0,
) -> Tuple[UInt16, List[Int16]]:
    """Decodes an RFC 6716 Opus (plain or AEAD) or legacy IMA-ADPCM voice packet back to `(seq, List[Int16])`."""
    if len(packet) >= 8 and (packet[3] == VOIP_FRAME_MAGIC_OPUS or packet[3] == VOIP_FRAME_MAGIC_OPUS_AEAD):
        return decode_voice_frame_opus(packet, aead_key, nonce_salt)
    if len(packet) < 7:
        return (UInt16(0), List[Int16]())
    var seq = UInt16(packet[0]) | (UInt16(packet[1]) << UInt16(8))
    var n = Int(packet[2]) | (Int(packet[3]) << 8)
    if n <= 0 or n > VOIP_MAX_FRAME_SAMPLES:
        return (seq, List[Int16]())
    var required_bytes = 7 + (n // 2)
    if len(packet) < required_bytes:
        return (seq, List[Int16]())
    var pred_u = Int(packet[4]) | (Int(packet[5]) << 8)
    var pred = pred_u - 65536 if pred_u >= 32768 else pred_u
    var step_idx = max(0, min(88, Int(packet[6])))

    var step_tbl = materialize[_IMA_STEP_TABLE]()
    var idx_tbl = materialize[_IMA_INDEX_TABLE]()
    var out = List[Int16](capacity=n)
    out.append(Int16(max(-32768, min(32767, pred))))
    var byte_idx = 7
    var high_nibble = False
    for _ in range(1, n):
        if byte_idx >= len(packet):
            out.append(Int16(pred))
            continue
        var code: Int
        if not high_nibble:
            code = Int(packet[byte_idx] & UInt8(0x0F))
            high_nibble = True
        else:
            code = Int((packet[byte_idx] >> UInt8(4)) & UInt8(0x0F))
            high_nibble = False
            byte_idx += 1
        var step = step_tbl[step_idx]
        var vpdiff = step >> 3
        if (code & 4) != 0:
            vpdiff += step
        if (code & 2) != 0:
            vpdiff += step >> 1
        if (code & 1) != 0:
            vpdiff += step >> 2
        if (code & 8) != 0:
            pred = max(-32768, pred - vpdiff)
        else:
            pred = min(32767, pred + vpdiff)
        step_idx = max(0, min(88, step_idx + idx_tbl[code]))
        out.append(Int16(pred))
    return (seq, out^)


struct _JitterSlot(Copyable, Movable):
    var valid: Bool
    var seq: UInt16
    var pcm: List[Int16]
    var is_opus: Bool
    var opus_sr: Int
    var opus_payload: List[UInt8]

    def __init__(out self):
        self.valid = False
        self.seq = UInt16(0)
        self.pcm = List[Int16]()
        self.is_opus = False
        self.opus_sr = 0
        self.opus_payload = List[UInt8]()

    def __init__(out self, *, copy: Self):
        self.valid = copy.valid
        self.seq = copy.seq
        self.pcm = copy.pcm.copy()
        self.is_opus = copy.is_opus
        self.opus_sr = copy.opus_sr
        self.opus_payload = copy.opus_payload.copy()


@always_inline
def _voip_seq_delta(seq: UInt16, base: UInt16) -> Int:
    """Signed modular 16-bit sequence distance `seq - base` in `[-32768, 32767]`."""
    var diff = (Int(seq) - Int(base)) & 0xFFFF
    return diff - 65536 if diff >= 32768 else diff


def wsola_time_scale_frame(pcm: List[Int16], mode: Int) -> List[Int16]:
    """Pure-Mojo Waveform Similarity Overlap-Add (WSOLA) time-scaler for VOIP clock-drift recovery (`#062`).

    - `mode < 0`: smoothly compresses (`N - best_lag`) by finding the highest normalized
      cross-correlation pitch lag and Hann-crossfading across the removed segment.
    - `mode > 0`: smoothly expands (`N + best_lag`) by finding the highest normalized
      cross-correlation pitch lag and Hann-crossfading across the inserted segment.
    - `mode == 0`: returns an unmodified copy.

    Preserves start and end frame boundary samples verbatim so consecutive frames stitch without clicks.
    """
    var n = len(pcm)
    if mode == 0 or n < 64:
        return pcm.copy()
    var min_lag = max(16, n // 10)
    var max_lag = min(n // 3, max(min_lag + 16, n // 4))
    var win = max(16, min(min_lag, n // 4))
    comptime PI_F32 = Float32(3.14159265358979323846)

    if mode < 0:
        if min_lag + win > n:
            return pcm.copy()
        var eff_max_lag = min(max_lag, n - win)
        var split = max(0, (n - eff_max_lag - win) // 2)
        var best_lag = min_lag
        var best_corr = Float32(-2.0)
        for lag in range(min_lag, eff_max_lag + 1):
            var num = Float32(0.0)
            var ea = Float32(1.0e-6)
            var eb = Float32(1.0e-6)
            for i in range(win):
                var a = Float32(Int(pcm[split + i])) / Float32(32768.0)
                var b = Float32(Int(pcm[split + lag + i])) / Float32(32768.0)
                num += a * b
                ea += a * a
                eb += b * b
            var corr = num / sqrt(ea * eb)
            if corr > best_corr:
                best_corr = corr
                best_lag = lag
        var out_n = n - best_lag
        var out = List[Int16](length=out_n, fill=Int16(0))
        for i in range(split):
            out[i] = pcm[i]
        var inv_w = PI_F32 / Float32(win)
        for i in range(win):
            var w = Float32(0.5) * (Float32(1.0) - cos((Float32(i) + Float32(0.5)) * inv_w))
            var a = Float32(Int(pcm[split + i]))
            var b = Float32(Int(pcm[split + best_lag + i]))
            var blended = a * (Float32(1.0) - w) + b * w
            var qi = Int(blended + Float32(0.5)) if blended >= Float32(0.0) else Int(blended - Float32(0.5))
            out[split + i] = Int16(max(-32768, min(32767, qi)))
        var tail_src = split + best_lag + win
        var tail_dst = split + win
        var tail_len = n - tail_src
        for k in range(tail_len):
            out[tail_dst + k] = pcm[tail_src + k]
        return out^

    # mode > 0: WSOLA expand
    var split = max(min_lag, (n - win) // 2)
    var eff_max_lag = min(max_lag, split)
    if eff_max_lag < min_lag or split + win > n:
        return pcm.copy()
    var best_lag = min_lag
    var best_corr = Float32(-2.0)
    for lag in range(min_lag, eff_max_lag + 1):
        var num = Float32(0.0)
        var ea = Float32(1.0e-6)
        var eb = Float32(1.0e-6)
        for i in range(win):
            var a = Float32(Int(pcm[split + i])) / Float32(32768.0)
            var b = Float32(Int(pcm[split - lag + i])) / Float32(32768.0)
            num += a * b
            ea += a * a
            eb += b * b
        var corr = num / sqrt(ea * eb)
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    var out_n = n + best_lag
    var out = List[Int16](length=out_n, fill=Int16(0))
    for i in range(split):
        out[i] = pcm[i]
    var inv_w = PI_F32 / Float32(win)
    for i in range(win):
        var w = Float32(0.5) * (Float32(1.0) - cos((Float32(i) + Float32(0.5)) * inv_w))
        var a = Float32(Int(pcm[split + i]))
        var b = Float32(Int(pcm[split - best_lag + i]))
        var blended = a * (Float32(1.0) - w) + b * w
        var qi = Int(blended + Float32(0.5)) if blended >= Float32(0.0) else Int(blended - Float32(0.5))
        out[split + i] = Int16(max(-32768, min(32767, qi)))
    var mid_src = split - best_lag + win
    var mid_dst = split + win
    for k in range(best_lag):
        out[mid_dst + k] = pcm[mid_src + k]
    var tail_src = split + win
    var tail_dst = split + win + best_lag
    var tail_len = n - tail_src
    for k in range(tail_len):
        out[tail_dst + k] = pcm[tail_src + k]
    return out^


struct VoipJitterBuffer(Copyable, Movable):
    """Adaptive sequence-reordering jitter buffer with bounded sequence-window validation,
    WSOLA clock-drift time-scaling, and pitch-synchronous LPC/waveform Packet-Loss Concealment (PLC)."""
    var slots: List[_JitterSlot]
    var next_play_seq: UInt16
    var next_decode_seq: UInt16
    var primed: Bool
    var packets_received: Int
    var packets_concealed: Int
    var packets_dropped: Int
    # Adaptive jitter estimator & PLC state
    var jitter_est_frames: Float32
    var target_delay_frames: Int
    var last_pushed_seq: UInt16
    var has_last_pushed: Bool
    var has_seq_anchor: Bool
    var last_good_pcm: List[Int16]
    var plc_streak: Int
    var plc_pitch_period: Int
    var plc_phase: Int
    var lpc_a: Array[Float32, 4]
    var opus_decoder: OpusDecoder
    # Pure-Mojo WSOLA clock-drift time-scaling state (`#062`)
    var wsola_enabled: Bool
    var wsola_occupancy_ema: Float32
    var wsola_compress_count: Int
    var wsola_expand_count: Int
    var wsola_last_delta_samples: Int

    def __init__(out self, capacity: Int = 16, target_delay_frames: Int = 2, sample_rate: Int = VOIP_SAMPLE_RATE):
        var cap = max(4, min(VOIP_MAX_JITTER_CAPACITY, capacity))
        self.slots = List[_JitterSlot](capacity=cap)
        for _ in range(cap):
            self.slots.append(_JitterSlot())
        self.next_play_seq = UInt16(0)
        self.next_decode_seq = UInt16(0)
        self.primed = False
        self.packets_received = 0
        self.packets_concealed = 0
        self.packets_dropped = 0
        self.jitter_est_frames = Float32(0.5)
        self.target_delay_frames = max(1, min(cap // 2, target_delay_frames))
        self.last_pushed_seq = UInt16(0)
        self.has_last_pushed = False
        self.has_seq_anchor = False
        self.last_good_pcm = List[Int16]()
        self.plc_streak = 0
        var init_sr = sample_rate if sample_rate > 0 else VOIP_SAMPLE_RATE
        self.plc_pitch_period = max(16, (80 * init_sr + 8000) // 16000)
        self.plc_phase = 0
        self.lpc_a = Array[Float32, 4](fill=Float32(0.0))
        self.opus_decoder = OpusDecoder(sample_rate, 1)
        self.wsola_enabled = True
        self.wsola_occupancy_ema = Float32(self.target_delay_frames)
        self.wsola_compress_count = 0
        self.wsola_expand_count = 0
        self.wsola_last_delta_samples = 0

    def __init__(out self, *, copy: Self):
        self.slots = copy.slots.copy()
        self.next_play_seq = copy.next_play_seq
        self.next_decode_seq = copy.next_decode_seq
        self.primed = copy.primed
        self.packets_received = copy.packets_received
        self.packets_concealed = copy.packets_concealed
        self.packets_dropped = copy.packets_dropped
        self.jitter_est_frames = copy.jitter_est_frames
        self.target_delay_frames = copy.target_delay_frames
        self.last_pushed_seq = copy.last_pushed_seq
        self.has_last_pushed = copy.has_last_pushed
        self.has_seq_anchor = copy.has_seq_anchor
        self.last_good_pcm = copy.last_good_pcm.copy()
        self.plc_streak = copy.plc_streak
        self.plc_pitch_period = copy.plc_pitch_period
        self.plc_phase = copy.plc_phase
        self.lpc_a = copy.lpc_a.copy()
        self.opus_decoder = copy.opus_decoder.copy()
        self.wsola_enabled = copy.wsola_enabled
        self.wsola_occupancy_ema = copy.wsola_occupancy_ema
        self.wsola_compress_count = copy.wsola_compress_count
        self.wsola_expand_count = copy.wsola_expand_count
        self.wsola_last_delta_samples = copy.wsola_last_delta_samples

    def reset(mut self):
        for i in range(len(self.slots)):
            self.slots[i].valid = False
            self.slots[i].pcm.clear()
            self.slots[i].is_opus = False
            self.slots[i].opus_sr = 0
            self.slots[i].opus_payload.clear()
        self.next_play_seq = UInt16(0)
        self.next_decode_seq = UInt16(0)
        self.primed = False
        self.jitter_est_frames = Float32(0.5)
        self.target_delay_frames = 2
        self.has_last_pushed = False
        self.has_seq_anchor = False
        self.last_good_pcm.clear()
        self.plc_streak = 0
        var rst_sr = self.opus_decoder.sample_rate if self.opus_decoder.sample_rate > 0 else VOIP_SAMPLE_RATE
        self.plc_pitch_period = max(16, (80 * rst_sr + 8000) // 16000)
        self.plc_phase = 0
        self.lpc_a = Array[Float32, 4](fill=Float32(0.0))
        self.opus_decoder.reset()
        self.wsola_occupancy_ema = Float32(2.0)
        self.wsola_compress_count = 0
        self.wsola_expand_count = 0
        self.wsola_last_delta_samples = 0

    def buffered_count(self) -> Int:
        var c = 0
        for i in range(len(self.slots)):
            if self.slots[i].valid:
                c += 1
        return c

    def _analyze_plc_model(mut self, pcm: List[Int16]):
        """Extracts pitch period (normalized autocorrelation, sample-rate scaled `#062`) + 4th-order Levinson-Durbin LPC."""
        var n = len(pcm)
        if n < 32:
            return
        # 1. Pitch period lag search scaled proportionally to sample_rate (~133 Hz to 800 Hz):
        #    16 kHz -> [20..120], 24 kHz -> [30..180], 48 kHz -> [60..360].
        var sr = self.opus_decoder.sample_rate if self.opus_decoder.sample_rate > 0 else VOIP_SAMPLE_RATE
        var sr_min_lag = max(16, (20 * sr + 8000) // 16000)
        var sr_max_lag = max(sr_min_lag + 8, (120 * sr + 8000) // 16000)
        var max_lag = min(sr_max_lag, n // 2)
        var min_lag = min(sr_min_lag, max_lag)
        var best_lag = min(max(min_lag, self.plc_pitch_period), max_lag)
        var best_corr = Float32(-1.0)
        var step_lag = 1
        var lag = min_lag
        var win_cap = max(160, (160 * sr + 8000) // 16000)
        while lag <= max_lag:
            var num = Float32(0.0)
            var den_a = Float32(1.0e-6)
            var den_b = Float32(1.0e-6)
            var wlen = min(n - lag, win_cap)
            var base = n - wlen
            for i in range(wlen):
                var a = Float32(Int(pcm[base + i])) / Float32(32768.0)
                var b = Float32(Int(pcm[base + i - lag])) / Float32(32768.0)
                num += a * b
                den_a += a * a
                den_b += b * b
            var corr = num / sqrt(den_a * den_b)
            if corr > best_corr:
                best_corr = corr
                best_lag = lag
            lag += step_lag
        self.plc_pitch_period = max(16, min(n - 1, best_lag))

        # 2. 4th-order autocorrelation r[0..4] + Levinson-Durbin recursion for LPC prediction
        var r = Array[Float32, 5](fill=Float32(0.0))
        var start_i = max(0, n - win_cap)
        for k in range(5):
            var acc = Float32(0.0)
            for i in range(start_i + k, n):
                var x0 = Float32(Int(pcm[i])) / Float32(32768.0)
                var xk = Float32(Int(pcm[i - k])) / Float32(32768.0)
                acc += x0 * xk
            r[k] = acc
        if r[0] < Float32(1.0e-6):
            self.lpc_a = Array[Float32, 4](fill=Float32(0.0))
            return
        r[0] *= Float32(1.001)  # white-noise floor stabilization
        var a = Array[Float32, 4](fill=Float32(0.0))
        var prev_a = Array[Float32, 4](fill=Float32(0.0))
        var err = r[0]
        for m in range(4):
            var acc = r[m + 1]
            for j in range(m):
                acc -= a[j] * r[m - j]
            var k_ref = max(Float32(-0.95), min(Float32(0.95), acc / max(Float32(1.0e-6), err)))
            for j in range(4):
                prev_a[j] = a[j]
            a[m] = k_ref
            for j in range(m):
                a[j] = prev_a[j] - k_ref * prev_a[m - 1 - j]
            err *= Float32(1.0) - k_ref * k_ref
            if err < Float32(1.0e-6):
                break
        self.lpc_a = a^

    def _conceal_frame(mut self, count: Int) -> List[Int16]:
        """Generates a continuous pitch-period + 4th-order LPC concealed frame instead of zero-fill."""
        var out = List[Int16](length=count, fill=Int16(0))
        var prev_n = len(self.last_good_pcm)
        if count <= 0 or prev_n < 16 or self.plc_streak >= 8:
            return out^
        var period = max(16, min(prev_n - 1, self.plc_pitch_period))
        # Smooth exponential decay per consecutive lost frame (0.82^streak)
        var base_atten = Float32(0.82) ** Float32(self.plc_streak)
        var end_atten = base_atten * Float32(0.82)
        var h0 = Float32(Int(self.last_good_pcm[prev_n - 1])) / Float32(32768.0)
        var h1 = Float32(Int(self.last_good_pcm[prev_n - 2])) / Float32(32768.0)
        var h2 = Float32(Int(self.last_good_pcm[prev_n - 3])) / Float32(32768.0)
        var h3 = Float32(Int(self.last_good_pcm[prev_n - 4])) / Float32(32768.0)
        var inv_n = Float32(1.0) / Float32(max(1, count))
        for i in range(count):
            var u = Float32(i) * inv_n
            var atten = base_atten + (end_atten - base_atten) * u
            # Pitch-synchronous cyclic waveform read from tail of last good frame
            var pitch_idx = prev_n - period + ((self.plc_phase + i) % period)
            var pitch_s = Float32(Int(self.last_good_pcm[pitch_idx])) / Float32(32768.0)
            # 4th-order LPC autoregressive continuation
            var lpc_s = (
                self.lpc_a[0] * h0
                + self.lpc_a[1] * h1
                + self.lpc_a[2] * h2
                + self.lpc_a[3] * h3
            )
            lpc_s = max(Float32(-1.0), min(Float32(1.0), lpc_s))
            # Blend LPC transient continuity (first 32 samples) into pitch-synchronous sustain
            var lpc_w = max(Float32(0.15), Float32(0.55) * (Float32(1.0) - min(Float32(1.0), Float32(i) / Float32(48.0))))
            var s = (lpc_s * lpc_w + pitch_s * (Float32(1.0) - lpc_w)) * atten
            if not isfinite(s):
                s = Float32(0.0)
            h3 = h2
            h2 = h1
            h1 = h0
            h0 = s
            var q = Int(max(Float32(-1.0), min(Float32(1.0), s)) * Float32(32767.0))
            out[i] = Int16(q)
        self.plc_phase = (self.plc_phase + count) % period
        return out^

    def push_packet(
        mut self,
        packet: List[UInt8],
        aead_key: Optional[AeadKey] = None,
        nonce_salt: UInt32 = 0,
    ):
        var is_opus_pkt = len(packet) >= 6 and (
            packet[3] == VOIP_FRAME_MAGIC_OPUS or packet[3] == VOIP_FRAME_MAGIC_OPUS_AEAD
        )
        var seq: UInt16
        var opus_sr = 0
        var opus_payload = List[UInt8]()
        var pcm = List[Int16]()
        if is_opus_pkt:
            # Authenticate/decrypt header+payload here, but defer stateful `OpusDecoder` decoding
            # to `pop_frame()` so out-of-order arrivals always decode in strict sequence order (`#062`).
            var ext = _extract_voip_opus_payload(packet, aead_key, nonce_salt)
            if not ext[0]:
                self.packets_dropped += 1
                return
            seq = ext[1]
            opus_sr = ext[2]
            opus_payload = ext[3].copy()
        else:
            var dec = decode_voice_frame(packet, aead_key, nonce_salt)
            seq = dec[0]
            pcm = dec[1].copy()
            if len(pcm) == 0:
                self.packets_dropped += 1
                return
        var cap = len(self.slots)
        if not self.has_seq_anchor:
            self.next_play_seq = seq
            self.next_decode_seq = seq
            self.has_seq_anchor = True
        else:
            var delta = _voip_seq_delta(seq, self.next_play_seq)
            # Before playout has started (`not self.primed`), allow an earlier out-of-order
            # packet within `(-cap/2, 0)` to pull the playout anchor back so it plays in order.
            if not self.primed and delta < 0 and (-delta) < (cap // 2):
                self.next_play_seq = seq
                self.next_decode_seq = seq
            elif delta < 0 or delta >= cap:
                # Enforce strict non-aliasing sequence window `[0, cap)` so stale/replayed or
                # far-future spoofed packets cannot overwrite buffered audio or starve playback.
                self.packets_dropped += 1
                return
        # Adaptive jitter estimate from sequence-step arrival variance
        if self.has_last_pushed:
            var step_dev = Float32(abs(_voip_seq_delta(seq, self.last_pushed_seq) - 1))
            self.jitter_est_frames = self.jitter_est_frames * Float32(0.875) + step_dev * Float32(0.125)
            self.target_delay_frames = max(
                2, min(min(6, cap // 2), Int(self.jitter_est_frames + Float32(1.5)))
            )
        self.last_pushed_seq = seq
        self.has_last_pushed = True

        var idx = Int(seq) % cap
        if self.slots[idx].valid and self.slots[idx].seq == seq:
            self.packets_dropped += 1
            return
        self.slots[idx].valid = True
        self.slots[idx].seq = seq
        self.slots[idx].is_opus = is_opus_pkt
        self.slots[idx].opus_sr = opus_sr
        if is_opus_pkt:
            if opus_sr > 0 and self.opus_decoder.sample_rate != opus_sr:
                self.opus_decoder.sample_rate = opus_sr
            self.slots[idx].opus_payload = opus_payload^
            self.slots[idx].pcm.clear()
        else:
            self.slots[idx].pcm = pcm^
            self.slots[idx].opus_payload.clear()
        self.packets_received += 1
        # Enforce playout buffering: only mark `primed = True` once `target_delay_frames` are queued!
        if not self.primed and self.buffered_count() >= self.target_delay_frames:
            self.primed = True
        if self.primed:
            self._decode_contiguous_in_order()

    def _decode_contiguous_in_order(mut self):
        """Advances stateful `opus_decoder` strictly in contiguous sequence order starting at `next_decode_seq`.
        Out-of-order packets beyond a missing gap remain raw until the gap arrives or `pop_frame` conceals it (`#062`)."""
        var cap = len(self.slots)
        if _voip_seq_delta(self.next_decode_seq, self.next_play_seq) < 0:
            self.next_decode_seq = self.next_play_seq
        for _ in range(cap):
            var idx = Int(self.next_decode_seq) % cap
            if not (self.slots[idx].valid and self.slots[idx].seq == self.next_decode_seq):
                break
            if self.slots[idx].is_opus:
                var raw_opus = self.slots[idx].opus_payload.copy()
                var sr = self.slots[idx].opus_sr
                self.slots[idx].is_opus = False
                self.slots[idx].opus_payload.clear()
                self.slots[idx].pcm = _decode_opus_payload_to_i16(self.opus_decoder, raw_opus, sr)
            self.next_decode_seq = UInt16((Int(self.next_decode_seq) + 1) & 0xFFFF)

    def pop_frame(mut self, fallback_samples: Int = VOIP_FRAME_SAMPLES) -> List[Int16]:
        var clamped_fallback = max(0, min(VOIP_MAX_FRAME_SAMPLES, fallback_samples))
        if not self.primed:
            if self.has_seq_anchor and self.buffered_count() >= self.target_delay_frames:
                self.primed = True
            else:
                return List[Int16](length=clamped_fallback, fill=Int16(0))
        var idx = Int(self.next_play_seq) % len(self.slots)
        if self.slots[idx].valid and self.slots[idx].seq == self.next_play_seq:
            var cur_seq = self.next_play_seq
            self.slots[idx].valid = False
            self.next_play_seq = UInt16((Int(self.next_play_seq) + 1) & 0xFFFF)
            var frame: List[Int16]
            if self.slots[idx].is_opus:
                var raw_opus = self.slots[idx].opus_payload.copy()
                var sr = self.slots[idx].opus_sr
                self.slots[idx].is_opus = False
                self.slots[idx].opus_payload.clear()
                frame = _decode_opus_payload_to_i16(self.opus_decoder, raw_opus, sr)
                if _voip_seq_delta(self.next_decode_seq, cur_seq) <= 0:
                    self.next_decode_seq = self.next_play_seq
            else:
                frame = self.slots[idx].pcm.copy()
            if len(frame) == 0:
                self.packets_concealed += 1
                self.plc_streak += 1
                return self._conceal_frame(clamped_fallback)
            self.last_good_pcm = frame.copy()
            self._analyze_plc_model(frame)
            self.plc_streak = 0
            self.plc_phase = 0
            # Pure-Mojo WSOLA clock-drift time-scaling driven by live buffer occupancy (`#062`):
            # smoothly compresses when queue drifts high and expands when draining toward starvation
            # instead of hard-dropping packets or repeating raw samples.
            var occ_after = self.buffered_count()
            self.wsola_occupancy_ema = (
                self.wsola_occupancy_ema * Float32(0.75) + Float32(occ_after) * Float32(0.25)
            )
            self.wsola_last_delta_samples = 0
            if self.wsola_enabled and len(frame) >= 64:
                var orig_n = len(frame)
                if occ_after >= self.target_delay_frames + 2:
                    frame = wsola_time_scale_frame(frame, -1)
                    self.wsola_compress_count += 1
                    self.wsola_last_delta_samples = len(frame) - orig_n
                elif occ_after == 0 and self.target_delay_frames >= 2:
                    frame = wsola_time_scale_frame(frame, 1)
                    self.wsola_expand_count += 1
                    self.wsola_last_delta_samples = len(frame) - orig_n
            return frame^
        self.next_play_seq = UInt16((Int(self.next_play_seq) + 1) & 0xFFFF)
        if _voip_seq_delta(self.next_decode_seq, self.next_play_seq) < 0:
            self.next_decode_seq = self.next_play_seq
        self.packets_concealed += 1
        self.plc_streak += 1
        return self._conceal_frame(clamped_fallback)


# ==============================================================================
# 1024-Tap Partitioned-Block Frequency-Domain NLMS AEC (PBFDAF) & Hangover VAD
# ==============================================================================

comptime AEC_BLOCK_SIZE: Int = 64
comptime AEC_FFT_SIZE: Int = 128
comptime AEC_DEFAULT_TAPS: Int = 1024
comptime AEC_DELAY_RING_SIZE: Int = 4096
comptime AEC_DELAY_RING_MASK: Int = AEC_DELAY_RING_SIZE - 1


struct NlmsEchoCanceller(Copyable, Movable):
    """1024-tap Partitioned-Block Frequency-Domain NLMS (PBFDAF, 16x64 overlap-save)
    acoustic echo canceller with coarse delay alignment and Geigel/residual double-talk freeze (`#062`)."""

    var taps: Int
    var block_size: Int
    var fft_size: Int
    var num_partitions: Int
    var mu: Float32
    var eps: Float32
    # Partitioned complex frequency-domain weights W[p, k] and reference spectra X[p, k]
    var w_re: List[Float32]
    var w_im: List[Float32]
    var x_re: List[Float32]
    var x_im: List[Float32]
    var bin_power: List[Float32]
    var part_head: Int
    # Time-domain overlap-save buffers & delay-alignment reference history ring
    var prev_ref_block: List[Float32]
    var mic_accum: List[Float32]
    var ref_accum: List[Float32]
    var accum_pos: Int
    var delay_ring: List[Float32]
    var delay_write_pos: Int
    var mic_delay_ring: List[Float32]
    var aligned_delay_samples: Int
    var estimated_delay_samples: Int
    var auto_delay_align: Bool
    var delay_probe_counter: Int
    # Double-talk detector (DTD) & telemetry
    var double_talk_active: Bool
    var double_talk_freezes: Int
    var blocks_processed: Int
    var ref_power_ema: Float32
    var mic_power_ema: Float32
    var last_erle_db: Float32
    # Live first-partition impulse response for single-sample fallback
    var w_time_head: List[Float32]
    var fft_re: List[Float32]
    var fft_im: List[Float32]
    var err_re: List[Float32]
    var err_im: List[Float32]
    var tmp_re: List[Float32]
    var tmp_im: List[Float32]
    # Preallocated zero-alloc per-block/per-frame RT scratch buffers (`#062`)
    var aligned_ref_scratch: List[Float32]
    var inst_pwr_scratch: List[Float32]
    var blk_err_scratch: List[Float32]
    var mic_blk_scratch: List[Float32]
    var ref_blk_scratch: List[Float32]

    def __init__(out self, taps: Int = AEC_DEFAULT_TAPS, mu: Float32 = 0.35, eps: Float32 = 1.0e-4):
        var b = AEC_BLOCK_SIZE
        var n_fft = AEC_FFT_SIZE
        var clamped_taps = max(b, min(2048, taps))
        var p = max(1, (clamped_taps + b - 1) // b)
        var actual_taps = p * b
        self.taps = actual_taps
        self.block_size = b
        self.fft_size = n_fft
        self.num_partitions = p
        self.mu = max(Float32(0.01), min(Float32(1.0), mu))
        self.eps = max(Float32(1.0e-6), eps)
        var total_bins = p * n_fft
        self.w_re = List[Float32](length=total_bins, fill=Float32(0.0))
        self.w_im = List[Float32](length=total_bins, fill=Float32(0.0))
        self.x_re = List[Float32](length=total_bins, fill=Float32(0.0))
        self.x_im = List[Float32](length=total_bins, fill=Float32(0.0))
        self.bin_power = List[Float32](length=n_fft, fill=Float32(0.01))
        self.part_head = 0
        self.prev_ref_block = List[Float32](length=b, fill=Float32(0.0))
        self.mic_accum = List[Float32](length=b, fill=Float32(0.0))
        self.ref_accum = List[Float32](length=b, fill=Float32(0.0))
        self.accum_pos = 0
        self.delay_ring = List[Float32](length=AEC_DELAY_RING_SIZE, fill=Float32(0.0))
        self.delay_write_pos = 0
        self.mic_delay_ring = List[Float32](length=AEC_DELAY_RING_SIZE, fill=Float32(0.0))
        self.aligned_delay_samples = 0
        self.estimated_delay_samples = 0
        self.auto_delay_align = True
        self.delay_probe_counter = 0
        self.double_talk_active = False
        self.double_talk_freezes = 0
        self.blocks_processed = 0
        self.ref_power_ema = Float32(0.0)
        self.mic_power_ema = Float32(0.0)
        self.last_erle_db = Float32(0.0)
        self.w_time_head = List[Float32](length=b, fill=Float32(0.0))
        self.fft_re = List[Float32](length=n_fft, fill=Float32(0.0))
        self.fft_im = List[Float32](length=n_fft, fill=Float32(0.0))
        self.err_re = List[Float32](length=n_fft, fill=Float32(0.0))
        self.err_im = List[Float32](length=n_fft, fill=Float32(0.0))
        self.tmp_re = List[Float32](length=n_fft, fill=Float32(0.0))
        self.tmp_im = List[Float32](length=n_fft, fill=Float32(0.0))
        self.aligned_ref_scratch = List[Float32](length=b, fill=Float32(0.0))
        self.inst_pwr_scratch = List[Float32](length=n_fft, fill=Float32(0.0))
        self.blk_err_scratch = List[Float32](length=b, fill=Float32(0.0))
        self.mic_blk_scratch = List[Float32](length=b, fill=Float32(0.0))
        self.ref_blk_scratch = List[Float32](length=b, fill=Float32(0.0))

    def reset(mut self):
        var total_bins = self.num_partitions * self.fft_size
        for i in range(total_bins):
            self.w_re[i] = Float32(0.0)
            self.w_im[i] = Float32(0.0)
            self.x_re[i] = Float32(0.0)
            self.x_im[i] = Float32(0.0)
        for k in range(self.fft_size):
            self.bin_power[k] = Float32(0.01)
        for i in range(self.block_size):
            self.prev_ref_block[i] = Float32(0.0)
            self.mic_accum[i] = Float32(0.0)
            self.ref_accum[i] = Float32(0.0)
            self.w_time_head[i] = Float32(0.0)
        for i in range(AEC_DELAY_RING_SIZE):
            self.delay_ring[i] = Float32(0.0)
            self.mic_delay_ring[i] = Float32(0.0)
        self.part_head = 0
        self.accum_pos = 0
        self.delay_write_pos = 0
        self.aligned_delay_samples = 0
        self.estimated_delay_samples = 0
        self.delay_probe_counter = 0
        self.double_talk_active = False
        self.double_talk_freezes = 0
        self.blocks_processed = 0
        self.ref_power_ema = Float32(0.0)
        self.mic_power_ema = Float32(0.0)
        self.last_erle_db = Float32(0.0)

    def _estimate_coarse_delay(mut self):
        """Estimates coarse loudspeaker-to-mic delay via cross-correlation over `delay_ring`."""
        var win = 256
        var max_lag = 2048
        var best_lag = self.estimated_delay_samples
        var best_corr = Float32(0.0)
        var mic_e = Float32(1.0e-8)
        for i in range(win):
            var mv = self.mic_delay_ring[(self.delay_write_pos - 1 - i) & AEC_DELAY_RING_MASK]
            mic_e += mv * mv
        if mic_e < Float32(1.0e-4):
            return
        # Coarse scan (stride 16) followed by fine scan around best lag
        var coarse_best_lag = 0
        var coarse_best_val = Float32(0.0)
        var lag = 0
        while lag <= max_lag:
            var dot = Float32(0.0)
            var ref_e = Float32(1.0e-8)
            for i in range(0, win, 2):
                var mv = self.mic_delay_ring[(self.delay_write_pos - 1 - i) & AEC_DELAY_RING_MASK]
                var rv = self.delay_ring[(self.delay_write_pos - 1 - i - lag) & AEC_DELAY_RING_MASK]
                dot += mv * rv
                ref_e += rv * rv
            var corr = abs(dot) / sqrt(mic_e * ref_e)
            if corr > coarse_best_val:
                coarse_best_val = corr
                coarse_best_lag = lag
            lag += 16
        # Fine search +/- 16 samples around coarse peak
        var f_lo = max(0, coarse_best_lag - 16)
        var f_hi = min(max_lag, coarse_best_lag + 16)
        for fl in range(f_lo, f_hi + 1):
            var dot = Float32(0.0)
            var ref_e = Float32(1.0e-8)
            for i in range(win):
                var mv = self.mic_delay_ring[(self.delay_write_pos - 1 - i) & AEC_DELAY_RING_MASK]
                var rv = self.delay_ring[(self.delay_write_pos - 1 - i - fl) & AEC_DELAY_RING_MASK]
                dot += mv * rv
                ref_e += rv * rv
            var corr = abs(dot) / sqrt(mic_e * ref_e)
            if corr > best_corr:
                best_corr = corr
                best_lag = fl
        if best_corr > Float32(0.45):
            self.estimated_delay_samples = best_lag
            # Only shift coarse alignment when lag exceeds the PBFDAF filter tail margin
            var safe_window = max(self.block_size, self.taps - self.block_size * 2)
            if best_lag > safe_window:
                var target_shift = max(0, min(2048, best_lag - self.block_size))
                if abs(target_shift - self.aligned_delay_samples) >= self.block_size:
                    self.aligned_delay_samples = target_shift
                    # Clear stale partitions so PBFDAF re-converges cleanly at new aligned delay
                    var total_bins = self.num_partitions * self.fft_size
                    for i in range(total_bins):
                        self.w_re[i] = Float32(0.0)
                        self.w_im[i] = Float32(0.0)
                        self.x_re[i] = Float32(0.0)
                        self.x_im[i] = Float32(0.0)

    def _process_block_64(
        mut self,
        mic_blk: List[Float32],
        ref_blk: List[Float32],
        mut err_out: List[Float32],
    ):
        """Runs one 64-sample overlap-save PBFDAF step across all `num_partitions` partitions."""
        var b = self.block_size
        var n_fft = self.fft_size
        var p_cnt = self.num_partitions

        # 1. Push into delay history ring & read delay-aligned reference block (zero-alloc scratch)
        var mic_e = Float32(0.0)
        var ref_e = Float32(0.0)
        for i in range(b):
            var mv = mic_blk[i] if isfinite(mic_blk[i]) else Float32(0.0)
            var rv = ref_blk[i] if isfinite(ref_blk[i]) else Float32(0.0)
            self.delay_ring[self.delay_write_pos] = rv
            self.mic_delay_ring[self.delay_write_pos] = mv
            var r_aligned = self.delay_ring[(self.delay_write_pos - self.aligned_delay_samples) & AEC_DELAY_RING_MASK]
            self.delay_write_pos = (self.delay_write_pos + 1) & AEC_DELAY_RING_MASK
            self.aligned_ref_scratch[i] = r_aligned
            mic_e += mv * mv
            ref_e += r_aligned * r_aligned

        if self.auto_delay_align:
            self.delay_probe_counter += 1
            if self.blocks_processed >= 4 and (self.delay_probe_counter % 8 == 0):
                self._estimate_coarse_delay()

        # 2. Form 128-sample overlap-save reference frame [prev_ref_block | aligned_ref] and FFT
        for i in range(b):
            self.fft_re[i] = self.prev_ref_block[i]
            self.fft_im[i] = Float32(0.0)
            self.fft_re[b + i] = self.aligned_ref_scratch[i]
            self.fft_im[b + i] = Float32(0.0)
            self.prev_ref_block[i] = self.aligned_ref_scratch[i]
        fft_radix2(self.fft_re, self.fft_im, False)

        # Store spectrum into current partition ring slot `part_head`
        var head_off = self.part_head * n_fft
        for k in range(n_fft):
            self.x_re[head_off + k] = self.fft_re[k]
            self.x_im[head_off + k] = self.fft_im[k]

        # 3. Frequency-domain partitioned convolution: Y[k] = sum_p W[p,k] * X[(head - p) mod P, k]
        for k in range(n_fft):
            self.tmp_re[k] = Float32(0.0)
            self.tmp_im[k] = Float32(0.0)
        for p in range(p_cnt):
            var x_slot = (self.part_head - p) % p_cnt
            if x_slot < 0:
                x_slot += p_cnt
            var w_off = p * n_fft
            var x_off = x_slot * n_fft
            for k in range(n_fft):
                var wr = self.w_re[w_off + k]
                var wi = self.w_im[w_off + k]
                var xr = self.x_re[x_off + k]
                var xi = self.x_im[x_off + k]
                self.tmp_re[k] += wr * xr - wi * xi
                self.tmp_im[k] += wr * xi + wi * xr

        # IFFT -> keep last 64 linear-convolution samples
        fft_radix2(self.tmp_re, self.tmp_im, True)
        var err_e = Float32(0.0)
        var yhat_e = Float32(0.0)
        for i in range(b):
            var yhat = self.tmp_re[b + i]
            if not isfinite(yhat):
                yhat = Float32(0.0)
            var mv = mic_blk[i] if isfinite(mic_blk[i]) else Float32(0.0)
            var ev = max(Float32(-1.0), min(Float32(1.0), mv - yhat))
            err_out[i] = ev
            err_e += ev * ev
            yhat_e += yhat * yhat

        # 4. Double-talk detector (DTD): freeze adaptation when near-end speech dominates
        self.ref_power_ema = self.ref_power_ema * Float32(0.85) + ref_e * Float32(0.15)
        self.mic_power_ema = self.mic_power_ema * Float32(0.85) + mic_e * Float32(0.15)
        var ref_peak_e = max(ref_e, self.ref_power_ema)
        var is_dt = False
        if self.blocks_processed >= max(4, p_cnt // 2) and ref_peak_e > Float32(1.0e-6):
            # Geigel + residual near-end dominance check
            if mic_e > ref_peak_e * Float32(1.35) and err_e > yhat_e * Float32(1.8) and err_e > mic_e * Float32(0.55):
                is_dt = True
        self.double_talk_active = is_dt
        if is_dt:
            self.double_talk_freezes += 1
        elif ref_peak_e > Float32(1.0e-7):
            # 5. Zero-pad error [0..63 = 0, 64..127 = e] -> FFT -> NLMS partition update + gradient constraint
            for i in range(b):
                self.err_re[i] = Float32(0.0)
                self.err_im[i] = Float32(0.0)
                self.err_re[b + i] = err_out[i]
                self.err_im[b + i] = Float32(0.0)
            fft_radix2(self.err_re, self.err_im, False)

            # Overlap-save PBFDAF: `bin_power[k]` already sums across all `p_cnt` partitions
            # (with 2B-sample reference window vs B-sample error window -> stability bound < 2.0).
            var eff_mu = min(Float32(1.5), self.mu * Float32(2.2))
            var eps_floor = self.eps * Float32(n_fft)
            for k in range(n_fft):
                var x_pwr = Float32(0.0)
                for p in range(p_cnt):
                    var x_off = p * n_fft + k
                    var xr = self.x_re[x_off]
                    var xi = self.x_im[x_off]
                    x_pwr += xr * xr + xi * xi
                self.inst_pwr_scratch[k] = x_pwr
                var sp = self.bin_power[k] * Float32(0.6) + x_pwr * Float32(0.4)
                self.bin_power[k] = sp

            for p in range(p_cnt):
                var x_slot = (self.part_head - p) % p_cnt
                if x_slot < 0:
                    x_slot += p_cnt
                var w_off = p * n_fft
                var x_off = x_slot * n_fft
                for k in range(n_fft):
                    var denom = max(eps_floor, max(self.inst_pwr_scratch[k], self.bin_power[k]))
                    var step = eff_mu / denom
                    var er = self.err_re[k]
                    var ei = self.err_im[k]
                    var xr = self.x_re[x_off + k]
                    var xi = self.x_im[x_off + k]
                    # E * conj(X)
                    self.tmp_re[k] = (er * xr + ei * xi) * step
                    self.tmp_im[k] = (ei * xr - er * xi) * step
                # Exact linear-convolution gradient constraint: keep first 64 time taps, zero tail
                fft_radix2(self.tmp_re, self.tmp_im, True)
                for i in range(b):
                    var g_t = self.tmp_re[i]
                    self.tmp_re[i] = max(Float32(-0.5), min(Float32(0.5), g_t)) if isfinite(g_t) else Float32(0.0)
                    self.tmp_im[i] = Float32(0.0)
                    self.tmp_re[b + i] = Float32(0.0)
                    self.tmp_im[b + i] = Float32(0.0)
                fft_radix2(self.tmp_re, self.tmp_im, False)
                for k in range(n_fft):
                    self.w_re[w_off + k] += self.tmp_re[k]
                    self.w_im[w_off + k] += self.tmp_im[k]
                if p == 0:
                    for k in range(n_fft):
                        self.tmp_re[k] = self.w_re[w_off + k]
                        self.tmp_im[k] = self.w_im[w_off + k]
                    fft_radix2(self.tmp_re, self.tmp_im, True)
                    for i in range(b):
                        self.w_time_head[i] = max(Float32(-4.0), min(Float32(4.0), self.tmp_re[i]))

        self.part_head = (self.part_head + 1) % p_cnt
        self.blocks_processed += 1

    def _eval_partial_tail(
        mut self,
        mic_tail: List[Float32],
        ref_tail: List[Float32],
        count: Int,
        mut err_out: List[Float32],
    ):
        """Evaluates current PBFDAF weights on a `< 64`-sample tail without shifting partitions (zero latency)."""
        var b = self.block_size
        var n_fft = self.fft_size
        var p_cnt = self.num_partitions
        var tail_n = max(0, min(b, count))
        if tail_n == 0:
            return
        # Build [prev_ref_block[tail_n..63] | prev_tail | ref_tail] -> last `tail_n` samples of IFFT
        var keep = b - tail_n
        for i in range(b):
            self.fft_re[i] = self.prev_ref_block[i]
            self.fft_im[i] = Float32(0.0)
        for i in range(tail_n):
            var r_cur = ref_tail[i] if isfinite(ref_tail[i]) else Float32(0.0)
            var r_al = (
                r_cur
                if self.aligned_delay_samples == 0
                else self.delay_ring[(self.delay_write_pos - self.aligned_delay_samples + i) & AEC_DELAY_RING_MASK]
            )
            self.fft_re[b + i] = r_al
            self.fft_im[b + i] = Float32(0.0)
        for i in range(tail_n, b):
            self.fft_re[b + i] = Float32(0.0)
            self.fft_im[b + i] = Float32(0.0)
        fft_radix2(self.fft_re, self.fft_im, False)
        for k in range(n_fft):
            var wr = self.w_re[k]
            var wi = self.w_im[k]
            var xr = self.fft_re[k]
            var xi = self.fft_im[k]
            self.tmp_re[k] = wr * xr - wi * xi
            self.tmp_im[k] = wr * xi + wi * xr
        for p in range(1, p_cnt):
            var x_slot = (self.part_head - p) % p_cnt
            if x_slot < 0:
                x_slot += p_cnt
            var w_off = p * n_fft
            var x_off = x_slot * n_fft
            for k in range(n_fft):
                var wr = self.w_re[w_off + k]
                var wi = self.w_im[w_off + k]
                var xr = self.x_re[x_off + k]
                var xi = self.x_im[x_off + k]
                self.tmp_re[k] += wr * xr - wi * xi
                self.tmp_im[k] += wr * xi + wi * xr
        _ = keep
        fft_radix2(self.tmp_re, self.tmp_im, True)
        for i in range(tail_n):
            var mv = mic_tail[i] if isfinite(mic_tail[i]) else Float32(0.0)
            var yhat = self.tmp_re[b + i] if isfinite(self.tmp_re[b + i]) else Float32(0.0)
            err_out[i] = max(Float32(-1.0), min(Float32(1.0), mv - yhat))

    def _process_block_64_scratch(mut self):
        """Zero-alloc 64-sample PBFDAF step reading `self.mic_blk_scratch`/`self.ref_blk_scratch`
        and writing `self.blk_err_scratch` (`#062`)."""
        var b = self.block_size
        var n_fft = self.fft_size
        var p_cnt = self.num_partitions
        var mic_e = Float32(0.0)
        var ref_e = Float32(0.0)
        for i in range(b):
            var mv = self.mic_blk_scratch[i] if isfinite(self.mic_blk_scratch[i]) else Float32(0.0)
            var rv = self.ref_blk_scratch[i] if isfinite(self.ref_blk_scratch[i]) else Float32(0.0)
            self.delay_ring[self.delay_write_pos] = rv
            self.mic_delay_ring[self.delay_write_pos] = mv
            var r_aligned = self.delay_ring[(self.delay_write_pos - self.aligned_delay_samples) & AEC_DELAY_RING_MASK]
            self.delay_write_pos = (self.delay_write_pos + 1) & AEC_DELAY_RING_MASK
            self.aligned_ref_scratch[i] = r_aligned
            mic_e += mv * mv
            ref_e += r_aligned * r_aligned

        if self.auto_delay_align:
            self.delay_probe_counter += 1
            if self.blocks_processed >= 4 and (self.delay_probe_counter % 8 == 0):
                self._estimate_coarse_delay()

        for i in range(b):
            self.fft_re[i] = self.prev_ref_block[i]
            self.fft_im[i] = Float32(0.0)
            self.fft_re[b + i] = self.aligned_ref_scratch[i]
            self.fft_im[b + i] = Float32(0.0)
            self.prev_ref_block[i] = self.aligned_ref_scratch[i]
        fft_radix2(self.fft_re, self.fft_im, False)

        var head_off = self.part_head * n_fft
        for k in range(n_fft):
            self.x_re[head_off + k] = self.fft_re[k]
            self.x_im[head_off + k] = self.fft_im[k]
            self.tmp_re[k] = Float32(0.0)
            self.tmp_im[k] = Float32(0.0)
        for p in range(p_cnt):
            var x_slot = (self.part_head - p) % p_cnt
            if x_slot < 0:
                x_slot += p_cnt
            var w_off = p * n_fft
            var x_off = x_slot * n_fft
            for k in range(n_fft):
                var wr = self.w_re[w_off + k]
                var wi = self.w_im[w_off + k]
                var xr = self.x_re[x_off + k]
                var xi = self.x_im[x_off + k]
                self.tmp_re[k] += wr * xr - wi * xi
                self.tmp_im[k] += wr * xi + wi * xr

        fft_radix2(self.tmp_re, self.tmp_im, True)
        var err_e = Float32(0.0)
        var yhat_e = Float32(0.0)
        for i in range(b):
            var yhat = self.tmp_re[b + i]
            if not isfinite(yhat):
                yhat = Float32(0.0)
            var mv = self.mic_blk_scratch[i] if isfinite(self.mic_blk_scratch[i]) else Float32(0.0)
            var ev = max(Float32(-1.0), min(Float32(1.0), mv - yhat))
            self.blk_err_scratch[i] = ev
            err_e += ev * ev
            yhat_e += yhat * yhat

        self.ref_power_ema = self.ref_power_ema * Float32(0.85) + ref_e * Float32(0.15)
        self.mic_power_ema = self.mic_power_ema * Float32(0.85) + mic_e * Float32(0.15)
        var ref_peak_e = max(ref_e, self.ref_power_ema)
        var is_dt = False
        if self.blocks_processed >= max(4, p_cnt // 2) and ref_peak_e > Float32(1.0e-6):
            if mic_e > ref_peak_e * Float32(1.35) and err_e > yhat_e * Float32(1.8) and err_e > mic_e * Float32(0.55):
                is_dt = True
        self.double_talk_active = is_dt
        if is_dt:
            self.double_talk_freezes += 1
        elif ref_peak_e > Float32(1.0e-7):
            for i in range(b):
                self.err_re[i] = Float32(0.0)
                self.err_im[i] = Float32(0.0)
                self.err_re[b + i] = self.blk_err_scratch[i]
                self.err_im[b + i] = Float32(0.0)
            fft_radix2(self.err_re, self.err_im, False)
            var eff_mu = min(Float32(1.5), self.mu * Float32(2.2))
            var eps_floor = self.eps * Float32(n_fft)
            for k in range(n_fft):
                var x_pwr = Float32(0.0)
                for p in range(p_cnt):
                    var x_off = p * n_fft + k
                    var xr = self.x_re[x_off]
                    var xi = self.x_im[x_off]
                    x_pwr += xr * xr + xi * xi
                self.inst_pwr_scratch[k] = x_pwr
                self.bin_power[k] = self.bin_power[k] * Float32(0.6) + x_pwr * Float32(0.4)
            for p in range(p_cnt):
                var x_slot = (self.part_head - p) % p_cnt
                if x_slot < 0:
                    x_slot += p_cnt
                var w_off = p * n_fft
                var x_off = x_slot * n_fft
                for k in range(n_fft):
                    var denom = max(eps_floor, max(self.inst_pwr_scratch[k], self.bin_power[k]))
                    var step = eff_mu / denom
                    var er = self.err_re[k]
                    var ei = self.err_im[k]
                    var xr = self.x_re[x_off + k]
                    var xi = self.x_im[x_off + k]
                    self.tmp_re[k] = (er * xr + ei * xi) * step
                    self.tmp_im[k] = (ei * xr - er * xi) * step
                fft_radix2(self.tmp_re, self.tmp_im, True)
                for i in range(b):
                    var g_t = self.tmp_re[i]
                    self.tmp_re[i] = max(Float32(-0.5), min(Float32(0.5), g_t)) if isfinite(g_t) else Float32(0.0)
                    self.tmp_im[i] = Float32(0.0)
                    self.tmp_re[b + i] = Float32(0.0)
                    self.tmp_im[b + i] = Float32(0.0)
                fft_radix2(self.tmp_re, self.tmp_im, False)
                for k in range(n_fft):
                    self.w_re[w_off + k] += self.tmp_re[k]
                    self.w_im[w_off + k] += self.tmp_im[k]
                if p == 0:
                    for k in range(n_fft):
                        self.tmp_re[k] = self.w_re[w_off + k]
                        self.tmp_im[k] = self.w_im[w_off + k]
                    fft_radix2(self.tmp_re, self.tmp_im, True)
                    for i in range(b):
                        self.w_time_head[i] = max(Float32(-4.0), min(Float32(4.0), self.tmp_re[i]))
        self.part_head = (self.part_head + 1) % p_cnt
        self.blocks_processed += 1

    def _eval_partial_tail_scratch(mut self, count: Int):
        """Zero-alloc partial tail evaluation reading `self.mic_blk_scratch`/`self.ref_blk_scratch`
        and writing `self.blk_err_scratch` (`#062`)."""
        var b = self.block_size
        var n_fft = self.fft_size
        var p_cnt = self.num_partitions
        var tail_n = max(0, min(b, count))
        if tail_n == 0:
            return
        for i in range(b):
            self.fft_re[i] = self.prev_ref_block[i]
            self.fft_im[i] = Float32(0.0)
        for i in range(tail_n):
            var r_cur = self.ref_blk_scratch[i] if isfinite(self.ref_blk_scratch[i]) else Float32(0.0)
            var r_al = (
                r_cur
                if self.aligned_delay_samples == 0
                else self.delay_ring[(self.delay_write_pos - self.aligned_delay_samples + i) & AEC_DELAY_RING_MASK]
            )
            self.fft_re[b + i] = r_al
            self.fft_im[b + i] = Float32(0.0)
        for i in range(tail_n, b):
            self.fft_re[b + i] = Float32(0.0)
            self.fft_im[b + i] = Float32(0.0)
        fft_radix2(self.fft_re, self.fft_im, False)
        for k in range(n_fft):
            var wr = self.w_re[k]
            var wi = self.w_im[k]
            var xr = self.fft_re[k]
            var xi = self.fft_im[k]
            self.tmp_re[k] = wr * xr - wi * xi
            self.tmp_im[k] = wr * xi + wi * xr
        for p in range(1, p_cnt):
            var x_slot = (self.part_head - p) % p_cnt
            if x_slot < 0:
                x_slot += p_cnt
            var w_off = p * n_fft
            var x_off = x_slot * n_fft
            for k in range(n_fft):
                var wr = self.w_re[w_off + k]
                var wi = self.w_im[w_off + k]
                var xr = self.x_re[x_off + k]
                var xi = self.x_im[x_off + k]
                self.tmp_re[k] += wr * xr - wi * xi
                self.tmp_im[k] += wr * xi + wi * xr
        fft_radix2(self.tmp_re, self.tmp_im, True)
        for i in range(tail_n):
            var mv = self.mic_blk_scratch[i] if isfinite(self.mic_blk_scratch[i]) else Float32(0.0)
            var yhat = self.tmp_re[b + i] if isfinite(self.tmp_re[b + i]) else Float32(0.0)
            self.blk_err_scratch[i] = max(Float32(-1.0), min(Float32(1.0), mv - yhat))

    @always_inline
    def process_sample(mut self, mic: Float32, far_ref: Float32) -> Float32:
        var m = mic if isfinite(mic) else Float32(0.0)
        var r = far_ref if isfinite(far_ref) else Float32(0.0)
        self.mic_accum[self.accum_pos] = m
        self.ref_accum[self.accum_pos] = r
        self.accum_pos += 1
        if self.accum_pos >= self.block_size:
            for k in range(self.block_size):
                self.mic_blk_scratch[k] = self.mic_accum[k]
                self.ref_blk_scratch[k] = self.ref_accum[k]
            self._process_block_64_scratch()
            self.accum_pos = 0
            return self.blk_err_scratch[self.block_size - 1]
        var est = Float32(0.0)
        for k in range(min(self.block_size, self.accum_pos)):
            est += self.w_time_head[k] * self.ref_accum[self.accum_pos - 1 - k]
        return max(Float32(-1.0), min(Float32(1.0), m - est))

    def process_frame_into(mut self, mic_pcm: List[Int16], far_ref_pcm: List[Int16], mut out: List[Int16]):
        """Zero-allocation echo cancellation writing directly into caller-owned `out` (`#062`)."""
        var n = len(mic_pcm)
        if len(out) < n:
            out.resize(n, Int16(0))
        if n == 0:
            return
        var ref_n = len(far_ref_pcm)
        var b = self.block_size
        var mic_pwr = Float32(1.0e-9)
        var err_pwr = Float32(1.0e-9)

        var i = 0
        if self.accum_pos > 0:
            var need = b - self.accum_pos
            var take = min(need, n)
            for k in range(take):
                var m = Float32(Int(mic_pcm[k])) / Float32(32768.0)
                var r = Float32(Int(far_ref_pcm[k])) / Float32(32768.0) if k < ref_n else Float32(0.0)
                self.mic_accum[self.accum_pos + k] = m
                self.ref_accum[self.accum_pos + k] = r
                mic_pwr += m * m
            var prev_pos = self.accum_pos
            self.accum_pos += take
            if self.accum_pos == b:
                for k in range(b):
                    self.mic_blk_scratch[k] = self.mic_accum[k]
                    self.ref_blk_scratch[k] = self.ref_accum[k]
                self._process_block_64_scratch()
                for k in range(take):
                    var ev = self.blk_err_scratch[prev_pos + k]
                    err_pwr += ev * ev
                    out[k] = Int16(Int(max(Float32(-1.0), min(Float32(1.0), ev)) * Float32(32767.0)))
                self.accum_pos = 0
            else:
                for k in range(take):
                    self.mic_blk_scratch[k] = self.mic_accum[prev_pos + k]
                    self.ref_blk_scratch[k] = self.ref_accum[prev_pos + k]
                self._eval_partial_tail_scratch(take)
                for k in range(take):
                    var ev = self.blk_err_scratch[k]
                    err_pwr += ev * ev
                    out[k] = Int16(Int(max(Float32(-1.0), min(Float32(1.0), ev)) * Float32(32767.0)))
            i += take

        while i + b <= n:
            for k in range(b):
                var m = Float32(Int(mic_pcm[i + k])) / Float32(32768.0)
                var r = Float32(Int(far_ref_pcm[i + k])) / Float32(32768.0) if (i + k) < ref_n else Float32(0.0)
                self.mic_blk_scratch[k] = m
                self.ref_blk_scratch[k] = r
                mic_pwr += m * m
            self._process_block_64_scratch()
            for k in range(b):
                var ev = self.blk_err_scratch[k]
                err_pwr += ev * ev
                out[i + k] = Int16(Int(max(Float32(-1.0), min(Float32(1.0), ev)) * Float32(32767.0)))
            i += b

        var rem = n - i
        if rem > 0:
            for k in range(rem):
                var m = Float32(Int(mic_pcm[i + k])) / Float32(32768.0)
                var r = Float32(Int(far_ref_pcm[i + k])) / Float32(32768.0) if (i + k) < ref_n else Float32(0.0)
                self.mic_accum[k] = m
                self.ref_accum[k] = r
                self.mic_blk_scratch[k] = m
                self.ref_blk_scratch[k] = r
                mic_pwr += m * m
            self.accum_pos = rem
            self._eval_partial_tail_scratch(rem)
            for k in range(rem):
                var ev = self.blk_err_scratch[k]
                err_pwr += ev * ev
                out[i + k] = Int16(Int(max(Float32(-1.0), min(Float32(1.0), ev)) * Float32(32767.0)))

        if mic_pwr > err_pwr:
            self.last_erle_db = Float32(10.0) * log10(mic_pwr / err_pwr)
        else:
            self.last_erle_db = Float32(0.0)

    def process_frame(mut self, mic_pcm: List[Int16], far_ref_pcm: List[Int16]) -> List[Int16]:
        """Cancels far-end speaker echo from `mic_pcm` using 1024-tap PBFDAF over `far_ref_pcm`."""
        var out = List[Int16](length=len(mic_pcm), fill=Int16(0))
        self.process_frame_into(mic_pcm, far_ref_pcm, out)
        return out^


struct FarEndReferenceFifo(Copyable, Movable):
    """Fixed-capacity zero-allocation persistent far-end speaker reference FIFO for 1:1
    frame-aligned NLMS/PBFDAF acoustic echo cancellation (`#062`)."""

    var buf: List[Int16]
    var mask: Int
    var read_pos: Int
    var write_pos: Int
    var total_pushed: Int
    var total_popped: Int
    var dropped_samples: Int

    def __init__(out self, min_capacity: Int = 8192):
        var cap = 256
        while cap < min_capacity:
            cap <<= 1
        self.buf = List[Int16](length=cap, fill=Int16(0))
        self.mask = cap - 1
        self.read_pos = 0
        self.write_pos = 0
        self.total_pushed = 0
        self.total_popped = 0
        self.dropped_samples = 0

    def __init__(out self, *, copy: Self):
        self.buf = copy.buf.copy()
        self.mask = copy.mask
        self.read_pos = copy.read_pos
        self.write_pos = copy.write_pos
        self.total_pushed = copy.total_pushed
        self.total_popped = copy.total_popped
        self.dropped_samples = copy.dropped_samples

    @always_inline
    def capacity(self) -> Int:
        return self.mask + 1

    @always_inline
    def available(self) -> Int:
        return max(0, self.write_pos - self.read_pos)

    def clear(mut self):
        self.read_pos = 0
        self.write_pos = 0

    def push(mut self, samples: List[Int16], count: Int = -1) -> Int:
        """Appends `samples[0..n)` into the ring FIFO with zero heap allocation.
        If the FIFO overflows, advances `read_pos` to keep the freshest far-end samples."""
        var n = len(samples) if count < 0 else min(len(samples), max(0, count))
        if n <= 0:
            return 0
        var cap = self.capacity()
        var cur = self.write_pos - self.read_pos
        if cur + n > cap:
            var overflow = (cur + n) - cap
            self.read_pos += overflow
            self.dropped_samples += overflow
        for i in range(n):
            self.buf[(self.write_pos + i) & self.mask] = samples[i]
        self.write_pos += n
        self.total_pushed += n
        return n

    def pop_into(mut self, mut dst: List[Int16], count: Int) -> Int:
        """Drains up to `count` far-end samples 1:1 into preallocated `dst[0..count)`
        (zero-padding any trailing shortage without heap reallocation)."""
        var n = max(0, count)
        if len(dst) < n:
            dst.resize(n, Int16(0))
        var avail = self.available()
        var take = min(n, avail)
        for i in range(take):
            dst[i] = self.buf[(self.read_pos + i) & self.mask]
        for i in range(take, n):
            dst[i] = Int16(0)
        self.read_pos += take
        self.total_popped += take
        return take


struct HangoverVad(Copyable, ImplicitlyCopyable, Movable):
    """Adaptive noise-floor Voice Activity Detector with configurable syllable hangover."""

    var min_threshold: Float32
    var noise_floor: Float32
    var onset_mult: Float32
    var hangover_frames: Int
    var hangover_left: Int
    var is_speaking: Bool
    var smoothed_rms: Float32

    def __init__(
        out self,
        min_threshold: Float32 = 0.015,
        onset_mult: Float32 = 2.4,
        hangover_frames: Int = 8,
    ):
        self.min_threshold = max(Float32(0.002), min_threshold)
        self.noise_floor = self.min_threshold * Float32(0.35)
        self.onset_mult = max(Float32(1.2), onset_mult)
        self.hangover_frames = max(1, hangover_frames)
        self.hangover_left = 0
        self.is_speaking = False
        self.smoothed_rms = Float32(0.0)

    def reset(mut self):
        self.noise_floor = self.min_threshold * Float32(0.35)
        self.hangover_left = 0
        self.is_speaking = False
        self.smoothed_rms = Float32(0.0)

    def process_frame(mut self, pcm: List[Int16]) -> Bool:
        """Evaluates one PCM frame; returns True during active speech AND hangover tail."""
        var rms = voice_frame_rms(pcm)
        self.smoothed_rms = self.smoothed_rms * Float32(0.6) + rms * Float32(0.4)
        var thresh = max(self.min_threshold, self.noise_floor * self.onset_mult)
        if rms >= thresh:
            self.is_speaking = True
            self.hangover_left = self.hangover_frames
            return True
        # Slowly adapt noise floor only during non-onset quiet frames
        self.noise_floor = max(
            Float32(0.001),
            min(self.min_threshold * Float32(1.5), self.noise_floor * Float32(0.95) + rms * Float32(0.05)),
        )
        if self.hangover_left > 0:
            self.hangover_left -= 1
            self.is_speaking = True
            return True
        self.is_speaking = False
        return False


# ==============================================================================
# AOI Proximity / Team / Radio Voice Packet Framing & Filtering
# ==============================================================================

@always_inline
def _voip_put_u16(mut buf: List[UInt8], v: UInt16):
    buf.append(UInt8(v & UInt16(0xFF)))
    buf.append(UInt8((v >> UInt16(8)) & UInt16(0xFF)))


@always_inline
def _voip_put_u32(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & UInt32(0xFF)))
    buf.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    buf.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    buf.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


@always_inline
def _voip_put_f32(mut buf: List[UInt8], v: Float32):
    _voip_put_u32(buf, bitcast[DType.uint32](v))


@always_inline
def _voip_get_u16(buf: List[UInt8], off: Int) -> UInt16:
    return UInt16(buf[off]) | (UInt16(buf[off + 1]) << UInt16(8))


@always_inline
def _voip_get_u32(buf: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << UInt32(8))
        | (UInt32(buf[off + 2]) << UInt32(16))
        | (UInt32(buf[off + 3]) << UInt32(24))
    )


@always_inline
def _voip_get_f32(buf: List[UInt8], off: Int) -> Float32:
    return bitcast[DType.float32](_voip_get_u32(buf, off))


struct VoipChannelPacket(Copyable, Movable):
    """Framed spatial/team/radio VOIP network datagram wrapping an IMA-ADPCM payload."""

    var talker_id: UInt32
    var channel: UInt8
    var team_id: UInt16
    var seq: UInt16
    var pos: Vec3
    var max_range: Float32
    var adpcm_payload: List[UInt8]

    def __init__(
        out self,
        talker_id: UInt32 = 0,
        channel: UInt8 = VOIP_CH_PROXIMITY,
        team_id: UInt16 = 0,
        seq: UInt16 = 0,
        pos: Vec3 = Vec3(),
        max_range: Float32 = 30.0,
        var adpcm_payload: List[UInt8] = List[UInt8](),
    ):
        self.talker_id = talker_id
        self.channel = channel
        self.team_id = team_id
        self.seq = seq
        self.pos = pos
        self.max_range = max(Float32(0.5), max_range)
        self.adpcm_payload = adpcm_payload^

    def encode(self) -> List[UInt8]:
        var out = List[UInt8](capacity=VOIP_PKT_HEADER_BYTES + len(self.adpcm_payload))
        out.append(VOIP_PKT_MAGIC)
        out.append(VOIP_PKT_VERSION)
        out.append(self.channel)
        _voip_put_u32(out, self.talker_id)
        _voip_put_u16(out, self.team_id)
        _voip_put_u16(out, self.seq)
        _voip_put_f32(out, self.pos.x)
        _voip_put_f32(out, self.pos.y)
        _voip_put_f32(out, self.pos.z)
        _voip_put_f32(out, self.max_range)
        for i in range(len(self.adpcm_payload)):
            out.append(self.adpcm_payload[i])
        return out^

    @staticmethod
    def decode(data: List[UInt8]) -> Tuple[Bool, VoipChannelPacket]:
        var pkt = VoipChannelPacket()
        if len(data) < VOIP_PKT_HEADER_BYTES:
            return (False, pkt^)
        if data[0] != VOIP_PKT_MAGIC or data[1] != VOIP_PKT_VERSION:
            return (False, pkt^)
        pkt.channel = data[2]
        pkt.talker_id = _voip_get_u32(data, 3)
        pkt.team_id = _voip_get_u16(data, 7)
        pkt.seq = _voip_get_u16(data, 9)
        var px = _voip_get_f32(data, 11)
        var py = _voip_get_f32(data, 15)
        var pz = _voip_get_f32(data, 19)
        var mr = _voip_get_f32(data, 23)
        pkt.pos = Vec3(
            px if isfinite(px) else Float32(0.0),
            py if isfinite(py) else Float32(0.0),
            pz if isfinite(pz) else Float32(0.0),
        )
        pkt.max_range = max(Float32(0.5), mr) if isfinite(mr) else Float32(30.0)
        var plen = len(data) - VOIP_PKT_HEADER_BYTES
        pkt.adpcm_payload = List[UInt8](capacity=plen)
        for i in range(VOIP_PKT_HEADER_BYTES, len(data)):
            pkt.adpcm_payload.append(data[i])
        return (True, pkt^)


@fieldwise_init
struct VoipPeerAoi(Copyable, ImplicitlyCopyable, Movable):
    """Per-peer AOI spatial & channel subscription descriptor for voice routing."""

    var peer_id: UInt32
    var team_id: UInt16
    var pos: Vec3
    var muted: Bool
    var radio_subscribed: Bool


def filter_voip_aoi_recipients(pkt: VoipChannelPacket, peers: List[VoipPeerAoi]) -> List[UInt32]:
    """Server/relay AOI filter returning recipient `peer_id`s eligible to receive `pkt`
    (proximity range culling, team channel isolation, or global/team radio broadcast)."""
    var out = List[UInt32]()
    var max_r2 = pkt.max_range * pkt.max_range
    for i in range(len(peers)):
        var p = peers[i]
        if p.peer_id == pkt.talker_id or p.muted:
            continue
        if pkt.channel == VOIP_CH_PROXIMITY:
            var d = p.pos - pkt.pos
            var d2 = d.x * d.x + d.y * d.y + d.z * d.z
            if d2 <= max_r2:
                out.append(p.peer_id)
        elif pkt.channel == VOIP_CH_TEAM:
            if pkt.team_id != UInt16(0) and p.team_id == pkt.team_id:
                out.append(p.peer_id)
        elif pkt.channel == VOIP_CH_RADIO:
            if p.radio_subscribed and (pkt.team_id == UInt16(0) or p.team_id == pkt.team_id):
                out.append(p.peer_id)
    return out^


def spatial_voip_mix_stereo(
    pcm: List[Int16],
    speaker_pos: Vec3,
    listener_pos: Vec3,
    listener_right: Vec3,
    mut out_left: List[Float32],
    mut out_right: List[Float32],
    ref_dist: Float32 = 2.0,
    max_dist: Float32 = 30.0,
):
    """Attenuates and stereo-pans a mono speaker voice frame into `out_left` / `out_right`."""
    var delta = speaker_pos - listener_pos
    var dist = delta.length()
    if dist >= max_dist:
        return
    var gain = Float32(1.0)
    if dist > ref_dist:
        var denom = max(Float32(0.01), max_dist - ref_dist)
        var att = Float32(1.0) - (dist - ref_dist) / denom
        gain = max(Float32(0.0), att * att)
    var pan = Float32(0.0)
    if dist > Float32(1.0e-4):
        pan = max(Float32(-1.0), min(Float32(1.0), delta.normalized().dot(listener_right.normalized())))
    var g_l = gain * sqrt(Float32(0.5) * (Float32(1.0) - pan))
    var g_r = gain * sqrt(Float32(0.5) * (Float32(1.0) + pan))
    var n = min(len(pcm), min(len(out_left), len(out_right)))
    for i in range(n):
        var s = Float32(Int(pcm[i])) / Float32(32768.0)
        out_left[i] += s * g_l
        out_right[i] += s * g_r
