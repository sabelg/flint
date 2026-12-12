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
from std.math import abs, isfinite, max, min, sqrt
from std.memory import bitcast

from flint.audio.opus import (
    OPUS_MODE_CELT,
    OpusDecoder,
    OpusEncoder,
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
    """Convenience wrapper encoding a single mono wideband `Int16` voice frame using RFC 6716 Opus."""
    var sr = sample_rate if (sample_rate == 16000 or sample_rate == 24000 or sample_rate == 48000) else 24000
    var enc = OpusEncoder(sr, 1, max(64, len(pcm)), bitrate_bps, OPUS_MODE_CELT)
    return encode_voice_frame_opus_with(enc, pcm, seq, aead_key, nonce_salt)


def decode_voice_frame_opus_with(
    mut dec: OpusDecoder,
    packet: List[UInt8],
    aead_key: Optional[AeadKey] = None,
    nonce_salt: UInt32 = 0,
) -> Tuple[UInt16, List[Int16]]:
    """Decodes an RFC 6716 Opus (optionally AEAD-encrypted) VOIP frame using a persistent `OpusDecoder`."""
    if len(packet) < 8:
        return (UInt16(0), List[Int16]())
    var seq = UInt16(packet[0]) | (UInt16(packet[1]) << UInt16(8))
    var sr = Int(packet[2]) * 1000
    var magic = packet[3]
    var opus_payload = List[UInt8]()
    if magic == VOIP_FRAME_MAGIC_OPUS_AEAD:
        if not aead_key or len(packet) < 4 + AEAD_TAG_BYTES + 4:
            return (seq, List[Int16]())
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
        if not ok:
            return (seq, List[Int16]())
    elif magic == VOIP_FRAME_MAGIC_OPUS:
        opus_payload = List[UInt8](capacity=len(packet) - 4)
        for i in range(4, len(packet)):
            opus_payload.append(packet[i])
    else:
        return (seq, List[Int16]())
    if sr > 0 and dec.sample_rate != sr:
        dec.sample_rate = sr
    var res = dec.decode_frame_i16(opus_payload)
    if not res[0]:
        return (seq, List[Int16]())
    return (seq, res[3].copy())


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

    def __init__(out self):
        self.valid = False
        self.seq = UInt16(0)
        self.pcm = List[Int16]()

    def __init__(out self, *, copy: Self):
        self.valid = copy.valid
        self.seq = copy.seq
        self.pcm = copy.pcm.copy()


@always_inline
def _voip_seq_delta(seq: UInt16, base: UInt16) -> Int:
    """Signed modular 16-bit sequence distance `seq - base` in `[-32768, 32767]`."""
    var diff = (Int(seq) - Int(base)) & 0xFFFF
    return diff - 65536 if diff >= 32768 else diff


struct VoipJitterBuffer(Copyable, Movable):
    """Adaptive sequence-reordering jitter buffer with bounded sequence-window validation
    and pitch-synchronous LPC/waveform Packet-Loss Concealment (PLC)."""
    var slots: List[_JitterSlot]
    var next_play_seq: UInt16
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

    def __init__(out self, capacity: Int = 16, target_delay_frames: Int = 2, sample_rate: Int = VOIP_SAMPLE_RATE):
        var cap = max(4, min(VOIP_MAX_JITTER_CAPACITY, capacity))
        self.slots = List[_JitterSlot](capacity=cap)
        for _ in range(cap):
            self.slots.append(_JitterSlot())
        self.next_play_seq = UInt16(0)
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
        self.plc_pitch_period = 80
        self.plc_phase = 0
        self.lpc_a = Array[Float32, 4](fill=Float32(0.0))
        self.opus_decoder = OpusDecoder(sample_rate, 1)

    def __init__(out self, *, copy: Self):
        self.slots = copy.slots.copy()
        self.next_play_seq = copy.next_play_seq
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

    def reset(mut self):
        for i in range(len(self.slots)):
            self.slots[i].valid = False
            self.slots[i].pcm.clear()
        self.next_play_seq = UInt16(0)
        self.primed = False
        self.jitter_est_frames = Float32(0.5)
        self.target_delay_frames = 2
        self.has_last_pushed = False
        self.has_seq_anchor = False
        self.last_good_pcm.clear()
        self.plc_streak = 0
        self.plc_pitch_period = 80
        self.plc_phase = 0
        self.lpc_a = Array[Float32, 4](fill=Float32(0.0))
        self.opus_decoder.reset()

    def buffered_count(self) -> Int:
        var c = 0
        for i in range(len(self.slots)):
            if self.slots[i].valid:
                c += 1
        return c

    def _analyze_plc_model(mut self, pcm: List[Int16]):
        """Extracts pitch period (normalized autocorrelation) + 4th-order Levinson-Durbin LPC."""
        var n = len(pcm)
        if n < 32:
            return
        # 1. Pitch period lag search in [20..120] (~133 Hz to 800 Hz at 16 kHz)
        var max_lag = min(120, n // 2)
        var min_lag = min(20, max_lag)
        var best_lag = min(max(20, self.plc_pitch_period), max_lag)
        var best_corr = Float32(-1.0)
        var step_lag = 1
        var lag = min_lag
        while lag <= max_lag:
            var num = Float32(0.0)
            var den_a = Float32(1.0e-6)
            var den_b = Float32(1.0e-6)
            var wlen = min(n - lag, 160)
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
        var start_i = max(0, n - 160)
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
        var dec: Tuple[UInt16, List[Int16]]
        if len(packet) >= 8 and (packet[3] == VOIP_FRAME_MAGIC_OPUS or packet[3] == VOIP_FRAME_MAGIC_OPUS_AEAD):
            dec = decode_voice_frame_opus_with(self.opus_decoder, packet, aead_key, nonce_salt)
        else:
            dec = decode_voice_frame(packet, aead_key, nonce_salt)
        var seq = dec[0]
        if len(dec[1]) == 0:
            self.packets_dropped += 1
            return
        var cap = len(self.slots)
        if not self.has_seq_anchor:
            self.next_play_seq = seq
            self.has_seq_anchor = True
        else:
            var delta = _voip_seq_delta(seq, self.next_play_seq)
            # Before playout has started (`not self.primed`), allow an earlier out-of-order
            # packet within `(-cap/2, 0)` to pull the playout anchor back so it plays in order.
            if not self.primed and delta < 0 and (-delta) < (cap // 2):
                self.next_play_seq = seq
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
        self.slots[idx].pcm = dec[1].copy()
        self.packets_received += 1
        # Enforce playout buffering: only mark `primed = True` once `target_delay_frames` are queued!
        if not self.primed and self.buffered_count() >= self.target_delay_frames:
            self.primed = True

    def pop_frame(mut self, fallback_samples: Int = VOIP_FRAME_SAMPLES) -> List[Int16]:
        var clamped_fallback = max(0, min(VOIP_MAX_FRAME_SAMPLES, fallback_samples))
        if not self.primed:
            if self.has_seq_anchor and self.buffered_count() >= self.target_delay_frames:
                self.primed = True
            else:
                return List[Int16](length=clamped_fallback, fill=Int16(0))
        var idx = Int(self.next_play_seq) % len(self.slots)
        if self.slots[idx].valid and self.slots[idx].seq == self.next_play_seq:
            self.slots[idx].valid = False
            self.next_play_seq = UInt16((Int(self.next_play_seq) + 1) & 0xFFFF)
            var frame = self.slots[idx].pcm.copy()
            self.last_good_pcm = frame.copy()
            self._analyze_plc_model(frame)
            self.plc_streak = 0
            self.plc_phase = 0
            return frame^
        self.next_play_seq = UInt16((Int(self.next_play_seq) + 1) & 0xFFFF)
        self.packets_concealed += 1
        self.plc_streak += 1
        return self._conceal_frame(clamped_fallback)


# ==============================================================================
# Lightweight NLMS Acoustic Echo Canceller (AEC) & Hangover VAD
# ==============================================================================

struct NlmsEchoCanceller(Copyable, Movable):
    """Normalized Least Mean Squares (NLMS) adaptive FIR acoustic echo canceller."""

    var taps: Int
    var mu: Float32
    var eps: Float32
    var weights: List[Float32]
    var ref_ring: List[Float32]
    var pos: Int
    var last_erle_db: Float32

    def __init__(out self, taps: Int = 64, mu: Float32 = 0.25, eps: Float32 = 1.0e-4):
        var t = max(8, min(256, taps))
        self.taps = t
        self.mu = max(Float32(0.01), min(Float32(1.0), mu))
        self.eps = max(Float32(1.0e-6), eps)
        self.weights = List[Float32](length=t, fill=Float32(0.0))
        self.ref_ring = List[Float32](length=t, fill=Float32(0.0))
        self.pos = 0
        self.last_erle_db = Float32(0.0)

    def reset(mut self):
        for i in range(self.taps):
            self.weights[i] = Float32(0.0)
            self.ref_ring[i] = Float32(0.0)
        self.pos = 0
        self.last_erle_db = Float32(0.0)

    @always_inline
    def process_sample(mut self, mic: Float32, far_ref: Float32) -> Float32:
        var m = mic if isfinite(mic) else Float32(0.0)
        var r = far_ref if isfinite(far_ref) else Float32(0.0)
        self.ref_ring[self.pos] = r
        var est = Float32(0.0)
        var norm = self.eps
        var idx = self.pos
        for k in range(self.taps):
            var xk = self.ref_ring[idx]
            est += self.weights[k] * xk
            norm += xk * xk
            idx = idx - 1 if idx > 0 else self.taps - 1
        var err = m - est
        var step = (self.mu * err) / norm
        idx = self.pos
        for k in range(self.taps):
            var w = self.weights[k] + step * self.ref_ring[idx]
            self.weights[k] = max(Float32(-4.0), min(Float32(4.0), w))
            idx = idx - 1 if idx > 0 else self.taps - 1
        self.pos = (self.pos + 1) % self.taps
        return max(Float32(-1.0), min(Float32(1.0), err))

    def process_frame(mut self, mic_pcm: List[Int16], far_ref_pcm: List[Int16]) -> List[Int16]:
        """Cancels far-end speaker echo from `mic_pcm` using `far_ref_pcm`."""
        var n = len(mic_pcm)
        var out = List[Int16](capacity=n)
        var mic_pwr = Float32(1.0e-9)
        var err_pwr = Float32(1.0e-9)
        var ref_n = len(far_ref_pcm)
        for i in range(n):
            var m = Float32(Int(mic_pcm[i])) / Float32(32768.0)
            var r = Float32(Int(far_ref_pcm[i])) / Float32(32768.0) if i < ref_n else Float32(0.0)
            var e = self.process_sample(m, r)
            mic_pwr += m * m
            err_pwr += e * e
            out.append(Int16(Int(max(Float32(-1.0), min(Float32(1.0), e)) * Float32(32767.0))))
        if mic_pwr > err_pwr:
            # Approximate 10*log10(mic_pwr / err_pwr) via ratio
            self.last_erle_db = Float32(10.0) * (mic_pwr / err_pwr - Float32(1.0))
        else:
            self.last_erle_db = Float32(0.0)
        return out^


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
