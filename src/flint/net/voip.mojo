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
from std.math import abs, max, min, sqrt

from flint.core.math import Vec3

comptime VOIP_SAMPLE_RATE: Int = 16000
comptime VOIP_FRAME_SAMPLES: Int = 320  # 20 ms at 16 kHz
comptime VOIP_MAX_FRAME_SAMPLES: Int = 4096
comptime VOIP_MAX_JITTER_CAPACITY: Int = 256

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


def decode_voice_frame(packet: List[UInt8]) -> Tuple[UInt16, List[Int16]]:
    """Decodes an IMA-ADPCM voice packet back to `(seq, List[Int16])`."""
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
    """Sequence-reordering jitter buffer with bounded sequence-window validation & concealment."""
    var slots: List[_JitterSlot]
    var next_play_seq: UInt16
    var primed: Bool
    var packets_received: Int
    var packets_concealed: Int
    var packets_dropped: Int

    def __init__(out self, capacity: Int = 16):
        var cap = max(4, min(VOIP_MAX_JITTER_CAPACITY, capacity))
        self.slots = List[_JitterSlot](capacity=cap)
        for _ in range(cap):
            self.slots.append(_JitterSlot())
        self.next_play_seq = UInt16(0)
        self.primed = False
        self.packets_received = 0
        self.packets_concealed = 0
        self.packets_dropped = 0

    def __init__(out self, *, copy: Self):
        self.slots = copy.slots.copy()
        self.next_play_seq = copy.next_play_seq
        self.primed = copy.primed
        self.packets_received = copy.packets_received
        self.packets_concealed = copy.packets_concealed
        self.packets_dropped = copy.packets_dropped

    def reset(mut self):
        for i in range(len(self.slots)):
            self.slots[i].valid = False
            self.slots[i].pcm.clear()
        self.next_play_seq = UInt16(0)
        self.primed = False

    def push_packet(mut self, packet: List[UInt8]):
        var dec = decode_voice_frame(packet)
        var seq = dec[0]
        if len(dec[1]) == 0:
            self.packets_dropped += 1
            return
        var cap = len(self.slots)
        if not self.primed:
            self.next_play_seq = seq
            self.primed = True
        else:
            var delta = _voip_seq_delta(seq, self.next_play_seq)
            # Enforce strict non-aliasing sequence window `[0, cap)` so stale/replayed or
            # far-future spoofed packets cannot overwrite buffered audio or starve playback.
            if delta < 0 or delta >= cap:
                self.packets_dropped += 1
                return
        var idx = Int(seq) % cap
        if self.slots[idx].valid and self.slots[idx].seq == seq:
            self.packets_dropped += 1
            return
        self.slots[idx].valid = True
        self.slots[idx].seq = seq
        self.slots[idx].pcm = dec[1].copy()
        self.packets_received += 1

    def pop_frame(mut self, fallback_samples: Int = VOIP_FRAME_SAMPLES) -> List[Int16]:
        var clamped_fallback = max(0, min(VOIP_MAX_FRAME_SAMPLES, fallback_samples))
        if not self.primed:
            return List[Int16](length=clamped_fallback, fill=Int16(0))
        var idx = Int(self.next_play_seq) % len(self.slots)
        if self.slots[idx].valid and self.slots[idx].seq == self.next_play_seq:
            self.slots[idx].valid = False
            self.next_play_seq = UInt16((Int(self.next_play_seq) + 1) & 0xFFFF)
            return self.slots[idx].pcm.copy()
        self.next_play_seq = UInt16((Int(self.next_play_seq) + 1) & 0xFFFF)
        self.packets_concealed += 1
        return List[Int16](length=clamped_fallback, fill=Int16(0))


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
