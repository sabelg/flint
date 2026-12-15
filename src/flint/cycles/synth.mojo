"""Sound engine for `flint.cycles`: turns pattern events into audio.

Built on Flint's own DSP (`flint.platform.dsp`): PolyBLEP oscillators, the
Cytomic SVF for `cutoff`/`hcutoff`/`resonance`, the FDN reverb for `room`,
modal resonators for bells/gongs/timpani, tube saturation for drums.

Sounds are looked up in this order:
  1. a sample folder `<root>/<s>/*.wav` (SuperDirt layout, `n` picks the file),
     with root from `$FLINT_CYCLES_SAMPLES`, else SuperCollider's
     `~/.local/share/SuperCollider/downloaded-quarks/Dirt-Samples`, else `./samples`;
  2. a built-in synthesized voice (drums: bd sn hh oh cp cb rim lt mt ht cr;
     synths: sine saw square tri supersaw bass acid pluck pad fm superpiano
     bell gong timpani noise — see `voice_kind`).
"""
from std.math import sin, exp, floor, sqrt, isfinite
from flint.platform.dsp import (
    CytomicSVF, ModalResonator, StereoReverbFDN, hash_white_noise, poly_blep_saw, poly_blep_pulse,
    soft_clip_tanh, tube_saturate, equal_power_gains,
)
from flint.platform.audio import load_wav
from flint.platform.os import env_value, list_directory, file_stamp, write_bytes
from flint.cycles.pattern import (
    Frac, Params, Event, PatternQueryArena, P_N, P_NOTE, P_GAIN, P_PAN, P_SPEED, P_CUTOFF, P_RESONANCE, P_HCUTOFF,
    P_ROOM, P_SIZE, P_SHAPE, P_CRUSH, P_LEGATO, P_ATTACK, P_RELEASE, P_DELAY, P_DELAYTIME, P_DELAYFB, P_COARSE,
    P_BEGIN, P_END, P_SUSTAIN, P_CTRL, P_CTRL_AMT, P_ORBIT, P_LFO_RATE, P_LFO_DEPTH, P_FM_RATIO, P_FM_INDEX, P_DECAY,
)
from flint.cycles.script import (
    Program, run_program,
    UGEN_OSC_SIN, UGEN_OSC_SAW, UGEN_OSC_SQR, UGEN_OSC_TRI, UGEN_OSC_NOISE,
    UGEN_SVF_LP, UGEN_SVF_HP, UGEN_SVF_BP, UGEN_ENV_ADSR, UGEN_FM,
    UGEN_DELAY, UGEN_MIX, UGEN_GAIN, UGEN_LFO, UGEN_WAVEFOLD,
    MAX_UGEN_NODES, UgenNodeSpec, SynthDef,
)

comptime TAU: Float32 = 6.283185307179586

comptime VK_NONE: Int = -1
comptime VK_SAMPLE: Int = 0
comptime VK_BD: Int = 1
comptime VK_SN: Int = 2
comptime VK_HH: Int = 3
comptime VK_OH: Int = 4
comptime VK_CP: Int = 5
comptime VK_CB: Int = 6
comptime VK_TOM: Int = 7
comptime VK_RIM: Int = 8
comptime VK_CRASH: Int = 9
comptime VK_BELL: Int = 10
comptime VK_TIMPANI: Int = 11
comptime VK_SINE: Int = 20
comptime VK_SAW: Int = 21
comptime VK_SQUARE: Int = 22
comptime VK_TRI: Int = 23
comptime VK_SUPERSAW: Int = 24
comptime VK_BASS: Int = 25
comptime VK_PLUCK: Int = 26
comptime VK_PAD: Int = 27
comptime VK_FM: Int = 28
comptime VK_NOISE: Int = 29
comptime VK_UGEN: Int = 30

# ---- Arena-Compiled Modular UgenGraph / SynthDef (`UgenNodeSpec` & `SynthDef` re-exported from `flint.cycles.script`) ----
comptime UGEN_BLOCK_SIZE: Int = 16
comptime MAX_UGEN_DELAY_SLOTS: Int = 32
comptime MAX_UGEN_DELAY_LEN: Int = 4800
comptime MAX_FX_ORBITS: Int = 8


struct UgenGraphState(Copyable, Movable):
    """Per-voice zero-allocation state for evaluating a compiled `SynthDef`."""

    var phases: Array[Float32, MAX_UGEN_NODES]
    var phases2: Array[Float32, MAX_UGEN_NODES]
    var svfs: Array[CytomicSVF, MAX_UGEN_NODES]
    var delay_slot: Int
    var delay_pos: Int

    def __init__(out self):
        self.phases = Array[Float32, MAX_UGEN_NODES](fill=0.0)
        self.phases2 = Array[Float32, MAX_UGEN_NODES](fill=0.0)
        self.svfs = Array[CytomicSVF, MAX_UGEN_NODES](fill=CytomicSVF())
        self.delay_slot = -1
        self.delay_pos = 0


def _eval_ugen_block_simd(
    sd: SynthDef,
    mut st: UgenGraphState,
    mut delay_pool: List[Float32],
    delay_stride: Int,
    base_freq: Float32,
    sr: Float32,
    start_t: Int,
    gate_frames: Int,
    release_frames: Int,
    noise_seed: Int,
    fm_ratio_override: Float32,
    fm_index_override: Float32,
    decay_override: Float32,
    lfo_rate_override: Float32,
    lfo_depth_override: Float32,
    cutoff_scale: Float32,
    mut out_block: Array[Float32, UGEN_BLOCK_SIZE],
):
    """Evaluates a compiled `SynthDef` topological arena for `UGEN_BLOCK_SIZE` (16) samples
    using `SIMD[DType.float32, 4]` vector passes and zero heap allocations."""
    var bufs = Array[Float32, MAX_UGEN_NODES * UGEN_BLOCK_SIZE](fill=0.0)
    var inv_sr = Float32(1.0) / max(Float32(1.0), sr)
    var nc = min(sd.node_count, MAX_UGEN_NODES)
    for ni in range(nc):
        var spec = sd.nodes[ni]
        var op = spec.op
        var dst_off = ni * UGEN_BLOCK_SIZE
        var src_a = spec.in_a * UGEN_BLOCK_SIZE
        var src_b = spec.in_b * UGEN_BLOCK_SIZE
        if op == UGEN_OSC_SIN:
            var ratio = spec.p0 if spec.p0 > Float32(0.0) else Float32(1.0)
            var det = Float32(2.0) ** (spec.p1 / Float32(1200.0))
            var inc = base_freq * ratio * det * inv_sr
            var ph = st.phases[ni]
            if spec.in_a >= 0:
                for s in range(UGEN_BLOCK_SIZE):
                    ph = wrap01(ph + inc)
                    bufs[dst_off + s] = sin(ph * TAU + bufs[src_a + s])
            else:
                for s in range(UGEN_BLOCK_SIZE):
                    ph = wrap01(ph + inc)
                    bufs[dst_off + s] = sin(ph * TAU)
            st.phases[ni] = ph
        elif op == UGEN_OSC_SAW:
            var ratio = spec.p0 if spec.p0 > Float32(0.0) else Float32(1.0)
            var det = Float32(2.0) ** (spec.p1 / Float32(1200.0))
            var inc = base_freq * ratio * det * inv_sr
            var ph = st.phases[ni]
            for s in range(UGEN_BLOCK_SIZE):
                var dt = inc
                if spec.in_a >= 0:
                    dt = max(Float32(0.0), inc * (Float32(1.0) + bufs[src_a + s] * Float32(0.5)))
                ph = wrap01(ph + dt)
                bufs[dst_off + s] = poly_blep_saw(ph, dt)
            st.phases[ni] = ph
        elif op == UGEN_OSC_SQR:
            var ratio = spec.p0 if spec.p0 > Float32(0.0) else Float32(1.0)
            var det = Float32(2.0) ** (spec.p1 / Float32(1200.0))
            var pw = max(Float32(0.05), min(Float32(0.95), spec.p2 if spec.p2 > Float32(0.0) else Float32(0.5)))
            var inc = base_freq * ratio * det * inv_sr
            var ph = st.phases[ni]
            for s in range(UGEN_BLOCK_SIZE):
                ph = wrap01(ph + inc)
                bufs[dst_off + s] = poly_blep_pulse(ph, inc, pw)
            st.phases[ni] = ph
        elif op == UGEN_OSC_TRI:
            var ratio = spec.p0 if spec.p0 > Float32(0.0) else Float32(1.0)
            var det = Float32(2.0) ** (spec.p1 / Float32(1200.0))
            var inc = base_freq * ratio * det * inv_sr
            var ph = st.phases[ni]
            for s in range(UGEN_BLOCK_SIZE):
                ph = wrap01(ph + inc)
                bufs[dst_off + s] = Float32(1.0) - Float32(4.0) * abs(ph - Float32(0.5))
            st.phases[ni] = ph
        elif op == UGEN_OSC_NOISE:
            var g = spec.p0 if spec.p0 > Float32(0.0) else Float32(0.5)
            for s in range(UGEN_BLOCK_SIZE):
                bufs[dst_off + s] = hash_white_noise(noise_seed + (start_t + s) * 7 + ni * 131) * g
        elif op == UGEN_LFO:
            var rate = lfo_rate_override if lfo_rate_override > Float32(0.0) else spec.p0
            var depth = lfo_depth_override if lfo_depth_override > Float32(0.0) else spec.p1
            var inc = max(Float32(0.0), rate) * inv_sr
            var ph = st.phases[ni]
            var shape = Int(spec.p2)
            for s in range(UGEN_BLOCK_SIZE):
                ph = wrap01(ph + inc)
                var lv: Float32
                if shape == 1:
                    lv = Float32(1.0) - Float32(4.0) * abs(ph - Float32(0.5))
                elif shape == 2:
                    lv = Float32(2.0) * ph - Float32(1.0)
                else:
                    lv = sin(ph * TAU)
                bufs[dst_off + s] = lv * depth
            st.phases[ni] = ph
        elif op == UGEN_ENV_ADSR:
            var a_s = max(Float32(0.0005), spec.p0)
            var d_s = max(Float32(0.001), decay_override if decay_override > Float32(0.0) else spec.p1)
            var sus = max(Float32(0.0), min(Float32(1.0), spec.p2))
            var r_s = max(Float32(0.001), spec.p3)
            var a_fr = a_s * sr
            var d_fr = d_s * sr
            var r_fr = max(Float32(1.0), min(Float32(max(1, release_frames)), r_s * sr))
            for s in range(UGEN_BLOCK_SIZE):
                var tf = Float32(start_t + s)
                var env_v: Float32
                if tf < a_fr:
                    env_v = tf / a_fr
                elif tf < a_fr + d_fr:
                    var u = (tf - a_fr) / d_fr
                    env_v = Float32(1.0) - u * (Float32(1.0) - sus)
                else:
                    env_v = sus
                if start_t + s >= gate_frames:
                    var ru = Float32(start_t + s - gate_frames) / r_fr
                    var rel_m = max(Float32(0.0), Float32(1.0) - ru)
                    env_v *= rel_m * rel_m
                bufs[dst_off + s] = env_v
        elif op == UGEN_FM:
            var c_rat = spec.p0 if spec.p0 > Float32(0.0) else Float32(1.0)
            var m_rat = fm_ratio_override if fm_ratio_override > Float32(0.0) else (spec.p1 if spec.p1 > Float32(0.0) else Float32(2.0))
            var idx0 = fm_index_override if fm_index_override >= Float32(0.0) else spec.p2
            var idx_dec = max(Float32(0.0), spec.p3)
            var c_inc = base_freq * c_rat * inv_sr
            var m_inc = base_freq * m_rat * inv_sr
            var ph_c = st.phases[ni]
            var ph_m = st.phases2[ni]
            for s in range(UGEN_BLOCK_SIZE):
                var ts = Float32(start_t + s) * inv_sr
                var idx = idx0 * exp(-ts * idx_dec)
                if spec.in_a >= 0:
                    idx *= bufs[src_a + s]
                ph_c = wrap01(ph_c + c_inc)
                ph_m = wrap01(ph_m + m_inc)
                bufs[dst_off + s] = sin(ph_c * TAU + sin(ph_m * TAU) * idx)
            st.phases[ni] = ph_c
            st.phases2[ni] = ph_m
        elif op == UGEN_SVF_LP or op == UGEN_SVF_HP or op == UGEN_SVF_BP:
            var mod_v = bufs[src_b] * spec.p2 if spec.in_b >= 0 else Float32(0.0)
            var fc = max(Float32(25.0), min(sr * Float32(0.44), (spec.p0 + mod_v) * cutoff_scale))
            var q = max(Float32(0.5), min(Float32(16.0), spec.p1))
            st.svfs[ni].set_params(fc, q, sr)
            if spec.in_a >= 0:
                for s in range(UGEN_BLOCK_SIZE):
                    var inp = bufs[src_a + s]
                    _ = st.svfs[ni].process(inp)
                    if op == UGEN_SVF_LP:
                        bufs[dst_off + s] = st.svfs[ni].lp
                    elif op == UGEN_SVF_HP:
                        bufs[dst_off + s] = st.svfs[ni].hp
                    else:
                        bufs[dst_off + s] = st.svfs[ni].bp
        elif op == UGEN_DELAY:
            var d_samp = max(1, min(delay_stride - 1, Int(spec.p0 * Float32(0.001) * sr)))
            var fb = max(Float32(0.0), min(Float32(0.94), spec.p1))
            var mix = max(Float32(0.0), min(Float32(1.0), spec.p2))
            if st.delay_slot >= 0 and delay_stride > 1 and spec.in_a >= 0:
                var base = st.delay_slot * delay_stride
                var dp = st.delay_pos
                for s in range(UGEN_BLOCK_SIZE):
                    var inp = bufs[src_a + s]
                    var rpos = (dp - d_samp + delay_stride) % delay_stride
                    var delayed = delay_pool[base + rpos]
                    delay_pool[base + dp] = soft_clip_tanh(inp + delayed * fb)
                    dp = (dp + 1) % delay_stride
                    bufs[dst_off + s] = inp * (Float32(1.0) - mix) + delayed * mix
                st.delay_pos = dp
            elif spec.in_a >= 0:
                for s in range(UGEN_BLOCK_SIZE):
                    bufs[dst_off + s] = bufs[src_a + s]
        elif op == UGEN_MIX:
            var ga = SIMD[DType.float32, 4](spec.p0)
            var gb = SIMD[DType.float32, 4](spec.p1)
            for blk in range(0, UGEN_BLOCK_SIZE, 4):
                var va = SIMD[DType.float32, 4](0.0)
                var vb = SIMD[DType.float32, 4](0.0)
                if spec.in_a >= 0:
                    va = SIMD[DType.float32, 4](
                        bufs[src_a + blk], bufs[src_a + blk + 1], bufs[src_a + blk + 2], bufs[src_a + blk + 3]
                    )
                if spec.in_b >= 0:
                    vb = SIMD[DType.float32, 4](
                        bufs[src_b + blk], bufs[src_b + blk + 1], bufs[src_b + blk + 2], bufs[src_b + blk + 3]
                    )
                var vr = va * ga + vb * gb
                bufs[dst_off + blk] = vr[0]
                bufs[dst_off + blk + 1] = vr[1]
                bufs[dst_off + blk + 2] = vr[2]
                bufs[dst_off + blk + 3] = vr[3]
        elif op == UGEN_GAIN:
            var g = SIMD[DType.float32, 4](spec.p0)
            if spec.in_a >= 0:
                for blk in range(0, UGEN_BLOCK_SIZE, 4):
                    var va = SIMD[DType.float32, 4](
                        bufs[src_a + blk], bufs[src_a + blk + 1], bufs[src_a + blk + 2], bufs[src_a + blk + 3]
                    )
                    if spec.in_b >= 0:
                        var vm = SIMD[DType.float32, 4](
                            bufs[src_b + blk], bufs[src_b + blk + 1], bufs[src_b + blk + 2], bufs[src_b + blk + 3]
                        )
                        va = va * vm
                    var vr = va * g
                    bufs[dst_off + blk] = vr[0]
                    bufs[dst_off + blk + 1] = vr[1]
                    bufs[dst_off + blk + 2] = vr[2]
                    bufs[dst_off + blk + 3] = vr[3]
        elif op == UGEN_WAVEFOLD:
            var drv = SIMD[DType.float32, 4](max(Float32(0.5), spec.p0))
            if spec.in_a >= 0:
                for blk in range(0, UGEN_BLOCK_SIZE, 4):
                    var va = SIMD[DType.float32, 4](
                        bufs[src_a + blk], bufs[src_a + blk + 1], bufs[src_a + blk + 2], bufs[src_a + blk + 3]
                    ) * drv
                    # Symmetric triangle wavefold in [-1, 1] via SIMD math
                    var shifted = (va + Float32(1.0)) * Float32(0.25)
                    var frac = shifted - floor(shifted)
                    var folded = Float32(1.0) - Float32(4.0) * abs(frac - Float32(0.5))
                    bufs[dst_off + blk] = folded[0]
                    bufs[dst_off + blk + 1] = folded[1]
                    bufs[dst_off + blk + 2] = folded[2]
                    bufs[dst_off + blk + 3] = folded[3]
    var out_idx = sd.out_node if (sd.out_node >= 0 and sd.out_node < nc) else (nc - 1)
    if out_idx >= 0:
        var off = out_idx * UGEN_BLOCK_SIZE
        for s in range(UGEN_BLOCK_SIZE):
            out_block[s] = bufs[off + s]
    else:
        for s in range(UGEN_BLOCK_SIZE):
            out_block[s] = Float32(0.0)


struct FxOrbit(Movable):
    """Per-track isolated FX orbit (FDN reverb + stereo ping-pong delay + pre-allocated send buffers)
    so independent tracks never clobber each other's `size`, `delaytime`, or `delayfb`."""

    var reverb: StereoReverbFDN
    var delay_l: List[Float32]
    var delay_r: List[Float32]
    var delay_idx: Int
    var delay_time: Float32
    var delay_fb: Float32
    var send_l: List[Float32]
    var send_r: List[Float32]
    var dsend_l: List[Float32]
    var dsend_r: List[Float32]
    var has_activity: Bool

    def __init__(out self, sample_rate: Int):
        var sr_safe = max(8000, min(384000, sample_rate))
        self.reverb = StereoReverbFDN(0.82, 0.32)
        self.delay_l = List[Float32](length=sr_safe * 2, fill=0.0)
        self.delay_r = List[Float32](length=sr_safe * 2, fill=0.0)
        self.delay_idx = 0
        self.delay_time = 0.375
        self.delay_fb = 0.45
        self.send_l = List[Float32](length=1024, fill=0.0)
        self.send_r = List[Float32](length=1024, fill=0.0)
        self.dsend_l = List[Float32](length=1024, fill=0.0)
        self.dsend_r = List[Float32](length=1024, fill=0.0)
        self.has_activity = False

    def prepare_block(mut self, frames: Int):
        if len(self.send_l) < frames:
            self.send_l.resize(frames, Float32(0.0))
            self.send_r.resize(frames, Float32(0.0))
            self.dsend_l.resize(frames, Float32(0.0))
            self.dsend_r.resize(frames, Float32(0.0))
        for f in range(frames):
            self.send_l[f] = Float32(0.0)
            self.send_r[f] = Float32(0.0)
            self.dsend_l[f] = Float32(0.0)
            self.dsend_r[f] = Float32(0.0)
        self.has_activity = False


def voice_kind(name: String) -> Int:
    """Built-in voice for a sound name (SuperDirt-style aliases)."""
    if name == "bd" or name == "kick" or name == "808bd" or name == "drum":
        return VK_BD
    if name == "sn" or name == "snare" or name == "sd" or name == "808sd":
        return VK_SN
    if name == "hh" or name == "hc" or name == "hat" or name == "808hc" or name == "ch":
        return VK_HH
    if name == "oh" or name == "ho" or name == "808oh":
        return VK_OH
    if name == "cp" or name == "clap" or name == "realclaps":
        return VK_CP
    if name == "cb" or name == "cowbell":
        return VK_CB
    if name == "lt" or name == "mt" or name == "ht" or name == "tom":
        return VK_TOM
    if name == "rim" or name == "rs":
        return VK_RIM
    if name == "cr" or name == "crash" or name == "cy" or name == "ride":
        return VK_CRASH
    if name == "bell" or name == "gong" or name == "supergong" or name == "glock":
        return VK_BELL
    if name == "timpani" or name == "kettle":
        return VK_TIMPANI
    if name == "sine" or name == "supersine" or name == "beep":
        return VK_SINE
    if name == "saw" or name == "supersawsingle":
        return VK_SAW
    if name == "square" or name == "supersquare" or name == "superchip" or name == "pulse":
        return VK_SQUARE
    if name == "tri" or name == "triangle":
        return VK_TRI
    if name == "supersaw" or name == "lead":
        return VK_SUPERSAW
    if name == "bass" or name == "superbass" or name == "acid" or name == "tb303":
        return VK_BASS
    if name == "pluck" or name == "arpy" or name == "superpluck" or name == "karplus":
        return VK_PLUCK
    if name == "pad" or name == "superpad" or name == "strings":
        return VK_PAD
    if name == "fm" or name == "superfm" or name == "superpiano" or name == "rhodes" or name == "epiano":
        return VK_FM
    if name == "noise" or name == "white":
        return VK_NOISE
    return VK_NONE


# ---------------------------------------------------------------- samples


struct Clip(Copyable, Movable):
    var channels: Int
    var rate: Int
    var data: List[Int16]

    def __init__(out self, channels: Int, rate: Int, var data: List[Int16]):
        self.channels = channels
        self.rate = rate
        self.data = data^

    def frames(self) -> Int:
        if self.channels <= 0:
            return 0
        return len(self.data) // self.channels

    @always_inline
    def at(self, pos: Float64, ch: Int) -> Float32:
        if self.channels <= 0 or len(self.data) <= 0 or not isfinite(pos):
            return 0.0
        var n = len(self.data) // self.channels
        if n <= 1 or pos < 0.0 or pos >= Float64(n - 1):
            return 0.0
        var i = Int(pos)
        if i < 0 or i >= n - 1:
            return 0.0
        var c = max(0, min(ch, self.channels - 1))
        var a = Float32(self.data[i * self.channels + c]) / 32768.0
        var b = Float32(self.data[(i + 1) * self.channels + c]) / 32768.0
        return a + (b - a) * Float32(pos - Float64(i))


@fieldwise_init
struct Folder(Copyable, Movable):
    var name: String
    var files: List[String]
    var clip_ids: List[Int]  # -1 until loaded


struct SampleBank(Movable):
    var root: String
    var folders: List[Folder]
    var clips: List[Clip]

    def __init__(out self):
        self.root = SampleBank.find_root()
        self.folders = List[Folder]()
        self.clips = List[Clip]()

    def __init__(out self, root: String):
        self.root = root
        self.folders = List[Folder]()
        self.clips = List[Clip]()

    def clone(self) -> SampleBank:
        """Non-RT deep clone for main-thread staging bank preparation (`#055`/`#061`)."""
        var out = SampleBank(self.root)
        out.folders = List[Folder](capacity=len(self.folders))
        for i in range(len(self.folders)):
            out.folders.append(self.folders[i].copy())
        out.clips = List[Clip](capacity=len(self.clips))
        for i in range(len(self.clips)):
            out.clips.append(self.clips[i].copy())
        return out^

    def merge_from(mut self, other: SampleBank):
        """Non-RT merge of folders & clips from `other` into `self` (strictly main-thread, `#055`/`#061`)."""
        if len(other.clips) == 0 and len(other.folders) == 0:
            return
        if len(self.clips) == 0 and len(self.folders) == 0:
            self.root = other.root
        if len(other.folders) == 0:
            for ci in range(len(other.clips)):
                self.clips.append(other.clips[ci].copy())
            return
        for fi in range(len(other.folders)):
            ref src_f = other.folders[fi]
            var dst_fi = -1
            for existing in range(len(self.folders)):
                if self.folders[existing].name == src_f.name:
                    dst_fi = existing
                    break
            if dst_fi < 0:
                var remapped = src_f.copy()
                for ci in range(len(remapped.clip_ids)):
                    var old_cid = remapped.clip_ids[ci]
                    if old_cid >= 0 and old_cid < len(other.clips):
                        var new_cid = len(self.clips)
                        self.clips.append(other.clips[old_cid].copy())
                        remapped.clip_ids[ci] = new_cid
                self.folders.append(remapped^)
            else:
                ref dst_f = self.folders[dst_fi]
                if len(dst_f.clip_ids) == 0 and len(src_f.clip_ids) > 0:
                    var remapped = src_f.copy()
                    for ci in range(len(remapped.clip_ids)):
                        var old_cid = remapped.clip_ids[ci]
                        if old_cid >= 0 and old_cid < len(other.clips):
                            var new_cid = len(self.clips)
                            self.clips.append(other.clips[old_cid].copy())
                            remapped.clip_ids[ci] = new_cid
                    dst_f = remapped^
                else:
                    var n_match = min(len(src_f.clip_ids), len(dst_f.clip_ids))
                    for ci in range(n_match):
                        var old_cid = src_f.clip_ids[ci]
                        if dst_f.clip_ids[ci] < 0 and old_cid >= 0 and old_cid < len(other.clips):
                            var new_cid = len(self.clips)
                            self.clips.append(other.clips[old_cid].copy())
                            dst_f.clip_ids[ci] = new_cid

    def swap_with(mut self, mut other: SampleBank):
        """RT-safe O(1) move-swap with ZERO heap allocations and ZERO frees (`#055`/`#061`)."""
        swap(self.root, other.root)
        swap(self.folders, other.folders)
        swap(self.clips, other.clips)

    @staticmethod
    def find_root() -> String:
        var env = env_value("FLINT_CYCLES_SAMPLES")
        if env.byte_length() > 0:
            return env
        var home = env_value("HOME")
        var dirt = home + "/.local/share/SuperCollider/downloaded-quarks/Dirt-Samples"
        if len(list_directory(dirt)) > 0:
            return dirt
        return "samples"

    def folder(mut self, name: String) -> Int:
        for i in range(len(self.folders)):
            if self.folders[i].name == name:
                return i
        var files = List[String]()
        var ids = List[Int]()
        var path = self.root + "/" + name
        for f in list_directory(path):
            if f.endswith(".wav") or f.endswith(".WAV"):
                files.append(path + "/" + f)
                ids.append(-1)
        self.folders.append(Folder(name, files^, ids^))
        return len(self.folders) - 1

    def clip_cached(self, name: String, n: Int) -> Int:
        """RT-safe zero-I/O, zero-allocation clip lookup (returns -1 if not preloaded)."""
        for fi in range(len(self.folders)):
            if self.folders[fi].name == name:
                var count = len(self.folders[fi].clip_ids)
                if count == 0:
                    return -1
                var idx = n % count
                if idx < 0:
                    idx += count
                return self.folders[fi].clip_ids[idx]
        return -1

    def preload_events(mut self, events: List[Event]):
        """Preloads any disk samples referenced by `events` on a non-RT thread so RT playback
        never performs filesystem scans or WAV decoding."""
        for i in range(len(events)):
            ref p = events[i].value
            if p.raw or not p.has_sound:
                continue
            var n_val = p.get(P_N, 0.0)
            var n_idx = Int(floor(n_val)) if isfinite(n_val) else 0
            _ = self.clip(p.sound, n_idx)

    def clip(mut self, name: String, n: Int) -> Int:
        """Clip id for sound `name`, file `n` (wrapping); -1 if none."""
        var fi = self.folder(name)
        var count = len(self.folders[fi].files)
        if count == 0:
            return -1
        var idx = n % count
        if idx < 0:
            idx += count
        if self.folders[fi].clip_ids[idx] >= 0:
            return self.folders[fi].clip_ids[idx]
        var wav = load_wav(self.folders[fi].files[idx])
        if not wav.valid or wav.frame_count() == 0:
            return -1
        self.clips.append(Clip(wav.channels, wav.sample_rate, wav.samples.copy()))
        var id = len(self.clips) - 1
        self.folders[fi].clip_ids[idx] = id
        return id


# ---------------------------------------------------------------- voices

comptime MAX_VOICE_PHASES: Int = 8
comptime MAX_VOICE_MODES: Int = 6
comptime MAX_KS_SLOTS: Int = 32
comptime MAX_KS_LEN: Int = 4800


struct Voice(Copyable, Movable):
    var kind: Int
    var wait: Int          # frames until it starts (onset inside a block)
    var t: Int             # frames since start
    var gate: Int          # frames held before release
    var release: Int
    var life: Int          # frames until it is freed
    var freq: Float32
    var amp: Float32
    var gain_l: Float32
    var gain_r: Float32
    var attack: Float32    # seconds
    var room: Float32
    var delay_send: Float32
    var shape: Float32
    var crush: Float32
    var coarse: Int
    var held: Float32
    var use_lp: Bool
    var use_hp: Bool
    var lp: CytomicSVF
    var hp: CytomicSVF
    var f1: CytomicSVF     # voice-internal filter (drum colour, bass sweep)
    var cutoff: Float32
    var res_q: Float32
    var phases: Array[Float32, MAX_VOICE_PHASES]
    var detune: Array[Float32, MAX_VOICE_PHASES]
    var phase_count: Int
    var modes: Array[ModalResonator, MAX_VOICE_MODES]
    var mode_count: Int
    var ks_slot: Int
    var ks_len: Int
    var ks_pos: Int
    var noise_seed: Int
    var clip: Int
    var pos: Float64
    var step: Float64
    var end_pos: Float64
    # v6: Per-track FX orbit, continuous LFO/ctrl modulation, FM/decay params & UgenGraph state
    var orbit: Int
    var ctrl_slot: Int
    var ctrl_amt: Float32
    var base_cutoff: Float32
    var lfo_rate: Float32
    var lfo_depth: Float32
    var lfo_phase: Float32
    var fm_ratio: Float32
    var fm_index: Float32
    var decay_sec: Float32
    var synthdef_idx: Int
    var ugen_state: UgenGraphState
    var ugen_block: Array[Float32, UGEN_BLOCK_SIZE]
    var ugen_block_pos: Int
    # v8: Continuous `K_SIGNAL` node IDs evaluated at 16-sample control rate inside `_sample`
    var sig_cutoff: Int
    var sig_gain: Int
    var sig_pan: Int
    var sig_note: Int
    var start_cycle_f: Float64
    var track_idx: Int

    def __init__(out self, kind: Int):
        self.kind = kind
        self.wait = 0
        self.t = 0
        self.gate = 0
        self.release = 0
        self.life = 0
        self.freq = 261.6256
        self.amp = 0.5
        self.gain_l = 0.7071
        self.gain_r = 0.7071
        self.attack = 0.002
        self.room = 0.0
        self.delay_send = 0.0
        self.shape = 0.0
        self.crush = 0.0
        self.coarse = 0
        self.held = 0.0
        self.use_lp = False
        self.use_hp = False
        self.lp = CytomicSVF()
        self.hp = CytomicSVF()
        self.f1 = CytomicSVF()
        self.cutoff = 0.0
        self.res_q = 0.707
        self.phases = Array[Float32, MAX_VOICE_PHASES](fill=0.0)
        self.detune = Array[Float32, MAX_VOICE_PHASES](fill=1.0)
        self.phase_count = 0
        self.modes = Array[ModalResonator, MAX_VOICE_MODES](fill=ModalResonator())
        self.mode_count = 0
        self.ks_slot = -1
        self.ks_len = 0
        self.ks_pos = 0
        self.noise_seed = 0
        self.clip = -1
        self.pos = 0.0
        self.step = 1.0
        self.end_pos = 0.0
        self.orbit = 0
        self.ctrl_slot = -1
        self.ctrl_amt = 0.0
        self.base_cutoff = 0.0
        self.lfo_rate = 0.0
        self.lfo_depth = 0.0
        self.lfo_phase = 0.0
        self.fm_ratio = 0.0
        self.fm_index = -1.0
        self.decay_sec = 0.0
        self.synthdef_idx = -1
        self.ugen_state = UgenGraphState()
        self.ugen_block = Array[Float32, UGEN_BLOCK_SIZE](fill=0.0)
        self.ugen_block_pos = UGEN_BLOCK_SIZE
        self.sig_cutoff = -1
        self.sig_gain = -1
        self.sig_pan = -1
        self.sig_note = -1
        self.start_cycle_f = 0.0
        self.track_idx = -1


struct CyclesEngine(Movable):
    """Clock + scheduler + voice mixer. Feed it Tidal code with `load`, pull
    stereo audio with `render` or zero-allocation `render_into`."""

    var sample_rate: Int
    var sr: Float32
    var program: Program
    var cps: Float64
    var base_cycle: Frac       # cycle position at the last tempo change
    var frames_since: Int      # frames rendered since then
    var cps_frac: Frac
    var voices: List[Voice]
    var ks_pool: List[Float32]
    var ks_stride: Int
    var bank: SampleBank
    var reverb: StereoReverbFDN
    var delay_time: Float32
    var delay_fb: Float32
    var orbits: List[FxOrbit]
    var synthdefs: List[SynthDef]
    var ugen_delay_pool: List[Float32]
    var ugen_delay_stride: Int
    var query_arena: PatternQueryArena
    var event_scratch: List[Event]
    var master: Float32
    var missing: List[String]
    var events_played: Int
    var max_voices: Int
    # Lock-free reactive control bank & beat/drum envelopes
    var ctrl_slots: Array[Float32, 16]
    var live_gain_scale: Float32
    var live_cutoff_scale: Float32
    var kick_env: Float32
    var snare_env: Float32
    var hat_env: Float32
    var beat_pulse: Float32
    var last_beat_idx: Int
    var rt_noalloc: Bool
    var track_mute_mask: UInt64  # bit i == 1 means track i audible (lock-free mute/solo `#063`)
    var step_grid_steps: Int  # step resolution for non-destructive step-mute mask (clamped 4..32)
    var track_step_mute_mask: List[UInt64]  # per-track step-mute bitmask (bit s == 1 mutes step s)

    def __init__(out self, sample_rate: Int = 48000):
        var sr_safe = 48000 if sample_rate <= 0 else min(sample_rate, 384000)
        self.sample_rate = sr_safe
        self.sr = Float32(sr_safe)
        self.program = Program()
        self.cps = 0.5625
        self.cps_frac = Frac.from_float(0.5625)
        self.base_cycle = Frac(0, 1)
        self.frames_since = 0
        self.voices = List[Voice](capacity=96)
        self.ks_stride = max(2, min(MAX_KS_LEN, sr_safe // 20))
        self.ks_pool = List[Float32](length=MAX_KS_SLOTS * self.ks_stride, fill=0.0)
        self.bank = SampleBank()
        self.reverb = StereoReverbFDN(0.82, 0.32)
        self.delay_time = 0.375
        self.delay_fb = 0.45
        self.orbits = List[FxOrbit](capacity=MAX_FX_ORBITS)
        for _ in range(MAX_FX_ORBITS):
            self.orbits.append(FxOrbit(sr_safe))
        self.synthdefs = List[SynthDef](capacity=16)
        self.synthdefs.append(SynthDef.acid_bass())
        self.synthdefs.append(SynthDef.fm_bell())
        self.synthdefs.append(SynthDef.sub_pad())
        self.synthdefs.append(SynthDef.wavefold_lead())
        self.synthdefs.append(SynthDef.pluck_delay())
        self.ugen_delay_stride = max(64, min(MAX_UGEN_DELAY_LEN, sr_safe // 10))
        self.ugen_delay_pool = List[Float32](length=MAX_UGEN_DELAY_SLOTS * self.ugen_delay_stride, fill=0.0)
        self.query_arena = PatternQueryArena(2048)
        self.event_scratch = List[Event](capacity=512)
        self.master = 0.8
        self.missing = List[String]()
        self.events_played = 0
        self.max_voices = 96
        self.ctrl_slots = Array[Float32, 16](fill=0.0)
        self.live_gain_scale = 1.0
        self.live_cutoff_scale = 1.0
        self.kick_env = 0.0
        self.snare_env = 0.0
        self.hat_env = 0.0
        self.beat_pulse = 0.0
        self.last_beat_idx = -1
        self.rt_noalloc = False
        self.track_mute_mask = ~UInt64(0)
        self.step_grid_steps = 8
        self.track_step_mute_mask = List[UInt64](length=32, fill=UInt64(0))

    def set_track_mute_mask(mut self, mask: UInt64):
        """Sets per-track audibility bitmask instantaneously (bit `i` = 1 audible, 0 muted) without re-parsing."""
        self.track_mute_mask = mask

    def set_step_grid_steps(mut self, num_steps: Int):
        """Sets step grid resolution (clamped `[4, 32]`) used by `track_step_mute_mask` (`#063`)."""
        self.step_grid_steps = max(4, min(32, num_steps))

    def set_track_step_mute_mask(mut self, track_idx: Int, mask: UInt64, num_steps: Int = -1):
        """Sets non-destructive per-track step-mute bitmask (bit `s` == 1 mutes step `s`) without heap alloc."""
        if num_steps > 0:
            self.step_grid_steps = max(4, min(32, num_steps))
        if track_idx >= 0 and track_idx < len(self.track_step_mute_mask):
            self.track_step_mute_mask[track_idx] = mask

    def set_all_track_step_mute_masks(mut self, masks: List[UInt64], num_steps: Int = -1):
        """Copies a per-track step-mute bitmask table into the preallocated RT buffer."""
        if num_steps > 0:
            self.step_grid_steps = max(4, min(32, num_steps))
        for i in range(len(self.track_step_mute_mask)):
            self.track_step_mute_mask[i] = masks[i] if i < len(masks) else UInt64(0)

    def is_cycle_step_muted(self, track_idx: Int, cycle_pos: Float64) -> Bool:
        """True if track `track_idx` has the quantized step for `cycle_pos` muted (`#063`)."""
        if track_idx < 0 or track_idx >= len(self.track_step_mute_mask):
            return False
        var mask = self.track_step_mute_mask[track_idx]
        if mask == UInt64(0):
            return False
        var n_steps = max(4, min(32, self.step_grid_steps))
        var frac_c = cycle_pos - floor(cycle_pos)
        if frac_c < 0.0:
            frac_c += 1.0
        var si = max(0, min(n_steps - 1, Int(floor(frac_c * Float64(n_steps) + 1.0e-6))))
        return ((mask >> UInt64(si)) & UInt64(1)) != UInt64(0)

    def register_synthdef(mut self, var sd: SynthDef) -> Int:
        """Registers (or replaces by name) a compiled modular `SynthDef` for live pattern playback."""
        if not sd.validate():
            return -1
        for i in range(len(self.synthdefs)):
            if self.synthdefs[i].name == sd.name:
                self.synthdefs[i] = sd^
                return i
        self.synthdefs.append(sd^)
        return len(self.synthdefs) - 1

    def swap_bank(mut self, mut bank: SampleBank):
        """RT-safe O(1) move-swap of `self.bank` with `bank` (ZERO RT heap allocations/frees;
        previous bank is returned in `bank` for main-thread retirement, `#055`/`#061`)."""
        self.bank.swap_with(bank)

    def swap_synthdefs(mut self, mut defs: List[SynthDef]):
        """RT-safe O(1) move-swap of `self.synthdefs` with `defs` (ZERO RT heap allocations/frees;
        previous table is returned in `defs` for main-thread retirement, `#055`/`#061`)."""
        swap(self.synthdefs, defs)

    def find_synthdef(self, name: String) -> Int:
        """RT-safe zero-allocation `SynthDef` lookup by sound name; returns -1 if none."""
        for i in range(len(self.synthdefs)):
            if self.synthdefs[i].name == name:
                return i
        return -1

    def orbit_delay_time(self, orbit: Int) -> Float32:
        var oi = max(0, min(len(self.orbits) - 1, orbit))
        return self.orbits[oi].delay_time

    def orbit_reverb_feedback(self, orbit: Int) -> Float32:
        var oi = max(0, min(len(self.orbits) - 1, orbit))
        return self.orbits[oi].reverb.feedback

    def set_ctrl(mut self, slot: Int, value: Float32):
        """Updates one reactive control slot (`0..15`) with zero heap allocation."""
        if slot < 0 or slot >= 16 or not isfinite(value):
            return
        self.ctrl_slots[slot] = max(Float32(-4.0), min(Float32(4.0), value))

    def get_ctrl(self, slot: Int) -> Float32:
        if slot < 0 or slot >= 16:
            return Float32(0.0)
        return self.ctrl_slots[slot]

    def set_live_modulation(mut self, gain_scale: Float32 = -1.0, cutoff_scale: Float32 = -1.0):
        """Sets live stem gain / filter cutoff multipliers (negative values leave unchanged)."""
        if isfinite(gain_scale) and gain_scale >= Float32(0.0):
            self.live_gain_scale = min(Float32(4.0), gain_scale)
        if isfinite(cutoff_scale) and cutoff_scale > Float32(0.0):
            self.live_cutoff_scale = max(Float32(0.05), min(Float32(8.0), cutoff_scale))

    def advance_envelopes(mut self, frames: Int):
        """Advances beat pulse and kick/snare/hat envelopes over `frames` samples."""
        if frames <= 0:
            return
        var dt = Float32(frames) / self.sr
        var decay_fast = exp(-dt * Float32(9.5))
        var decay_med = exp(-dt * Float32(6.5))
        var decay_hat = exp(-dt * Float32(16.0))
        self.kick_env *= decay_med
        self.snare_env *= decay_fast
        self.hat_env *= decay_hat
        self.beat_pulse *= decay_fast
        var beat_f = self.now().to_float() * 4.0
        if isfinite(beat_f):
            var beat_i = Int(floor(beat_f))
            if beat_i != self.last_beat_idx:
                self.last_beat_idx = beat_i
                self.beat_pulse = Float32(1.0)

    # ---- program & clock

    def cycle_at(self, frames: Int) -> Frac:
        return self.base_cycle + Frac.make(frames * self.cps_frac.num, self.sample_rate * self.cps_frac.den)

    def now(self) -> Frac:
        return self.cycle_at(self.frames_since)

    def set_cps(mut self, cps: Float64):
        if not (cps > 0.0 and cps < 1.0e6):
            return
        var next_frac = Frac.from_float(cps)
        if next_frac.num <= 0 or next_frac.den <= 0:
            return
        # Re-anchor the clock so the cycle position is continuous.
        var here = self.now()
        self.base_cycle = Frac.make128(Int128(here.num) * Int128(1 << 20) // Int128(here.den), Int128(1 << 20))
        self.frames_since = 0
        self.cps = cps
        self.cps_frac = next_frac

    def load_program(mut self, var prog: Program) -> Bool:
        """Install an already-parsed `Program` (for RT-safe off-thread parsing), registering any script-defined `SynthDef`s."""
        if len(prog.errors) > 0:
            return False
        if prog.cps_set:
            self.set_cps(prog.cps)
        for i in range(len(prog.synthdefs)):
            _ = self.register_synthdef(prog.synthdefs[i].copy())
        self.program = prog^
        return True

    def load(mut self, text: String) -> List[String]:
        """Evaluate a whole Tidal file. On any error the previous program keeps
        playing (keep-last-good); the errors are returned either way."""
        var prog = run_program(text)
        var errs = prog.errors.copy()
        if len(errs) > 0:
            return errs^
        _ = self.load_program(prog^)
        return errs^

    # ---- scheduling

    @staticmethod
    @always_inline
    def _fin_clamp_f64(v: Float64, lo: Float64, hi: Float64, fallback: Float64) -> Float64:
        if not isfinite(v):
            return fallback
        return max(lo, min(hi, v))

    @staticmethod
    @always_inline
    def _fin_clamp_f32(v: Float32, lo: Float32, hi: Float32, fallback: Float32) -> Float32:
        if not isfinite(v):
            return fallback
        return max(lo, min(hi, v))

    @staticmethod
    @always_inline
    def _safe_int_f64(v: Float64, lo: Int, hi: Int, fallback: Int = 0) -> Int:
        if not isfinite(v):
            return fallback
        if v <= Float64(lo):
            return lo
        if v >= Float64(hi):
            return hi
        return Int(v)

    @staticmethod
    @always_inline
    def _safe_int_f32(v: Float32, lo: Int, hi: Int, fallback: Int = 0) -> Int:
        if not isfinite(v):
            return fallback
        if v <= Float32(lo):
            return lo
        if v >= Float32(hi):
            return hi
        return Int(v)

    def spawn(mut self, ev: Event, offset: Int, default_orbit: Int = 0, track_idx: Int = -1):
        ref p = ev.value
        if p.raw:
            return
        var name = p.sound if p.has_sound else String("sine")  # `n "0 3"` alone plays a sine
        var n_val = p.get(P_N, 0.0)
        var speed = Float32(Self._fin_clamp_f64(p.get(P_SPEED, 1.0), -64.0, 64.0, 1.0))
        var dur_raw = Float32((ev.whole_e - ev.whole_b).to_float() / self.cps)
        var dur_sec = dur_raw if (isfinite(dur_raw) and dur_raw >= Float32(0.0)) else Float32(0.5)
        var kind: Int
        var synthdef_idx = -1
        var n_idx = Self._safe_int_f64(floor(n_val) if isfinite(n_val) else 0.0, -1000000, 1000000, 0)
        var clip = self.bank.clip_cached(name, n_idx) if self.rt_noalloc else self.bank.clip(name, n_idx)
        if clip >= 0:
            kind = VK_SAMPLE
        else:
            synthdef_idx = self.find_synthdef(name)
            if synthdef_idx >= 0:
                kind = VK_UGEN
            else:
                kind = voice_kind(name)
        if kind == VK_NONE:
            if self.rt_noalloc:
                return
            for m in self.missing:
                if m == name:
                    return
            self.missing.append(name)
            print("[cycles] no sound '" + name + "' (no sample folder in " + self.bank.root + " and no built-in voice)")
            return
        if self.max_voices <= 0:
            return
        var steal_slot = -1
        if len(self.voices) >= self.max_voices:
            # steal the oldest voice in-place (zero shift/reallocation)
            var oldest = 0
            for i in range(len(self.voices)):
                if self.voices[i].t > self.voices[oldest].t:
                    oldest = i
            steal_slot = oldest
        var v = Voice(kind)
        v.wait = offset
        v.track_idx = track_idx
        v.synthdef_idx = synthdef_idx
        v.noise_seed = Int(ev.whole_b.num * 7919 + ev.whole_b.den * 104729 + self.events_played * 31)
        v.sig_cutoff = p.get_signal(P_CUTOFF)
        v.sig_gain = p.get_signal(P_GAIN)
        v.sig_pan = p.get_signal(P_PAN)
        v.sig_note = p.get_signal(P_NOTE)
        v.start_cycle_f = ev.whole_b.to_float()
        var orbit_idx = default_orbit
        if p.has(P_ORBIT) and isfinite(p.vals[P_ORBIT]):
            orbit_idx = Self._safe_int_f64(floor(p.vals[P_ORBIT]), 0, MAX_FX_ORBITS - 1, default_orbit)
        orbit_idx = max(0, min(len(self.orbits) - 1, orbit_idx))
        v.orbit = orbit_idx
        var gain = Float32(Self._fin_clamp_f64(p.get(P_GAIN, 1.0), 0.0, 16.0, 1.0)) * self.live_gain_scale
        var ctrl_mod = Float32(0.0)
        if p.has(P_CTRL) and isfinite(p.vals[P_CTRL]):
            var cslot = Self._safe_int_f64(floor(p.vals[P_CTRL]), 0, 15, 0)
            var camt = Float32(Self._fin_clamp_f64(p.get(P_CTRL_AMT, 1.0), -4.0, 4.0, 1.0))
            v.ctrl_slot = cslot
            v.ctrl_amt = camt
            ctrl_mod = self.ctrl_slots[cslot] * camt
            gain = max(Float32(0.0), gain * (Float32(1.0) + ctrl_mod * Float32(0.35)))
        v.amp = gain * gain * 0.42
        var pan = Float32(Self._fin_clamp_f64(p.get(P_PAN, 0.5), 0.0, 1.0, 0.5))
        var g = equal_power_gains(pan * 2.0 - 1.0)
        v.gain_l = g[0]
        v.gain_r = g[1]
        v.room = Float32(Self._fin_clamp_f64(p.get(P_ROOM, 0.0), 0.0, 4.0, 0.0))
        v.delay_send = Float32(Self._fin_clamp_f64(p.get(P_DELAY, 0.0), 0.0, 4.0, 0.0))
        v.shape = Float32(Self._fin_clamp_f64(p.get(P_SHAPE, 0.0), 0.0, 0.99, 0.0))
        v.crush = Float32(Self._fin_clamp_f64(p.get(P_CRUSH, 0.0), 0.0, 32.0, 0.0))
        v.coarse = Self._safe_int_f64(p.get(P_COARSE, 0.0), 0, 1024, 0)
        # Per-orbit FX parameters: never clobber other tracks' orbits!
        if p.has(P_SIZE) and isfinite(p.vals[P_SIZE]):
            var fb = Float32(0.55 + 0.38 * max(0.0, min(1.0, p.vals[P_SIZE])))
            self.orbits[orbit_idx].reverb.feedback = fb
            if orbit_idx == 0:
                self.reverb.feedback = fb
        if p.has(P_DELAYTIME) and isfinite(p.vals[P_DELAYTIME]):
            var dt = Float32(max(0.001, min(1.99, p.vals[P_DELAYTIME])))
            self.orbits[orbit_idx].delay_time = dt
            if orbit_idx == 0:
                self.delay_time = dt
        if p.has(P_DELAYFB) and isfinite(p.vals[P_DELAYFB]):
            var dfb = Float32(max(0.0, min(0.95, p.vals[P_DELAYFB])))
            self.orbits[orbit_idx].delay_fb = dfb
            if orbit_idx == 0:
                self.delay_fb = dfb
        # Continuous LFO & FM/decay parameters
        if p.has(P_LFO_RATE) and isfinite(p.vals[P_LFO_RATE]):
            v.lfo_rate = Float32(max(0.0, min(64.0, p.vals[P_LFO_RATE])))
        if p.has(P_LFO_DEPTH) and isfinite(p.vals[P_LFO_DEPTH]):
            v.lfo_depth = Float32(max(0.0, min(12000.0, p.vals[P_LFO_DEPTH])))
        if p.has(P_FM_RATIO) and isfinite(p.vals[P_FM_RATIO]):
            v.fm_ratio = Float32(max(0.05, min(32.0, p.vals[P_FM_RATIO])))
        if p.has(P_FM_INDEX) and isfinite(p.vals[P_FM_INDEX]):
            v.fm_index = Float32(max(0.0, min(24.0, p.vals[P_FM_INDEX])))
        if p.has(P_DECAY) and isfinite(p.vals[P_DECAY]):
            v.decay_sec = Float32(max(0.001, min(30.0, p.vals[P_DECAY])))
        var res_norm = Self._fin_clamp_f64(p.get(P_RESONANCE, 0.0), 0.0, 1.0, 0.0)
        var q = Float32(0.707 + res_norm * 14.0)
        v.res_q = q
        var cutoff_mult = self.live_cutoff_scale * max(Float32(0.15), Float32(1.0) + ctrl_mod * Float32(1.5))
        if p.has(P_CUTOFF) and isfinite(p.vals[P_CUTOFF]):
            v.use_lp = True
            v.base_cutoff = Float32(max(20.0, min(Float64(self.sr) * 0.45, p.vals[P_CUTOFF])))
            v.cutoff = Float32(max(20.0, min(Float64(self.sr) * 0.45, Float64(v.base_cutoff) * Float64(cutoff_mult))))
            v.lp.set_params(v.cutoff, q, self.sr)
        elif abs(cutoff_mult - Float32(1.0)) > Float32(0.01) or (v.lfo_rate > Float32(0.0) and v.lfo_depth > Float32(0.0)):
            v.use_lp = True
            v.base_cutoff = Float32(4200.0)
            v.cutoff = max(Float32(80.0), min(self.sr * Float32(0.45), v.base_cutoff * cutoff_mult))
            v.lp.set_params(v.cutoff, q, self.sr)
        if p.has(P_HCUTOFF) and isfinite(p.vals[P_HCUTOFF]):
            v.use_hp = True
            v.hp.set_params(Float32(max(20.0, min(Float64(self.sr) * 0.45, p.vals[P_HCUTOFF]))), q, self.sr)
        # Pitch: note 0 = C5 (261.63 Hz); for synths `n` is a note too.
        var note = p.get(P_NOTE, 0.0)
        if not isfinite(note):
            note = 0.0
        if (kind >= VK_SINE or kind == VK_BELL or kind == VK_TIMPANI) and isfinite(n_val):
            note += n_val
        note = Self._fin_clamp_f64(note, -120.0, 120.0, 0.0)
        var ratio = Float32(2.0 ** (note / 12.0))
        v.freq = Float32(261.6256) * ratio
        var sr = self.sr
        var legato = Self._fin_clamp_f32(Float32(p.get(P_LEGATO, 1.0)), Float32(0.01), Float32(64.0), Float32(1.0))
        var gate_sec = Self._fin_clamp_f32(dur_sec * legato, Float32(0.001), Float32(300.0), Float32(0.5))
        if p.has(P_SUSTAIN):
            gate_sec = Self._fin_clamp_f32(Float32(p.vals[P_SUSTAIN]), Float32(0.001), Float32(300.0), gate_sec)
        v.attack = Self._fin_clamp_f32(Float32(p.get(P_ATTACK, 0.002)), Float32(0.0), Float32(60.0), Float32(0.002))
        var rel_sec = Self._fin_clamp_f32(Float32(p.get(P_RELEASE, 0.06)), Float32(0.001), Float32(60.0), Float32(0.06))
        if kind == VK_SAMPLE:
            ref c = self.bank.clips[clip]
            v.clip = clip
            var frames = Float64(c.frames())
            var b = Self._fin_clamp_f64(p.get(P_BEGIN, 0.0), 0.0, 1.0, 0.0)
            var e = Self._fin_clamp_f64(p.get(P_END, 1.0), 0.0, 1.0, 1.0)
            var rate = Float64(speed) * Float64(ratio) * Float64(c.rate) / Float64(self.sample_rate)
            v.step = rate
            if rate >= 0:
                v.pos = b * frames
                v.end_pos = e * frames
            else:
                v.pos = e * frames - 1.0
                v.end_pos = b * frames
            var span = (v.end_pos - v.pos) / rate if rate != 0 else 0.0
            var life = Self._safe_int_f64(span, 0, MAX_WAV_FRAMES, 0)
            if p.has(P_LEGATO) or p.has(P_SUSTAIN):
                life = min(life, Self._safe_int_f32(gate_sec * sr, 1, MAX_WAV_FRAMES, life) + Int(0.01 * sr))
            v.gate = max(1, life - Int(0.005 * sr))
            v.release = Int(0.005 * sr)
            v.life = life
        elif kind < VK_SINE:
            var n_drum = Float32(Self._fin_clamp_f64(n_val, -48.0, 48.0, 0.0))
            self._init_drum(v, kind, n_drum, speed * ratio)
        elif kind == VK_UGEN:
            rel_sec = Self._fin_clamp_f32(Float32(p.get(P_RELEASE, 0.25)), Float32(0.001), Float32(60.0), Float32(0.25))
            v.gate = Self._safe_int_f32(gate_sec * sr, 1, MAX_WAV_FRAMES, 1)
            v.release = Self._safe_int_f32(rel_sec * sr, 1, MAX_WAV_FRAMES, 1)
            v.life = v.gate + v.release
            v.ugen_block_pos = UGEN_BLOCK_SIZE
            if synthdef_idx >= 0 and synthdef_idx < len(self.synthdefs) and self.synthdefs[synthdef_idx].uses_delay():
                var dslot = self._alloc_ugen_delay_slot(steal_slot)
                v.ugen_state.delay_slot = dslot
                v.ugen_state.delay_pos = 0
                var base = dslot * self.ugen_delay_stride
                for i in range(self.ugen_delay_stride):
                    self.ugen_delay_pool[base + i] = Float32(0.0)
        else:
            if kind == VK_PAD:
                v.attack = Self._fin_clamp_f32(Float32(p.get(P_ATTACK, 0.25)), Float32(0.0), Float32(60.0), Float32(0.25))
                rel_sec = Self._fin_clamp_f32(Float32(p.get(P_RELEASE, 0.6)), Float32(0.001), Float32(60.0), Float32(0.6))
            elif kind == VK_PLUCK:
                rel_sec = Self._fin_clamp_f32(Float32(p.get(P_RELEASE, 0.25)), Float32(0.001), Float32(60.0), Float32(0.25))
                gate_sec = max(gate_sec, Float32(1.2))
            elif kind == VK_FM:
                rel_sec = Self._fin_clamp_f32(Float32(p.get(P_RELEASE, 0.4)), Float32(0.001), Float32(60.0), Float32(0.4))
            v.gate = Self._safe_int_f32(gate_sec * sr, 1, MAX_WAV_FRAMES, 1)
            v.release = Self._safe_int_f32(rel_sec * sr, 1, MAX_WAV_FRAMES, 1)
            v.life = v.gate + v.release
            self._init_synth(v, kind, steal_slot)
        # Track kick/snare/hat transient envelopes for beat-sync reactive telemetry
        var trig_amp = min(Float32(1.0), gain)
        if kind == VK_BD or kind == VK_TIMPANI:
            self.kick_env = max(self.kick_env, trig_amp)
        elif kind == VK_SN or kind == VK_CP or kind == VK_RIM:
            self.snare_env = max(self.snare_env, trig_amp)
        elif kind == VK_HH or kind == VK_OH or kind == VK_CRASH or kind == VK_CB:
            self.hat_env = max(self.hat_env, trig_amp)
        if steal_slot >= 0:
            self.voices[steal_slot] = v^
        else:
            self.voices.append(v^)
        self.events_played += 1

    def _alloc_ugen_delay_slot(mut self, skip_voice_idx: Int) -> Int:
        var used = Array[Bool, MAX_UGEN_DELAY_SLOTS](fill=False)
        var oldest_vi = -1
        var oldest_t = -1
        for i in range(len(self.voices)):
            if i == skip_voice_idx:
                continue
            if (
                self.voices[i].kind == VK_UGEN
                and self.voices[i].ugen_state.delay_slot >= 0
                and self.voices[i].ugen_state.delay_slot < MAX_UGEN_DELAY_SLOTS
            ):
                used[self.voices[i].ugen_state.delay_slot] = True
                if oldest_vi < 0 or self.voices[i].t > oldest_t:
                    oldest_vi = i
                    oldest_t = self.voices[i].t
        for s in range(MAX_UGEN_DELAY_SLOTS):
            if not used[s]:
                return s
        if oldest_vi >= 0:
            var stolen = self.voices[oldest_vi].ugen_state.delay_slot
            self.voices[oldest_vi].ugen_state.delay_slot = -1
            return stolen
        return 0

    def _init_drum(mut self, mut v: Voice, kind: Int, n: Float32, pitch: Float32):
        var sr = self.sr
        var tune = pitch * (Float32(1.0) - Float32(0.05) * min(n, Float32(8)))
        v.freq = tune
        v.phases[0] = Float32(0)
        v.phases[1] = Float32(0)
        v.phase_count = 2
        v.mode_count = 0
        var life_sec = Float32(0.5)
        if kind == VK_BD:
            life_sec = 0.7
        elif kind == VK_SN:
            life_sec = 0.35
            v.f1.set_params(Float32(1800) * tune, 0.9, sr)
        elif kind == VK_HH:
            life_sec = 0.12
            v.f1.set_params(Float32(7500) * tune, 0.8, sr)
        elif kind == VK_OH:
            life_sec = 0.7
            v.f1.set_params(Float32(7000) * tune, 0.8, sr)
        elif kind == VK_CP:
            life_sec = 0.35
            v.f1.set_params(Float32(1250) * tune, 2.2, sr)
        elif kind == VK_CB:
            life_sec = 0.4
            v.f1.set_params(Float32(1000) * tune, 1.6, sr)
        elif kind == VK_TOM:
            life_sec = 0.6
        elif kind == VK_RIM:
            life_sec = 0.1
            v.modes[0] = ModalResonator(Float32(1700) * tune, 0.025, 1.0, sr)
            v.modes[1] = ModalResonator(Float32(470) * tune, 0.04, 0.5, sr)
            v.mode_count = 2
        elif kind == VK_CRASH:
            life_sec = 2.2
            v.f1.set_params(Float32(5200) * tune, 0.7, sr)
        elif kind == VK_BELL:
            life_sec = 3.5
            var ratios: Array[Float32, 6] = [1.0, 2.76, 5.40, 8.93, 1.583, 2.241]
            var gains: Array[Float32, 6] = [1.0, 0.55, 0.32, 0.18, 0.4, 0.3]
            for i in range(6):
                v.modes[i] = ModalResonator(v.freq * ratios[i], Float32(1.6) / (Float32(1) + Float32(i) * 0.6), gains[i], sr)
            v.mode_count = 6
        elif kind == VK_TIMPANI:
            life_sec = 2.0
            var base = v.freq * Float32(0.28)  # note 0 -> ~73 Hz (D2)
            var ratios: Array[Float32, 5] = [1.000, 1.504, 1.742, 2.000, 2.295]
            var gains: Array[Float32, 5] = [1.15, 0.72, 0.46, 0.38, 0.24]
            var decays: Array[Float32, 5] = [1.00, 0.86, 0.64, 0.72, 0.48]
            for i in range(5):
                v.modes[i] = ModalResonator(base * ratios[i], Float32(0.62) * decays[i], gains[i], sr)
            v.mode_count = 5
        v.life = Int(life_sec * sr)
        v.gate = v.life
        v.release = 1

    def _alloc_ks_slot(mut self, skip_voice_idx: Int) -> Int:
        """Selects an unused Karplus-Strong delay slot in `ks_pool`, stealing the oldest
        active pluck slot if all `MAX_KS_SLOTS` are busy (zero heap allocation)."""
        var used = Array[Bool, MAX_KS_SLOTS](fill=False)
        var oldest_vi = -1
        var oldest_t = -1
        for i in range(len(self.voices)):
            if i == skip_voice_idx:
                continue
            if (
                self.voices[i].kind == VK_PLUCK
                and self.voices[i].ks_slot >= 0
                and self.voices[i].ks_slot < MAX_KS_SLOTS
            ):
                used[self.voices[i].ks_slot] = True
                if oldest_vi < 0 or self.voices[i].t > oldest_t:
                    oldest_vi = i
                    oldest_t = self.voices[i].t
        for s in range(MAX_KS_SLOTS):
            if not used[s]:
                return s
        if oldest_vi >= 0:
            var stolen_slot = self.voices[oldest_vi].ks_slot
            self.voices[oldest_vi].ks_slot = -1
            self.voices[oldest_vi].life = self.voices[oldest_vi].t
            return stolen_slot
        return 0

    def _init_synth(mut self, mut v: Voice, kind: Int, steal_slot: Int = -1):
        var sr = self.sr
        if kind == VK_SUPERSAW:
            var spread: Array[Float32, 7] = [-0.30, -0.19, -0.09, 0.0, 0.09, 0.19, 0.30]
            for i in range(7):
                v.phases[i] = Float32((hash_white_noise(v.noise_seed + i) + 1.0) * 0.5)
                v.detune[i] = Float32(2.0) ** (spread[i] / Float32(12.0))
            v.phase_count = 7
        elif kind == VK_PAD:
            var spread: Array[Float32, 3] = [-0.12, 0.0, 0.11]
            for i in range(3):
                v.phases[i] = Float32((hash_white_noise(v.noise_seed + i) + 1.0) * 0.5)
                v.detune[i] = Float32(2.0) ** (spread[i] / Float32(12.0))
            v.phase_count = 3
            v.f1.set_params(1800, 0.8, sr)
        elif kind == VK_PLUCK:
            var length = max(2, min(self.ks_stride, Int(sr / max(Float32(20), v.freq))))
            var slot = self._alloc_ks_slot(steal_slot)
            v.ks_slot = slot
            v.ks_len = length
            v.ks_pos = 0
            if slot >= 0:
                var base = slot * self.ks_stride
                for i in range(length):
                    self.ks_pool[base + i] = hash_white_noise(v.noise_seed + i) * 0.8
        else:
            v.phases[0] = Float32(0)
            v.phases[1] = Float32(0)
            v.phase_count = 2
        if kind == VK_BASS:
            v.f1.set_params(800, 5.0, sr)

    # ---- synthesis

    @always_inline
    def _env(self, v: Voice) -> Float32:
        var t = v.t
        var a = max(Float32(1), v.attack * self.sr)
        var level = Float32(1.0)
        if Float32(t) < a:
            level = Float32(t) / a
        if t >= v.gate:
            var r = Float32(t - v.gate) / Float32(max(1, v.release))
            level *= max(Float32(0), Float32(1) - r) * max(Float32(0), Float32(1) - r)
        return level

    def _sample(mut self, mut v: Voice) -> Float32:
        var sr = self.sr
        var ts = Float32(v.t) / sr
        var k = v.kind
        var x = Float32(0)
        var noise = hash_white_noise(v.noise_seed + v.t * 3 + 17)
        if k == VK_SAMPLE:
            ref c = self.bank.clips[v.clip]
            x = c.at(v.pos, 0)  # mono sum keeps pan meaningful
            if c.channels > 1:
                x = (x + c.at(v.pos, 1)) * 0.5
            v.pos += v.step
            x *= self._env(v) * 1.6
        elif k == VK_BD:
            var f = v.freq * (Float32(48) + Float32(120) * exp(-ts * 32))
            v.phases[0] += f / sr
            v.phases[0] -= floor(v.phases[0])
            x = sin(v.phases[0] * TAU) * exp(-ts * 6.5) + noise * exp(-ts * 380) * 0.35
            x = tube_saturate(x * 1.3, 1.4) * 1.6
        elif k == VK_SN:
            var f = v.freq * Float32(185) * (Float32(1) + Float32(0.4) * exp(-ts * 60))
            v.phases[0] += f / sr
            v.phases[0] -= floor(v.phases[0])
            var tone = sin(v.phases[0] * TAU) * exp(-ts * 22) * 0.55
            _ = v.f1.process(noise)
            var rattle = (v.f1.hp + v.f1.bp * 0.6) * exp(-ts * 13) * 0.9
            x = tube_saturate(tone + rattle, 1.2)
        elif k == VK_HH or k == VK_OH or k == VK_CRASH:
            # metallic: six square partials (808 ratios) plus noise, high-passed
            var metal = Float32(0)
            var hz: Array[Float32, 6] = [
                Float32(205.3),
                Float32(304.4),
                Float32(369.6),
                Float32(522.7),
                Float32(540.0),
                Float32(800.0),
            ]
            for i in range(6):
                var ph = (Float32(v.t) * hz[i] * v.freq * 2.0 / sr)
                metal += Float32(1.0) if ph - floor(ph) < 0.5 else Float32(-1.0)
            _ = v.f1.process(metal * 0.12 + noise * 0.5)
            var decay = Float32(48) if k == VK_HH else (Float32(6) if k == VK_OH else Float32(2.4))
            x = v.f1.hp * exp(-ts * decay) * 1.4
        elif k == VK_CP:
            var env = Float32(0)
            for i in range(3):
                var tt = ts - Float32(i) * 0.011
                if tt >= 0:
                    env += exp(-tt * 190)
            if ts > 0.022:
                env += exp(-(ts - 0.022) * 16) * 0.55
            _ = v.f1.process(noise)
            x = v.f1.bp * env * 1.6
        elif k == VK_CB:
            var a = poly_blep_pulse(wrap01(Float32(v.t) * 540 * v.freq / sr), 540 * v.freq / sr)
            var b = poly_blep_pulse(wrap01(Float32(v.t) * 800 * v.freq / sr), 800 * v.freq / sr)
            _ = v.f1.process((a + b) * 0.5)
            x = v.f1.bp * exp(-ts * 9) * 1.4
        elif k == VK_TOM:
            var f = v.freq * Float32(110) * (Float32(1) + Float32(0.5) * exp(-ts * 18))
            v.phases[0] += f / sr
            v.phases[0] -= floor(v.phases[0])
            x = sin(v.phases[0] * TAU) * exp(-ts * 7) + noise * exp(-ts * 200) * 0.2
        elif k == VK_RIM or k == VK_BELL or k == VK_TIMPANI:
            var exc = Float32(0)
            if v.t < 3:
                exc = Float32(1.0)
            if k == VK_TIMPANI and v.t < 48:
                exc = noise * Float32(0.25) * (Float32(1) - Float32(v.t) / 48)
            for i in range(v.mode_count):
                x += v.modes[i].step(exc)
            if k == VK_BELL:
                x *= Float32(2.2)
            elif k == VK_TIMPANI:
                x *= Float32(4.0)
            else:
                x *= Float32(5.0)
        elif k == VK_SINE:
            v.phases[0] += v.freq / sr
            v.phases[0] -= floor(v.phases[0])
            x = sin(v.phases[0] * TAU) * self._env(v)
        elif k == VK_SAW or k == VK_BASS:
            var dt = v.freq / sr
            v.phases[0] = wrap01(v.phases[0] + dt)
            x = poly_blep_saw(v.phases[0], dt)
            if k == VK_BASS:
                var sweep = Float32(180) + Float32(2600) * exp(-ts * 11)
                if v.use_lp:
                    sweep = v.cutoff * (Float32(0.35) + Float32(1.3) * exp(-ts * 11))
                if v.t % 16 == 0:
                    v.f1.set_params(sweep, max(v.res_q, Float32(4.0)), sr)
                x = v.f1.process(x) * 1.2
            x *= self._env(v) * 0.7
        elif k == VK_SQUARE:
            var dt = v.freq / sr
            v.phases[0] = wrap01(v.phases[0] + dt)
            x = poly_blep_pulse(v.phases[0], dt, 0.5) * self._env(v) * 0.55
        elif k == VK_TRI:
            v.phases[0] = wrap01(v.phases[0] + v.freq / sr)
            x = (Float32(1) - Float32(4) * abs(v.phases[0] - 0.5)) * self._env(v)
        elif k == VK_SUPERSAW or k == VK_PAD:
            var np = v.phase_count
            if np > 0:
                for i in range(np):
                    var dt = v.freq * v.detune[i] / sr
                    v.phases[i] = wrap01(v.phases[i] + dt)
                    x += poly_blep_saw(v.phases[i], dt)
                x *= Float32(1.0) / sqrt(Float32(np))
            if k == VK_PAD:
                x = v.f1.process(x)
            x *= self._env(v) * 0.55
        elif k == VK_PLUCK:
            var n = v.ks_len
            if v.ks_slot >= 0 and n >= 2:
                var base = v.ks_slot * self.ks_stride
                var i = v.ks_pos
                var j = (i + 1) % n
                x = self.ks_pool[base + i]
                self.ks_pool[base + i] = (self.ks_pool[base + i] + self.ks_pool[base + j]) * Float32(0.4985)
                v.ks_pos = j
                x *= self._env(v) * 0.9
        elif k == VK_FM:
            var m_rat = v.fm_ratio if v.fm_ratio > Float32(0.0) else Float32(1.0)
            v.phases[0] = wrap01(v.phases[0] + v.freq / sr)
            v.phases[1] = wrap01(v.phases[1] + v.freq * m_rat / sr)
            var base_idx = v.fm_index if v.fm_index >= Float32(0.0) else Float32(2.6)
            var index = Float32(0.6) + base_idx * exp(-ts * 5)
            var mod = sin(v.phases[1] * TAU) * index
            x = sin(v.phases[0] * TAU + mod) * exp(-ts * 1.2) * self._env(v) * 0.7
        elif k == VK_NOISE:
            x = noise * self._env(v) * 0.4
        elif k == VK_UGEN:
            if v.synthdef_idx >= 0 and v.synthdef_idx < len(self.synthdefs):
                if v.ugen_block_pos >= UGEN_BLOCK_SIZE:
                    var ctrl_m = Float32(0.0)
                    if v.ctrl_slot >= 0 and v.ctrl_slot < 16:
                        ctrl_m = self.ctrl_slots[v.ctrl_slot] * v.ctrl_amt
                    var cm = self.live_cutoff_scale * max(Float32(0.15), Float32(1.0) + ctrl_m * Float32(1.5))
                    _eval_ugen_block_simd(
                        self.synthdefs[v.synthdef_idx],
                        v.ugen_state,
                        self.ugen_delay_pool,
                        self.ugen_delay_stride,
                        v.freq,
                        sr,
                        v.t,
                        v.gate,
                        v.release,
                        v.noise_seed,
                        v.fm_ratio,
                        v.fm_index,
                        v.decay_sec,
                        v.lfo_rate,
                        v.lfo_depth,
                        cm,
                        v.ugen_block,
                    )
                    v.ugen_block_pos = 0
                x = v.ugen_block[v.ugen_block_pos]
                v.ugen_block_pos += 1
        # Continuous 16-sample control-rate `K_SIGNAL`, LFO, & `ctrl_slots` modulation
        if (v.t & 15) == 0:
            var has_sig = v.sig_cutoff >= 0 or v.sig_gain >= 0 or v.sig_pan >= 0 or v.sig_note >= 0
            if has_sig:
                var cur_cyc = v.start_cycle_f + Float64(v.t) * self.cps / Float64(sr)
                if v.sig_cutoff >= 0:
                    var sv = self.program.pat.sample_signal_f64(v.sig_cutoff, cur_cyc)
                    if isfinite(sv):
                        v.use_lp = True
                        v.base_cutoff = Float32(max(25.0, min(Float64(sr) * 0.45, sv)))
                        v.cutoff = v.base_cutoff
                if v.sig_gain >= 0:
                    var sg = self.program.pat.sample_signal_f64(v.sig_gain, cur_cyc)
                    if isfinite(sg):
                        var g_cl = Float32(max(0.0, min(16.0, sg))) * self.live_gain_scale
                        v.amp = g_cl * g_cl * Float32(0.42)
                if v.sig_pan >= 0:
                    var sp = self.program.pat.sample_signal_f64(v.sig_pan, cur_cyc)
                    if isfinite(sp):
                        var p_cl = Float32(max(0.0, min(1.0, sp)))
                        var pg = equal_power_gains(p_cl * Float32(2.0) - Float32(1.0))
                        v.gain_l = pg[0]
                        v.gain_r = pg[1]
                if v.sig_note >= 0 and k >= VK_SINE:
                    var sn = self.program.pat.sample_signal_f64(v.sig_note, cur_cyc)
                    if isfinite(sn):
                        var nc = max(-120.0, min(120.0, sn))
                        v.freq = Float32(261.6256) * Float32(2.0 ** (nc / 12.0))
            if v.use_lp and k != VK_BASS:
                var has_lfo = v.lfo_rate > Float32(0.0) and v.lfo_depth > Float32(0.0)
                var has_ctrl = v.ctrl_slot >= 0 and v.ctrl_slot < 16
                if v.sig_cutoff >= 0 or has_lfo or has_ctrl or abs(self.live_cutoff_scale - Float32(1.0)) > Float32(0.01):
                    var lfo_hz = Float32(0.0)
                    if has_lfo:
                        v.lfo_phase = wrap01(v.lfo_phase + v.lfo_rate * Float32(16.0) / sr)
                        lfo_hz = sin(v.lfo_phase * TAU) * v.lfo_depth
                    var c_mod = self.ctrl_slots[v.ctrl_slot] * v.ctrl_amt if has_ctrl else Float32(0.0)
                    var base_c = v.base_cutoff if v.base_cutoff > Float32(0.0) else v.cutoff
                    var c_mult = self.live_cutoff_scale * max(Float32(0.15), Float32(1.0) + c_mod * Float32(1.5))
                    var dyn_fc = max(Float32(25.0), min(sr * Float32(0.45), base_c * c_mult + lfo_hz))
                    v.lp.set_params(dyn_fc, v.res_q, sr)
        # per-event effects (SuperDirt order: shape, crush, coarse, filters)
        if v.shape > 0:
            var drive = Float32(1) + v.shape * 10
            x = soft_clip_tanh(x * drive) / soft_clip_tanh(drive) * 0.9
        if v.crush > 0 and v.crush == v.crush:
            var crush_c = Float32(32.0) if v.crush > Float32(32.0) else max(Float32(1.0), v.crush)
            var steps = Float32(2.0) ** (crush_c - Float32(1.0))
            x = floor(x * steps + Float32(0.5)) / steps
        if v.coarse > 1:
            if v.t % v.coarse == 0:
                v.held = x
            x = v.held
        if v.use_lp and k != VK_BASS:
            x = v.lp.process(x)
        if v.use_hp:
            _ = v.hp.process(x)
            x = v.hp.hp
        var out_s = x * v.amp
        return out_s if out_s == out_s else Float32(0.0)

    def render_into(mut self, frames: Int, mut out: List[Float32]):
        """Zero-heap-allocation block render into caller-owned interleaved stereo `out`."""
        if frames <= 0:
            return
        if len(out) < frames * 2:
            out.resize(frames * 2, Float32(0.0))
        for i in range(frames * 2):
            out[i] = Float32(0.0)
        var begin = self.now()
        var end = self.cycle_at(self.frames_since + frames)
        var span = (end - begin).to_float()
        var num_tracks = len(self.program.tracks)
        if span > 0.0 and num_tracks > 0:
            for ti in range(num_tracks):
                if ti < 64 and ((self.track_mute_mask >> UInt64(ti)) & UInt64(1)) == UInt64(0):
                    continue
                var root = self.program.tracks[ti].root
                self.event_scratch.clear()
                self.program.pat.query_into_arena(root, begin, end, self.query_arena, self.event_scratch)
                var ev_n = len(self.event_scratch)
                var def_orbit = ti % MAX_FX_ORBITS
                for i in range(ev_n):
                    if not self.event_scratch[i].has_onset():
                        continue
                    if self.is_cycle_step_muted(ti, self.event_scratch[i].whole_b.to_float()):
                        continue
                    var off = Self._safe_int_f64(
                        (self.event_scratch[i].whole_b - begin).to_float() / span * Float64(frames),
                        0,
                        frames - 1,
                        0,
                    )
                    var ev_copy = self.event_scratch[i].copy()
                    self.spawn(ev_copy, max(0, min(frames - 1, off)), def_orbit, ti)
        var n_orbits = len(self.orbits)
        for oi in range(n_orbits):
            self.orbits[oi].prepare_block(frames)
        var vi = 0
        while vi < len(self.voices):
            # Move-swap voice out to avoid per-block List[Voice] element copies on RT threads.
            var v = Voice(VK_NONE)
            swap(self.voices[vi], v)
            var v_audible = (
                v.track_idx < 0
                or v.track_idx >= 64
                or ((self.track_mute_mask >> UInt64(v.track_idx)) & UInt64(1)) != UInt64(0)
            )
            var oi = max(0, min(n_orbits - 1, v.orbit))
            var has_room = v_audible and v.room > Float32(0.0)
            var has_delay = v_audible and v.delay_send > Float32(0.0)
            if has_room or has_delay:
                self.orbits[oi].has_activity = True
            for f in range(v.wait, frames):
                if v.t >= v.life:
                    break
                var x = self._sample(v)
                v.t += 1
                if not v_audible:
                    continue
                var l = x * v.gain_l
                var r = x * v.gain_r
                out[f * 2] += l
                out[f * 2 + 1] += r
                if has_room:
                    self.orbits[oi].send_l[f] += l * v.room
                    self.orbits[oi].send_r[f] += r * v.room
                if has_delay:
                    self.orbits[oi].dsend_l[f] += l * v.delay_send
                    self.orbits[oi].dsend_r[f] += r * v.delay_send
            v.wait = 0
            if v.t >= v.life:
                var last = len(self.voices) - 1
                var tail = self.voices.pop()
                if vi != last:
                    self.voices[vi] = tail^
            else:
                swap(self.voices[vi], v)
                vi += 1
        # Process each active (or orbit-0 tail) FX orbit independently and sum to master
        for oi in range(n_orbits):
            var dlen = len(self.orbits[oi].delay_l)
            if dlen <= 0:
                continue
            # Always run orbit 0 + any orbit with activity or non-zero feedback tails
            var safe_dt = Self._fin_clamp_f32(
                self.orbits[oi].delay_time, Float32(0.001), Float32(1.99), Float32(0.375)
            )
            var dframes = max(1, min(dlen - 1, Self._safe_int_f32(safe_dt * self.sr, 1, dlen - 1, 1)))
            var dfb = self.orbits[oi].delay_fb
            var run_orbit = oi == 0 or self.orbits[oi].has_activity
            if not run_orbit:
                # Check if reverb or delay still has energy
                if abs(self.orbits[oi].delay_l[(self.orbits[oi].delay_idx - dframes + dlen) % dlen]) > Float32(1e-6):
                    run_orbit = True
                elif abs(self.orbits[oi].delay_r[(self.orbits[oi].delay_idx - dframes + dlen) % dlen]) > Float32(1e-6):
                    run_orbit = True
            if not run_orbit:
                continue
            for f in range(frames):
                var wet = self.orbits[oi].reverb.process_send(
                    self.orbits[oi].send_l[f], self.orbits[oi].send_r[f]
                )
                var di = self.orbits[oi].delay_idx
                var read = (di - dframes + dlen) % dlen
                var dl = self.orbits[oi].delay_l[read]
                var dr = self.orbits[oi].delay_r[read]
                self.orbits[oi].delay_l[di] = self.orbits[oi].dsend_l[f] + dr * dfb
                self.orbits[oi].delay_r[di] = self.orbits[oi].dsend_r[f] + dl * dfb
                self.orbits[oi].delay_idx = (di + 1) % dlen
                out[f * 2] += wet[0] * Float32(1.4) + dl
                out[f * 2 + 1] += wet[1] * Float32(1.4) + dr
        for f in range(frames):
            out[f * 2] = soft_clip_tanh(out[f * 2] * self.master)
            out[f * 2 + 1] = soft_clip_tanh(out[f * 2 + 1] * self.master)
        self.frames_since += frames
        self.advance_envelopes(frames)

    def render(mut self, frames: Int) -> List[Float32]:
        """Schedule the events starting in the next `frames` and mix them.
        Returns interleaved stereo floats."""
        if frames <= 0:
            return List[Float32]()
        var out = List[Float32](length=frames * 2, fill=0.0)
        self.render_into(frames, out)
        return out^

    def render_i16(mut self, frames: Int) -> List[Int16]:
        if frames <= 0:
            return List[Int16]()
        var f = self.render(frames)
        var out = List[Int16](capacity=len(f))
        for i in range(len(f)):
            var clamped = Self._fin_clamp_f32(f[i], Float32(-1.0), Float32(1.0), Float32(0.0))
            out.append(Int16(Int(clamped * 32767.0)))
        return out^


@always_inline
def wrap01(x: Float32) -> Float32:
    return x - floor(x)


def _put16(mut b: List[UInt8], v: Int):
    b.append(UInt8(v & 0xFF))
    b.append(UInt8((v >> 8) & 0xFF))


def _put32(mut b: List[UInt8], v: Int):
    for i in range(4):
        b.append(UInt8((v >> (8 * i)) & 0xFF))


def encode_wav16(samples: List[Int16], sample_rate: Int, channels: Int = 2) -> List[UInt8]:
    var b = List[UInt8](capacity=44 + len(samples) * 2)
    for c in "RIFF".as_bytes():
        b.append(c)
    _put32(b, 36 + len(samples) * 2)
    for c in "WAVEfmt ".as_bytes():
        b.append(c)
    _put32(b, 16)
    _put16(b, 1)
    _put16(b, channels)
    _put32(b, sample_rate)
    _put32(b, sample_rate * channels * 2)
    _put16(b, channels * 2)
    _put16(b, 16)
    for c in "data".as_bytes():
        b.append(c)
    _put32(b, len(samples) * 2)
    for s in samples:
        _put16(b, Int(s) & 0xFFFF)
    return b^


comptime MAX_WAV_FRAMES: Int = 16_777_216


def render_to_wav(code: String, seconds: Float64, path: String, sample_rate: Int = 48000) raises -> Int:
    """Offline render of a Tidal program; returns events played."""
    if not isfinite(seconds) or seconds <= 0.0 or sample_rate <= 0:
        return 0
    var raw_frames = seconds * Float64(sample_rate)
    if not isfinite(raw_frames) or raw_frames <= 0.0 or raw_frames > Float64(MAX_WAV_FRAMES):
        return 0
    var total = Int(raw_frames)
    if total <= 0 or total > MAX_WAV_FRAMES:
        return 0
    var engine = CyclesEngine(sample_rate)
    var errs = engine.load(code)
    if len(errs) > 0:
        var msg = String("program has errors:")
        for e in errs:
            msg += "\n  " + e
        raise Error(msg)
    var pcm = List[Int16](capacity=total * 2)
    var done = 0
    while done < total:
        var n = min(512, total - done)
        var block = engine.render_i16(n)
        for s in block:
            pcm.append(s)
        done += n
    var bytes = encode_wav16(pcm, sample_rate)
    if not write_bytes(path, bytes):
        raise Error("could not write " + path)
    return engine.events_played


def render_loop_to_wav(code: String, cycles: Int, path: String, sample_rate: Int = 48000) raises -> Int:
    """Render exactly `cycles` cycles as a seamless loop: one warm-up pass is
    rendered and thrown away, so the reverb/delay tails that wrap around the
    loop point are already in the captured pass. Returns the frame count."""
    if cycles <= 0 or sample_rate <= 0:
        return 0
    var engine = CyclesEngine(sample_rate)
    var errs = engine.load(code)
    if len(errs) > 0:
        var msg = String("program has errors:")
        for e in errs:
            msg += "\n  " + e
        raise Error(msg)
    var start = Frac.of(cycles)
    var stop = Frac.of(cycles * 2)
    # warm-up: render up to the frame where cycle `cycles` begins
    var cps = engine.cps_frac
    if cps.num <= 0 or cps.den <= 0:
        return 0
    var warm_f = (start / cps).to_float() * Float64(sample_rate) + 0.5
    var loop_f = ((stop - start) / cps).to_float() * Float64(sample_rate) + 0.5
    if not isfinite(warm_f) or not isfinite(loop_f) or warm_f < 0.0 or loop_f <= 0.0:
        return 0
    if warm_f > Float64(MAX_WAV_FRAMES) or loop_f > Float64(MAX_WAV_FRAMES):
        return 0
    var warm = Int(warm_f)
    var loop_frames = Int(loop_f)
    if warm < 0 or loop_frames <= 0 or loop_frames > MAX_WAV_FRAMES:
        return 0
    var done = 0
    while done < warm:
        var n = min(512, warm - done)
        _ = engine.render(n)
        done += n
    var pcm = List[Int16](capacity=loop_frames * 2)
    done = 0
    while done < loop_frames:
        var n = min(512, loop_frames - done)
        var block = engine.render_i16(n)
        for s in block:
            pcm.append(s)
        done += n
    var bytes = encode_wav16(pcm, sample_rate)
    if not write_bytes(path, bytes):
        raise Error("could not write " + path)
    return loop_frames
