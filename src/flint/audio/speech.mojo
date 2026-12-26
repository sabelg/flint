"""Engine-Generic Synchronous Speech & Giant-Robot AI OS DSP Synthesizer (`flint.audio.speech`).

Synthesizes intelligible spoken tactical guidance into 48 kHz Stereo `WavClip`s:
  1. Renders dry 24 kHz speech with one of two backends:
     - **Kokoro** (default when its weights load): `flint.ml.kokoro`, the 82M-parameter neural
       TTS, with one voice pack / speed / pitch per `VOICE_*` profile (`kokoro_voice_preset`).
       Moonshine word error ~2 % dry (Klatt: ~24 %). It runs at ~0.3-0.5 RTF, so finished clips
       are cached on disk (below) and can be generated ahead of time (`pregenerate_speech_lines`).
     - **Klatt** (fallback): Flint's pure-Mojo rule-based formant voice
       (`flint.audio.formant_tts`: misaki G2P, Klatt-style duration / F0 rules, cascade-parallel
       formant synthesizer with an LF glottal source). Each `VOICE_*` profile maps to one
       `formant_voice` preset (vocal-tract scale, F0 register, range, rate and voice quality).
       G2P is rules-only by default; set `FLINT_G2P_DIR` to a misaki lexicon directory
       (`us_gold.json` / `us_silver.json`, `gb_*` for British presets) for dictionary
       pronunciations.
  2. Masters dry speech through a 48 kHz Stereo Giant-Robot / Spaceship OS DSP chain:
     cubic Hermite upsampling, dual-head raised-cosine granular 3-voice harmonizer
     (`-26 cents` Left @ `6.5 ms` Haas, `+26 cents` Right @ `10.5 ms` Haas, and
     `-4.6 st` `0.765x` deep chest sub-voice), dual short-lag (`0.78 ms` & `2.38 ms`)
     titanium vocal-box comb resonance, warm `CytomicSVF` studio vocal-body sculpting,
     and dark-titanium `StereoReverbFDN` cockpit spatialization.

Backend selection (`active_speech_backend`):
  - `FLINT_SPEECH_BACKEND` = `auto` (default) | `kokoro` | `klatt`. `auto` and `kokoro` use Kokoro
    when its weights load and fall back to Klatt otherwise (a clip is never lost).
  - Kokoro weights: `$FLINT_KOKORO_DIR`, else `~/flint-models/kokoro` (`tools/kokoro/fetch.sh`:
    `model.onnx`, `voices/*.bin`, `lexicon/*.json`), else none. The model loads once per process
    (on the first Kokoro clip) and stays cached; it runs on the CPU (`FLINT_KOKORO_GPU=1` moves it
    to the MAX GPU: ~1 s slower to load, similar speed for short lines).

Clip cache (Kokoro clips only; Klatt renders far faster than real time): finished 48 kHz clips live
in `$FLINT_SPEECH_CACHE_DIR`, else `$XDG_CACHE_HOME/flint/speech`, else `~/.cache/flint/speech`, one
file per hash(backend, voice preset, text, profile / chain parameters, model). The full key is stored
in the file and checked on load. Entries are only ever added, never deleted.
`FLINT_SPEECH_CACHE_DIR=off` disables the cache.
"""
from std.collections import Dict
from std.math import sin, cos, exp, floor, abs, sqrt
from std.ffi import external_call, _get_global
from std.time import perf_counter_ns
from std.sys import size_of
from std.sys.defines import is_defined
from std.sys.info import CompilationTarget
from flint.platform.dynlib import dl_open, dl_sym, dl_close
from flint.platform.os import env_now, file_size, read_bytes, write_bytes, make_dirs, rename_file, close_fd, last_errno, EINTR
from flint.platform.audio import WavClip
from flint.platform.dsp import (
    DSP_TAU,
    PinkNoise,
    CytomicSVF,
    StereoReverbFDN,
    hash_white_noise,
    soft_clip_tanh,
    tube_saturate,
    wrap_phase01,
)
from flint.audio.formant_tts.api import FormantTTS, FORMANT_TTS_SAMPLE_RATE
from flint.audio.formant_tts.voices import formant_voice, FV_DEFAULT
from flint.audio.server import AudioServer, SoundHandle, BUS_VOICE
from flint.core.serial import fnv64
from flint.core.resource import Resource

comptime KOKORO_SAMPLE_RATE: Int = 24000
comptime KOKORO_STYLE_DIM: Int = 256

comptime _SPEECH_IS_WINDOWS: Bool = (
    is_defined["_WIN32"]()
    or is_defined["FLINT_TARGET_WINDOWS"]()
    or (
        (not CompilationTarget.is_linux())
        and (not CompilationTarget.is_macos())
        and (not is_defined["TARGET_OS_IPHONE"]())
        and (not is_defined["FLINT_TARGET_IOS"]())
        and (not is_defined["__ANDROID__"]())
        and (not is_defined["FLINT_TARGET_ANDROID"]())
        and (not is_defined["__wasm__"]())
        and (not is_defined["FLINT_TARGET_WASM"]())
    )
)


def _speech_hash64(name: StaticString) -> UInt64:
    """Local FNV-1a + SplitMix64 resource ID hash (matches `comp_hash64` without upward `ecs` helper calls)."""
    var bytes = name.as_bytes()
    var h = UInt64(0xCBF29CE484222325)
    for i in range(len(bytes)):
        h = (h ^ UInt64(bytes[i])) * UInt64(0x100000001B3)
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    h *= UInt64(0x94D049BB133111EB)
    h ^= h >> 31
    return h if h != 0 else UInt64(1)


comptime SPEECH_OUT_RATE: Int = 48000
comptime SPEECH_OUT_SR_F: Float32 = 48000.0

comptime SPEECH_BACKEND_KLATT: Int = 0
comptime SPEECH_BACKEND_KOKORO: Int = 1
comptime SPEECH_BACKEND_AUTO: Int = 2

# Bump when a chain, gain or preset change alters cached clips (it is part of every cache key).
comptime SPEECH_CACHE_REVISION: Int = 1
comptime _CACHE_MAGIC = "FLSPCH01"

# Kokoro dry level into the chains. Kokoro's crest factor is ~6.5-7 against Klatt's ~3-4, so peak
# normalisation (Klatt) would leave it ~6 dB quieter and barely touch the saturation stages; Kokoro
# is RMS-normalised instead, with a soft knee on the sparse plosive peaks.
comptime _KOKORO_DRY_RMS: Float32 = 0.24
comptime _KOKORO_PEAK_CAP: Float32 = 1.6


def _formant_speech_mono(text: String, voice_id: Int, rate_wpm: Int = 0) -> List[Float32]:
    """Dry 24 kHz mono speech from the formant voice preset `voice_id` (`FV_*`).

    `rate_wpm > 0` overrides the preset's speaking rate. Uses the misaki lexicon in
    `FLINT_G2P_DIR` when it is set and loads, else the rules-only G2P. Never raises: a G2P
    failure returns an empty buffer."""
    var v = formant_voice(voice_id)
    if rate_wpm > 0:
        v.rate_wpm = Float32(rate_wpm)
    var lex = env_now("FLINT_G2P_DIR")
    try:
        if lex.byte_length() > 0:
            try:
                var tts_lex = FormantTTS.load(lex, v.british)
                return tts_lex.synthesize(text, v)
            except:
                pass
        var tts = FormantTTS(v.british)
        return tts.synthesize(text, v)
    except:
        return List[Float32]()


def _synth_klatt_fallback_mono(text: String, voice_id: Int = FV_DEFAULT) -> List[Float32]:
    """Dry 24 kHz mono formant speech (kept under its historical name for tools and evals)."""
    return _formant_speech_mono(text, voice_id)


# ==============================================================================
# Kokoro voice presets
# ==============================================================================

@fieldwise_init
struct KokoroVoicePreset(Copyable, Movable):
    """Kokoro rendering of one `VOICE_*` profile.

    `voice` is a pack name (`voices/<name>.bin`) or a style blend `"a*0.7+b*0.3"`. `speed` is
    Kokoro's duration scale (>1 faster), `pitch` the chain's granular pitch ratio (1 = none),
    `british` selects the misaki GB lexicon (the b* packs were trained on it)."""
    var voice: String
    var speed: Float64
    var pitch: Float32
    var british: Bool


def kokoro_voice_preset(profile_id: Int) -> KokoroVoicePreset:
    """Voice pack / speed / pitch per `VOICE_*` profile (packs from `tools/kokoro/fetch.sh`)."""
    if profile_id == VOICE_AI_OS:
        # calm synthetic RP male (the espeak preset was en-gb RP); unhurried, the harmonizer adds the machine
        return KokoroVoicePreset("bm_george", 0.94, 1.0, True)
    if profile_id == VOICE_BRIDGE_FEMALE:
        # composed US bridge officer, crisp and a touch brisk
        return KokoroVoicePreset("af_heart", 1.05, 1.0, False)
    if profile_id == VOICE_ACE_BARITONE:
        # relaxed veteran: Michael's natural register, slightly unhurried
        return KokoroVoicePreset("am_michael", 0.97, 1.0, False)
    if profile_id == VOICE_ACE_TENOR:
        # young, fast, bright: Michael +1.3 st through the chain's pitch stage, quicker delivery
        return KokoroVoicePreset("am_michael", 1.08, 1.08, False)
    if profile_id == VOICE_ACE_CRIMSON:
        # confident British female ace; the chain adds the alien chorus
        return KokoroVoicePreset("bf_emma", 1.02, 1.0, True)
    return KokoroVoicePreset("af_heart", 1.0, 1.0, False)


# ==============================================================================
# Backend selection & the process-wide Kokoro model
# ==============================================================================

comptime NeuralTtsEnsureFn = def(String, Bool) thin -> Bool
comptime NeuralTtsSynthFn = def(String, String, Float64, Bool, Pointer[List[Float32], MutAnyOrigin]) thin -> Bool


struct _KokoroSlot(Movable):
    """Process-wide neural TTS hook & cache telemetry slot (zero upward `flint.ml` dependency)."""
    var ensure_fn_addr: Int
    var synth_fn_addr: Int
    var loaded: Bool
    var dir: String          # the directory neural weights were loaded from (or last failed to load)
    var tried: Bool
    var load_seconds: Float64
    var cache_hits: Int
    var cache_misses: Int
    var kokoro_clips: Int
    var mutex: Int

    def __init__(out self):
        self.ensure_fn_addr = 0
        self.synth_fn_addr = 0
        self.loaded = False
        self.dir = String()
        self.tried = False
        self.load_seconds = 0.0
        self.cache_hits = 0
        self.cache_misses = 0
        self.kokoro_clips = 0
        self.mutex = external_call["calloc", Int](Int(1), Int(128))


def register_neural_tts_provider(ensure_fn: NeuralTtsEnsureFn, synth_fn: NeuralTtsSynthFn):
    """Registers an external neural TTS backend (e.g. `flint.ml.kokoro`) without introducing
    an upward import from `flint.platform.speech` into `flint.ml`."""
    var s = _slot()
    _lock(s)
    var ef = ensure_fn
    var sf = synth_fn
    s[].ensure_fn_addr = Pointer(to=ef).unsafe_bitcast[Int]()[unsafe_offset=0]
    s[].synth_fn_addr = Pointer(to=sf).unsafe_bitcast[Int]()[unsafe_offset=0]
    s[].tried = False
    s[].loaded = False
    _unlock(s)


def clear_neural_tts_provider():
    """Clears any registered neural TTS backend hook, reverting to Pure-Mojo Klatt formant TTS."""
    var s = _slot()
    _lock(s)
    s[].ensure_fn_addr = 0
    s[].synth_fn_addr = 0
    s[].tried = False
    s[].loaded = False
    _unlock(s)


def has_neural_tts_provider() -> Bool:
    """Returns True when an external neural TTS provider (e.g. Kokoro via `AudioPlugin`) is registered."""
    var s = _slot()
    _lock(s)
    var ok = s[].ensure_fn_addr != 0 and s[].synth_fn_addr != 0
    _unlock(s)
    return ok


def _slot_init() -> Optional[Pointer[NoneType, MutUntrackedOrigin]]:
    var raw = external_call["calloc", Int](Int(1), max(64, size_of[_KokoroSlot]()))
    var p = Pointer[_KokoroSlot, MutAnyOrigin](unsafe_from_address=raw)
    __get_address_as_uninit_lvalue(p._mlir_value) = _KokoroSlot()
    return Pointer[NoneType, MutUntrackedOrigin](unsafe_from_address=raw)


def _slot_destroy(p: Optional[Pointer[NoneType, MutUntrackedOrigin]]):
    # The model lives until the process exits.
    pass


def _slot() -> Pointer[_KokoroSlot, MutAnyOrigin]:
    var g = _get_global["FLINT_SPEECH_KOKORO_SLOT", _slot_init, _slot_destroy]()
    return Pointer[_KokoroSlot, MutAnyOrigin](unsafe_from_address=Int(g.value()))


def _lock(s: Pointer[_KokoroSlot, MutAnyOrigin]):
    _ = external_call["pthread_mutex_lock", Int32](s[].mutex)


def _unlock(s: Pointer[_KokoroSlot, MutAnyOrigin]):
    _ = external_call["pthread_mutex_unlock", Int32](s[].mutex)


def speech_backend_request() -> Int:
    """`FLINT_SPEECH_BACKEND`: `klatt` / `kokoro` / anything else (default) = `auto`."""
    var v = env_now("FLINT_SPEECH_BACKEND").lower()
    if v == "klatt" or v == "formant":
        return SPEECH_BACKEND_KLATT
    if v == "kokoro":
        return SPEECH_BACKEND_KOKORO
    return SPEECH_BACKEND_AUTO


def speech_backend_name(backend: Int) -> String:
    if backend == SPEECH_BACKEND_KOKORO:
        return "kokoro"
    if backend == SPEECH_BACKEND_KLATT:
        return "klatt"
    return "auto"


def _kokoro_dir_ok(dir: String) -> Bool:
    """`dir` holds the Kokoro graph and at least one of the preset voice packs."""
    if dir.byte_length() == 0:
        return False
    if file_size(dir + "/model.onnx") <= 0 and file_size(dir + "/onnx/model.onnx") <= 0:
        return False
    var packs: List[String] = ["af_heart", "am_michael", "bm_george", "bf_emma"]
    for p in packs:
        if file_size(dir + "/voices/" + p + ".bin") > 0:
            return True
    return False


def kokoro_weights_dir() -> String:
    """`$FLINT_KOKORO_DIR`, then `~/flint-models/kokoro`, then "" (no weights)."""
    var e = env_now("FLINT_KOKORO_DIR")
    if _kokoro_dir_ok(e):
        return e
    var home = env_now("HOME")
    if home.byte_length() > 0 and _kokoro_dir_ok(home + "/flint-models/kokoro"):
        return home + "/flint-models/kokoro"
    return String()


def _ensure_kokoro_locked(s: Pointer[_KokoroSlot, MutAnyOrigin], dir: String) -> Bool:
    """Loads neural TTS weights through the registered provider hook. Caller holds the lock."""
    if s[].ensure_fn_addr == 0 or s[].synth_fn_addr == 0:
        return False
    if s[].tried and s[].dir == dir:
        return s[].loaded
    s[].tried = True
    s[].dir = dir
    s[].loaded = False
    var t0 = perf_counter_ns()
    var gpu = env_now("FLINT_KOKORO_GPU") == "1"
    var fn_addr = s[].ensure_fn_addr
    s[].loaded = Pointer(to=fn_addr).unsafe_bitcast[NeuralTtsEnsureFn]()[unsafe_offset=0](dir, gpu)
    s[].load_seconds = Float64(perf_counter_ns() - t0) / 1e9
    return s[].loaded


def active_speech_backend() -> Int:
    """The backend the next clip will use (loads Kokoro on first use in `auto` / `kokoro`)."""
    if speech_backend_request() == SPEECH_BACKEND_KLATT:
        return SPEECH_BACKEND_KLATT
    var dir = kokoro_weights_dir()
    if dir.byte_length() == 0:
        return SPEECH_BACKEND_KLATT
    var s = _slot()
    _lock(s)
    var ok = _ensure_kokoro_locked(s, dir)
    _unlock(s)
    return SPEECH_BACKEND_KOKORO if ok else SPEECH_BACKEND_KLATT


def kokoro_load_seconds() -> Float64:
    """Wall time of the (single) Kokoro model load, 0 before it."""
    var s = _slot()
    return s[].load_seconds


def speech_cache_stats() -> Tuple[Int, Int]:
    """(hits, misses) of the on-disk clip cache in this process."""
    var s = _slot()
    return (s[].cache_hits, s[].cache_misses)


def kokoro_clips_rendered() -> Int:
    """Clips this process synthesised with Kokoro (cache hits excluded)."""
    var s = _slot()
    return s[].kokoro_clips


def _kokoro_dry_mono(text: String, preset: KokoroVoicePreset, speed: Float64) -> List[Float32]:
    """Dry 24 kHz neural speech via registered provider hook; empty when unavailable."""
    var dir = kokoro_weights_dir()
    if dir.byte_length() == 0:
        return List[Float32]()
    var s = _slot()
    _lock(s)
    var out = List[Float32]()
    if _ensure_kokoro_locked(s, dir) and s[].synth_fn_addr != 0:
        var fn_addr = s[].synth_fn_addr
        var out_ptr = Pointer[List[Float32], MutAnyOrigin](unsafe_from_address=Int(Pointer(to=out)))
        var ok = Pointer(to=fn_addr).unsafe_bitcast[NeuralTtsSynthFn]()[unsafe_offset=0](
            text, preset.voice, speed, preset.british, out_ptr
        )
        if ok and len(out) > 0:
            s[].kokoro_clips += 1
        else:
            out.clear()
    _unlock(s)
    return out^


# ==============================================================================
# On-disk clip cache
# ==============================================================================

def speech_cache_dir() -> String:
    """`$FLINT_SPEECH_CACHE_DIR` (`off` / `0` disables), else `$XDG_CACHE_HOME/flint/speech`,
    else `~/.cache/flint/speech`; "" when none can be formed."""
    var o = env_now("FLINT_SPEECH_CACHE_DIR")
    if o.byte_length() > 0:
        if o == "off" or o == "0" or o == "none":
            return String()
        return o
    var x = env_now("XDG_CACHE_HOME")
    if x.byte_length() > 0:
        return x + "/flint/speech"
    var home = env_now("HOME")
    if home.byte_length() > 0:
        return home + "/.cache/flint/speech"
    return String()


def _hex64(v: UInt64) -> String:
    var digits = "0123456789abcdef"
    var out = String()
    for i in range(16):
        var nib = Int((v >> UInt64(60 - 4 * i)) & UInt64(15))
        out += String(digits[byte=nib])
    return out^


def _kokoro_model_tag(dir: String) -> String:
    var m = file_size(dir + "/model.onnx")
    if m <= 0:
        m = file_size(dir + "/onnx/model.onnx")
    return dir + "#" + String(m)


def _clip_cache_key(chain: String, text: String, preset: KokoroVoicePreset, speed: Float64,
                    profile_id: Int, lead_in_sec: Float32, radio_bandpass: Bool) -> String:
    var k = String("rev=") + String(SPEECH_CACHE_REVISION)
    k += "|backend=kokoro|model=" + _kokoro_model_tag(kokoro_weights_dir())
    k += "|chain=" + chain + "|profile=" + String(profile_id)
    k += "|voice=" + preset.voice + "|speed=" + String(speed) + "|pitch=" + String(preset.pitch)
    k += "|gb=" + ("1" if preset.british else "0")
    k += "|lead=" + String(lead_in_sec) + "|band=" + ("1" if radio_bandpass else "0")
    k += "|text=" + text
    return k^


def _cache_path(key: String) -> String:
    var dir = speech_cache_dir()
    if dir.byte_length() == 0:
        return String()
    var b = List[UInt8]()
    for c in key.as_bytes():
        b.append(c)
    return dir + "/" + _hex64(fnv64(b)) + ".flspeech"


def _u32_at(d: List[UInt8], o: Int) -> Int:
    return Int(d[o]) | (Int(d[o + 1]) << 8) | (Int(d[o + 2]) << 16) | (Int(d[o + 3]) << 24)


def _put_u32(mut d: List[UInt8], v: Int):
    d.append(UInt8(v & 255))
    d.append(UInt8((v >> 8) & 255))
    d.append(UInt8((v >> 16) & 255))
    d.append(UInt8((v >> 24) & 255))


def _cache_load(key: String) -> WavClip:
    var clip = WavClip()
    var path = _cache_path(key)
    if path.byte_length() == 0 or file_size(path) <= 0:
        return clip^
    var d = read_bytes(path)
    var magic = String(_CACHE_MAGIC)
    var mb = magic.as_bytes()
    if len(d) < 8 + 16:
        return clip^
    for i in range(8):
        if d[i] != mb[i]:
            return clip^
    var klen = _u32_at(d, 8)
    var kb = key.as_bytes()
    if klen != len(kb) or len(d) < 12 + klen + 12:
        return clip^
    for i in range(klen):
        if d[12 + i] != kb[i]:
            return clip^
    var o = 12 + klen
    var ch = _u32_at(d, o)
    var sr = _u32_at(d, o + 4)
    var n = _u32_at(d, o + 8)
    o += 12
    if ch < 1 or ch > 2 or sr <= 0 or len(d) < o + 2 * n:
        return clip^
    clip.samples.reserve(n)
    for i in range(n):
        var u = Int(d[o + 2 * i]) | (Int(d[o + 2 * i + 1]) << 8)
        clip.samples.append(Int16(u - 65536 if u >= 32768 else u))
    clip.channels = ch
    clip.sample_rate = sr
    clip.valid = True
    return clip^


def _cache_store(key: String, clip: WavClip):
    var path = _cache_path(key)
    if path.byte_length() == 0 or not clip.valid:
        return
    if not make_dirs(speech_cache_dir()):
        return
    var d = List[UInt8](capacity=12 + key.byte_length() + 12 + 2 * len(clip.samples))
    for c in String(_CACHE_MAGIC).as_bytes():
        d.append(c)
    _put_u32(d, key.byte_length())
    for c in key.as_bytes():
        d.append(c)
    _put_u32(d, clip.channels)
    _put_u32(d, clip.sample_rate)
    _put_u32(d, len(clip.samples))
    for v in clip.samples:
        var u = Int(v)
        if u < 0:
            u += 65536
        d.append(UInt8(u & 255))
        d.append(UInt8((u >> 8) & 255))
    # write a private temp file, then rename over: readers never see a partial clip
    var tmp = path + ".tmp" + String(Int(external_call["getpid", Int32]()))
    if write_bytes(tmp, d):
        _ = rename_file(tmp, path)


def _cache_count(hit: Bool):
    var s = _slot()
    _lock(s)
    if hit:
        s[].cache_hits += 1
    else:
        s[].cache_misses += 1
    _unlock(s)


# ==============================================================================
# Shared dry-voice staging
# ==============================================================================

struct _Dry(Movable):
    """Dry mono voice handed to a chain: samples, rate, backend and the chain pitch ratio."""
    var mono: List[Float32]
    var sample_rate: Int
    var backend: Int
    var pitch: Float32

    def __init__(out self, var mono: List[Float32], sample_rate: Int, backend: Int, pitch: Float32):
        self.mono = mono^
        self.sample_rate = sample_rate
        self.backend = backend
        self.pitch = pitch


def _kokoro_dry(text: String, profile_id: Int, rate_scale: Float64) -> _Dry:
    var preset = kokoro_voice_preset(profile_id)
    var mono = _kokoro_dry_mono(text, preset, preset.speed * rate_scale)
    return _Dry(mono^, KOKORO_SAMPLE_RATE, SPEECH_BACKEND_KOKORO, preset.pitch)


def _stage_dry48(dry: _Dry, peak_target: Float32, fade_in_len: Float32, fade_out_len: Float32) -> List[Float32]:
    """Trim, level and Hermite-upsample a dry voice to 48 kHz.

    Klatt: trailing-silence trim and peak normalisation to `peak_target` (unchanged).
    Kokoro: leading / trailing silence trim (the lead-in is the chain's job), RMS normalisation to
    `_KOKORO_DRY_RMS` with the gain capped at `_KOKORO_PEAK_CAP / peak` and a soft knee above 0.7."""
    var mono = dry.mono.copy()
    if len(mono) < 64:
        mono = List[Float32](length=64, fill=0.0)
    var kok = dry.backend == SPEECH_BACKEND_KOKORO
    var src_sr = dry.sample_rate

    var end_idx = len(mono)
    var thr = Float32(0.0025)
    var start_idx = 0
    if kok:
        var pk0 = Float32(0.0)
        for x in mono:
            pk0 = max(pk0, abs(x))
        thr = max(Float32(0.0025), pk0 * Float32(0.006))
        while start_idx < end_idx - 256 and abs(mono[start_idx]) < thr:
            start_idx += 1
        start_idx = max(0, start_idx - src_sr // 100)    # keep 10 ms before the onset
    while end_idx > start_idx + 256 and abs(mono[end_idx - 1]) < thr:
        end_idx -= 1
    if kok:
        end_idx = min(len(mono), end_idx + src_sr // 50)  # 20 ms release

    var peak = Float32(0.05)
    var e = Float64(0.0)
    var ne = 0
    for i in range(start_idx, end_idx):
        var a = abs(mono[i])
        if a > peak:
            peak = a
    var gain = peak_target / peak
    if kok:
        # RMS over the active samples (> -40 dB re peak) so pauses do not dilute it
        for i in range(start_idx, end_idx):
            var a = abs(mono[i])
            if a > peak * Float32(0.01):
                e += Float64(a) * Float64(a)
                ne += 1
        var rms = Float32(sqrt(e / Float64(max(1, ne)))) if ne > 0 else Float32(0.05)
        gain = min(_KOKORO_DRY_RMS / max(rms, Float32(1e-4)), _KOKORO_PEAK_CAP / peak)

    var n_src = end_idx - start_idx
    var voice_frames = max(64, Int(Float64(n_src) * Float64(SPEECH_OUT_RATE) / Float64(src_sr)))
    var step_src = Float64(src_sr) / Float64(SPEECH_OUT_RATE)
    var dry48 = List[Float32](capacity=voice_frames)
    for vf in range(voice_frames):
        var src_pos = Float64(start_idx) + Float64(vf) * step_src
        var fade_in = min(Float32(1.0), Float32(vf) / fade_in_len)
        var fade_out = min(Float32(1.0), Float32(voice_frames - vf) / fade_out_len)
        var x = _hermite_sample(mono, src_pos) * gain
        if kok:
            var ax = abs(x)
            if ax > Float32(0.7):
                # soft knee: 0.7 + 0.3 * tanh((|x| - 0.7) / 0.3), never above 1.0
                var over = soft_clip_tanh((ax - Float32(0.7)) / Float32(0.3)) * Float32(0.3)
                x = (Float32(0.7) + over) if x > 0 else -(Float32(0.7) + over)
        dry48.append(x * fade_in * fade_out)
    return dry48^


@always_inline
def _hermite_sample(buf: List[Float32], pos: Float64) -> Float32:
    var n = len(buf)
    if n == 0:
        return 0.0
    var i1 = Int(floor(pos))
    var frac = Float32(pos - floor(pos))
    var i0 = max(0, min(n - 1, i1 - 1))
    var ic = max(0, min(n - 1, i1))
    var i2 = max(0, min(n - 1, i1 + 1))
    var i3 = max(0, min(n - 1, i1 + 2))
    var y0 = buf[i0]
    var y1 = buf[ic]
    var y2 = buf[i2]
    var y3 = buf[i3]
    var c0 = y1
    var c1 = Float32(0.5) * (y2 - y0)
    var c2 = y0 - Float32(2.5) * y1 + Float32(2.0) * y2 - Float32(0.5) * y3
    var c3 = Float32(0.5) * (y3 - y0) + Float32(1.5) * (y1 - y2)
    return ((c3 * frac + c2) * frac + c1) * frac + c0


def _pitch_shift_ola(x: List[Float32], ratio: Float32, grain: Int) -> List[Float32]:
    """Dual-head raised-cosine (`Hann`) time-preserving granular pitch-shifter (`48 kHz`)."""
    var n = len(x)
    var out = List[Float32](capacity=max(1, n))
    if n < 4:
        for i in range(n):
            out.append(x[i])
        return out^

    var g_f = Float32(max(128, grain))
    var delta = (Float32(1.0) - ratio) / g_f
    var ph = Float32(0.0)
    var max_pos = Float32(n - 2)

    for i in range(n):
        ph = wrap_phase01(ph + delta)
        var p2 = wrap_phase01(ph + Float32(0.5))
        var w1 = Float32(0.5) - Float32(0.5) * cos(DSP_TAU * ph)
        var w2 = Float32(0.5) - Float32(0.5) * cos(DSP_TAU * p2)

        var pos1 = max(Float32(0.0), min(max_pos, Float32(i) - ph * g_f))
        var pos2 = max(Float32(0.0), min(max_pos, Float32(i) - p2 * g_f))
        var i1 = Int(pos1)
        var f1 = pos1 - Float32(i1)
        var i2 = Int(pos2)
        var f2 = pos2 - Float32(i2)

        var s1 = x[i1] * (Float32(1.0) - f1) + x[i1 + 1] * f1
        var s2 = x[i2] * (Float32(1.0) - f2) + x[i2 + 1] * f2
        out.append(s1 * w1 + s2 * w2)
    return out^


# ==============================================================================
# AI OS (Giant-Robot / Spaceship OS) chain
# ==============================================================================

def synth_ai_copilot_clip(
    text: String,
    lead_in_sec: Float32 = 0.24,
    voice_name: String = "en-gb-x-rp+m3",
    rate_wpm: Int = 148,
    pitch_0_99: Int = 26,
    range_0_99: Int = 20,
) -> WavClip:
    """Synthesizes a 48 kHz Stereo Giant-Robot / Spaceship OS AI Co-Pilot voice `WavClip`.
    Includes `lead_in_sec` pre-roll so the simultaneous Guidance Start Alert Chime rings
    cleanly while `NativeAudio` smoothly auto-ducks BGM before the first spoken word.
    With Kokoro, `rate_wpm` scales the preset speed (148 = preset)."""
    # `voice_name` / `pitch_0_99` / `range_0_99` were espeak-ng controls; the AI OS preset
    # (Kokoro voice pack, or the calm RP baritone formant voice) now carries voice, register and range.
    _ = voice_name
    _ = pitch_0_99
    _ = range_0_99
    if active_speech_backend() == SPEECH_BACKEND_KOKORO:
        var rate_scale = Float64(rate_wpm) / 148.0 if rate_wpm > 0 else 1.0
        var preset = kokoro_voice_preset(VOICE_AI_OS)
        var key = _clip_cache_key("ai_os", text, preset, preset.speed * rate_scale, VOICE_AI_OS, lead_in_sec, False)
        var hit = _cache_load(key)
        if hit.valid:
            _cache_count(True)
            return hit^
        var dry = _kokoro_dry(text, VOICE_AI_OS, rate_scale)
        if len(dry.mono) >= 64:
            _cache_count(False)
            var clip = _ai_os_chain(dry, lead_in_sec)
            _cache_store(key, clip)
            return clip^
    var mono = _formant_speech_mono(text, VOICE_AI_OS, rate_wpm)
    return _ai_os_chain(_Dry(mono^, FORMANT_TTS_SAMPLE_RATE, SPEECH_BACKEND_KLATT, 1.0), lead_in_sec)


def _ai_os_chain(dry: _Dry, lead_in_sec: Float32) -> WavClip:
    var kok = dry.backend == SPEECH_BACKEND_KOKORO
    # Peak-normalize dry mono buffer to consistent studio vocal level (`0.82`; Kokoro: RMS staging)
    var dry48 = _stage_dry48(dry, 0.82, 384.0, 480.0)
    var voice_frames = len(dry48)
    var lead_frames = max(0, Int(lead_in_sec * SPEECH_OUT_SR_F))
    var tail_frames = Int(Float32(0.095) * SPEECH_OUT_SR_F)
    var total_frames = lead_frames + voice_frames + tail_frames

    # 3-Voice Binaural Giant-Robot OS Harmonizer:
    #   - Left micro-pitch (`0.985x`, `-26 cents`) @ `6.5 ms` (`312` samples) Haas offset
    #   - Right micro-pitch (`1.015x`, `+26 cents`) @ `10.5 ms` (`504` samples) Haas offset
    #   - Deep chest sub-harmonic layer (`0.765x`, `-4.6 semitones`) anchored dead-center
    var v_l = _pitch_shift_ola(dry48, 0.985, 1680)
    var v_r = _pitch_shift_ola(dry48, 1.015, 1680)
    var v_sub = _pitch_shift_ola(dry48, 0.765, 1920)
    var haas_l = 312
    var haas_r = 504

    # Kokoro: natural voices are already bright in 2-4 kHz (Klatt's were dark), so the presence lift
    # is halved; the harmonizer / comb / reverb character is unchanged.
    var presence_amt = Float32(0.14) if kok else Float32(0.28)

    var clip = WavClip()
    clip.valid = True
    clip.channels = 2
    clip.sample_rate = SPEECH_OUT_RATE
    clip.samples.reserve(total_frames * 2)

    # Dual short-lag titanium vocal-box comb resonators (`0.77 ms` & `2.38 ms`) + Studio EQ
    var comb1_l = List[Float32](length=37, fill=0.0)
    var comb1_r = List[Float32](length=39, fill=0.0)
    var comb2_l = List[Float32](length=113, fill=0.0)
    var comb2_r = List[Float32](length=119, fill=0.0)
    var hp_clean = CytomicSVF(72.0, 0.78, SPEECH_OUT_SR_F)
    var presence_l = CytomicSVF(2550.0, 1.35, SPEECH_OUT_SR_F)
    var presence_r = CytomicSVF(2550.0, 1.35, SPEECH_OUT_SR_F)
    var warm_lp_l = CytomicSVF(6200.0, 0.72, SPEECH_OUT_SR_F)
    var warm_lp_r = CytomicSVF(6200.0, 0.72, SPEECH_OUT_SR_F)
    var chamber_rev = StereoReverbFDN(0.38, 0.56)

    for f in range(total_frames):
        var mix_l = Float32(0.0)
        var mix_r = Float32(0.0)
        if f >= lead_frames and f < lead_frames + voice_frames:
            var vf = f - lead_frames
            _ = hp_clean.process(dry48[vf])
            var c_dry = hp_clean.hp
            var vl = v_l[vf - haas_l] if vf >= haas_l else Float32(0.0)
            var vr = v_r[vf - haas_r] if vf >= haas_r else Float32(0.0)
            var vsub = v_sub[vf]
            mix_l = c_dry * Float32(0.56) + vl * Float32(0.54) - vr * Float32(0.15) + vsub * Float32(0.24)
            mix_r = c_dry * Float32(0.56) + vr * Float32(0.54) - vl * Float32(0.15) + vsub * Float32(0.24)

        # Subtle dark-titanium telemetry lock micro-tail (`880 -> 587.33 Hz`) right as transmission closes
        var pip = Float32(0.0)
        if f >= lead_frames + voice_frames and f < lead_frames + voice_frames + 1440:
            var pt = Float32(f - (lead_frames + voice_frames)) / SPEECH_OUT_SR_F
            var pf = Float32(880.0) if pt < Float32(0.014) else Float32(587.33)
            pip = sin(pt * pf * DSP_TAU) * exp(-pt * Float32(72.0)) * Float32(0.11)

        var c1_idx_l = f % 37
        var c1_idx_r = f % 39
        var c2_idx_l = f % 113
        var c2_idx_r = f % 119
        var res_l = mix_l + comb1_l[c1_idx_l] * Float32(0.23) + comb2_l[c2_idx_l] * Float32(0.15)
        var res_r = mix_r + comb1_r[c1_idx_r] * Float32(0.23) + comb2_r[c2_idx_r] * Float32(0.15)
        comb1_l[c1_idx_l] = res_l
        comb1_r[c1_idx_r] = res_r
        comb2_l[c2_idx_l] = res_l
        comb2_r[c2_idx_r] = res_r

        _ = presence_l.process(res_l)
        _ = presence_r.process(res_r)
        var eq_l = warm_lp_l.process(res_l + presence_l.bp * presence_amt) + pip
        var eq_r = warm_lp_r.process(res_r + presence_r.bp * presence_amt) + pip

        var sat_l = tube_saturate(eq_l, Float32(1.22))
        var sat_r = tube_saturate(eq_r, Float32(1.22))
        var wet = chamber_rev.process_send(sat_l * Float32(0.11), sat_r * Float32(0.11))

        var out_l = max(Float32(-1.0), min(Float32(1.0), soft_clip_tanh((sat_l + wet[0]) * Float32(1.08))))
        var out_r = max(Float32(-1.0), min(Float32(1.0), soft_clip_tanh((sat_r + wet[1]) * Float32(1.08))))
        clip.samples.append(Int16(Int(out_l * Float32(29500.0))))
        clip.samples.append(Int16(Int(out_r * Float32(29500.0))))

    return clip^


# ==============================================================================
# C3: Multi-Character Bridge & Squadron Radio Comms DSP
# ==============================================================================

comptime VOICE_AI_OS: Int = 0
comptime VOICE_BRIDGE_FEMALE: Int = 1  # Lisa Hayes (SDF-1 Bridge Tactical Officer)
comptime VOICE_ACE_BARITONE: Int = 2   # Roy Focker (Skull Leader)
comptime VOICE_ACE_TENOR: Int = 3      # Max Sterling (Blue Ace)
comptime VOICE_ACE_CRIMSON: Int = 4    # Miriya Parina (Quadrono Female Ace)


def synth_radio_comms_clip(
    text: String,
    profile_id: Int,
    lead_in_sec: Float32 = 0.14,
    radio_bandpass: Bool = True,
) -> WavClip:
    """Synthesizes a 48 kHz Stereo character radio voice clip with distinct vocal-tract formants,
    fundamental pitch and voice quality (one Kokoro voice preset or `formant_voice` preset per
    profile), military UHF `320–3350 Hz` bandpass, PTT click, and two-tone tactical squelch tail."""
    if profile_id == VOICE_AI_OS:
        return synth_ai_copilot_clip(text, lead_in_sec)

    if active_speech_backend() == SPEECH_BACKEND_KOKORO:
        var preset = kokoro_voice_preset(profile_id)
        var key = _clip_cache_key("radio", text, preset, preset.speed, profile_id, lead_in_sec, radio_bandpass)
        var hit = _cache_load(key)
        if hit.valid:
            _cache_count(True)
            return hit^
        var dry = _kokoro_dry(text, profile_id, 1.0)
        if len(dry.mono) >= 64:
            _cache_count(False)
            var clip = _radio_chain(dry, profile_id, lead_in_sec, radio_bandpass)
            _cache_store(key, clip)
            return clip^

    # Each profile's register, vocal-tract scale and speaking rate live in its formant preset
    # (`flint.audio.formant_tts.voices`), so the dry voice is not pitch-shifted afterwards.
    var voice_id = profile_id if (profile_id >= VOICE_BRIDGE_FEMALE and profile_id <= VOICE_ACE_CRIMSON) else FV_DEFAULT
    var mono = _formant_speech_mono(text, voice_id)
    return _radio_chain(_Dry(mono^, FORMANT_TTS_SAMPLE_RATE, SPEECH_BACKEND_KLATT, 1.0), profile_id, lead_in_sec, radio_bandpass)


def _radio_chain(dry: _Dry, profile_id: Int, lead_in_sec: Float32, radio_bandpass: Bool) -> WavClip:
    var kok = dry.backend == SPEECH_BACKEND_KOKORO
    var pitch_shift = dry.pitch
    var pan_bias = Float32(0.0)
    var roger_hi = Float32(1174.66)
    var roger_lo = Float32(880.0)

    if profile_id == VOICE_BRIDGE_FEMALE:
        pan_bias = -0.10
        roger_hi = 1318.51
        roger_lo = 987.77
    elif profile_id == VOICE_ACE_BARITONE:
        pan_bias = -0.16
        roger_hi = 1046.50
        roger_lo = 783.99
    elif profile_id == VOICE_ACE_TENOR:
        pan_bias = 0.16
        roger_hi = 1174.66
        roger_lo = 987.77
    elif profile_id == VOICE_ACE_CRIMSON:
        pan_bias = 0.20
        roger_hi = 1396.91
        roger_lo = 698.46

    var dry48 = _stage_dry48(dry, 0.84, 320.0, 384.0)
    var voice_frames = len(dry48)
    var lead_frames = max(0, Int(lead_in_sec * SPEECH_OUT_SR_F))
    var tail_frames = Int(Float32(0.11) * SPEECH_OUT_SR_F)
    var total_frames = lead_frames + voice_frames + tail_frames

    var voiced48 = _pitch_shift_ola(dry48, pitch_shift, 1536)
    var alien_chorus = _pitch_shift_ola(dry48, pitch_shift * Float32(0.985), 1440) if profile_id == VOICE_ACE_CRIMSON else List[Float32]()

    # Kokoro gain staging: the mid "bite" peak was there to lift Klatt's dark 2-4 kHz band and is
    # halved for Kokoro; the radio band, saturation, noise bed and squelch are unchanged.
    var bite_amt = Float32(0.55) if radio_bandpass else Float32(0.22)
    if kok:
        bite_amt = Float32(0.28) if radio_bandpass else Float32(0.12)

    var clip = WavClip()
    clip.valid = True
    clip.channels = 2
    clip.sample_rate = SPEECH_OUT_RATE
    clip.samples.reserve(total_frames * 2)

    var hp_uhf = CytomicSVF(Float32(320.0) if radio_bandpass else Float32(85.0), 0.85, SPEECH_OUT_SR_F)
    var mid_bite = CytomicSVF(2150.0, 1.55, SPEECH_OUT_SR_F)
    var lp_uhf = CytomicSVF(Float32(3350.0) if radio_bandpass else Float32(6800.0), 0.88, SPEECH_OUT_SR_F)
    var cabin_rev = StereoReverbFDN(0.26, 0.42)
    var pink = PinkNoise(313 + profile_id * 97)
    var gain_l = Float32(1.0) - max(Float32(0.0), pan_bias) * Float32(0.35)
    var gain_r = Float32(1.0) + min(Float32(0.0), pan_bias) * Float32(0.35)

    for f in range(total_frames):
        var sig = Float32(0.0)
        # PTT open carrier burst
        if radio_bandpass and f >= max(0, lead_frames - 720) and f < lead_frames:
            var kt = Float32(f - max(0, lead_frames - 720)) / SPEECH_OUT_SR_F
            sig += hash_white_noise(f * 17 + profile_id) * exp(-kt * Float32(90.0)) * Float32(0.16)

        if f >= lead_frames and f < lead_frames + voice_frames:
            var vf = f - lead_frames
            var v = voiced48[vf]
            if profile_id == VOICE_ACE_CRIMSON and vf < len(alien_chorus):
                v = v * Float32(0.76) + alien_chorus[vf] * Float32(0.30)
            _ = hp_uhf.process(v)
            _ = mid_bite.process(hp_uhf.hp)
            var shaped = lp_uhf.process(hp_uhf.hp + mid_bite.bp * bite_amt)
            if radio_bandpass:
                shaped = tube_saturate(shaped + pink.next() * Float32(0.012), Float32(1.48))
            sig += shaped

        # Two-tone tactical UHF squelch tail + carrier close click
        if f >= lead_frames + voice_frames and f < lead_frames + voice_frames + 2400:
            var pt = Float32(f - (lead_frames + voice_frames)) / SPEECH_OUT_SR_F
            var pf = roger_hi if pt < Float32(0.022) else roger_lo
            var beep = sin(pt * pf * DSP_TAU) * exp(-pt * Float32(48.0)) * Float32(0.12)
            var squelch = (hash_white_noise(f * 29 + 3) * exp(-max(Float32(0.0), pt - Float32(0.028)) * Float32(110.0)) * Float32(0.09)) if (radio_bandpass and pt >= Float32(0.028)) else Float32(0.0)
            sig += beep + squelch

        var wet = cabin_rev.process_send(sig * gain_l * Float32(0.07), sig * gain_r * Float32(0.07))
        var out_l = max(Float32(-1.0), min(Float32(1.0), soft_clip_tanh(sig * gain_l + wet[0])))
        var out_r = max(Float32(-1.0), min(Float32(1.0), soft_clip_tanh(sig * gain_r + wet[1])))
        clip.samples.append(Int16(Int(out_l * Float32(29000.0))))
        clip.samples.append(Int16(Int(out_r * Float32(29000.0))))

    return clip^


# ==============================================================================
# Ahead-of-time generation
# ==============================================================================

def pregenerate_speech_lines(
    lines: List[String],
    profile_id: Int,
    lead_in_sec: Float32 = 0.14,
    radio_bandpass: Bool = True,
) -> Int:
    """Render `lines` for `profile_id` into the on-disk clip cache (loading screens, level start),
    so the later `synth_radio_comms_clip(line, profile_id, lead_in_sec, radio_bandpass)` calls are
    cache hits. Returns how many lines were newly synthesised (0 when all were cached, or with the
    Klatt backend, which needs no cache)."""
    if active_speech_backend() != SPEECH_BACKEND_KOKORO:
        return 0
    var before = kokoro_clips_rendered()
    for l in lines:
        _ = synth_radio_comms_clip(l, profile_id, lead_in_sec, radio_bandpass)
    return kokoro_clips_rendered() - before


def pregenerate_copilot_lines(lines: List[String], lead_in_sec: Float32 = 0.24, rate_wpm: Int = 148) -> Int:
    """`pregenerate_speech_lines` for `synth_ai_copilot_clip(line, lead_in_sec, rate_wpm=rate_wpm)`."""
    if active_speech_backend() != SPEECH_BACKEND_KOKORO:
        return 0
    var before = kokoro_clips_rendered()
    for l in lines:
        _ = synth_ai_copilot_clip(l, lead_in_sec, rate_wpm=rate_wpm)
    return kokoro_clips_rendered() - before


# ==============================================================================
# Accessibility Interruptible SpeechQueue (AT-SPI2 D-Bus + FormantTTS Fallback)
# ==============================================================================

comptime SPEECH_PRIO_LOW: Int = 0
comptime SPEECH_PRIO_NORMAL: Int = 1
comptime SPEECH_PRIO_HIGH: Int = 2
comptime SPEECH_PRIO_CRITICAL: Int = 3

comptime SPEECH_ROUTE_NONE: Int = 0
comptime SPEECH_ROUTE_ATSPI2: Int = 1
comptime SPEECH_ROUTE_FORMANT: Int = 2
comptime SPEECH_ROUTE_UIA: Int = 3
comptime SPEECH_ROUTE_NSACCESSIBILITY: Int = 4

# Accessible Widget Roles (A11yTree / AT-SPI2 / UIA / NSAccessibility)
comptime A11Y_ROLE_UNKNOWN: Int = 0
comptime A11Y_ROLE_WINDOW: Int = 1
comptime A11Y_ROLE_PANEL: Int = 2
comptime A11Y_ROLE_BUTTON: Int = 3
comptime A11Y_ROLE_CHECKBOX: Int = 4
comptime A11Y_ROLE_SLIDER: Int = 5
comptime A11Y_ROLE_TEXT_INPUT: Int = 6
comptime A11Y_ROLE_LABEL: Int = 7
comptime A11Y_ROLE_MENU_ITEM: Int = 8
comptime A11Y_ROLE_TREE_ITEM: Int = 9
comptime A11Y_ROLE_DIALOG: Int = 10
comptime A11Y_ROLE_TAB: Int = 11
comptime A11Y_ROLE_TOGGLE: Int = 12

comptime ATSPI2_MAX_POLL_MS: Int32 = 5


def a11y_role_name(role: Int) -> String:
    """Returns canonical accessible role name for screen readers."""
    if role == A11Y_ROLE_WINDOW:
        return "window"
    if role == A11Y_ROLE_PANEL:
        return "panel"
    if role == A11Y_ROLE_BUTTON:
        return "button"
    if role == A11Y_ROLE_CHECKBOX:
        return "checkbox"
    if role == A11Y_ROLE_SLIDER:
        return "slider"
    if role == A11Y_ROLE_TEXT_INPUT:
        return "text field"
    if role == A11Y_ROLE_LABEL:
        return "label"
    if role == A11Y_ROLE_MENU_ITEM:
        return "menu item"
    if role == A11Y_ROLE_TREE_ITEM:
        return "tree item"
    if role == A11Y_ROLE_DIALOG:
        return "dialog"
    if role == A11Y_ROLE_TAB:
        return "tab"
    if role == A11Y_ROLE_TOGGLE:
        return "toggle switch"
    return "widget"


@fieldwise_init
struct A11yNode(Copyable, Movable):
    """Persistent accessible UI widget node exposed to OS screen readers & automation trees."""
    var id: UInt64
    var parent_id: UInt64
    var role: Int
    var name: String
    var value: String
    var x: Float32
    var y: Float32
    var w: Float32
    var h: Float32
    var focused: Bool
    var checked: Bool
    var disabled: Bool
    var expanded: Bool

    def __init__(
        out self,
        id: UInt64 = 0,
        role: Int = A11Y_ROLE_UNKNOWN,
        name: String = "",
        parent_id: UInt64 = 0,
    ):
        self.id = id
        self.parent_id = parent_id
        self.role = role
        self.name = name
        self.value = ""
        self.x = 0.0
        self.y = 0.0
        self.w = 0.0
        self.h = 0.0
        self.focused = False
        self.checked = False
        self.disabled = False
        self.expanded = False

    def contains(self, px: Float32, py: Float32) -> Bool:
        return px >= self.x and py >= self.y and px <= self.x + self.w and py <= self.y + self.h

    def announcement_text(self) -> String:
        """Builds a screen-reader-friendly description combining name, role, value, and state."""
        var out = self.name if self.name.byte_length() > 0 else String("Unnamed")
        var r = a11y_role_name(self.role)
        if r.byte_length() > 0:
            out += ", " + r
        if self.value.byte_length() > 0:
            out += ", " + self.value
        if self.role == A11Y_ROLE_CHECKBOX:
            out += ", checked" if self.checked else ", unchecked"
        elif self.role == A11Y_ROLE_TOGGLE:
            out += ", on" if self.checked else ", off"
        if self.disabled:
            out += ", disabled"
        return out^


struct A11yTree(Copyable, Movable):
    """Persistent accessible widget node table supporting O(1) incremental upsert/lookup,
    focus tracking, hierarchy queries, hit-testing, and OS bridge notifications."""
    var nodes: List[A11yNode]
    var _id_index: Dict[UInt64, Int]
    var focused_id: UInt64
    var version: UInt64

    def __init__(out self):
        self.nodes = List[A11yNode]()
        self._id_index = Dict[UInt64, Int]()
        self.focused_id = 0
        self.version = 0

    def clear(mut self):
        self.nodes.clear()
        self._id_index.clear()
        self.focused_id = 0
        self.version += 1

    def node_count(self) -> Int:
        return len(self.nodes)

    def _find_index(self, id: UInt64) -> Int:
        var hit = self._id_index.get(id)
        if hit:
            var idx = hit.value()
            if idx >= 0 and idx < len(self.nodes) and self.nodes[idx].id == id:
                return idx
        return -1

    def upsert_node(mut self, node: A11yNode):
        """Inserts or updates an accessible widget node by `node.id` in O(1) average time."""
        var idx = self._find_index(node.id)
        if idx >= 0:
            var prev_focus = self.nodes[idx].focused
            self.nodes[idx] = node.copy()
            if node.focused:
                _ = self.set_focus(node.id)
            elif prev_focus and self.focused_id == node.id:
                self.nodes[idx].focused = True
        else:
            var new_idx = len(self.nodes)
            self.nodes.append(node.copy())
            self._id_index[node.id] = new_idx
            if node.focused:
                _ = self.set_focus(node.id)
        self.version += 1

    def upsert(
        mut self,
        id: UInt64,
        role: Int,
        name: String,
        x: Float32 = 0.0,
        y: Float32 = 0.0,
        w: Float32 = 0.0,
        h: Float32 = 0.0,
        value: String = "",
        parent_id: UInt64 = 0,
        focused: Bool = False,
        checked: Bool = False,
        disabled: Bool = False,
    ):
        self.upsert_node(
            A11yNode(
                id,
                parent_id,
                role,
                name,
                value,
                x,
                y,
                w,
                h,
                focused,
                checked,
                disabled,
                False,
            )
        )

    def remove_node(mut self, id: UInt64) -> Bool:
        var idx = self._find_index(id)
        if idx < 0:
            return False
        _ = self.nodes.pop(idx)
        _ = self._id_index.pop(id, -1)
        for i in range(idx, len(self.nodes)):
            self._id_index[self.nodes[i].id] = i
        if self.focused_id == id:
            self.focused_id = 0
        self.version += 1
        return True

    def set_focus(mut self, id: UInt64) -> Bool:
        if self.focused_id != 0 and self.focused_id != id:
            var prev_idx = self._find_index(self.focused_id)
            if prev_idx >= 0:
                self.nodes[prev_idx].focused = False
        var target_idx = self._find_index(id) if id != 0 else -1
        if target_idx >= 0:
            self.nodes[target_idx].focused = True
            self.focused_id = id
            self.version += 1
            return True
        self.focused_id = UInt64(0)
        self.version += 1
        return False

    def get_node(self, id: UInt64) -> Optional[A11yNode]:
        var idx = self._find_index(id)
        if idx >= 0:
            return self.nodes[idx].copy()
        return None

    def focused_node(self) -> Optional[A11yNode]:
        if self.focused_id == 0:
            return None
        return self.get_node(self.focused_id)

    def children_of(self, parent_id: UInt64) -> List[A11yNode]:
        var out = List[A11yNode]()
        for i in range(len(self.nodes)):
            if self.nodes[i].parent_id == parent_id:
                out.append(self.nodes[i].copy())
        return out^

    def hit_test(self, px: Float32, py: Float32) -> UInt64:
        """Returns the deepest (last-registered) accessible node containing `(px, py)`."""
        var i = len(self.nodes) - 1
        while i >= 0:
            if self.nodes[i].contains(px, py) and self.nodes[i].w > Float32(0.0) and self.nodes[i].h > Float32(0.0):
                return self.nodes[i].id
            i -= 1
        return 0

    def sync_from(mut self, src: A11yTree):
        """Replaces this tree's nodes and focus state from a rebuilt UI frame `A11yTree`."""
        self.nodes = src.nodes.copy()
        self._id_index = src._id_index.copy()
        if len(self._id_index) != len(self.nodes):
            self._id_index.clear()
            for i in range(len(self.nodes)):
                self._id_index[self.nodes[i].id] = i
        self.focused_id = src.focused_id
        self.version += 1


trait FocusableUi:
    """Downward focus & accessibility-tree inspection interface implemented by `UiContext`
    so `flint.platform.speech` never imports `flint.ui`."""

    def get_focused_id(self) -> UInt64:
        ...

    def get_focused_label(self) -> String:
        ...

    def get_a11y_tree(self) -> A11yTree:
        ...


def win32_uia_raise_announcement(text: String, interrupt: Bool = False) -> Bool:
    """Windows UIAutomation announcement hook.

    NEVER returns `True` without actually delivering the utterance to an attached
    `IRawElementProviderSimple` + `UiaRaiseNotificationEvent` provider. Until a live UIA
    provider is bound, always returns `False` so `FormantTTS` / SAPI fallback speaks cleanly
    instead of silently swallowing accessibility speech.
    """
    _ = text
    _ = interrupt
    return False


def win32_uia_notify_focus_node(node: A11yNode) -> Bool:
    """Notifies Windows UIAutomation of focus moving to `node`."""
    return win32_uia_raise_announcement(node.announcement_text(), True)


def macos_nsaccessibility_post_announcement(text: String, interrupt: Bool = False) -> Bool:
    """macOS NSAccessibility bridge hook posting `NSAccessibilityAnnouncementRequestedNotification`
    to `NSApplication.sharedApplication` via `AppKit.framework`."""
    if text.byte_length() == 0:
        return False
    comptime if CompilationTarget.is_macos():
        var objc = dl_open("/usr/lib/libobjc.A.dylib")
        var appkit = dl_open("/System/Library/Frameworks/AppKit.framework/AppKit")
        if objc == 0 or appkit == 0:
            if appkit != 0:
                _ = dl_close(appkit)
            if objc != 0:
                _ = dl_close(objc)
            return False
        var fn_cls = dl_sym(objc, "objc_getClass")
        var fn_sel = dl_sym(objc, "sel_registerName")
        var fn_msg = dl_sym(objc, "objc_msgSend")
        var fn_post = dl_sym(appkit, "NSAccessibilityPostNotificationWithUserInfo")
        var ok = False
        if fn_cls != 0 and fn_sel != 0 and fn_msg != 0 and fn_post != 0:
            comptime GetClsFn = def(Int) thin abi("C") -> UInt64
            comptime SelFn = def(Int) thin abi("C") -> UInt64
            comptime Msg0Fn = def(UInt64, UInt64) thin abi("C") -> UInt64
            comptime Msg1Fn = def(UInt64, UInt64, UInt64) thin abi("C") -> UInt64
            comptime Msg2Fn = def(UInt64, UInt64, UInt64, UInt64) thin abi("C") -> UInt64
            comptime PostFn = def(UInt64, UInt64, UInt64) thin abi("C") -> None

            var s_app = String("NSApplication")
            var s_str = String("NSString")
            var s_dict = String("NSDictionary")
            var s_shared = String("sharedApplication")
            var s_utf8 = String("stringWithUTF8String:")
            var s_dict_m = String("dictionaryWithObject:forKey:")
            var cls_app = Pointer(to=fn_cls).unsafe_bitcast[GetClsFn]()[unsafe_offset=0](Int(s_app.as_c_string_span().ptr()))
            var cls_str = Pointer(to=fn_cls).unsafe_bitcast[GetClsFn]()[unsafe_offset=0](Int(s_str.as_c_string_span().ptr()))
            var cls_dict = Pointer(to=fn_cls).unsafe_bitcast[GetClsFn]()[unsafe_offset=0](Int(s_dict.as_c_string_span().ptr()))
            var sel_shared = Pointer(to=fn_sel).unsafe_bitcast[SelFn]()[unsafe_offset=0](Int(s_shared.as_c_string_span().ptr()))
            var sel_utf8 = Pointer(to=fn_sel).unsafe_bitcast[SelFn]()[unsafe_offset=0](Int(s_utf8.as_c_string_span().ptr()))
            var sel_dict = Pointer(to=fn_sel).unsafe_bitcast[SelFn]()[unsafe_offset=0](Int(s_dict_m.as_c_string_span().ptr()))
            _ = s_shared.byte_length()
            _ = s_utf8.byte_length()
            _ = s_dict_m.byte_length()
            var app = Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](cls_app, sel_shared)
            if app != 0 and cls_str != 0 and cls_dict != 0:
                var owned_txt = text
                var key_ann = String("AXAnnouncementKey")
                var notif_name = String("AXAnnouncementRequested")
                var ns_txt = Pointer(to=fn_msg).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](
                    cls_str, sel_utf8, UInt64(Int(owned_txt.as_c_string_span().ptr()))
                )
                var ns_key = Pointer(to=fn_msg).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](
                    cls_str, sel_utf8, UInt64(Int(key_ann.as_c_string_span().ptr()))
                )
                var ns_notif = Pointer(to=fn_msg).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](
                    cls_str, sel_utf8, UInt64(Int(notif_name.as_c_string_span().ptr()))
                )
                var uinfo = Pointer(to=fn_msg).unsafe_bitcast[Msg2Fn]()[unsafe_offset=0](
                    cls_dict, sel_dict, ns_txt, ns_key
                )
                Pointer(to=fn_post).unsafe_bitcast[PostFn]()[unsafe_offset=0](app, ns_notif, uinfo)
                _ = owned_txt.byte_length()
                _ = key_ann.byte_length()
                _ = notif_name.byte_length()
                ok = True
            _ = s_app.byte_length()
            _ = s_str.byte_length()
            _ = s_dict.byte_length()
        _ = dl_close(appkit)
        _ = dl_close(objc)
        _ = interrupt
        return ok
    else:
        _ = interrupt
        return False


def macos_nsaccessibility_notify_focus_node(node: A11yNode) -> Bool:
    """Notifies macOS NSAccessibility of focus moving to `node`."""
    return macos_nsaccessibility_post_announcement(node.announcement_text(), True)


@fieldwise_init
struct SpeechUtterance(Copyable, Movable):
    """Single queued accessibility / UI narration utterance."""
    var id: Int
    var text: String
    var priority: Int
    var interrupt: Bool
    var voice_id: Int
    var rate_wpm: Int


def _extract_dbus_unix_path(addr: String) -> String:
    """Extracts a filesystem socket path from `unix:path=/run/user/.../bus` (or empty if abstract/missing)."""
    var key = String("unix:path=")
    var pos = addr.find(key)
    if pos < 0:
        return String()
    var start = pos + key.byte_length()
    var end = addr.byte_length()
    var b = addr.as_bytes()
    for i in range(start, end):
        if b[i] == 44 or b[i] == 59:  # ',' or ';'
            end = i
            break
    return String(addr[byte=start:end])


def _probe_unix_socket_connectable(sock_path: String) -> Bool:
    """Non-blocking AF_UNIX socket connect probe for AT-SPI2 / D-Bus availability."""
    if sock_path.byte_length() == 0 or sock_path.byte_length() >= 107:
        return False
    comptime if not CompilationTarget.is_linux():
        return False
    else:
        comptime _AF_UNIX: Int32 = 1
        comptime _SOCK_STREAM_NONBLOCK: Int32 = 1 | 2048 | 524288
        var fd = Int(external_call["socket", Int32](_AF_UNIX, _SOCK_STREAM_NONBLOCK, Int32(0)))
        if fd < 0:
            return False
        var sun = List[UInt8](length=110, fill=0)
        sun[0] = UInt8(1)  # AF_UNIX
        sun[1] = UInt8(0)
        var pb = sock_path.as_bytes()
        for i in range(len(pb)):
            sun[2 + i] = pb[i]
        var rc = external_call["connect", Int32](Int32(fd), sun.unsafe_ptr(), UInt32(2 + len(pb) + 1))
        close_fd(fd)
        return rc == Int32(0)


def probe_atspi2_bus_path() -> String:
    """Returns a connectable AT-SPI2 / D-Bus Unix socket path if present, else empty string.
    Gracefully returns empty (triggering `FormantTTS` fallback) when both `AT_SPI_BUS_ADDRESS`
    and `DBUS_SESSION_BUS_ADDRESS` are absent."""
    var atspi = _extract_dbus_unix_path(env_now("AT_SPI_BUS_ADDRESS"))
    if atspi.byte_length() > 0 and _probe_unix_socket_connectable(atspi):
        return atspi^
    var dbus_session = env_now("DBUS_SESSION_BUS_ADDRESS")
    if dbus_session.byte_length() == 0:
        return String()
    var xdg = env_now("XDG_RUNTIME_DIR")
    if xdg.byte_length() > 0:
        var candidate = xdg + "/at-spi/bus_0"
        if _probe_unix_socket_connectable(candidate):
            return candidate^
    return String()


def _dbus_pad_to(mut out: List[UInt8], align: Int):
    while (len(out) % align) != 0:
        out.append(UInt8(0))


def _dbus_append_u32(mut out: List[UInt8], v: UInt32):
    _dbus_pad_to(out, 4)
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


def _dbus_append_string(mut out: List[UInt8], s: String):
    var b = s.as_bytes()
    _dbus_append_u32(out, UInt32(len(b)))
    for i in range(len(b)):
        out.append(b[i])
    out.append(UInt8(0))


def _dbus_append_header_field_str(mut fields: List[UInt8], field_code: UInt8, sig_char: UInt8, val: String):
    _dbus_pad_to(fields, 8)
    fields.append(field_code)
    fields.append(UInt8(1))
    fields.append(sig_char)
    fields.append(UInt8(0))
    if sig_char == UInt8(103):  # 'g' signature (1-byte length + NUL)
        var b = val.as_bytes()
        fields.append(UInt8(len(b) & 0xFF))
        for i in range(len(b)):
            fields.append(b[i])
        fields.append(UInt8(0))
    else:
        _dbus_append_string(fields, val)


def _build_dbus_hello_frame(serial: UInt32 = 1) -> List[UInt8]:
    """Builds a wire-valid D-Bus 1.0 little-endian `METHOD_CALL` message for
    `org.freedesktop.DBus.Hello()` (`/org/freedesktop/DBus`), required by the D-Bus
    specification as the first message after `BEGIN\\r\\n` before emitting signals."""
    var fields = List[UInt8]()
    _dbus_append_header_field_str(fields, UInt8(1), UInt8(111), "/org/freedesktop/DBus")  # PATH 'o'
    _dbus_append_header_field_str(fields, UInt8(2), UInt8(115), "org.freedesktop.DBus")   # INTERFACE 's'
    _dbus_append_header_field_str(fields, UInt8(3), UInt8(115), "Hello")                  # MEMBER 's'
    _dbus_append_header_field_str(fields, UInt8(6), UInt8(115), "org.freedesktop.DBus")   # DESTINATION 's'

    var out = List[UInt8](capacity=16 + len(fields) + 8)
    out.append(UInt8(108))  # 'l' little-endian
    out.append(UInt8(1))    # METHOD_CALL
    out.append(UInt8(0))    # flags = 0 (expect METHOD_RETURN reply)
    out.append(UInt8(1))    # protocol major version 1
    _dbus_append_u32(out, UInt32(0))  # empty body
    _dbus_append_u32(out, serial if serial != UInt32(0) else UInt32(1))
    _dbus_append_u32(out, UInt32(len(fields)))
    for i in range(len(fields)):
        out.append(fields[i])
    _dbus_pad_to(out, 8)
    return out^


def _consume_dbus_hello_reply(fd: Int, timeout_ms: Int32 = 40) -> Bool:
    """Polls and consumes the D-Bus `METHOD_RETURN` reply to `org.freedesktop.DBus.Hello`."""
    comptime if not CompilationTarget.is_linux():
        return False
    else:
        var pfd = List[UInt8](length=8, fill=0)
        pfd[0] = UInt8(fd & 0xFF)
        pfd[1] = UInt8((fd >> 8) & 0xFF)
        pfd[2] = UInt8((fd >> 16) & 0xFF)
        pfd[3] = UInt8((fd >> 24) & 0xFF)
        pfd[4] = UInt8(1)  # POLLIN
        var prc = external_call["poll", Int32](pfd.unsafe_ptr(), UInt64(1), timeout_ms)
        if prc <= Int32(0):
            return False
        var hdr = List[UInt8](length=16, fill=0)
        var got = 0
        while got < 16:
            var n = Int(
                external_call["read", Int64](
                    Int32(fd), hdr.unsafe_ptr().unsafe_offset(got), Int64(16 - got)
                )
            )
            if n <= 0:
                return False
            got += n
        # Valid D-Bus header: endian ('l' or 'B') + METHOD_RETURN (2)
        if (hdr[0] != UInt8(108) and hdr[0] != UInt8(66)) or hdr[1] != UInt8(2):
            return False
        var le = hdr[0] == UInt8(108)
        var body_len: Int
        var fields_len: Int
        if le:
            body_len = Int(hdr[4]) | (Int(hdr[5]) << 8) | (Int(hdr[6]) << 16) | (Int(hdr[7]) << 24)
            fields_len = Int(hdr[12]) | (Int(hdr[13]) << 8) | (Int(hdr[14]) << 16) | (Int(hdr[15]) << 24)
        else:
            body_len = (Int(hdr[4]) << 24) | (Int(hdr[5]) << 16) | (Int(hdr[6]) << 8) | Int(hdr[7])
            fields_len = (Int(hdr[12]) << 24) | (Int(hdr[13]) << 16) | (Int(hdr[14]) << 8) | Int(hdr[15])
        if body_len < 0 or fields_len < 0 or body_len > 65536 or fields_len > 65536:
            return False
        var pad = (8 - ((16 + fields_len) % 8)) % 8
        var rem = fields_len + pad + body_len
        var scratch = List[UInt8](length=256, fill=0)
        while rem > 0:
            var chunk = min(rem, 256)
            var nr = Int(external_call["read", Int64](Int32(fd), scratch.unsafe_ptr(), Int64(chunk)))
            if nr <= 0:
                return False
            rem -= nr
        return True


def _build_atspi2_announcement_frame(text: String, interrupt: Bool, serial: UInt32 = 1) -> List[UInt8]:
    """Builds a wire-valid D-Bus 1.0 little-endian `SIGNAL` message for AT-SPI2
    `org.a11y.atspi.Event.Object::Announcement` (`/org/a11y/atspi/accessible/root`, signature `"si"`)."""
    # Body: (s: text, i: politeness — 2=assertive/interrupt, 1=polite)
    var body = List[UInt8]()
    _dbus_append_string(body, text)
    _dbus_append_u32(body, UInt32(2 if interrupt else 1))

    # Header fields array `a(yv)`
    var fields = List[UInt8]()
    _dbus_append_header_field_str(fields, UInt8(1), UInt8(111), "/org/a11y/atspi/accessible/root")  # PATH 'o'
    _dbus_append_header_field_str(fields, UInt8(2), UInt8(115), "org.a11y.atspi.Event.Object")      # INTERFACE 's'
    _dbus_append_header_field_str(fields, UInt8(3), UInt8(115), "Announcement")                     # MEMBER 's'
    _dbus_append_header_field_str(fields, UInt8(8), UInt8(103), "si")                               # SIGNATURE 'g'

    var out = List[UInt8](capacity=16 + len(fields) + 8 + len(body))
    out.append(UInt8(108))  # 'l' little-endian
    out.append(UInt8(4))    # SIGNAL
    out.append(UInt8(1))    # NO_REPLY_EXPECTED
    out.append(UInt8(1))    # protocol major version 1
    _dbus_append_u32(out, UInt32(len(body)))
    _dbus_append_u32(out, serial if serial != UInt32(0) else UInt32(1))
    _dbus_append_u32(out, UInt32(len(fields)))
    for i in range(len(fields)):
        out.append(fields[i])
    _dbus_pad_to(out, 8)
    for i in range(len(body)):
        out.append(body[i])
    return out^


def _dbus_hex_uid(uid: Int) -> String:
    """Encodes decimal ASCII UID string as lowercase hex bytes for D-Bus SASL `AUTH EXTERNAL`."""
    var dec = String(uid)
    var hex_chars = StaticString("0123456789abcdef").as_bytes()
    var out = List[UInt8](capacity=dec.byte_length() * 2)
    for c in dec.as_bytes():
        out.append(hex_chars[Int((c >> 4) & 0xF)])
        out.append(hex_chars[Int(c & 0xF)])
    return String(unsafe_from_utf8=out)


def _send_all_fd(fd: Int, data: List[UInt8]) -> Int:
    """Sends all bytes in `data` over an AF_UNIX stream socket with `MSG_NOSIGNAL` (no `SIGPIPE`).

    Returns:
      - `1`: all bytes sent cleanly
      - `0`: transient `EAGAIN`/`EWOULDBLOCK` before any byte was written (caller keeps `fd` alive)
      - `-1`: fatal socket error or stalled partial frame (caller should close `fd`)
    """
    comptime if not CompilationTarget.is_linux():
        return -1
    else:
        comptime _MSG_NOSIGNAL: Int32 = 0x4000
        comptime _EAGAIN_LINUX: Int32 = 11
        var sent = 0
        var total = len(data)
        var polled_once = False
        while sent < total:
            var n = Int(
                external_call["send", Int64](
                    Int32(fd),
                    data.unsafe_ptr().unsafe_offset(sent),
                    Int64(total - sent),
                    _MSG_NOSIGNAL,
                )
            )
            if n > 0:
                sent += n
                polled_once = False
                continue
            if n == 0:
                return -1
            var err = last_errno()
            if err == EINTR:
                continue
            if err == _EAGAIN_LINUX:
                if not polled_once:
                    polled_once = True
                    var pfd = List[UInt8](length=8, fill=0)
                    pfd[0] = UInt8(fd & 0xFF)
                    pfd[1] = UInt8((fd >> 8) & 0xFF)
                    pfd[2] = UInt8((fd >> 16) & 0xFF)
                    pfd[3] = UInt8((fd >> 24) & 0xFF)
                    pfd[4] = UInt8(4)  # POLLOUT
                    var prc = external_call["poll", Int32](pfd.unsafe_ptr(), UInt64(1), ATSPI2_MAX_POLL_MS)
                    if prc > Int32(0):
                        continue
                return 0 if sent == 0 else -1
            return -1
        return 1


def _write_all_fd(fd: Int, data: List[UInt8]) -> Bool:
    return _send_all_fd(fd, data) == 1


def _atspi2_connect_nonblocking(bus_path: String) -> Int:
    """Opens a non-blocking reusable AT-SPI2 / D-Bus AF_UNIX socket and performs SASL EXTERNAL
    + `Hello` handshake with a bounded `ATSPI2_MAX_POLL_MS` (5 ms) cap so the main loop never stalls."""
    if bus_path.byte_length() == 0 or bus_path.byte_length() >= 107:
        return -1
    comptime if not CompilationTarget.is_linux():
        return -1
    else:
        comptime _AF_UNIX: Int32 = 1
        comptime _SOCK_STREAM_NONBLOCK_CLOEXEC: Int32 = 1 | 2048 | 524288
        var fd = Int(external_call["socket", Int32](_AF_UNIX, _SOCK_STREAM_NONBLOCK_CLOEXEC, Int32(0)))
        if fd < 0:
            return -1
        var sun = List[UInt8](length=110, fill=0)
        sun[0] = UInt8(1)  # AF_UNIX
        sun[1] = UInt8(0)
        var pb = bus_path.as_bytes()
        for i in range(len(pb)):
            sun[2 + i] = pb[i]
        var rc = external_call["connect", Int32](Int32(fd), sun.unsafe_ptr(), UInt32(2 + len(pb) + 1))
        if rc != Int32(0):
            # Poll briefly for non-blocking connect completion (POLLOUT = 4)
            var pfd_c = List[UInt8](length=8, fill=0)
            pfd_c[0] = UInt8(fd & 0xFF)
            pfd_c[1] = UInt8((fd >> 8) & 0xFF)
            pfd_c[2] = UInt8((fd >> 16) & 0xFF)
            pfd_c[3] = UInt8((fd >> 24) & 0xFF)
            pfd_c[4] = UInt8(4)  # POLLOUT
            if external_call["poll", Int32](pfd_c.unsafe_ptr(), UInt64(1), ATSPI2_MAX_POLL_MS) <= Int32(0):
                close_fd(fd)
                return -1

        var uid = Int(external_call["geteuid", UInt32]())
        var auth_str = String("AUTH EXTERNAL ") + _dbus_hex_uid(uid) + "\r\n"
        var auth_bytes = List[UInt8](capacity=1 + auth_str.byte_length())
        auth_bytes.append(UInt8(0))
        for c in auth_str.as_bytes():
            auth_bytes.append(c)
        if not _write_all_fd(fd, auth_bytes):
            close_fd(fd)
            return -1

        var pfd = List[UInt8](length=8, fill=0)
        pfd[0] = UInt8(fd & 0xFF)
        pfd[1] = UInt8((fd >> 8) & 0xFF)
        pfd[2] = UInt8((fd >> 16) & 0xFF)
        pfd[3] = UInt8((fd >> 24) & 0xFF)
        pfd[4] = UInt8(1)  # POLLIN
        var prc = external_call["poll", Int32](pfd.unsafe_ptr(), UInt64(1), ATSPI2_MAX_POLL_MS)
        if prc <= Int32(0):
            close_fd(fd)
            return -1

        var resp = List[UInt8](length=128, fill=0)
        var nr = Int(external_call["read", Int64](Int32(fd), resp.unsafe_ptr(), Int64(128)))
        if nr < 3 or resp[0] != UInt8(79) or resp[1] != UInt8(75) or resp[2] != UInt8(32):  # "OK "
            close_fd(fd)
            return -1

        var begin_bytes = List[UInt8]()
        for c in String("BEGIN\r\n").as_bytes():
            begin_bytes.append(c)
        if not _write_all_fd(fd, begin_bytes):
            close_fd(fd)
            return -1

        var hello_frame = _build_dbus_hello_frame(UInt32(1))
        if not _write_all_fd(fd, hello_frame) or not _consume_dbus_hello_reply(fd, ATSPI2_MAX_POLL_MS):
            close_fd(fd)
            return -1
        return fd


def _dispatch_atspi2_dbus(bus_path: String, text: String, interrupt: Bool, serial: UInt32 = 1) -> Bool:
    """Connects non-blockingly to AT-SPI2 / D-Bus and writes a marshaled `Announcement` frame."""
    var fd = _atspi2_connect_nonblocking(bus_path)
    if fd < 0:
        return False
    var sig_serial = serial if serial >= UInt32(2) else UInt32(2)
    var frame = _build_atspi2_announcement_frame(text, interrupt, sig_serial)
    var ok = _write_all_fd(fd, frame)
    close_fd(fd)
    return ok


def _dispatch_atspi2_cached(
    mut cached_fd: Int,
    mut cached_bus: String,
    bus_path: String,
    text: String,
    interrupt: Bool,
    serial: UInt32,
) -> Bool:
    """Non-blocking AT-SPI2 dispatch reusing a persistent authenticated D-Bus socket fd."""
    if bus_path.byte_length() == 0:
        return False
    comptime if not CompilationTarget.is_linux():
        return False
    else:
        if cached_fd >= 0 and cached_bus != bus_path:
            close_fd(cached_fd)
            cached_fd = -1
            cached_bus = ""
        if cached_fd < 0:
            cached_fd = _atspi2_connect_nonblocking(bus_path)
            if cached_fd < 0:
                return False
            cached_bus = bus_path
        var sig_serial = serial if serial >= UInt32(2) else UInt32(2)
        var frame = _build_atspi2_announcement_frame(text, interrupt, sig_serial)
        var send_rc = _send_all_fd(cached_fd, frame)
        if send_rc == 1:
            return True
        if send_rc == 0:
            # Transient EAGAIN before any byte was written: keep the authenticated fd alive!
            return False
        # Fatal socket error or broken partial write: close cleanly and fall back without blocking
        close_fd(cached_fd)
        cached_fd = -1
        cached_bus = ""
        return False


struct SpeechQueue(Copyable, Movable):
    """Interruptible priority accessibility speech queue with AT-SPI2 D-Bus dispatch
    (`EXTERNAL` SASL auth + marshaled signal), live `AudioServer` streaming, and offline
    Pure-Mojo `FormantTTS` audio fallback."""
    var queue: List[SpeechUtterance]
    var next_id: Int
    var speaking: Bool
    var active_id: Int
    var active_text: String
    var active_priority: Int
    var interrupted_count: Int
    var dispatched_count: Int
    var last_route_used: Int
    var prefer_atspi2: Bool
    var dbus_serial: UInt32
    var atspi2_fd: Int
    var atspi2_bus_path: String
    var active_audio_handle: SoundHandle
    var audio_clips_streamed: Int

    def __init__(out self, prefer_atspi2: Bool = True):
        self.queue = List[SpeechUtterance]()
        self.next_id = 1
        self.speaking = False
        self.active_id = 0
        self.active_text = ""
        self.active_priority = SPEECH_PRIO_LOW
        self.interrupted_count = 0
        self.dispatched_count = 0
        self.last_route_used = SPEECH_ROUTE_NONE
        self.prefer_atspi2 = prefer_atspi2
        self.dbus_serial = UInt32(1)
        self.atspi2_fd = -1
        self.atspi2_bus_path = ""
        self.active_audio_handle = SoundHandle()
        self.audio_clips_streamed = 0

    def __init__(out self, *, copy: Self):
        self.queue = copy.queue.copy()
        self.next_id = copy.next_id
        self.speaking = copy.speaking
        self.active_id = copy.active_id
        self.active_text = copy.active_text
        self.active_priority = copy.active_priority
        self.interrupted_count = copy.interrupted_count
        self.dispatched_count = copy.dispatched_count
        self.last_route_used = copy.last_route_used
        self.prefer_atspi2 = copy.prefer_atspi2
        self.dbus_serial = copy.dbus_serial
        self.atspi2_fd = -1
        self.atspi2_bus_path = ""
        self.active_audio_handle = copy.active_audio_handle
        self.audio_clips_streamed = copy.audio_clips_streamed

    def __deinit__(deinit self):
        self.close_atspi2()

    def close_atspi2(mut self):
        """Closes any cached non-blocking AT-SPI2 socket descriptor."""
        if self.atspi2_fd >= 0:
            close_fd(self.atspi2_fd)
            self.atspi2_fd = -1
            self.atspi2_bus_path = ""

    def enqueue(
        mut self,
        text: String,
        priority: Int = SPEECH_PRIO_NORMAL,
        interrupt: Bool = False,
        voice_id: Int = FV_DEFAULT,
        rate_wpm: Int = 180,
    ) -> Int:
        """Queues `text`. When `interrupt=True`, cancels the active utterance and evicts
        lower-or-equal priority queued items so urgent speech plays immediately."""
        if text.byte_length() == 0:
            return 0
        var id = self.next_id
        self.next_id += 1
        if interrupt:
            if self.speaking:
                self.speaking = False
                self.active_id = 0
                self.active_text = ""
                self.interrupted_count += 1
            var kept = List[SpeechUtterance]()
            for i in range(len(self.queue)):
                if self.queue[i].priority > priority:
                    kept.append(self.queue[i].copy())
                else:
                    self.interrupted_count += 1
            self.queue = kept^
        self.queue.append(SpeechUtterance(id, text, priority, interrupt, voice_id, rate_wpm))
        return id

    def interrupt_all(mut self) -> Int:
        """Cancels any active utterance and clears the queue. Returns total interrupted utterances."""
        var dropped = len(self.queue) + (1 if self.speaking else 0)
        self.queue.clear()
        self.speaking = False
        self.active_id = 0
        self.active_text = ""
        self.active_priority = SPEECH_PRIO_LOW
        self.interrupted_count += dropped
        return dropped

    def mark_finished(mut self):
        """Marks the currently speaking utterance as complete so the next queued line can start."""
        self.speaking = False
        self.active_id = 0
        self.active_text = ""

    def pending_count(self) -> Int:
        return len(self.queue)

    def is_speaking(self) -> Bool:
        return self.speaking

    def current_utterance_text(self) -> String:
        return self.active_text

    def last_route(self) -> Int:
        return self.last_route_used

    def _pop_highest_priority(mut self) -> Tuple[Bool, SpeechUtterance]:
        if len(self.queue) == 0:
            return (False, SpeechUtterance(0, "", SPEECH_PRIO_LOW, False, FV_DEFAULT, 180))
        var best = 0
        for i in range(1, len(self.queue)):
            if self.queue[i].priority > self.queue[best].priority:
                best = i
        var chosen = self.queue[best].copy()
        _ = self.queue.pop(best)
        return (True, chosen^)

    def poll_next(mut self, allow_atspi2: Bool = True) -> Tuple[Bool, WavClip]:
        """Dispatches the next highest-priority queued utterance (if idle or preempted by higher priority).
        Routes via AT-SPI2 D-Bus when reachable and enabled, otherwise renders a 24 kHz `WavClip`
        via Pure-Mojo `FormantTTS`."""
        if len(self.queue) == 0:
            return (False, WavClip())
        if self.speaking:
            # Allow strictly higher-priority queued items to preempt current speech.
            var max_prio = self.active_priority
            for i in range(len(self.queue)):
                if self.queue[i].priority > max_prio:
                    max_prio = self.queue[i].priority
            if max_prio <= self.active_priority:
                return (False, WavClip())
            self.interrupted_count += 1

        var popped = self._pop_highest_priority()
        if not popped[0]:
            return (False, WavClip())
        var utt = popped[1].copy()
        self.speaking = True
        self.active_id = utt.id
        self.active_text = utt.text
        self.active_priority = utt.priority
        self.dispatched_count += 1

        if allow_atspi2 and self.prefer_atspi2:
            comptime if CompilationTarget.is_linux():
                var bus = (
                    self.atspi2_bus_path
                    if (self.atspi2_fd >= 0 and self.atspi2_bus_path.byte_length() > 0)
                    else probe_atspi2_bus_path()
                )
                if bus.byte_length() > 0:
                    var serial = self.dbus_serial
                    self.dbus_serial += UInt32(1)
                    if _dispatch_atspi2_cached(
                        self.atspi2_fd, self.atspi2_bus_path, bus, utt.text, utt.interrupt, serial
                    ):
                        self.last_route_used = SPEECH_ROUTE_ATSPI2
                        return (True, WavClip())
            elif CompilationTarget.is_macos():
                if macos_nsaccessibility_post_announcement(utt.text, utt.interrupt):
                    self.last_route_used = SPEECH_ROUTE_NSACCESSIBILITY
                    return (True, WavClip())
            elif _SPEECH_IS_WINDOWS:
                if win32_uia_raise_announcement(utt.text, utt.interrupt):
                    self.last_route_used = SPEECH_ROUTE_UIA
                    return (True, WavClip())

        # Offline Pure-Mojo FormantTTS fallback -> 24 kHz mono WavClip.
        var dry = _formant_speech_mono(utt.text, utt.voice_id, utt.rate_wpm)
        var clip = WavClip()
        clip.channels = 1
        clip.sample_rate = FORMANT_TTS_SAMPLE_RATE
        clip.samples.reserve(len(dry))
        for i in range(len(dry)):
            var s = max(Float32(-1.0), min(Float32(1.0), dry[i]))
            clip.samples.append(Int16(Int(s * Float32(30000.0))))
        clip.valid = len(clip.samples) > 0
        self.last_route_used = SPEECH_ROUTE_FORMANT
        return (True, clip^)

    def flush_to_audio_server(
        mut self,
        mut server: AudioServer,
        allow_atspi2: Bool = True,
        volume: Float32 = 0.9,
        bus_id: Int = BUS_VOICE,
    ) -> Int:
        """Polls the next queued utterance and streams its rendered `FormantTTS` `WavClip`
        directly through `AudioServer` (`BUS_VOICE`), stopping any preempted voice handle.
        Returns the registered `AudioServer` asset ID (`>= 0`) when audio was streamed,
        or `-1` if no audio clip was dispatched."""
        var was_speaking = self.speaking
        var prev_handle = self.active_audio_handle
        var res = self.poll_next(allow_atspi2=allow_atspi2)
        if not res[0]:
            if not self.speaking and prev_handle.is_valid():
                _ = server.stop_sound(prev_handle, fade_seconds=Float32(0.015))
                self.active_audio_handle = SoundHandle()
            return -1
        if was_speaking and prev_handle.is_valid():
            _ = server.stop_sound(prev_handle, fade_seconds=Float32(0.01))
            self.active_audio_handle = SoundHandle()
        if not res[1].valid:
            return -1
        var tag = String("speech://utterance/") + String(self.active_id)
        var asset_id = server.register_wav_asset(res[1], tag)
        if asset_id < 0:
            return -1
        self.active_audio_handle = server.play_2d(
            asset_id,
            volume=volume,
            pitch=Float32(1.0),
            pan=Float32(0.0),
            bus_id=bus_id,
            looping=False,
            direct_stereo=False,
            priority=12,
        )
        self.audio_clips_streamed += 1
        return asset_id


struct SpeechQueueResource(Resource, Movable):
    """Canonical ECS `Resource` wrapping `SpeechQueue` and persistent `A11yTree` so `AudioPlugin`
    / UI systems can enqueue, cancel, narrate UI focus transitions, and synchronize accessibility
    speech with live audio playback."""
    comptime RESOURCE_ID: UInt64 = _speech_hash64("flint.platform.SpeechQueueResource")
    var queue: SpeechQueue
    var a11y_tree: A11yTree
    var allow_atspi2: Bool
    var last_focus_id: UInt64
    var last_focus_label: String

    def __init__(out self, prefer_atspi2: Bool = True, allow_atspi2: Bool = True):
        self.queue = SpeechQueue(prefer_atspi2=prefer_atspi2)
        self.a11y_tree = A11yTree()
        self.allow_atspi2 = allow_atspi2
        self.last_focus_id = 0
        self.last_focus_label = ""

    def __deinit__(deinit self):
        self.queue.close_atspi2()

    def speak(
        mut self,
        text: String,
        priority: Int = SPEECH_PRIO_NORMAL,
        interrupt: Bool = False,
        voice_id: Int = FV_DEFAULT,
        rate_wpm: Int = 180,
    ) -> Int:
        return self.queue.enqueue(text, priority, interrupt, voice_id, rate_wpm)

    def cancel(mut self) -> Int:
        return self.queue.interrupt_all()

    def is_speaking(self) -> Bool:
        return self.queue.is_speaking()

    def pending_count(self) -> Int:
        return self.queue.pending_count()

    def narrate_focus_change(
        mut self,
        focus_id: UInt64,
        label: String,
        role: String = "",
        interrupt: Bool = True,
    ) -> Int:
        """Speaks a widget label on focus transition (deduplicated per `(focus_id, label)`)."""
        if focus_id == 0:
            self.last_focus_id = 0
            self.last_focus_label = ""
            return 0
        if label.byte_length() == 0:
            return 0
        if focus_id == self.last_focus_id and label == self.last_focus_label:
            return 0
        self.last_focus_id = focus_id
        self.last_focus_label = label
        var phrase = (label + ", " + role) if role.byte_length() > 0 else label
        return self.speak(phrase, priority=SPEECH_PRIO_HIGH, interrupt=interrupt)

    def sync_a11y_tree(mut self, tree: A11yTree):
        """Synchronizes this resource's persistent `A11yTree` from a rebuilt UI accessibility tree."""
        self.a11y_tree.sync_from(tree)

    def narrate_ui_focus[T: FocusableUi](
        mut self,
        ctx: T,
        fallback_label: String = "",
        role: String = "",
        interrupt: Bool = True,
    ) -> Int:
        """Inspects any `FocusableUi` (`UiContext`) focus state and embedded `A11yTree`,
        synchronizing `self.a11y_tree` and narrating focus transitions cleanly."""
        self.a11y_tree.sync_from(ctx.get_a11y_tree())
        var flabel = ctx.get_focused_label()
        var fid = ctx.get_focused_id()
        _ = self.a11y_tree.set_focus(fid)
        var fn_opt = self.a11y_tree.focused_node()
        if fn_opt:
            var fnode = fn_opt.value().copy()
            if flabel.byte_length() == 0 and fnode.name.byte_length() > 0:
                flabel = fnode.name
            if role.byte_length() == 0:
                var ann = fnode.announcement_text()
                if ann.byte_length() > 0:
                    return self.narrate_focus_change(fid, ann, role="", interrupt=interrupt)
        var lbl = flabel if flabel.byte_length() > 0 else fallback_label
        return self.narrate_focus_change(fid, lbl, role=role, interrupt=interrupt)

    def poll_and_sync(mut self, is_audio_playing: Bool) -> Tuple[Bool, WavClip]:
        """Synchronizes completion state and polls using `self.allow_atspi2` (default `True`)."""
        return self.poll_and_sync(is_audio_playing, self.allow_atspi2)

    def poll_and_sync(mut self, is_audio_playing: Bool, allow_atspi2: Bool) -> Tuple[Bool, WavClip]:
        """Synchronizes completion state with the active audio voice and polls the next queued utterance."""
        if (
            self.queue.is_speaking()
            and not is_audio_playing
            and self.queue.last_route() != SPEECH_ROUTE_ATSPI2
            and self.queue.last_route() != SPEECH_ROUTE_UIA
            and self.queue.last_route() != SPEECH_ROUTE_NSACCESSIBILITY
        ):
            self.queue.mark_finished()
        return self.queue.poll_next(allow_atspi2=allow_atspi2)


def narrate_ui_focus[T: FocusableUi](
    mut speech: SpeechQueueResource,
    ctx: T,
    fallback_label: String = "",
    role: String = "",
    interrupt: Bool = True,
) -> Int:
    """Convenience helper wiring `FocusableUi` (`UiContext`) focus transitions to `SpeechQueueResource`."""
    return speech.narrate_ui_focus(ctx, fallback_label=fallback_label, role=role, interrupt=interrupt)
