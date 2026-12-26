"""Docked Studio `Cycles` Live-Coding Deck, Soundscape Mixer & Audio Copilot DSP Analyzer
(`flint.studio.audio_deck_panel`).

Pure-Mojo 1.2 Studio panel backing `PANEL_AUDIO_DECK` and Audio Copilot MCP v2 tools
(`audio.eval_cycles_pattern`, `audio.inspect_spectrum_lufs`):
  - Tab 0 (`Cycles`): Tidal-style pattern deck backed by `flint.cycles.script.run_program` &
    `flint.cycles.synth.CyclesEngine`, cycle/beat phase ring (`PRIM_ARC`), BPM/cutoff controls,
    live 8-band Hann-windowed `fft_radix2` spectrum analyzer, and ITU-R BS.1770-4 LUFS meter.
  - Tab 1 (`Mixer`): 6-bus channel strips (`Master`, `SFX`, `Music`, `Voice`, `Ambience`, `UI`)
    with gain/mute/solo controls plus FOA Ambisonics binaural toggle, `BiomeWeatherState`
    (wind/rain/biome), and acoustic portal openness / Sabine RT60 controls.
  - Tab 2 (`Foley/FOA`): 1-click zero-WAV SIMD8 `ModalFoleyBank` audition pads (`Wood`, `Steel`,
    `Stone`, `Glass`, `Ceramic`, `Water`) + acoustic portal transmission preview.
"""
from std.collections import List
from std.math import abs, cos, exp, floor, isfinite, log10, max, min, sqrt
from flint.app.engine_app import Resource
from flint.assets.json_write import json_quote
from flint.audio.ambisonics import FoaBus
from flint.audio.biome_soundscape import BiomeSoundscapeGenerator, BiomeWeatherState
from flint.audio.convolution import fft_radix2
from flint.audio.foley import (
    FOLEY_MAT_CERAMIC,
    FOLEY_MAT_GLASS,
    FOLEY_MAT_STEEL,
    FOLEY_MAT_STONE,
    FOLEY_MAT_WATER,
    FOLEY_MAT_WOOD,
)
from flint.audio.server import (
    BUS_AMBIENCE,
    BUS_MASTER,
    BUS_MUSIC,
    BUS_SFX,
    BUS_UI,
    BUS_VOICE,
    DEFAULT_BUS_COUNT,
    AudioMixPreset,
    AudioServer,
    KWeightedLufsMeter,
)
from flint.cycles.pattern import CyclesEventTrigger, Frac, extract_cycle_triggers
from flint.cycles.script import Program, run_program
from flint.cycles.synth import CyclesEngine
from flint.platform.os import is_directory, list_directory, make_dirs
from flint.render.font import SdfFont
from flint.ui.context import UiContext
from flint.ui.draw_list import UI_FLAG_BORDER, UI_FLAG_TOP_BEVEL, UiDrawList
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme, rgba8, rgba8_with_alpha

comptime AUDIO_TAB_CYCLES: Int = 0
comptime AUDIO_TAB_MIXER: Int = 1
comptime AUDIO_TAB_FOLEY: Int = 2

comptime AUDIO_ACT_NONE: Int = 0
comptime AUDIO_ACT_EVAL_CYCLES: Int = 1
comptime AUDIO_ACT_MIXER_CHANGED: Int = 2
comptime AUDIO_ACT_AUDITION_FOLEY: Int = 3
comptime AUDIO_ACT_INSPECT_SPECTRUM: Int = 4
comptime AUDIO_ACT_SAVE_FLMIX: Int = 5
comptime AUDIO_ACT_LOAD_FLMIX: Int = 6
comptime AUDIO_ACT_RECALL_SNAPSHOT: Int = 7
comptime AUDIO_ACT_SCAN_FLMIX: Int = 8

comptime AUDIO_SPECTRUM_BANDS: Int = 8
comptime _TWO_PI_F32: Float32 = 6.28318530718


def _ad_fmt_1dp(v: Float32) -> String:
    var c = v if isfinite(v) else Float32(0.0)
    var neg = c < Float32(0.0)
    var av = -c if neg else c
    var scaled = Int(av * Float32(10.0) + Float32(0.5))
    return ("-" if neg else "") + String(scaled // 10) + "." + String(scaled % 10)


def _ad_fmt_2dp(v: Float32) -> String:
    var c = v if isfinite(v) else Float32(0.0)
    var neg = c < Float32(0.0)
    var av = -c if neg else c
    var scaled = Int(av * Float32(100.0) + Float32(0.5))
    var frac = scaled % 100
    var fs = ("0" + String(frac)) if frac < 10 else String(frac)
    return ("-" if neg else "") + String(scaled // 100) + "." + fs


def _ad_draw_text(
    mut dl: UiDrawList,
    font_slot: Int,
    font: SdfFont,
    text: String,
    x: Float32,
    y: Float32,
    size_px: Float32,
    color: UInt32,
):
    if text.byte_length() == 0:
        return
    if font.valid:
        dl.add_text(font_slot, font, text, x, y + size_px * Float32(0.82), size_px, color)
    else:
        dl.add_rect(
            x,
            y + size_px * Float32(0.22),
            Float32(text.byte_length()) * size_px * Float32(0.50),
            size_px * Float32(0.56),
            rgba8_with_alpha(color, 110),
            Float32(1.5),
        )


def _ad_hit(mx: Float32, my: Float32, x: Float32, y: Float32, w: Float32, h: Float32) -> Bool:
    return mx >= x and mx <= x + w and my >= y and my <= y + h


struct AudioSpectrumLufsReport(Copyable, Movable):
    """Real Hann-windowed FFT 8-band spectrum, BS.1770-4 LUFS & clipping diagnostics."""
    var sample_rate: Int
    var frames_analyzed: Int
    var fft_size: Int
    var band_energies: List[Float32]  # 8 log-spaced bands: Sub, Bass, LowMid, Mid, HiMid, Pres, Bril, Air
    var sub_energy: Float32
    var mid_energy: Float32
    var high_energy: Float32
    var spectral_centroid_hz: Float32
    var momentary_lufs: Float32
    var integrated_lufs: Float32
    var rms_db: Float32
    var true_peak_dbtp: Float32
    var crest_factor_db: Float32
    var stereo_correlation: Float32
    var clipping_samples: Int
    var nan_samples: Int
    var silence_ratio: Float32

    def __init__(out self, sample_rate: Int = 48000):
        self.sample_rate = max(8000, sample_rate)
        self.frames_analyzed = 0
        self.fft_size = 1024
        self.band_energies = List[Float32](length=AUDIO_SPECTRUM_BANDS, fill=Float32(0.0))
        self.sub_energy = Float32(0.0)
        self.mid_energy = Float32(0.0)
        self.high_energy = Float32(0.0)
        self.spectral_centroid_hz = Float32(0.0)
        self.momentary_lufs = Float32(-100.0)
        self.integrated_lufs = Float32(-100.0)
        self.rms_db = Float32(-100.0)
        self.true_peak_dbtp = Float32(-100.0)
        self.crest_factor_db = Float32(0.0)
        self.stereo_correlation = Float32(1.0)
        self.clipping_samples = 0
        self.nan_samples = 0
        self.silence_ratio = Float32(1.0)

    def has_clipping(self) -> Bool:
        return self.clipping_samples > 0 or self.true_peak_dbtp > Float32(-0.05)

    def to_json(self) -> String:
        var bands_s = String("[")
        for i in range(len(self.band_energies)):
            if i > 0:
                bands_s += ","
            bands_s += _ad_fmt_2dp(self.band_energies[i])
        bands_s += "]"
        return (
            '{"sample_rate":' + String(self.sample_rate)
            + ',"frames_analyzed":' + String(self.frames_analyzed)
            + ',"fft_size":' + String(self.fft_size)
            + ',"band_energies":' + bands_s
            + ',"sub_energy":' + _ad_fmt_2dp(self.sub_energy)
            + ',"mid_energy":' + _ad_fmt_2dp(self.mid_energy)
            + ',"high_energy":' + _ad_fmt_2dp(self.high_energy)
            + ',"spectral_centroid_hz":' + _ad_fmt_1dp(self.spectral_centroid_hz)
            + ',"momentary_lufs":' + _ad_fmt_2dp(self.momentary_lufs)
            + ',"integrated_lufs":' + _ad_fmt_2dp(self.integrated_lufs)
            + ',"rms_db":' + _ad_fmt_2dp(self.rms_db)
            + ',"true_peak_dbtp":' + _ad_fmt_2dp(self.true_peak_dbtp)
            + ',"crest_factor_db":' + _ad_fmt_2dp(self.crest_factor_db)
            + ',"stereo_correlation":' + _ad_fmt_2dp(self.stereo_correlation)
            + ',"clipping_samples":' + String(self.clipping_samples)
            + ',"nan_samples":' + String(self.nan_samples)
            + ',"clipping":' + ("true" if self.has_clipping() else "false")
            + ',"silence_ratio":' + _ad_fmt_2dp(self.silence_ratio)
            + "}"
        )


@no_inline
def analyze_pcm_spectrum_lufs(
    pcm_lr: List[Float32],
    sample_rate: Int = 48000,
    fft_size: Int = 1024,
) -> AudioSpectrumLufsReport:
    """Computes real Hann-windowed `fft_radix2` 8-band energy, BS.1770-4 LUFS, true peak,
    spectral centroid, stereo correlation, and clipping/NaN counts over interleaved stereo PCM."""
    var sr = max(8000, sample_rate)
    var rep = AudioSpectrumLufsReport(sr)
    var n_frames = len(pcm_lr) // 2
    rep.frames_analyzed = n_frames
    var n_fft = 1024
    if fft_size == 256 or fft_size == 512 or fft_size == 1024 or fft_size == 2048:
        n_fft = fft_size
    rep.fft_size = n_fft
    if n_frames <= 0:
        return rep^

    var meter = KWeightedLufsMeter(sr)
    var sum_sq = Float64(0.0)
    var peak_abs = Float32(0.0)
    var corr_num = Float64(0.0)
    var corr_ll = Float64(0.0)
    var corr_rr = Float64(0.0)
    var silent_frames = 0
    var clip_count = 0
    var nan_count = 0

    for f in range(n_frames):
        var l = pcm_lr[f * 2]
        var r = pcm_lr[f * 2 + 1]
        if not isfinite(l):
            nan_count += 1
            l = Float32(0.0)
        if not isfinite(r):
            nan_count += 1
            r = Float32(0.0)
        var al = abs(l)
        var ar = abs(r)
        if al >= Float32(0.999) or ar >= Float32(0.999):
            clip_count += 1
        if al > peak_abs:
            peak_abs = al
        if ar > peak_abs:
            peak_abs = ar
        if al < Float32(1.0e-4) and ar < Float32(1.0e-4):
            silent_frames += 1
        var dl = Float64(l)
        var dr = Float64(r)
        sum_sq += 0.5 * (dl * dl + dr * dr)
        corr_num += dl * dr
        corr_ll += dl * dl
        corr_rr += dr * dr
        meter.process_frame(l, r)

    rep.clipping_samples = clip_count
    rep.nan_samples = nan_count
    rep.silence_ratio = Float32(silent_frames) / Float32(max(1, n_frames))
    rep.momentary_lufs = meter.momentary_lufs()
    rep.integrated_lufs = meter.integrated_lufs()

    var mean_sq = sum_sq / Float64(max(1, n_frames))
    if mean_sq > 1.0e-12:
        rep.rms_db = Float32(10.0 * log10(mean_sq))
    if peak_abs > Float32(1.0e-6):
        rep.true_peak_dbtp = Float32(20.0 * log10(Float64(peak_abs)))
    rep.crest_factor_db = max(Float32(0.0), rep.true_peak_dbtp - rep.rms_db)
    var corr_den = sqrt(corr_ll * corr_rr)
    if corr_den > 1.0e-12:
        rep.stereo_correlation = Float32(max(-1.0, min(1.0, corr_num / corr_den)))

    # Multi-hop Hann-windowed STFT using pure-Mojo `fft_radix2`
    var half_n = n_fft // 2
    var mag_accum = List[Float64](length=half_n, fill=0.0)
    var hop = max(n_fft // 2, (n_frames - n_fft) // 8 if n_frames > n_fft * 4 else n_fft // 2)
    var re = List[Float32](length=n_fft, fill=Float32(0.0))
    var im = List[Float32](length=n_fft, fill=Float32(0.0))
    var win_count = 0
    var start = 0
    while start < n_frames and win_count < 16:
        for k in range(n_fft):
            var idx = start + k
            var mono = Float32(0.0)
            if idx < n_frames:
                var l = pcm_lr[idx * 2]
                var r = pcm_lr[idx * 2 + 1]
                if isfinite(l) and isfinite(r):
                    mono = Float32(0.5) * (l + r)
            var hann = Float32(0.5) * (Float32(1.0) - cos(_TWO_PI_F32 * Float32(k) / Float32(n_fft)))
            re[k] = mono * hann
            im[k] = Float32(0.0)
        fft_radix2(re, im, inverse=False)
        var inv_n = Float64(1.0) / Float64(n_fft)
        for b in range(half_n):
            var m = sqrt(Float64(re[b]) * Float64(re[b]) + Float64(im[b]) * Float64(im[b])) * inv_n
            mag_accum[b] += m
        win_count += 1
        start += hop

    if win_count > 0:
        var inv_w = 1.0 / Float64(win_count)
        var bin_hz = Float64(sr) / Float64(n_fft)
        # 8 logarithmic frequency edges: 20, 60, 250, 500, 2000, 4000, 6000, 12000, 20000 Hz
        var edges = [20.0, 60.0, 250.0, 500.0, 2000.0, 4000.0, 6000.0, 12000.0, 20000.0]
        var band_sum = List[Float64](length=AUDIO_SPECTRUM_BANDS, fill=0.0)
        var total_mag = 0.0
        var weighted_hz = 0.0
        for b in range(1, half_n):
            var mag = mag_accum[b] * inv_w
            var hz = Float64(b) * bin_hz
            total_mag += mag
            weighted_hz += mag * hz
            for bi in range(AUDIO_SPECTRUM_BANDS):
                if hz >= edges[bi] and hz < edges[bi + 1]:
                    band_sum[bi] += mag * mag
                    break
        if total_mag > 1.0e-12:
            rep.spectral_centroid_hz = Float32(weighted_hz / total_mag)
        # Convert RMS band power into perceptually scaled [0..1] display levels (and normalized ratios)
        var raw_tot = 1.0e-12
        for bi in range(AUDIO_SPECTRUM_BANDS):
            raw_tot += band_sum[bi]
            var rms_b = sqrt(band_sum[bi])
            var scaled = min(Float32(1.0), Float32(rms_b * 12.0))
            rep.band_energies[bi] = scaled
        rep.sub_energy = Float32((band_sum[0] + band_sum[1]) / raw_tot)
        rep.mid_energy = Float32((band_sum[2] + band_sum[3] + band_sum[4]) / raw_tot)
        rep.high_energy = Float32((band_sum[5] + band_sum[6] + band_sum[7]) / raw_tot)

    return rep^


struct AudioDeckAction(Copyable, Movable):
    """Typed user interaction emitted by `draw_audio_deck_panel`."""
    var kind: Int
    var foley_material_id: Int
    var cycles_code: String
    var file_path: String

    def __init__(out self, kind: Int = AUDIO_ACT_NONE, foley_material_id: Int = FOLEY_MAT_WOOD):
        self.kind = kind
        self.foley_material_id = foley_material_id
        self.cycles_code = String("")
        self.file_path = String("")


struct AudioDeckStepGridCache(Copyable, Movable, Resource):
    """Cached per-track `CyclesEventTrigger` onset grid powering Tab 0 of `PANEL_AUDIO_DECK`
    with real pattern steps, variable step counts (4/8/12/16), and non-destructive per-track
    step-mute bitmasks (`track_step_mute_mask`) evaluated live in `CyclesEngine` (`#063`)."""
    comptime RESOURCE_ID: UInt64 = UInt64(0x464C545F41555354)

    var cached_code: String
    var num_steps: Int
    var auto_steps: Bool
    var track_names: List[String]
    var track_triggers: List[List[CyclesEventTrigger]]
    var track_step_active: List[List[Bool]]
    var track_step_sounds: List[List[String]]
    var track_default_sounds: List[String]
    var track_suffixes: List[String]
    var track_step_mute_mask: List[UInt64]  # bit s == 1 means step s is muted non-destructively
    var track_step_add_mask: List[UInt64]   # bit s == 1 means empty step s has a non-destructive added onset

    def __init__(out self):
        self.cached_code = String("")
        self.num_steps = 8
        self.auto_steps = False
        self.track_names = List[String]()
        self.track_triggers = List[List[CyclesEventTrigger]]()
        self.track_step_active = List[List[Bool]]()
        self.track_step_sounds = List[List[String]]()
        self.track_default_sounds = List[String]()
        self.track_suffixes = List[String]()
        self.track_step_mute_mask = List[UInt64]()
        self.track_step_add_mask = List[UInt64]()

    def __init__(out self, *, copy: Self):
        self.cached_code = copy.cached_code
        self.num_steps = copy.num_steps
        self.auto_steps = copy.auto_steps
        self.track_names = copy.track_names.copy()
        self.track_triggers = List[List[CyclesEventTrigger]](capacity=len(copy.track_triggers))
        for i in range(len(copy.track_triggers)):
            self.track_triggers.append(copy.track_triggers[i].copy())
        self.track_step_active = List[List[Bool]](capacity=len(copy.track_step_active))
        for i in range(len(copy.track_step_active)):
            self.track_step_active.append(copy.track_step_active[i].copy())
        self.track_step_sounds = List[List[String]](capacity=len(copy.track_step_sounds))
        for i in range(len(copy.track_step_sounds)):
            self.track_step_sounds.append(copy.track_step_sounds[i].copy())
        self.track_default_sounds = copy.track_default_sounds.copy()
        self.track_suffixes = copy.track_suffixes.copy()
        self.track_step_mute_mask = copy.track_step_mute_mask.copy()
        self.track_step_add_mask = copy.track_step_add_mask.copy()

    def set_num_steps(mut self, steps: Int):
        """Pins step resolution (clamped to `[4, 32]`) and invalidates cached quantization."""
        self.num_steps = max(4, min(32, steps))
        self.auto_steps = False
        self.cached_code = String("")

    def cycle_num_steps(mut self):
        """Cycles step resolution across 4 -> 8 -> 12 -> 16 -> 4."""
        if self.num_steps < 8:
            self.set_num_steps(8)
        elif self.num_steps < 12:
            self.set_num_steps(12)
        elif self.num_steps < 16:
            self.set_num_steps(16)
        else:
            self.set_num_steps(4)

    @staticmethod
    def _infer_step_count(all_trigs: List[List[CyclesEventTrigger]]) -> Int:
        """Selects the smallest step grid in `{8, 12, 16}` that resolves all trigger positions cleanly
        (preserving 8-step default resolution while expanding to 12 for triplets or 16 for 16th notes)."""
        var candidates = [8, 12, 16]
        var max_trigs = 0
        for ti in range(len(all_trigs)):
            if len(all_trigs[ti]) > max_trigs:
                max_trigs = len(all_trigs[ti])
        for ci in range(len(candidates)):
            var cand = candidates[ci]
            if cand < max_trigs:
                continue
            var aligned = True
            for ti in range(len(all_trigs)):
                for ei in range(len(all_trigs[ti])):
                    var scaled = all_trigs[ti][ei].cycle_pos * Float64(cand)
                    var nearest = Float64(Int(scaled + 0.5))
                    if abs(scaled - nearest) > 0.06:
                        aligned = False
                        break
                if not aligned:
                    break
            if aligned:
                return cand
        return 16

    @staticmethod
    def _extract_track_suffixes(code: String, n_tracks: Int) -> List[String]:
        var out = List[String](length=n_tracks, fill=String(""))
        var lines = code.split("\n")
        var ti = 0
        for li in range(len(lines)):
            var ln = String(lines[li].strip())
            if ln.byte_length() == 0 or ln.startswith("--"):
                continue
            if ti < n_tracks:
                var hash_pos = ln.find("#").or_else(-1)
                if hash_pos >= 0:
                    out[ti] = String(ln[byte=hash_pos:])
                ti += 1
        return out^

    def sync_from_cycles_code(mut self, code: String) -> Bool:
        """Parses `code` via `run_program` and caches per-track `CyclesEventTrigger` onsets in `[0, 1)`."""
        if code == self.cached_code and len(self.track_step_active) > 0:
            return False
        var prog = run_program(code)
        if len(prog.errors) > 0 or len(prog.tracks) == 0:
            return False
        self.cached_code = code
        var prev_names = self.track_names.copy()
        var prev_masks = self.track_step_mute_mask.copy()
        var prev_adds = self.track_step_add_mask.copy()
        self.track_names.clear()
        self.track_triggers.clear()
        self.track_step_active.clear()
        self.track_step_sounds.clear()
        self.track_default_sounds.clear()
        self.track_step_mute_mask.clear()
        self.track_step_add_mask.clear()
        var n_tr = len(prog.tracks)
        self.track_suffixes = Self._extract_track_suffixes(code, n_tr)
        var raw_trigs = List[List[CyclesEventTrigger]](capacity=n_tr)
        for ti in range(n_tr):
            raw_trigs.append(extract_cycle_triggers(prog.pat, prog.tracks[ti].root, Frac(0, 1), Frac(1, 1)))
        if self.auto_steps:
            self.num_steps = Self._infer_step_count(raw_trigs)
        var n_steps = max(4, min(32, self.num_steps))
        for ti in range(n_tr):
            var tname = prog.tracks[ti].name if prog.tracks[ti].name.byte_length() > 0 else ("d" + String(ti + 1))
            ref trigs = raw_trigs[ti]
            var active_row = List[Bool](length=n_steps, fill=False)
            var sound_row = List[String](length=n_steps, fill=String("~"))
            var def_snd = String("bd")
            var got_def = False
            for ei in range(len(trigs)):
                var cp = trigs[ei].cycle_pos
                if cp < 0.0 or cp >= 1.0:
                    continue
                var si = max(0, min(n_steps - 1, Int(floor(cp * Float64(n_steps) + 1.0e-6))))
                active_row[si] = True
                var snd = trigs[ei].sound if trigs[ei].sound.byte_length() > 0 else String("bd")
                sound_row[si] = snd
                if not got_def:
                    def_snd = snd
                    got_def = True
            var preserved_mask = UInt64(0)
            var preserved_add = UInt64(0)
            for pi in range(len(prev_names)):
                if prev_names[pi] == tname:
                    if pi < len(prev_masks):
                        preserved_mask = prev_masks[pi]
                    if pi < len(prev_adds):
                        preserved_add = prev_adds[pi]
                    break
            for si in range(n_steps):
                if si < 64 and not active_row[si]:
                    if ((preserved_add >> UInt64(si)) & UInt64(1)) != UInt64(0):
                        sound_row[si] = def_snd
            self.track_names.append(tname)
            self.track_triggers.append(trigs.copy())
            self.track_step_active.append(active_row^)
            self.track_step_sounds.append(sound_row^)
            self.track_default_sounds.append(def_snd)
            self.track_step_mute_mask.append(preserved_mask)
            self.track_step_add_mask.append(preserved_add)
        return True

    def has_step_onset(self, lane_idx: Int, step_idx: Int) -> Bool:
        """True if the compiled Tidal pattern has an onset at `(lane_idx, step_idx)`."""
        if lane_idx < 0 or lane_idx >= len(self.track_step_active):
            return False
        if step_idx < 0 or step_idx >= len(self.track_step_active[lane_idx]):
            return False
        return self.track_step_active[lane_idx][step_idx]

    def is_step_muted(self, lane_idx: Int, step_idx: Int) -> Bool:
        """True if step `(lane_idx, step_idx)` is muted via the non-destructive bitmask."""
        if lane_idx < 0 or lane_idx >= len(self.track_step_mute_mask):
            return False
        if step_idx < 0 or step_idx >= 64:
            return False
        return ((self.track_step_mute_mask[lane_idx] >> UInt64(step_idx)) & UInt64(1)) != UInt64(0)

    def has_step_added(self, lane_idx: Int, step_idx: Int) -> Bool:
        """True if empty step `(lane_idx, step_idx)` has a non-destructively added hit (`#063`)."""
        if lane_idx < 0 or lane_idx >= len(self.track_step_add_mask):
            return False
        if step_idx < 0 or step_idx >= 64:
            return False
        return ((self.track_step_add_mask[lane_idx] >> UInt64(step_idx)) & UInt64(1)) != UInt64(0)

    def is_step_active(self, lane_idx: Int, step_idx: Int) -> Bool:
        """True if step `(lane_idx, step_idx)` has an active unmuted onset or non-destructively added hit."""
        return (self.has_step_onset(lane_idx, step_idx) and (not self.is_step_muted(lane_idx, step_idx))) or self.has_step_added(lane_idx, step_idx)

    def step_sound_badge(self, lane_idx: Int, step_idx: Int, max_chars: Int = 3) -> String:
        """Returns compact sound badge text from `track_step_sounds` for `(lane_idx, step_idx)` (`#063`)."""
        if lane_idx < 0 or lane_idx >= len(self.track_step_sounds):
            return String("")
        if step_idx < 0 or step_idx >= len(self.track_step_sounds[lane_idx]):
            return String("")
        var raw = self.track_step_sounds[lane_idx][step_idx]
        if (raw.byte_length() == 0 or raw == "~") and self.has_step_added(lane_idx, step_idx):
            raw = self.track_default_sounds[lane_idx] if lane_idx < len(self.track_default_sounds) else String("bd")
        if raw.byte_length() == 0 or raw == "~":
            return String("")
        var lim = max(1, max_chars)
        if raw.byte_length() <= lim:
            return raw
        return String(raw[byte=0:lim])

    def toggle_step_mute(mut self, lane_idx: Int, step_idx: Int) -> Bool:
        """Non-destructively toggles step-mute bit `step_idx` on `track_step_mute_mask[lane_idx]`
        without rewriting or flattening Tidal syntax (`*4`, `[...]`, Euclidean patterns) (`#063`)."""
        if lane_idx < 0 or lane_idx >= len(self.track_step_active):
            return False
        if step_idx < 0 or step_idx >= len(self.track_step_active[lane_idx]) or step_idx >= 64:
            return False
        while len(self.track_step_mute_mask) <= lane_idx:
            self.track_step_mute_mask.append(UInt64(0))
        self.track_step_mute_mask[lane_idx] ^= UInt64(1) << UInt64(step_idx)
        return True

    def toggle_step_add(mut self, lane_idx: Int, step_idx: Int) -> Bool:
        """Non-destructively toggles an added hit on empty rest step `(lane_idx, step_idx)` via
        `track_step_add_mask` and updates `track_step_sounds` without mutating `cycles_code` (`#063`)."""
        if lane_idx < 0 or lane_idx >= len(self.track_step_active):
            return False
        if step_idx < 0 or step_idx >= len(self.track_step_active[lane_idx]) or step_idx >= 64:
            return False
        while len(self.track_step_add_mask) <= lane_idx:
            self.track_step_add_mask.append(UInt64(0))
        var bit = UInt64(1) << UInt64(step_idx)
        self.track_step_add_mask[lane_idx] ^= bit
        var added = (self.track_step_add_mask[lane_idx] & bit) != UInt64(0)
        if lane_idx < len(self.track_step_sounds) and step_idx < len(self.track_step_sounds[lane_idx]):
            var def_snd = self.track_default_sounds[lane_idx] if lane_idx < len(self.track_default_sounds) else String("bd")
            self.track_step_sounds[lane_idx][step_idx] = def_snd if added else String("~")
        return True

    def toggle_step_edit(mut self, lane_idx: Int, step_idx: Int) -> Bool:
        """Non-destructive grid edit: mutes/unmutes compiled onsets or adds/removes hits on empty steps (`#063`)."""
        if self.has_step_onset(lane_idx, step_idx):
            return self.toggle_step_mute(lane_idx, step_idx)
        return self.toggle_step_add(lane_idx, step_idx)

    def has_any_added_steps(self) -> Bool:
        for i in range(len(self.track_step_add_mask)):
            if self.track_step_add_mask[i] != UInt64(0):
                return True
        return False

    def build_playback_code_with_added_steps(self, base_code: String, track_mask: UInt64 = ~UInt64(0)) -> String:
        """Builds an ephemeral Cycles playback script overlaying any non-destructively added steps
        onto unused `d16..d1` lanes without modifying the user's `cycles_code` source (`#063`)."""
        if not self.has_any_added_steps():
            return base_code
        var n_steps = max(4, min(32, self.num_steps))
        var out = base_code
        var next_d = 16
        for ti in range(len(self.track_step_add_mask)):
            var add_m = self.track_step_add_mask[ti]
            if add_m == UInt64(0):
                continue
            if ti < 64 and (((track_mask >> UInt64(ti)) & UInt64(1)) == UInt64(0)):
                continue
            # Find an unused `dK` track name (`d16` down to `d1`)
            var ov_name = String("")
            while next_d >= 1:
                var cand = "d" + String(next_d)
                next_d -= 1
                var used = False
                for ni in range(len(self.track_names)):
                    if self.track_names[ni] == cand:
                        used = True
                        break
                if not used:
                    ov_name = cand
                    break
            if ov_name.byte_length() == 0:
                break
            var toks = String("")
            var any_tok = False
            var def_snd = self.track_default_sounds[ti] if ti < len(self.track_default_sounds) else String("bd")
            for si in range(n_steps):
                if si > 0:
                    toks += " "
                if si < 64 and (((add_m >> UInt64(si)) & UInt64(1)) != UInt64(0)) and not self.has_step_onset(ti, si):
                    var snd = (
                        self.track_step_sounds[ti][si]
                        if (ti < len(self.track_step_sounds) and si < len(self.track_step_sounds[ti]))
                        else def_snd
                    )
                    if snd.byte_length() == 0 or snd == "~":
                        snd = def_snd
                    toks += snd
                    any_tok = True
                else:
                    toks += "~"
            if any_tok:
                var sfx = self.track_suffixes[ti] if ti < len(self.track_suffixes) else String("")
                if sfx.byte_length() > 0:
                    out += "\n" + ov_name + ' $ s "' + toks + '" ' + sfx
                else:
                    out += "\n" + ov_name + ' $ s "' + toks + '"'
        return out^

    def toggle_step_and_rewrite_code(
        mut self,
        lane_idx: Int,
        step_idx: Int,
        mut cycles_code: String,
    ) -> Bool:
        """Non-destructively toggles step `(lane_idx, step_idx)` in `track_step_mute_mask` while
        preserving `cycles_code` Tidal combinator syntax (`*4`, `[...]`, Euclidean) intact (`#063`)."""
        _ = self.sync_from_cycles_code(cycles_code)
        return self.toggle_step_mute(lane_idx, step_idx)

    def toggle_step_and_rewrite(
        mut self,
        lane_idx: Int,
        step_idx: Int,
        mut ad_state: AudioDeckPanelState,
    ) -> Bool:
        """Non-destructively toggles step `(lane_idx, step_idx)` on `track_step_mute_mask` and
        flags `ad_state.dirty_audio_sync` without destroying `ad_state.cycles_code` (`#063`)."""
        var code_copy = ad_state.cycles_code
        if not self.toggle_step_and_rewrite_code(lane_idx, step_idx, code_copy):
            return False
        ad_state.dirty_audio_sync = True
        return True


def _ad_ascii_lower(s: String) -> String:
    var out = String("")
    var bs = s.as_bytes()
    for i in range(len(bs)):
        var c = bs[i]
        if c >= 65 and c <= 90:
            out += chr(Int(c) + 32)
        else:
            out += chr(Int(c))
    return out^


def _ad_parent_dir(path: String) -> String:
    var bs = path.as_bytes()
    var slash = -1
    for i in range(len(bs) - 1, -1, -1):
        if bs[i] == 47 or bs[i] == 92:
            slash = i
            break
    if slash <= 0:
        return String("")
    return String(path[byte = 0:slash])


def _ad_preset_label(path: String) -> String:
    """Extracts compact preset stem label from a `.flmix` file path."""
    var bs = path.as_bytes()
    var start = 0
    for i in range(len(bs) - 1, -1, -1):
        if bs[i] == 47 or bs[i] == 92:
            start = i + 1
            break
    var base = String(path[byte = start : path.byte_length()])
    if _ad_ascii_lower(base).endswith(".flmix") and base.byte_length() > 6:
        return String(base[byte = 0 : base.byte_length() - 6])
    return base^


def _ad_resolve_flmix_path(name_or_path: String) -> String:
    """Resolves a user-entered preset name or `.flmix` path into a workspace `.flmix` path (`#063`)."""
    var trimmed = String(name_or_path.strip())
    if trimmed.byte_length() == 0:
        return String("build/studio_mix.flmix")
    var has_sep = trimmed.find("/").or_else(-1) >= 0 or trimmed.find("\\").or_else(-1) >= 0
    var low = _ad_ascii_lower(trimmed)
    if has_sep:
        return trimmed if low.endswith(".flmix") else (trimmed + ".flmix")
    var clean = String("")
    var bs = trimmed.as_bytes()
    for i in range(len(bs)):
        var c = bs[i]
        if (
            (c >= 97 and c <= 122)
            or (c >= 65 and c <= 90)
            or (c >= 48 and c <= 57)
            or c == 95
            or c == 45
            or c == 46
        ):
            clean += chr(Int(c))
        elif c == 32:
            clean += "_"
    if clean.byte_length() == 0:
        clean = String("studio_mix")
    if _ad_ascii_lower(clean).endswith(".flmix"):
        return "build/" + clean
    return "build/" + clean + ".flmix"


def _ad_scan_flmix_dir(dir_path: String, max_depth: Int, mut out: List[String]):
    """Deterministically scans `dir_path` (up to `max_depth`) for `*.flmix` preset files."""
    if dir_path.byte_length() == 0 or max_depth < 0:
        return
    var entries = list_directory(dir_path)
    for i in range(len(entries)):
        var name = entries[i]
        if name.byte_length() == 0 or name.startswith("."):
            continue
        var full = (dir_path + name) if dir_path.endswith("/") else (dir_path + "/" + name)
        if _ad_ascii_lower(name).endswith(".flmix"):
            var dup = False
            for oi in range(len(out)):
                if out[oi] == full:
                    dup = True
                    break
            if not dup:
                out.append(full)
        elif max_depth > 0 and is_directory(full):
            _ad_scan_flmix_dir(full, max_depth - 1, out)


struct AudioDeckPanelState(Copyable, Movable, Resource):
    """Live ECS resource backing `PANEL_AUDIO_DECK` and Audio Copilot MCP v2 tools."""
    comptime RESOURCE_ID: UInt64 = UInt64(0x464C545F41554444)

    var active_tab: Int
    var cycles_code: String
    var active_stem_id: Int
    var bpm: Float32
    var swing: Float32
    var cutoff_scale: Float32
    var cycle_phase: Float32
    var beat_phase: Float32
    var is_playing: Bool
    var last_parse_ok: Bool
    var last_error: String
    var eval_count: Int
    var track_count: Int
    var bus_gains: List[Float32]
    var bus_muted: List[Bool]
    var bus_solo: List[Bool]
    var bus_peaks: List[Float32]
    var bus_rms_db: List[Float32]
    var foa_binaural: Bool
    var wind: Float32
    var rain: Float32
    var biome_blend: Float32
    var portal_openness: Float32
    var room_rt60_sec: Float32
    var wet_mix: Float32
    var show_acoustic_overlay: Bool
    var last_foley_material: String
    var foley_audition_count: Int
    var last_report: AudioSpectrumLufsReport
    var dirty_audio_sync: Bool
    var cycles_code_dirty: Bool
    var last_synced_cycles_code: String
    var last_server_cycles_code: String
    var stem_transition_count: Int
    var track_names: List[String]
    var track_muted: List[Bool]
    var track_solo: List[Bool]
    var track_scroll_offset: Int
    var track_visible_count: Int
    var last_synced_track_mask: UInt64
    var code_editing: Bool
    var code_cursor: Int
    var user_rt60_override: Bool
    var step_grid: AudioDeckStepGridCache
    var preset_name: String
    var flmix_path: String
    var preset_paths: List[String]
    var selected_preset_idx: Int
    var preset_scroll_offset: Int
    var preset_page_size: Int
    var preset_visible_end: Int
    var presets_scanned: Bool
    var _last_synced_step_mask_count: Int
    var snapshot_a: AudioMixPreset
    var snapshot_b: AudioMixPreset
    var has_snapshot_a: Bool
    var has_snapshot_b: Bool
    var active_snapshot: Int  # 0 = none, 1 = A, 2 = B
    var last_io_message: String

    def __init__(out self):
        self.active_tab = AUDIO_TAB_CYCLES
        self.cycles_code = String('d1 $ s "bd sn hh*4" # gain 0.85')
        self.active_stem_id = -1
        self.bpm = Float32(120.0)
        self.swing = Float32(0.0)
        self.cutoff_scale = Float32(1.0)
        self.cycle_phase = Float32(0.0)
        self.beat_phase = Float32(0.0)
        self.is_playing = True
        self.last_parse_ok = True
        self.last_error = String("")
        self.eval_count = 0
        self.track_count = 1
        self.bus_gains = List[Float32](length=DEFAULT_BUS_COUNT, fill=Float32(1.0))
        self.bus_muted = List[Bool](length=DEFAULT_BUS_COUNT, fill=False)
        self.bus_solo = List[Bool](length=DEFAULT_BUS_COUNT, fill=False)
        self.bus_peaks = List[Float32](length=DEFAULT_BUS_COUNT, fill=Float32(0.0))
        self.bus_rms_db = List[Float32](length=DEFAULT_BUS_COUNT, fill=Float32(-100.0))
        self.foa_binaural = True
        self.wind = Float32(0.35)
        self.rain = Float32(0.20)
        self.biome_blend = Float32(0.50)
        self.portal_openness = Float32(0.85)
        self.room_rt60_sec = Float32(1.25)
        self.wet_mix = Float32(0.30)
        self.show_acoustic_overlay = True
        self.last_foley_material = String("Wood")
        self.foley_audition_count = 0
        self.last_report = AudioSpectrumLufsReport(48000)
        self.dirty_audio_sync = True
        self.cycles_code_dirty = False
        self.last_synced_cycles_code = self.cycles_code
        self.last_server_cycles_code = String("")
        self.stem_transition_count = 0
        self.track_names = [String("d1")]
        self.track_muted = [False]
        self.track_solo = [False]
        self.track_scroll_offset = 0
        self.track_visible_count = 4
        self.last_synced_track_mask = UInt64(1)
        self.code_editing = False
        self.code_cursor = self.cycles_code.byte_length()
        self.user_rt60_override = False
        self.step_grid = AudioDeckStepGridCache()
        _ = self.step_grid.sync_from_cycles_code(self.cycles_code)
        self.preset_name = String("studio_mix")
        self.flmix_path = String("build/studio_mix.flmix")
        self.preset_paths = List[String]()
        self.selected_preset_idx = -1
        self.preset_scroll_offset = 0
        self.preset_page_size = 8
        self.preset_visible_end = 0
        self.presets_scanned = False
        self._last_synced_step_mask_count = 1
        self.snapshot_a = AudioMixPreset("Snapshot A")
        self.snapshot_b = AudioMixPreset("Snapshot B")
        self.has_snapshot_a = False
        self.has_snapshot_b = False
        self.active_snapshot = 0
        self.last_io_message = String("")

    def set_preset_name(mut self, name: String):
        """Updates `preset_name` and derives the target `.flmix` path without hardcoding `studio_mix.flmix` (`#063`)."""
        self.preset_name = name
        self.flmix_path = _ad_resolve_flmix_path(name)
        self.selected_preset_idx = -1
        for i in range(len(self.preset_paths)):
            if self.preset_paths[i] == self.flmix_path or self.preset_paths[i].endswith("/" + self.flmix_path):
                self.selected_preset_idx = i
                break

    def scan_flmix_presets(mut self, workspace_root: String = "") -> Int:
        """Discovers `*.flmix` preset files in `assets/` and `build/` under `workspace_root` (`#063`)."""
        self.preset_paths.clear()
        self.presets_scanned = True
        var root = String(workspace_root.strip())
        if root.byte_length() > 1 and (root.endswith("/") or root.endswith("\\")):
            var root_trim = String(root[byte = 0 : root.byte_length() - 1])
            root = root_trim^
        var assets_dir = (root + "/assets") if root.byte_length() > 0 else String("assets")
        var build_dir = (root + "/build") if root.byte_length() > 0 else String("build")
        _ad_scan_flmix_dir(assets_dir, 3, self.preset_paths)
        _ad_scan_flmix_dir(build_dir, 2, self.preset_paths)
        self.selected_preset_idx = -1
        for i in range(len(self.preset_paths)):
            if self.preset_paths[i] == self.flmix_path or (
                self.flmix_path.byte_length() > 0 and self.preset_paths[i].endswith("/" + self.flmix_path)
            ):
                self.selected_preset_idx = i
                break
        if len(self.preset_paths) == 0:
            self.preset_scroll_offset = 0
        elif self.preset_scroll_offset >= len(self.preset_paths):
            self.preset_scroll_offset = max(0, len(self.preset_paths) - 1)
        return len(self.preset_paths)

    def scroll_presets(mut self, delta: Int):
        """Scrolls the Tab 1 `.flmix` preset slot browser by `delta` presets so >8 presets are reachable (`#063`)."""
        var n = len(self.preset_paths)
        if n <= 0:
            self.preset_scroll_offset = 0
            return
        self.preset_scroll_offset = max(0, min(n - 1, self.preset_scroll_offset + delta))

    def select_preset_slot(mut self, idx: Int) -> Bool:
        """Selects and loads scanned `.flmix` preset slot `idx` into live Audio Deck state (`#063`)."""
        if idx < 0 or idx >= len(self.preset_paths):
            return False
        var path = self.preset_paths[idx]
        var ok = self.load_flmix(path)
        if ok:
            self.selected_preset_idx = idx
            if idx < self.preset_scroll_offset:
                self.preset_scroll_offset = idx
        return ok

    def apply_to_cycles_engine(self, mut eng: CyclesEngine) -> Bool:
        """Applies current `cycles_code`, BPM, gain/cutoff modulation, and `track_step_mute_mask`
        cleanly to a live `CyclesEngine` instance (`#063`)."""
        if self.cycles_code.byte_length() == 0:
            return False
        var prog = self.compile_masked_program(self.cycles_code)
        if len(prog.errors) > 0:
            return False
        eng.set_cps(Float64(self.bpm) / 240.0)
        eng.set_live_modulation(self.bus_gains[BUS_MUSIC], self.cutoff_scale)
        eng.set_all_track_step_mute_masks(self.step_grid.track_step_mute_mask, self.step_grid.num_steps)
        _ = eng.load_program(prog^)
        return True

    def scroll_tracks(mut self, delta: Int):
        """Scrolls the Tab 0 Cycles track grid by `delta` tracks so >4 tracks (`d5+`) are inspectable & editable (`#063`)."""
        var total = max(1, max(len(self.track_names), len(self.step_grid.track_names)))
        var vis = max(1, min(4, self.track_visible_count))
        var max_off = max(0, total - vis)
        self.track_scroll_offset = max(0, min(max_off, self.track_scroll_offset + delta))

    def visible_track_range(self) -> Tuple[Int, Int]:
        """Returns `(start_idx, end_idx_exclusive)` of currently visible Tab 0 tracks."""
        var total = max(1, max(len(self.track_names), len(self.step_grid.track_names)))
        var vis = max(1, min(4, self.track_visible_count))
        var start = max(0, min(max(0, total - vis), self.track_scroll_offset))
        return (start, min(total, start + vis))

    def toggle_step(mut self, lane_idx: Int, step_idx: Int) -> Bool:
        """Non-destructively toggles step `(lane_idx, step_idx)` — muting/unmuting compiled onsets or
        adding/removing hits on empty steps without rewriting `cycles_code` Tidal combinator syntax (`#063`)."""
        _ = self.step_grid.sync_from_cycles_code(self.cycles_code)
        if not self.step_grid.toggle_step_edit(lane_idx, step_idx):
            return False
        self.dirty_audio_sync = True
        return True

    def to_mix_preset(self, name: String = "") -> AudioMixPreset:
        """Captures live Audio Deck mixer, FOA/biome, acoustic, Cycles & step-mute state as `AudioMixPreset`."""
        var p = AudioMixPreset(name if name.byte_length() > 0 else self.preset_name)
        p.cycles_code = self.cycles_code
        p.bpm = self.bpm
        p.swing = self.swing
        p.cutoff_scale = self.cutoff_scale
        p.bus_gains = self.bus_gains.copy()
        p.bus_muted = self.bus_muted.copy()
        p.bus_solo = self.bus_solo.copy()
        p.foa_binaural = self.foa_binaural
        p.wind = self.wind
        p.rain = self.rain
        p.biome_blend = self.biome_blend
        p.portal_openness = self.portal_openness
        p.room_rt60_sec = self.room_rt60_sec
        p.wet_mix = self.wet_mix
        p.track_muted = self.track_muted.copy()
        p.track_solo = self.track_solo.copy()
        p.step_grid_steps = self.step_grid.num_steps
        p.track_step_mute_mask = self.step_grid.track_step_mute_mask.copy()
        return p^

    def apply_mix_preset(mut self, preset: AudioMixPreset):
        """Restores Audio Deck state from an `AudioMixPreset` (`.flmix` or A/B snapshot),
        validating `cycles_code` and restoring `track_step_mute_mask` for live `CyclesEngine` /
        `AudioServer` transition (`#063`)."""
        if preset.name.byte_length() > 0:
            self.preset_name = preset.name
        if preset.cycles_code.byte_length() > 0:
            self.cycles_code = preset.cycles_code
            self.code_cursor = preset.cycles_code.byte_length()
            var prog = run_program(preset.cycles_code)
            if len(prog.errors) == 0:
                self.last_synced_cycles_code = preset.cycles_code
                self.cycles_code_dirty = False
                self.last_parse_ok = True
                self.last_error = String("")
            else:
                self.cycles_code_dirty = True
                self.last_parse_ok = False
                self.last_error = prog.errors[0]
        self.bpm = max(Float32(30.0), min(Float32(300.0), preset.bpm))
        self.swing = max(Float32(0.0), min(Float32(0.5), preset.swing))
        self.cutoff_scale = max(Float32(0.1), min(Float32(2.0), preset.cutoff_scale))
        for b in range(DEFAULT_BUS_COUNT):
            if b < len(preset.bus_gains):
                self.bus_gains[b] = preset.bus_gains[b]
            if b < len(preset.bus_muted):
                self.bus_muted[b] = preset.bus_muted[b]
            if b < len(preset.bus_solo):
                self.bus_solo[b] = preset.bus_solo[b]
        self.foa_binaural = preset.foa_binaural
        self.wind = max(Float32(0.0), min(Float32(1.0), preset.wind))
        self.rain = max(Float32(0.0), min(Float32(1.0), preset.rain))
        self.biome_blend = max(Float32(0.0), min(Float32(1.0), preset.biome_blend))
        self.portal_openness = max(Float32(0.0), min(Float32(1.0), preset.portal_openness))
        self.room_rt60_sec = max(Float32(0.08), min(Float32(6.5), preset.room_rt60_sec))
        self.wet_mix = max(Float32(0.0), min(Float32(1.0), preset.wet_mix))
        self.user_rt60_override = True
        self.step_grid.set_num_steps(preset.step_grid_steps)
        _ = self.step_grid.sync_from_cycles_code(self.cycles_code)
        var n_tr = max(1, len(self.step_grid.track_names))
        self.track_count = n_tr
        self.track_names = self.step_grid.track_names.copy() if len(self.step_grid.track_names) > 0 else [String("d1")]
        self.track_muted = List[Bool](length=len(self.track_names), fill=False)
        self.track_solo = List[Bool](length=len(self.track_names), fill=False)
        for ti in range(len(self.track_names)):
            if ti < len(preset.track_muted):
                self.track_muted[ti] = preset.track_muted[ti]
            if ti < len(preset.track_solo):
                self.track_solo[ti] = preset.track_solo[ti]
        var n_masks = max(len(self.track_names), len(preset.track_step_mute_mask))
        self.step_grid.track_step_mute_mask = List[UInt64](length=n_masks, fill=UInt64(0))
        for ti in range(len(preset.track_step_mute_mask)):
            self.step_grid.track_step_mute_mask[ti] = preset.track_step_mute_mask[ti]
        self.scroll_tracks(0)
        self.dirty_audio_sync = True

    def capture_snapshot_a(mut self):
        """Captures current Audio Deck mix state into A/B slot A (`#063`)."""
        self.snapshot_a = self.to_mix_preset("Snapshot A")
        self.has_snapshot_a = True
        self.active_snapshot = 1
        self.last_io_message = String("Captured Mix Snapshot A")

    def capture_snapshot_b(mut self):
        """Captures current Audio Deck mix state into A/B slot B (`#063`)."""
        self.snapshot_b = self.to_mix_preset("Snapshot B")
        self.has_snapshot_b = True
        self.active_snapshot = 2
        self.last_io_message = String("Captured Mix Snapshot B")

    def recall_snapshot_a(mut self) -> Bool:
        """Recalls Mix Snapshot A into live Audio Deck state (`#063`)."""
        if not self.has_snapshot_a:
            self.last_io_message = String("Snapshot A is empty")
            return False
        var snap = self.snapshot_a.copy()
        self.apply_mix_preset(snap)
        self.active_snapshot = 1
        self.last_io_message = String("Recalled Mix Snapshot A")
        return True

    def recall_snapshot_b(mut self) -> Bool:
        """Recalls Mix Snapshot B into live Audio Deck state (`#063`)."""
        if not self.has_snapshot_b:
            self.last_io_message = String("Snapshot B is empty")
            return False
        var snap = self.snapshot_b.copy()
        self.apply_mix_preset(snap)
        self.active_snapshot = 2
        self.last_io_message = String("Recalled Mix Snapshot B")
        return True

    def toggle_ab_snapshot(mut self) -> Bool:
        """Toggles between captured Mix Snapshots A and B."""
        if self.active_snapshot == 1 and self.has_snapshot_b:
            return self.recall_snapshot_b()
        if self.has_snapshot_a:
            return self.recall_snapshot_a()
        if self.has_snapshot_b:
            return self.recall_snapshot_b()
        self.capture_snapshot_a()
        return True

    def save_flmix(mut self, path: String = "") -> Bool:
        """Serializes and saves current Audio Deck mix state to a `.flmix` JSON file (`#063`)."""
        var target = (
            path
            if path.byte_length() > 0
            else (
                _ad_resolve_flmix_path(self.preset_name)
                if self.preset_name.byte_length() > 0
                else self.flmix_path
            )
        )
        if target.byte_length() == 0:
            self.last_io_message = String("Invalid .flmix path")
            return False
        var pdir = _ad_parent_dir(target)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        var label = self.preset_name if self.preset_name.byte_length() > 0 else _ad_preset_label(target)
        var preset = self.to_mix_preset(label)
        var ok = preset.save_to_file(target)
        if ok:
            self.flmix_path = target
            self.last_io_message = "Saved .flmix -> " + target
        else:
            self.last_io_message = "Failed to save .flmix: " + target
        return ok

    def load_flmix(mut self, path: String = "") -> Bool:
        """Loads and applies a `.flmix` JSON preset file from disk into Audio Deck state (`#063`)."""
        var target = (
            path
            if path.byte_length() > 0
            else (
                self.flmix_path
                if self.flmix_path.byte_length() > 0
                else _ad_resolve_flmix_path(self.preset_name)
            )
        )
        if target.byte_length() == 0:
            self.last_io_message = String("Invalid .flmix path")
            return False
        var res = AudioMixPreset.load_from_file(target)
        if not res[0]:
            self.last_io_message = "Failed to load .flmix: " + target
            return False
        self.apply_mix_preset(res[1])
        if res[1].name.byte_length() == 0:
            self.preset_name = _ad_preset_label(target)
        self.flmix_path = target
        self.selected_preset_idx = -1
        for i in range(len(self.preset_paths)):
            if self.preset_paths[i] == target or self.preset_paths[i].endswith("/" + target):
                self.selected_preset_idx = i
                break
        self.active_snapshot = 0
        self.last_io_message = "Loaded .flmix <- " + target
        return True

    def _sync_track_lanes_from_program(mut self, prog_track_names: List[String]):
        """Synchronizes per-stem `CycleProgram.tracks` lane names & mute/solo toggles."""
        var prev_names = self.track_names.copy()
        var prev_muted = self.track_muted.copy()
        var prev_solo = self.track_solo.copy()
        self.track_names.clear()
        self.track_muted.clear()
        self.track_solo.clear()
        var n = len(prog_track_names)
        if n == 0:
            self.track_names.append("d1")
            self.track_muted.append(False)
            self.track_solo.append(False)
            return
        for i in range(n):
            var nm = prog_track_names[i] if prog_track_names[i].byte_length() > 0 else ("d" + String(i + 1))
            var m = False
            var s = False
            for pi in range(len(prev_names)):
                if prev_names[pi] == nm:
                    if pi < len(prev_muted):
                        m = prev_muted[pi]
                    if pi < len(prev_solo):
                        s = prev_solo[pi]
                    break
            self.track_names.append(nm)
            self.track_muted.append(m)
            self.track_solo.append(s)
        var max_off = max(0, len(self.track_names) - max(1, min(4, self.track_visible_count)))
        if self.track_scroll_offset > max_off:
            self.track_scroll_offset = max_off

    def eval_and_analyze_cycles(
        mut self,
        code: String,
        bpm: Float32 = -1.0,
        duration_sec: Float32 = 0.5,
        sample_rate: Int = 48000,
    ) -> Tuple[Bool, String]:
        """Parses a `Cycles` live-coding script via `run_program`, synthesizes deterministic audio
        via `CyclesEngine`, and computes real Hann-FFT band energies + BS.1770 LUFS diagnostics."""
        var prog = run_program(code)
        if len(prog.errors) > 0:
            self.last_parse_ok = False
            self.last_error = prog.errors[0]
            return (False, self.last_error)

        self.cycles_code = code
        self.last_synced_cycles_code = code
        self.cycles_code_dirty = False
        if bpm > Float32(20.0) and isfinite(bpm):
            self.bpm = max(Float32(30.0), min(Float32(300.0), bpm))
        elif prog.cps_set and prog.cps > 0.0:
            self.bpm = max(Float32(30.0), min(Float32(300.0), Float32(prog.cps * 240.0)))
        self.track_count = len(prog.tracks)
        var tnames = List[String](capacity=len(prog.tracks))
        for ti in range(len(prog.tracks)):
            tnames.append(prog.tracks[ti].name)
        self._sync_track_lanes_from_program(tnames)
        _ = self.step_grid.sync_from_cycles_code(self.cycles_code)
        self.last_parse_ok = True
        self.last_error = String("")
        self.eval_count += 1
        self.dirty_audio_sync = True

        # Deterministic offline synth + real FFT/BS.1770 analysis
        var sr = max(8000, sample_rate)
        var dur = max(Float32(0.08), min(Float32(4.0), duration_sec))
        var n_frames = max(1024, Int(dur * Float32(sr)))
        var eng = CyclesEngine(sr)
        eng.set_cps(Float64(self.bpm) / 240.0)
        eng.set_live_modulation(self.bus_gains[BUS_MUSIC], self.cutoff_scale)
        eng.set_all_track_step_mute_masks(self.step_grid.track_step_mute_mask, self.step_grid.num_steps)
        _ = eng.load_program(prog^)
        var pcm = eng.render(n_frames)
        self.cycle_phase = Float32(eng.now().to_float())
        self.beat_phase = Float32((eng.now().to_float() * 4.0) % 1.0)
        self.last_report = analyze_pcm_spectrum_lufs(pcm, sr, 1024)
        return (True, String(""))

    def active_track_mask(self) -> UInt64:
        """Computes the audible stem bitmask from `track_muted` and `track_solo` (bit `i` = track `i` audible)."""
        var n = min(64, max(len(self.track_names), max(len(self.track_muted), len(self.track_solo))))
        var any_solo = False
        for i in range(n):
            if i < len(self.track_solo) and self.track_solo[i]:
                any_solo = True
                break
        var mask = UInt64(0)
        for i in range(n):
            var muted = self.track_muted[i] if i < len(self.track_muted) else False
            var solo = self.track_solo[i] if i < len(self.track_solo) else False
            if (not muted) and ((not any_solo) or solo):
                mask |= UInt64(1) << UInt64(i)
        return mask

    def is_track_audible(self, idx: Int, mask: UInt64) -> Bool:
        """True if track index `idx` is audible under bitmask `mask`."""
        if idx < 0:
            return False
        if idx >= 64:
            return True
        return ((mask >> UInt64(idx)) & UInt64(1)) != UInt64(0)

    def apply_track_mask_to_program(self, mut prog: Program) -> Int:
        """AST/track-level muting directly on `CycleProgram.tracks` (`#063`): removes muted or
        non-soloed tracks from `prog.tracks` without fragile line-based text scraping."""
        var mask = self.active_track_mask()
        if mask == UInt64(0) or len(prog.tracks) == 0:
            prog.tracks.clear()
            return 0
        var kept = List[Int](capacity=len(prog.tracks))
        for ti in range(len(prog.tracks)):
            var matched_lane = -1
            for ni in range(len(self.track_names)):
                if self.track_names[ni] == prog.tracks[ti].name:
                    matched_lane = ni
                    break
            if matched_lane >= 0:
                if self.is_track_audible(matched_lane, mask):
                    kept.append(ti)
            elif ti < len(self.track_names):
                if self.is_track_audible(ti, mask):
                    kept.append(ti)
            else:
                # Non-destructive step-add overlay tracks are pre-filtered by `active_track_mask()`.
                kept.append(ti)
        if len(kept) == len(prog.tracks):
            return len(prog.tracks)
        var orig = prog.tracks.copy()
        prog.tracks.clear()
        for ki in range(len(kept)):
            prog.tracks.append(orig[kept[ki]].copy())
        return len(prog.tracks)

    def compile_masked_program(self, code: String) -> Program:
        """Evaluates `code` (including any non-destructive grid step-add overlays) into a `Program`
        and applies AST/track-level `active_track_mask()` muting."""
        var eff_code = self.step_grid.build_playback_code_with_added_steps(code, self.active_track_mask())
        var prog = run_program(eff_code)
        if len(prog.errors) == 0:
            _ = self.apply_track_mask_to_program(prog)
        return prog^

    def muted_cycles_script_for_audio_server(self, code: String) -> String:
        """Builds an AST-validated Cycles script for `AudioServer` (`#063`) by inspecting evaluated
        `Program.tracks` and appending `<track> $ silence` for muted/non-soloed tracks (preserving
        multi-line continuations, `let` bindings, and `setcps` with zero line-scraping)."""
        var mask = self.active_track_mask()
        if mask == UInt64(0):
            return String("d1 $ silence")
        var prog = run_program(code)
        if len(prog.errors) > 0 or len(prog.tracks) == 0:
            return String("d1 $ silence")
        var muted_names = List[String]()
        var audible_count = 0
        for ti in range(len(prog.tracks)):
            var lane_i = ti
            for ni in range(len(self.track_names)):
                if self.track_names[ni] == prog.tracks[ti].name:
                    lane_i = ni
                    break
            if self.is_track_audible(lane_i, mask):
                audible_count += 1
            elif prog.tracks[ti].name.byte_length() > 0:
                muted_names.append(prog.tracks[ti].name)
        if audible_count == 0:
            return String("d1 $ silence")
        if len(muted_names) == 0:
            return code
        var out = code
        for mi in range(len(muted_names)):
            out += "\n" + muted_names[mi] + " $ silence"
        return out^

    def inspect_mix_spectrum_lufs(
        mut self,
        duration_sec: Float32 = 0.5,
        sample_rate: Int = 48000,
        include_biome: Bool = True,
    ) -> AudioSpectrumLufsReport:
        """Renders the active Cycles pattern (AST-filtered via `apply_track_mask_to_program`) +
        FOA Biome soundscape mix deterministically and returns real FFT spectrum bands, BS.1770 LUFS
        loudness, and clipping diagnostics."""
        var sr = max(8000, sample_rate)
        var dur = max(Float32(0.08), min(Float32(4.0), duration_sec))
        var n_frames = max(1024, Int(dur * Float32(sr)))
        var any_bus_solo = False
        for b in range(DEFAULT_BUS_COUNT):
            if self.bus_solo[b]:
                any_bus_solo = True
                break
        var master_gain = Float32(0.0) if self.bus_muted[BUS_MASTER] else self.bus_gains[BUS_MASTER]
        var music_muted = self.bus_muted[BUS_MUSIC] or (any_bus_solo and not self.bus_solo[BUS_MUSIC])
        var amb_muted = self.bus_muted[BUS_AMBIENCE] or (any_bus_solo and not self.bus_solo[BUS_AMBIENCE])
        var music_gain = Float32(0.0) if music_muted else self.bus_gains[BUS_MUSIC]
        var amb_gain = Float32(0.0) if amb_muted else self.bus_gains[BUS_AMBIENCE]
        var track_mask = self.active_track_mask()

        var pcm = List[Float32](length=n_frames * 2, fill=Float32(0.0))
        if self.cycles_code.byte_length() > 0 and music_gain > Float32(0.0) and track_mask != UInt64(0):
            var prog = self.compile_masked_program(self.cycles_code)
            if len(prog.errors) == 0 and len(prog.tracks) > 0:
                var eng = CyclesEngine(sr)
                eng.set_cps(Float64(self.bpm) / 240.0)
                eng.set_live_modulation(music_gain, self.cutoff_scale)
                eng.set_all_track_step_mute_masks(self.step_grid.track_step_mute_mask, self.step_grid.num_steps)
                _ = eng.load_program(prog^)
                var cyc = eng.render(n_frames)
                var lim = min(len(pcm), len(cyc))
                for i in range(lim):
                    pcm[i] += cyc[i]

        if include_biome and amb_gain > Float32(0.0) and (self.wind > Float32(0.01) or self.rain > Float32(0.01)):
            var weather = BiomeWeatherState()
            weather.wind_speed_mps = self.wind * Float32(25.0)
            weather.rain_intensity = self.rain
            weather.foliage_density = self.biome_blend
            weather.wetness = min(Float32(1.0), self.rain * Float32(0.85))
            var gen = BiomeSoundscapeGenerator(Float32(sr), UInt64(1337))
            var blk = 256
            var pos = 0
            while pos < n_frames:
                var chunk = min(blk, n_frames - pos)
                var foa = FoaBus(chunk)
                gen.render_foa(weather, foa)
                for f in range(chunk):
                    # Decode FOA W/Y into stereo L/R (cardioid mid/side; interleaved [W, Y, Z, X])
                    var w = foa.samples[f * 4 + 0]
                    var y = foa.samples[f * 4 + 1]
                    pcm[(pos + f) * 2] += (w + y * Float32(0.7071)) * amb_gain * Float32(0.5)
                    pcm[(pos + f) * 2 + 1] += (w - y * Float32(0.7071)) * amb_gain * Float32(0.5)
                pos += chunk

        if master_gain != Float32(1.0):
            for i in range(len(pcm)):
                pcm[i] *= master_gain

        self.last_report = analyze_pcm_spectrum_lufs(pcm, sr, 1024)
        return self.last_report.copy()

    def sync_to_audio_server(mut self, mut srv: AudioServer):
        """Pushes live deck state (lock-free `UInt64` track-mute bitmask via `set_cycles_track_mute_mask`,
        swing, transport pause, 6-bus mixer, FOA biome weather, portal_openness, room_rt60_sec, wet_mix)
        into `AudioServer` and pulls live 8-band FFT, LUFS, true-peak, centroid & per-bus meters back."""
        var cur_mask = self.active_track_mask()
        var mask_changed = cur_mask != self.last_synced_track_mask
        if self.dirty_audio_sync or mask_changed:
            if self.last_synced_cycles_code.byte_length() > 0 and self.last_parse_ok and (not self.cycles_code_dirty):
                var eff_server_code = self.step_grid.build_playback_code_with_added_steps(
                    self.last_synced_cycles_code, cur_mask
                )
                var code_changed = eff_server_code != self.last_server_cycles_code
                if self.active_stem_id < 0:
                    self.active_stem_id = srv.add_cycles_stem(eff_server_code, BUS_MUSIC)
                    self.last_server_cycles_code = eff_server_code
                elif code_changed:
                    # Only crossfade/re-parse when the actual Cycles pattern script or added-step overlay changed (`#063`)
                    srv.transition_cycles_stem(self.active_stem_id, eff_server_code, Float32(0.25))
                    self.last_server_cycles_code = eff_server_code
                    self.stem_transition_count += 1
                # Lock-free instantaneous per-track & per-step mute/solo bitmasks (zero re-parse, zero crossfade `#063`)
                _ = srv.set_cycles_track_mute_mask(self.active_stem_id, cur_mask)
                var n_step_masks = len(self.step_grid.track_step_mute_mask)
                var sync_lim = max(n_step_masks, self._last_synced_step_mask_count)
                for ti in range(sync_lim):
                    var m_val = (
                        self.step_grid.track_step_mute_mask[ti]
                        if ti < n_step_masks
                        else UInt64(0)
                    )
                    _ = srv.set_cycles_step_mute_mask(
                        self.active_stem_id,
                        ti,
                        m_val,
                        self.step_grid.num_steps,
                    )
                self._last_synced_step_mask_count = n_step_masks
                var eff_stem_gain = (
                    self.bus_gains[BUS_MUSIC]
                    if (self.is_playing and cur_mask != UInt64(0))
                    else Float32(0.0)
                )
                _ = srv.set_cycles_stem_params(
                    self.active_stem_id,
                    eff_stem_gain,
                    self.bpm / Float32(240.0),
                    self.cutoff_scale,
                )
                self.last_synced_track_mask = cur_mask
            elif mask_changed and self.active_stem_id >= 0:
                _ = srv.set_cycles_track_mute_mask(self.active_stem_id, cur_mask)
                self.last_synced_track_mask = cur_mask
            elif self.active_stem_id >= 0:
                for ti in range(len(self.step_grid.track_step_mute_mask)):
                    _ = srv.set_cycles_step_mute_mask(
                        self.active_stem_id,
                        ti,
                        self.step_grid.track_step_mute_mask[ti],
                        self.step_grid.num_steps,
                    )
            _ = srv.set_cycles_swing(self.swing)
            _ = srv.set_bus_paused(BUS_MUSIC, not self.is_playing)
            var any_solo = False
            for b in range(DEFAULT_BUS_COUNT):
                if self.bus_solo[b]:
                    any_solo = True
                    break
            for b in range(DEFAULT_BUS_COUNT):
                var eff_mute = self.bus_muted[b] or (any_solo and b != BUS_MASTER and not self.bus_solo[b])
                _ = srv.set_bus_gain(b, self.bus_gains[b])
                _ = srv.set_bus_mute(b, eff_mute)
            _ = srv.set_foa_binaural(self.foa_binaural)
            _ = srv.set_portal_openness(self.portal_openness)
            # Push room_rt60_sec & wet_mix into Sabine FDN zone 3 and convolver wet mix
            var rt = max(Float32(0.08), min(Float32(6.5), self.room_rt60_sec))
            var fdn_fb = max(Float32(0.22), min(Float32(0.93), exp(Float32(-6.907755) * Float32(0.0432) / rt)))
            var fdn_damp = max(Float32(0.14), min(Float32(0.75), Float32(0.60) - rt * Float32(0.09)))
            _ = srv.set_room_probe(3, fdn_fb, fdn_damp, self.wet_mix, rt)
            _ = srv.set_convolver_enabled(self.wet_mix > Float32(0.01), self.wet_mix, 3)
            var weather = BiomeWeatherState()
            weather.wind_speed_mps = self.wind * Float32(25.0)
            weather.rain_intensity = self.rain
            weather.foliage_density = self.biome_blend
            weather.wetness = min(Float32(1.0), self.rain * Float32(0.85))
            _ = srv.set_biome_weather(weather, enabled=True, gain=self.bus_gains[BUS_AMBIENCE])
            self.dirty_audio_sync = False

        # Pull live RT telemetry mirror (8-band FFT, LUFS, true peak, centroid, per-bus peak/RMS)
        var tel = srv.reactive_telemetry()
        if tel.cycle_phase > Float32(0.0) or tel.bpm_phase > Float32(0.0):
            self.cycle_phase = tel.cycle_phase
            self.beat_phase = tel.bpm_phase
        if tel.momentary_lufs > Float32(-99.0):
            self.last_report.momentary_lufs = tel.momentary_lufs
            self.last_report.integrated_lufs = tel.integrated_lufs
        if tel.true_peak_dbtp > Float32(-99.0):
            self.last_report.true_peak_dbtp = tel.true_peak_dbtp
        if tel.spectral_centroid_hz > Float32(0.0):
            self.last_report.spectral_centroid_hz = tel.spectral_centroid_hz
        var any_band = False
        for bi in range(AUDIO_SPECTRUM_BANDS):
            if tel.band_energies[bi] > Float32(1.0e-5):
                any_band = True
                break
        if any_band:
            for bi in range(AUDIO_SPECTRUM_BANDS):
                self.last_report.band_energies[bi] = tel.band_energies[bi]
        for b in range(DEFAULT_BUS_COUNT):
            self.bus_peaks[b] = tel.bus_peaks[b]
            self.bus_rms_db[b] = tel.bus_rms_db[b]
        if tel.active_rt60_sec > Float32(0.01) and (not self.dirty_audio_sync) and (not self.user_rt60_override):
            self.room_rt60_sec = tel.active_rt60_sec


@always_inline
def linear_gain_to_db(gain: Float32) -> Float32:
    if not isfinite(gain) or gain <= Float32(1.0e-4):
        return Float32(-60.0)
    return max(Float32(-60.0), min(Float32(6.0), Float32(20.0 * log10(Float64(gain)))))


@always_inline
def db_to_linear_gain(db: Float32) -> Float32:
    if not isfinite(db) or db <= Float32(-59.5):
        return Float32(0.0)
    return exp(max(Float32(-60.0), min(Float32(6.0), db)) * Float32(0.11512925465))


@always_inline
def gain_to_fader_norm(gain: Float32) -> Float32:
    """Maps linear gain `[0..2.0]` logarithmically into normalized fader position `[0..1]` (`-60..+6 dB`)."""
    var db = linear_gain_to_db(gain)
    return max(Float32(0.0), min(Float32(1.0), (db + Float32(60.0)) / Float32(66.0)))


@always_inline
def fader_norm_to_gain(u: Float32) -> Float32:
    """Maps normalized fader position `[0..1]` logarithmically onto linear gain (`-60..+6 dB`)."""
    var uc = max(Float32(0.0), min(Float32(1.0), u))
    if uc <= Float32(0.005):
        return Float32(0.0)
    return db_to_linear_gain(Float32(-60.0) + uc * Float32(66.0))


def _bus_label(idx: Int) -> String:
    if idx == BUS_MASTER: return "Master"
    if idx == BUS_SFX: return "SFX"
    if idx == BUS_MUSIC: return "Music"
    if idx == BUS_VOICE: return "Voice"
    if idx == BUS_AMBIENCE: return "Ambience"
    if idx == BUS_UI: return "UI"
    return "Bus"


@no_inline
def draw_audio_deck_panel(
    mut ui: UiContext,
    mut state: AudioDeckPanelState,
    rect: RectF,
    theme: StudioTheme,
) -> AudioDeckAction:
    """Renders docked `PANEL_AUDIO_DECK` (Cycles Deck, Soundscape Mixer, Foley/FOA) via `UiDrawList`."""
    var act = AudioDeckAction(AUDIO_ACT_NONE)
    if rect.w < Float32(40.0) or rect.h < Float32(40.0):
        return act^

    var font_slot = ui.font_slot
    var mx = ui.mouse_x
    var my = ui.mouse_y
    var click = ui.mouse_pressed_l and (not ui._blocked_by_modal())
    var down = ui.mouse_down_l and (not ui._blocked_by_modal())

    var pad = Float32(8.0)
    var x0 = rect.x + pad
    var y = rect.y + pad
    var w = max(Float32(120.0), rect.w - pad * Float32(2.0))

    if state.active_tab == AUDIO_TAB_CYCLES:
        _ = state.step_grid.sync_from_cycles_code(state.cycles_code)

    # Top bar: Tabs + variable step-count chip + live Beat Phase Ring + BS.1770 LUFS badge
    var hdr_h = Float32(24.0)
    var tab_names = [String("Cycles"), String("Mixer"), String("Foley/FOA")]
    var tx = x0
    for ti in range(3):
        var tw = Float32(62.0) if ti < 2 else Float32(74.0)
        var sel = state.active_tab == ti
        var hov = _ad_hit(mx, my, tx, y, tw, hdr_h)
        ui.draw_list.add_rect_styled(
            tx, y, tw, hdr_h,
            theme.accent_soft if sel else (theme.l3_hover if hov else theme.l2_card),
            theme.accent_primary if sel else theme.border_subtle,
            Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
        )
        _ad_draw_text(
            ui.draw_list, font_slot, ui.font, tab_names[ti],
            tx + Float32(8.0), y + Float32(5.0), Float32(11.0),
            theme.accent_primary if sel else theme.text_primary,
        )
        if click and hov:
            state.active_tab = ti
        tx += tw + Float32(4.0)

    if state.active_tab == AUDIO_TAB_CYCLES:
        var step_chip_w = Float32(44.0)
        if tx + step_chip_w + Float32(26.0) <= x0 + w:
            var schov = _ad_hit(mx, my, tx, y, step_chip_w, hdr_h)
            ui.draw_list.add_rect_styled(
                tx, y, step_chip_w, hdr_h,
                theme.l3_hover if schov else theme.l2_card,
                theme.border_strong if schov else theme.border_subtle,
                Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
            )
            _ad_draw_text(
                ui.draw_list, font_slot, ui.font, String(state.step_grid.num_steps) + "st",
                tx + Float32(8.0), y + Float32(5.0), Float32(10.0), theme.text_primary,
            )
            if click and schov:
                state.step_grid.cycle_num_steps()
                _ = state.step_grid.sync_from_cycles_code(state.cycles_code)

    # Beat/Cycle Phase Ring + LUFS readout on right side of header
    var ring_cx = x0 + w - Float32(14.0)
    var ring_cy = y + hdr_h * Float32(0.5)
    ui.draw_list.add_progress_ring(
        ring_cx, ring_cy, Float32(9.0), Float32(2.2),
        state.beat_phase,
        theme.accent_primary,
        rgba8_with_alpha(theme.text_muted, 65),
    )
    var lufs_s = _ad_fmt_1dp(state.last_report.integrated_lufs) + " LUFS"
    var lufs_col = theme.status_danger if state.last_report.has_clipping() else theme.status_ok
    if w > Float32(340.0):
        _ad_draw_text(ui.draw_list, font_slot, ui.font, lufs_s, x0 + w - Float32(102.0), y + Float32(5.0), Float32(10.5), lufs_col)

    y += hdr_h + Float32(8.0)

    if state.active_tab == AUDIO_TAB_CYCLES:
        # Live-editable multi-track Cycles Pattern editor backed by multiline `ui.text_area`
        # (newlines via Enter, Up/Down line navigation, clipboard Ctrl+C/V/X/A, cursor rendering).
        # Never fires `transition_cycles_stem` mid-keystroke; evaluates on Ctrl+Enter / Eval Cycles.
        var inp_h = Float32(58.0) if rect.h >= Float32(280.0) else Float32(42.0)
        if len(ui.box_stack) > 0:
            var top_i = len(ui.box_stack) - 1
            var saved_cx = ui.box_stack[top_i].cursor_x
            var saved_cy = ui.box_stack[top_i].cursor_y
            ui.box_stack[top_i].cursor_x = x0
            ui.box_stack[top_i].cursor_y = y
            var edited = ui.text_area(
                "audio_cycles_code",
                state.cycles_code,
                w,
                inp_h,
                "(click to type multi-track Cycles pattern; Ctrl+Enter to eval)",
            )
            ui.box_stack[top_i].cursor_x = saved_cx
            ui.box_stack[top_i].cursor_y = saved_cy
            if edited:
                state.cycles_code_dirty = True
                state.code_cursor = state.cycles_code.byte_length()
        var wid_code = ui.widget_id("audio_cycles_code")
        state.code_editing = (not ui._blocked_by_modal()) and (ui.focused_id == wid_code)
        if state.code_editing and ui.key_ctrl and ui.key_enter_pressed:
            act.kind = AUDIO_ACT_EVAL_CYCLES
            act.cycles_code = state.cycles_code

        y += inp_h + Float32(3.0)
        var status_line = (
            ("MODIFIED (Ctrl+Enter to eval) · " if state.cycles_code_dirty else ("EDIT · " if state.code_editing else "OK · "))
            + "BPM " + _ad_fmt_1dp(state.bpm) + " · Tracks " + String(state.track_count)
            + " · " + String(state.step_grid.num_steps) + " steps · Eval #" + String(state.eval_count)
            if state.last_parse_ok
            else ("ERR: " + state.last_error)
        )
        _ad_draw_text(
            ui.draw_list, font_slot, ui.font, status_line,
            x0 + Float32(4.0), y, Float32(9.5),
            theme.status_warn if state.cycles_code_dirty else (theme.text_secondary if state.last_parse_ok else theme.status_danger),
        )
        y += Float32(15.0)

        # Live Scrollable Per-Stem `CycleProgram.tracks` Onset Grid with step sound badges (`#063`)
        var total_lanes = max(1, max(len(state.track_names), len(state.step_grid.track_names)))
        var max_vis_lanes = max(1, min(4, state.track_visible_count))
        var max_track_scroll = max(0, total_lanes - max_vis_lanes)
        state.track_scroll_offset = max(0, min(max_track_scroll, state.track_scroll_offset))
        var vis_lanes = min(max_vis_lanes, total_lanes - state.track_scroll_offset)
        var any_track_solo = False
        for li in range(min(len(state.track_names), len(state.track_solo))):
            if state.track_solo[li]:
                any_track_solo = True
                break
        if total_lanes > max_vis_lanes:
            var sc_h = Float32(15.0)
            var nav_bw = Float32(18.0)
            var can_up = state.track_scroll_offset > 0
            var can_dn = state.track_scroll_offset + vis_lanes < total_lanes
            var rng_txt = (
                "Tracks "
                + String(state.track_scroll_offset + 1)
                + "-"
                + String(state.track_scroll_offset + vis_lanes)
                + "/"
                + String(total_lanes)
            )
            _ad_draw_text(ui.draw_list, font_slot, ui.font, rng_txt, x0 + Float32(2.0), y + Float32(2.0), Float32(8.5), theme.text_secondary)
            var dn_x = x0 + w - nav_bw
            var up_x = dn_x - nav_bw - Float32(3.0)
            var up_hov = _ad_hit(mx, my, up_x, y, nav_bw, sc_h)
            var dn_hov = _ad_hit(mx, my, dn_x, y, nav_bw, sc_h)
            ui.draw_list.add_rect_styled(
                up_x, y, nav_bw, sc_h,
                theme.l3_hover if (can_up and up_hov) else theme.l2_card,
                theme.accent_primary if (can_up and up_hov) else theme.border_subtle,
                Float32(2.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
            )
            _ad_draw_text(ui.draw_list, font_slot, ui.font, "^", up_x + Float32(5.0), y + Float32(2.0), Float32(8.5), theme.text_primary if can_up else theme.text_muted)
            ui.draw_list.add_rect_styled(
                dn_x, y, nav_bw, sc_h,
                theme.l3_hover if (can_dn and dn_hov) else theme.l2_card,
                theme.accent_primary if (can_dn and dn_hov) else theme.border_subtle,
                Float32(2.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
            )
            _ad_draw_text(ui.draw_list, font_slot, ui.font, "v", dn_x + Float32(5.0), y + Float32(2.0), Float32(8.5), theme.text_primary if can_dn else theme.text_muted)
            if click and can_up and up_hov:
                state.scroll_tracks(-1)
            if click and can_dn and dn_hov:
                state.scroll_tracks(1)
            y += sc_h + Float32(2.0)

        var grid_y0 = y
        var lane_h = Float32(16.0)
        var n_steps = max(4, state.step_grid.num_steps)
        var cur_step = Int(max(Float32(0.0), min(Float32(0.999), state.beat_phase)) * Float32(n_steps))
        var lbl_w = Float32(28.0)
        var btn_w = Float32(16.0)
        var grid_x = x0 + lbl_w + btn_w * Float32(2.0) + Float32(10.0)
        var grid_w = max(Float32(48.0), w - (grid_x - x0))
        var step_gap = Float32(3.0)
        var step_w = max(Float32(4.0), (grid_w - Float32(6.0) - step_gap * Float32(n_steps - 1)) / Float32(n_steps))
        for vi in range(vis_lanes):
            var li = state.track_scroll_offset + vi
            var tname = (
                state.step_grid.track_names[li]
                if li < len(state.step_grid.track_names)
                else (state.track_names[li] if li < len(state.track_names) else ("d" + String(li + 1)))
            )
            var is_muted = state.track_muted[li] if li < len(state.track_muted) else False
            var is_solo = state.track_solo[li] if li < len(state.track_solo) else False
            var lane_audible = (not is_muted) and ((not any_track_solo) or is_solo)
            _ad_draw_text(ui.draw_list, font_slot, ui.font, tname, x0 + Float32(2.0), y + Float32(2.5), Float32(9.0), theme.text_primary if lane_audible else theme.text_muted)
            var mx_btn = x0 + lbl_w + Float32(2.0)
            var sx_btn = mx_btn + btn_w + Float32(3.0)
            var m_hov = _ad_hit(mx, my, mx_btn, y + Float32(1.0), btn_w, lane_h - Float32(2.0))
            var s_hov = _ad_hit(mx, my, sx_btn, y + Float32(1.0), btn_w, lane_h - Float32(2.0))
            ui.draw_list.add_rect_styled(
                mx_btn, y + Float32(1.0), btn_w, lane_h - Float32(2.0),
                theme.status_danger if is_muted else (theme.l3_hover if m_hov else theme.l2_card),
                theme.border_subtle, Float32(2.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
            )
            _ad_draw_text(ui.draw_list, font_slot, ui.font, "M", mx_btn + Float32(4.0), y + Float32(2.5), Float32(8.5), theme.text_on_accent if is_muted else theme.text_secondary)
            ui.draw_list.add_rect_styled(
                sx_btn, y + Float32(1.0), btn_w, lane_h - Float32(2.0),
                theme.status_warn if is_solo else (theme.l3_hover if s_hov else theme.l2_card),
                theme.border_subtle, Float32(2.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
            )
            _ad_draw_text(ui.draw_list, font_slot, ui.font, "S", sx_btn + Float32(4.0), y + Float32(2.5), Float32(8.5), theme.text_on_accent if is_solo else theme.text_secondary)
            if click and m_hov and li < len(state.track_muted):
                state.track_muted[li] = not state.track_muted[li]
                state.dirty_audio_sync = True
                act.kind = AUDIO_ACT_MIXER_CHANGED
            if click and s_hov and li < len(state.track_solo):
                state.track_solo[li] = not state.track_solo[li]
                state.dirty_audio_sync = True
                act.kind = AUDIO_ACT_MIXER_CHANGED
            ui.draw_list.add_rect(grid_x, y, grid_w, lane_h, theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
            for si in range(n_steps):
                var sx = grid_x + Float32(3.0) + Float32(si) * (step_w + step_gap)
                var raw_onset = state.step_grid.has_step_onset(li, si)
                var step_muted = state.step_grid.is_step_muted(li, si)
                var step_added = state.step_grid.has_step_added(li, si)
                var has_onset = (raw_onset and (not step_muted)) or step_added
                var is_playhead = si == cur_step
                var hov = _ad_hit(mx, my, sx, y, step_w, lane_h)
                if click and hov:
                    if state.toggle_step(li, si):
                        step_muted = state.step_grid.is_step_muted(li, si)
                        step_added = state.step_grid.has_step_added(li, si)
                        has_onset = (raw_onset and (not step_muted)) or step_added
                        act.kind = AUDIO_ACT_MIXER_CHANGED
                var scol: UInt32
                if raw_onset and step_muted:
                    scol = rgba8_with_alpha(theme.status_danger, 120)
                elif step_added and is_playhead:
                    scol = theme.status_ok if lane_audible else theme.text_muted
                elif step_added:
                    scol = rgba8_with_alpha(theme.status_ok, 185) if lane_audible else theme.l3_raised
                elif is_playhead and has_onset:
                    scol = theme.accent_primary if lane_audible else theme.text_muted
                elif has_onset:
                    scol = theme.accent_soft if lane_audible else theme.l3_raised
                elif is_playhead:
                    scol = theme.l3_hover
                elif hov:
                    scol = theme.l3_raised
                else:
                    scol = theme.l2_card
                ui.draw_list.add_rect(sx, y + Float32(3.0), step_w, lane_h - Float32(6.0), scol, Float32(2.0))
                if step_w >= Float32(14.0) and (raw_onset or step_added):
                    var badge_chars = 3 if step_w >= Float32(24.0) else 2
                    var badge = state.step_grid.step_sound_badge(li, si, badge_chars)
                    if badge.byte_length() > 0:
                        var bcol = (
                            theme.text_muted
                            if (raw_onset and step_muted)
                            else (theme.text_on_accent if (is_playhead or step_added) else theme.text_primary)
                        )
                        _ad_draw_text(
                            ui.draw_list, font_slot, ui.font, badge,
                            sx + Float32(2.0), y + Float32(3.0), Float32(7.5), bcol,
                        )
            y += lane_h + Float32(3.0)
        if total_lanes > max_vis_lanes and abs(ui.mouse_wheel) > Float32(0.01) and _ad_hit(mx, my, x0, grid_y0, w, max(lane_h, y - grid_y0)):
            state.scroll_tracks(-1 if ui.mouse_wheel > Float32(0.0) else 1)
        y += Float32(3.0)

    if state.active_tab == AUDIO_TAB_CYCLES:
        ref dl = ui.draw_list

        # Preset chips + Eval + Analyze buttons
        var presets = [
            String('d1 $ s "bd sn hh*4" # gain 0.85'),
            String('d1 $ s "bd ~ bd sn" # gain 0.80'),
            String('d1 $ s "pad*2" # n "0 3 7 10" # gain 0.55'),
        ]
        var preset_labels = [String("Groove"), String("Pulse"), String("Ambient")]
        var bx = x0
        for pi in range(3):
            var pw = Float32(58.0)
            var phov = _ad_hit(mx, my, bx, y, pw, Float32(22.0))
            dl.add_rect_styled(
                bx, y, pw, Float32(22.0),
                theme.l3_hover if phov else theme.l2_card,
                theme.border_strong if phov else theme.border_subtle,
                Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
            )
            _ad_draw_text(dl, font_slot, ui.font, preset_labels[pi], bx + Float32(7.0), y + Float32(5.0), Float32(10.0), theme.text_primary)
            if click and phov:
                state.cycles_code = presets[pi]
                act.kind = AUDIO_ACT_EVAL_CYCLES
                act.cycles_code = presets[pi]
            bx += pw + Float32(4.0)

        var ev_w = Float32(86.0)
        var ev_hov = _ad_hit(mx, my, bx, y, ev_w, Float32(22.0))
        dl.add_rect_styled(
            bx, y, ev_w, Float32(22.0),
            theme.accent_primary if ev_hov else theme.accent_soft,
            theme.accent_primary,
            Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        _ad_draw_text(
            dl, font_slot, ui.font, "Eval Cycles",
            bx + Float32(10.0), y + Float32(5.0), Float32(10.0),
            theme.text_on_accent if ev_hov else theme.accent_primary,
        )
        if click and ev_hov:
            act.kind = AUDIO_ACT_EVAL_CYCLES
            act.cycles_code = state.cycles_code
        bx += ev_w + Float32(4.0)

        if bx + Float32(76.0) <= x0 + w:
            var an_w = Float32(76.0)
            var an_hov = _ad_hit(mx, my, bx, y, an_w, Float32(22.0))
            dl.add_rect_styled(
                bx, y, an_w, Float32(22.0),
                theme.l3_hover if an_hov else theme.l2_card,
                theme.border_subtle,
                Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
            )
            _ad_draw_text(dl, font_slot, ui.font, "Analyze", bx + Float32(12.0), y + Float32(5.0), Float32(10.0), theme.text_primary)
            if click and an_hov:
                act.kind = AUDIO_ACT_INSPECT_SPECTRUM
        y += Float32(28.0)

        # Interactive Transport + BPM / Swing / Cutoff controls row
        var play_w = Float32(48.0)
        var play_hov = _ad_hit(mx, my, x0, y, play_w, Float32(18.0))
        dl.add_rect_styled(
            x0, y, play_w, Float32(18.0),
            theme.status_ok if state.is_playing else (theme.l3_hover if play_hov else theme.l2_card),
            theme.border_subtle, Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        _ad_draw_text(
            dl, font_slot, ui.font,
            "Pause" if state.is_playing else "Play",
            x0 + Float32(7.0), y + Float32(3.0), Float32(9.5),
            theme.text_on_accent if state.is_playing else theme.text_primary,
        )
        if click and play_hov:
            state.is_playing = not state.is_playing
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED

        var ctrl_x = x0 + play_w + Float32(6.0)
        var ctrl_w = max(Float32(40.0), (w - play_w - Float32(18.0)) / Float32(3.0))
        # BPM slider (60..200)
        var bpm_u = max(Float32(0.0), min(Float32(1.0), (state.bpm - Float32(60.0)) / Float32(140.0)))
        dl.add_rect(ctrl_x, y, ctrl_w, Float32(18.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        dl.add_rect(ctrl_x + Float32(1.0), y + Float32(1.0), max(Float32(2.0), (ctrl_w - Float32(2.0)) * bpm_u), Float32(16.0), theme.accent_soft, Float32(2.0))
        _ad_draw_text(dl, font_slot, ui.font, "BPM:" + _ad_fmt_1dp(state.bpm), ctrl_x + Float32(4.0), y + Float32(3.0), Float32(9.0), theme.text_primary)
        if down and _ad_hit(mx, my, ctrl_x, y, ctrl_w, Float32(18.0)):
            var u = max(Float32(0.0), min(Float32(1.0), (mx - ctrl_x) / max(Float32(1.0), ctrl_w)))
            state.bpm = Float32(60.0) + u * Float32(140.0)
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED

        # Swing slider (0..0.5)
        var sw_x = ctrl_x + ctrl_w + Float32(6.0)
        var sw_u = max(Float32(0.0), min(Float32(1.0), state.swing * Float32(2.0)))
        dl.add_rect(sw_x, y, ctrl_w, Float32(18.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        dl.add_rect(sw_x + Float32(1.0), y + Float32(1.0), max(Float32(2.0), (ctrl_w - Float32(2.0)) * sw_u), Float32(16.0), theme.accent_soft, Float32(2.0))
        _ad_draw_text(dl, font_slot, ui.font, "Swg:" + _ad_fmt_2dp(state.swing), sw_x + Float32(4.0), y + Float32(3.0), Float32(9.0), theme.text_primary)
        if down and _ad_hit(mx, my, sw_x, y, ctrl_w, Float32(18.0)):
            var u = max(Float32(0.0), min(Float32(1.0), (mx - sw_x) / max(Float32(1.0), ctrl_w)))
            state.swing = u * Float32(0.5)
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED

        # Cutoff slider (0.1..2.0)
        var ct_x = sw_x + ctrl_w + Float32(6.0)
        var ct_u = max(Float32(0.0), min(Float32(1.0), (state.cutoff_scale - Float32(0.1)) / Float32(1.9)))
        dl.add_rect(ct_x, y, ctrl_w, Float32(18.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        dl.add_rect(ct_x + Float32(1.0), y + Float32(1.0), max(Float32(2.0), (ctrl_w - Float32(2.0)) * ct_u), Float32(16.0), theme.accent_soft, Float32(2.0))
        _ad_draw_text(dl, font_slot, ui.font, "Cut:" + _ad_fmt_2dp(state.cutoff_scale), ct_x + Float32(4.0), y + Float32(3.0), Float32(9.0), theme.text_primary)
        if down and _ad_hit(mx, my, ct_x, y, ctrl_w, Float32(18.0)):
            var u = max(Float32(0.0), min(Float32(1.0), (mx - ct_x) / max(Float32(1.0), ctrl_w)))
            state.cutoff_scale = Float32(0.1) + u * Float32(1.9)
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED
        y += Float32(22.0)

        # Live 8-band FFT Spectrum Bars
        var spec_h = max(Float32(36.0), min(Float32(74.0), rect.bottom() - y - Float32(42.0)))
        dl.add_rect(x0, y, w, spec_h, theme.l0_canvas, Float32(4.0), Float32(1.0), theme.border_subtle)
        var bar_gap = Float32(4.0)
        var bar_w = max(Float32(8.0), (w - Float32(12.0) - bar_gap * Float32(AUDIO_SPECTRUM_BANDS - 1)) / Float32(AUDIO_SPECTRUM_BANDS))
        for bi in range(AUDIO_SPECTRUM_BANDS):
            var lv = max(Float32(0.04), min(Float32(1.0), state.last_report.band_energies[bi]))
            var bh = max(Float32(3.0), (spec_h - Float32(14.0)) * lv)
            var b_x = x0 + Float32(6.0) + Float32(bi) * (bar_w + bar_gap)
            var b_y = y + spec_h - Float32(6.0) - bh
            var b_col = theme.accent_primary if bi < 3 else (theme.status_ok if bi < 6 else theme.status_warn)
            dl.add_rect(b_x, b_y, bar_w, bh, b_col, Float32(2.0))
        y += spec_h + Float32(6.0)

        # BS.1770 LUFS Meter Bar + Peak/Clipping diagnostics
        var meter_h = Float32(16.0)
        dl.add_rect(x0, y, w, meter_h, theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        var lufs_norm = max(Float32(0.0), min(Float32(1.0), (state.last_report.integrated_lufs + Float32(60.0)) / Float32(60.0)))
        dl.add_rect(x0 + Float32(1.0), y + Float32(1.0), max(Float32(2.0), (w - Float32(2.0)) * lufs_norm), meter_h - Float32(2.0), lufs_col, Float32(2.0))
        # -16 LUFS broadcast reference notch
        var tgt_x = x0 + w * (Float32(44.0) / Float32(60.0))
        dl.add_rect(tgt_x, y, Float32(2.0), meter_h, theme.text_primary)
        y += meter_h + Float32(4.0)
        var diag_txt = (
            "Mom: " + _ad_fmt_1dp(state.last_report.momentary_lufs)
            + " · Peak: " + _ad_fmt_1dp(state.last_report.true_peak_dbtp)
            + " dBTP · Centroid: " + _ad_fmt_1dp(state.last_report.spectral_centroid_hz)
            + " Hz · Clips: " + String(state.last_report.clipping_samples)
        )
        _ad_draw_text(dl, font_slot, ui.font, diag_txt, x0, y, Float32(9.5), theme.text_secondary)

    elif state.active_tab == AUDIO_TAB_MIXER:
        # Row 1: Mix Snapshot A/B Recall + `.flmix` Save/Load/Scan Toolbar (`#063`)
        var tb_h = Float32(20.0)
        var tbx = x0
        var cap_a_w = Float32(42.0)
        var cap_a_hov = _ad_hit(mx, my, tbx, y, cap_a_w, tb_h)
        ui.draw_list.add_rect_styled(
            tbx, y, cap_a_w, tb_h,
            theme.l3_hover if cap_a_hov else theme.l2_card,
            theme.border_strong if cap_a_hov else theme.border_subtle,
            Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        _ad_draw_text(ui.draw_list, font_slot, ui.font, "Set A", tbx + Float32(6.0), y + Float32(4.0), Float32(9.0), theme.text_primary)
        if click and cap_a_hov:
            state.capture_snapshot_a()
        tbx += cap_a_w + Float32(3.0)

        var cap_b_w = Float32(42.0)
        var cap_b_hov = _ad_hit(mx, my, tbx, y, cap_b_w, tb_h)
        ui.draw_list.add_rect_styled(
            tbx, y, cap_b_w, tb_h,
            theme.l3_hover if cap_b_hov else theme.l2_card,
            theme.border_strong if cap_b_hov else theme.border_subtle,
            Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        _ad_draw_text(ui.draw_list, font_slot, ui.font, "Set B", tbx + Float32(6.0), y + Float32(4.0), Float32(9.0), theme.text_primary)
        if click and cap_b_hov:
            state.capture_snapshot_b()
        tbx += cap_b_w + Float32(4.0)

        var ab_w = Float32(42.0)
        var ab_lbl = "A/B:A" if state.active_snapshot == 1 else ("A/B:B" if state.active_snapshot == 2 else "A/B")
        var ab_hov = _ad_hit(mx, my, tbx, y, ab_w, tb_h)
        var ab_on = state.active_snapshot == 1 or state.active_snapshot == 2
        ui.draw_list.add_rect_styled(
            tbx, y, ab_w, tb_h,
            theme.accent_soft if ab_on else (theme.l3_hover if ab_hov else theme.l2_card),
            theme.accent_primary if ab_on else theme.border_subtle,
            Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        _ad_draw_text(ui.draw_list, font_slot, ui.font, ab_lbl, tbx + Float32(5.0), y + Float32(4.0), Float32(9.0), theme.accent_primary if ab_on else theme.text_primary)
        if click and ab_hov:
            if state.toggle_ab_snapshot():
                act.kind = AUDIO_ACT_RECALL_SNAPSHOT
        tbx += ab_w + Float32(6.0)

        var sv_w = Float32(68.0)
        var sv_hov = _ad_hit(mx, my, tbx, y, sv_w, tb_h)
        ui.draw_list.add_rect_styled(
            tbx, y, sv_w, tb_h,
            theme.l3_hover if sv_hov else theme.l2_card,
            theme.border_strong if sv_hov else theme.border_subtle,
            Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        _ad_draw_text(ui.draw_list, font_slot, ui.font, "Save .flmix", tbx + Float32(5.0), y + Float32(4.0), Float32(9.0), theme.text_primary)
        if click and sv_hov:
            var target_p = _ad_resolve_flmix_path(state.preset_name) if state.preset_name.byte_length() > 0 else state.flmix_path
            state.flmix_path = target_p
            act.kind = AUDIO_ACT_SAVE_FLMIX
            act.file_path = target_p
        tbx += sv_w + Float32(4.0)

        var ld_w = Float32(68.0)
        var ld_hov = _ad_hit(mx, my, tbx, y, ld_w, tb_h)
        ui.draw_list.add_rect_styled(
            tbx, y, ld_w, tb_h,
            theme.l3_hover if ld_hov else theme.l2_card,
            theme.border_strong if ld_hov else theme.border_subtle,
            Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        _ad_draw_text(ui.draw_list, font_slot, ui.font, "Load .flmix", tbx + Float32(5.0), y + Float32(4.0), Float32(9.0), theme.text_primary)
        if click and ld_hov:
            var load_p = state.flmix_path if state.flmix_path.byte_length() > 0 else _ad_resolve_flmix_path(state.preset_name)
            act.kind = AUDIO_ACT_LOAD_FLMIX
            act.file_path = load_p
        tbx += ld_w + Float32(4.0)

        var sc_w = Float32(42.0)
        if tbx + sc_w <= x0 + w:
            var sc_hov = _ad_hit(mx, my, tbx, y, sc_w, tb_h)
            ui.draw_list.add_rect_styled(
                tbx, y, sc_w, tb_h,
                theme.l3_hover if sc_hov else theme.l2_card,
                theme.border_strong if sc_hov else theme.border_subtle,
                Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
            )
            _ad_draw_text(ui.draw_list, font_slot, ui.font, "Scan", tbx + Float32(8.0), y + Float32(4.0), Float32(9.0), theme.text_primary)
            if click and sc_hov:
                act.kind = AUDIO_ACT_SCAN_FLMIX
        y += tb_h + Float32(4.0)

        # Row 2: Named `.flmix` Preset Name / Path `ui.text_input` Bar (replaces hardcoded path `#063`)
        var inp_row_h = max(Float32(22.0), ui.theme.row_height + Float32(4.0))
        var badge_w = Float32(62.0)
        var name_w = max(Float32(96.0), w - badge_w - Float32(6.0))
        if len(ui.box_stack) > 0:
            var top_i = len(ui.box_stack) - 1
            var saved_cx = ui.box_stack[top_i].cursor_x
            var saved_cy = ui.box_stack[top_i].cursor_y
            ui.box_stack[top_i].cursor_x = x0
            ui.box_stack[top_i].cursor_y = y
            var name_buf = state.preset_name
            var name_edited = ui.text_input(
                "audio_flmix_preset_name",
                name_buf,
                name_w,
                "preset name or path.flmix",
            )
            ui.box_stack[top_i].cursor_x = saved_cx
            ui.box_stack[top_i].cursor_y = saved_cy
            if name_edited:
                state.set_preset_name(name_buf)
        else:
            ui.draw_list.add_rect(x0, y, name_w, inp_row_h, theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
            _ad_draw_text(ui.draw_list, font_slot, ui.font, state.preset_name, x0 + Float32(5.0), y + Float32(4.0), Float32(9.5), theme.text_primary)
        var badge_x = x0 + name_w + Float32(6.0)
        ui.draw_list.add_rect(badge_x, y, badge_w, inp_row_h, theme.l2_card, Float32(3.0), Float32(1.0), theme.border_subtle)
        _ad_draw_text(
            ui.draw_list, font_slot, ui.font,
            String(len(state.preset_paths)) + " .flmix",
            badge_x + Float32(6.0), y + Float32(5.0), Float32(8.5), theme.text_secondary,
        )
        y += inp_row_h + Float32(4.0)

        ref dl = ui.draw_list

        # Row 3: Wrapped & Scrollable Multi-Slot `.flmix` Preset Browser (reaches >8 presets, `#063`)
        var n_presets = len(state.preset_paths)
        if n_presets > 0:
            var slot_h = Float32(18.0)
            var slot_gap = Float32(4.0)
            var row_gap = Float32(3.0)
            var max_rows = 3 if (rect.bottom() - y > Float32(280.0)) else 2
            state.preset_scroll_offset = max(0, min(n_presets - 1, state.preset_scroll_offset))
            # Check whether all presets fit in `max_rows` rows without paging buttons
            var probe_x = x0
            var probe_row = 0
            var fits_without_scroll = state.preset_scroll_offset == 0
            if fits_without_scroll:
                for pi in range(n_presets):
                    var plbl0 = _ad_preset_label(state.preset_paths[pi])
                    var p_len = min(14, plbl0.byte_length())
                    var sw0 = max(Float32(44.0), min(Float32(108.0), Float32(p_len) * Float32(6.2) + Float32(14.0)))
                    if probe_x + sw0 > x0 + w and probe_x > x0:
                        probe_row += 1
                        probe_x = x0
                        if probe_row >= max_rows:
                            fits_without_scroll = False
                            break
                    probe_x += sw0 + slot_gap
            var show_nav = not fits_without_scroll
            var nav_w = Float32(18.0) if show_nav else Float32(0.0)
            var strip_x0 = x0 + (nav_w + Float32(4.0) if show_nav else Float32(0.0))
            var strip_x1 = x0 + w - (nav_w + Float32(4.0) if show_nav else Float32(0.0))
            if strip_x1 < strip_x0 + Float32(48.0):
                strip_x1 = strip_x0 + Float32(48.0)
            var strip_y0 = y
            var sx = strip_x0
            var sy = strip_y0
            var cur_row = 0
            var rendered = 0
            var start_idx = state.preset_scroll_offset
            for pi in range(start_idx, n_presets):
                var plbl = _ad_preset_label(state.preset_paths[pi])
                if plbl.byte_length() > 14:
                    var plbl_short = String(plbl[byte = 0:14])
                    plbl = plbl_short^
                var sw = max(Float32(44.0), min(Float32(108.0), Float32(plbl.byte_length()) * Float32(6.2) + Float32(14.0)))
                if sx + sw > strip_x1 and sx > strip_x0:
                    cur_row += 1
                    if cur_row >= max_rows:
                        break
                    sx = strip_x0
                    sy += slot_h + row_gap
                var draw_w = min(sw, max(Float32(44.0), strip_x1 - sx))
                var is_sel = pi == state.selected_preset_idx
                var shov = _ad_hit(mx, my, sx, sy, draw_w, slot_h)
                dl.add_rect_styled(
                    sx, sy, draw_w, slot_h,
                    theme.accent_soft if is_sel else (theme.l3_hover if shov else theme.l2_card),
                    theme.accent_primary if is_sel else (theme.border_strong if shov else theme.border_subtle),
                    Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
                )
                _ad_draw_text(
                    dl, font_slot, ui.font, plbl,
                    sx + Float32(6.0), sy + Float32(3.0), Float32(8.5),
                    theme.accent_primary if is_sel else theme.text_primary,
                )
                if click and shov:
                    state.selected_preset_idx = pi
                    state.flmix_path = state.preset_paths[pi]
                    state.preset_name = _ad_preset_label(state.preset_paths[pi])
                    act.kind = AUDIO_ACT_LOAD_FLMIX
                    act.file_path = state.preset_paths[pi]
                sx += draw_w + slot_gap
                rendered += 1
            var rows_used = cur_row + 1
            var strip_h_total = Float32(rows_used) * slot_h + Float32(max(0, rows_used - 1)) * row_gap
            state.preset_page_size = max(1, rendered)
            state.preset_visible_end = start_idx + rendered
            if show_nav:
                var can_prev = start_idx > 0
                var can_next = start_idx + rendered < n_presets
                var prev_hov = _ad_hit(mx, my, x0, strip_y0, nav_w, strip_h_total)
                dl.add_rect_styled(
                    x0, strip_y0, nav_w, strip_h_total,
                    theme.l3_hover if (can_prev and prev_hov) else theme.l2_card,
                    theme.accent_primary if (can_prev and prev_hov) else theme.border_subtle,
                    Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
                )
                _ad_draw_text(
                    dl, font_slot, ui.font, "<",
                    x0 + Float32(5.0), strip_y0 + (strip_h_total - Float32(10.0)) * Float32(0.5), Float32(9.5),
                    theme.text_primary if can_prev else theme.text_muted,
                )
                if click and can_prev and prev_hov:
                    state.scroll_presets(-max(1, rendered))
                var next_x = x0 + w - nav_w
                var next_hov = _ad_hit(mx, my, next_x, strip_y0, nav_w, strip_h_total)
                dl.add_rect_styled(
                    next_x, strip_y0, nav_w, strip_h_total,
                    theme.l3_hover if (can_next and next_hov) else theme.l2_card,
                    theme.accent_primary if (can_next and next_hov) else theme.border_subtle,
                    Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
                )
                _ad_draw_text(
                    dl, font_slot, ui.font, ">",
                    next_x + Float32(5.0), strip_y0 + (strip_h_total - Float32(10.0)) * Float32(0.5), Float32(9.5),
                    theme.text_primary if can_next else theme.text_muted,
                )
                if click and can_next and next_hov:
                    state.scroll_presets(max(1, rendered))
                if abs(ui.mouse_wheel) > Float32(0.01) and _ad_hit(mx, my, x0, strip_y0, w, strip_h_total):
                    state.scroll_presets(-1 if ui.mouse_wheel > Float32(0.0) else 1)
            y = strip_y0 + strip_h_total + Float32(4.0)
        else:
            state.preset_scroll_offset = 0
            state.preset_visible_end = 0

        # 6-Bus Mixer Strips (logarithmic -60..+6 dB faders + per-bus live peak meter + dB readout)
        var strip_h = Float32(20.0)
        for b in range(DEFAULT_BUS_COUNT):
            if y + strip_h > rect.bottom() - Float32(68.0):
                break
            _ad_draw_text(dl, font_slot, ui.font, _bus_label(b), x0, y + Float32(3.0), Float32(10.5), theme.text_primary)
            var sl_x = x0 + Float32(66.0)
            var sl_w = max(Float32(56.0), w - Float32(188.0))
            var sl_y = y + Float32(5.0)
            var sl_h = Float32(10.0)
            dl.add_rect(sl_x, sl_y, sl_w, sl_h, theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
            var g_norm = gain_to_fader_norm(state.bus_gains[b])
            dl.add_rect(sl_x + Float32(1.0), sl_y + Float32(1.0), max(Float32(2.0), (sl_w - Float32(2.0)) * g_norm), sl_h - Float32(2.0), theme.text_muted if state.bus_muted[b] else theme.accent_primary, Float32(2.0))
            # Live per-bus dual RMS + peak meter strips along fader
            var rms_norm = max(Float32(0.0), min(Float32(1.0), (state.bus_rms_db[b] + Float32(60.0)) / Float32(60.0)))
            if rms_norm > Float32(0.01):
                dl.add_rect(sl_x + Float32(1.0), sl_y + Float32(1.0), (sl_w - Float32(2.0)) * rms_norm, Float32(2.0), theme.accent_soft, Float32(1.0))
            var pk_norm = max(Float32(0.0), min(Float32(1.0), state.bus_peaks[b]))
            if pk_norm > Float32(0.01):
                dl.add_rect(sl_x + Float32(1.0), sl_y + sl_h - Float32(3.0), (sl_w - Float32(2.0)) * pk_norm, Float32(2.0), theme.status_danger if pk_norm > Float32(0.95) else theme.status_ok, Float32(1.0))
            if down and _ad_hit(mx, my, sl_x, y, sl_w, strip_h):
                var u = max(Float32(0.0), min(Float32(1.0), (mx - sl_x) / max(Float32(1.0), sl_w)))
                state.bus_gains[b] = fader_norm_to_gain(u)
                state.dirty_audio_sync = True
                act.kind = AUDIO_ACT_MIXER_CHANGED

            var db_x = sl_x + sl_w + Float32(4.0)
            var db_s = _ad_fmt_1dp(linear_gain_to_db(state.bus_gains[b])) + "dB"
            _ad_draw_text(dl, font_slot, ui.font, db_s, db_x, y + Float32(4.0), Float32(8.5), theme.text_secondary)

            var m_x = db_x + Float32(44.0)
            var m_hov = _ad_hit(mx, my, m_x, y + Float32(1.0), Float32(28.0), Float32(18.0))
            dl.add_rect(m_x, y + Float32(1.0), Float32(28.0), Float32(18.0), theme.status_danger if state.bus_muted[b] else (theme.l3_hover if m_hov else theme.l2_card), Float32(3.0), Float32(1.0), theme.border_subtle)
            _ad_draw_text(dl, font_slot, ui.font, "M", m_x + Float32(9.0), y + Float32(4.0), Float32(9.5), theme.text_on_accent if state.bus_muted[b] else theme.text_secondary)
            if click and m_hov:
                state.bus_muted[b] = not state.bus_muted[b]
                state.dirty_audio_sync = True
                act.kind = AUDIO_ACT_MIXER_CHANGED

            var s_x = m_x + Float32(32.0)
            var s_hov = _ad_hit(mx, my, s_x, y + Float32(1.0), Float32(28.0), Float32(18.0))
            dl.add_rect(s_x, y + Float32(1.0), Float32(28.0), Float32(18.0), theme.status_warn if state.bus_solo[b] else (theme.l3_hover if s_hov else theme.l2_card), Float32(3.0), Float32(1.0), theme.border_subtle)
            _ad_draw_text(dl, font_slot, ui.font, "S", s_x + Float32(10.0), y + Float32(4.0), Float32(9.5), theme.text_on_accent if state.bus_solo[b] else theme.text_secondary)
            if click and s_hov:
                state.bus_solo[b] = not state.bus_solo[b]
                state.dirty_audio_sync = True
                act.kind = AUDIO_ACT_MIXER_CHANGED

            y += strip_h + Float32(2.0)

        y += Float32(4.0)
        # FOA mode toggle + Interactive Wind / Rain / Portal / RT60 / Wet sliders
        var foa_lbl = "FOA: Binaural" if state.foa_binaural else "FOA: Stereo"
        var foa_hov = _ad_hit(mx, my, x0, y, Float32(92.0), Float32(18.0))
        dl.add_rect(x0, y, Float32(92.0), Float32(18.0), theme.accent_soft if state.foa_binaural else theme.l2_card, Float32(4.0), Float32(1.0), theme.accent_primary if state.foa_binaural else theme.border_subtle)
        _ad_draw_text(dl, font_slot, ui.font, foa_lbl, x0 + Float32(6.0), y + Float32(3.0), Float32(9.0), theme.accent_primary if state.foa_binaural else theme.text_secondary)
        if click and foa_hov:
            state.foa_binaural = not state.foa_binaural
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED

        var env_w = max(Float32(32.0), (w - Float32(110.0)) / Float32(3.0))
        var ex1 = x0 + Float32(98.0)
        var ex2 = ex1 + env_w + Float32(6.0)
        var ex3 = ex2 + env_w + Float32(6.0)
        # Wind, Rain & Biome Blend sliders
        dl.add_rect(ex1, y, env_w, Float32(18.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        dl.add_rect(ex1 + Float32(1.0), y + Float32(1.0), (env_w - Float32(2.0)) * max(Float32(0.0), min(Float32(1.0), state.wind)), Float32(16.0), theme.accent_soft, Float32(2.0))
        _ad_draw_text(dl, font_slot, ui.font, "Wind:" + _ad_fmt_2dp(state.wind), ex1 + Float32(4.0), y + Float32(3.0), Float32(8.5), theme.text_primary)
        if down and _ad_hit(mx, my, ex1, y, env_w, Float32(18.0)):
            state.wind = max(Float32(0.0), min(Float32(1.0), (mx - ex1) / max(Float32(1.0), env_w)))
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED

        dl.add_rect(ex2, y, env_w, Float32(18.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        dl.add_rect(ex2 + Float32(1.0), y + Float32(1.0), (env_w - Float32(2.0)) * max(Float32(0.0), min(Float32(1.0), state.rain)), Float32(16.0), theme.accent_soft, Float32(2.0))
        _ad_draw_text(dl, font_slot, ui.font, "Rain:" + _ad_fmt_2dp(state.rain), ex2 + Float32(4.0), y + Float32(3.0), Float32(8.5), theme.text_primary)
        if down and _ad_hit(mx, my, ex2, y, env_w, Float32(18.0)):
            state.rain = max(Float32(0.0), min(Float32(1.0), (mx - ex2) / max(Float32(1.0), env_w)))
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED

        dl.add_rect(ex3, y, env_w, Float32(18.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        dl.add_rect(ex3 + Float32(1.0), y + Float32(1.0), (env_w - Float32(2.0)) * max(Float32(0.0), min(Float32(1.0), state.biome_blend)), Float32(16.0), theme.accent_soft, Float32(2.0))
        _ad_draw_text(dl, font_slot, ui.font, "Bio:" + _ad_fmt_2dp(state.biome_blend), ex3 + Float32(4.0), y + Float32(3.0), Float32(8.5), theme.text_primary)
        if down and _ad_hit(mx, my, ex3, y, env_w, Float32(18.0)):
            state.biome_blend = max(Float32(0.0), min(Float32(1.0), (mx - ex3) / max(Float32(1.0), env_w)))
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED

        y += Float32(22.0)
        var ac_w = max(Float32(40.0), (w - Float32(12.0)) / Float32(3.0))
        var ax0 = x0
        var ax1 = ax0 + ac_w + Float32(6.0)
        var ax2 = ax1 + ac_w + Float32(6.0)
        # Portal Openness (0..1), RT60 (0.1..4.0s), Wet Mix (0..1)
        dl.add_rect(ax0, y, ac_w, Float32(18.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        dl.add_rect(ax0 + Float32(1.0), y + Float32(1.0), (ac_w - Float32(2.0)) * max(Float32(0.0), min(Float32(1.0), state.portal_openness)), Float32(16.0), theme.accent_soft, Float32(2.0))
        _ad_draw_text(dl, font_slot, ui.font, "Port:" + _ad_fmt_2dp(state.portal_openness), ax0 + Float32(4.0), y + Float32(3.0), Float32(8.5), theme.text_primary)
        if down and _ad_hit(mx, my, ax0, y, ac_w, Float32(18.0)):
            state.portal_openness = max(Float32(0.0), min(Float32(1.0), (mx - ax0) / max(Float32(1.0), ac_w)))
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED

        var rt_u = max(Float32(0.0), min(Float32(1.0), (state.room_rt60_sec - Float32(0.1)) / Float32(3.9)))
        dl.add_rect(ax1, y, ac_w, Float32(18.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        dl.add_rect(ax1 + Float32(1.0), y + Float32(1.0), (ac_w - Float32(2.0)) * rt_u, Float32(16.0), theme.accent_soft, Float32(2.0))
        _ad_draw_text(dl, font_slot, ui.font, "RT60:" + _ad_fmt_2dp(state.room_rt60_sec), ax1 + Float32(4.0), y + Float32(3.0), Float32(8.5), theme.text_primary)
        if down and _ad_hit(mx, my, ax1, y, ac_w, Float32(18.0)):
            var u = max(Float32(0.0), min(Float32(1.0), (mx - ax1) / max(Float32(1.0), ac_w)))
            state.room_rt60_sec = Float32(0.1) + u * Float32(3.9)
            state.user_rt60_override = True
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED

        dl.add_rect(ax2, y, ac_w, Float32(18.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        dl.add_rect(ax2 + Float32(1.0), y + Float32(1.0), (ac_w - Float32(2.0)) * max(Float32(0.0), min(Float32(1.0), state.wet_mix)), Float32(16.0), theme.accent_soft, Float32(2.0))
        _ad_draw_text(dl, font_slot, ui.font, "Wet:" + _ad_fmt_2dp(state.wet_mix), ax2 + Float32(4.0), y + Float32(3.0), Float32(8.5), theme.text_primary)
        if down and _ad_hit(mx, my, ax2, y, ac_w, Float32(18.0)):
            state.wet_mix = max(Float32(0.0), min(Float32(1.0), (mx - ax2) / max(Float32(1.0), ac_w)))
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED

    else:
        ref dl = ui.draw_list
        # Tab 2: Modal Foley Audition Pads + Acoustic Portal Status
        var mats = [
            FOLEY_MAT_WOOD,
            FOLEY_MAT_STEEL,
            FOLEY_MAT_STONE,
            FOLEY_MAT_GLASS,
            FOLEY_MAT_CERAMIC,
            FOLEY_MAT_WATER,
        ]
        var mat_names = [
            String("Wood"),
            String("Steel"),
            String("Stone"),
            String("Glass"),
            String("Ceramic"),
            String("Water"),
        ]
        var cols = 3
        var gap = Float32(6.0)
        var pad_w = max(Float32(48.0), (w - gap * Float32(cols - 1)) / Float32(cols))
        var pad_h = Float32(30.0)
        for mi in range(len(mats)):
            var r_i = mi // cols
            var c_i = mi % cols
            var px = x0 + Float32(c_i) * (pad_w + gap)
            var py = y + Float32(r_i) * (pad_h + gap)
            var phov = _ad_hit(mx, my, px, py, pad_w, pad_h)
            var is_last = state.last_foley_material == mat_names[mi]
            dl.add_rect_styled(
                px, py, pad_w, pad_h,
                theme.accent_soft if is_last else (theme.l3_hover if phov else theme.l2_card),
                theme.accent_primary if is_last else theme.border_subtle,
                Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
            )
            _ad_draw_text(dl, font_slot, ui.font, mat_names[mi], px + Float32(8.0), py + Float32(8.0), Float32(10.5), theme.text_primary)
            if click and phov:
                state.last_foley_material = mat_names[mi]
                state.foley_audition_count += 1
                act.kind = AUDIO_ACT_AUDITION_FOLEY
                act.foley_material_id = mats[mi]

        y += Float32(2) * (pad_h + gap) + Float32(6.0)
        var portal_s = (
            "Portal Openness: " + _ad_fmt_2dp(state.portal_openness)
            + " · Sabine RT60: " + _ad_fmt_2dp(state.room_rt60_sec)
            + "s · Auditions: " + String(state.foley_audition_count)
        )
        _ad_draw_text(dl, font_slot, ui.font, portal_s, x0, y, Float32(10.0), theme.text_secondary)

    return act^
