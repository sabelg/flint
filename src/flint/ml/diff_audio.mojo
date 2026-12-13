"""MAX GPU Differentiable Modal + Filtered-Noise DDSP Sound Fitter (`flint.ml.diff_audio`).

Pure-Mojo 1.2 + MAX GPU batched multi-start inverse audio fitter inverting any target impact
or scrape waveform into a `<1 KB` 8-mode `ModalMaterialRecipe` JSON directly compatible with
`flint.audio.foley.ModalMaterialPreset` & `flint.audio.wasm_worklet`:
  - `AUDIO_GENOME_DIM = 40` continuous physical sound parameters:
    - Modal Impact Core (26 params): `f0`, 8 modal ratios `r_0..7`, 8 modal decays `tau_0..7`,
      8 modal gains `g_0..7`, exciter `hardness`.
    - Filtered-Noise DDSP Core (14 params): 8 log-spaced noise-band filter gains, attack/decay
      envelope, scrape center Hz, scrape Q, roughness, scrape gain.
  - Closed-form analytic damped-sinusoid frequency response `|H_modal(f)|` + 8-band DDSP
    filtered-noise spectral envelope + time-domain RMS envelope loss with exact analytic
    reverse-mode gradients on MAX GPU (`_diff_audio_grad_gpu_kernel` with 128-thread
    shared-memory reduction + `_diff_audio_adam_gpu_kernel`, ZERO `1x1` serial kernels!).
  - `<1 KB` compact JSON serialization (`ModalMaterialRecipe.to_json()` / `from_json()`) and
    direct conversion to `ModalMaterialPreset` (`foley.mojo`) and flat POD parameters for
    freestanding `wasm_worklet.mojo`.
"""

from std.collections import List
from std.math import abs, cos, exp, floor, isfinite, log, max, min, sin, sqrt
from std.memory import stack_allocation
from std.utils import StaticTuple
from max.gpu import barrier, block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu.memory import AddressSpace
from flint.assets.json import parse_json
from flint.audio.foley import (
    FOLEY_MAT_CERAMIC,
    FoleyMaterialAsset,
    ModalMaterialPreset,
    save_flfoley_file,
)
from flint.ml.gpu import FP, _dptr

# ---------------------------------------------------------------------------
# Genome Layout Constants (40 Continuous Physical Modal + DDSP Parameters)
# ---------------------------------------------------------------------------

comptime AUDIO_GENOME_DIM: Int = 40
comptime AUDIO_NUM_MODES: Int = 8
comptime AUDIO_NUM_NOISE_BANDS: Int = 8
comptime AUDIO_SPEC_BINS: Int = 256
comptime AUDIO_ENV_FRAMES: Int = 32
comptime _AUDIO_GPU_BLK: Int = 128
comptime _PI_F32: Float32 = 3.14159265
comptime _TWO_PI_F32: Float32 = 6.28318530

comptime AP_LOG_F0: Int = 0
comptime AP_RATIOS_BASE: Int = 1     # 1..8
comptime AP_LOG_TAU_BASE: Int = 9    # 9..16
comptime AP_GAINS_BASE: Int = 17     # 17..24
comptime AP_HARDNESS: Int = 25
comptime AP_NOISE_BASE: Int = 26     # 26..33
comptime AP_NOISE_ATK: Int = 34
comptime AP_NOISE_DEC: Int = 35
comptime AP_SCRAPE_HZ: Int = 36
comptime AP_SCRAPE_Q: Int = 37
comptime AP_SCRAPE_ROUGH: Int = 38
comptime AP_SCRAPE_GAIN: Int = 39


@always_inline
def _clamp(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if not isfinite(v):
        return lo
    return max(lo, min(hi, v))


@always_inline
def _audio_param_lo(k: Int) -> Float32:
    if k == AP_LOG_F0:
        return Float32(4.4)   # exp(4.4) ~ 81 Hz
    if k >= AP_RATIOS_BASE and k < AP_RATIOS_BASE + 8:
        var m = k - AP_RATIOS_BASE
        return Float32(0.95) if m == 0 else Float32(1.0 + Float32(m) * 0.35)
    if k >= AP_LOG_TAU_BASE and k < AP_LOG_TAU_BASE + 8:
        return Float32(-4.5)  # ~0.011 s
    if k >= AP_GAINS_BASE and k < AP_GAINS_BASE + 8:
        return Float32(0.01)
    if k == AP_HARDNESS:
        return Float32(0.05)
    if k >= AP_NOISE_BASE and k < AP_NOISE_BASE + 8:
        return Float32(0.0)
    if k == AP_NOISE_ATK:
        return Float32(0.001)
    if k == AP_NOISE_DEC:
        return Float32(0.015)
    if k == AP_SCRAPE_HZ:
        return Float32(300.0)
    if k == AP_SCRAPE_Q:
        return Float32(0.6)
    if k == AP_SCRAPE_ROUGH:
        return Float32(0.05)
    return Float32(0.0)


@always_inline
def _audio_param_hi(k: Int) -> Float32:
    if k == AP_LOG_F0:
        return Float32(7.6)   # exp(7.6) ~ 1998 Hz
    if k >= AP_RATIOS_BASE and k < AP_RATIOS_BASE + 8:
        var m = k - AP_RATIOS_BASE
        return Float32(1.05) if m == 0 else Float32(1.8 + Float32(m) * 1.05)
    if k >= AP_LOG_TAU_BASE and k < AP_LOG_TAU_BASE + 8:
        return Float32(0.4)   # ~1.49 s
    if k >= AP_GAINS_BASE and k < AP_GAINS_BASE + 8:
        return Float32(1.4)
    if k == AP_HARDNESS:
        return Float32(1.0)
    if k >= AP_NOISE_BASE and k < AP_NOISE_BASE + 8:
        return Float32(0.9)
    if k == AP_NOISE_ATK:
        return Float32(0.06)
    if k == AP_NOISE_DEC:
        return Float32(0.60)
    if k == AP_SCRAPE_HZ:
        return Float32(6000.0)
    if k == AP_SCRAPE_Q:
        return Float32(6.0)
    if k == AP_SCRAPE_ROUGH:
        return Float32(1.0)
    return Float32(1.0)


@always_inline
def _noise_band_center_hz(band: Int) -> Float32:
    # 8 log-spaced noise bands from 180 Hz to 11520 Hz
    if band == 0:
        return Float32(180.0)
    if band == 1:
        return Float32(360.0)
    if band == 2:
        return Float32(720.0)
    if band == 3:
        return Float32(1440.0)
    if band == 4:
        return Float32(2880.0)
    if band == 5:
        return Float32(4800.0)
    if band == 6:
        return Float32(7600.0)
    return Float32(11520.0)


# ---------------------------------------------------------------------------
# Target Waveform Analysis (Multi-Resolution Spectral + Envelope Extraction)
# ---------------------------------------------------------------------------

def extract_target_spectrum_and_envelope(
    waveform: List[Float32],
    sample_rate: Float32 = 48000.0,
) -> Tuple[List[Float32], List[Float32], List[Float32]]:
    """Extract `(bin_freqs_hz[256], target_log_mag[256], target_env[32])` from a mono waveform."""
    var n = len(waveform)
    var freqs = List[Float32](capacity=AUDIO_SPEC_BINS)
    var spec = List[Float32](capacity=AUDIO_SPEC_BINS)
    var env = List[Float32](capacity=AUDIO_ENV_FRAMES)

    # Log-spaced analysis frequencies from 80 Hz to 14000 Hz (captures both low modes & bright pings!)
    var log_f_min = log(Float32(80.0))
    var log_f_max = log(Float32(14000.0))
    var win_n = min(n, 2048)
    var inv_sr = Float32(1.0) / max(Float32(8000.0), sample_rate)
    var norm = Float32(2.0) / Float32(max(1, win_n))

    for b in range(AUDIO_SPEC_BINS):
        var t = Float32(b) / Float32(AUDIO_SPEC_BINS - 1)
        var f = exp(log_f_min + t * (log_f_max - log_f_min))
        freqs.append(f)
        var re: Float32 = 0.0
        var im: Float32 = 0.0
        var w_step = _TWO_PI_F32 * f * inv_sr
        for i in range(win_n):
            var w_hann = Float32(0.5) * (Float32(1.0) - cos(_TWO_PI_F32 * Float32(i) / Float32(max(1, win_n - 1))))
            var x = waveform[i] * w_hann
            var ang = w_step * Float32(i)
            re += x * cos(ang)
            im -= x * sin(ang)
        var mag = sqrt(re * re + im * im) * norm
        spec.append(log(Float32(1.0) + mag * Float32(24.0)))

    # Time-domain RMS envelope over 32 frames
    var hop = max(1, n // AUDIO_ENV_FRAMES)
    for fi in range(AUDIO_ENV_FRAMES):
        var s0 = fi * hop
        var s1 = min(n, s0 + hop)
        var sq: Float32 = 0.0
        for i in range(s0, s1):
            var v = waveform[i]
            sq += v * v
        var rms = sqrt(sq / Float32(max(1, s1 - s0)))
        env.append(rms)

    return (freqs^, spec^, env^)


# ---------------------------------------------------------------------------
# MAX GPU Batched Forward + Exact Analytic Backward + GPU Adam Kernels
# ---------------------------------------------------------------------------

def _diff_audio_grad_gpu_kernel(
    theta_batch: FP,   # [num_starts, AUDIO_GENOME_DIM]
    bin_freqs: FP,     # [AUDIO_SPEC_BINS]
    target_spec: FP,   # [AUDIO_SPEC_BINS]
    target_env: FP,    # [AUDIO_ENV_FRAMES]
    out_loss: FP,      # [num_starts]
    out_grad: FP,      # [num_starts, AUDIO_GENOME_DIM]
    num_starts: Int32,
    duration_sec: Float32,
):
    """Fused MAX GPU multi-start spectral + envelope forward & exact analytic backward (`grid_dim=ns, block_dim=128`)."""
    var s = Int(block_idx.x)
    if s >= Int(num_starts):
        return
    var tid = Int(thread_idx.x)
    var tptr = theta_batch.unsafe_offset(s * AUDIO_GENOME_DIM)

    var log_f0 = tptr.unsafe_offset(AP_LOG_F0).unsafe_load()
    var f0 = exp(_clamp(log_f0, Float32(4.4), Float32(7.6)))
    var hardness = _clamp(tptr.unsafe_offset(AP_HARDNESS).unsafe_load(), Float32(0.05), Float32(1.0))
    var n_atk = _clamp(tptr.unsafe_offset(AP_NOISE_ATK).unsafe_load(), Float32(0.001), Float32(0.06))
    var n_dec = _clamp(tptr.unsafe_offset(AP_NOISE_DEC).unsafe_load(), Float32(0.015), Float32(0.60))
    var scrape_hz = _clamp(tptr.unsafe_offset(AP_SCRAPE_HZ).unsafe_load(), Float32(300.0), Float32(6000.0))
    var scrape_q = _clamp(tptr.unsafe_offset(AP_SCRAPE_Q).unsafe_load(), Float32(0.6), Float32(6.0))
    var scrape_rough = _clamp(tptr.unsafe_offset(AP_SCRAPE_ROUGH).unsafe_load(), Float32(0.05), Float32(1.0))
    var scrape_g = _clamp(tptr.unsafe_offset(AP_SCRAPE_GAIN).unsafe_load(), Float32(0.0), Float32(1.0))

    var ratios = StaticTuple[Float32, 8](fill=Float32(1.0))
    var taus = StaticTuple[Float32, 8](fill=Float32(0.2))
    var gains = StaticTuple[Float32, 8](fill=Float32(0.5))
    var nbands = StaticTuple[Float32, 8](fill=Float32(0.05))
    for m in range(8):
        ratios[m] = tptr.unsafe_offset(AP_RATIOS_BASE + m).unsafe_load()
        taus[m] = exp(_clamp(tptr.unsafe_offset(AP_LOG_TAU_BASE + m).unsafe_load(), Float32(-4.5), Float32(0.4)))
        gains[m] = _clamp(tptr.unsafe_offset(AP_GAINS_BASE + m).unsafe_load(), Float32(0.01), Float32(1.4))
        nbands[m] = _clamp(tptr.unsafe_offset(AP_NOISE_BASE + m).unsafe_load(), Float32(0.0), Float32(0.9))

    var lg = StaticTuple[Float32, AUDIO_GENOME_DIM](fill=Float32(0.0))
    var local_loss: Float32 = 0.0
    var inv_bins = Float32(1.0) / Float32(AUDIO_SPEC_BINS)

    # 1. Analytical Spectral Magnitude Response over all 256 log-frequency bins
    var b = tid
    while b < AUDIO_SPEC_BINS:
        var f = bin_freqs.unsafe_offset(b).unsafe_load()
        var tgt = target_spec.unsafe_offset(b).unsafe_load()
        var exc = Float32(1.0) / (Float32(1.0) + (f / (Float32(1200.0) + hardness * Float32(9000.0))))
        var d_exc_dh = exc * exc * (f * Float32(9000.0)) / ((Float32(1200.0) + hardness * Float32(9000.0)) * (Float32(1200.0) + hardness * Float32(9000.0)))

        # Closed-form damped sinusoid power spectrum: sum_m g_m^2 * exc^2 / ((f - f_m)^2 + bw_m^2)
        var pwr: Float32 = 1.0e-6
        var m_contrib = StaticTuple[Float32, 8](fill=Float32(0.0))
        var m_df = StaticTuple[Float32, 8](fill=Float32(0.0))
        var m_inv_den = StaticTuple[Float32, 8](fill=Float32(0.0))
        var m_bw = StaticTuple[Float32, 8](fill=Float32(0.0))
        for m in range(8):
            var fm = f0 * ratios[m]
            var bw = Float32(1.0) / (_TWO_PI_F32 * taus[m]) + Float32(14.0)
            var df = f - fm
            var den = df * df + bw * bw
            var inv_d = Float32(1.0) / den
            var gm_eff = gains[m] * exc * bw
            var pm = gm_eff * gm_eff * inv_d
            m_contrib[m] = pm
            m_df[m] = df
            m_inv_den[m] = inv_d
            m_bw[m] = bw
            pwr += pm

        # 8-band filtered-noise DDSP contribution
        var n_basis = StaticTuple[Float32, 8](fill=Float32(0.0))
        for nb in range(8):
            var fc = _noise_band_center_hz(nb)
            var lf = log(max(Float32(1.0), f) / fc)
            var kern = exp(Float32(-2.2) * lf * lf)
            n_basis[nb] = kern
            var nv = nbands[nb] * (Float32(0.3) + scrape_g) * kern
            pwr += nv * nv

        # Resonant bandpass scrape-friction residual (differentiates scrape_hz, scrape_q, scrape_rough, scrape_g!)
        var bw_s = scrape_hz / scrape_q
        var df_s = f - scrape_hz
        var den_s = df_s * df_s + bw_s * bw_s
        var inv_den_s = Float32(1.0) / max(Float32(1.0), den_s)
        var rough_scale = Float32(0.25) + Float32(0.75) * scrape_rough
        var amp_s = scrape_g * rough_scale * bw_s
        var p_scrape = amp_s * amp_s * inv_den_s
        pwr += p_scrape

        var mag = sqrt(pwr)
        var pred = log(Float32(1.0) + mag * Float32(24.0))
        var err = pred - tgt
        local_loss += err * err * inv_bins

        # Analytic chain rule: dL/dpwr
        var dL_dpred = Float32(2.0) * err * inv_bins
        var dpred_dmag = Float32(24.0) / (Float32(1.0) + mag * Float32(24.0))
        var dL_dpwr = dL_dpred * dpred_dmag / (Float32(2.0) * mag)

        for m in range(8):
            var pm = m_contrib[m]
            var df = m_df[m]
            var inv_d = m_inv_den[m]
            var bw = m_bw[m]
            var fm = f0 * ratios[m]

            # d(pm)/d(fm) = pm * 2 * df / den
            var dL_dfm = dL_dpwr * pm * Float32(2.0) * df * inv_d
            lg[AP_LOG_F0] += dL_dfm * fm
            lg[AP_RATIOS_BASE + m] += dL_dfm * f0

            # d(pm)/d(g_m) = 2 * pm / g_m
            lg[AP_GAINS_BASE + m] += dL_dpwr * Float32(2.0) * pm / max(Float32(1.0e-4), gains[m])

            # d(pm)/d(hardness) = 2 * pm / exc * d_exc_dh
            lg[AP_HARDNESS] += dL_dpwr * (Float32(2.0) * pm / max(Float32(1.0e-4), exc)) * d_exc_dh

            # d(pm)/d(bw) = 2 * pm * (1/bw - bw/den); d(bw)/d(log_tau) = -(1/(2*pi*tau))
            var dpm_dbw = Float32(2.0) * pm * (Float32(1.0) / bw - bw * inv_d)
            var dbw_dlt = -(Float32(1.0) / (_TWO_PI_F32 * taus[m]))
            lg[AP_LOG_TAU_BASE + m] += dL_dpwr * dpm_dbw * dbw_dlt

        var sg_scale = Float32(0.3) + scrape_g
        for nb in range(8):
            var k = n_basis[nb]
            var nv = nbands[nb] * sg_scale * k
            lg[AP_NOISE_BASE + nb] += dL_dpwr * Float32(2.0) * nv * sg_scale * k
            lg[AP_SCRAPE_GAIN] += dL_dpwr * Float32(2.0) * nv * nbands[nb] * k

        # Exact analytic gradients for resonant scrape friction (center Hz, Q, roughness, gain)
        if p_scrape > Float32(1.0e-9):
            var dp_dbws = Float32(2.0) * p_scrape * (Float32(1.0) / bw_s - bw_s * inv_den_s)
            var dp_dshz_direct = Float32(2.0) * p_scrape * df_s * inv_den_s
            lg[AP_SCRAPE_HZ] += dL_dpwr * (dp_dshz_direct + dp_dbws / scrape_q) * Float32(0.002)
            lg[AP_SCRAPE_Q] += dL_dpwr * dp_dbws * (-scrape_hz / (scrape_q * scrape_q))
            lg[AP_SCRAPE_ROUGH] += dL_dpwr * Float32(2.0) * p_scrape * (Float32(0.75) / rough_scale)
            lg[AP_SCRAPE_GAIN] += dL_dpwr * Float32(2.0) * p_scrape / max(Float32(1.0e-4), scrape_g)

        b += _AUDIO_GPU_BLK

    # 2. Time-Domain RMS Envelope Matching over 32 frames (binds modal decay taus, noise atk/dec & scrape roughness!)
    if tid < AUDIO_ENV_FRAMES:
        var fi = tid
        var t_sec = (Float32(fi) + Float32(0.5)) * (duration_sec / Float32(AUDIO_ENV_FRAMES))
        var tgt_e = target_env.unsafe_offset(fi).unsafe_load()
        var e_sq: Float32 = 1.0e-7
        var m_e = StaticTuple[Float32, 8](fill=Float32(0.0))
        for m in range(8):
            var dec = exp(-t_sec / taus[m])
            var em = gains[m] * dec * Float32(0.28)
            m_e[m] = em * em
            e_sq += m_e[m]
        var n_rise = Float32(1.0) - exp(-t_sec / n_atk)
        var n_fall = exp(-t_sec / n_dec)
        var n_sum: Float32 = 0.0
        for nb in range(8):
            n_sum += nbands[nb]
        var n_env = n_sum * Float32(0.12) * n_rise * n_fall
        var sc_env = scrape_g * scrape_rough * Float32(0.08) * exp(-t_sec / max(Float32(0.05), n_dec * Float32(1.8)))
        e_sq += n_env * n_env + sc_env * sc_env

        var pred_e = sqrt(e_sq)
        var err_e = pred_e - tgt_e
        var w_env = Float32(0.65) / Float32(AUDIO_ENV_FRAMES)
        local_loss += err_e * err_e * w_env

        var dL_desq = Float32(2.0) * err_e * w_env / (Float32(2.0) * pred_e)
        for m in range(8):
            lg[AP_GAINS_BASE + m] += dL_desq * Float32(2.0) * m_e[m] / max(Float32(1.0e-4), gains[m])
            lg[AP_LOG_TAU_BASE + m] += dL_desq * Float32(2.0) * m_e[m] * (t_sec / taus[m])
        var dL_dnenv = dL_desq * Float32(2.0) * n_env
        lg[AP_NOISE_ATK] += dL_dnenv * n_sum * Float32(0.12) * n_fall * (-(t_sec / (n_atk * n_atk)) * exp(-t_sec / n_atk))
        lg[AP_NOISE_DEC] += dL_dnenv * n_env * (t_sec / (n_dec * n_dec))
        var dL_dsc = dL_desq * Float32(2.0) * sc_env
        lg[AP_SCRAPE_ROUGH] += dL_dsc * sc_env / max(Float32(1.0e-4), scrape_rough)
        lg[AP_SCRAPE_GAIN] += dL_dsc * sc_env / max(Float32(1.0e-4), scrape_g)

    # Shared-memory reduction across 128 threads for loss + all 40 parameter gradients
    var sh_loss = stack_allocation[_AUDIO_GPU_BLK, Float32, address_space=AddressSpace.SHARED]()
    var sh_grad = stack_allocation[_AUDIO_GPU_BLK * AUDIO_GENOME_DIM, Float32, address_space=AddressSpace.SHARED]()
    sh_loss[unsafe_offset=tid] = local_loss
    comptime for k in range(AUDIO_GENOME_DIM):
        sh_grad[unsafe_offset=k * _AUDIO_GPU_BLK + tid] = lg[k]
    barrier()

    var stride = _AUDIO_GPU_BLK // 2
    while stride > 0:
        if tid < stride:
            sh_loss[unsafe_offset=tid] += sh_loss[unsafe_offset=tid + stride]
            comptime for k in range(AUDIO_GENOME_DIM):
                var off = k * _AUDIO_GPU_BLK + tid
                sh_grad[unsafe_offset=off] += sh_grad[unsafe_offset=off + stride]
        barrier()
        stride //= 2

    if tid == 0:
        out_loss.unsafe_offset(s).unsafe_store(sh_loss[unsafe_offset=0])
    if tid < AUDIO_GENOME_DIM:
        out_grad.unsafe_offset(s * AUDIO_GENOME_DIM + tid).unsafe_store(sh_grad[unsafe_offset=tid * _AUDIO_GPU_BLK])


def _diff_audio_adam_gpu_kernel(
    theta_batch: FP,
    grad_batch: FP,
    m1_batch: FP,
    m2_batch: FP,
    loss_batch: FP,
    best_loss: FP,
    best_theta: FP,
    num_starts: Int32,
    lr_t: Float32,
    inv_b1: Float32,
    inv_b2: Float32,
    do_update: Int32,
):
    """Parallel GPU-resident batched Adam + best-checkpoint tracker across all 40 audio parameters."""
    var tid = Int(global_idx.x)
    var total = Int(num_starts) * AUDIO_GENOME_DIM
    if tid >= total:
        return
    var s = tid // AUDIO_GENOME_DIM
    var k = tid % AUDIO_GENOME_DIM

    var cur_l = loss_batch.unsafe_offset(s).unsafe_load()
    var prev_b = best_loss.unsafe_offset(s).unsafe_load()
    var cur_th = theta_batch.unsafe_offset(tid).unsafe_load()
    if cur_l < prev_b:
        best_theta.unsafe_offset(tid).unsafe_store(cur_th)
        if k == 0:
            best_loss.unsafe_offset(s).unsafe_store(cur_l)
    if do_update == 0:
        return

    var gk = _clamp(grad_batch.unsafe_offset(tid).unsafe_load(), Float32(-6.0), Float32(6.0))
    var v1 = Float32(0.9) * m1_batch.unsafe_offset(tid).unsafe_load() + Float32(0.1) * gk
    var v2 = Float32(0.999) * m2_batch.unsafe_offset(tid).unsafe_load() + Float32(0.001) * gk * gk
    m1_batch.unsafe_offset(tid).unsafe_store(v1)
    m2_batch.unsafe_offset(tid).unsafe_store(v2)
    var scale_k = Float32(300.0) if k == AP_SCRAPE_HZ else Float32(1.0)
    var upd = lr_t * scale_k * (v1 * inv_b1) / (sqrt(v2 * inv_b2) + Float32(1.0e-7))
    theta_batch.unsafe_offset(tid).unsafe_store(_clamp(cur_th - upd, _audio_param_lo(k), _audio_param_hi(k)))


# ---------------------------------------------------------------------------
# `<1 KB` `ModalMaterialRecipe` JSON & `foley.mojo` / `wasm_worklet.mojo` Bridge
# ---------------------------------------------------------------------------

def _fmt_f2(v: Float32) -> String:
    """Compact 2-decimal float formatting keeping JSON recipes strictly `< 1 KB`."""
    var neg = v < Float32(0.0)
    var av = abs(v)
    var scaled = Int(av * Float32(100.0) + Float32(0.5))
    var whole = scaled // 100
    var frac = scaled % 100
    var s = String("-") if neg and scaled > 0 else String("")
    s += String(whole) + "."
    if frac < 10:
        s += "0"
    s += String(frac)
    return s


def _fmt_f3(v: Float32) -> String:
    var s = String("")
    var x = v
    if x < Float32(0.0):
        s = "-"
        x = -x
    var scaled = Int(x * Float32(1000.0) + Float32(0.5))
    var whole = scaled // 1000
    var frac = scaled % 1000
    s += String(whole) + "."
    if frac < 100:
        s += "0"
    if frac < 10:
        s += "0"
    s += String(frac)
    return s


struct ModalMaterialRecipe(Copyable, Movable):
    """`<1 KB` zero-WAV procedural modal + DDSP foley recipe compatible with `foley.mojo` & `wasm_worklet.mojo`."""

    var name: String
    var base_freq_hz: Float32
    var mode_ratios: List[Float32]
    var mode_decays_sec: List[Float32]
    var mode_gains: List[Float32]
    var hardness: Float32
    var noise_bands: List[Float32]
    var noise_attack_sec: Float32
    var noise_decay_sec: Float32
    var scrape_center_hz: Float32
    var scrape_q: Float32
    var scrape_roughness: Float32
    var scrape_gain: Float32
    var initial_loss: Float32
    var final_loss: Float32

    def __init__(out self, name: String = "fitted_foley"):
        self.name = name
        self.base_freq_hz = Float32(440.0)
        self.mode_ratios = List[Float32](length=8, fill=Float32(1.0))
        self.mode_decays_sec = List[Float32](length=8, fill=Float32(0.25))
        self.mode_gains = List[Float32](length=8, fill=Float32(0.5))
        self.hardness = Float32(0.75)
        self.noise_bands = List[Float32](length=8, fill=Float32(0.05))
        self.noise_attack_sec = Float32(0.005)
        self.noise_decay_sec = Float32(0.08)
        self.scrape_center_hz = Float32(2200.0)
        self.scrape_q = Float32(2.4)
        self.scrape_roughness = Float32(0.4)
        self.scrape_gain = Float32(0.25)
        self.initial_loss = Float32(0.0)
        self.final_loss = Float32(0.0)

    def to_json(self) -> String:
        """Serialize compact `<1 KB` `.flfoley` JSON recipe."""
        var s = String('{"n":"') + self.name + '","f0":' + _fmt_f2(self.base_freq_hz)
        s += ',"r":['
        for i in range(8):
            if i > 0:
                s += ","
            s += _fmt_f2(self.mode_ratios[i])
        s += '],"d":['
        for i in range(8):
            if i > 0:
                s += ","
            s += _fmt_f2(self.mode_decays_sec[i])
        s += '],"g":['
        for i in range(8):
            if i > 0:
                s += ","
            s += _fmt_f2(self.mode_gains[i])
        s += '],"h":' + _fmt_f2(self.hardness)
        s += ',"nb":['
        for i in range(8):
            if i > 0:
                s += ","
            s += _fmt_f2(self.noise_bands[i])
        s += '],"na":' + _fmt_f3(self.noise_attack_sec)
        s += ',"nd":' + _fmt_f3(self.noise_decay_sec)
        s += ',"sc":' + _fmt_f2(self.scrape_center_hz)
        s += ',"sq":' + _fmt_f2(self.scrape_q)
        s += ',"sr":' + _fmt_f2(self.scrape_roughness)
        s += ',"sg":' + _fmt_f2(self.scrape_gain) + "}"
        return s

    @staticmethod
    def from_json(text: String) -> ModalMaterialRecipe:
        var out = ModalMaterialRecipe()
        var raw = List[UInt8](capacity=text.byte_length())
        var bs = text.as_bytes()
        for i in range(len(bs)):
            raw.append(bs[i])
        var doc = parse_json(raw)
        if not doc.valid:
            return out^
        var n_node = doc.object_get(doc.root, "n")
        if n_node >= 0:
            out.name = doc.text(n_node, "fitted_foley")
        var f0_n = doc.object_get(doc.root, "f0")
        if f0_n >= 0:
            out.base_freq_hz = Float32(doc.number(f0_n, 440.0))
        var h_n = doc.object_get(doc.root, "h")
        if h_n >= 0:
            out.hardness = Float32(doc.number(h_n, 0.75))
        var na_n = doc.object_get(doc.root, "na")
        if na_n >= 0:
            out.noise_attack_sec = Float32(doc.number(na_n, 0.005))
        var nd_n = doc.object_get(doc.root, "nd")
        if nd_n >= 0:
            out.noise_decay_sec = Float32(doc.number(nd_n, 0.08))
        var sc_n = doc.object_get(doc.root, "sc")
        if sc_n >= 0:
            out.scrape_center_hz = Float32(doc.number(sc_n, 2200.0))
        var sq_n = doc.object_get(doc.root, "sq")
        if sq_n >= 0:
            out.scrape_q = Float32(doc.number(sq_n, 2.4))
        var sr_n = doc.object_get(doc.root, "sr")
        if sr_n >= 0:
            out.scrape_roughness = Float32(doc.number(sr_n, 0.4))
        var sg_n = doc.object_get(doc.root, "sg")
        if sg_n >= 0:
            out.scrape_gain = Float32(doc.number(sg_n, 0.25))
        var rr = doc.object_get(doc.root, "r")
        if rr >= 0:
            for i in range(min(8, doc.array_size(rr))):
                out.mode_ratios[i] = Float32(doc.number(doc.at(rr, i), 1.0))
        var dd = doc.object_get(doc.root, "d")
        if dd >= 0:
            for i in range(min(8, doc.array_size(dd))):
                out.mode_decays_sec[i] = Float32(doc.number(doc.at(dd, i), 0.25))
        var gg = doc.object_get(doc.root, "g")
        if gg >= 0:
            for i in range(min(8, doc.array_size(gg))):
                out.mode_gains[i] = Float32(doc.number(doc.at(gg, i), 0.5))
        var nb = doc.object_get(doc.root, "nb")
        if nb >= 0:
            for i in range(min(8, doc.array_size(nb))):
                out.noise_bands[i] = Float32(doc.number(doc.at(nb, i), 0.05))
        return out^

    def to_modal_material_preset(self, material_id: Int = FOLEY_MAT_CERAMIC) -> ModalMaterialPreset:
        """Convert directly into a `flint.audio.foley.ModalMaterialPreset` for `ModalFoleyBank`."""
        var max_dec = Float32(0.05)
        for i in range(8):
            if self.mode_decays_sec[i] > max_dec:
                max_dec = self.mode_decays_sec[i]
        var ratios = SIMD[DType.float32, 8](
            self.mode_ratios[0], self.mode_ratios[1], self.mode_ratios[2], self.mode_ratios[3],
            self.mode_ratios[4], self.mode_ratios[5], self.mode_ratios[6], self.mode_ratios[7],
        )
        var gains = SIMD[DType.float32, 8](
            self.mode_gains[0], self.mode_gains[1], self.mode_gains[2], self.mode_gains[3],
            self.mode_gains[4], self.mode_gains[5], self.mode_gains[6], self.mode_gains[7],
        )
        var decays = SIMD[DType.float32, 8](
            self.mode_decays_sec[0] / max_dec,
            self.mode_decays_sec[1] / max_dec,
            self.mode_decays_sec[2] / max_dec,
            self.mode_decays_sec[3] / max_dec,
            self.mode_decays_sec[4] / max_dec,
            self.mode_decays_sec[5] / max_dec,
            self.mode_decays_sec[6] / max_dec,
            self.mode_decays_sec[7] / max_dec,
        )
        return ModalMaterialPreset(
            material_id,
            self.base_freq_hz,
            ratios,
            gains,
            decays,
            max_dec,
            self.hardness,
            self.scrape_center_hz,
            self.scrape_q,
            self.scrape_roughness,
            self.scrape_gain,
            max(Float32(60.0), self.base_freq_hz * Float32(0.3)),
            Float32(22.0),
            Float32(0.55),
            Float32(1.0),
        )

    def to_foley_material_asset(self, material_id: Int = FOLEY_MAT_CERAMIC) -> FoleyMaterialAsset:
        """Converts this fitted recipe (including 8-band DDSP noise + scrape params) into a
        `.flfoley` `FoleyMaterialAsset` for `SoundBank` and spatial `AudioServer`."""
        var asset = FoleyMaterialAsset(self.name, material_id)
        asset.preset = self.to_modal_material_preset(material_id)
        asset.noise_bands = SIMD[DType.float32, 8](
            self.noise_bands[0], self.noise_bands[1], self.noise_bands[2], self.noise_bands[3],
            self.noise_bands[4], self.noise_bands[5], self.noise_bands[6], self.noise_bands[7],
        )
        asset.noise_attack_sec = self.noise_attack_sec
        asset.noise_decay_sec = self.noise_decay_sec
        asset.valid = True
        return asset^

    def save_flfoley(self, path: String, material_id: Int = FOLEY_MAT_CERAMIC, binary: Bool = False) -> Bool:
        """Exports this fitted recipe directly as a `.flfoley` file (JSON or `FLFL` binary)."""
        return save_flfoley_file(path, self.to_foley_material_asset(material_id), binary)

    def to_wasm_worklet_params(self) -> List[Float32]:
        """Flat 28-float POD array matching freestanding `wasm_worklet.mojo` modal synth parameters."""
        var out = List[Float32](capacity=28)
        out.append(self.base_freq_hz)
        out.append(self.hardness)
        out.append(self.scrape_center_hz)
        out.append(self.scrape_gain)
        for i in range(8):
            out.append(self.mode_ratios[i])
        for i in range(8):
            out.append(self.mode_decays_sec[i])
        for i in range(8):
            out.append(self.mode_gains[i])
        return out^

    def to_wasm_worklet_params_full(self) -> List[Float32]:
        """Full 40-float POD parameter array including scrape Q/roughness & 8-band DDSP noise."""
        var out = self.to_wasm_worklet_params()
        out.append(self.scrape_q)
        out.append(self.scrape_roughness)
        out.append(self.noise_attack_sec)
        out.append(self.noise_decay_sec)
        for i in range(8):
            out.append(self.noise_bands[i])
        return out^


def synthesize_modal_ddsp_waveform(
    recipe: ModalMaterialRecipe,
    num_samples: Int = 4096,
    sample_rate: Float32 = 48000.0,
) -> List[Float32]:
    """Deterministic time-domain synthesis of a `ModalMaterialRecipe` (8 damped modes + DDSP noise)."""
    var out = List[Float32](capacity=num_samples)
    var inv_sr = Float32(1.0) / max(Float32(8000.0), sample_rate)
    var rng: UInt32 = 0xA0D10F01
    for i in range(num_samples):
        var t = Float32(i) * inv_sr
        var s: Float32 = 0.0
        for m in range(8):
            var fm = recipe.base_freq_hz * recipe.mode_ratios[m]
            var tau = max(Float32(0.008), recipe.mode_decays_sec[m])
            var exc = Float32(1.0) / (Float32(1.0) + fm / (Float32(1200.0) + recipe.hardness * Float32(9000.0)))
            s += recipe.mode_gains[m] * exc * exp(-t / tau) * sin(_TWO_PI_F32 * fm * t) * Float32(0.18)
        # Filtered-noise transient burst
        rng = rng * UInt32(1664525) + UInt32(1013904223)
        var white = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(32767.5) - Float32(1.0)
        var n_env = (Float32(1.0) - exp(-t / max(Float32(0.001), recipe.noise_attack_sec))) * exp(
            -t / max(Float32(0.01), recipe.noise_decay_sec)
        )
        var nb_sum: Float32 = 0.0
        for nb in range(8):
            nb_sum += recipe.noise_bands[nb]
        s += white * n_env * nb_sum * (Float32(0.3) + recipe.scrape_gain) * Float32(0.12)
        out.append(_clamp(s, Float32(-1.0), Float32(1.0)))
    return out^


def fit_modal_audio_gpu(
    mut ctx: DeviceContext,
    target_waveform: List[Float32],
    sample_rate: Float32 = 48000.0,
    num_starts: Int = 16,
    steps: Int = 160,
    lr: Float32 = 0.055,
    name: String = "fitted_foley",
) raises -> ModalMaterialRecipe:
    """Invert a target impact/scrape audio waveform into a `<1 KB` `ModalMaterialRecipe` on MAX GPU."""
    var extracted = extract_target_spectrum_and_envelope(target_waveform, sample_rate)
    var freqs = extracted[0].copy()
    var tgt_spec = extracted[1].copy()
    var tgt_env = extracted[2].copy()
    var dur_sec = Float32(len(target_waveform)) / max(Float32(8000.0), sample_rate)

    var ns = max(4, num_starts)
    var d_theta = ctx.enqueue_create_buffer[DType.float32](ns * AUDIO_GENOME_DIM)
    var d_best_theta = ctx.enqueue_create_buffer[DType.float32](ns * AUDIO_GENOME_DIM)
    var d_grad = ctx.enqueue_create_buffer[DType.float32](ns * AUDIO_GENOME_DIM)
    var d_m1 = ctx.enqueue_create_buffer[DType.float32](ns * AUDIO_GENOME_DIM)
    var d_m2 = ctx.enqueue_create_buffer[DType.float32](ns * AUDIO_GENOME_DIM)
    var d_loss = ctx.enqueue_create_buffer[DType.float32](ns)
    var d_best_loss = ctx.enqueue_create_buffer[DType.float32](ns)
    var d_freqs = ctx.enqueue_create_buffer[DType.float32](AUDIO_SPEC_BINS)
    var d_tspec = ctx.enqueue_create_buffer[DType.float32](AUDIO_SPEC_BINS)
    var d_tenv = ctx.enqueue_create_buffer[DType.float32](AUDIO_ENV_FRAMES)

    var h_theta = ctx.enqueue_create_host_buffer[DType.float32](ns * AUDIO_GENOME_DIM)
    var h_zeros = ctx.enqueue_create_host_buffer[DType.float32](ns * AUDIO_GENOME_DIM)
    var h_loss = ctx.enqueue_create_host_buffer[DType.float32](ns)
    var h_big = ctx.enqueue_create_host_buffer[DType.float32](ns)
    var h_freqs = ctx.enqueue_create_host_buffer[DType.float32](AUDIO_SPEC_BINS)
    var h_tspec = ctx.enqueue_create_host_buffer[DType.float32](AUDIO_SPEC_BINS)
    var h_tenv = ctx.enqueue_create_host_buffer[DType.float32](AUDIO_ENV_FRAMES)

    # Seed multi-start hypotheses across diverse fundamental frequencies & inharmonic series
    var rng: UInt32 = 0xF01E7A0D
    for s in range(ns):
        var frac = (Float32(s) + Float32(0.5)) / Float32(ns)
        var base = s * AUDIO_GENOME_DIM
        h_theta[base + AP_LOG_F0] = Float32(4.8) + frac * Float32(2.4)
        for m in range(8):
            rng = rng * UInt32(1664525) + UInt32(1013904223)
            var u = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0)
            h_theta[base + AP_RATIOS_BASE + m] = Float32(1.0) if m == 0 else (Float32(1.0) + Float32(m) * (Float32(0.55) + Float32(0.30) * u))
            h_theta[base + AP_LOG_TAU_BASE + m] = Float32(-2.2) + Float32(1.2) * u
            h_theta[base + AP_GAINS_BASE + m] = Float32(0.65) / (Float32(1.0) + Float32(m) * Float32(0.25))
            h_theta[base + AP_NOISE_BASE + m] = Float32(0.06) + Float32(0.08) * u
        h_theta[base + AP_HARDNESS] = Float32(0.65)
        h_theta[base + AP_NOISE_ATK] = Float32(0.008)
        h_theta[base + AP_NOISE_DEC] = Float32(0.12)
        h_theta[base + AP_SCRAPE_HZ] = Float32(2400.0)
        h_theta[base + AP_SCRAPE_Q] = Float32(2.4)
        h_theta[base + AP_SCRAPE_ROUGH] = Float32(0.45)
        h_theta[base + AP_SCRAPE_GAIN] = Float32(0.25)
        h_big[s] = Float32(1.0e9)
        for k in range(AUDIO_GENOME_DIM):
            h_zeros[base + k] = Float32(0.0)

    for i in range(AUDIO_SPEC_BINS):
        h_freqs[i] = freqs[i]
        h_tspec[i] = tgt_spec[i]
    for i in range(AUDIO_ENV_FRAMES):
        h_tenv[i] = tgt_env[i]

    ctx.enqueue_copy(d_theta, h_theta)
    ctx.enqueue_copy(d_best_theta, h_theta)
    ctx.enqueue_copy(d_m1, h_zeros)
    ctx.enqueue_copy(d_m2, h_zeros)
    ctx.enqueue_copy(d_best_loss, h_big)
    ctx.enqueue_copy(d_freqs, h_freqs)
    ctx.enqueue_copy(d_tspec, h_tspec)
    ctx.enqueue_copy(d_tenv, h_tenv)
    ctx.synchronize()
    _ = h_zeros[0]
    _ = h_big[0]
    _ = h_freqs[0]
    _ = h_tspec[0]
    _ = h_tenv[0]

    var adam_grid = (ns * AUDIO_GENOME_DIM + 127) // 128

    # Initial forward + backward
    ctx.enqueue_function[_diff_audio_grad_gpu_kernel](
        _dptr(d_theta), _dptr(d_freqs), _dptr(d_tspec), _dptr(d_tenv),
        _dptr(d_loss), _dptr(d_grad), Int32(ns), dur_sec,
        grid_dim=ns, block_dim=_AUDIO_GPU_BLK,
    )
    ctx.enqueue_copy(h_loss, d_loss)
    ctx.synchronize()
    var init_loss = h_loss[0]
    for s in range(1, ns):
        if h_loss[s] < init_loss:
            init_loss = h_loss[s]

    var b1_t: Float32 = 1.0
    var b2_t: Float32 = 1.0
    for step_idx in range(steps):
        var prog = Float32(step_idx) / Float32(max(1, steps))
        var lr_t = lr * (Float32(0.15) + Float32(0.85) * Float32(0.5) * (Float32(1.0) + cos(_PI_F32 * prog)))
        b1_t *= Float32(0.9)
        b2_t *= Float32(0.999)
        var inv_b1 = Float32(1.0) / (Float32(1.0) - b1_t)
        var inv_b2 = Float32(1.0) / (Float32(1.0) - b2_t)

        ctx.enqueue_function[_diff_audio_adam_gpu_kernel](
            _dptr(d_theta), _dptr(d_grad), _dptr(d_m1), _dptr(d_m2),
            _dptr(d_loss), _dptr(d_best_loss), _dptr(d_best_theta),
            Int32(ns), lr_t, inv_b1, inv_b2, Int32(1),
            grid_dim=adam_grid, block_dim=128,
        )
        ctx.enqueue_function[_diff_audio_grad_gpu_kernel](
            _dptr(d_theta), _dptr(d_freqs), _dptr(d_tspec), _dptr(d_tenv),
            _dptr(d_loss), _dptr(d_grad), Int32(ns), dur_sec,
            grid_dim=ns, block_dim=_AUDIO_GPU_BLK,
        )

    ctx.enqueue_function[_diff_audio_adam_gpu_kernel](
        _dptr(d_theta), _dptr(d_grad), _dptr(d_m1), _dptr(d_m2),
        _dptr(d_loss), _dptr(d_best_loss), _dptr(d_best_theta),
        Int32(ns), Float32(0.0), Float32(1.0), Float32(1.0), Int32(0),
        grid_dim=adam_grid, block_dim=128,
    )
    ctx.enqueue_copy(h_loss, d_best_loss)
    ctx.enqueue_copy(h_theta, d_best_theta)
    ctx.synchronize()

    var best_s = 0
    var best_l = h_loss[0]
    for s in range(1, ns):
        if h_loss[s] < best_l:
            best_l = h_loss[s]
            best_s = s

    var recipe = ModalMaterialRecipe(name)
    var bp = best_s * AUDIO_GENOME_DIM
    recipe.base_freq_hz = exp(_clamp(h_theta[bp + AP_LOG_F0], Float32(4.4), Float32(7.6)))
    for m in range(8):
        recipe.mode_ratios[m] = h_theta[bp + AP_RATIOS_BASE + m]
        recipe.mode_decays_sec[m] = exp(_clamp(h_theta[bp + AP_LOG_TAU_BASE + m], Float32(-4.5), Float32(0.4)))
        recipe.mode_gains[m] = h_theta[bp + AP_GAINS_BASE + m]
        recipe.noise_bands[m] = h_theta[bp + AP_NOISE_BASE + m]
    recipe.hardness = h_theta[bp + AP_HARDNESS]
    recipe.noise_attack_sec = h_theta[bp + AP_NOISE_ATK]
    recipe.noise_decay_sec = h_theta[bp + AP_NOISE_DEC]
    recipe.scrape_center_hz = h_theta[bp + AP_SCRAPE_HZ]
    recipe.scrape_q = h_theta[bp + AP_SCRAPE_Q]
    recipe.scrape_roughness = h_theta[bp + AP_SCRAPE_ROUGH]
    recipe.scrape_gain = h_theta[bp + AP_SCRAPE_GAIN]
    recipe.initial_loss = init_loss
    recipe.final_loss = best_l
    return recipe^


def _eval_diff_audio_cpu_grad(
    theta: List[Float32],
    offset: Int,
    freqs: List[Float32],
    tgt_spec: List[Float32],
    tgt_env: List[Float32],
    duration_sec: Float32,
    mut grad_out: List[Float32],
) -> Float32:
    """Deterministic CPU reference of `_diff_audio_grad_gpu_kernel` (modal + 8-band DDSP + scrape gradients)."""
    var f0 = exp(_clamp(theta[offset + AP_LOG_F0], Float32(4.4), Float32(7.6)))
    var hardness = _clamp(theta[offset + AP_HARDNESS], Float32(0.05), Float32(1.0))
    var n_atk = _clamp(theta[offset + AP_NOISE_ATK], Float32(0.001), Float32(0.06))
    var n_dec = _clamp(theta[offset + AP_NOISE_DEC], Float32(0.015), Float32(0.60))
    var scrape_hz = _clamp(theta[offset + AP_SCRAPE_HZ], Float32(300.0), Float32(6000.0))
    var scrape_q = _clamp(theta[offset + AP_SCRAPE_Q], Float32(0.6), Float32(6.0))
    var scrape_rough = _clamp(theta[offset + AP_SCRAPE_ROUGH], Float32(0.05), Float32(1.0))
    var scrape_g = _clamp(theta[offset + AP_SCRAPE_GAIN], Float32(0.0), Float32(1.0))

    var ratios = StaticTuple[Float32, 8](fill=Float32(1.0))
    var taus = StaticTuple[Float32, 8](fill=Float32(0.2))
    var gains = StaticTuple[Float32, 8](fill=Float32(0.5))
    var nbands = StaticTuple[Float32, 8](fill=Float32(0.05))
    for m in range(8):
        ratios[m] = theta[offset + AP_RATIOS_BASE + m]
        taus[m] = exp(_clamp(theta[offset + AP_LOG_TAU_BASE + m], Float32(-4.5), Float32(0.4)))
        gains[m] = _clamp(theta[offset + AP_GAINS_BASE + m], Float32(0.01), Float32(1.4))
        nbands[m] = _clamp(theta[offset + AP_NOISE_BASE + m], Float32(0.0), Float32(0.9))

    for k in range(AUDIO_GENOME_DIM):
        grad_out[k] = Float32(0.0)
    var loss = Float32(0.0)
    var inv_bins = Float32(1.0) / Float32(AUDIO_SPEC_BINS)
    var rough_scale = Float32(0.25) + Float32(0.75) * scrape_rough
    var bw_s = scrape_hz / scrape_q
    var sg_scale = Float32(0.3) + scrape_g

    for b in range(AUDIO_SPEC_BINS):
        var f = freqs[b]
        var tgt = tgt_spec[b]
        var exc_den = Float32(1200.0) + hardness * Float32(9000.0)
        var exc = Float32(1.0) / (Float32(1.0) + f / exc_den)
        var d_exc_dh = exc * exc * (f * Float32(9000.0)) / (exc_den * exc_den)

        var pwr = Float32(1.0e-6)
        var m_contrib = StaticTuple[Float32, 8](fill=Float32(0.0))
        var m_df = StaticTuple[Float32, 8](fill=Float32(0.0))
        var m_inv_den = StaticTuple[Float32, 8](fill=Float32(0.0))
        var m_bw = StaticTuple[Float32, 8](fill=Float32(0.0))
        for m in range(8):
            var fm = f0 * ratios[m]
            var bw = Float32(1.0) / (_TWO_PI_F32 * taus[m]) + Float32(14.0)
            var df = f - fm
            var inv_d = Float32(1.0) / (df * df + bw * bw)
            var gm_eff = gains[m] * exc * bw
            var pm = gm_eff * gm_eff * inv_d
            m_contrib[m] = pm
            m_df[m] = df
            m_inv_den[m] = inv_d
            m_bw[m] = bw
            pwr += pm

        var n_basis = StaticTuple[Float32, 8](fill=Float32(0.0))
        for nb in range(8):
            var fc = _noise_band_center_hz(nb)
            var lf = log(max(Float32(1.0), f) / fc)
            var kern = exp(Float32(-2.2) * lf * lf)
            n_basis[nb] = kern
            var nv = nbands[nb] * sg_scale * kern
            pwr += nv * nv

        var df_s = f - scrape_hz
        var inv_den_s = Float32(1.0) / max(Float32(1.0), df_s * df_s + bw_s * bw_s)
        var amp_s = scrape_g * rough_scale * bw_s
        var p_scrape = amp_s * amp_s * inv_den_s
        pwr += p_scrape

        var mag = sqrt(pwr)
        var pred = log(Float32(1.0) + mag * Float32(24.0))
        var err = pred - tgt
        loss += err * err * inv_bins
        var dL_dpred = Float32(2.0) * err * inv_bins
        var dpred_dmag = Float32(24.0) / (Float32(1.0) + mag * Float32(24.0))
        var dL_dpwr = dL_dpred * dpred_dmag / (Float32(2.0) * mag)

        for m in range(8):
            var pm = m_contrib[m]
            var df = m_df[m]
            var inv_d = m_inv_den[m]
            var bw = m_bw[m]
            var fm = f0 * ratios[m]
            var dL_dfm = dL_dpwr * pm * Float32(2.0) * df * inv_d
            grad_out[AP_LOG_F0] += dL_dfm * fm
            grad_out[AP_RATIOS_BASE + m] += dL_dfm * f0
            grad_out[AP_GAINS_BASE + m] += dL_dpwr * Float32(2.0) * pm / max(Float32(1.0e-4), gains[m])
            grad_out[AP_HARDNESS] += dL_dpwr * (Float32(2.0) * pm / max(Float32(1.0e-4), exc)) * d_exc_dh
            var dpm_dbw = Float32(2.0) * pm * (Float32(1.0) / bw - bw * inv_d)
            var dbw_dlt = -(Float32(1.0) / (_TWO_PI_F32 * taus[m]))
            grad_out[AP_LOG_TAU_BASE + m] += dL_dpwr * dpm_dbw * dbw_dlt

        for nb in range(8):
            var k = n_basis[nb]
            var nv = nbands[nb] * sg_scale * k
            grad_out[AP_NOISE_BASE + nb] += dL_dpwr * Float32(2.0) * nv * sg_scale * k
            grad_out[AP_SCRAPE_GAIN] += dL_dpwr * Float32(2.0) * nv * nbands[nb] * k

        if p_scrape > Float32(1.0e-9):
            var dp_dbws = Float32(2.0) * p_scrape * (Float32(1.0) / bw_s - bw_s * inv_den_s)
            var dp_dshz_direct = Float32(2.0) * p_scrape * df_s * inv_den_s
            grad_out[AP_SCRAPE_HZ] += dL_dpwr * (dp_dshz_direct + dp_dbws / scrape_q) * Float32(0.002)
            grad_out[AP_SCRAPE_Q] += dL_dpwr * dp_dbws * (-scrape_hz / (scrape_q * scrape_q))
            grad_out[AP_SCRAPE_ROUGH] += dL_dpwr * Float32(2.0) * p_scrape * (Float32(0.75) / rough_scale)
            grad_out[AP_SCRAPE_GAIN] += dL_dpwr * Float32(2.0) * p_scrape / max(Float32(1.0e-4), scrape_g)

    var w_env = Float32(0.65) / Float32(AUDIO_ENV_FRAMES)
    var n_sum = Float32(0.0)
    for nb in range(8):
        n_sum += nbands[nb]
    for fi in range(AUDIO_ENV_FRAMES):
        var t_sec = (Float32(fi) + Float32(0.5)) * (duration_sec / Float32(AUDIO_ENV_FRAMES))
        var tgt_e = tgt_env[fi]
        var e_sq = Float32(1.0e-7)
        var m_e = StaticTuple[Float32, 8](fill=Float32(0.0))
        for m in range(8):
            var em = gains[m] * exp(-t_sec / taus[m]) * Float32(0.28)
            m_e[m] = em * em
            e_sq += m_e[m]
        var n_rise = Float32(1.0) - exp(-t_sec / n_atk)
        var n_fall = exp(-t_sec / n_dec)
        var n_env = n_sum * Float32(0.12) * n_rise * n_fall
        var sc_env = scrape_g * scrape_rough * Float32(0.08) * exp(-t_sec / max(Float32(0.05), n_dec * Float32(1.8)))
        e_sq += n_env * n_env + sc_env * sc_env

        var pred_e = sqrt(e_sq)
        var err_e = pred_e - tgt_e
        loss += err_e * err_e * w_env
        var dL_desq = Float32(2.0) * err_e * w_env / (Float32(2.0) * pred_e)
        for m in range(8):
            grad_out[AP_GAINS_BASE + m] += dL_desq * Float32(2.0) * m_e[m] / max(Float32(1.0e-4), gains[m])
            grad_out[AP_LOG_TAU_BASE + m] += dL_desq * Float32(2.0) * m_e[m] * (t_sec / taus[m])
        var dL_dnenv = dL_desq * Float32(2.0) * n_env
        grad_out[AP_NOISE_ATK] += dL_dnenv * n_sum * Float32(0.12) * n_fall * (-(t_sec / (n_atk * n_atk)) * exp(-t_sec / n_atk))
        grad_out[AP_NOISE_DEC] += dL_dnenv * n_env * (t_sec / (n_dec * n_dec))
        var dL_dsc = dL_desq * Float32(2.0) * sc_env
        grad_out[AP_SCRAPE_ROUGH] += dL_dsc * sc_env / max(Float32(1.0e-4), scrape_rough)
        grad_out[AP_SCRAPE_GAIN] += dL_dsc * sc_env / max(Float32(1.0e-4), scrape_g)

    return loss


def fit_modal_audio_cpu(
    target_waveform: List[Float32],
    sample_rate: Float32 = 48000.0,
    num_starts: Int = 6,
    steps: Int = 80,
    lr: Float32 = 0.06,
    name: String = "fitted_foley",
) -> ModalMaterialRecipe:
    """CPU fallback of `fit_modal_audio_gpu` using identical analytic modal + DDSP + scrape gradients."""
    var extracted = extract_target_spectrum_and_envelope(target_waveform, sample_rate)
    var freqs = extracted[0].copy()
    var tgt_spec = extracted[1].copy()
    var tgt_env = extracted[2].copy()
    var dur_sec = Float32(len(target_waveform)) / max(Float32(8000.0), sample_rate)

    var ns = max(1, num_starts)
    var theta = List[Float32](length=ns * AUDIO_GENOME_DIM, fill=Float32(0.0))
    var best_theta = List[Float32](length=ns * AUDIO_GENOME_DIM, fill=Float32(0.0))
    var m1 = List[Float32](length=ns * AUDIO_GENOME_DIM, fill=Float32(0.0))
    var m2 = List[Float32](length=ns * AUDIO_GENOME_DIM, fill=Float32(0.0))
    var best_loss = List[Float32](length=ns, fill=Float32(1.0e9))
    var grad = List[Float32](length=AUDIO_GENOME_DIM, fill=Float32(0.0))

    var rng: UInt32 = 0xF01E7A0D
    for s in range(ns):
        var frac = (Float32(s) + Float32(0.5)) / Float32(ns)
        var base = s * AUDIO_GENOME_DIM
        theta[base + AP_LOG_F0] = Float32(4.8) + frac * Float32(2.4)
        for m in range(8):
            rng = rng * UInt32(1664525) + UInt32(1013904223)
            var u = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0)
            theta[base + AP_RATIOS_BASE + m] = Float32(1.0) if m == 0 else (Float32(1.0) + Float32(m) * (Float32(0.55) + Float32(0.30) * u))
            theta[base + AP_LOG_TAU_BASE + m] = Float32(-2.2) + Float32(1.2) * u
            theta[base + AP_GAINS_BASE + m] = Float32(0.65) / (Float32(1.0) + Float32(m) * Float32(0.25))
            theta[base + AP_NOISE_BASE + m] = Float32(0.06) + Float32(0.08) * u
        theta[base + AP_HARDNESS] = Float32(0.65)
        theta[base + AP_NOISE_ATK] = Float32(0.008)
        theta[base + AP_NOISE_DEC] = Float32(0.12)
        theta[base + AP_SCRAPE_HZ] = Float32(1800.0) + frac * Float32(1800.0)
        theta[base + AP_SCRAPE_Q] = Float32(2.2)
        theta[base + AP_SCRAPE_ROUGH] = Float32(0.45)
        theta[base + AP_SCRAPE_GAIN] = Float32(0.25)
        for k in range(AUDIO_GENOME_DIM):
            best_theta[base + k] = theta[base + k]

    var init_loss = Float32(1.0e9)
    var b1_t = Float32(1.0)
    var b2_t = Float32(1.0)
    for step_idx in range(max(1, steps)):
        var prog = Float32(step_idx) / Float32(max(1, steps))
        var lr_t = lr * (Float32(0.15) + Float32(0.85) * Float32(0.5) * (Float32(1.0) + cos(_PI_F32 * prog)))
        b1_t *= Float32(0.9)
        b2_t *= Float32(0.999)
        var inv_b1 = Float32(1.0) / (Float32(1.0) - b1_t)
        var inv_b2 = Float32(1.0) / (Float32(1.0) - b2_t)
        for s in range(ns):
            var base = s * AUDIO_GENOME_DIM
            var cur_l = _eval_diff_audio_cpu_grad(theta, base, freqs, tgt_spec, tgt_env, dur_sec, grad)
            if step_idx == 0 and cur_l < init_loss:
                init_loss = cur_l
            if cur_l < best_loss[s]:
                best_loss[s] = cur_l
                for k in range(AUDIO_GENOME_DIM):
                    best_theta[base + k] = theta[base + k]
            for k in range(AUDIO_GENOME_DIM):
                var gk = _clamp(grad[k], Float32(-6.0), Float32(6.0))
                var v1 = Float32(0.9) * m1[base + k] + Float32(0.1) * gk
                var v2 = Float32(0.999) * m2[base + k] + Float32(0.001) * gk * gk
                m1[base + k] = v1
                m2[base + k] = v2
                var scale_k = Float32(300.0) if k == AP_SCRAPE_HZ else Float32(1.0)
                var upd = lr_t * scale_k * (v1 * inv_b1) / (sqrt(v2 * inv_b2) + Float32(1.0e-7))
                theta[base + k] = _clamp(theta[base + k] - upd, _audio_param_lo(k), _audio_param_hi(k))

    var best_s = 0
    var best_l = best_loss[0]
    for s in range(1, ns):
        if best_loss[s] < best_l:
            best_l = best_loss[s]
            best_s = s

    var recipe = ModalMaterialRecipe(name)
    var bp = best_s * AUDIO_GENOME_DIM
    recipe.base_freq_hz = exp(_clamp(best_theta[bp + AP_LOG_F0], Float32(4.4), Float32(7.6)))
    for m in range(8):
        recipe.mode_ratios[m] = best_theta[bp + AP_RATIOS_BASE + m]
        recipe.mode_decays_sec[m] = exp(_clamp(best_theta[bp + AP_LOG_TAU_BASE + m], Float32(-4.5), Float32(0.4)))
        recipe.mode_gains[m] = best_theta[bp + AP_GAINS_BASE + m]
        recipe.noise_bands[m] = best_theta[bp + AP_NOISE_BASE + m]
    recipe.hardness = best_theta[bp + AP_HARDNESS]
    recipe.noise_attack_sec = best_theta[bp + AP_NOISE_ATK]
    recipe.noise_decay_sec = best_theta[bp + AP_NOISE_DEC]
    recipe.scrape_center_hz = best_theta[bp + AP_SCRAPE_HZ]
    recipe.scrape_q = best_theta[bp + AP_SCRAPE_Q]
    recipe.scrape_roughness = best_theta[bp + AP_SCRAPE_ROUGH]
    recipe.scrape_gain = best_theta[bp + AP_SCRAPE_GAIN]
    recipe.initial_loss = init_loss
    recipe.final_loss = best_l
    return recipe^
