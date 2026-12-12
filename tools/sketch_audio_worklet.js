// Pure-Mojo WASM AudioWorklet Blob-URL loader & MessagePort ring controller.
// Works offline in single-file HTML with zero COOP/COEP SharedArrayBuffer headers.
(function (root) {
  "use strict";

  const FLINT_AUDIO_PARAMS = Object.freeze({
    MASTER_GAIN: 0,
    CPS: 1,
    CUTOFF_HZ: 2,
    RESONANCE: 3,
    REVERB_WET: 4,
    REVERB_FEEDBACK: 5,
    REVERB_DAMP: 6,
    PATTERN_ENABLED: 7,
    QOA_GAIN: 8,
    WIND_SPEED: 9,
    RAIN_INTENSITY: 10,
    FOLIAGE_DENSITY: 11,
    VEHICLE_RPM: 12,
    VEHICLE_THROTTLE: 13,
    VEHICLE_SLIP: 14,
    FOA_GAIN: 15,
    CTRL_BASE: 16,
    BUS_GAIN_BASE: 32,
    BUS_MASTER_GAIN: 32,
    BUS_SFX_GAIN: 33,
    BUS_MUSIC_GAIN: 34,
    BUS_VOICE_GAIN: 35,
    BUS_AMBIENT_GAIN: 36,
    BUS_UI_GAIN: 37,
    SWING: 38,
    PORTAL_OPENNESS: 39,
  });

  const FLINT_AUDIO_BUSES = Object.freeze({
    MASTER: 0,
    SFX: 1,
    MUSIC: 2,
    VOICE: 3,
    AMBIENT: 4,
    UI: 5,
  });

  const FLINT_AUDIO_VOICES = Object.freeze({
    BD: 1,
    SN: 2,
    HH: 3,
    OH: 4,
    CP: 5,
    BELL: 10,
    MODAL: 12,
    SINE: 20,
    SAW: 21,
    SQUARE: 22,
    TRI: 23,
    BASS: 25,
    FM: 28,
    NOISE: 29,
  });

  const WORKLET_PROCESSOR_NAME = "flint-wasm-audio-processor";
  const FLINT_AUDIO_TELEMETRY_FLOATS = 32;
  const FLINT_AUDIO_TELEM_LAYOUT = Object.freeze({
    BPM_PHASE: 0,
    CYCLE_PHASE: 1,
    BEAT_PULSE: 2,
    BAR_INDEX: 3,
    KICK_ENV: 4,
    SNARE_ENV: 5,
    HAT_ENV: 6,
    SUB_BAND: 7,
    MID_BAND: 8,
    HIGH_BAND: 9,
    RMS: 10,
    PEAK: 11,
    LUFS: 12,
    ACTIVE_VOICES: 13,
    QOA_PLAYING: 14,
    QUANTUMS_RENDERED: 15,
    BAND_ENERGIES_BASE: 16, // 8 floats [16..23] matching AudioServer.reactive_telemetry().band_energies
    BUS_PEAKS_BASE: 24,     // 6 floats [24..29] matching AudioServer.reactive_telemetry().bus_peaks
    SPECTRAL_CENTROID_HZ: 30,
    TRUE_PEAK_DBTP: 31,
  });

  // Self-contained AudioWorkletProcessor source loaded via Blob URL (zero external files).
  const WORKLET_SOURCE = `
class FlintWasmAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ready = false;
    this.muted = false;
    this.wasm = null;
    this.mem = null;
    this.enginePtr = 0;
    this.outLPtr = 0;
    this.outRPtr = 0;
    this.telemPtr = 0;
    this.qoaStagingPtr = 0;
    this.qoaStagingCap = 65536;
    this.quanta = 0;
    this.telemInterval = 6; // ~62 Hz @ 48kHz / 128 frames
    // Fixed-capacity command ring drained on the audio thread (zero GC in steady state)
    this.ringCap = 256;
    this.ring = new Array(256);
    this.ringHead = 0;
    this.ringTail = 0;
    // 32-float reactive telemetry buffer aligned with native AudioServer.reactive_telemetry()
    this.telemFloats = 32;
    this.telemOut = new Float32Array(32);
    this.busGains = new Float32Array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    this.busMuted = new Uint8Array(6);
    this.busPeaks = new Float32Array(6);
    this.busRmsDb = new Float32Array([-100, -100, -100, -100, -100, -100]);
    this.activeRt60Sec = 0.18;
    this.integratedEnergySum = 0.0;
    this.integratedBlocks = 0;
    // 8 log-spaced band center frequencies (Hz) for Hann-windowed Goertzel spectrum parity
    this.bandFreqs = new Float32Array([60, 125, 250, 500, 1000, 2000, 4000, 8000]);
    this.hannWin = new Float32Array(128);
    this.monoScratch = new Float32Array(128);
    for (let i = 0; i < 128; i++) {
      this.hannWin[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / 127.0));
    }

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "init-wasm") {
        this._initWasm(msg.wasmBytes, msg.wasmModule);
      } else if (msg.type === "batch" && Array.isArray(msg.commands)) {
        for (let i = 0; i < msg.commands.length; i++) {
          this._enqueue(msg.commands[i]);
        }
      } else {
        this._enqueue(msg);
      }
    };
  }

  _enqueue(cmd) {
    const next = (this.ringTail + 1) & (this.ringCap - 1);
    if (next === this.ringHead) {
      // Drop oldest command on overflow to keep audio thread lock-free
      this.ringHead = (this.ringHead + 1) & (this.ringCap - 1);
    }
    this.ring[this.ringTail] = cmd;
    this.ringTail = next;
  }

  _mathImports() {
    const m = Math;
    const fmod = (a, b) => a % b;
    const exp2 = (x) => m.pow(2, x);
    const copysign = (x, y) => (y < 0 || (y === 0 && 1 / y < 0) ? -m.abs(x) : m.abs(x));
    const fmin = (x, y) => (Number.isNaN(x) ? y : Number.isNaN(y) ? x : m.min(x, y));
    const fmax = (x, y) => (Number.isNaN(x) ? y : Number.isNaN(y) ? x : m.max(x, y));
    const ops = {
      sin: m.sin, cos: m.cos, tan: m.tan,
      asin: m.asin, acos: m.acos, atan: m.atan, atan2: m.atan2,
      pow: m.pow, exp: m.exp, exp2, expm1: m.expm1,
      log: m.log, log2: m.log2, log10: m.log10, log1p: m.log1p,
      sqrt: m.sqrt, floor: m.floor, ceil: m.ceil, fabs: m.abs,
      fmod, hypot: m.hypot, fmin, fmax, copysign,
      fma: (a, b, c) => a * b + c,
      trunc: m.trunc, round: m.round, rint: m.round,
    };
    const env = {};
    for (const [k, fn] of Object.entries(ops)) {
      env[k] = env[k + "f"] = fn;
    }
    return { env };
  }

  async _initWasm(wasmBytes, wasmModule) {
    try {
      const imports = this._mathImports();
      let instance;
      if (wasmModule instanceof WebAssembly.Module) {
        instance = await WebAssembly.instantiate(wasmModule, imports);
      } else if (wasmBytes) {
        const res = await WebAssembly.instantiate(wasmBytes, imports);
        instance = res.instance;
      } else {
        return;
      }
      const ex = instance.exports;
      if (
        !ex ||
        !ex.memory ||
        typeof ex.flint_audio_init !== "function" ||
        typeof ex.flint_audio_render_128 !== "function"
      ) {
        this.port.postMessage({ type: "error", message: "Missing Flint WASM audio exports" });
        return;
      }
      this.wasm = ex;
      this.mem = ex.memory;

      const engBytes = typeof ex.flint_audio_engine_size === "function"
        ? (ex.flint_audio_engine_size() | 0)
        : 262144;
      const alignedEng = (engBytes + 63) & ~63;
      const rawHeapBase = ex.__heap_base !== undefined && ex.__heap_base !== null
        ? (typeof ex.__heap_base === "number" ? ex.__heap_base : Number(ex.__heap_base.value))
        : 65536;
      const baseOffset = ((Math.max(65536, Number.isFinite(rawHeapBase) ? (rawHeapBase | 0) : 65536) + 63) & ~63);
      const outBytes = 128 * 4;
      const telemBytes = this.telemFloats * 4;
      const needed = baseOffset + alignedEng + outBytes * 2 + telemBytes + this.qoaStagingCap + 4096;
      const curBytes = this.mem.buffer.byteLength;
      if (needed > curBytes) {
        const growPages = Math.ceil((needed - curBytes) / 65536);
        this.mem.grow(growPages);
      }

      this.enginePtr = baseOffset;
      this.outLPtr = this.enginePtr + alignedEng;
      this.outRPtr = this.outLPtr + outBytes;
      this.telemPtr = this.outRPtr + outBytes;
      this.qoaStagingPtr = this.telemPtr + telemBytes;

      const rc = ex.flint_audio_init(this.enginePtr, sampleRate);
      if (rc !== 0) {
        this.port.postMessage({ type: "error", message: "flint_audio_init failed: " + rc });
        return;
      }
      this.ready = true;
      this.port.postMessage({
        type: "ready",
        sampleRate,
        engineBytes: engBytes,
      });
    } catch (err) {
      this.port.postMessage({
        type: "error",
        message: err && err.message ? err.message : String(err),
      });
    }
  }

  _ensureQoaStaging(neededBytes) {
    if (neededBytes <= this.qoaStagingCap) return true;
    const maxCap = 64 * 1024 * 1024;
    if (!this.mem || neededBytes > maxCap) return false;
    const targetEnd = this.qoaStagingPtr + neededBytes + 4096;
    const curBytes = this.mem.buffer.byteLength;
    if (targetEnd > curBytes) {
      const growPages = Math.ceil((targetEnd - curBytes) / 65536);
      try {
        this.mem.grow(growPages);
      } catch (_err) {
        return false;
      }
    }
    this.qoaStagingCap = Math.max(0, this.mem.buffer.byteLength - this.qoaStagingPtr);
    return this.qoaStagingCap >= neededBytes;
  }

  _drainCommands() {
    while (this.ringHead !== this.ringTail) {
      const cmd = this.ring[this.ringHead];
      this.ring[this.ringHead] = null;
      this.ringHead = (this.ringHead + 1) & (this.ringCap - 1);
      if (!cmd) continue;

      if (cmd.type === "mute") {
        this.muted = Boolean(cmd.value);
        continue;
      }
      if (cmd.type === "telem-rate") {
        this.telemInterval = Math.max(1, cmd.quanta | 0);
        continue;
      }
      if (!this.ready || !this.wasm) continue;

      if (cmd.type === "note-on" && typeof this.wasm.flint_audio_note_on === "function") {
        this.wasm.flint_audio_note_on(
          this.enginePtr,
          (cmd.voiceKind | 0),
          Number(cmd.midiOrHz ?? 60),
          Number(cmd.velocity ?? 0.85),
          Number(cmd.pan ?? 0.0),
          Number(cmd.durationSec ?? 0.3)
        );
      } else if (cmd.type === "set-param" && typeof this.wasm.flint_audio_set_param === "function") {
        this.wasm.flint_audio_set_param(
          this.enginePtr,
          (cmd.paramId | 0),
          Number(cmd.value ?? 0)
        );
      } else if (cmd.type === "feed-qoa" && typeof this.wasm.flint_audio_feed_qoa === "function") {
        const bytes = cmd.bytes instanceof Uint8Array ? cmd.bytes : new Uint8Array(cmd.bytes || 0);
        if (bytes.byteLength >= 16 && this._ensureQoaStaging(bytes.byteLength)) {
          new Uint8Array(this.mem.buffer, this.qoaStagingPtr, bytes.byteLength).set(bytes);
          this.wasm.flint_audio_feed_qoa(
            this.enginePtr,
            this.qoaStagingPtr,
            bytes.byteLength | 0,
            Number(cmd.gain ?? 1.0),
            cmd.looping ? 1 : 0
          );
        } else if (bytes.byteLength >= 16) {
          this.port.postMessage({
            type: "error",
            message: "feed-qoa buffer (" + bytes.byteLength + " B) exceeded growable staging limit",
          });
        }
      } else if (cmd.type === "clear-pattern" && typeof this.wasm.flint_audio_clear_pattern === "function") {
        this.wasm.flint_audio_clear_pattern(
          this.enginePtr,
          Number(cmd.periodCycles ?? 1.0)
        );
      } else if (cmd.type === "add-step" && typeof this.wasm.flint_audio_add_step === "function") {
        this.wasm.flint_audio_add_step(
          this.enginePtr,
          Number(cmd.cyclePos ?? 0.0),
          (cmd.voiceKind | 0),
          Number(cmd.midiOrHz ?? 60),
          Number(cmd.velocity ?? 0.85),
          Number(cmd.pan ?? 0.0),
          Number(cmd.durationSec ?? 0.25)
        );
      } else if (cmd.type === "foley-hit" && typeof this.wasm.flint_audio_foley_hit === "function") {
        this.wasm.flint_audio_foley_hit(
          this.enginePtr,
          (cmd.materialId | 0),
          Number(cmd.impulse ?? 1.0),
          Number(cmd.massKg ?? 1.0),
          Number(cmd.pan ?? 0.0)
        );
      } else if (cmd.type === "set-listener-quat" && typeof this.wasm.flint_audio_set_listener_quat === "function") {
        this.wasm.flint_audio_set_listener_quat(
          this.enginePtr,
          Number(cmd.qx ?? 0.0),
          Number(cmd.qy ?? 0.0),
          Number(cmd.qz ?? 0.0),
          Number(cmd.qw ?? 1.0)
        );
      } else if (cmd.type === "set-biome" && typeof this.wasm.flint_audio_set_biome === "function") {
        this.wasm.flint_audio_set_biome(
          this.enginePtr,
          Number(cmd.windSpeed ?? 0.0),
          Number(cmd.rainIntensity ?? 0.0),
          Number(cmd.foliageDensity ?? 0.5),
          Number(cmd.windDirX ?? 1.0),
          Number(cmd.windDirZ ?? 0.0)
        );
      } else if (cmd.type === "set-vehicle" && typeof this.wasm.flint_audio_set_vehicle === "function") {
        this.wasm.flint_audio_set_vehicle(
          this.enginePtr,
          Number(cmd.rpm ?? 0.0),
          Number(cmd.throttle ?? 0.0),
          Number(cmd.tireSlip ?? 0.0),
          Number(cmd.speedMps ?? 0.0)
        );
      } else if (cmd.type === "foley-3d" && typeof this.wasm.flint_audio_foley_3d === "function") {
        this.wasm.flint_audio_foley_3d(
          this.enginePtr,
          (cmd.materialId | 0),
          Number(cmd.impulse ?? 1.0),
          Number(cmd.massKg ?? 1.0),
          Number(cmd.dirX ?? 0.0),
          Number(cmd.dirY ?? 0.0),
          Number(cmd.dirZ ?? 1.0)
        );
      } else if (cmd.type === "set-room-rt60" && typeof this.wasm.flint_audio_set_room_rt60 === "function") {
        const rt60 = Math.max(0.05, Math.min(12.0, Number(cmd.rt60Sec ?? 1.0)));
        this.activeRt60Sec = rt60;
        this.wasm.flint_audio_set_room_rt60(
          this.enginePtr,
          rt60,
          Number(cmd.wet ?? 0.24)
        );
      } else if (cmd.type === "set-bus") {
        const busId = (cmd.busId | 0);
        const gain = Number(cmd.gain ?? 1.0);
        const muted = cmd.muted ? 1 : 0;
        if (busId >= 0 && busId < 6) {
          this.busGains[busId] = Math.max(0.0, gain);
          this.busMuted[busId] = muted;
        }
        if (typeof this.wasm.flint_audio_set_bus === "function") {
          this.wasm.flint_audio_set_bus(this.enginePtr, busId, gain, muted);
        } else if (typeof this.wasm.flint_audio_set_param === "function" && busId >= 0 && busId < 6) {
          this.wasm.flint_audio_set_param(this.enginePtr, 32 + busId, muted ? 0.0 : gain);
        }
      } else if (cmd.type === "reset") {
        this.activeRt60Sec = 0.18;
        this.integratedEnergySum = 0.0;
        this.integratedBlocks = 0;
        this.wasm.flint_audio_init(this.enginePtr, sampleRate);
      }
    }
  }

  _analyzeQuantumTelemetry(viewL, viewR, wasmFilled) {
    const sr = typeof sampleRate === "number" && sampleRate > 0 ? sampleRate : 48000;
    let peak4x = 0.0;
    let sumSq = 0.0;
    for (let i = 0; i < 128; i++) {
      const l = viewL[i];
      const r = viewR ? viewR[i] : l;
      const mono = 0.5 * (l + r);
      this.monoScratch[i] = mono * this.hannWin[i];
      sumSq += 0.5 * (l * l + r * r);
      const a = Math.max(Math.abs(l), Math.abs(r));
      if (a > peak4x) peak4x = a;
      if (i > 0) {
        // 4x linear/midpoint inter-sample peak estimate for BS.1770 true-peak dBTP
        const ml = 0.5 * (viewL[i - 1] + l);
        const mr = viewR ? 0.5 * (viewR[i - 1] + r) : ml;
        const ma = Math.max(Math.abs(ml), Math.abs(mr));
        if (ma > peak4x) peak4x = ma;
      }
    }
    const rmsBlock = Math.sqrt(sumSq / 128.0);
    if (rmsBlock > 1e-5) {
      this.integratedEnergySum += sumSq / 128.0;
      this.integratedBlocks += 1;
    }

    // Fill indices [16..23]: 8-band Hann-windowed Goertzel spectrum when WASM returns < 24 floats
    let centroidNum = 0.0;
    let centroidDen = 0.0;
    for (let bi = 0; bi < 8; bi++) {
      const freq = this.bandFreqs[bi];
      let energy = wasmFilled > 16 + bi ? this.telemOut[16 + bi] : 0.0;
      if (wasmFilled <= 16 + bi) {
        const omega = (2.0 * Math.PI * freq) / sr;
        const coeff = 2.0 * Math.cos(omega);
        let s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (let i = 0; i < 128; i++) {
          s0 = this.monoScratch[i] + coeff * s1 - s2;
          s2 = s1;
          s1 = s0;
        }
        const power = Math.max(0.0, s1 * s1 + s2 * s2 - coeff * s1 * s2);
        energy = Math.min(1.0, Math.sqrt(power) * (2.0 / 128.0));
        this.telemOut[16 + bi] = energy;
      }
      centroidNum += freq * energy;
      centroidDen += energy;
    }

    // Fill indices [24..29]: 6-bus peak metering (Master, SFX, Music, Voice, Ambient, UI)
    const busWeights = [
      Math.max(peak4x, this.telemOut[11]),
      Math.max(this.telemOut[4], this.telemOut[5], this.telemOut[11] * 0.6),
      Math.max(this.telemOut[7], this.telemOut[8], this.telemOut[10]),
      Math.max(this.telemOut[19], this.telemOut[20]),
      Math.max(this.telemOut[16], this.telemOut[23]),
      Math.max(this.telemOut[6], this.telemOut[22]),
    ];
    for (let b = 0; b < 6; b++) {
      const effGain = this.busMuted[b] ? 0.0 : this.busGains[b];
      const pk = wasmFilled > 24 + b ? this.telemOut[24 + b] : Math.min(1.0, busWeights[b] * effGain);
      this.telemOut[24 + b] = pk;
      this.busPeaks[b] = pk;
      const rmsBus = Math.max(1e-5, pk * 0.70710678);
      this.busRmsDb[b] = rmsBus > 1e-5 ? Math.max(-100.0, 20.0 * Math.log10(rmsBus)) : -100.0;
    }

    // Index 30: spectral_centroid_hz; Index 31: true_peak_dbtp
    if (wasmFilled <= 30) {
      this.telemOut[30] = centroidDen > 1e-6 ? (centroidNum / centroidDen) : 0.0;
    }
    if (wasmFilled <= 31) {
      this.telemOut[31] = peak4x > 1e-5 ? Math.max(-100.0, 20.0 * Math.log10(peak4x)) : -100.0;
    }
  }

  process(_inputs, outputs) {
    this._drainCommands();
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const chL = out[0];
    const chR = out.length > 1 ? out[1] : null;

    if (!this.ready || this.muted || !this.wasm || chL.length !== 128) {
      chL.fill(0);
      if (chR) chR.fill(0);
      return true;
    }

    const rendered = this.wasm.flint_audio_render_128(this.enginePtr, this.outLPtr, this.outRPtr);
    let viewL = null;
    let viewR = null;
    if (rendered === 128) {
      const buf = this.mem.buffer;
      viewL = new Float32Array(buf, this.outLPtr, 128);
      viewR = new Float32Array(buf, this.outRPtr, 128);
      chL.set(viewL);
      if (chR) chR.set(viewR);
    } else {
      chL.fill(0);
      if (chR) chR.fill(0);
    }

    this.quanta += 1;
    if (
      (this.quanta % this.telemInterval) === 0 &&
      typeof this.wasm.flint_audio_get_telemetry === "function"
    ) {
      const n = this.wasm.flint_audio_get_telemetry(this.enginePtr, this.telemPtr, this.telemFloats);
      if (n > 0) {
        const filled = Math.min(this.telemFloats, n);
        const view = new Float32Array(this.mem.buffer, this.telemPtr, filled);
        this.telemOut.set(view);
        if (viewL) {
          this._analyzeQuantumTelemetry(viewL, viewR, filled);
        }
        const intLufs = this.integratedBlocks > 0
          ? Math.max(-100.0, -0.691 + 10.0 * Math.log10(Math.max(1e-10, this.integratedEnergySum / this.integratedBlocks)))
          : -100.0;
        const bandEnergies = [
          this.telemOut[16], this.telemOut[17], this.telemOut[18], this.telemOut[19],
          this.telemOut[20], this.telemOut[21], this.telemOut[22], this.telemOut[23],
        ];
        const busPeaks = [
          this.telemOut[24], this.telemOut[25], this.telemOut[26],
          this.telemOut[27], this.telemOut[28], this.telemOut[29],
        ];
        const busRmsDb = [
          this.busRmsDb[0], this.busRmsDb[1], this.busRmsDb[2],
          this.busRmsDb[3], this.busRmsDb[4], this.busRmsDb[5],
        ];
        this.port.postMessage({
          type: "telemetry",
          bpmPhase: this.telemOut[0],
          cyclePhase: this.telemOut[1],
          beatPulse: this.telemOut[2],
          barIndex: this.telemOut[3] | 0,
          kickEnv: this.telemOut[4],
          snareEnv: this.telemOut[5],
          hatEnv: this.telemOut[6],
          subBand: this.telemOut[7],
          midBand: this.telemOut[8],
          highBand: this.telemOut[9],
          rms: this.telemOut[10],
          peak: this.telemOut[11],
          lufs: this.telemOut[12],
          momentaryLufs: this.telemOut[12],
          integratedLufs: intLufs,
          activeVoices: this.telemOut[13] | 0,
          qoaPlaying: this.telemOut[14] > 0.5,
          quantumsRendered: this.telemOut[15] | 0,
          bandEnergies,
          busPeaks,
          busRmsDb,
          spectralCentroidHz: this.telemOut[30],
          truePeakDbtp: this.telemOut[31],
          activeRt60Sec: this.activeRt60Sec,
          raw: Array.from(this.telemOut),
        });
      }
    }
    return true;
  }
}
registerProcessor(${JSON.stringify(WORKLET_PROCESSOR_NAME)}, FlintWasmAudioProcessor);
`;

  function decodeBase64(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  }

  function createDefaultTelemetry() {
    return {
      bpmPhase: 0,
      cyclePhase: 0,
      beatPulse: 0,
      barIndex: 0,
      kickEnv: 0,
      snareEnv: 0,
      hatEnv: 0,
      subBand: 0,
      midBand: 0,
      highBand: 0,
      rms: 0,
      peak: 0,
      lufs: -100,
      momentaryLufs: -100,
      integratedLufs: -100,
      activeVoices: 0,
      qoaPlaying: false,
      quantumsRendered: 0,
      bandEnergies: [0, 0, 0, 0, 0, 0, 0, 0],
      busPeaks: [0, 0, 0, 0, 0, 0],
      busRmsDb: [-100, -100, -100, -100, -100, -100],
      spectralCentroidHz: 0,
      truePeakDbtp: -100,
      activeRt60Sec: 0.18,
      raw: new Float32Array(FLINT_AUDIO_TELEMETRY_FLOATS),
    };
  }

  function createFlintAudioWorklet(options = {}) {
    let ctx = null;
    let node = null;
    let masterGain = null;
    let blobUrl = null;
    let muted = false;
    let ready = false;
    let starting = null;
    let wasmPayload = options.wasmBytes || null;
    let telemetry = createDefaultTelemetry();
    const pendingCommands = [];
    const telemetryListeners = new Set();

    if (!wasmPayload && typeof options.wasmBase64 === "string" && options.wasmBase64.length > 0) {
      wasmPayload = decodeBase64(options.wasmBase64);
    }

    function sendOrQueue(cmd, transfer) {
      if (node && ready) {
        if (transfer && transfer.length > 0) {
          node.port.postMessage(cmd, transfer);
        } else {
          node.port.postMessage(cmd);
        }
      } else {
        pendingCommands.push({ cmd, transfer: transfer || null });
      }
    }

    function flushPending() {
      if (!node || !ready || pendingCommands.length === 0) return;
      const simple = [];
      while (pendingCommands.length > 0) {
        const entry = pendingCommands.shift();
        if (entry.transfer && entry.transfer.length > 0) {
          if (simple.length > 0) {
            node.port.postMessage({ type: "batch", commands: simple.splice(0, simple.length) });
          }
          node.port.postMessage(entry.cmd, entry.transfer);
        } else {
          simple.push(entry.cmd);
        }
      }
      if (simple.length > 0) {
        node.port.postMessage({ type: "batch", commands: simple });
      }
    }

    async function initContext() {
      if (node) return node;
      if (starting) return starting;
      starting = (async () => {
        const AudioCtx = root.AudioContext || root.webkitAudioContext;
        if (!AudioCtx) {
          throw new Error("Web Audio API unavailable");
        }
        ctx = new AudioCtx({
          latencyHint: options.latencyHint || "interactive",
          sampleRate: options.sampleRate || 48000,
        });
        if (!ctx.audioWorklet) {
          throw new Error("AudioWorklet API unavailable (requires secure context)");
        }
        const blob = new Blob([WORKLET_SOURCE], { type: "application/javascript" });
        blobUrl = URL.createObjectURL(blob);
        try {
          await ctx.audioWorklet.addModule(blobUrl);
        } finally {
          URL.revokeObjectURL(blobUrl);
          blobUrl = null;
        }

        node = new AudioWorkletNode(ctx, WORKLET_PROCESSOR_NAME, {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [2],
        });
        masterGain = ctx.createGain();
        masterGain.gain.value = typeof options.gain === "number" ? options.gain : 0.9;
        node.connect(masterGain).connect(ctx.destination);

        node.port.onmessage = (ev) => {
          const msg = ev.data;
          if (!msg || typeof msg !== "object") return;
          if (msg.type === "ready") {
            ready = true;
            if (muted) {
              node.port.postMessage({ type: "mute", value: true });
            }
            flushPending();
            if (typeof options.onReady === "function") {
              options.onReady(msg);
            }
          } else if (msg.type === "telemetry") {
            telemetry = {
              bpmPhase: msg.bpmPhase,
              cyclePhase: msg.cyclePhase,
              beatPulse: msg.beatPulse,
              barIndex: msg.barIndex,
              kickEnv: msg.kickEnv,
              snareEnv: msg.snareEnv,
              hatEnv: msg.hatEnv,
              subBand: msg.subBand,
              midBand: msg.midBand,
              highBand: msg.highBand,
              rms: msg.rms,
              peak: msg.peak,
              lufs: msg.lufs,
              momentaryLufs: msg.momentaryLufs ?? msg.lufs,
              integratedLufs: msg.integratedLufs ?? -100,
              activeVoices: msg.activeVoices,
              qoaPlaying: msg.qoaPlaying,
              quantumsRendered: msg.quantumsRendered,
              bandEnergies: Array.isArray(msg.bandEnergies) ? msg.bandEnergies.slice(0, 8) : [0, 0, 0, 0, 0, 0, 0, 0],
              busPeaks: Array.isArray(msg.busPeaks) ? msg.busPeaks.slice(0, 6) : [0, 0, 0, 0, 0, 0],
              busRmsDb: Array.isArray(msg.busRmsDb) ? msg.busRmsDb.slice(0, 6) : [-100, -100, -100, -100, -100, -100],
              spectralCentroidHz: Number(msg.spectralCentroidHz) || 0,
              truePeakDbtp: Number.isFinite(msg.truePeakDbtp) ? msg.truePeakDbtp : -100,
              activeRt60Sec: Number.isFinite(msg.activeRt60Sec) ? msg.activeRt60Sec : 0.18,
              raw: msg.raw ? Float32Array.from(msg.raw) : new Float32Array(FLINT_AUDIO_TELEMETRY_FLOATS),
            };
            for (const fn of telemetryListeners) {
              try { fn(telemetry); } catch (_) {}
            }
          } else if (msg.type === "error" && typeof options.onError === "function") {
            options.onError(new Error(msg.message || "AudioWorklet error"));
          }
        };

        if (wasmPayload) {
          loadWasm(wasmPayload);
        }
        return node;
      })();
      try {
        return await starting;
      } finally {
        starting = null;
      }
    }

    function loadWasm(bytesOrModule) {
      wasmPayload = bytesOrModule;
      if (!node) return;
      if (bytesOrModule instanceof WebAssembly.Module) {
        node.port.postMessage({ type: "init-wasm", wasmModule: bytesOrModule });
      } else {
        const copy = bytesOrModule instanceof Uint8Array
          ? bytesOrModule.slice().buffer
          : new Uint8Array(bytesOrModule).buffer;
        node.port.postMessage({ type: "init-wasm", wasmBytes: copy }, [copy]);
      }
    }

    async function wake() {
      if (muted || (typeof document !== "undefined" && document.hidden)) return false;
      await initContext();
      if (ctx && ctx.state !== "running") {
        await ctx.resume();
      }
      return Boolean(ctx && ctx.state === "running");
    }

    function noteOn(voiceKind, midiOrHz = 60, velocity = 0.85, pan = 0.0, durationSec = 0.3) {
      sendOrQueue({
        type: "note-on",
        voiceKind: voiceKind | 0,
        midiOrHz,
        velocity,
        pan,
        durationSec,
      });
    }

    function setParam(paramId, value) {
      sendOrQueue({ type: "set-param", paramId: paramId | 0, value });
    }

    function feedQoa(qoaBytes, gain = 1.0, looping = false) {
      const view = qoaBytes instanceof Uint8Array ? qoaBytes.slice() : new Uint8Array(qoaBytes);
      const buf = view.buffer;
      sendOrQueue({ type: "feed-qoa", bytes: view, gain, looping: Boolean(looping) }, [buf]);
    }

    function clearPattern(periodCycles = 1.0) {
      sendOrQueue({ type: "clear-pattern", periodCycles: Number(periodCycles) || 1.0 });
    }

    function addStep(cyclePos, voiceKind, midiOrHz = 60, velocity = 0.85, pan = 0.0, durationSec = 0.25) {
      sendOrQueue({
        type: "add-step",
        cyclePos: Number(cyclePos) || 0.0,
        voiceKind: voiceKind | 0,
        midiOrHz,
        velocity,
        pan,
        durationSec,
      });
    }

    function foleyHit(materialId, impulse = 1.0, massKg = 1.0, pan = 0.0) {
      sendOrQueue({
        type: "foley-hit",
        materialId: materialId | 0,
        impulse,
        massKg,
        pan,
      });
    }

    function setListenerQuat(qx = 0.0, qy = 0.0, qz = 0.0, qw = 1.0) {
      sendOrQueue({ type: "set-listener-quat", qx, qy, qz, qw });
    }

    function setBiome(windSpeed = 0.0, rainIntensity = 0.0, foliageDensity = 0.5, windDirX = 1.0, windDirZ = 0.0) {
      sendOrQueue({ type: "set-biome", windSpeed, rainIntensity, foliageDensity, windDirX, windDirZ });
    }

    function setVehicle(rpm = 0.0, throttle = 0.0, tireSlip = 0.0, speedMps = 0.0) {
      sendOrQueue({ type: "set-vehicle", rpm, throttle, tireSlip, speedMps });
    }

    function foley3D(materialId, impulse = 1.0, massKg = 1.0, dirX = 0.0, dirY = 0.0, dirZ = 1.0) {
      sendOrQueue({
        type: "foley-3d",
        materialId: materialId | 0,
        impulse,
        massKg,
        dirX,
        dirY,
        dirZ,
      });
    }

    function setRoomRt60(rt60Sec = 1.0, wet = 0.24) {
      sendOrQueue({ type: "set-room-rt60", rt60Sec, wet });
    }

    function setBus(busId, gain = 1.0, muted = false) {
      sendOrQueue({ type: "set-bus", busId: busId | 0, gain: Number(gain), muted: Boolean(muted) });
    }

    function flushBatch(commands) {
      if (!Array.isArray(commands) || commands.length === 0) return;
      if (node && ready) {
        node.port.postMessage({ type: "batch", commands });
      } else {
        for (let i = 0; i < commands.length; i++) {
          pendingCommands.push({ cmd: commands[i], transfer: null });
        }
      }
    }

    function mute(value) {
      muted = Boolean(value);
      if (node) {
        node.port.postMessage({ type: "mute", value: muted });
      }
      if (ctx) {
        if (muted) {
          ctx.suspend().catch(() => {});
        } else {
          ctx.resume().catch(() => {});
        }
      }
    }

    function onTelemetry(fn) {
      if (typeof fn !== "function") return () => {};
      telemetryListeners.add(fn);
      return () => telemetryListeners.delete(fn);
    }

    const onVisibility = () => {
      if (typeof document === "undefined") return;
      if (document.hidden) {
        if (ctx) ctx.suspend().catch(() => {});
      } else if (ctx && !muted) {
        ctx.resume().catch(() => {});
      }
    };
    if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
      document.addEventListener("visibilitychange", onVisibility);
    }

    function dispose() {
      if (typeof document !== "undefined" && typeof document.removeEventListener === "function") {
        document.removeEventListener("visibilitychange", onVisibility);
      }
      if (blobUrl) {
        URL.revokeObjectURL(blobUrl);
        blobUrl = null;
      }
      if (node) {
        try { node.disconnect(); } catch (_) {}
        node = null;
      }
      if (masterGain) {
        try { masterGain.disconnect(); } catch (_) {}
        masterGain = null;
      }
      if (ctx) {
        ctx.close().catch(() => {});
        ctx = null;
      }
      ready = false;
      pendingCommands.length = 0;
      telemetryListeners.clear();
    }

    return {
      PARAMS: FLINT_AUDIO_PARAMS,
      BUSES: FLINT_AUDIO_BUSES,
      VOICES: FLINT_AUDIO_VOICES,
      WORKLET_SOURCE,
      wake,
      loadWasm,
      noteOn,
      setParam,
      setBus,
      feedQoa,
      clearPattern,
      addStep,
      foleyHit,
      setListenerQuat,
      setBiome,
      setVehicle,
      foley3D,
      setRoomRt60,
      flushBatch,
      mute,
      onTelemetry,
      getTelemetry: () => ({ ...telemetry }),
      get ready() { return ready; },
      get running() { return Boolean(ctx && ctx.state === "running" && !muted); },
      dispose,
    };
  }

  root.FlintAudioWorklet = {
    createFlintAudioWorklet,
    FLINT_AUDIO_PARAMS,
    FLINT_AUDIO_BUSES,
    FLINT_AUDIO_VOICES,
    FLINT_AUDIO_TELEMETRY_FLOATS,
    FLINT_AUDIO_TELEM_LAYOUT,
    WORKLET_PROCESSOR_NAME,
    WORKLET_SOURCE,
  };
  root.createFlintAudioWorklet = createFlintAudioWorklet;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = root.FlintAudioWorklet;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
