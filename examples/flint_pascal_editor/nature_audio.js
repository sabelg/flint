// Flint Pascal — 100% Local Procedural WebAudio Nature Soundscape (Zero MP3s, Zero API Keys)
// Synthesizes gentle lakeside water lapping, soft woodland wind breeze, and subtle stereo birdsong.

export class ProceduralNatureAudio {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.running = false;
    this.birdTimer = null;
  }

  toggle() {
    if (this.running) {
      this.stop();
      return false;
    }
    this.start();
    return true;
  }

  start() {
    if (this.running) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    if (!this.ctx) {
      this.ctx = new AudioCtx();
      this.master = this.ctx.createGain();
      this.master.gain.value = 0.0;
      this.master.connect(this.ctx.destination);
      this._buildNoiseBeds();
    }
    if (this.ctx.state === "suspended") this.ctx.resume();
    const now = this.ctx.currentTime;
    this.master.gain.cancelScheduledValues(now);
    this.master.gain.setTargetAtTime(0.32, now, 0.8);
    this.running = true;
    this._scheduleBird();
  }

  stop() {
    if (!this.running || !this.ctx) return;
    const now = this.ctx.currentTime;
    this.master.gain.cancelScheduledValues(now);
    this.master.gain.setTargetAtTime(0.0, now, 0.4);
    this.running = false;
    if (this.birdTimer) { clearTimeout(this.birdTimer); this.birdTimer = null; }
  }

  _createPinkNoiseBuffer(seconds = 4) {
    const sr = this.ctx.sampleRate;
    const len = sr * seconds;
    const buf = this.ctx.createBuffer(2, len, sr);
    for (let ch = 0; ch < 2; ch++) {
      const data = buf.getChannelData(ch);
      let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
      for (let i = 0; i < len; i++) {
        const w = Math.random() * 2 - 1;
        b0 = 0.99886 * b0 + w * 0.0555179;
        b1 = 0.99332 * b1 + w * 0.0750759;
        b2 = 0.96900 * b2 + w * 0.1538520;
        b3 = 0.86650 * b3 + w * 0.3104856;
        b4 = 0.55000 * b4 + w * 0.5329522;
        b5 = -0.7616 * b5 - w * 0.0168980;
        data[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.05;
        b6 = w * 0.115926;
      }
    }
    return buf;
  }

  _buildNoiseBeds() {
    const pink = this._createPinkNoiseBuffer(5);

    // 1. Gentle Lakeside Water Lapping (LFO-modulated bandpass pink noise)
    const waterSrc = this.ctx.createBufferSource();
    waterSrc.buffer = pink; waterSrc.loop = true;
    const waterFilter = this.ctx.createBiquadFilter();
    waterFilter.type = "bandpass"; waterFilter.frequency.value = 520; waterFilter.Q.value = 0.85;
    const waterGain = this.ctx.createGain();
    waterGain.gain.value = 0.42;
    const waveLfo = this.ctx.createOscillator();
    waveLfo.frequency.value = 0.17;
    const waveLfoGain = this.ctx.createGain();
    waveLfoGain.gain.value = 220;
    waveLfo.connect(waveLfoGain); waveLfoGain.connect(waterFilter.frequency);
    waterSrc.connect(waterFilter); waterFilter.connect(waterGain); waterGain.connect(this.master);
    waterSrc.start(); waveLfo.start();

    // 2. Soft Forest Wind Rustling Through Birch & Pine Canopy
    const windSrc = this.ctx.createBufferSource();
    windSrc.buffer = pink; windSrc.loop = true;
    const windFilter = this.ctx.createBiquadFilter();
    windFilter.type = "lowpass"; windFilter.frequency.value = 260; windFilter.Q.value = 1.2;
    const windGain = this.ctx.createGain();
    windGain.gain.value = 0.38;
    const windLfo = this.ctx.createOscillator();
    windLfo.frequency.value = 0.09;
    const windLfoG = this.ctx.createGain();
    windLfoG.gain.value = 110;
    windLfo.connect(windLfoG); windLfoG.connect(windFilter.frequency);
    windSrc.connect(windFilter); windFilter.connect(windGain); windGain.connect(this.master);
    windSrc.start(); windLfo.start();
  }

  _scheduleBird() {
    if (!this.running) return;
    const delayMs = 2400 + Math.random() * 4800;
    this.birdTimer = setTimeout(() => {
      if (!this.running) return;
      this._playChirp();
      this._scheduleBird();
    }, delayMs);
  }

  _playChirp() {
    if (!this.ctx || !this.running) return;
    const now = this.ctx.currentTime;
    const notes = 2 + Math.floor(Math.random() * 3);
    const baseFreq = 2600 + Math.random() * 1400;
    const pan = this.ctx.createStereoPanner ? this.ctx.createStereoPanner() : null;
    if (pan) { pan.pan.value = Math.random() * 1.4 - 0.7; pan.connect(this.master); }
    const dest = pan || this.master;

    for (let k = 0; k < notes; k++) {
      const t0 = now + k * 0.14;
      const osc = this.ctx.createOscillator();
      const g = this.ctx.createGain();
      osc.type = "sine";
      const f0 = baseFreq * (1 + (Math.random() - 0.5) * 0.16);
      osc.frequency.setValueAtTime(f0, t0);
      osc.frequency.exponentialRampToValueAtTime(f0 * (1.18 + Math.random() * 0.15), t0 + 0.055);
      osc.frequency.exponentialRampToValueAtTime(f0 * 0.92, t0 + 0.11);
      g.gain.setValueAtTime(0.0001, t0);
      g.gain.linearRampToValueAtTime(0.065, t0 + 0.025);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.12);
      osc.connect(g); g.connect(dest);
      osc.start(t0); osc.stop(t0 + 0.13);
    }
  }
}
