// A sketch can share one listener with the viewer camera and place sources in world metres.
function createFlintSpatialAudio() {
  let ctx, muted=false, master, portalFilter, convolver, reverbWetGain;
  const BUS_NAMES = ["master", "sfx", "music", "voice", "ambient", "ui"];
  const buses = {};
  const busState = {
    master: { gain: 0.8, muted: false },
    sfx: { gain: 1.0, muted: false },
    music: { gain: 1.0, muted: false },
    voice: { gain: 1.0, muted: false },
    ambient: { gain: 1.0, muted: false },
    ui: { gain: 1.0, muted: false },
  };
  let portalOpenness = 1.0;
  let roomRt60Sec = 0.8;
  let roomWetMix = 0.2;
  let builtRt60Sec = -1;
  const samples=new Map(), recorded=new Map();
  let scheduled=false;
  function resolveBusName(bus) {
    if (typeof bus === "number") return BUS_NAMES[bus | 0] || "sfx";
    if (typeof bus === "string" && busState[bus]) return bus;
    return "sfx";
  }
  function applyBusState(name) {
    const node = buses[name];
    const st = busState[name];
    if (!node || !st || !ctx) return;
    const g = st.muted ? 0.0 : st.gain;
    node.gain.setTargetAtTime(Math.max(0, Math.min(2, g)), ctx.currentTime, 0.015);
  }
  function applyPortalState() {
    if (!portalFilter || !ctx) return;
    const hz = 450 + Math.pow(Math.max(0, Math.min(1, portalOpenness)), 1.6) * 19550;
    portalFilter.frequency.setTargetAtTime(hz, ctx.currentTime, 0.025);
  }
  function buildExponentialReverbIr(audioCtx, rt60Sec) {
    const sr = audioCtx.sampleRate || 48000;
    const dur = Math.max(0.1, Math.min(6.0, rt60Sec));
    const len = Math.max(64, Math.ceil(sr * dur));
    const buf = audioCtx.createBuffer(2, len, sr);
    const decayRate = 6.907755278982137 / dur; // ln(1000) / RT60 -> -60 dB at rt60Sec
    const preDelay = Math.min(len - 1, Math.floor(sr * 0.012));
    const attack = Math.max(1, Math.floor(sr * 0.005));
    for (let ch = 0; ch < 2; ch++) {
      const data = buf.getChannelData(ch);
      let seed = (ch === 0 ? 0x12345678 : 0x9E3779B9) >>> 0;
      let lp = 0.0;
      for (let i = 0; i < len; i++) {
        if (i < preDelay) {
          data[i] = 0.0;
          continue;
        }
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        const white = (seed / 2147483648.0) - 1.0;
        const t = (i - preDelay) / sr;
        const env = Math.min(1.0, (i - preDelay) / attack) * Math.exp(-decayRate * t);
        // Gentle air-absorption lowpass darkening as tail decays
        const alpha = Math.max(0.15, 0.85 - 0.55 * Math.min(1.0, t / dur));
        lp += alpha * (white - lp);
        data[i] = lp * env * 0.35;
      }
    }
    return buf;
  }
  function applyRoomReverbState(forceIr = false) {
    if (!ctx || !convolver || !reverbWetGain) return;
    if (forceIr || Math.abs(builtRt60Sec - roomRt60Sec) > 0.01) {
      convolver.buffer = buildExponentialReverbIr(ctx, roomRt60Sec);
      builtRt60Sec = roomRt60Sec;
    }
    reverbWetGain.gain.setTargetAtTime(Math.max(0, Math.min(1.0, roomWetMix)), ctx.currentTime, 0.03);
  }
  function decodeSamples() {
    if(scheduled)return;
    scheduled=true;
    const bank=document.querySelector("#flint-audio-bank");
    if(!bank)return;
    const paths=JSON.parse(bank.textContent);
    for(const [kind,data] of Object.entries(paths)){
      const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));
      ctx.decodeAudioData(bytes.buffer).then(buffer=>recorded.set(kind,buffer)).catch(()=>{});
    }
  }
  let camera;
  const ended=new Set();
  function listener(eye,forward,up) {
    camera=[eye,forward,up];
    if(ctx?.state!=="running")return;
    ctx.listener.setPosition(...eye);
    ctx.listener.setOrientation(...forward,...up);
  }
  globalThis.flintAudioCamera=listener;
  function wake() {
    if(muted||document.hidden)return;
    try {
      if(!ctx) {
        ctx=new AudioContext();
        master=ctx.createGain();master.gain.value=busState.master.muted?0:busState.master.gain;
        portalFilter=ctx.createBiquadFilter();portalFilter.type="lowpass";portalFilter.Q.value=0.707;
        portalFilter.connect(master);master.connect(ctx.destination);
        convolver=ctx.createConvolver();convolver.normalize=true;
        reverbWetGain=ctx.createGain();reverbWetGain.gain.value=roomWetMix;
        portalFilter.connect(convolver);convolver.connect(reverbWetGain);reverbWetGain.connect(master);
        buses.master = master;
        for (const name of BUS_NAMES) {
          if (name === "master") continue;
          const g = ctx.createGain();
          g.gain.value = busState[name].muted ? 0 : busState[name].gain;
          g.connect(name === "sfx" || name === "ambient" || name === "voice" ? portalFilter : master);
          buses[name] = g;
        }
        applyPortalState();
        applyRoomReverbState(true);
      }
      decodeSamples();
      ctx.resume().then(()=>{if(camera)listener(...camera)}).catch(()=>{});
    } catch {}
  }
  function setBus(bus, gain=1.0, isMuted=false) {
    const name = resolveBusName(bus);
    busState[name].gain = Math.max(0, Math.min(2, Number(gain)));
    busState[name].muted = Boolean(isMuted);
    applyBusState(name);
  }
  function setPortalOpenness(openness=1.0) {
    portalOpenness = Math.max(0, Math.min(1, Number(openness)));
    applyPortalState();
  }
  function setRoomRt60(rt60Sec=0.8, wet=0.2) {
    roomRt60Sec = Math.max(0.08, Math.min(6.0, Number(rt60Sec)));
    roomWetMix = Math.max(0, Math.min(1.0, Number(wet)));
    applyRoomReverbState(false);
  }
  function emitter(x,y,z,bus="sfx") {
    if(!ctx||muted||document.hidden)return;
    const node=ctx.createPanner();
    try{node.panningModel="HRTF";}catch{node.panningModel="equalpower";}
    node.distanceModel="inverse";node.refDistance=2;node.rolloffFactor=.65;
    node.setPosition(x,y,z);
    const dst = buses[resolveBusName(bus)] || master;
    node.connect(dst);return node;
  }
  function tones(x,z,partials,duration) {
    if(ctx?.state!=="running"||!partials.length)return;
    const out=emitter(x,1.4,z);
    if(!out)return;
    let left=partials.length;
    for(const [hz,volume] of partials) {
      const osc=ctx.createOscillator(),gain=ctx.createGain(),t=ctx.currentTime;
      osc.frequency.value=hz;gain.gain.setValueAtTime(.0001,t);
      gain.gain.exponentialRampToValueAtTime(volume,t+.012);
      gain.gain.exponentialRampToValueAtTime(.0001,t+duration);
      osc.connect(gain).connect(out);
      osc.onended=()=>{osc.disconnect();gain.disconnect();if(!--left)out.disconnect()};
      osc.start();osc.stop(t+duration+.02);
    }
  }
  function surface(kind,x,z,volume=1) {
    if(ctx?.state!=="running")return;
    const out=emitter(x,.15,z);
    if(!out)return;
    // A short modal strike and filtered grit give each surface its own envelope.
    const palettes={wood:[124,247,.16,.07,.18],gravel:[70,590,.61,.41,.16],
      stone:[650,1210,.08,.27,.14],water:[260,1230,.36,.24,.31]};
    const [low,high,grit,colour,length]=palettes[kind]||palettes.gravel;
    if(!recorded.has(kind)&&!samples.has(kind)) {
      const sr=ctx.sampleRate,buf=ctx.createBuffer(1,Math.ceil(sr*length),sr),a=buf.getChannelData(0);
      let random=1637,smooth=0;
      for(let i=0;i<a.length;i++) {
        random=(Math.imul(random,1664525)+1013904223)>>>0;
        smooth+=colour*((random/2147483648-1)-smooth);
        const t=i/sr, phase=kind==="water"?t*(.75+1.2*t):t;
        const modes=.5*Math.sin(6.283*low*phase)+.22*Math.sin(6.283*high*phase);
        a[i]=Math.min(1,t*850)*Math.exp(-5*t/length)*((1-grit)*modes+grit*smooth);
      }
      samples.set(kind,buf);
    }
    const source=ctx.createBufferSource(),gain=ctx.createGain();
    source.buffer=recorded.get(kind)||samples.get(kind);gain.gain.value=Math.min(.8,volume)*.55;
    source.connect(gain).connect(out);source.onended=()=>{source.disconnect();gain.disconnect();out.disconnect()};
    source.start();
  }
  function motor(x,y,z,{frequency=47,gain=.07}={}) {
    const out=emitter(x,y,z);
    if(!out)return;
    const osc=ctx.createOscillator(),amp=ctx.createGain(),filter=ctx.createBiquadFilter();
    osc.type="sawtooth";osc.frequency.value=frequency;filter.type="lowpass";filter.frequency.value=260;
    amp.gain.value=gain;osc.connect(filter).connect(amp).connect(out);osc.start();
    function stop(){if(!ended.delete(stop))return;osc.stop();osc.disconnect();filter.disconnect();amp.disconnect();out.disconnect()}
    ended.add(stop);
    return {setPosition:(x,y,z)=>out.setPosition(x,y,z),setFrequency:hz=>osc.frequency.setTargetAtTime(Math.max(12,hz),ctx.currentTime,.08),stop};
  }
  const visibility=()=>{if(document.hidden){ctx?.suspend().catch(()=>{})}else if(ctx&&!muted){wake()}};
  document.addEventListener("visibilitychange",visibility);
  return {wake,tones,surface,motor,setBus,setPortalOpenness,setRoomRt60,
    get roomAcoustics(){return {rt60Sec:roomRt60Sec,wet:roomWetMix,portalOpenness}},
    get running(){return ctx?.state==="running"&&!muted},
    mute(value){muted=Boolean(value);if(muted)ctx?.suspend().catch(()=>{});else wake()},
    dispose(){for(const stop of Array.from(ended))stop();document.removeEventListener("visibilitychange",visibility);
      if(globalThis.flintAudioCamera===listener)delete globalThis.flintAudioCamera;ctx?.close().catch(()=>{})}
  };
}
