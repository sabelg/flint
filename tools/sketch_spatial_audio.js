// A sketch can share one listener with the viewer camera and place sources in world metres.
function createFlintSpatialAudio() {
  let ctx, muted=false, master;
  const samples=new Map(), recorded=new Map();
  let scheduled=false;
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
        master=ctx.createGain();master.gain.value=.8;master.connect(ctx.destination);
      }
      decodeSamples();
      ctx.resume().then(()=>{if(camera)listener(...camera)}).catch(()=>{});
    } catch {}
  }
  function emitter(x,y,z) {
    if(!ctx||muted||document.hidden)return;
    const node=ctx.createPanner();
    try{node.panningModel="HRTF";}catch{node.panningModel="equalpower";}
    node.distanceModel="inverse";node.refDistance=2;node.rolloffFactor=.65;
    node.setPosition(x,y,z);node.connect(master);return node;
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
  return {wake,tones,surface,motor,get running(){return ctx?.state==="running"&&!muted},
    mute(value){muted=Boolean(value);if(muted)ctx?.suspend().catch(()=>{});else wake()},
    dispose(){for(const stop of Array.from(ended))stop();document.removeEventListener("visibilitychange",visibility);
      if(globalThis.flintAudioCamera===listener)delete globalThis.flintAudioCamera;ctx?.close().catch(()=>{})}
  };
}
