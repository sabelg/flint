const expect=(condition,message)=>{if(!condition)throw Error(message);};
const frame=()=>new Promise(resolve=>requestAnimationFrame(resolve));
const waitFor=async predicate=>{
  const until=performance.now()+12000;
  while(!predicate()) {if(performance.now()>until) throw Error("Timed out: "+predicate);await frame();}
};
const view=()=>window.flintViewer;
const pick=x=>{const uv=view().projectPoint(x,0.25,0);return uv && view().pickAt(...uv)?.feature?.id;};

async function startTiles() {
  view().setView([0,0.25,6],[0,0.25,0]);
  window.tiles=flintTerrain.streamTileset("/tileset.json");
  await Promise.race([waitFor(()=>pick(-2)==="west"),tiles.done.then(()=>{throw Error("Held tile returned early");})]);
  const initial=view().getCameraState().yaw;
  const begin=performance.now();let frames=0;
  while(performance.now()-begin<2000) {
    view().setView([Math.sin(frames*.08)*.8,0.25,6],[0,0.25,0]);
    await frame();frames++;
  }
  expect(frames>=2 && view().getCameraState().yaw!==initial,"Camera stalled");
  expect(pick(-2)==="west" && pick(2)!=="east","Unexpected picks during stalled response");
  return {frames};
}
async function finishTiles() {
  await tiles.done; await waitFor(()=>pick(2)==="east");
  expect(pick(-2)==="west","Lost resident tile");
  tiles.close();
}
async function offlineTiles() {
  window.tiles=flintTerrain.streamTileset("/tileset.json");
  await tiles.done; await waitFor(()=>pick(2)==="east" && pick(-2)==="west");tiles.close();
}

async function terrainChecks(directAvailable) {
  const h=flintWasmWorker, params={0:888,1:63};
  const baseline=await h.cookPcg(params);
  const digest=async a=>Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",a))).join(",");
  const fingerprint=async r=>(await Promise.all([r.vertices,r.indices,r.instances].map(digest))).join(";");
  const key=await fingerprint(baseline), timings={};
  view().setView([12,70,2],[12,0,0]);
  const canvas=document.querySelector("canvas");
  const drawn=()=>new Promise(resolve=>canvas.addEventListener("flint-rendered",resolve,{once:true}));
  const percentile=(samples,p)=>samples.toSorted((a,b)=>a-b)[Math.ceil(p*samples.length)-1];
  // Rotate the order between rounds. Each stream contains independent seeds.
  for (const workers of [1,2,4,4,2,1]) {
    const start=performance.now();
    const r=await flintTerrain.cook(params,{workers});
    await drawn();
    const firstVisibleMs=performance.now()-start;
    expect(view().pickAt(.5,.5)?.handle===r.handle,"Camera must see the installed terrain");
    expect(await fingerprint(r)===key && r.worldHash===baseline.worldHash,"Different terrain with "+workers+" workers");
    const trial=timings[workers]??={firstVisibleMs,linearMiB:r.linearBytes/1048576,
      copyBytes:r.copyBytes,latencies:[],streamMs:0,tiles:0,phases:{}};
    for(let i=0;i<10;i++) {
      const t=performance.now(), edit=await flintTerrain.cook({...params,0:10000+i},{workers});
      await drawn();
      trial.latencies.push(performance.now()-t);
      for (const [phase,ms] of Object.entries(edit.phases)) (trial.phases[phase]??=[]).push(ms);
    }
    const stream=performance.now();
    for(let i=0;i<12;i++) await flintTerrain.cook({...params,0:20000+i},{workers});
    trial.streamMs+=performance.now()-stream;
    trial.tiles+=12;
    if (globalThis.sampleTerrainProcessMemory)
      trial.browserProcessMemory=await globalThis.sampleTerrainProcessMemory();
  }
  for(const t of Object.values(timings)) {
    t.editToFrameP95Ms=percentile(t.latencies,.95);
    t.tilesPerSecond=t.tiles*1000/t.streamMs;
    t.phaseMedianMs=Object.fromEntries(Object.entries(t.phases).map(([k,v])=>[k,percentile(v,.5)]));
    delete t.latencies; delete t.phases;
  }
  if(directAvailable) {
    const direct=await flintTerrain.reload("/direct/pcg_runtime.wasm",params);
    expect(await fingerprint(direct)===key && direct.worldHash===baseline.worldHash,"Direct wasm32 differs");
  }
  const simd=await flintTerrain.reload("/simd/pcg_runtime.wasm",params);
  expect(await fingerprint(simd)===key,"SIMD terrain differs");
  const y=async()=> (await h.sampleTerrainHeight(6,6)).height;
  const before=await y();
  const play=document.querySelector("#play");
  if (play.textContent==="Pause") play.click();
  const hill=await h.sampleTerrainHeight(-22,-10);
  const ball=await h.spawnBody(19,1,-22,hill.height+.5,-10);
  for(let i=0;i<90;i++) await h.step(1/60);
  const slab=()=>Array.from(h.readLatestSlab().slab);
  const settled=slab();
  expect(ball.handle>0 && settled[0]===19 && Math.abs(settled[3]-hill.height-.5)<.02,"Ball did not settle on hill");
  const state=(await h.getWorldStateHash()).hash;
  let complete=false, cameraFrames=0;
  const reload=flintTerrain.reload("/edited/pcg.wasm",params).finally(()=>{complete=true;});
  while(!complete) {
    view().setView([6+Math.sin(cameraFrames*.2),12,19],[6,5,6]);
    cameraFrames++;await frame();
  }
  const edited=await reload, after=await y();
  expect(cameraFrames>1 && before!==after && simd.worldHash!==edited.worldHash,"Terrain edit or camera movement missing");
  expect((await h.getWorldStateHash()).hash===state,"Reload changed physics state");
  expect((await h.sampleTerrainHeight(-22,-10)).height===hill.height,"Untouched hill moved");
  await h.step(1/60);
  expect(slab()[0]===settled[0] && Math.abs(slab()[3]-settled[3])<.001,"Ball moved on unchanged hill");
  const bad=await fetch("/edited/pcg.wasm").then(r=>r.arrayBuffer());
  const bytes=new Uint8Array(bad);bytes[bytes.length-1]^=1;
  let rejected=false;
  try {await flintTerrain.reload(bytes);} catch {rejected=true;}
  expect(rejected && await y()===after,"Bad ABI replaced terrain");
  const rejectedAbis=[], liveState=(await h.getWorldStateHash()).hash;
  for(const reason of ["signature","offset","shared"]) {
    let message;
    try {await flintTerrain.reload("/edited/"+reason+".wasm",params);} catch(e) {message=String(e);}
    expect(message && await y()===after && (await h.getWorldStateHash()).hash===liveState,reason+" changed the live world");
    rejectedAbis.push({reason,message});
  }
  return {rejectedAbis,worldHash:edited.worldHash,before,after,cameraFrames,ballHeight:settled[3],timings};
}

async function compareSdkPhysics() {
  async function trace(directory) {
    const get=name=>fetch(directory+"/"+name+"_runtime.wasm").then(r=>r.arrayBuffer());
    const [worldBytes,pcgBytes]=await Promise.all([get("world"),get("pcg")]);
    const host=createFlintUnifiedWasmWorker();
    try {
      const ready=await host.start({worldBytes,pcgBytes});
      expect(ready.pcgAttached,"Physics must use cooked terrain");
      const terrain=await host.cookPcg({0:888,1:63},{workers:2});
      const floor=(await host.sampleTerrainHeight(-22,-10)).height;
      const body=await host.spawnBody(19,1,-22,floor+5,-10);
      expect(body.handle>0,"Failed to spawn the test body");
      const hashes=[];
      for(let i=0;i<120;i++) hashes.push((await host.step(1/60)).hash);
      const slab=Array.from(host.readLatestSlab().slab);
      expect(slab[0]===19 && Math.abs(slab[3]-floor-.5)<.02,"Body did not settle on cooked terrain");
      return {terrain:terrain.worldHash,hashes,slab};
    } finally {host.terminate();}
  }
  const reference=await trace("/scalar"), candidate=await trace("/direct");
  expect(JSON.stringify(reference)===JSON.stringify(candidate),"Cross-SDK physics trace differs");
  return {ticks:candidate.hashes.length,lastHash:candidate.hashes.at(-1),terrain:candidate.terrain};
}

async function audioChecks(path="/audio.wasm") {
  const bytes=await fetch(path).then(r=>r.arrayBuffer());
  const module=await WebAssembly.compile(bytes);
  // A power-of-two sample rate makes the reference pattern's cycle offsets exact.
  const rate=32768, first=14017, second=first+8192;
  const url=URL.createObjectURL(new Blob([flintAudioWorklet.WORKLET_SOURCE],{type:"text/javascript"}));
  async function record(score) {
    const context=new OfflineAudioContext(2,32768,rate);
    await context.audioWorklet.addModule(url);
    const node=new AudioWorkletNode(context,"flint-wasm-audio-processor",{outputChannelCount:[2]});
    const replies=[];
    node.port.onmessage=({data})=>{if(data.type!=="telemetry") replies.push(data);};
    async function advanceTo(frame) {
      const paused=context.suspend(frame/rate);await context.resume();await paused;
      await new Promise(resolve=>setTimeout(resolve,4));
    }
    async function untilReply(type,deadline) {
      while(!replies.some(m=>m.type===type)) {
        const error=replies.find(m=>m.type==="error");
        if(error) throw Error(error.message);
        const nextFrame=Math.round(context.currentTime*rate)+256;
        if(nextFrame>=deadline) throw Error("Missing worklet reply "+type);
        await advanceTo(nextFrame);
      }
      replies.splice(replies.findIndex(m=>m.type===type),1);
    }
    node.connect(context.destination);
    const paused=context.suspend(128/rate),rendering=context.startRendering();
    await paused;
    node.port.postMessage({type:"init-wasm",wasmModule:module});
    await untilReply("ready",8192);
    const note=[0,20,69,1,0,.02], next=[0,20,81,.7,0,.02];
    const send=(frame,steps)=>node.port.postMessage({type:"schedule-pattern",frame,period:1,steps:new Float32Array(steps)});
    node.port.postMessage({type:"set-param",paramId:1,value:1});
    send(first,score==="reference" ? [...note,(second-first)/rate,...next.slice(1)] : note);
    await untilReply("pattern-scheduled",first);
    await advanceTo(16384);
    if(score==="live") {
      send(second,next);
      await untilReply("pattern-scheduled",second);
    }
    await context.resume();
    const now=performance.now();while(performance.now()-now<30){}
    return (await rendering).getChannelData(0);
  }
  let actual,expected,control;
  try {actual=await record("live");expected=await record("reference");control=await record("control");}
  finally { URL.revokeObjectURL(url); }
  const onset=actual.findIndex(v=>Math.abs(v)>1e-6);
  const nextOnset=actual.findIndex((v,i)=>v!==control[i]);
  expect(onset===first+1 && nextOnset===second+1,"Unexpected PCM onsets "+[onset,nextOnset]);
  expect(actual.every((v,i)=>v===expected[i]),"Live revisions differ from reference score");
  const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",actual));
  const pcmSha256=Array.from(digest,b=>b.toString(16).padStart(2,"0")).join("");
  return {pcmSha256,frames:[first,second],firstAudibleSamples:[onset,nextOnset],identicalPcmSamples:actual.length};
}

// Schedule on the audio thread once the real processor is ready. Offline
// rendering can finish before the main thread receives a ready message.
async function compareSdkAudio() {
  const frames=32768, first=8192;
  const driver=`
registerProcessor("flint-pcm-parity", class extends FlintWasmAudioProcessor {
  constructor(options) {
    super();
    this._initWasm(null, options.processorOptions.module).then(() => {
      this._enqueue({type:"schedule-pattern",frame:${first},period:1,
        steps:new Float32Array([0,20,69,.8,-.5,.06])});
    });
  }
});`;
  const url=URL.createObjectURL(new Blob([FlintAudioWorklet.WORKLET_SOURCE,driver],{type:"text/javascript"}));
  async function render(path) {
    const module=await WebAssembly.compileStreaming(fetch(path));
    const ctx=new OfflineAudioContext(2,frames,32768);
    await ctx.audioWorklet.addModule(url);
    const node=new AudioWorkletNode(ctx,"flint-pcm-parity",{outputChannelCount:[2],processorOptions:{module}});
    node.connect(ctx.destination);
    const replies=[];
    node.port.onmessage=e=>{if(e.data.type!=="telemetry") replies.push(e.data.type);};
    const audio=await ctx.startRendering();
    const channels=[audio.getChannelData(0),audio.getChannelData(1)];
    const onsets=channels.map(samples=>samples.findIndex(x=>Math.abs(x)>1e-6));
    expect(onsets.every(n=>n>=first && n<frames-4096),"Missing scheduled audio: "+onsets+" "+replies);
    return channels.map((samples,c)=>samples.slice(onsets[c],onsets[c]+4096));
  }
  try {
    const baseline=await render("/audio.wasm"), direct=await render("/direct/audio.wasm");
    const hashes=[];
    for(let c=0;c<2;c++) {
      const reference=new Uint8Array(baseline[c].buffer);
      expect(new Uint8Array(direct[c].buffer).every((v,i)=>v===reference[i]),
        "PCM differs in channel "+c);
      const bytes=new Uint8Array(await crypto.subtle.digest("SHA-256",direct[c]));
      hashes.push(Array.from(bytes,b=>b.toString(16).padStart(2,"0")).join(""));
    }
    return {framesPerChannel:4096,hashes};
  } finally {URL.revokeObjectURL(url);}
}
