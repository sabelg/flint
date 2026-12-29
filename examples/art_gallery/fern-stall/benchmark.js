import {marketProject} from "./market.js";
const el=id=>document.getElementById(id);
const repetitions=3, framesPerPass=60, warmup=10;
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const percentile=(values,p)=>{
  if(!values.length)return null;
  const sorted=[...values].sort((a,b)=>a-b);
  return sorted[Math.ceil(sorted.length*p)-1];
};
async function fetchOK(path){
  const res=await fetch(path);
  if(!res.ok)throw Error("Could not load "+path);
  return res;
}

// Bound the GPU timer to the first draw and the renderer's end-of-frame event.
function gpuTimer(gl){
  const ext=gl.getExtension("EXT_disjoint_timer_query_webgl2");
  const pending=[],originals=new Map();
  let active=null,armed=false;
  const samples=[];
  if(ext)for(const name of ["drawArrays","drawElements","drawArraysInstanced","drawElementsInstanced"]){
    const original=gl[name];originals.set(name,original);
    gl[name]=function(...args){
      if(armed&&!active){
        active=gl.createQuery();
        if(active)gl.beginQuery(ext.TIME_ELAPSED_EXT,active);
      }
      return original.apply(this,args);
    };
  }
  return {
    samples,available:!!ext,
    arm(enabled){armed=enabled&&!!ext;},
    end(){
      armed=false;
      if(active){gl.endQuery(ext.TIME_ELAPSED_EXT);pending.push(active);active=null;}
      this.poll();
    },
    poll(){
      if(!ext)return;
      const disjoint=gl.getParameter(ext.GPU_DISJOINT_EXT);
      for(let i=pending.length-1;i>=0;i--){
        const q=pending[i];
        if(!disjoint&&!gl.getQueryParameter(q,gl.QUERY_RESULT_AVAILABLE))continue;
        if(!disjoint)samples.push(gl.getQueryParameter(q,gl.QUERY_RESULT)/1e6);
        gl.deleteQuery(q);pending.splice(i,1);
      }
    },
    get pending(){return pending.length;},
    close(){
      this.end();
      for(const q of pending)gl.deleteQuery(q);
      for(const [name,original] of originals)gl[name]=original;
    }
  };
}
function walk(v,i){
  const t=i/(framesPerPass-1),a=Math.PI*t;
  v.setView([4.6+1.65*t,1.86+.10*Math.sin(a),-.4-.22*Math.sin(a)],[4.5+.2*t,1.65,-4.1]);
}
async function pass(v,canvas){
  const gl=canvas.getContext("webgl2"),gpu=gpuTimer(gl),intervals=[],cpu=[],dimensions=[];
  const initial=[canvas.clientWidth,canvas.clientHeight],drawCounts=[];
  let i=-warmup,previous=0,timeout;
  try{
    await new Promise((resolve,reject)=>{
      function stop(err){
        canvas.removeEventListener("flint-rendered",frame);clearTimeout(timeout);
        document.removeEventListener("visibilitychange",visibility);
        err?reject(err):resolve();
      }
      function visibility(){if(document.hidden)stop(Error("Page hidden. Run again in the foreground."));}
      function frame(){
        const now=performance.now();gpu.end();
        if(canvas.clientWidth!==initial[0]||canvas.clientHeight!==initial[1])return stop(Error("Viewport resized. Run again at a fixed size."));
        if(i>=0){
          intervals.push(now-previous);cpu.push(canvas.flintStats.cpuMs);dimensions.push([canvas.width,canvas.height]);
          drawCounts.push(canvas.flintStats.drawCalls);
        }
        previous=now;i++;
        if(i===framesPerPass)return stop();
        walk(v,i);gpu.arm(i>=0);
      }
      timeout=setTimeout(()=>stop(Error("Renderer stalled. Run again with the page visible.")),90000);
      document.addEventListener("visibilitychange",visibility);
      canvas.addEventListener("flint-rendered",frame);walk(v,i);
    });
    for(let i=0;gpu.pending&&i<30;i++){await pause(16);gpu.poll();}
    return {intervals,cpuMs:cpu,drawCounts,dimensions,gpuDrawMs:[...gpu.samples],timerSupported:gpu.available};
  }finally{gpu.close();}
}

async function benchmark(){
  const seed=await (await fetchOK("project.json")).json(),project=marketProject(seed);
  const layout=await (await fetchOK("review/herbarium/layout.json")).json();
  const frame=el("viewport"),start=performance.now();
  frame.src="market-plate.html?placementLights=1&flintBackend=webgl2&flintProbe=1";
  await new Promise((resolve,reject)=>{
    const id=setTimeout(()=>reject(Error("Market load timed out")),90000);
    frame.addEventListener("load",()=>{clearTimeout(id);resolve();},{once:true});
  });
  while(!frame.contentWindow.flintViewer){
    if(performance.now()-start>90000)throw Error("WebGL2 renderer unavailable");
    await pause(50);
  }
  const v=frame.contentWindow.flintViewer,canvas=frame.contentDocument.querySelector("canvas");
  const style=frame.contentDocument.createElement("style");style.textContent="body>h1,body>footer{display:none!important}";
  frame.contentDocument.head.append(style);
  const assets=new Map();
  for(const a of seed.assets)assets.set(a.id,await (await fetchOK(a.mesh)).arrayBuffer());
  const subject=layout.placements.find(p=>p.id==="lantern-2");
  for(const p of layout.placements){
    if(p.asset===seed.light.asset){
      const l=seed.light;
      v.addPlacementLight(...p.position.map((x,i)=>x+l.offset[i]),...l.color,l.power,l.radius);
    }
    if(p.id===subject.id)continue;
    const m=await v.loadModel(assets.get(p.asset),{name:p.id,position:p.position,shareGeometry:true});
    m.setOrientation(0,Math.sin(p.yaw*Math.PI/360),0,Math.cos(p.yaw*Math.PI/360));await m.detailReady;
  }
  v.setPlacementContacts(layout.placements.flatMap(p=>[...p.position,project.assets.find(a=>a.id===p.asset).footprint]));
  const report={scene:"Herbarium",timestamp:new Date().toISOString(),userAgent:navigator.userAgent,
    devicePixelRatio,sceneReadyMs:performance.now()-start,repetitions,framesPerPass,candidates:{},order:[]};
  const blobs=new Map();
  for(const name of ["fine","lean"]){
    const t=performance.now(),b=await (await fetchOK("review/comparison/"+name+".glb")).arrayBuffer();
    blobs.set(name,b);report.candidates[name]={bytes:b.byteLength,fetchMs:performance.now()-t,passes:[]};
  }
  for(let round=0;round<repetitions;round++)for(const name of (round%2?["lean","fine"]:["fine","lean"])){
    el("progress").textContent=name+" lantern · pass "+(round+1)+" of "+repetitions;
    const t=performance.now(),model=await v.loadModel(blobs.get(name),{name:"inspection",position:subject.position});
    try{
      await model.detailReady;
      const importMs=performance.now()-t,data=await pass(v,canvas);
      report.candidates[name].passes.push({...data,importMs});report.order.push(name);
    }finally{model.remove();}
  }
  for(const [name,c] of Object.entries(report.candidates)){
    const intervals=c.passes.flatMap(p=>p.intervals),gpu=c.passes.flatMap(p=>p.gpuDrawMs);
    c.summary={loadMs:c.fetchMs+percentile(c.passes.map(p=>p.importMs),.5),medianMs:percentile(intervals,.5),
      p95Ms:percentile(intervals,.95),p99Ms:percentile(intervals,.99),gpuMedianMs:percentile(gpu,.5)};
    const tr=el("results").insertRow();tr.insertCell().textContent=name;
    for(const x of Object.values(c.summary))tr.insertCell().textContent=x===null?"Unavailable":x.toFixed(1)+" ms";
  }
  return report;
}
let last;
el("run").onclick=async()=>{
  el("run").disabled=true;el("export").disabled=true;el("results").replaceChildren();last=null;
  el("progress").textContent="Loading the market…";
  try{last=await benchmark();el("export").disabled=false;el("progress").textContent="Completed six passes on this device.";}
  catch(error){el("progress").textContent=error.message;}
  finally{el("run").disabled=false;}
};
el("export").onclick=()=>{
  if(!last)return;
  const a=document.createElement("a"),url=URL.createObjectURL(new Blob([JSON.stringify(last,null,2)],{type:"application/json"}));
  a.href=url;a.download="fern-market-benchmark.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),3000);
};
