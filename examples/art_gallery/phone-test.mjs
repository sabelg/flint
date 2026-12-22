import {mountFlint} from "./flint-viewer.mjs";

import {followRoute,routeId,frameGoalMs,classifyFrame,summaryOf,comparable} from "./scan/glade-release-route.mjs";

const get = id => document.getElementById(id);
const storageKey = "flint.phone-test.v1";
const scenes = [
  {name:"Hilux rapid orbit", page:"hilux-2005.html", duration:5000},
  {name:"Glade walk", page:"maroon-glade.html", duration:5000},
  {name:"Glade after app switch", duration:3500}
];
const probe = document.createElement("canvas");
probe.width = 32;
probe.height = 24;
const pixels = probe.getContext("2d", {willReadFrequently:true});
let report, active, mount, timer, canvas, detach, heldKey;
let cycle=1, cycles=1, walkMs=5000;
let releaseMode=false, route, stageStart, startPosition;
const baselineKey="flint.release-baseline.v1";
let stage, row, mode, since, phaseMs, lastFrame, lastSample, hiddenAt, sampleError;
let nextInput, gaps, lastCheckpoint, resumedAt, lossBaseline, previousImage;

function checkpoint() {
  try { localStorage.setItem(storageKey, JSON.stringify(report)); } catch { /* Export works without storage. */ }
}

function key(type, code) {
  if (!canvas) return;
  const win = canvas.ownerDocument.defaultView;
  canvas.dispatchEvent(new win.KeyboardEvent(type, {key:code.replace("Key","").toLowerCase(),code,bubbles:true,cancelable:true}));
}
function releaseKey() { if (heldKey) key("keyup", heldKey); heldKey = ""; }

function drive(now) {
  if(releaseMode){route?.step();return;}
  if (stage === 0) {
    if (now < nextInput) return;
    const direction = Math.floor(phaseMs/820)%2 ? "ArrowLeft" : "ArrowRight";
    // Use the actual viewer keyboard orbit handler; seven steps give a brisk 48-degree turn.
    const win = canvas.ownerDocument.defaultView;
    for (let i=0;i<7;i++) canvas.dispatchEvent(new win.KeyboardEvent("keydown",{key:direction,code:direction,bubbles:true,cancelable:true}));
    key("keyup",direction);
    nextInput = now+120;
  } else {
    const wanted = Math.floor(phaseMs/1300)%2 ? "KeyD" : "KeyW";
    if (heldKey !== wanted) { releaseKey(); heldKey=wanted; key("keydown",wanted); }
  }
}

function readImage() {
  if (!pixels) throw Error("Canvas image sampling unavailable");
  pixels.clearRect(0,0,probe.width,probe.height);
  pixels.drawImage(canvas,0,0,probe.width,probe.height);
  const data = pixels.getImageData(0,0,probe.width,probe.height).data;
  const visibility=classifyFrame(data);
  let changed=0;
  for (let i=0;i<data.length;i+=4) {
    if (previousImage) {
      for (let c=0;c<4;c++) { if (Math.abs(data[i+c]-previousImage[i+c])>18) { changed++; break; } }
    }
  }
  const total = data.length/4;
  if (changed/total>.04) row.changedSamples++;
  previousImage=data;
  row.pixelSamples++;
  if (visibility==="dark") row.nearBlackSamples++;
  if (visibility==="empty") row.emptySamples++;
  if (resumedAt!==null && !("firstVisibleSampleMs" in row) && visibility==="visible")
    row.firstVisibleSampleMs=Math.round(performance.now()-resumedAt);
}

function frame() {
  if (!active || mode!=="running" || document.hidden) return;
  const now = performance.now();
  if (lastFrame!==null) gaps.push(now-lastFrame);
  lastFrame=now;
  row.drawnFrames++;
  if (stage>0 && canvas.ownerDocument.querySelector("#glade")?.dataset.pose==="walk") row.walkObserved=true;
  if(releaseMode){
    if(startPosition&&row.firstMovementMs===undefined){
      const [x,z]=canvas.flintRoutePlayer.position();
      if(Math.hypot(x-startPosition[0],z-startPosition[1])>.05)
        row.firstMovementMs=Math.round(now-stageStart);
    }
    route?.step();
  }
  const stats=canvas.flintStats;
  row.buffer=[canvas.width,canvas.height];
  if(Number.isFinite(stats?.resolutionScale)){
    row.lowestScale=Math.min(row.lowestScale??1,stats.resolutionScale);
    row.highestScale=Math.max(row.highestScale??0,stats.resolutionScale);
  }
  if(stats?.probeEye)row.lastCamera=stats.probeEye;
  row.contextLosses=Math.max(row.contextLosses,(stats?.contextLosses||0)-lossBaseline);
  if (!sampleError && now-lastSample>=300) {
    lastSample=now;
    try { readImage(); } catch(error) { sampleError=row.sampleError=error.message; }
  }
}
function metrics() {
  if (!row) return;
  row.activeMs=Math.round(phaseMs);
  if (gaps.length) {
    const ordered=[...gaps].sort((a,b)=>a-b);
    row.p95RenderIntervalMs=Number(ordered[Math.ceil(ordered.length*.95)-1].toFixed(1));
    row.frameIntervals=gaps.length;
    row.framesOver33Ms=gaps.filter(ms=>ms>frameGoalMs).length;
    row.slowFramePercent=Number((100*row.framesOver33Ms/gaps.length).toFixed(2));
    row.maxRenderIntervalMs=Math.round(ordered[ordered.length-1]);
  }
}
function unload() {
  releaseKey();
  canvas?.flintRoutePlayer?.move(0,0); route=null;
  detach?.();
  detach=null;
  canvas=null;
  mount?.dispose();
  mount=null;
}
function results() {
  get("resultsPanel").hidden=false;
  get("results").replaceChildren();
  for (const item of report.stages) {
    const li=document.createElement("li");
    const sampled=item.pixelSamples ? item.nearBlackSamples+" near-black and "+item.emptySamples+" empty out of "+item.pixelSamples+" canvas samples" : "No canvas samples";
    li.textContent=(report.requestedCycles>1?"Run "+item.cycle+" · ":"")+item.name+" · "+item.state+" · "+sampled+(item.p95RenderIntervalMs!=null?" · p95 "+item.p95RenderIntervalMs+" ms between draws":"");
    if(report.route && item.p95RenderIntervalMs!=null){
      li.textContent+=" · "+item.framesOver33Ms+" of "+item.frameIntervals+" intervals over 33 ms";
      if(item.firstMovementMs!=null)li.textContent+=" · first movement "+item.firstMovementMs+" ms";
      if(item.firstVisibleSampleMs!=null)li.textContent+=" · first visible sample "+item.firstVisibleSampleMs+" ms";
    }
    get("results").append(li);
  }
  get("report").textContent=JSON.stringify(report,null,2);
  get("observed").checked=report.userSawBlack;
  const summary=summaryOf(report),comparison=get("comparison");
  get("baseline").hidden=!summary;
  comparison.hidden=!report.route;
  if(!report.route)return;
  if(!summary){comparison.textContent="A complete clear run, including the return from another app, is needed for comparison.";return}
  const goalMet=summary.p95RenderIntervalMs<=frameGoalMs&&summary.resumeP95Ms<=frameGoalMs;
  comparison.textContent="33 ms p95 target "+(goalMet?"met. ":"missed. ");
  let previous;
  try{previous=JSON.parse(localStorage.getItem(baselineKey))}catch{}
  if(!summaryOf(previous)||!comparable(report,previous)){
    comparison.textContent+="Save a baseline to compare the next run on this browser and screen size.";return;
  }
  const old=summaryOf(previous),delta=(a,b)=>((a>b?"+":"")+Number((a-b).toFixed(2)));
  comparison.textContent+="Compared with "+previous.started.slice(0,10)+", first movement "+delta(summary.firstMovementMs,old.firstMovementMs)+" ms, route p95 "+delta(summary.p95RenderIntervalMs,old.p95RenderIntervalMs)+" ms, slow intervals "+delta(summary.slowFramePercent,old.slowFramePercent)+" percentage points, recovery image "+delta(summary.resumeImageMs,old.resumeImageMs)+" ms and recovery movement "+delta(summary.resumeMovementMs,old.resumeMovementMs)+" ms.";
}
function finish(reason) {
  if (!active) return;
  active=false;
  if (row?.state==="running" || row?.state==="loading") row.state="interrupted";
  metrics(); clearInterval(timer); unload();
  report.state=reason;
  report.finished=new Date().toISOString();
  checkpoint();
  document.body.classList.remove("running");
  get("mark").hidden=get("skip").hidden=get("stop").hidden=true;
  get("start").hidden=false; get("start").textContent="Run again";
  get("status").textContent=reason;
  results();
}
function beginStage(i,started) {
  stage=i; phaseMs=0; gaps=[]; lastFrame=null; lastSample=-Infinity; nextInput=0; sampleError=null; previousImage=null;
  resumedAt=i===2?performance.now():null;
  lossBaseline=i===2 ? canvas.flintStats?.contextLosses||0 : 0;
  row={cycle,name:scenes[i].name,state:started?"running":"loading",activeMs:0,drawnFrames:0,pixelSamples:0,nearBlackSamples:0,emptySamples:0,changedSamples:0,contextLosses:0};
  if (i>0) row.walkObserved=false;
  stageStart=performance.now();
  if(releaseMode){
    row.name=i===2?"Mill gate to overlook after app switch":"Creek, bridge and mill";
    row.waypoints=[];
    if(started)startRoute();
  }
  report.stages.push(row);
  mode=started?"running":"loading"; since=performance.now();
  get("status").textContent=(started?"Testing ":"Loading ")+row.name+"…";
  checkpoint();
}
function startRoute(){
  route=followRoute(canvas,stage===2,p=>row.waypoints.push(p));
  startPosition=canvas.flintRoutePlayer.position();
}
async function loadStage(i) {
  unload(); beginStage(i,false);
  const start=performance.now();
  const viewer=mount=mountFlint(get("scene"),scenes[i].page+"?flintProbe"+(releaseMode?"&flintReleaseRoute":""), {title:scenes[i].name});
  try {
    await viewer.ready;
    if (!active || mount!==viewer) return;
    const win=get("scene").querySelector("iframe").contentWindow;
    canvas=win.document.querySelector("canvas");
    row.loadMs=Math.round(performance.now()-start);
    if(releaseMode){
      startRoute();
      const gl=canvas.getContext("webgl2"),debug=gl?.getExtension("WEBGL_debug_renderer_info");
      report.gpu=debug?gl.getParameter(debug.UNMASKED_RENDERER_WEBGL):gl?.getParameter(gl.RENDERER)??"unknown";
    }
    const loss=()=>{ if (row && active) { row.contextLosses=Math.max(row.contextLosses,(canvas.flintStats?.contextLosses||1)-lossBaseline); checkpoint(); } };
    canvas.addEventListener("flint-rendered",frame);
    canvas.addEventListener("webglcontextlost",loss);
    detach=()=>{canvas.removeEventListener("flint-rendered",frame); canvas.removeEventListener("webglcontextlost",loss);};
    mode=row.state="running"; since=performance.now(); phaseMs=0;
    get("status").textContent="Testing "+row.name+"…";
    drive(since);
  } catch(error) {
    if (!active || mount!==viewer) return;
    row.state="could not load"; row.error=error.message; finish("Test stopped while loading "+row.name+".");
  }
}
function tick() {
  const now=performance.now(),delta=now-since;
  since=now;
  if (document.hidden || mode==="await-switch") return;
  phaseMs+=delta;
  if (mode==="loading") {
    if (phaseMs>45000) { row.state="load timeout"; finish("The scene did not become ready in 45 seconds."); }
    return;
  }
  // The truck can skip stationary draws, so drive its camera on the independent timer.
  drive(now);
  if (now-lastCheckpoint>1000) { metrics(); checkpoint(); lastCheckpoint=now; }
  if(releaseMode&&!route.done){
    if(phaseMs>120000){row.state="route stalled";finish("The route stopped at waypoint "+(row.waypoints.length+1)+".");}
    return;
  }
  if (!releaseMode && phaseMs<(stage===1?walkMs:scenes[stage].duration)) return;
  metrics();
  row.state=row.drawnFrames<2?"insufficient frames":!row.pixelSamples?"sampling unavailable":stage>0&&!row.walkObserved?"walk not observed":!row.changedSamples?"no image change observed":"complete";
  if (!row.drawnFrames) row.error="No completed draw reported during the measurement.";
  releaseKey(); checkpoint();
  if (stage===0) { loadStage(1); return; }
  if (stage===1) {
    mode="await-switch"; get("skip").hidden=false;
    get("status").textContent="Switch to another app, then come back here. The Glade will keep walking after you return.";
  } else if(cycle<cycles){cycle++;loadStage(0)}
  else finish("Test finished. Your report is ready.");
}
document.addEventListener("visibilitychange",()=>{
  if (!active) return;
  const now=performance.now();
  if (document.hidden) {
    if (mode==="running" || mode==="loading") phaseMs+=now-since;
    hiddenAt=now; releaseKey(); canvas?.flintRoutePlayer?.move(0,0); lastFrame=null;
    report.events.push({event:"hidden",stage:row.name,at:new Date().toISOString()});
  } else {
    since=now; lastFrame=null;
    report.events.push({event:"visible",stage:row.name,hiddenMs:hiddenAt===null?null:Math.round(now-hiddenAt)});
    if (mode==="await-switch" && hiddenAt!==null) { get("skip").hidden=true; beginStage(2,true); drive(now); }
    hiddenAt=null;
  }
  checkpoint();
});
function describeLength(){
  const value=get("length").value;
  get("status").textContent=value==="release"?"Walk from the creek to the mill, switch apps, then finish at the overlook. Results stay on this device.":
    value==="minute"?"A quick orbit and 60 seconds of walking, followed by an app switch.":
    value==="repeat"?"Ten orbit, walk and app switch checks.":"About 15 seconds of motion. Results stay on this device.";
}
if(new URLSearchParams(location.search).get("run")==="release"){
  get("length").value="release";describeLength();
}
get("length").onchange=describeLength;
get("start").onclick=()=>{
  if (active) return;
  releaseMode=get("length").value==="release";
  cycle=1;cycles=get("length").value==="repeat"?10:1;walkMs=get("length").value==="minute"?60000:5000;
  active=true; hiddenAt=null; lastCheckpoint=performance.now();
  report={version:3,requestedCycles:cycles,walkMs,started:new Date().toISOString(),state:"in progress",userAgent:navigator.userAgent,viewport:[innerWidth,innerHeight],pixelRatio:devicePixelRatio,stages:[],events:[],userSawBlack:false};
  if(releaseMode){report.route=routeId;report.goalMs=frameGoalMs;delete report.walkMs;}
  document.body.classList.add("running");
  get("start").hidden=get("resultsPanel").hidden=true;
  get("mark").hidden=get("stop").hidden=false; get("mark").textContent="I saw a black screen";
  loadStage(releaseMode?1:0); timer=setInterval(tick,140);
};
get("stop").onclick=()=>finish("Test stopped. Partial report saved.");
get("skip").onclick=()=>{beginStage(2,true); row.state="skipped"; finish("Orbit and walk finished. App switch skipped.");};
get("mark").onclick=()=>{report.userSawBlack=true; report.events.push({event:"user saw black",stage:row.name,cycle,at:new Date().toISOString(),frame:row.drawnFrames,camera:row.lastCamera,canvasBuffer:row.buffer,contextLosses:row.contextLosses,nearBlack:row.nearBlackSamples,empty:row.emptySamples}); get("mark").textContent="Black screen recorded"; checkpoint();};
get("observed").onchange=e=>{report.userSawBlack=e.target.checked; checkpoint(); results();};
get("baseline").onclick=()=>{
  if(!summaryOf(report))return;
  try{localStorage.setItem(baselineKey,JSON.stringify(report));results();get("status").textContent="Baseline saved on this device.";}
  catch{get("status").textContent="Device storage unavailable. Save the JSON for comparison.";}
};
get("copy").onclick=async()=>{
  try { await navigator.clipboard.writeText(JSON.stringify(report,null,2)); get("status").textContent="Report copied."; }
  catch {get("status").textContent="Copy is unavailable. Open Report details to select the text or save the JSON file.";}
};
get("save").onclick=()=>{
  const link=document.createElement("a"),url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:"application/json"}));
  link.href=url; link.download="flint-phone-graphics.json"; link.click(); setTimeout(()=>URL.revokeObjectURL(url),2000);
};
try {
  const previous=JSON.parse(localStorage.getItem(storageKey));
  if ([1,2,3].includes(previous?.version) && Array.isArray(previous.stages)) {
    report=previous;
    get("status").textContent=report.state==="in progress"?"Previous run was interrupted. Its last checkpoint is below.":"Last report from this device.";
    results();
  }
} catch { /* A new test is still available. */ }
