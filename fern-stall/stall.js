const el = id => document.getElementById(id);
const status = message => { el("status").textContent = message; };
const frame = el("view");
const response = async url => {
  const res = await fetch(url);
  if (!res.ok) throw Error(`Cannot load ${url} (${res.status})`);
  return res;
};
const clamp = (x,a,b) => Math.min(b,Math.max(a,x));
const validNumber = n => typeof n === "number" && Number.isFinite(n);
const copy = data => structuredClone(data);
const sleep = ms => new Promise(resolve => setTimeout(resolve,ms));

async function start() {
  const project = await (await response("project.json")).json();
  const variant = project.environment[matchMedia("(max-width:760px)").matches ? "mobile" : "desktop"];
  frame.src = variant.page;
  const inventory = new Map(project.assets.map(a=>[a.id,a]));
  const models = new Map();
  const cacheKey = "flint:layout:"+project.id+":v1";
  const collider = await (await response(project.environment.collider)).arrayBuffer();
  const header = new DataView(collider), text = new TextDecoder();
  const doc = JSON.parse(text.decode(new Uint8Array(collider,20,header.getUint32(12,true))));
  const bounds = doc.accessors[doc.meshes[0].primitives[0].attributes.POSITION];
  let places = copy(project.placements), active = places[0].id, walking = false;
  const original = new Map(project.placements.map(p=>[p.id,p]));
  const pose = id => places.find(p=>p.id===id);
  const limits = asset => {
    const r=inventory.get(asset).footprint;
    return {x:[bounds.min[0]+r,bounds.max[0]-r],z:[bounds.min[2]+r,bounds.max[2]-r]};
  };
  function fits(p, others) {
    const r=inventory.get(p.asset).footprint, b=limits(p.asset), [x,y,z]=p.position;
    return Math.abs(y-bounds.max[1])<.001 && x>=b.x[0] && x<=b.x[1] && z>=b.z[0] && z<=b.z[1] &&
      others.every(q=>q.id===p.id || Math.hypot(x-q.position[0],z-q.position[2])>=r+inventory.get(q.asset).footprint);
  }
  function validate(layout) {
    if (layout?.project!==project.id || layout.version!==1 || !Array.isArray(layout.placements) || layout.placements.length!==original.size)
      throw Error("Choose a version 1 Seed Merchant layout.");
    const seen=new Set(), result=[];
    for (const p of layout.placements) {
      const expected=original.get(p?.id);
      if (!expected || seen.has(p.id) || p.asset!==expected.asset || p.physics!==expected.physics ||
          !Array.isArray(p.position) || p.position.length!==3 || !p.position.every(validNumber) ||
          !validNumber(p.yaw) || Math.abs(p.yaw)>180) throw Error("The layout has invalid props or transforms.");
      seen.add(p.id);
      result.push({...expected,position:[...p.position],yaw:p.yaw});
    }
    if (!result.every(p=>fits(p,result))) throw Error("The saved props overlap or extend outside the counter.");
    return result;
  }
  const layout=()=>({version:1,project:project.id,placements:copy(places)});
  function renderProp(p) {
    const model=models.get(p.id), half=p.yaw*Math.PI/360;
    model.setOrientation(0,Math.sin(half),0,Math.cos(half));
    model.setPosition(...p.position);
  }
  function refresh() {
    const p=pose(active), b=limits(p.asset);
    for (const [id,range,n] of [["across",b.x,p.position[0]],["depth",b.z,p.position[2]]]) {
      el(id).min=range[0].toFixed(3);el(id).max=range[1].toFixed(3);el(id).value=n;
    }
    el("angle").value=p.yaw;
    el("xValue").value=p.position[0].toFixed(2)+" m";
    el("zValue").value=p.position[2].toFixed(2)+" m";
    el("yawValue").value=p.yaw+"°";
    for(const btn of el("inventory").children) btn.setAttribute("aria-pressed",String(btn.dataset.id===active));
  }
  function applyLayout(next) {
    const checked=validate(next);
    places=checked;
    places.forEach(renderProp);refresh();
  }
  function move(x,z,yaw) {
    const p=pose(active), b=limits(p.asset);
    const next={...p,position:[clamp(x,...b.x),p.position[1],clamp(z,...b.z)],yaw};
    if (fits(next,places)) {
      Object.assign(p,next);renderProp(p);status("Layout edited.");
    } else status("That space is occupied.");
    refresh();
  }
  const deadline=performance.now()+120000;
  while (!frame.contentWindow?.flintViewer) {
    const error=frame.contentDocument?.getElementById("error")?.textContent;
    if(error || performance.now()>deadline) throw Error(error || "The 3D viewer did not start.");
    await sleep(100);
  }
  const viewer=frame.contentWindow.flintViewer, inner=frame.contentDocument;
  const style=inner.createElement("style");
  style.textContent="body>h1,body>footer{display:none!important} canvas{touch-action:none}";
  inner.head.append(style);
  const bytes=new Map(await Promise.all(project.assets.map(async a=>[a.id,await (await response(a.mesh)).arrayBuffer()])));
  for(const p of places) {
    models.set(p.id,await viewer.loadModel(bytes.get(p.asset),{name:p.id,position:p.position}));
    const btn=document.createElement("button");
    btn.type="button";btn.textContent=inventory.get(p.asset).label;btn.dataset.id=p.id;
    btn.onclick=()=>{active=p.id;refresh();};
    el("inventory").append(btn);
  }
  await Promise.all([...models.values()].map(m=>m.detailReady));
  const point=(e,canvas)=>{const r=canvas.getBoundingClientRect();return [(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height];};
  const canvas=inner.querySelector("canvas");
  function onPlane(e) {
    const ray=viewer.rayAt(...point(e,canvas));
    if (!ray || Math.abs(ray[4])<.0001) return null;
    const t=(bounds.max[1]-ray[1])/ray[4];
    return t>0 ? [ray[0]+ray[3]*t,ray[2]+ray[5]*t] : null;
  }
  let drag=null;
  inner.addEventListener("pointerdown",e=>{
    if(e.target!==canvas || !e.isPrimary || e.button!==0) return;
    const hit=viewer.pickAt(...point(e,canvas)), found=places.find(p=>models.get(p.id).handles.includes(hit?.handle));
    if(!found) return;
    const pt=onPlane(e);if(!pt)return;
    active=found.id;refresh();
    drag={id:e.pointerId,dx:found.position[0]-pt[0],dz:found.position[2]-pt[1]};
    canvas.setPointerCapture(e.pointerId);e.stopImmediatePropagation();e.preventDefault();
  },true);
  inner.addEventListener("pointermove",e=>{
    if(!drag || e.pointerId!==drag.id)return;
    const pt=onPlane(e);if(pt)move(pt[0]+drag.dx,pt[1]+drag.dz,pose(active).yaw);
    e.stopImmediatePropagation();
  },true);
  for(const name of ["pointerup","pointercancel","lostpointercapture"]) inner.addEventListener(name,e=>{
    if(!drag || drag.id!==e.pointerId)return;
    drag=null;e.stopImmediatePropagation();
  },true);
  for(const id of ["across","depth","angle"])el(id).oninput=()=>move(+el("across").value,+el("depth").value,+el("angle").value);
  for(const key of ["save","reopen","download","upload"]) {
    const handler=async()=>{
      try {
        if(key==="save"){localStorage.setItem(cacheKey,JSON.stringify(layout()));status("Saved in this browser.");}
        if(key==="reopen"){const saved=localStorage.getItem(cacheKey);if(!saved)throw Error("No saved layout in this browser.");applyLayout(JSON.parse(saved));status("Reopened saved layout.");}
        if(key==="download"){
          const url=URL.createObjectURL(new Blob([JSON.stringify(layout(),null,2)],{type:"application/json"}));
          const a=document.createElement("a");a.href=url;a.download=project.id+".json";a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
        }
        if(key==="upload"){
          const f=el(key).files[0];if(!f)return;
          if(f.size>65536)throw Error("Choose a layout under 64 KiB.");
          applyLayout(JSON.parse(await f.text()));status("Opened layout file. Save to keep it in this browser.");
        }
      } catch(err){status(err.message);}
      finally{if(key==="upload")el(key).value="";}
    };
    el(key).addEventListener(key==="upload"?"change":"click",handler);
  }
  let eye=[0,1.60,2.1];
  function step(dx,dz) {
    const x=clamp(eye[0]+dx,-3.2,3.2), z=clamp(eye[2]+dz,-1.25,3.6), r=.20;
    if(x>bounds.min[0]-r&&x<bounds.max[0]+r&&z>bounds.min[2]-r&&z<bounds.max[2]+r) {status("The counter blocks the path.");return;}
    eye=[x,1.60,z];viewer.setView(eye,[x*.4,1.27,-.45]);status("Walking the aisle.");
  }
  el("walk").onclick=()=>{walking=true;el("steps").hidden=false;step(0,0);};
  for(const [id,dx,dz] of [["left",-.25,0],["right",.25,0],["forward",0,-.25],["back",0,.25]])
    el(id).onclick=()=>step(dx,dz);
  function keyStep(e){
    if(!walking || ["INPUT","BUTTON","LABEL"].includes(e.target.tagName))return;
    const id={ArrowLeft:"left",ArrowRight:"right",ArrowUp:"forward",ArrowDown:"back",a:"left",d:"right",w:"forward",s:"back"}[e.key];
    if(id){e.preventDefault();el(id).click();}
  }
  inner.addEventListener("keydown",keyStep);document.addEventListener("keydown",keyStep);
  el("sourceView").onclick=()=>{
    walking=false;el("steps").hidden=true;
    const {eye,target}=project.reference.camera;
    const aspect=frame.clientWidth/frame.clientHeight;
    const distanceScale=Math.max(1,1.10/aspect);
    viewer.setView(eye.map((v,k)=>target[k]+(v-target[k])*distanceScale),target);
  };
  el("sourceView").onclick();
  // Picking reads the last displayed draw list. Let imported meshes reach that list.
  await new Promise(resolve=>frame.contentWindow.requestAnimationFrame(()=>frame.contentWindow.requestAnimationFrame(resolve)));
  refresh();el("editor").disabled=false;el("walk").disabled=false;el("sourceView").disabled=false;
  status("Three props ready.");
  try {const data=localStorage.getItem(cacheKey);if(data){applyLayout(JSON.parse(data));status("Restored your saved layout.");}}
  catch(error){status("Opened original layout. "+error.message);}
}
start().catch(error=>status(error.message));
