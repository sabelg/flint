import {placementRules} from "./placements.js";
import {planArrangement} from "./arrange.js";
import {marketProject,marketControls,seedToMarket,marketLink,marketFromLink} from "./market.js";
import {setupComparison} from "./comparison.js";

const el=id=>document.getElementById(id);
const message=text=>{el("status").textContent=text;};
const frame=el("view");
const copy=data=>structuredClone(data);
const clamp=(n,a,b)=>Math.max(a,Math.min(b,n));
async function fetchAsset(url){
  const response=await fetch(url);
  if(!response.ok)throw Error("Could not load "+url);
  return response;
}
async function start(){
  const seed=await (await fetchAsset("project.json")).json();
  const project=document.body.hasAttribute("data-market")?marketProject(seed):seed;
  const rules=placementRules(project), cacheKey="flint:layout:"+project.id+":v1";
  const variant=project.environment[matchMedia("(max-width:760px)").matches?"mobile":"desktop"];
  frame.src=variant.page+"?placementLights=1&flintBackend=webgl2";
  const defaults=rules.read(project.stalls?rules.file(project.placements):{version:1,project:project.id,placements:project.placements});
  let places=defaults, active=places[0].id, busy=false, preview=null, dragging=null, sliderStart=null;
  const history=[],future=[],models=new Map(),lights=new Map();
  const bytes=new Map(await Promise.all(project.assets.map(async a=>[a.id,await (await fetchAsset(a.mesh)).arrayBuffer()])));
  const deadline=Date.now()+120000;
  while(!frame.contentWindow?.flintViewer){
    const error=frame.contentDocument?.getElementById("error")?.textContent;
    if(error||Date.now()>deadline)throw Error(error||"Could not open the 3D scene.");
    await new Promise(r=>setTimeout(r,80));
  }
  const viewer=frame.contentWindow.flintViewer, inner=frame.contentDocument, canvas=inner.querySelector("canvas");
  const style=inner.createElement("style");
  style.textContent="body>h1,body>footer{display:none!important}canvas{touch-action:none}";
  inner.head.append(style);
  const compare=setupComparison(project,viewer,frame);
  const pose=()=>places.find(p=>p.id===active);
  const market=project.stalls?marketControls(project,rules,viewer,id=>{
    active=id;updateControls();return pose();
  },destination=>execute(async()=>{
    const p=pose(),source=market.stallOf(p);
    if(source===destination){message("This prop is already at "+source.label+".");return;}
    const sign=source.facing*destination.facing;
    const preferred=[destination.x+sign*(p.position[0]-source.x),destination.z+sign*(p.position[2]-source.z)];
    const target=destination.id+"/"+rules.surfaces.get(p.surface).kind;
    const moved=rules.place(p,target,places,preferred);
    await commit(places.map(q=>q.id===p.id?moved:q));
    market.focus(destination.id);message("Moved "+rules.assets.get(p.asset).label+" to "+destination.label+".");
  }),s=>{eye=[s.x,1.6,s.z+2.3*s.facing];walking=false;el("steps").hidden=true;compare.exit();}):null;
  function transform(p){
    const model=models.get(p.id),half=p.yaw*Math.PI/360;
    model.setOrientation(0,Math.sin(half),0,Math.cos(half));
    model.setPosition(...p.position);
    if(p.asset===project.light.asset){
      const l=project.light,[x,y,z]=l.offset, angle=half*2;
      const origin=[p.position[0]+x*Math.cos(angle)+z*Math.sin(angle),p.position[1]+y,p.position[2]+z*Math.cos(angle)-x*Math.sin(angle)];
      if(lights.has(p.id))lights.get(p.id).move(...origin);
      else lights.set(p.id,viewer.addPlacementLight(...origin,...l.color,l.power,l.radius));
    }
  }
  function updateContacts(list){
    viewer.setPlacementContacts(list.flatMap(p=>[...p.position,rules.assets.get(p.asset).footprint]));
  }
  function discard(id){
    lights.get(id)?.remove();lights.delete(id);
    models.get(id)?.remove();models.delete(id);
  }
  async function show(list){
    const created=[];
    try{
      for(const p of list){
        if(models.has(p.id))continue;
        const model=await viewer.loadModel(bytes.get(p.asset),{name:p.id,position:p.position});
        models.set(p.id,model);created.push(p.id);await model.detailReady;
      }
      list.forEach(transform);updateContacts(list);
      for(const id of models.keys())if(!list.some(p=>p.id===id))discard(id);
    }catch(error){created.forEach(discard);throw error;}
  }
  function remember(before){
    if(JSON.stringify(before)===JSON.stringify(places))return;
    history.push(before);
    if(history.length>80)history.shift();
    future.length=0;
  }
  function updateControls(){
    const p=pose(),s=rules.surfaces.get(p.surface),r=rules.assets.get(p.asset).footprint;
    el("surface").value=s.kind??s.id;
    if(market)el("stock").value=p.id;
    for(const [id,range,n] of [["across",s.x,p.position[0]],["depth",s.z,p.position[2]]]){
      el(id).min=(range[0]+r).toFixed(3);el(id).max=(range[1]-r).toFixed(3);el(id).value=n;
    }
    el("angle").value=p.yaw;el("xValue").value=p.position[0].toFixed(2)+" m";
    el("zValue").value=p.position[2].toFixed(2)+" m";el("yawValue").value=p.yaw+"°";
    el("undo").disabled=!history.length;el("redo").disabled=!future.length;
    for(const btn of el("inventory")?.children??[])btn.setAttribute("aria-pressed",String(btn.dataset.id===active));
  }
  function refresh(){
    if(market){market.inventory(places,active);updateControls();return;}
    el("inventory").replaceChildren();
    for(const p of places){
      const button=document.createElement("button");
      button.type="button";button.dataset.id=p.id;
      const n=places.filter(q=>q.asset===p.asset).findIndex(q=>q.id===p.id)+1;
      button.textContent=rules.assets.get(p.asset).label+(n>1?" "+n:"");
      button.onclick=()=>{active=p.id;updateControls();};el("inventory").append(button);
    }
    updateControls();
  }
  async function commit(next,select=active){
    const checked=rules.read(rules.file(next)), old=places;
    await show(checked);places=checked;remember(old);
    active=places.some(p=>p.id===select)?select:places[0].id;refresh();
  }
  async function execute(fn){
    if(busy)return;
    busy=true;el("editor").disabled=true;
    try{await fn();}catch(error){message(error.message);}
    finally{busy=false;el("editor").disabled=!!preview;updateControls();}
  }
  for(const s of seed.surfaces)el("surface").add(new Option(s.label,s.id));
  el("duplicate").onclick=()=>execute(async()=>{
    const next=rules.duplicate(places,active);await commit([...places,next],next.id);message("Duplicate selected.");
  });
  el("surface").onchange=()=>execute(async()=>{
    const p=pose(),next=rules.place(p,el("surface").value,places);
    await commit(places.map(q=>q.id===active?next:q));message("Placed on "+rules.surfaces.get(next.surface).label+".");
  });
  async function reverse(from,to){
    if(!from.length)return;
    const next=from.at(-1);await show(next);from.pop();to.push(places);places=next;
    if(!places.some(p=>p.id===active))active=places[0].id;
    refresh();if(market)market.focus(market.stallOf(pose()).id);message(from===history?"Edit undone.":"Edit redone.");
  }
  el("undo").onclick=()=>execute(()=>reverse(history,future));
  el("redo").onclick=()=>execute(()=>reverse(future,history));
  function moveDirect(next){
    const why=rules.problem(next,places);
    if(why){message(why);updateControls();return false;}
    places=places.map(p=>p.id===active?next:p);transform(next);updateContacts(places);updateControls();return true;
  }
  function endSlider(){
    if(sliderStart){remember(sliderStart);sliderStart=null;updateControls();}
  }
  for(const id of ["across","depth","angle"]){
    const input=el(id);
    input.onpointerdown=()=>{sliderStart=places;};
    input.oninput=()=>{
      const before=places,p=pose();
      if(moveDirect({...p,position:[+el("across").value,p.position[1],+el("depth").value],yaw:+el("angle").value})){
        if(!sliderStart)remember(before);
        message("Layout edited.");updateControls();
      }
    };
    input.onchange=endSlider;input.onpointerup=endSlider;input.onpointercancel=endSlider;
  }
  const uv=e=>{const r=canvas.getBoundingClientRect();return [(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height];};
  function surfaceHit(e){
    const ray=viewer.rayAt(...uv(e));if(!ray||ray[4]>=-.0001)return null;
    const found=[];
    for(const s of project.surfaces){
      const t=(s.y-ray[1])/ray[4],x=ray[0]+t*ray[3],z=ray[2]+t*ray[5];
      if(t>0&&x>=s.x[0]&&x<=s.x[1]&&z>=s.z[0]&&z<=s.z[1])found.push({s,t,x,z});
    }
    return found.sort((a,b)=>a.t-b.t)[0];
  }
  inner.addEventListener("pointerdown",e=>{
    if(e.target!==canvas||!e.isPrimary||e.button!==0||busy||preview||compare.active)return;
    const hit=viewer.pickAt(...uv(e));
    const p=places.find(p=>models.get(p.id)?.handles.includes(hit?.handle));
    if(!p)return;
    const ray=viewer.rayAt(...uv(e));if(!ray||Math.abs(ray[4])<.0001)return;
    const t=(p.position[1]-ray[1])/ray[4];
    active=p.id;updateControls();dragging={id:e.pointerId,before:places,origin:p.surface,start:uv(e),dx:p.position[0]-ray[0]-t*ray[3],dz:p.position[2]-ray[2]-t*ray[5],valid:true};
    canvas.setPointerCapture(e.pointerId);e.stopImmediatePropagation();e.preventDefault();
  },true);
  inner.addEventListener("pointermove",e=>{
    if(!dragging||dragging.id!==e.pointerId)return;
    const at=uv(e),ray=viewer.rayAt(...at),base=rules.surfaces.get(dragging.origin);
    const t=ray && Math.abs(ray[4])>.0001?(base.y-ray[1])/ray[4]:-1;
    const local=t>0?{...pose(),surface:base.id,position:[ray[0]+t*ray[3]+dragging.dx,base.y,ray[2]+t*ray[5]+dragging.dz]}:null;
    const h=surfaceHit(e);
    const nearGrab=Math.hypot(at[0]-dragging.start[0],at[1]-dragging.start[1])<.07;
    let next=null;
    if(local && (nearGrab || h?.s.id===base.id || !h))next=local;
    else if(h)next={...pose(),surface:h.s.id,position:[h.x,h.s.y,h.z]};
    dragging.valid=!!next&&moveDirect(next);
    if(dragging.valid) message("Release to place on "+rules.surfaces.get(next.surface).label+".");
    if(!next) message("Drop on the counter, upper shelf, or floor.");
    e.stopImmediatePropagation();
  },true);
  for(const event of ["pointerup","pointercancel","lostpointercapture"])inner.addEventListener(event,e=>{
    if(!dragging||dragging.id!==e.pointerId)return;
    if(event==="pointerup"&&dragging.valid){remember(dragging.before);message("Placed on "+rules.surfaces.get(pose().surface).label+".");}
    else{places=dragging.before;transform(pose());updateContacts(places);message("Placement kept at its previous position.");}
    dragging=null;refresh();e.stopImmediatePropagation();
  },true);
  function finishReview(){
    preview=null;el("reviewPlan").hidden=true;el("editor").disabled=false;el("plan").disabled=false;
  }
  async function propose(input){
    if(preview||dragging)throw Error("Finish the current edit first.");
    const proposed=planArrangement(market?market.propose(input):input,places,rules,active);
    if(JSON.stringify(proposed)===JSON.stringify(places))throw Error("The layout already matches.");
    await show(proposed);
    if(market){
      const changed=proposed.find(p=>places.find(q=>q.id===p.id)?.surface!==p.surface);
      if(changed)market.focus(market.stallOf(changed).id);
    }
    preview={proposed,after:true};el("reviewPlan").hidden=false;el("before").textContent="Show before";
    el("editor").disabled=true;el("plan").disabled=true;message("Previewing the proposed layout. Apply to keep it.");
    return rules.file(proposed);
  }
  el("commandForm").onsubmit=e=>{e.preventDefault();execute(()=>propose(el("instruction").value));};
  el("before").onclick=()=>execute(async()=>{
    if(!preview)return;
    await show(preview.after?places:preview.proposed);preview.after=!preview.after;
    el("before").textContent=preview.after?"Show before":"Show after";
  });
  el("apply").onclick=()=>execute(async()=>{
    if(!preview)return;
    await commit(preview.proposed,preview.proposed.find(p=>!places.some(q=>q.id===p.id))?.id??active);
    finishReview();message("Arrangement applied as one edit.");
  });
  el("cancel").onclick=()=>execute(async()=>{await show(places);finishReview();message("Preview discarded.");});
  window.flintStall=Object.freeze({
    layout:()=>rules.file(places),
    async preview(ops){if(busy||preview||dragging)throw Error("Another edit is in progress.");busy=true;
      try{return await propose(ops);}finally{busy=false;}}
  });
  const serialize=()=>JSON.stringify(rules.file(places));
  el("save").onclick=()=>execute(()=>{localStorage.setItem(cacheKey,serialize());
    const url=new URL(location.href);url.searchParams.delete("example");
    const shared=new URLSearchParams(url.hash.slice(1));
    if(shared.has("layout")||shared.has("market"))url.hash="";
    window.history.replaceState(null,"",url);message("Saved in this browser.");});
  el("reopen").onclick=()=>execute(async()=>{
    const saved=localStorage.getItem(cacheKey);if(!saved)throw Error("No saved layout in this browser.");
    await commit(rules.read(JSON.parse(saved)));message("Reopened saved layout.");
  });
  el("download").onclick=()=>{
    const url=URL.createObjectURL(new Blob([serialize()],{type:"application/json"})),a=document.createElement("a");
    a.href=url;a.download=project.id+".json";a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
  };
  el("share").onclick=()=>execute(async()=>{
    const url=new URL(location.href);url.search="";url.hash=market?"market="+marketLink(rules.file(places)):"layout="+encodeURIComponent(serialize());
    const fallback=el("shareFallback");
    try{
      await navigator.clipboard.writeText(url.href);
      if(fallback)fallback.hidden=true;
      message("Layout link copied. Open it on your phone.");
    }catch(error){
      if(!fallback)throw error;
      fallback.hidden=false;el("shareURL").value=url.href;el("shareURL").select();
      message("Copy the selected market link to open this layout on your phone.");
    }
  });
  el("upload").onchange=()=>execute(async()=>{
    try{const f=el("upload").files[0];if(!f)return;if(f.size>65536)throw Error("Choose a layout under 64 KiB.");
      await commit(rules.read(JSON.parse(await f.text())));message("Opened layout file. Save to keep it in this browser.");
    }finally{el("upload").value="";}
  });
  let eye=market?[0,1.60,0]:[0,1.60,2.1],walking=false;
  function step(dx,dz){
    const x=market?clamp(eye[0]-dz,-2.3,28.3):clamp(eye[0]+dx,-3.2,3.2);
    const z=market?clamp(eye[2]+dx,-4.65,4.65):clamp(eye[2]+dz,-1.25,3.6);
    if(project.surfaces.some(s=>(s.kind??s.id)==="counter"&&x>s.x[0]-.2&&x<s.x[1]+.2&&z>s.z[0]-.2&&z<s.z[1]+.2)){message("The counter blocks the path.");return;}
    if(places.some(p=>(rules.surfaces.get(p.surface).kind??p.surface)==="floor"&&Math.hypot(x-p.position[0],z-p.position[2])<.2+rules.assets.get(p.asset).footprint)){
      message("A floor prop blocks the path.");return;
    }
    eye=[x,1.6,z];viewer.setView(eye,market?[x+4,1.45,z]:[x*.4,1.27,-.45]);message("Walking the aisle.");
  }
  el("walk").onclick=()=>{compare.exit();walking=true;el("steps").hidden=false;step(0,0);};
  for(const [id,dx,dz] of [["left",-.25,0],["right",.25,0],["forward",0,-.25],["back",0,.25]])el(id).onclick=()=>step(dx,dz);
  function keyboard(e){
    if(["INPUT","SELECT","TEXTAREA"].includes(e.target.tagName))return;
    if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==="z"&&!preview){
      e.preventDefault();el(e.shiftKey?"redo":"undo").click();return;
    }
    if(!walking||compare.active)return;
    const key={ArrowLeft:"left",ArrowRight:"right",ArrowUp:"forward",ArrowDown:"back",a:"left",d:"right",w:"forward",s:"back"}[e.key];
    if(key){e.preventDefault();el(key).click();}
  }
  inner.addEventListener("keydown",keyboard);document.addEventListener("keydown",keyboard);
  el("sourceView").onclick=()=>{
    walking=false;el("steps").hidden=true;compare.exit();
    const {eye,target}=project.reference.camera,scale=Math.max(1,1.10/(frame.clientWidth/frame.clientHeight));
    viewer.setView(eye.map((v,k)=>target[k]+(v-target[k])*scale),target);
  };
  let info=market?"Twelve stalls ready.":"Three props ready.";
  try{
    const params=new URLSearchParams(location.hash.slice(1)),shared=params.get("layout");
    if(market&&params.has("market")){places=rules.read(marketFromLink(params.get("market"),project));info="Opened shared market.";}
    else if(shared){places=rules.read(JSON.parse(shared));info="Opened shared layout.";}
    else if(!market && new URLSearchParams(location.search).get("example")==="shelf"){
      places=planArrangement("Duplicate the lantern on the upper shelf",defaults,rules,active);
      history.push(defaults);active=places.at(-1).id;info="Duplicate lantern on the upper shelf. Undo to return to the original stall.";
    }else{
      const saved=localStorage.getItem(cacheKey);if(saved){places=rules.read(JSON.parse(saved));info="Restored your saved layout.";}
      else if(market){
        const old=localStorage.getItem("flint:layout:"+seed.id+":v1");
        if(old){
          const migrated=seedToMarket(placementRules(seed).read(JSON.parse(old)),project);
          const placed=[];
          for(const p of migrated)placed.push(rules.problem(p,placed)?rules.place(p,p.surface,placed):p);
          places=rules.read(rules.file(placed));info="Opened the market with your saved Seed Merchant display.";
        }
      }
    }
  }catch(err){info="Opened original layout. "+err.message;}
  await show(places);el("sourceView").onclick();
  await new Promise(r=>frame.contentWindow.requestAnimationFrame(()=>frame.contentWindow.requestAnimationFrame(r)));
  refresh();el("editor").disabled=false;el("walk").disabled=false;el("sourceView").disabled=false;message(info);
}
start().catch(error=>message(error.message));
