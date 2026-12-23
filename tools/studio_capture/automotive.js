import * as T from "three";
import {control} from "/automotive/vehicle.js";
const $=id=>document.getElementById(id);
const views={
 Exterior:[[5.28,2.44,6.63],[0,.87,.245],29,false,true],
 Rear:[[5.08,2.65,-6.61],[0,.88,-.215],30,false,true],
 Side:[[9,1.35,0],[0,.95,0],28,false,true],
 Driver:[[.411,1.499,.101],[.285,1.183,1.01],78,true],
 Passenger:[[-.42,1.495,.11],[-.247,1.241,1.14],75,true],
 "Rear left":[[.42,1.51,-.65],[.08,1.29,1.05],84,true],
 "Rear center":[[0,1.536,-.66],[0,1.207,1.03],85,true],
 "Rear right":[[-.42,1.51,-.65],[-.08,1.29,1.05],84,true],
 Dashboard:[[.06,1.455,.265],[.07,1.189,.86],78,true],
 Console:[[-.23,1.433,.01],[.016,.91,.442],56,true],
 Engine:[[.69,2.5,3.576],[0,1.085,1.9],44],
 Underbody:[[.85,-1.73,2.15],[0,.44,.1],67]
};
function studioRig(stage,renderer){
 const set=new T.Group();stage.add(set);
 const room=new T.Scene();room.background=new T.Color(.235,.25,.28);
 for(const [x,y,z,w,h,power] of [[0,6,0,8,4,4],[5,3,1,8,.81,6],[-5,2,-1,7,1.51,4],[0,3,-6,6,2,4],[1,1,6,6,.54,3],[0,-3,0,14,14,.05]]){
  const card=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({color:new T.Color(power,power,power),side:T.DoubleSide}));
  card.position.set(x,y,z);card.lookAt(0,0,0);room.add(card)
 }
 const gen=new T.PMREMGenerator(renderer),radiance=gen.fromScene(room,.026);gen.dispose();
 room.children.forEach(o=>{o.geometry.dispose();o.material.dispose()});
 const shadow=new T.Mesh(new T.PlaneGeometry(100,100),new T.ShadowMaterial({opacity:.19}));
 shadow.position.y=-.011;shadow.rotation.x=-Math.PI/2;shadow.receiveShadow=true;set.add(shadow);
 const c=document.createElement("canvas");c.width=c.height=128;const ctx=c.getContext("2d"),grad=ctx.createRadialGradient(64,64,0,64,64,64);
 grad.addColorStop(0,"#000e");grad.addColorStop(.53,"#000a");grad.addColorStop(1,"#0000");ctx.fillStyle=grad;ctx.fillRect(0,0,128,128);
 const map=new T.CanvasTexture(c);
 for(const [x,z,w,h] of [[0,0,3.73,8.15],...[1,-1].flatMap(s=>[1.78,-1.57].map(z=>[s*.826,z,.741,.985]))]){
  const contact=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map,transparent:true,depthWrite:false,opacity:x?.99:.74}));
  contact.rotation.x=-Math.PI/2;contact.position.set(x,-.006,z);set.add(contact)
 }
 return {set,radiance}
}
export function mount(host){
 const {vehicle,stage,renderer,canvas,camera,orbit,sun,sky,editor,draw,renderScene,resize,quality,lighting,panel,dispose}=host;
 const {parts,root}=vehicle;
 document.body.classList.add("roam","auto");editor.editing(false);
 const ui=document.createElement("div");ui.id="auto";$("view").append(ui);
 const {set,radiance}=studioRig(stage,renderer),workshop=stage.environment;
 const fill=new T.HemisphereLight(0xe4ecff,0xffede1,1);stage.add(fill);
 const point=new T.PointLight(0xf7f8ff,0,6,2);stage.add(point);
 ui.innerHTML=`<nav><button id="autoProjects">F &nbsp; / &nbsp; Projects</button><b>Tacoma &nbsp; 2024</b><small>TRD OFF-ROAD &nbsp; • &nbsp; DOUBLE CAB</small><span class="spacer"></span><select id="layers" aria-label="Evidence layer"><option>Immersive</option><option>Reference</option><option>Reality</option></select><output id="source">Modeled · no scan</output><button id="options">Lighting & quality</button><button id="editAuto">Edit ↗</button></nav>
 <section id="autoSettings" hidden><b>Lighting</b><select id="lightSet" aria-label="Environment"><option>White showroom</option><option>Cinematic</option><option>Daylight</option><option>Workshop</option></select><label>Exposure <input type="range" id="ev" min=".25" max="2" step=".05" value="1"></label><b>Quality</b><select id="tier" aria-label="Quality"><option>Performance</option><option selected>High</option><option>Ultra</option></select><label>Field of view <input type="range" id="lens" min="20" max="98" value="29"></label><button id="lamp">Exterior lights</button><label>Steer <input id="angle" type="range" min="-1" max="1" step=".05" value="0"></label><button id="spin">Rotate wheels</button><small>VIN · ${root.userData.identity.vin}</small><small>Reference proportions and inferred parts. Vehicle condition unknown.</small></section>
 <div id="blank" hidden>No registered capture for this VIN.<br>Reality contains no generated surfaces.</div>
 <nav><button data-view="Exterior">Exterior</button><select id="interior" aria-label="Interior"><option disabled selected>Interior</option>${Object.keys(views).filter(n=>views[n][3]).map(n=>'<option>'+n+'</option>').join('')}</select><button data-view="Engine">Engine</button><button data-view="Underbody">Underbody</button><select id="components" aria-label="Components"><option disabled selected>Components</option>${[...parts.keys()].map(n=>'<option>'+n+'</option>').join('')}</select><button id="operate" hidden>Move</button><button id="closeAll">Close all</button><output id="selection">Drag to orbit · Tap a part</output></nav>`;
 resize();
 function change(s){
  const under=s.camera==="Underbody",inside=views[s.camera][3],empty=s.layer==="Reality"&&!root.userData.identity.asset.capture;
  $("blank").hidden=!empty;set.visible=!under&&!empty;fill.intensity=under?2.8:inside?1.015:.21;
  point.position.set(0,under?-1.2:1.642,under?0:1.917);point.intensity=under?6:s.camera==="Engine"?1.1:0;
  $("lamp").classList.toggle("active",s.lights);
  $("layers").value=s.layer;$("source").textContent=empty?"Unavailable":s.layer==="Immersive"?"Modeled · no scan":"Reference only";
  $("interior").selectedIndex=0;if(inside)$("interior").value=s.camera;
  $("lens").value=views[s.camera][2];ui.querySelectorAll("[data-view]").forEach(b=>b.classList.toggle("active",b.dataset.view===s.camera));
  const part=parts.get(s.selected);
  $("operate").hidden=!part?.userData.motion;
  if(part)$("components").value=s.selected;
  $("selection").textContent=part?part.userData.source:inside?"Drag to look · WASD":under?"Inferred layout":"Drag to orbit · Tap a part"
 }
 const api=control({...host,change,views});
 let env=0;
 async function environment(name){
  const token=++env;
  $("lightSet").value=name;
  if(name==="Daylight"){ $("environment").value="Daylight";await lighting();if(token!==env)return}
  else{
   const dark=name==="Cinematic";
   stage.background=new T.Color(dark?0x111721:name==="Workshop"?0x525a64:0xe6e8eb);
   stage.environment=name==="Workshop"?workshop:radiance.texture;stage.environmentIntensity=dark?.54:name==="Workshop"?.82:1.02;
   sun.intensity=dark?.63:1.66;sun.position.set(dark?-4:4,7,dark?-4:3)
  }
  renderer.toneMappingExposure=name==="Cinematic"?.87:1;$("ev").value=renderer.toneMappingExposure;renderScene()
 }
 function preset(name){
  $("quality").value=$("tier").value=name;
  for(const [n,p] of parts)if(n.endsWith("tread"))p.visible=name!=="Performance";
  quality()
 }
 Object.assign(api,{environment,quality:preset,metrics:()=>({...renderer.info.render,...renderer.info.memory})});window.flintVehicle=api;
 $("autoProjects").onclick=()=>{document.body.classList.toggle("drawer");panel("library")};
 $("options").onclick=()=>$("autoSettings").hidden=!$("autoSettings").hidden;
 $("lightSet").onchange=e=>environment(e.target.value);$("tier").onchange=e=>preset(e.target.value);
 $("ev").oninput=e=>{renderer.toneMappingExposure=+e.target.value;draw()};
 $("lens").oninput=e=>api.fov(+e.target.value);
 $("lamp").onclick=()=>api.lights();
 $("angle").oninput=e=>{for(const n of parts.keys())if(n.startsWith("Front")&&n.endsWith("hub"))api.articulate(n,+e.target.value)};
 $("spin").onclick=()=>{for(const n of parts.keys())if(n.endsWith("wheel"))api.articulate(n)};
 $("components").onchange=e=>api.select(e.target.value);
 $("operate").onclick=()=>api.articulate(api.state.selected);
 $("closeAll").onclick=()=>{for(const n of parts.keys())api.articulate(n,0);$("angle").value=0};
 $("interior").onchange=e=>api.view(e.target.value);$("layers").onchange=e=>api.layer(e.target.value);
 ui.querySelectorAll("[data-view]").forEach(b=>b.onclick=()=>api.view(b.dataset.view));
 let live=true;
 function stop(){
  if(!live)return;live=false;++env;
  api.dispose();ui.remove();stage.remove(fill,point,set);dispose(set);stage.environment=workshop;radiance.dispose();
  document.body.classList.remove("auto","roam","drawer");editor.editing(true);delete window.flintVehicle;resize()
 }
 $("editAuto").onclick=()=>{stop();$("space").value="Edit";$("space").onchange();lighting()};
 environment("White showroom");preset("High");api.view("Exterior",true);
 return {get active(){return live},dispose:stop}
}
