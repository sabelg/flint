// Automotive controller. The Studio host owns the WebGL context and orbit rig.
import * as T from "three";
const V=T.Vector3,clamp=T.MathUtils.clamp;
export function control({vehicle,canvas,camera,orbit,draw,renderScene,views,change}){
 const {root,parts,mats}=vehicle,events=new AbortController(),ray=new T.Raycaster(),keys=new Set(),moves=new Map();
 const state={camera:"Exterior",selected:null,lights:false,layer:"Immersive"};
 let flight,request=0,last=0,drag,inside=false,disposed=false,capture=null;
 function on(target,event,fn,options={}){target.addEventListener(event,fn,{...options,signal:events.signal})}
 function wake(){if(!request&&!disposed)request=requestAnimationFrame(tick)}
 function tick(t){
  request=0;const dt=Math.min(.05,(t-last)/1000);last=t;
  for(const [part,m] of moves){
   const u=clamp((t-m.time)/590,0,1);part.rotation[m.axis]=T.MathUtils.lerp(m.from,m.to,u*u*(3-2*u));
   if(u===1)moves.delete(part)
  }
  if(flight){
   const f=flight,u=clamp((t-f.start)/780,0,1),k=u*u*(3-2*u);
   camera.position.lerpVectors(f.eye,f.to,k);
   camera.quaternion.slerpQuaternions(f.q,f.dest,k);
   camera.fov=T.MathUtils.lerp(f.fov,f.angle,k);camera.updateProjectionMatrix();
   if(u===1){orbit.target.copy(f.target);orbit.enabled=!inside;if(orbit.enabled)orbit.update();flight=null}
  }else if(inside&&keys.size){
   const p=camera.position,s=dt*.55;
   camera.translateZ(s*(+keys.has("s")-keys.has("w")));camera.translateX(s*(+keys.has("d")-keys.has("a")));
   p.x=clamp(p.x,-.672,.672);p.y=clamp(p.y,1.16,1.71);p.z=clamp(p.z,-.72,.644)
  }
  if(moves.size||state.moving)renderScene();else draw();
  state.moving=moves.size>0;if(moves.size||flight||(inside&&keys.size))wake()
 }
 function articulate(name,value){
  const p=parts.get(name);if(!p?.userData.motion)return false;
  const [axis,limit]=p.userData.motion,from=p.rotation[axis],end=moves.get(p)?.to??from;
  const to=limit*clamp(value??(end?0:1),name.endsWith("hub")?-1:0,1);
  moves.set(p,{axis,from,to,time:performance.now()});wake();return true
 }
 function lights(on=!state.lights){state.lights=on;mats.Projector.emissiveIntensity=on?5:.24;mats["Tail lens"].emissiveIntensity=on?2:.14;change(state);draw()}
 function select(name,activate=false){
  const g=parts.get(name);if(!g)return;
  state.selected=name;
  if(activate){
   if(["Headlights","Tail lights"].includes(name))lights();
   else for(let p=g;p&&p!==root;p=p.parent)if(articulate(p.name))break
  }
  change(state);return g
 }
 function view(name,instant=false){
  const v=views[name];if(!v)throw Error("Unknown inspection camera");
  state.camera=name;inside=!!v[3];keys.clear();orbit.enabled=false;
  if(name==="Engine")articulate("Hood",1);
  const to=new V(...v[0]),target=new V(...v[1]);
  if(v[4])to.sub(target).multiplyScalar(Math.max(1,1.51/camera.aspect)).add(target);
  const dest=new T.Quaternion().setFromRotationMatrix(new T.Matrix4().lookAt(to,target,camera.up));
  flight={eye:camera.position.clone(),q:camera.quaternion.clone(),fov:camera.fov,to,target,dest,angle:v[2],start:performance.now()-(instant?800:0)};
  orbit.maxPolarAngle=name==="Underbody"?Math.PI:Math.PI*.534;
  change(state);wake()
 }
 function layer(mode){
  if(!["Reference","Reality","Immersive"].includes(mode))throw Error("Unknown vehicle layer");
  state.layer=mode;root.visible=mode!=="Reality";
  if(capture)capture.visible=mode!=="Reference";
  for(const p of parts.values())p.visible=!(mode==="Reference"&&p.userData.source==="Inferred")&&!(mode==="Immersive"&&capture?.userData.replaces.includes(p.name));
  change(state);renderScene()
 }
 function attachReality(object,regions){
  // Suppress an entire reference component wherever evidence exists. Unknown
  // alignment is viewable only on its own, never behind a generated surface.
  if(!regions.length||regions.some(n=>!parts.has(n)))throw Error("Map all observed regions before combining layers");
  capture?.removeFromParent();capture=object;object.userData.replaces=[...regions];root.parent.add(object);layer("Reality")
 }
 on(canvas,"pointerdown",e=>{if(!e.isPrimary){drag=null;return}drag={x:e.clientX,y:e.clientY,px:e.clientX,py:e.clientY};canvas.focus();canvas.setPointerCapture(e.pointerId)});
 on(canvas,"pointermove",e=>{
  if(!drag||!inside||!e.buttons||flight)return;
  const a=new T.Euler().setFromQuaternion(camera.quaternion,"YXZ");
  a.y-=(e.clientX-drag.px)*.004;a.x=clamp(a.x-(e.clientY-drag.py)*.004,-1.46,1.46);
  drag.px=e.clientX;drag.py=e.clientY;camera.quaternion.setFromEuler(a);draw()
 });
 on(canvas,'pointercancel',()=>drag=null);
 on(canvas,'pointerup',e=>{
  const d=drag;drag=null;if(!d||e.button||Math.hypot(e.clientX-d.x,e.clientY-d.y)>5||flight||!root.visible)return;
  const r=canvas.getBoundingClientRect();
  ray.setFromCamera({x:2*(e.clientX-r.left)/r.width-1,y:1-2*(e.clientY-r.top)/r.height},camera);
  for(const hit of ray.intersectObject(root)){
   let p=hit.object;while(p&&!p.userData.component)p=p.parent;
   if(!p||!p.visible)continue;
   if(inside&&hit.object.material.transparent)continue;
   select(p.name,true);break
  }
 });
 on(canvas,"wheel",e=>{if(inside){e.preventDefault();fov(camera.fov+e.deltaY*.04)}},{passive:false});
 function fov(angle){camera.fov=clamp(angle,20,98);camera.updateProjectionMatrix();draw()}
 on(window,"keydown",e=>{if(e.key==="Escape"){document.exitPointerLock?.();if(inside)view("Exterior")}
 if(inside&&e.target===canvas&&"wasd".includes(e.key.toLowerCase())){keys.add(e.key.toLowerCase());wake()}});
 on(window,"keyup",e=>keys.delete(e.key.toLowerCase()));on(window,"blur",()=>keys.clear());
 return {state,parts,select,articulate,view,lights,layer,attachReality,fov,dispose(){disposed=true;events.abort();cancelAnimationFrame(request);capture?.removeFromParent();orbit.enabled=true;orbit.maxPolarAngle=Math.PI}}
}
