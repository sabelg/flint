import * as T from './render.mjs';
import { Terrain } from './terrain.mjs';
import { model, landscape, setPiece } from './scenery.mjs';

const el=id=>document.getElementById(id);
const forms=['Base','Titan','Dasher','Glider','Siphon'];
const powers=['Maroon','Titan · heavy smash','Dasher · sprint','Glider · hold jump','Siphon · build with Use'];
const saveKey='flint-deepsong-v1';
const touch=matchMedia('(pointer: coarse)').matches||navigator.maxTouchPoints>0;
document.body.classList.toggle('mobile',touch);
const keys=new Set(), stick={x:0,y:0}, player=new T.Vector3(), hero=new T.Group(),scene=new T.Scene();
const camera=new T.PerspectiveCamera(57,1,.12,190);
const sky=[0xcbd9b4,0x829fb3,0x8a939c,0x9fcacc,0xb19d90,0xc5dce3,0xd9bfa8,0xa49789];
const bearing=(dx,dz)=>Math.atan2(dx,-dz);
const audio=name=>new Audio(new URL(name,import.meta.url).href);
const music=audio('bed.ogg');music.loop=true;music.volume=.26;
const effects={hit:audio('crumble.wav'),jump:audio('launch.wav'),use:audio('menu_confirm.wav')};
let sound=false;
function sfx(key){if(sound){const a=effects[key];a.volume=.4;a.currentTime=0;a.play().catch(()=>{})}}
function syncAudio(){if(sound&&phase==='play')music.play().catch(()=>{});else music.pause()}
el('sound').onclick=()=>{sound=!sound;el('sound').textContent=sound?'Sound on':'Sound off';el('sound').setAttribute('aria-pressed',sound);el('sound').setAttribute('aria-label',sound?'Mute sound':'Enable sound');syncAudio()};

let levels,ground,props,actors=[],goals=[],portal,index=0,level;
let phase='load',started=false,form=0,formRequest=0,modelRoot,mixer,clips,currentAction,animation;
let yaw=0,tilt=.43,vy=0,grounded=false,heading=0,stride=0,special='',specialUntil=0,cooldown=0,immune=0;
let health=3,ore=0,shards=0,unlocked=new Set([0]),marked=new Set(),removed=new Set(),messageUntil=0;
let shadow,renderer,time=0,last=0,stickId=null,look=null,heldJump=false;
const tick=()=>performance.now()/1000;
function notify(message,seconds=2.3){el('hint').textContent=message;messageUntil=tick()+seconds}
function resetInput(){keys.clear();stick.x=stick.y=0;stickId=look=null;heldJump=false;el('stick').firstElementChild.style.transform=''}
function updateHUD(){
  el('layer').textContent=level.name;el('objective').textContent=level.objective+' · '+marked.size+'/'+goals.length;
  el('inventory').textContent='Hearts '+health+'/3   ·   Ore '+ore+'   ·   Shards '+shards;
  el('form').textContent=powers[form];el('form').title='Cycle unlocked forms';
}
function save(){
  if(!started||!ground||phase==='load'||phase==='end')return;
  try{localStorage.setItem(saveKey,JSON.stringify({index,position:player.toArray(),yaw,health,ore,shards,form,unlocked:[...unlocked],marked:[...marked],removed:[...removed],changes:[...ground.changes]}))}catch{}
}
function read(){try{return JSON.parse(localStorage.getItem(saveKey))}catch{return null}}
function animate(name){
  if(!mixer||animation===name)return;
  const clip=clips.get('Maroon_'+name);if(!clip)return;
  const action=mixer.clipAction(clip);
  if(currentAction)currentAction.fadeOut(.13);
  action.reset().fadeIn(.13).play();currentAction=action;animation=name;
}
async function changeForm(id){
  if(!unlocked.has(id))return;
  const request=++formRequest;
  const asset=await model(forms[id]);if(request!==formRequest)return;
  if(mixer){mixer.stopAllAction();mixer.uncacheRoot(modelRoot);hero.remove(modelRoot)}
  modelRoot=asset.scene;modelRoot.position.set(0,0,0);modelRoot.scale.setScalar(1);
  modelRoot.updateMatrixWorld(true);
  const bounds=new T.Box3().setFromObject(modelRoot),scale=(id===1?2.85:2.42)/(bounds.max.y-bounds.min.y);
  modelRoot.scale.setScalar(scale);modelRoot.position.y=-bounds.min.y*scale;hero.add(modelRoot);
  form=id;mixer=new T.AnimationMixer(modelRoot);animation=currentAction=null;animate('Idle');if(level)updateHUD();
}
function choose(id){changeForm(id).catch(()=>notify('This form could not load. Try again.'))}
function respawn(){
  const [x,y,z]=level.spawn;
  player.set(x+.5,ground.floor(x+.5,z+.5,y),z+.5);vy=0;health=3;grounded=true;
  const [gx,,gz]=level.goals[0];yaw=bearing(gx-x,gz-z);heading=yaw;
}
function object(kind,position,id){
  const mesh=setPiece(kind,index),[x,y,z]=position;
  const floor=ground.floor(x,z,y);
  mesh.position.set(x,floor,z);props.add(mesh);
  return {kind,id,mesh,x,z,floor,phase:x*.9+z,alive:true};
}
async function enter(i,data=null){
  phase='load';resetInput();syncAudio();el('play').disabled=true;
  index=i;level=levels[i];
  const res=await fetch(new URL('layer'+i+'.vox',import.meta.url));if(!res.ok)throw Error('Cavern download failed');
  const packed=await res.arrayBuffer();
  if(ground)ground.dispose();
  if(props){scene.remove(props);props.traverse(n=>{if(n.isInstancedMesh)n.dispose()})}
  ground=new Terrain(scene,level,packed);
  for(const [slot,value] of data?.changes||[])if(Number.isInteger(slot)&&slot>=0&&slot<ground.cells.length){
    ground.cells[slot]=value;ground.changes.set(slot,value);
  }
  ground.build();props=new T.Group();scene.add(props);
  marked=new Set(data?.marked||[]);removed=new Set(data?.removed||[]);
  goals=level.goals.map((p,k)=>object('goal',p,k));goals.forEach(o=>o.mesh.visible=!marked.has(o.id));
  portal=object('portal',level.portal,-1);
  actors=level.entities.flatMap(([kind,pos],id)=>kind.startsWith('light.')||removed.has(id)?[]:[object(kind,pos,id)]);
  landscape(props,ground,i).catch(()=>{});
  scene.background=new T.Color(sky[i]);scene.fog=new T.FogExp2(sky[i],.018);
  respawn();
  if(data?.position?.length===3&&ground.canStand(...data.position))player.fromArray(data.position);
  if(Number.isFinite(data?.yaw))yaw=heading=data.yaw;
  if(data){health=data.health||3;ore=data.ore||0;shards=data.shards||0;unlocked=new Set([0,...data.unlocked||[]])}
  await changeForm(data?.form??form);
  syncHero();frameCamera(true);updateHUD();
}
function hideGame(hidden){
  el('menu').hidden=!hidden;
  for(const id of ['hud','pause','waypoint'])el(id).hidden=hidden;
  el('touch').hidden=hidden||!touch;
  if(hidden)el('hint').textContent='';
}
function play(){if(phase!=='menu'&&phase!=='pause')return;phase='play';started=true;hideGame(false);resetInput();syncAudio();notify(level.objective);frameCamera(true);save()}
function pause(){if(phase!=='play')return;phase='pause';save();resetInput();syncAudio();hideGame(true);el('play').textContent='Resume journey';el('story').textContent=level.name+' · '+level.objective;el('restart').hidden=false}
function fail(error){phase='error';hideGame(true);el('story').textContent='DeepSong could not open. '+error.message;el('play').textContent='Try again';el('play').disabled=false;el('play').onclick=()=>location.reload();console.error(error)}
el('pause').onclick=pause;el('play').onclick=play;
el('restart').onclick=async()=>{
  if(phase!=='end'&&!confirm('Start a new journey and replace the saved one?'))return;
  try{localStorage.removeItem(saveKey)}catch{}
  unlocked=new Set([0]);shards=ore=form=0;el('restart').hidden=true;el('play').hidden=false;el('restart').textContent='New journey';
  try{await enter(0);phase='menu';el('play').disabled=false;play()}catch(e){fail(e)}
};
el('form').onclick=()=>{const ids=[...unlocked].sort();choose(ids[(ids.indexOf(form)+1)%ids.length])};
el('recover').onclick=()=>{respawn();syncHero();frameCamera(true);updateHUD();save();notify('Back on safe ground')};
function distance(o){return Math.hypot(o.mesh.position.x-player.x,o.mesh.position.z-player.z)}
function nearby(o){return distance(o)<4.6&&Math.abs(o.floor-player.y)<5}
function nextTarget(){return goals.filter(o=>!marked.has(o.id)).sort((a,b)=>distance(a)-distance(b))[0]||portal}
function waypoint(){
  const target=nextTarget(),dx=target.x-player.x,dz=target.z-player.z;
  const angle=bearing(dx,dz)-yaw,step=((Math.round(angle/(Math.PI/4))%8)+8)%8;
  const label=target===portal?'Gate':index<2?'Carving':'Target';
  el('waypoint').textContent=['↑','↗','→','↘','↓','↙','←','↖'][step]+' '+label+' · '+Math.round(distance(target))+' m';
  if(tick()>messageUntil)el('hint').textContent=nearby(target)?(target===portal?'Use the gate':index<2?'Use the carving':'Smash the target'):'';
}
async function advance(){
  if(index===levels.length-1){
    phase='end';try{localStorage.removeItem(saveKey)}catch{}hideGame(true);syncAudio();
    el('story').textContent='The pump falls silent. The hum returns to the mountain. You brought Maroon through all eight caverns with '+shards+' shards.';
    el('play').hidden=true;el('restart').hidden=false;el('restart').textContent='Play again';return;
  }
  hideGame(true);el('play').textContent='Opening the next cavern…';el('story').textContent=levels[index+1].name;
  try{await enter(index+1);el('play').disabled=false;phase='menu';play();notify(level.name+' · '+level.objective,4)}catch(e){fail(e)}
}
function mark(goal){
  marked.add(goal.id);goal.mesh.visible=false;sfx('use');
  if(index<2){const id=index*2+goal.id+1;unlocked.add(id);choose(id);notify(forms[id]+' awakened',3)}
  else notify('Target shattered');
  updateHUD();save();
}
function action(type){
  if(phase!=='play')return;
  if(type==='jump'){if(grounded){vy=11;grounded=false;sfx('jump')}return}
  if(tick()<cooldown)return;
  cooldown=tick()+.25;
  const target=goals.find(o=>!marked.has(o.id)&&nearby(o));
  if(type==='use'){
    if(target&&index<2){mark(target);return}
    if(nearby(portal)){
      if(marked.size===goals.length){sfx('use');advance()}else notify('Finish the cavern objective to open the gate');
      return;
    }
    if(form===4){
      const block=ground.edit(player.x+Math.sin(heading)*2.3,player.y-.35,player.z-Math.cos(heading)*2.3,1.35,2,true);
      if(block.broken){sfx('use');notify('Clay platform raised');save()}return;
    }
    waypoint();notify(index<2?'Find a glowing carving and use it':'Smash the glowing targets, then use the gate');return;
  }
  special=type==='dig'?'Burrow':'Punch_1';specialUntil=tick()+.48;sfx('hit');
  if(type==='hit'&&target&&index>=2){mark(target);return}
  const enemy=actors.find(o=>o.alive&&o.kind.startsWith('enemy.')&&nearby(o));
  if(type==='hit'&&enemy){enemy.alive=enemy.mesh.visible=false;removed.add(enemy.id);ore+=2;updateHUD();save();notify('Cavern guardian defeated');return}
  const down=type==='dig',reach=down?.65:2.05;
  const cut=ground.edit(player.x+Math.sin(heading)*reach,player.y+(down?-.65:1),player.z-Math.cos(heading)*reach,form===1?2.3:1.55,form===1?2:1);
  if(cut.broken){ore+=cut.dust;updateHUD();save();notify('Mined '+cut.dust+' ore',1.2)}
}
function moveAxis(axis,amount){
  if(!amount)return;
  const x=player.x+(axis==='x'?amount:0),z=player.z+(axis==='z'?amount:0);
  if(ground.canStand(x,player.y,z)){player.x=x;player.z=z}
  else if(grounded&&ground.canStand(x,player.y+1,z)&&ground.canStand(player.x,player.y+1,player.z)){
    player.set(x,player.y+1,z);
  }
}
function step(dt){
  yaw+=((keys.has('ArrowRight')?1:0)-(keys.has('ArrowLeft')?1:0))*dt*2.3;
  let x=stick.x+(keys.has('KeyD')?1:0)-(keys.has('KeyA')?1:0);
  let z=-stick.y+(keys.has('KeyW')||keys.has('ArrowUp')?1:0)-(keys.has('KeyS')||keys.has('ArrowDown')?1:0);
  stride=Math.hypot(x,z);
  if(stride>.08){
    const speed=(form===2?13:8.2)*dt/Math.max(1,stride);
    const dx=Math.cos(yaw)*x+Math.sin(yaw)*z,dz=Math.sin(yaw)*x-Math.cos(yaw)*z;
    heading=bearing(dx,dz);moveAxis('x',dx*speed);moveAxis('z',dz*speed);
  }
  vy=Math.max(form===3&&(heldJump||keys.has('Space'))?-2.0:-24,vy-27*dt);
  const dy=vy*dt;
  if(ground.canStand(player.x,player.y+dy,player.z)){player.y+=dy;grounded=false}
  else {
    let lo=0,hi=1;for(let i=0;i<7;i++){const t=(lo+hi)/2;if(ground.canStand(player.x,player.y+t*dy,player.z))lo=t;else hi=t}
    player.y+=dy*lo;grounded=vy<=0;vy=0;
  }
  for(const o of actors){
    if(!o.alive)continue;
    const m=o.mesh;
    if(!o.kind.startsWith('enemy.')){
      m.rotation.y+=dt*1.4;m.position.y=o.floor+Math.sin(time*2+o.phase)*.2;
      if(distance(o)<1.8&&Math.abs(player.y-o.floor)<3){
        o.alive=m.visible=false;removed.add(o.id);if(o.kind.endsWith('ore'))ore+=5;else shards++;
        sfx('use');notify(o.kind.split('.')[1]+' collected');updateHUD();save();
      }
      continue;
    }
    const d=distance(o),dx=player.x-m.position.x,dz=player.z-m.position.z;
    if(d<9&&d>.9){
      const nx=m.position.x+dx/d*dt*1.65,nz=m.position.z+dz/d*dt*1.65;
      const floor=ground.floor(nx,nz,o.floor);
      if(Math.abs(floor-o.floor)<=1){m.position.x=nx;m.position.z=nz;o.floor=floor}
      m.rotation.y=Math.atan2(dx,dz);
    }
    m.position.y=o.floor+(o.kind.endsWith('flyer')?.9:0)+.09*Math.sin(time*5+o.phase);
    if(d<1.55&&Math.abs(player.y-o.floor)<2.4&&time>immune){health--;immune=time+2.5;
      if(!health){respawn();notify('Maroon returned to his den')}else notify('Guardian nearby · Smash to defend');
      updateHUD();save();
    }
  }
}
function syncHero(){
  hero.position.copy(player);hero.rotation.y=Math.PI-heading;
  const floor=ground.floor(player.x,player.z,player.y);
  shadow.position.set(player.x,floor+.025,player.z);
  shadow.visible=floor<=player.y+.15;shadow.scale.setScalar(Math.max(.44,1-(player.y-floor)*.12));
  animate(specialUntil>tick()?special:!grounded?(vy>0?'Jump':form===3?'Glide':'Fall'):stride>.08?'Run':'Idle');
}
function frameCamera(snap=false,dt=.016){
  const menu=phase==='menu'&&!started,angle=menu?yaw-.17:yaw;
  if(menu)hero.rotation.y=-angle-.23;
  const aim=player.clone();aim.y+=menu?1.38:1.65;
  const dx=-Math.sin(angle),dz=Math.cos(angle),rise=menu?.31:tilt;
  let dist=menu?5.35:7.8;
  for(let s=.5;s<dist;s+=.25)if(ground.at(aim.x+dx*s,aim.y+rise*s,aim.z+dz*s)){dist=Math.max(.5,s-.32);break}
  const pos=aim.clone().add(new T.Vector3(dx*dist,rise*dist,dz*dist));
  if(snap)camera.position.copy(pos);else camera.position.lerp(pos,1-Math.exp(-14*dt));
  if(menu&&!touch){aim.x-=Math.cos(angle)*1.45;aim.z-=Math.sin(angle)*1.45}
  camera.lookAt(aim);
}
function frame(ms){
  const dt=Math.min(.07,Math.max(0,(ms-last)*.001));last=ms;time+=dt;
  if(phase==='play'){
    const count=Math.max(1,Math.ceil(dt/.014));for(let i=0;i<count;i++)step(dt/count);
    syncHero();frameCamera(false,dt);waypoint();if(Math.floor(time/4)!==Math.floor((time-dt)/4))save();
  }else if(phase==='menu'&&ground)frameCamera(true);
  if(phase!=='load'&&ground){mixer?.update(dt);renderer.render(scene,camera)}
  requestAnimationFrame(frame);
}
const buttons={KeyJ:'hit',KeyK:'dig',KeyE:'use',Space:'jump'};
addEventListener('keydown',e=>{
  if(phase==='pause'&&e.code==='Escape'){play();return}
  if(phase!=='play')return;
  if(!['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Escape','KeyR',...Object.keys(buttons)].includes(e.code)&&!/^Digit[0-4]$/.test(e.code))return;
  e.preventDefault();keys.add(e.code);if(e.repeat)return;
  if(buttons[e.code])action(buttons[e.code]);else if(e.code==='Escape')pause();
  else if(e.code==='KeyR')el('recover').click();else if(e.code.startsWith('Digit'))choose(+e.code.slice(-1));
});
addEventListener('keyup',e=>keys.delete(e.code));
const pad=el('stick');
function setStick(e){const r=pad.getBoundingClientRect();let x=(e.clientX-r.left-r.width/2)/(r.width*.42),y=(e.clientY-r.top-r.height/2)/(r.height*.42);const n=Math.max(1,Math.hypot(x,y));stick.x=x/n;stick.y=y/n;pad.firstElementChild.style.transform='translate('+stick.x*28+'px,'+stick.y*28+'px)'}
pad.onpointerdown=e=>{if(stickId!==null)return;stickId=e.pointerId;pad.setPointerCapture(stickId);setStick(e)};
pad.onpointermove=e=>{if(stickId===e.pointerId)setStick(e)};
pad.onlostpointercapture=()=>{stickId=null;stick.x=stick.y=0;pad.firstElementChild.style.transform=''};
for(const b of document.querySelectorAll('[data-action]')){
  b.onpointerdown=e=>{b.setPointerCapture(e.pointerId);if(b.dataset.action==='jump')heldJump=true;action(b.dataset.action)};
  b.onlostpointercapture=()=>{if(b.dataset.action==='jump')heldJump=false};
  b.onclick=e=>{if(e.detail===0)action(b.dataset.action)};
}
const canvas=el('world');
canvas.onpointerdown=e=>{if(phase==='play'&&!look){look={id:e.pointerId,x:e.clientX,y:e.clientY};canvas.setPointerCapture(e.pointerId)}};
canvas.onpointermove=e=>{if(look?.id===e.pointerId){yaw+=(e.clientX-look.x)*.008;tilt=Math.min(1.15,Math.max(-.08,tilt+(e.clientY-look.y)*.006));look.x=e.clientX;look.y=e.clientY}};
canvas.onlostpointercapture=()=>{look=null};
canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();save();fail(new Error('Graphics were interrupted. Reload to resume your journey.'))});
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});addEventListener('pagehide',save);
async function boot(){
  renderer=new T.WebGLRenderer({canvas,antialias:true,powerPreference:'low-power'});
  function resize(){renderer.setPixelRatio(Math.min(devicePixelRatio,touch?1.35:1.65));renderer.setSize(canvas.clientWidth,canvas.clientHeight,false);camera.aspect=canvas.clientWidth/canvas.clientHeight;camera.updateProjectionMatrix()}
  resize();addEventListener('resize',resize);
  shadow=new T.Mesh(new T.CircleGeometry(.79,28),new T.MeshBasicMaterial({color:0x243323,transparent:true,opacity:.28,depthWrite:false}));
  shadow.rotation.x=-Math.PI/2;scene.add(shadow);
  scene.add(hero,new T.HemisphereLight(0xfff3d6,0xb5bb9c,1.82));
  const sun=new T.DirectionalLight(0xffe0a9,2.1);sun.position.set(-24,47,16);scene.add(sun);
  const [info,motion]=await Promise.all([fetch(new URL('layers.json',import.meta.url)).then(r=>r.json()),model('motion')]);
  levels=info;clips=new Map(motion.animations.map(clip=>[clip.name,clip]));
  let data=read();if(!Number.isInteger(data?.index)||!levels[data.index])data=null;
  await enter(data?.index||0,data);
  phase='menu';el('play').disabled=false;el('play').textContent=data?'Continue journey':'Play DeepSong';el('restart').hidden=!data;
  if(data)el('story').textContent=level.name+' · '+level.objective;
  requestAnimationFrame(frame);
}
boot().catch(fail);
