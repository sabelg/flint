// The renderer and the freestanding camera use exactly the same surveyed geometry.
const motion=new WebAssembly.Instance(new WebAssembly.Module(
  Uint8Array.from(atob($('motion').textContent.trim()),c=>c.charCodeAt(0))),
  {env:{sinf:Math.sin,cosf:Math.cos,fmaxf:Math.max,fminf:Math.min}}).exports;
const address=motion.__heap_base.value, length=12+4*bounds.length;
if(address+4*length>motion.memory.buffer.byteLength)motion.memory.grow(1);
const state=new Float32Array(motion.memory.buffer,address,length);
state.set([lower[0],upper[0],lower[1],upper[1]],8);
bounds.forEach(([p,size],j)=>state.set([p[0],p[2],size[0]*.5,size[2]*.5],12+j*4));
let last=0,elapsed=5,turn=0,tilt=0,stickX=0,stickY=0,frames=0;
const keys=new Set(), reduced=matchMedia('(prefers-reduced-motion:reduce)').matches;
const pad=$('pad');
let mouseSpeed=1;
canvas.addEventListener('wheel',e=>{zoom=Math.min(1.37,Math.max(.51,zoom*Math.exp(e.deltaY*.00081)))},{passive:true,capture:true});
const controls=createFlintWalkControls({surface:canvas,pad,
  onLook(dx,dy){
    if(document.pointerLockElement!==canvas){turn-=dx*.0037*zoom*mouseSpeed;tilt-=dy*.0037*zoom*mouseSpeed}
  },
  onTap(x,y){tapRoom(x,y)},
  onStick(x,y){stickX=x;stickY=y;$('stick').style.transform='translate('+x*30+'px,'+(-y*30)+'px)'},
  onReset(){keys.clear();turn=tilt=0;state[5]=state[6]=0}
});
function step(dt){
  let key=k=>Number(keys.has(k));
  state.set([...pos,yaw,pitch]);
  const ok=motion.flint_walk(address,bounds.length,dt,
    key('w')-key('s')+stickY,key('d')-key('a')+stickX,key('shift')?2.56:1.46,
    turn+(key('arrowright')-key('arrowleft'))*dt*1.68,
    tilt+(key('arrowup')-key('arrowdown'))*dt*1.27);
  if(!ok)fail('This view is obstructed.');
  pos=Array.from(state.subarray(0,3));yaw=state[3];pitch=state[4];turn=tilt=0;
}
const previews=@@PREVIEWS@@;
function menu(open){
  openMixer(false);
  if(desktop){
    $('pcOptions').hidden=true;
    $('display').setAttribute('aria-expanded','false');
    if(open&&document.pointerLockElement===canvas)document.exitPointerLock();
  }
  $('menu').hidden=!open;
  $('views').setAttribute('aria-expanded',String(open));
  if(open)controls.reset();
}
function jump(n){
  menu(false);controls.reset();go(n);
  $('num').textContent=String(n+1).padStart(2,'0');
  $('progress').style.width=100*(n+1)/shots.length+'%';
  document.querySelectorAll('.choice').forEach((el,j)=>{
    el.classList.toggle('chosen',n===j);
    el.setAttribute('aria-current',n===j?'true':'false');
  });
  step(0);
  if(frames>0&&!opts.has('capture')&&!reduced)canvas.animate([{opacity:.3},{opacity:1}],{duration:350});
}
names.forEach((name,n)=>{
  const b=document.createElement('button');b.className='choice';
  if(previews[n]){const img=new Image();img.alt='';img.src='data:image/jpeg;base64,'+previews[n];b.append(img)}
  b.append(document.createTextNode(name));const num=document.createElement('span');
  num.textContent='0'+(n+1);b.append(num);b.onclick=()=>jump(n);$('list').append(b);
});
$('views').onclick=()=>menu($('menu').hidden);
$('prev').onclick=()=>jump((room+shots.length-1)%shots.length);
$('next').onclick=()=>jump((room+1)%shots.length);
$('hide').onclick=$('reveal').onclick=()=>{menu(false);document.body.classList.toggle('quiet')};
if(!document.fullscreenEnabled)$('full').hidden=true;
$('full').onclick=async()=>{
  menu(false);
  try{
    if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();
  }catch{if(desktop)$('pcStatus').textContent='Full screen unavailable. Try F11.'}
};
document.addEventListener('fullscreenchange',()=>{$('full').textContent=document.fullscreenElement?'Exit full screen':'Full screen'});
$('lamps').onclick=()=>{$('lamps').setAttribute('aria-pressed',String(lit=!lit))};
$('weather').onclick=()=>{storm=!storm;resetWeather();$('weather').setAttribute('aria-pressed',String(storm));updateMix()};
$('photo').onclick=()=>{
  menu(false);render(elapsed);
  canvas.toBlob(blob=>{if(!blob)return;const a=document.createElement('a');
    a.href=URL.createObjectURL(blob);a.download='Rain Room - '+names[room]+'.png';a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),5000)});
};
window.addEventListener('keydown',e=>{
  if(e.metaKey||e.altKey||e.ctrlKey)return;
  const k=e.key.toLowerCase();
  if(e.target.type==='range'&&k.startsWith('arrow'))return;
  if(['w','s','a','d','shift','arrowleft','arrowright','arrowup','arrowdown'].includes(k)){
    keys.add(k);e.preventDefault();menu(false);return;
  }
  if(e.repeat)return;
  if(k==='escape'){menu(false);document.body.classList.remove('quiet')}
  if(/^[1-9]$/.test(k))jump(+k-1);
  const target={l:'lamps',m:'sound',r:'weather',h:'hide',v:'views','[':'prev',']':'next'}[k];
  if(target)$(target).click();
});
window.addEventListener('keyup',e=>keys.delete(e.key.toLowerCase()));

canvas.addEventListener('dblclick',()=>{zoom=1});
canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();$('failure').textContent='Graphics paused. Waiting for the device…';$('failure').hidden=false});
canvas.addEventListener('webglcontextrestored',()=>location.reload());

@@RECORDS@@
@@THUNDER@@
@@WIND@@
@@ACOUSTICS@@
@@WINDOW@@
@@DEVICES@@
@@STORM@@
function tick(now){
  const dt=last?Math.max(0,Math.min(.065,(now-last)*.001)):0;
  last=now;step(dt);
  if(!reduced)elapsed+=dt;
  render(elapsed);frames++;
  requestAnimationFrame(tick);
}
window.rain={go:jump,render,triangles,instances,gl,telemetry:()=>({pos,yaw,pitch,frames,room,lit,storm,zoom,elapsed,wasm:motion.flint_walk instanceof Function})};
jump(room);
render(5);
if(opts.has('capture'))document.body.classList.add('quiet','capture');else requestAnimationFrame(tick);
document.body.dataset.ready='yes';
