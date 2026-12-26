const state=new Float32Array(motion.memory.buffer,address,count);
state.set([-45.9,45.9,-38.9,42.1],8);
const names=['Cooper entrance','Fireside lobby','Courtyard pool','Cooper corridor','Studio 215','Private balcony','Suite 119','Residence 110','Meeting room','Fitness room','Garage','Cooper café','Cooper lift','Durant lift','Pool terrace','Durant Street','Alpine bedroom','Studio kitchen','Reading nook','Hearthside','Market windows','Spa garden','Cooper portico','Durant row','Check-in desk','Espresso bar','Café gallery','Boardroom'];
const themes=['Silver','Spruce','Copper','Golden','Midnight','Maroon','Willow','Glacier','Granite','Cedar'];
const motifs=['Grove','Ridge','Creek','Meadow','Pass','Peak','Lake','Bend','Trail','Hollow'];
const suiteName=n=>{const key=suiteKeys.get(n);return themes[Math.floor(key/10)]+' '+motifs[key%10]};
const suiteOrder=[...suiteKeys.keys()].sort((a,b)=>a-b);
const cores=[{name:'Cooper',z:18.35,a:-1,top:3},{name:'Durant',z:-10,a:1,top:2}];
const floorAt=y=>Math.round((y-1.6)/3.2);
const reduced=matchMedia('(prefers-reduced-motion:reduce)').matches;
const keys=new Set();
let suitePaging=false,bedNumber=0,deckNumber=0;
let selected=0,turn=0,tilt=0,sx=0,sy=0,clock=5,last=0,lift=null,preset=true;
let level=0,ramp=null,numBounds=0,cache='',audio=null;
function updateBounds(){
  const tx=Math.floor(pos[0]/5),tz=Math.floor(pos[2]/5),hash=tx+','+tz+','+level;
  if(cache===hash)return;
  cache=hash;numBounds=0;
  for(const [[x,y,z],[w,,d]] of bounds){
    if(Math.abs(y-level*3.2)>.5||Math.abs(x-tx*5-2.5)>w*.5+4.1||Math.abs(z-tz*5-2.5)>d*.5+4.1)continue;
    state.set([x,z,w*.5,d*.5],12+numBounds++*4);
  }
}
function clear(x,z,fl=level,r=.212){
  return !bounds.some(([[u,y,v],[w,,d]])=>Math.abs(y-fl*3.2)<.5&&
    Math.max(0,Math.abs(x-u)-w*.5)**2+Math.max(0,Math.abs(z-v)-d*.5)**2<r*r);
}
function navigate(dt,forward,right,speed){
  updateBounds();
  state.set([...pos,yaw,pitch]);
  const x=pos[0],z=pos[2];
  motion.flint_walk(address,numBounds,dt,forward,right,speed,turn,tilt);
  turn=tilt=0;
  pos=[state[0],state[1],state[2]];yaw=state[3];pitch=state[4];
  if(!ramp){
    for(const core of cores){
      const t0=(z-core.z)*core.a,t1=(pos[2]-core.z)*core.a;
      if(pos[0]>1.31&&pos[0]<2.97){
        if(t0<=0&&t1>0&&level<core.top)ramp={...core,base:level};
        if(t0>=5.2&&t1<5.2&&level>-1)ramp={...core,base:level-1};
      }
    }
  }
  if(ramp){
    const t=(pos[2]-ramp.z)*ramp.a/5.2;
    pos[0]=Math.max(1.551,Math.min(2.732,pos[0]));
    level=ramp.base+(t>.5?1:0);
    pos[1]=1.6+3.2*(ramp.base+Math.max(0,Math.min(t,1)));
    if(t<=0||t>=1)ramp=null;
  }
  if(Math.abs(pos[0]-x)+Math.abs(pos[2]-z)>.001)preset=false;
}
function nearSuite(){
  const [x,,z]=pos;
  return rooms.find(([[u,y,v],[n,d,w]])=>Math.abs(y-level*3.2)<.2&&Math.abs(x-u)<w/2&&
    (z-v)*Math.sign(d)>0&&(z-v)*Math.sign(d)<Math.abs(d)+1.95);
}
function locationInfo(){
  let [x,,z]=pos;
  const suite=nearSuite(),name=suite?'Suite '+suite[1][0]:
    ramp?ramp.name+' stairs':level<0?(z<0&&x>10?'Fitness & parking':'Underground parking'):
    level>0?(z>6?'Cooper gallery':'Durant gallery'):
    z>29.2?'Cooper Avenue':z>10.8?(Math.abs(x)<6.12?'Hotel lobby':'Cooper shops'):
    z< -26.4?'Durant Street':z< -10.44?(z< -13?'Durant Sport':'Durant gallery'):
    x>3.4&&x<17&&z<-2.1?'Meeting room':x< -6&&z<0?'Hot tubs':'Pool courtyard';
  const tag=level<0?'Lower level':'Hotel grounds';
  const label=suite||level>0?(level+1)+'  /  '+((suite?suite[1][0]>=200:z>6)?'Cooper':'Durant'):tag;
  const caption=suite&&!preset?suiteName(suite[1][0]):label;
  if($('level').textContent!==caption)$('level').textContent=caption;
  const paging=!!suite&&!preset;
  if(paging!==suitePaging){
    suitePaging=paging;
    $('next').setAttribute('aria-label',paging?'Next suite':'Next view');
    $('prev').setAttribute('aria-label',paging?'Previous suite':'Previous view');
  }
  const title=preset?names[selected]:name;
  if($('place').textContent!==title)$('place').textContent=title;
  lift=cores.find(c=>Math.hypot(x+2,z-c.z)<2.62&&level<=c.top&&!ramp);
  $('context').hidden=!lift;
  if(lift&&$('context').textContent!==lift.name+' lift  ·  E')$('context').textContent=lift.name+' lift  ·  E';
}
function look(p,t){
  controls.reset();pos=Array.from(p);level=floorAt(pos[1]);ramp=null;cache='';
  const d=norm(sub(t,pos));yaw=Math.atan2(d[0],-d[2]);pitch=Math.asin(d[1]);zoom=1;
  locationInfo();
}
function closePanels(){document.querySelectorAll('dialog[open]').forEach(d=>d.close())}
function show(d){
  closePanels();controls.reset();if(document.pointerLockElement)document.exitPointerLock();
  // The hosted gallery is a separate document. Keep the chosen resolution
  // and motion setting when opening a different room through its photo.
  const gallery=$('gallery');
  if(d==='map'&&gallery){
    const motion=motionMode+'&';
    gallery.href='/suites/?'+motion+(low?'low':'high');
  }
  $(d).showModal();
}
function go(n){
  closePanels();bedNumber=deckNumber=0;selected=(n+shots.length)%shots.length;preset=true;
  look(...shots[selected]);zoom=selected===0?.912:selected===3?.92:1;
}
function visit(n,entry=false,bed=0,deck=0){
  const room=rooms.find(r=>r[1][0]===n);
  if(!room)return false;
  const [[x,y,z],[,d]]=room,sign=Math.sign(d);
  closePanels();preset=false;
  $('room').value=String(n);describeSuite();
  const choices=bedrooms.get(n);
  bedNumber=bed>0&&choices?.length?Math.min(choices.length,Math.trunc(bed)):0;
  deckNumber=deck>0&&!bedNumber?Math.min(room[1][2]>9?2:1,Math.trunc(deck)):0;
  if(deckNumber){
    const w=room[1][2],u=x+(w>9?w*(deckNumber===1?-.25:.25):0);
    const angle=Math.max(-.53,Math.min(.53,-u*.014));
    look([u,y+1.607,z+d+sign*.948],[u+angle*10,y+.758,z+d+sign*10.948]);
  }else if(bedNumber)look(...choices[bedNumber-1]);
  else if(!entry)look(...arrivals[rooms.indexOf(room)]);
  else look([x,y+1.6,z+sign*1.136],[x+(n>200&&room[1][2]>9?-3.674:0),y+1.263,z+d]);
  return true;
}
function floorChange(c,f){
  closePanels();preset=false;look([-2,1.6+3.2*f,c.z-c.a*1.31],[1.95,1.6+3.2*f,c.z-c.a*1.52]);
  if(!reduced)canvas.animate([{opacity:.08},{opacity:1}],{duration:462});
}
function callLift(){
  if(!lift)return;
  const c=lift;$('liftName').textContent=c.name+' lift';$('levels').replaceChildren();
  for(let f=c.top;f>=-1;f--){
    const btn=document.createElement('button');
    btn.textContent=(f<0?'B':f+1)+'  ·  '+(f<0?(c.top===2?'Fitness & garage':'Garage'):f===0?(c.top===3?'Lobby':'Courtyard'):(c.top===3?'Suites '+(f+1)+'01–'+(f+1)+'24':f===1?'Suites 112–124':'Suites 126–136'));
    btn.onclick=()=>floorChange(c,f);if(f===level)btn.style.color='#efc283';
    $('levels').append(btn);
  }
  show('lift');
}
const controls=createFlintWalkControls({surface:canvas,pad:$('pad'),
  onLook(dx,dy){
    const rate=coarsePointer?Math.min(.0068,2.72/Math.min(innerWidth,innerHeight)):.0041;
    turn-=dx*rate*zoom;tilt+=dy*rate*zoom;
  },
  onTap(){if(lift)callLift();else $('hud').classList.remove('off')},
  onStick(x,y){sx=x;sy=y;$('stick').style.transform='translate('+x*29+'px,'+(-y*29)+'px)'},
  onReset(){keys.clear();turn=tilt=sx=sy=state[5]=state[6]=0}
});
canvas.addEventListener('wheel',e=>{zoom=Math.min(1.36,Math.max(.494,zoom*Math.exp(e.deltaY*.000843)))},{capture:true,passive:true});
canvas.ondblclick=()=>zoom=1;
setDetail(low);
$('motionQuality').value=motionMode;
$('motionQuality').onchange=()=>{
  motionMode=$('motionQuality').value;
  motionBudget(motionMode==='fast');
  lastPose=floorView=null;moveHold=0;
};
$('aperture').onchange=()=>{aperture=Number($('aperture').value)};
$('quality').onchange=()=>setDetail($('quality').value==='low');
if(coarsePointer)$('helpText').textContent='Walk with the left thumb stick. Drag with your right thumb to look around. Tap Explore for the map or a room. Near a lift, tap its name to change floors. Rotate your phone for a wider view.';
$('explore').onclick=()=>show('map');$('helpBtn').onclick=()=>show('help');
function advance(delta){
  const suite=!preset&&nearSuite();
  if(!suite)return go(selected+delta);
  const k=suiteOrder.indexOf(suite[1][0]);
  visit(suiteOrder[(k+delta+suiteOrder.length)%suiteOrder.length],false,bedNumber,deckNumber);
}
$('next').onclick=()=>advance(1);$('prev').onclick=()=>advance(-1);$('context').onclick=callLift;
for(const el of document.querySelectorAll('[data-close]'))el.onclick=closePanels;
for(const el of document.querySelectorAll('dialog'))el.addEventListener('click',e=>{if(e.target===el&&e.offsetX<0)el.close()});
for(const [k,n] of names.entries()){
  const btn=document.createElement('button');
  btn.innerHTML='<span>'+String(k+1).padStart(2,'0')+'</span>'+n;btn.onclick=()=>go(k);$('destinations').appendChild(btn);
}
for(const [[x,y,z],[n,d,w]] of [...rooms].sort((a,b)=>a[1][0]-b[1][0])){
  const label=n>=200?(w>9?'Double suite':'Fireplace studio'):n===110?'Four bedrooms':n===126?'Three bedrooms':n===130?'Two beds + den':Math.abs(d)<9||n===123?'One bedroom':'Two bedrooms';
  const choice=new Option(n+'  ·  '+suiteName(n),n);
  choice.dataset.kind=label;$('room').add(choice);
}
function describeSuite(){
 const n=+$('room').value,room=rooms.find(([,r])=>r[0]===n);
 const slots=bedrooms.get(n)||[];
 $('bedrooms').replaceChildren();
 slots.forEach((_,j)=>{
   const button=document.createElement('button');
   button.textContent=slots.length>1?'Bedroom '+(j+1):'Bedroom view';
   button.onclick=()=>visit(n,false,j+1);$('bedrooms').appendChild(button);
 });
 $('decks').replaceChildren();
 const count=room[1][2]>9?2:1;
 for(let j=1;j<=count;j++){
   const btn=document.createElement('button');
   btn.textContent=count>1?'Balcony '+j:'Balcony view';
   btn.onclick=()=>visit(n,false,0,j);$('decks').appendChild(btn);
 }
 $('suiteInfo').textContent=$('room').selectedOptions[0].dataset.kind+'  ·  '+(n>=200?'Cooper':'Durant')+'  /  Floor '+(1+Math.round(room[0][1]/3.2));
}
$('room').onchange=describeSuite;
$('room').value='215';describeSuite();$('visit').onclick=()=>visit(+$('room').value);
$('light').onclick=$('sun').onclick=()=>{$('light').textContent=(day=1-day)?'Bright':'Dusk'};
function weatherLabels(){
  $('weatherToggle').textContent=summer?'Summer':'Winter';
  $('snowfall').hidden=summer;$('snowfall').textContent=snow?'Snow on':'Snow off';
}
if(reduced)snow=0;
weatherLabels();
$('weatherToggle').onclick=()=>{
  summer=!summer;snow=summer||reduced?0:1;
  gl.deleteTexture(shadowMap);shadowMap=bake();weatherLabels();
};
$('snowfall').onclick=()=>{snow=1-snow;weatherLabels()};
$('full').onclick=async()=>{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();closePanels()};
if(!document.fullscreenEnabled)$('full').hidden=true;
$('photo').onclick=()=>{
  snapshot(clock);const a=document.createElement('a');a.href=canvas.toDataURL('image/jpeg',.97);a.download='Aspen-'+$('place').textContent+'.jpg';a.click();
};
function makeSound(){
  const ac=new AudioContext(),out=ac.createGain();out.gain.value=.36;out.connect(ac.destination);
  function source(hz,q,kind){
    const buffer=ac.createBuffer(1,ac.sampleRate*6,ac.sampleRate),a=buffer.getChannelData(0);
    let n=0;for(let j=0;j<a.length;j++){n=n*.958+.042*(Math.random()*2-1);a[j]=kind===1?(Math.random()<.00089?Math.random()*2-1:0):kind===2?Math.random()*2-1:n}
    const s=ac.createBufferSource(),b=ac.createBiquadFilter(),g=ac.createGain();
    s.buffer=buffer;s.loop=true;b.type='bandpass';b.frequency.value=hz;b.Q.value=q;g.gain.value=0;
    s.connect(b).connect(g).connect(out);s.start();return g.gain;
  }
  const air=source(369,.83,0),fire=source(1712,.51,1),water=source(2738,.649,2);
  const hearths=[];
  for(const {src} of batches)for(let j=0;j<src.length;j+=15)if(src[j+12]===7)hearths.push(src.slice(j,j+3));
  return {ac,tick(){
    const t=ac.currentTime,[x,y,z]=pos,outside=(z<10.8&&z> -10.5||z>29.2||z< -26.4)&&y>0;
    air.setTargetAtTime((.4+.17*Math.sin(t*.63))*(outside?1:.13),t,.3);
    const d=hearths.reduce((n,p)=>Math.min(n,Math.hypot(x-p[0],y-p[1],z-p[2])),10);
    fire.setTargetAtTime(Math.max(0,1-d/4.3)*1.9,t,.22);
    water.setTargetAtTime(Math.max(0,1-Math.hypot(x+17,z-4.1,y-1.6)/11)*.268,t,.27);
  }};
}
$('ambient').onclick=async()=>{
  if(!audio)audio=makeSound();else if(audio.ac.state==='running'){await audio.ac.suspend();$('ambient').textContent='Sound off';return}
  await audio.ac.resume();$('ambient').textContent='Sound on';
};
addEventListener('keydown',e=>{
  if(e.ctrlKey||e.metaKey||e.altKey)return;
  const k=e.key.toLowerCase();
  if(k==='escape')$('hud').classList.remove('off');
  if(document.querySelector('dialog[open]'))return;
  keys.add(k);
  if(k.startsWith('arrow'))e.preventDefault();
  if(e.repeat)return;
  if(k==='m')show('map');if(k==='h')$('hud').classList.toggle('off');
  if(k==='e')callLift();if(k===']'||k==='[')advance(k===']'?1:-1);
  if(/^[1-9]$/.test(k))go(+k-1);
});
addEventListener('keyup',e=>keys.delete(e.key.toLowerCase()));
let frameCount=0,frameTime=0;
function tick(t){
  gpu?.cancelRetry();
  requestAnimationFrame(tick);
  if(!clock60.due(t)&&!opts.has('nativeRate'))return;
  if(gpu&&!gpu.beginFrame()){
    gpu.onFrameAvailable(t+4,()=>{
      if(!document.hidden&&gpu.beginFrame())renderTick(t);
    });
    return;
  }
  renderTick(t);
}
function renderTick(t){
  const elapsed=t-(last||t);
  paceMotion(elapsed);
  const dt=Math.min(.08,elapsed/1000);last=t;clock+=dt;
  const key=k=>Number(keys.has(k));
  turn+=(key('arrowright')-key('arrowleft'))*dt*1.73;tilt+=(key('arrowup')-key('arrowdown'))*dt*1.237;
  navigate(dt,key('w')-key('s')+sy,key('d')-key('a')+sx,key('shift')?5:2.47);
  locationInfo();if(audio&&audio.ac.state==='running')audio.tick();
  render(reduced?5:clock);
  frameCount++;frameTime=t;
}
if(opts.has('day'))$('light').click();
go(Math.max(0,Math.min(shots.length-1,Math.trunc(+opts.get('view')||0))));
if(opts.has('room'))visit(+opts.get('room'),opts.has('entry'),Number(opts.get('bed'))||0,Number(opts.get('deck'))||0);
await detailReady();
render(5);
if(gpu)await gpu.warmVariants();
$('load').hidden=true;
if(opts.has('capture'))$('hud').classList.add('off');else requestAnimationFrame(tick);
window.hotel={backend:canvas.dataset.renderBackend,gpuStats:gpu?.stats,delivery:{get frames(){return frameCount},get time(){return frameTime},get lampBytes(){return lampDraws.reduce((n,b)=>n+b.stream.uploaded,0)},clock:clock60,uploads:packed.stats,visibilityAhead:ahead?.stats,resolve:temporal,reflections:reflectionStats},roomStream,detailReady,get gaussians(){return residuals.lastCount},batches,bedrooms,get rendering(){return {moving:inMotion,mode:motionMode,lean,width:inMotion?travel.w:W,height:inMotion?travel.h:H,reused:reusedPlane}},get terrain(){return {triangles:((low||inMotion)?highCountryMesh.shortCount:highCountryMesh.ni)/3,conifers:highCountryMesh.firCount}},get deckNumber(){return deckNumber},get bedNumber(){return bedNumber},suiteKeys,suiteName,arrivals,go,look,render,snapshot,shots,rooms,gl,bounds,clear,visit,cores,navigate,floorChange,get summer(){return summer},get compact(){return low},get pos(){return pos},get level(){return level},get triangles(){return triangles+((low||inMotion)?highCountryMesh.shortCount:highCountryMesh.ni)/3+highCountryMesh.firCount*((low||inMotion)?4:8)},get materialSize(){return materialSize},get visibility(){return {streamed,rejected}},set zoom(v){zoom=v},get yaw(){return yaw},get ramp(){return ramp}};
