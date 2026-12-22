// Picking uses the projection of the active camera, including lens zoom.
function hitBox(origin,ray,center,half){
  let lo=0,hi=16;
  for(let k=0;k<3;k++){
    const d=center[k]-origin[k];
    if(Math.abs(ray[k])<.00001){if(Math.abs(d)>half[k])return Infinity;continue}
    const a=(d-half[k])/ray[k],b=(d+half[k])/ray[k];
    lo=Math.max(lo,Math.min(a,b));hi=Math.min(hi,Math.max(a,b));
    if(lo>hi)return Infinity;
  }
  return lo;
}
function pickDevice(x,y){
  const [hw,hh]=fieldOfView(),u=(2*x/innerWidth-1)*hw,v=(1-2*y/innerHeight)*hh;
  const s=Math.sin(yaw),c=Math.cos(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  const ray=[s*(cp-sp*v)+c*u,sp+cp*v,-c*(cp-sp*v)+s*u];
  // The moving panes and the gap between them both work as targets.
  const bay=windowBay,extent=[bay.half[0]+bay.travel,bay.half[1],bay.half[2]];
  let best=hitBox(pos,ray,bay.center,extent),found=Number.isFinite(best)?{tag:35}:null;
  for(const item of devices){
    const {tag,p,half}=item;
    if((tag!==34&&pos[0]>bounds[0][0])||(tag===34&&pos[0]<p[0]))continue;
    const t=hitBox(pos,ray,p,half);
    if(t>=best)continue;
    if(tag===34&&Math.hypot(pos[1]+ray[1]*t-p[1],pos[2]+ray[2]*t-p[2])>.65)continue;
    best=t;found=item;
  }
  if(!found)return null;
  for(const [p,size] of bounds){
    // The listening wall is a walk exclusion volume enclosing the devices themselves.
    if(p===bounds[1][0]&&found.tag!==34&&found.tag!==35)continue;
    if(hitBox(pos,ray,p,size.map(x=>x*.5))<best-.016)return null;
  }
  return found;
}
let sound=null,enabled=false,ticking=!opts.has('rain-only'),silentByChoice=false,notice='',noticeUntil=0;
const mutedIcon=$('sound'),dock=$('soundDock');
if(opts.has('rain-only'))$('windLevel').value='0';
function updateMix(){
  sound?.mix();
  $('lightning').checked=storm&&stormEffect.active;
  mutedIcon.setAttribute('aria-pressed',String(enabled));
  mutedIcon.title=(enabled?'Mute room':'Enable room sound')+' · M';
  $('tickSwitch').textContent=ticking?'Mute clock':'Hear clock';
  const deck=sound?.deck,on=!!deck?.active,id=deck?.track||0;
  const showRecord=on||deck?.position()>0&&ticking;
  const action=on?'Pause record':'Play record';
  $('spin').setAttribute('aria-pressed',String(on));$('spin').setAttribute('aria-label',action);$('spin').title=action+' · E';
  $('sourceLabel').textContent=on?'Now playing':showRecord?'Paused':'Room sound';
  const rainOn=storm&&Number($('rainLevel').value)>0;
  const windOn=windowBay.target&&Number($('windLevel').value)>0;
  const weather=windOn?(rainOn?'Rain and wind':'Wind outside'):rainOn?(windowBay.target?'Rain outside':'Rain on glass'):'';
  $('trackTitle').textContent=showRecord?records[id].title:weather||(ticking?'Wall clock':'Stereo ready');
  $('pressing').style.setProperty('--wax',['#d87a4b','#d1af71','#528f96','#d4a352','#909792','#cbb992'][id]);
  dock.hidden=!enabled;
  if(!enabled)openMixer(false);
}
function openMixer(show){
  $('mixer').hidden=!show;
  $('mixOpen').setAttribute('aria-expanded',String(show));
}
function say(text){
  notice=text;noticeUntil=performance.now()+2800;$('soundHint').textContent=text;
}
function enable(){
  if(!sound){
    try{sound=makeRoomAudio()}catch(e){say('Audio is unavailable in this browser');console.warn(e);return false}
  }
  enabled=true;silentByChoice=false;
  if(!stormEffect.armed){
    stormEffect.armed=true;
    stormEffect.next=Math.max(stormEffect.last+12,performance.now()*.001+3.3+Math.random()*1.1);
  }
  if(sound.ctx.state!=='running')sound.ctx.resume().catch(()=>say('Tap the sound button to resume audio'));
  updateMix();return true;
}
function ambient(){if(!enabled&&!silentByChoice)enable()}
function masterSwitch(){
  if(!enabled){if(enable())say('Select the title to mix sounds');return}
  silentByChoice=true;enabled=false;sound.thunder.cancel();updateMix();
  say('Room muted');
}
function selectSide(id){
  if(!enable())return;
  sound.deck.play((id+records.length)%records.length,true);
  updateMix();say(records[sound.deck.track].title);
}
function nextSide(dir=1){selectSide((sound?.deck.track||0)+dir)}
function togglePlay(){
  const wasPlaying=enabled&&sound?.deck.active;
  if(!enable())return;
  if(wasPlaying)sound.deck.pause();else sound.deck.play();
  updateMix();say(wasPlaying?'Record paused':records[sound.deck.track].title);
}
function toggleClock(){
  const wasOn=enabled&&ticking;
  if(!enable())return;
  ticking=!wasOn;
  if(ticking&&Number($('clockLevel').value)===0)$('clockLevel').value='55';
  updateMix();say(ticking?'Clock ticking':'Clock muted');
}
function perform(item){
  if(item.tag===35)toggleWindow();
  else if(item.tag===34)toggleClock();
  else if(item.tag===29)selectSide(item.id);
  else if(item.tag===32){if(!sound?.deck.active)togglePlay();else nextSide()}
  else togglePlay();
}
function tapRoom(x,y){
  if(!$('menu').hidden||!$('mixer').hidden||desktop&&!$('pcOptions').hidden){menu(false);openMixer(false);return}
  menu(false);
  const locked=document.pointerLockElement===canvas;
  const device=pickDevice(locked?innerWidth/2:x,locked?innerHeight/2:y);
  if(device)perform(device);else ambient();
}
function actionHint(item){
  if(item.tag===35)return windowAction();
  if(item.tag===34)return enabled&&ticking?'Mute clock':'Hear clock';
  if(item.tag===29)return 'Play · '+records[item.id].title;
  if(item.tag===32&&sound?.deck.active)return 'Receiver · Next record';
  return enabled&&sound?.deck.active?'Pause record':'Play record';
}
let pointer=null;
window.addEventListener('pointermove',e=>{
  if(e.pointerType==='mouse')pointer=e.buttons||e.target!==canvas?null:[e.clientX,e.clientY];
},true);
canvas.addEventListener('pointerleave',()=>{pointer=null});
let touchDown=null;
window.addEventListener('pointerdown',e=>{
  if(e.target===canvas)touchDown=[e.clientX,e.clientY];
},true);
window.addEventListener('pointerup',e=>{
  if(e.pointerType!=='mouse')pointer=null;
  if(e.target===pad||pad.contains(e.target)||(e.target===canvas&&touchDown&&Math.hypot(e.clientX-touchDown[0],e.clientY-touchDown[1])>=6))ambient();
  if(e.target===canvas)touchDown=null;
},true);
window.addEventListener('keydown',e=>{
  if(e.repeat||e.ctrlKey||e.altKey||e.metaKey)return;
  const k=e.key.toLowerCase();
  if(['w','a','s','d'].includes(k))ambient();
  if(k==='o')toggleWindow();
  if(k==='t')toggleClock();
  if(k==='n')nextSide();
  if(k==='e'){
    const focus=document.pointerLockElement===canvas?pickDevice(innerWidth/2,innerHeight/2):null;
    if(focus)perform(focus);else togglePlay();
  }
});
$('sound').onclick=masterSwitch;
$('spin').onclick=togglePlay;
$('previousSide').onclick=()=>nextSide(-1);$('nextSide').onclick=()=>nextSide(1);
$('mixOpen').onclick=()=>openMixer($('mixer').hidden);
$('mixDone').onclick=()=>openMixer(false);
$('tickSwitch').onclick=toggleClock;
$('onlyRain').onclick=()=>{
  sound.deck.pause();ticking=false;$('windLevel').value='0';setStorm(false);
  if(!storm)$('weather').click();
  if(!Number($('rainLevel').value))$('rainLevel').value='78';
  updateMix();openMixer(false);say('Rain only');
};
for(const id of ['rainLevel','windLevel','musicLevel','clockLevel']){
  $(id).oninput=()=>{
    if(id==='clockLevel')ticking=Number($(id).value)>0;
    if(id==='rainLevel'&&!storm&&Number($(id).value)>0)$('weather').click();
    updateMix();
  };
}
document.addEventListener('visibilitychange',()=>{
  last=0;
  if(!sound)return;
  if(document.hidden)sound.ctx.suspend().catch(()=>{});
  else if(enabled)sound.ctx.resume().catch(()=>say('Tap to resume sound'));
  updateMix();
});
function handPose(date){
  const sec=date.getSeconds(),minutes=date.getMinutes()+sec/60;
  return [-tau*((date.getHours()%12)+minutes/60)/12,-tau*minutes/60,-tau*sec/60];
}
function updateInstruments(){
  const still=opts.has('capture');
  const hands=handPose(still?new Date(2000,0,1,10,10,36):new Date());
  const deck=sound?.deck,spinning=!!deck?.active&&enabled,phase=deck?.angle()||0;
  v3('handAngles',hands);f('platter',phase);f('vu',sound?.readVU()||0);
  f('album',deck?.track||0);f('playing',spinning?1:0);
  if(still)return;
  if(spinning&&!reduced)$('pressing').style.transform='rotate('+phase+'rad)';
  if(frames%4!==0)return;
  if(enabled)sound.space();
  const locked=document.pointerLockElement===canvas;
  const item=locked?pickDevice(innerWidth/2,innerHeight/2):pointer?pickDevice(...pointer):null;
  canvas.classList.toggle('device',!!item);
  let msg='';
  if(performance.now()<noticeUntil)msg=notice;
  else if(item&&(item.tag!==35||windowSwitch.hidden))msg=(locked?'E · ':'')+actionHint(item);
  else if(!spinning&&room===1&&!enabled)msg='Choose a sleeve or tap the turntable';
  else if(!enabled&&room===7)msg='Tap the turntable to play';
  else if(!enabled&&(room===8||room===5))msg='Tap the clock to hear it tick';
  if($('soundHint').textContent!==msg)$('soundHint').textContent=msg;
}
