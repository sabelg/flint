// A strike is fixed in world space. The same bearing drives the visible fork,
// the light passing through the window, and the rumble arriving at the glass.
const speedOfSound=343; // m/s in room-temperature air
const weatherMotion=matchMedia('(prefers-reduced-motion:reduce)');
const stormEffect={
  active:!opts.has('rain-only')&&!weatherMotion.matches,
  next:performance.now()*.001+8,
  last:-Infinity,requested:false,event:null,count:0,armed:false
};
const boltMask=texture(1024,1024,gl.RGBA8,11);
const forkCanvas=document.createElement('canvas');forkCanvas.width=forkCanvas.height=1024;
const forkPen=forkCanvas.getContext('2d',{alpha:false});
function forkTexture(seed){
  const rng=randomStream(seed),pen=forkPen;
  pen.fillStyle='#000';pen.fillRect(0,0,1024,1024);
  pen.lineCap=pen.lineJoin='round';
  function channel(x,y,u,v,width,alpha,depth){
    const path=[[x,y]];
    function split(a,b,c,d,spread){
      if(spread<1.3){path.push([c,d]);return}
      const f=.5+.14*rng(),px=a+(c-a)*f+spread*rng(),py=b+(d-b)*f+spread*.38*rng();
      split(a,b,px,py,spread*.53);split(px,py,c,d,spread*.53);
    }
    split(x,y,u,v,Math.hypot(u-x,v-y)*(depth?.128:.081));
    pen.strokeStyle='rgba(255,255,255,'+alpha+')';pen.lineWidth=width;
    pen.beginPath();pen.moveTo(x,y);for(const [a,b] of path)pen.lineTo(a,b);pen.stroke();
    if(depth===2)return;
    for(let k=1;k<path.length-1;k++){
      if(rng()<(depth?.82:.68))continue;
      const [a,b]=path[k],side=rng()<0?-1:1;
      const reach=(depth?42:139)*(.93+.63*rng());
      channel(a,b,a+reach*side,b+reach*(.83+.71*rng()),width*.53,alpha*.59,depth+1);
    }
  }
  let a=500+55*rng(),b=-4;
  for(let j=1;j<=7;j++){
    const u=512+rng()*(j===7?9:78),v=j*142;
    channel(a,b,u,v,4.9-j*.25,1,0);a=u;b=v;
  }
  gl.activeTexture(gl.TEXTURE0+7);gl.bindTexture(tex2,boltMask);
  gl.texSubImage2D(tex2,0,0,0,gl.RGBA,gl.UNSIGNED_BYTE,forkCanvas);
  gl.generateMipmap(tex2);
}
// Pick directions through the glazing, avoiding the uprights and the neon sign.
// Once the discharge starts, turning or walking never moves the bolt with you.
function strikeBearing(){
  const z=Math.max(.25,pos[2]+3.65),[hw]=fieldOfView();
  const candidates=[];
  // Use the lower rooftops along the cross street when they are in view.
  const clearance=-.27+.037*(Math.random()-.5);
  const crossing=pos[0]+z*Math.tan(clearance);
  if(crossing> -3.68&&crossing<1.04&&Math.cos(clearance-yaw)>Math.cos(.74*Math.atan(hw))&&
     (!stormEffect.count||Math.random()<.55))return clearance;
  for(let k=0;k<6;k++){
    const x=-4+.88333*(k+.5),a=Math.atan2(x-pos[0],z);
    const towardSign=pos[0]+(z+6.8)*Math.tan(a);
    const delta=Math.abs(Math.atan2(Math.sin(a-yaw),Math.cos(a-yaw)));
    if(delta<Math.atan(hw)*.82&&Math.abs(towardSign-.23)>.69&&Math.abs(a)<1.24)candidates.push(a);
  }
  if(!candidates.length)return -.48+Math.random()*.7;
  return candidates[Math.floor(Math.random()*candidates.length)]+(Math.random()-.5)*.033;
}
function thunderDelay(metres){return metres/speedOfSound}
function startDischarge(metres,bearing,seed){
  const distance=metres??(490+Math.random()**1.45*1770);
  const direction=bearing??strikeBearing();
  const source=[pos[0]+Math.sin(direction)*distance,pos[1],pos[2]-Math.cos(direction)*distance];
  forkTexture(seed??Math.floor(Math.random()*4294967295));
  const state=stormEffect,at=performance.now()*.001;
  const e={at,distance,source,direction,delay:thunderDelay(distance),gain:Math.sqrt(850/distance),soundAt:null};
  if(enabled&&sound&&sound.ctx.state==='running'){
    e.audioStart=sound.ctx.currentTime;
    e.soundAt=e.audioStart+e.delay;
    sound.thunder.schedule(e);
  }
  if(state.requested)say((distance/1000).toFixed(1)+' km away · Thunder in '+e.delay.toFixed(1)+' s');
  state.event=e;state.count++;state.last=at;state.requested=false;
  state.next=at+17+Math.random()*18;
}
function flashEnergy(age){
  if(age<0||age>1.55)return 0;
  // One return stroke and a softer, longer glow inside the cloud deck.
  const t=Math.max(0,age-.064);
  return .71*Math.exp(-10*t)+.29*Math.exp(-3.52*t)+.14*Math.exp(-(((age-.23)/.105)**2));
}
function resetWeather(){
  stormEffect.event=null;stormEffect.requested=false;
  stormEffect.next=performance.now()*.001+4+Math.random()*3;
  sound?.thunder.cancel();
}
function setStorm(on){
  stormEffect.active=on;
  if(!on)resetWeather();
  else if(!storm)$('weather').click();
  else stormEffect.next=performance.now()*.001+2.4;
  updateMix();
}
function requestStrike(){
  if(opts.has('capture')||!enable())return;
  if(!stormEffect.active||!storm)setStorm(true);
  const wait=Math.max(0,stormEffect.last+7-performance.now()*.001);
  if(wait>0){say('Next strike available in '+Math.ceil(wait)+' s');return}
  stormEffect.requested=true;openMixer(false);
}
function weatherFrame(){
  const s=stormEffect,now=performance.now()*.001;
  const live=s.active&&storm&&!opts.has('capture')&&!document.hidden;
  if(live&&now-s.last>=7&&(s.requested||now>=s.next)&&(!enabled||sound.ctx.state==='running')){
    startDischarge();
  }
  const e=s.event,age=e?Math.max(0,performance.now()*.001-e.at):10;
  const strength=live&&e?flashEnergy(age)*e.gain:0;
  bind('boltMap',7,boltMask);
  f('flash',strength);
  if(strength>0)v3('strike',e.source);
}
$('lightning').checked=stormEffect.active;
$('lightning').onchange=()=>setStorm($('lightning').checked);
$('strikeNow').onclick=requestStrike;
$('thunderLevel').oninput=()=>sound?.mix();
weatherMotion.addEventListener('change',e=>{if(e.matches)setStorm(false)});
document.addEventListener('visibilitychange',resetWeather);
window.addEventListener('keydown',e=>{
  if(!e.repeat&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&e.key.toLowerCase()==='b')requestStrike();
});
