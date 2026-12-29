// The meeting rails move in opposite directions on one track. Keep phase
// continuous when the listener changes direction during a slide.
const windowSwitch=$('windowSwitch');
let slidePhase=0,slideAt=0;
function windowAction(){return windowBay.target?'Close window':'Open window'}
function toggleWindow(){
  ambient();
  if(windowBay.amount===windowBay.target)slideAt=performance.now();
  windowBay.target=1-windowBay.target;
  $('windowState').textContent=windowBay.target?'Window open':'Window closed';
  $('windowAction').textContent=$('mixWindow').textContent=windowAction();
  windowSwitch.title=windowAction()+' · O';
  windowSwitch.classList.toggle('open',!!windowBay.target);
  updateMix();
}
windowSwitch.onclick=$('mixWindow').onclick=toggleWindow;
// Use the same slowly varying pressure and crosswind for sound and geometry.
// Neither the viewer's position nor changing rooms resets the weather.
function windAt(t){
  const gust=.59+.215*Math.sin(1.47*t+.36*Math.sin(.63*t))+.132*Math.sin(2.72*t+.3)+.063*Math.sin(4.03*t-.7);
  const cross=.68*Math.sin(1.84*t+.67)+.32*Math.sin(3.13*t);
  return [gust,cross];
}
function windowFrame(t){
  const b=windowBay,moving=b.amount!==b.target;
  if(moving){
    const now=performance.now(),step=(now-slideAt)/1180;
    slideAt=now;
    slidePhase=reduced?b.target:Math.max(0,Math.min(1,slidePhase+(b.target?step:-step)));
    b.amount=slidePhase*slidePhase*(3-2*slidePhase);
    b.travel=b.amount*(b.half[0]-.04);
  }
  const airTime=reduced?performance.now()*.001:t;
  if(b.amount)[b.gust,b.cross]=windAt(airTime);
  else b.gust=b.cross=0;
  if(moving&&enabled&&frames%4!==0)sound.space();
  gl.uniform4f(loc('breeze'),t,reduced||opts.has('capture')?0:b.amount,b.gust,b.cross);
  gl.uniform4f(loc('sash'),...b.center,b.travel);
  gl.uniform3f(loc('pane'),b.half[0],b.half[1],b.back);
  if(frames%4===0){
    const dx=b.center[0]-pos[0],dz=b.center[2]-pos[2],d=Math.hypot(dx,dz);
    const facing=(dx*Math.sin(yaw)-dz*Math.cos(yaw))>.48*d;
    const show=facing&&(room===6||d<2.5)&&document.pointerLockElement!==canvas;
    if(windowSwitch.hidden===show)windowSwitch.hidden=!show;
  }
}
