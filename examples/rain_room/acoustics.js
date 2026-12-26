// Rain heard behind a pane. The room wash and two patches of window have
// different loop lengths, so the close drops move independently of the wash.
function roomWeather(ctx){
  const rate=24000,rand=randomStream(803111);
  const bed=ctx.createBuffer(2,rate*19,rate);
  for(let ch=0;ch<2;ch++){
    const dest=bed.getChannelData(ch),a=new Float32Array(dest.length+960);
    let mist=0,low=0,body=0,high=0;
    for(let i=0;i<a.length;i++){
      const n=rand(),t=i/a.length;
      mist+=.39*(n-mist);body+=.138*(mist-body);low+=.023*(body-low);high+=.009*(low-high);
      const gust=.81+.079*Math.sin(t*tau*3+.3*ch)+.084*Math.sin(t*tau*5)+.062*Math.sin(t*tau*11);
      a[i]=((body-low)*.85+(low-high)*1.45+(mist-body)*.154)*gust;
    }
    // Crossfade the seam without stopping the underlying noise.
    dest.set(a.subarray(0,dest.length));
    for(let i=0;i<960;i++)dest[i]=a[i]*(i/960)+a[dest.length+i]*(1-i/960);
  }
  function pane(n){
    const b=ctx.createBuffer(1,n,rate),a=b.getChannelData(0);
    for(let i=0;i<Math.round(48*n/rate);i++){
      const at=Math.floor((rand()+1)*.5*n),u=(1+rand())*.5;
      const struck=u>.945,hz=struck?440+rand()*163:1480+rand()*862;
      const level=(.024+.28*u**6)*(.76+.22*Math.sin(at*19/rate));
      const life=struck?.116:.046;
      let wet=0;
      for(let j=0;j<life*rate;j++){
        const t=j/rate,k=(at+j)%n;wet+=.54*(rand()-wet);
        const phase=tau*hz*t*(1+.06*Math.exp(-t*130));
        const impact=wet*Math.exp(-t*184)*1.38;
        const glass=(Math.sin(phase)+.32*Math.sin(1.64*phase))*Math.exp(-t*(struck?54:149));
        a[k]+=level*(impact+glass*.46)*(1-Math.exp(-t*3300));
      }
    }
    return b;
  }
  // Close, fine rain striking the ledge and pavement. This mono layer
  // enters at the moving opening, independently of the diffuse room wash.
  const street=ctx.createBuffer(1,rate*11,rate),air=street.getChannelData(0);
  let fine=0,body=0;
  for(let i=0;i<air.length;i++){
    const t=tau*i/air.length;
    fine+=.62*(rand()-fine);body+=.15*(fine-body);
    air[i]=(.19*fine+.13*body)*(.89+.085*Math.cos(t*3)+.053*Math.sin(t*8));
  }
  return {bed,street,panes:[pane(rate*13+5123),pane(rate*17+1769)]};
}
function makeRoomAudio(){
  const ctx=new AudioContext(),now=()=>ctx.currentTime;
  function gain(v,to){const n=ctx.createGain();n.gain.value=v;if(to)n.connect(to);return n}
  function set(param,value,decay=.063){
    if(Math.abs(param.value-value)>.00004||value===0)param.setTargetAtTime(value,now(),decay);
  }
  const limiter=ctx.createDynamicsCompressor();limiter.threshold.value=-9;limiter.knee.value=8;
  limiter.ratio.value=6;limiter.attack.value=.005;limiter.release.value=.16;limiter.connect(ctx.destination);
  const master=gain(0,limiter),rainBus=gain(0,master),tickBus=gain(0,master),stereo=gain(0,master);
  const wet=gain(.158,master);
  // Two short unequal return paths soften the hard left/right pan at the speakers.
  for(const [seconds,side] of [[.031,-.51],[.057,.54]]){
    const delay=ctx.createDelay(.2),feedback=gain(.235),pan=ctx.createStereoPanner(),filter=ctx.createBiquadFilter();
    delay.delayTime.value=seconds;filter.frequency.value=2750;pan.pan.value=side;
    wet.connect(delay);delay.connect(filter);filter.connect(pan);pan.connect(master);filter.connect(feedback);feedback.connect(delay);
  }
  function emitter(to){
    const input=gain(1),pan=ctx.createStereoPanner(),filter=ctx.createBiquadFilter(),level=gain(0,to);
    filter.Q.value=-1;input.connect(filter);filter.connect(pan);pan.connect(level);
    return {input,level,filter,pan};
  }
  const clock=emitter(tickBus),speakers=speakerPositions.map(()=>emitter(stereo));
  const outside=emitter(rainBus),panes=[emitter(rainBus),emitter(rainBus)],wash=ctx.createBiquadFilter();
  const washGain=gain(0,rainBus);wash.Q.value=-2;wash.connect(washGain);
  tickBus.connect(wet);stereo.connect(wet);
  const wind=windowWind(ctx,emitter,gain,set,master);
  const thunder=thunderVoice(ctx,emitter,gain,master,wet);
  const meter=ctx.createAnalyser();meter.fftSize=512;
  const samples=new Float32Array(meter.fftSize),split=ctx.createChannelSplitter(2);
  meter.connect(split);speakers.forEach((s,k)=>split.connect(s.input,k));
  // Stereo voices are panned before being sent to the two physical cabinets.
  const input=gain(1,meter);input.channelCount=2;input.channelCountMode='explicit';
  const deck=makeDeck(ctx,input);
  const noise=roomWeather(ctx);
  function loop(buf,to){
    const source=ctx.createBufferSource();source.buffer=buf;source.loop=true;source.connect(to);source.start();
  }
  loop(noise.bed,wash);loop(noise.street,outside.input);noise.panes.forEach((b,j)=>loop(b,panes[j].input));
  const rng=randomStream(933),ticks=[0,1].map(k=>sample(ctx,.097,t=>{
    const f=k?1520:1190;
    return (.3*rng()+.42*Math.sin(tau*f*t)+.22*Math.sin(tau*f*1.624*t))*Math.exp(-t*138)+
      .27*Math.sin(tau*(k?530:462)*t)*Math.exp(-t*73)+
      (t>.015?.14*rng()*Math.exp(-(t-.015)*218):0);
  }));
  let lastBeat=-1,vu=0;
  function pump(){
    if(ctx.state!=='running'||document.hidden)return;
    deck.pump();
    const wall=Date.now(),nextSecond=Math.floor(wall/1000)+1;
    if(nextSecond===lastBeat||nextSecond*1000-wall>425)return;
    const tick=ctx.createBufferSource();tick.buffer=ticks[nextSecond%2];tick.connect(clock.input);
    tick.start(now()+(nextSecond*1000-wall)*.001);lastBeat=nextSecond;
  }
  const timer=setInterval(pump,85);
  ctx.onstatechange=()=>{if(ctx.state==='closed')clearInterval(timer);else pump()};
  function locate(source,point,volume,brightness){
    const dx=point[0]-pos[0],dy=point[1]-pos[1],dz=point[2]-pos[2];
    const d=Math.max(.3,Math.hypot(dx,dy,dz));
    const lateral=(dx*Math.cos(yaw)+dz*Math.sin(yaw))/d;
    const front=(dx*Math.sin(yaw)-dz*Math.cos(yaw))/d;
    set(source.pan.pan,.82*lateral);set(source.level.gain,volume(d));
    set(source.filter.frequency,brightness*(.83+.17*front));
  }
  function space(){
    // Intersect the sound path with the bedroom divider. Crossfade over its
    // edge so walking round the opening does not abruptly change the timbre.
    const [wall,dims]=bounds[0];
    const occlusion=src=>{
      if(pos[0]<=wall[0])return 0;
      const f=(pos[0]-wall[0])/(pos[0]-src[0]),z=pos[2]+f*(src[2]-pos[2]);
      return Math.max(0,Math.min(1,.5+(wall[2]+dims[2]*.5-z)/.82));
    };
    const gap=Math.hypot(Math.max(0,Math.abs(pos[0]+1.35)-2.88),pos[2]+3.65);
    const near=1/(1+gap*.45);
    const covered=(occlusion([-2.92,1.71,-3.59])+occlusion([.49,1.71,-3.59]))*.5;
    // The first part of the slide admits the most direct sound. Keep the
    // individual weather faders and the indoor sources independent of it.
    const open=windowBay.amount*(2-windowBay.amount);
    const shadeAtGap=occlusion(windowBay.center);
    wind.space(locate,shadeAtGap);
    thunder.space(locate,covered,open);
    set(wash.frequency,(780+near*475+open*5340)*(1-.56*covered));
    set(washGain.gain,(.153+near*.216)*(1-.47*covered)*(1+.99*open));
    locate(outside,windowBay.center,d=>open*.81*(1-.81*shadeAtGap)/(1+.29*d),9100-7330*shadeAtGap);
    for(let k=0;k<2;k++){
      const pane=[-2.92+k*3.41,1.71,-3.59],shade=occlusion(pane);
      locate(panes[k],pane,d=>(.74+.49*open)*(1-.81*shade)/(1+.42*d),(1150+near*1610+4780*open)*(1-.74*shade));
      const obstruction=occlusion(speakerPositions[k]);
      locate(speakers[k],speakerPositions[k],d=>(1.05-.59*obstruction)/(.98+.24*d),12880-11690*obstruction);
    }
    const clockWall=occlusion(clockPosition);
    locate(clock,clockPosition,d=>(.46-.33*clockWall)/(.48+.32*d*d),5480-4600*clockWall);
  }
  function mix(){
    const v=id=>Number($(id).value)/100;
    set(master.gain,enabled&&!document.hidden?.87:0,.04);
    set(thunder.bus.gain,storm&&stormEffect.active?v('thunderLevel'):0,.055);
    set(rainBus.gain,storm?v('rainLevel'):0,.29);
    set(stereo.gain,v('musicLevel'),.065);set(tickBus.gain,ticking?v('clockLevel'):0);
    space();pump();
  }
  function readVU(){
    if(!deck.active||!enabled)return vu=0;
    meter.getFloatTimeDomainData(samples);
    let energy=0;
    for(const a of samples)energy+=a*a;
    return vu=Math.max(vu*.89,Math.min(1,Math.sqrt(energy/samples.length)*7.3));
  }
  return {ctx,deck,space,mix,thunder,readVU,master,windBus:wind.bus,rainBus,washGain,clock,panes,speakers,stereo,tickBus};
}
