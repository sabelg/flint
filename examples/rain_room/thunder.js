// Short pressure front, turbulent low end and scattered reflections. Generate the
// reusable sources when room sound starts, never on a flash or in the render loop.
function thunderVoice(ctx,emitter,gain,master,wet){
  const bus=gain(0,master),direct=emitter(bus),tail=ctx.createBiquadFilter();
  const spread=gain(.35,tail);tail.Q.value=-2;tail.connect(bus);
  const activeSources=new Set(),rng=randomStream(5773921);
  const rate=24000;
  function cloud(seconds,decay,cutoff,body){
    const b=ctx.createBuffer(1,Math.round(rate*seconds),rate);
    const a=b.getChannelData(0);let l=0,m=0,h=0,drift=0;
    for(let j=0;j<a.length;j++){
      const t=j/rate,n=rng();
      drift+=.00056*(n-drift);
      h+=cutoff*(n-h);m+=.027*(h-m);l+=.008*(m-l);
      const pressure=(h-m)*(.18+body*.14)+(m-l)*body*3.6;
      const attack=Math.min(1,t*(body>.8?11:314));
      const envelope=attack*Math.exp(-t*decay)*(.84+.16*Math.sin(8.9*t)+Math.min(.7,Math.abs(drift*12)));
      a[j]=Math.tanh(pressure*2.45)*envelope*Math.min(1,(a.length-j)/1800);
    }
    return b;
  }
  const crack=cloud(.99,5.1,.47,.69),boom=cloud(3.9,1.21,.124,1.13);
  const roll=cloud(5.7,.73,.055,1.18);
  bus.connect(wet);
  let source=null;
  function pulse(buffer,at,level,rate,side){
    const s=ctx.createBufferSource();s.buffer=buffer;s.playbackRate.value=rate;
    const g=gain(level);s.connect(g);
    if(side===undefined)g.connect(direct.input);
    else{
      const p=ctx.createStereoPanner();p.pan.value=side;g.connect(p);p.connect(spread);
    }
    activeSources.add(s);s.onended=()=>{activeSources.delete(s);s.disconnect();g.disconnect();if(!activeSources.size)source=null};
    s.start(at);
  }
  function cancel(){
    bus.gain.setTargetAtTime(0,ctx.currentTime,.012);
    for(const s of activeSources)s.stop(ctx.currentTime+.065);
    activeSources.clear();source=null;
  }
  function schedule(event){
    const {soundAt:at,distance,gain:strength}=event;
    source=event.source;
    bus.gain.setTargetAtTime(Number($('thunderLevel').value)/100,ctx.currentTime,.05);
    const close=Math.min(1,800/distance),pitch=.97+.09*rng();
    pulse(crack,at,.92*strength*close,pitch);
    pulse(boom,at+.026,1.05*strength,pitch*.94);
    pulse(roll,at+.13,.67*strength,pitch*.89);
    for(let j=0;j<5;j++){
      const after=.14+j*.48+Math.random()*(.12+.072*j);
      pulse(j%2?boom:roll,at+after,strength*.66/(1+.33*j),.9+.2*rng(),(j%2?1:-1)*(.47+.32*rng()));
    }
  }
  function space(locate,covered,open){
    if(!source)return;
    const d=Math.hypot(source[0]-pos[0],source[2]-pos[2]);
    // The window filters the leading crack. Distant thunder loses more treble,
    // while its low tail arrives through both sides of the room.
    // Filter downstream of the scheduled voices so a moving window also
    // changes a thunderclap in flight and the tail of a roll in progress.
    const near=Math.min(1,600/d);
    const cutoff=435+near*830+open*(1520+near*5130);
    locate(direct,source,()=>(.61+.84*open)*(1-.54*covered),cutoff*(1-.52*covered));
    spread.gain.setTargetAtTime((.35+.45*open)*(1-.33*covered),ctx.currentTime,.086);
    tail.frequency.setTargetAtTime((535+open*2610)*(.95-.42*covered),ctx.currentTime,.076);
  }
  return {bus,schedule,cancel,space};
}
