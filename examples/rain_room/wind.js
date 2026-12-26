// Filter the same turbulent air into a low rush and a quieter, higher
// resonance at the window edge. The frequencies shift with the gusts.
function windowWind(ctx,emitter,gain,set,master){
  const bus=gain(0,master),air=emitter(bus);
  function band(q,volume){
    const filter=ctx.createBiquadFilter(),level=gain(volume,air.input);
    filter.type='bandpass';filter.Q.value=q;filter.connect(level);
    return {filter,volume:level.gain};
  }
  const rush=band(.77,1),edge=band(3.1,.21);
  let noise=null,voice=null;
  function start(){
    if(!noise){
      const rng=randomStream(1835165),rate=24000;
      noise=ctx.createBuffer(1,rate*9,rate);
      const channel=noise.getChannelData(0);
      for(let i=0;i<channel.length;i++)channel[i]=rng();
    }
    const source=ctx.createBufferSource(),fade=gain(0);
    source.buffer=noise;source.loop=true;
    source.connect(fade);fade.connect(rush.filter);fade.connect(edge.filter);
    source.onended=()=>{source.disconnect();fade.disconnect()};
    source.start(0,ctx.currentTime%noise.duration);
    fade.gain.setTargetAtTime(1,ctx.currentTime,.035);
    voice={source,fade};
  }
  function space(locate,shade){
    const {amount,gust,cross,center}=windowBay;
    const level=Number($('windLevel').value)/100;
    if(!amount||!enabled||!level||document.hidden){
      if(voice){
        voice.fade.gain.setTargetAtTime(0,ctx.currentTime,.008);
        voice.source.stop(ctx.currentTime+.05);
        voice=null;
      }
      return;
    }
    if(!voice)start();
    set(bus.gain,level);
    set(rush.filter.frequency,107+165*gust+24*cross,.11);
    set(edge.filter.frequency,437+276*gust+148*(1-amount)+51*cross,.09);
    set(edge.volume,.13+.34*gust+.21*(1-amount));
    const pressure=amount*(.49+1.18*gust)*(1-.73*shade);
    const inlet=[center[0]+.31*amount*cross,center[1],center[2]];
    locate(air,inlet,d=>pressure/(1+.33*d),2380+1640*gust-1620*shade);
  }
  return {bus,space};
}
