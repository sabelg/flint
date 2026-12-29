// Six original sides. Each row is a bass note followed by a close keyboard voicing.
// Melody numbers select chord tones, with the next octave starting at four.
const records=[
  {title:'After the Last Train',bpm:76,swing:.14,voice:'bells',beat:'brush',
   chords:[[38,53,57,60,64],[43,53,57,59,64],[36,52,55,59,62],[41,52,55,57,60],
           [35,50,53,57,62],[40,50,56,60,65],[33,48,52,55,59],[45,49,55,58,64]],
   motif:[-1,4,5,6,-1,5,3,-1, 4,-1,-1,2,3,-1,1,-1, -1,-1,2,4,6,-1,5,4, 3,-1,-1,-1,2,1,-1,-1]},
  {title:'Copper & Lime',bpm:108,swing:.035,voice:'nylon',beat:'bossa',
   chords:[[41,52,55,57,60],[40,50,55,58,62],[38,53,57,60,64],[43,53,57,59,62],
           [36,52,55,58,62],[41,51,55,57,62],[34,50,53,57,60],[36,52,55,58,61]],
   motif:[4,-1,3,2,-1,1,2,3, -1,2,1,-1,3,5,4,-1, 3,2,-1,4,-1,6,5,4, -1,1,2,-1,-1,3,2,-1]},
  {title:'Blue Hour',bpm:62,swing:0,voice:'glass',beat:'air',
   chords:[[33,52,55,59,60],[41,52,57,60,67],[36,52,55,62,67],[43,50,55,59,62],
           [38,53,57,60,64],[33,52,55,59,64],[41,52,55,57,60],[40,52,57,59,62]],
   motif:[-1,-1,2,-1,-1,-1,4,-1, 3,-1,-1,-1,-1,2,1,-1, -1,3,-1,-1,5,-1,-1,-1, 4,-1,-1,1,-1,-1,-1,-1]},
  {title:'Side Street',bpm:91,swing:.1,voice:'keys',beat:'break',
   chords:[[41,51,55,56,60],[41,51,55,56,60],[34,50,53,56,60],[39,49,53,55,60],
           [32,48,51,55,58],[37,48,53,56,63],[31,50,53,56,58],[36,52,55,58,61]],
   motif:[-1,3,3,-1,2,-1,1,0, -1,1,-1,2,3,-1,-1,4, 5,-1,-1,1,-1,3,4,-1, 2,1,0,-1,-1,-1,3,-1]},
  {title:'Porcelain Sky',bpm:84,swing:.21,voice:'nylon',beat:'brush',
   chords:[[39,50,55,58,65],[36,51,55,58,62],[41,51,55,56,60],[34,50,53,56,60],
           [43,53,58,62,65],[36,52,58,62,67],[41,51,55,56,60],[34,50,56,60,65]],
   motif:[1,-1,-1,4,3,-1,-1,2, -1,1,-1,-1,3,2,0,-1, -1,3,4,-1,5,-1,4,-1, 3,-1,2,1,-1,-1,0,-1]},
  {title:'Windows at Dawn',bpm:69,swing:.04,voice:'bells',beat:'tape',
   chords:[[37,53,56,60,63],[41,51,56,60,63],[34,49,53,56,60],[30,49,53,56,58],
           [39,49,54,58,65],[32,48,54,58,63],[37,53,56,60,63],[32,49,54,56,63]],
   motif:[4,-1,-1,-1,3,-1,2,1, -1,-1,3,-1,-1,2,-1,-1, 1,-1,0,-1,-1,3,4,3, -1,2,-1,-1,-1,-1,-1,-1]}
];
const tau=2*Math.PI;
function randomStream(seed){
  return ()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/2147483648-1};
}
function sample(ctx,seconds,fn){
  const rate=24000,b=ctx.createBuffer(1,Math.floor(seconds*rate),rate),a=b.getChannelData(0);
  for(let i=0;i<a.length;i++)a[i]=fn(i/rate,i)*Math.min(1,(a.length-i)/400);
  return b;
}
function instruments(ctx){
  const rand=randomStream(71039),sin=Math.sin,exp=Math.exp;
  const voices={},pitch=261.625565;
  let smooth=0,slow=0;
  for(const kind of ['keys','bass','nylon','bells','glass']){
    const hz=kind==='bass'?pitch/4:pitch;
    voices[kind]=sample(ctx,kind==='bass'?2.6:5.6,t=>{
      const a=tau*hz*t,env=1-exp(-t*260);
      if(kind==='bass')return env*exp(-t*1.34)*(.74*sin(a+.33*exp(-t*5)*sin(2*a))+.23*sin(2*a)+.106*exp(-t*5)*sin(3*a));
      if(kind==='nylon')return env*exp(-t*2.4)*(.59*sin(a)+.24*sin(2.001*a)+.18*sin(3.003*a)*exp(-t*5)+.076*rand()*exp(-t*98));
      if(kind==='bells')return env*exp(-t*1.28)*(.62*sin(a+.007*sin(32*t))+.19*exp(-t*4)*sin(4.01*a)+.039*sin(9.1*a)*exp(-t*12));
      if(kind==='glass')return (1-exp(-t*6))*exp(-t*.73)*(.44*sin(a)+.36*sin(a*1.002)+.083*sin(2.004*a));
      return env*exp(-t*1.15)*(.61*sin(a+.64*exp(-t*4.52)*sin(a*2.003))+.18*sin(a*1.002)+.09*exp(-t*3)*sin(a*3.99));
    });
  }
  voices.kick=sample(ctx,.54,t=>.92*(1-exp(-t*970))*sin(tau*(49*t+1.68*(1-exp(-56*t))))*exp(-t*9.8));
  voices.snare=sample(ctx,.33,t=>{
    const n=rand();smooth+=.42*(n-smooth);slow+=.12*(smooth-slow);
    return (.65*(smooth-slow)+.31*sin(tau*188*t)*exp(-30*t))*exp(-16*t);
  });
  voices.hat=sample(ctx,.31,t=>{const n=rand();smooth+=.58*(n-smooth);return (n-smooth)*exp(-21*t)});
  voices.brush=sample(ctx,.55,t=>{const n=rand();smooth+=.35*(n-smooth);slow+=.18*(smooth-slow);return (smooth-slow)*(1-exp(-32*t))*exp(-6*t)});
  voices.rim=sample(ctx,.105,t=>(sin(tau*488*t)+sin(tau*927*t)+.31*rand())*.39*exp(-67*t));
  return voices;
}
// Schedule on the audio clock. Rendering a frame or changing the graphics preset
// must not advance a note twice or leave a disconnected record playing.
function makeDeck(ctx,out){
  const bank=instruments(ctx);
  let index=0,offset=0,start=0,next=0,bus=null,spin=0;
  const active=new Set();
  function hit(kind,t,n,v,d,side=0){
    const src=ctx.createBufferSource(),g=ctx.createGain();src.buffer=bank[kind];
    src.playbackRate.value=2**((n-(kind==='bass'?36:60))/12);
    g.gain.setValueAtTime(v,t);g.gain.setTargetAtTime(0,t+d,.042);
    src.connect(g);if(side){const p=ctx.createStereoPanner();p.pan.value=side;g.connect(p);p.connect(bus)}else g.connect(bus);
    active.add(src);src.onended=()=>active.delete(src);
    src.start(t);src.stop(t+d+.27);
  }
  function sequence(s,t){
    const song=records[index],bar=Math.floor(s/8),k=s%8,beat=60/song.bpm;
    const chord=song.chords[bar%8],root=chord[0],pattern=song.beat;
    const air=pattern==='air',bossa=pattern==='bossa',jazz=pattern==='brush',brk=pattern==='break';
    const lift=(bar%16)>=8;
    if(!k||(!air&&k===(bossa?3:5))||(lift&&k===7&&bar%2===1)){
      for(let j=1;j<5;j++)hit(air?'glass':'keys',t+.012*j,chord[j],(!k?.109:.064)*(j===4?.87:1),beat*(air?4:!k?1.97:.83),-.41+j*.16);
    }
    if(k===0||(!air&&(k===4||bossa&&k===3||k===7&&bar%2))){
      const nextRoot=song.chords[(bar+1)%8][0];
      hit('bass',t,k===7?nextRoot-1:k===4?root+(bar%2?7:12):root,k?.158:.211,beat*(k===7||k===3?.35:air?3.72:1.35));
    }
    const m=song.motif[(s+(lift?16:0))%32];
    if(m>=0&&(bar%8!==7||k<5)){
      const note=chord[1+m%4]+12*(Math.floor(m/4)+(song.voice==='nylon'||air?1:0));
      hit(song.voice,t+.019,note,k%2?.135:.176,beat*(air?2.44:k%2?.61:1.24),.25);
    }
    if(air)return;
    if(k===0||k===4&&(!brk||bar%2)||k===3&&(brk||bossa)||k===6&&brk)hit('kick',t,60,jazz?.084:.198,.4);
    if(bossa?k===3||k===6:k===2||k===6)hit(jazz?'brush':brk?'snare':'rim',t+.012,60,jazz?.34:brk?.218:.091,.4,-.28);
    if(k%2===0||lift||brk)hit('hat',t,59+(bar+k)%3,(k%2?.033:.056)*(jazz?.76:1),k===6?.23:.097,.46);
    if(jazz&&k===0)hit('brush',t,51,.14,.64,-.3);
  }
  function position(){return offset+(bus?Math.max(0,ctx.currentTime-start):0)}
  function pump(){
    if(!bus||ctx.state!=='running')return;
    const song=records[index],eighth=30/song.bpm;
    while(true){
      const when=start-offset+(next+(next%2?song.swing:0))*eighth;
      if(when>ctx.currentTime+.36)break;
      if(when>=ctx.currentTime-.021)sequence(next,Math.max(ctx.currentTime,when));
      next++;
    }
  }
  function pause(){
    if(!bus)return;
    spin=angle();offset=position();
    const old=bus;bus=null;
    old.gain.setTargetAtTime(0,ctx.currentTime,.021);
    for(const src of active)src.stop(ctx.currentTime+.1);
    active.clear();setTimeout(()=>old.disconnect(),180);
  }
  function play(id=index,reset=false){
    if(bus&&id===index&&!reset)return;
    pause();
    if(reset||id!==index){index=id;offset=0;next=0;spin=0}
    else next=Math.max(0,Math.ceil(offset*records[id].bpm/30-.0001));
    bus=ctx.createGain();bus.connect(out);start=ctx.currentTime+.04;
    bus.gain.setValueAtTime(0,ctx.currentTime);bus.gain.linearRampToValueAtTime(1,start+.09);
    pump();
  }
  function angle(){return (spin+(bus?Math.max(0,ctx.currentTime-start)*tau*5/9:0))%tau}
  return {play,pause,pump,angle,position,get active(){return !!bus},get track(){return index}};
}
