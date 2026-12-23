import * as T from "three";
import {workshop,pi,V} from './coachwork.js';
import {cabin,powertrain} from './inspection.js';

export async function build(){
 const spec=await (await fetch(new URL('./tacoma.json',import.meta.url))).json();
 const kit=workshop(),{root,part,material,box,cyl,pipe,ring,panel,sheet,decal,finish}=kit;
 root.name="Toyota Tacoma 2024 — Automotive Ultra";root.userData.identity=spec;
 const wheelbase=spec.dimensionsInches.wheelbase*.0254,front=1.78,rear=front-wheelbase;
 const silver=material("Celestial silver study",0xb7bdc5,.265,.82,{clearcoat:1,clearcoatRoughness:.115});
 const trim=material("Textured graphite",0x23262b,.47,.1),dark=material("Recess",0x090b0d,.71),rubber=material("All terrain",0x19191a,.78);
 const alloy=material("Machined alloy",0xc2c4c6,.22,.9),black=material("Gloss black",0x15171c,.26,.52),steel=material("Brushed steel",0x64676b,.37,.8);
 const glass=material("Solar glass",0x446075,.115,.26,{transparent:true,opacity:.42,depthWrite:false,ior:1.52,clearcoat:1});
 const led=material("Projector",0xeffaff,.17,.5,{emissive:0xd6efff,emissiveIntensity:.24});
 const red=material("Tail lens",0xba0611,.21,.3,{emissive:0xff0311,emissiveIntensity:.14,clearcoat:1});
 const amber=material("Turn indicator",0xe26c0c,.2,.3,{emissive:0xe76706,emissiveIntensity:.3});
 Object.assign(kit,{silver,trim,dark,rubber,alloy,black,steel,glass,led,red,amber,front,rear});
 const body=part("Cab"),bed=part("Cargo bed"),nose=part("Front bumper"),back=part("Rear bumper"),face=part("Grille"),head=part("Headlights"),tail=part("Tail lights");
 const hood=part("Hood",[0,1.335,1.19],["x",-1.13]);
 const gate=part("Tailgate",[0,.76,-2.61],["x",-pi/2]);
 const wind=part("Windshield"),rearGlass=part("Rear window");
 for(const s of [-1,1]){
  sheet(body,silver,[[1.11,1.337,.808],[1.37,1.36,.8],[2.158,1.319,.765],[2.382,1.297,.698],[2.508,1.241,.62]].map(([z,y,x])=>[[s*x,y,z],[s*(x+.034),y+.005,z],[s*.865,y-.013,z],[s*.913,y-.056,z],[s*.913,y-.133,z]]));
  box(body,trim,[s*.806,1.292,1.14],[.146,.074,.153]);
  pipe(body,black,[[s*.8,1.287,1.136],[s*.721,1.794,.52]],.032);
 }
 // Stamped hood with raised shoulders and a dropped leading edge.
 const profile=[[-1,0],[-.94,.018],[-.8,.025],[-.7,.015],[-.6,-.012],[-.54,-.017],[0,-.008],[.54,-.017],[.6,-.012],[.7,.015],[.8,.025],[.94,.018],[1,0]];
 sheet(hood,silver,[[1.18,1.356,.812],[1.36,1.365,.806],[2.17,1.332,.77],[2.39,1.313,.724],[2.51,1.28,.67],[2.56,1.232,.607],[2.56,1.211,.596]].map(([z,y,w])=>profile.map(([a,h])=>[a*w,y+h,z-.067*a*a])));
 panel(hood,trim,[[-.73,1.22],[.73,1.22],[.62,2.37],[-.62,2.37]],'y',1.275,.025,.01).rotation.x=.043;
 for(const s of [-1,1])pipe(hood,silver,[[.65*s,1.319,1.22],[.56*s,1.27,2.32],[0,1.258,2.41]],.023);
 // Crown, header rails and pillars.
 box(body,silver,[0,1.853,-.19],[1.51,.09,1.54],.044);
 box(body,trim,[0,.57,.03],[1.72,.12,2.02],.035);
 box(body,trim,[0,1.02,1.105],[1.66,.118,.12]);
 box(body,silver,[0,.95,-.965],[1.65,.74,.08]);
 box(rearGlass,glass,[0,1.547,-.95],[1.48,.463,.028]);
 for(const x of [-.24,.24])box(rearGlass,black,[x,1.548,-.971],[.024,.47,.025]);
 box(body,black,[0,1.811,-.964],[1.5,.076,.06]);
 box(tail,red,[0,1.82,-1.001],[.41,.037,.018]);
 sheet(wind,glass,[[.51,1.811,.71],[.6,1.77,.74],[1.138,1.336,.825]].map(([z,y,w])=>[-1,-.65,0,.65,1].map(k=>[w*k,y,z+.053*(1-k*k)])));
 box(body,black,[0,1.326,1.15],[1.63,.035,.105]);
 for(const s of [-1,1]){
  pipe(body,silver,[[s*.726,1.83,-.95],[s*.736,1.83,.47],[s*.828,1.319,1.153]],.053);
  pipe(body,trim,[[s*.691,1.802,.49],[s*.792,1.31,1.142]],.031);
  box(body,silver,[s*.781,1.55,-.914],[.14,.57,.148],.032,[0,0,s*.183]);
  box(body,trim,[s*.83,1.176,-.081],[.082,1.232,.079],.018,[0,0,s*.094]);
  box(body,silver,[s*.847,.596,.015],[.12,.107,2.04],.029);
  pipe(body,black,[[s*.852,.484,1.12],[s*.966,.48,.966],[s*.966,.48,-.912],[s*.854,.484,-1.07]],.042);
  for(const z of [-.54,.58])box(body,trim,[s*.96,.511,z],[.134,.03,.59]);
  // Front doors swing out about the forward pillar, independent rear joints.
  for(const f of [true,false]){
   const hi=f?1.101:-.082,lo=f?-.074:-.914,mid=(hi+lo)/2;
   const name=(f?"Front ":"Rear ")+(s>0?"left":"right");
   const door=part(name+" door",[s*.906,.95,hi],["y",-s*1.12]);
   const window=part(name+" glass",[0,0,0],null,door);
   const edge=(z,y)=>s*(.908-Math.max(y-1.255,0)*.286);
   const skin=[[.635,.865],[.683,.898],[.719,.906],[.84,.927],[.871,.924],[.894,.912],[1.16,.921],[1.231,.915],[1.275,.895],[1.29,.869]];
   sheet(door,silver,skin.map(([y,x])=>[lo,mid,hi].map(z=>[s*(x+(z===mid?.005:0)),y+(y>.8&&y<.91?-.024*z:0),z])));
   box(door,trim,[s*.846,.952,mid],[.081,.64,hi-lo-.003],.021);
   for(const z of [lo,hi])sheet(door,silver,skin.map(([y,x])=>[[s*.873,y,z],[s*x,y+(y>.8&&y<.91?-.024*z:0),z]]));
   const top=f?.468:hi-.018,end=f?lo+.02:lo+.099;
   const corners=[[lo,1.281],[hi,1.281],[top,1.786],[end,1.786]].map(([z,y])=>[edge(z,y),y,z]);
   sheet(window,glass,[[corners[0],corners[1]],[corners[3],corners[2]]]);
   pipe(door,black,[...corners,corners[0]],.024);
   pipe(door,silver,[corners[3],corners[2],corners[1]],.019);
   box(door,black,[s*.927,1.183,lo+.164],[.026,.065,.18],.026);
   box(door,trim,[s*.949,1.194,lo+.164],[.038,.034,.196],.015);
   box(door,black,[s*.779,1.006,mid],[.1,.084,(hi-lo)*.78],.031);
   box(door,steel,[s*.79,1.156,mid+.12],[.049,.032,.158]);
   box(door,dark,[s*.79,.749,mid],[.079,.139,(hi-lo)*.76],.028);
   if(f){
    decal(door,"T A C O M A",[s*.931,.79,.74],.355,.062,[0,s*pi/2,0]);
    const mirror=part(name+" mirror",[s*.89,1.297,.907],["y",s*1.22],door);
    pipe(mirror,black,[[s*.874,1.305,.915],[s*1.027,1.37,.896]],.034);
    box(mirror,trim,[s*1.025,1.419,.913],[.254,.172,.139],.053);
    box(mirror,silver,[s*1.025,1.449,.932],[.25,.113,.118],.047);
    box(mirror,alloy,[s*1.025,1.425,.84],[.224,.124,.015]);
   }
  }
  // Fenders follow a flattened octagonal wheel opening.
  for(const z of [front,rear]){
   const f=z===front,g=f?body:bed;
   const arch=[[-.56,.55],[-.525,.872],[-.416,1.012],[-.286,1.064],[.286,1.064],[.416,1.012],[.525,.872],[.56,.55]];
   const start=f?1.11:-2.582,stop=f?2.416:-1.033;
   const poly=[[start,.56],...arch.map(([a,y])=>[z+a,y]),[stop,.56],[stop,f?1.21:1.333],[start,f?1.345:1.333]];
   panel(g,silver,poly,'x',s*.85,.133,.009);
   const arc=arch.map(([a,y])=>[s*.954,y,z+a]);
   for(const [a,b,offset] of [[.9,.93,.074],[.93,.987,.063],[.987,.987,-.038],[.987,.721,-.039]]){
    const rows=[a,b].map((x,j)=>arc.map(([,y,t],i)=>{
     const d=j?offset:(a===.9?.086:a===.93?.074:offset===-.038?.063:-.038);
     return [s*x,y+(i===0||i===7?0:d),t+d*(t-z)*1.65]
    }));sheet(g,trim,rows)
   }
   sheet(g,dark,[[.945,.62]].flat().map(x=>arc.map(([,y,t])=>[s*x,y-.014,t])));
   box(g,trim,[s*.85,.503,z-.537],[.242,.292,.034]);
  }
  box(bed,trim,[s*.846,1.342,-1.813],[.174,.041,1.575]);
  box(bed,trim,[s*.753,1.031,-1.821],[.073,.6,1.576]);
  box(bed,trim,[s*.653,.862,rear],[.193,.289,.957],.083);
  decal(bed,"TRD  OFF ROAD",[s*.925,1.232,-2.307],.427,.083,[0,s*pi/2,0]);
  box(tail,black,[s*.818,1.027,-2.59],[.214,.537,.109],.041);
  box(tail,red,[s*.82,1.036,-2.616],[.195,.492,.101],.042);
  box(tail,trim,[s*.76,1.042,-2.657],[.07,.318,.044]);
  box(tail,led,[s*.826,1.018,-2.672],[.123,.022,.018]);
  box(back,silver,[s*.697,.581,-2.562],[.442,.261,.255],.046);
  box(back,trim,[s*.692,.716,-2.565],[.461,.052,.267],.023);
 }
 box(bed,trim,[0,.729,-1.817],[1.53,.08,1.571]);
 box(bed,trim,[0,1.036,-1.064],[1.623,.598,.069]);
 for(let i=-14;i<=14;i++)box(bed,dark,[i*.046,.781,-1.825],[.023,.026,1.432]);
 box(gate,silver,[0,1.035,-2.604],[1.398,.544,.115],.028);
 box(gate,trim,[0,1.32,-2.604],[1.414,.036,.137]);
 box(gate,trim,[0,1.026,-2.543],[1.383,.527,.02]);
 box(gate,black,[0,1.202,-2.672],[.241,.094,.051]);
 decal(gate,"T A C O M A",[0,.939,-2.665],1.128,.123,[0,pi,0]);
 box(back,trim,[0,.531,-2.59],[1.24,.224,.217],.038);
 box(back,dark,[0,.606,-2.684],[.465,.224,.041]);
 decal(back,"FLINT",[0,.605,-2.707],.305,.119,[0,pi,0],"#eeeeee","#232832");
 fascia(kit,face,nose,head);
 wheels(kit);
 cabin(kit);powertrain(kit);
 const result=finish();
 const bounds=new T.Box3().setFromObject(root,true);
 if(Math.abs(front-rear-3.35026)>.001||Math.abs(bounds.min.y)>.012||Math.abs(bounds.max.z-bounds.min.z-5.4102)>.055||bounds.max.y<1.89)throw Error('Vehicle dimension check failed '+JSON.stringify(bounds));
 return result
}
function fascia(k,g,b,l){
 const {box,pipe,ring,panel,trim,dark,black,silver,alloy,amber,led,steel}=k;
 const hex=[[.554,1.218],[.742,1.046],[.74,.91],[.634,.794],[-.634,.794],[-.74,.91],[-.742,1.046],[-.554,1.218]];
 panel(g,silver,hex,'z',2.491,.201,.029);
 panel(g,trim,hex.map(([x,y])=>[x*.943,1+(y-1)*.878]),'z',2.606,.016,.015);
 panel(g,dark,hex.map(([x,y])=>[x*.892,1+(y-1)*.784]),'z',2.626,.018,.008);
 for(let j=0;j<6;j++)for(let i=-5;i<=5;i++){
  const x=.112*(i+j%2*.5),y=.863+j*.05;
  if(Math.abs(x)>.588-Math.max(y-1,0)*.83)continue;
  const points=[[-.056,0],[-.035,.024],[.035,.024],[.056,0]].map(([a,h])=>[x+a,y+h,2.648]);
  pipe(g,black,points,.007);
  pipe(g,trim,points.map(([x,y,z])=>[x,2*(.863+j*.05)-y,z]),.005)
 }
 box(g,trim,[0,1.087,2.65],[.942,.096,.035],.015);
 box(g,black,[0,1.073,2.667],[.279,.141,.022],.04);
 badge(k,g,[0,1.061,2.687],1);
 box(b,trim,[0,.603,2.533],[1.76,.364,.22],.065);
 panel(b,silver,[[-.615,.866],[.615,.866],[.729,.793],[.603,.757],[-.603,.757],[-.73,.793]],'z',2.608,.108,.012);
 panel(b,dark,[[-.519,.763],[.519,.763],[.712,.477],[-.712,.477]],'z',2.65,.033,.009);
 box(b,trim,[0,.533,2.658],[1.232,.095,.069],.022);
 box(b,steel,[0,.437,2.443],[1.18,.062,.427],.028,[-.236,0,0]);
 for(let i=-3;i<=3;i++)box(b,trim,[i*.139,.433,2.551],[.077,.035,.26],.012,[-.24,0,0]);
 for(const s of [-1,1]){
  const shape=(group,m,p,z,d,bevel=.008)=>panel(group,m,p.map(([x,y])=>[s*x,y]),'z',z,d,bevel);
  shape(b,silver,[[.55,.806],[.907,.859],[.921,.547],[.769,.432],[.691,.457]],2.444,.301,.024);
  shape(b,silver,[[.56,.802],[.64,.809],[.81,.452],[.719,.456]],2.582,.135);
  shape(b,silver,[[.669,.796],[.901,.82],[.89,1.12],[.69,1.087]],2.402,.23);
  shape(l,trim,[[.728,1.028],[.877,1.025],[.873,.833],[.697,.834]],2.54,.041);
  for(let j=0;j<6;j++)box(l,black,[s*.8,.85+j*.026,2.566],[.128,.01,.022]);
  shape(l,black,[[.568,1.201],[.902,1.218],[.905,1.09],[.853,1.02],[.719,1.017]],2.465,.206,.016);
  shape(l,steel,[[.645,1.17],[.909,1.191],[.87,1.065],[.734,1.054]],2.58,.017);
  for(let i=0;i<3;i++){
   box(l,black,[s*(.736+i*.051),1.111,2.594],[.051,.066,.025]);
   box(l,i?led:amber,[s*(.736+i*.051),1.111,2.611],[.037,.031,.016])
  }
  pipe(l,led,[[s*.65,1.173,2.604],[s*.892,1.19,2.604],[s*.914,1.18,2.555],[s*.917,1.2,2.33]],.008);
  box(l,amber,[s*.916,1.141,2.456],[.019,.032,.154]);
  box(l,black,[s*.419,.669,2.676],[.224,.085,.042],.018);
  for(let i=0;i<4;i++)box(l,led,[s*(.359+i*.039),.665,2.702],[.032,.027,.012]);
  box(b,silver,[s*.727,1.213,2.313],[.323,.061,.325],.048,[.109,0,0]);
 }
}
export function badge(k,g,[x,y,z],scale){
 for(const [dx,dy,w,h] of [[0,0,1,.667],[0,-.005,.313,.61],[0,.029,.76,.316]])
 k.ring(g,k.alloy,[x+dx*scale,y+dy*scale,z],.089*scale,.008*scale,'z',[w,h,1])
}
function wheels(k){
 const {part,front,rear,ring,box,pipe,cyl,rubber,trim,alloy,steel,black,dark,red}=k;
 for(const s of [-1,1])for(const a of [front,rear]){
  const f=a===front,x=s*.819,y=.408,n=(f?"Front ":"Rear ")+(s>0?"left":"right");
  const axle=part(n+" hub",[x,y,a],f?["y",.44]:null);
  const wheel=part(n+" wheel",[x,y,a],["x",pi*2],axle);
  const tire=part(n+" tire",[x,y,a],null,wheel);
  const brake=part(n+" brake",[x,y,a],null,axle,"Inferred");
  cyl(tire,rubber,[x,y,a],.394,.224,'x',64);
  for(const side of [-1,1]){
   ring(tire,rubber,[x+side*.069,y,a],.324,.075,'x');
   for(let i=0;i<3;i++)ring(tire,rubber,[x+side*.141,y,a],.303+i*.015,.0025,'x')
  }
  const tread=part(n+" tread",[x,y,a],null,wheel);
  for(let i=0;i<56;i++)for(let j=-2;j<=2;j++){
   const t=2*pi*(i+.32*(j%2))/56,R=Math.abs(j)===2?.382:.398;
   box(tread,rubber,[x+j*.046,y+R*Math.cos(t),a+R*Math.sin(t)],[.043,.02,.034],0,[t,(j%2?1:-1)*.24,0])
  }
  const rim=x+s*.142;
  cyl(wheel,dark,[x+s*.137,y,a],.23,.032,'x',48);
  cyl(brake,steel,[rim+s*.015,y,a],.17,.013,'x',48);
  box(brake,trim,[rim+s*.021,y,a-.142],[.04,.128,.065]);
  ring(wheel,alloy,[rim+s*.034,y,a],.216,.011,'x');
  cyl(wheel,black,[rim+s*.038,y,a],.091,.041,'x');
  cyl(wheel,trim,[rim+s*.062,y,a],.043,.008,'x');
  for(let i=0;i<6;i++){
   const t=i*pi/3;
   cyl(wheel,alloy,[rim+s*.062,y+Math.cos(t)*.067,a+Math.sin(t)*.067],.012,.012,'x',6);
   for(const d of [-1,1]){
    const h=t+d*.237,q=[rim+s*.036,y+.145*Math.cos(h),a+.145*Math.sin(h)];
    box(wheel,black,q,[.037,.155,.042],.007,[h+d*.182,0,0]);
    box(wheel,alloy,[q[0]+s*.021,q[1],q[2]],[.005,.144,.015],.002,[h+d*.182,0,0])
   }
  }
 }
}
