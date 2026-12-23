import {pi} from "./coachwork.js";
export function cabin(k){
 const {part,box,trim,dark}=k;
 const seats=part("Upholstery");
 for(const z of [-.58,.09])for(const s of [-1,1]){
  box(seats,trim,[s*.422,.91,z+.191],[.584,.167,.48],.075);
  box(seats,dark,[s*.422,1.14,z-.061],[.525,.637,.155],.073,[-.149,0,0]);
  box(seats,trim,[s*.422,1.521,z-.13],[.277,.207,.165],.072)
 }
}
export function powertrain(k){
 const {part,cyl,box,pipe,ring,trim,alloy,black,dark,steel,silver,front,rear}=k;
 const inferred=n=>part(n,undefined,null,undefined,"Inferred");
 const frame=inferred("Ladder frame"),susp=inferred("Suspension"),trans=inferred("Transmission"),drive=inferred("Driveshafts"),exhaust=inferred("Exhaust"),diff=inferred("Differentials");
 const lining=part("Wheel wells");
 for(const s of [-1,1]){
  box(frame,trim,[s*.499,.431,.016],[.137,.174,4.92],.032);
  for(const z of [front,rear]){
   box(lining,dark,[s*.585,.768,z],[.082,.595,1.009],.082);
   for(const dz of [-.224,.224]){
    pipe(susp,black,[[s*.485,.382,z+dz],[s*.8,.332,z],[s*.491,.678,z+dz]],.033)
   }
   cyl(susp,alloy,[s*.678,.61,z],.044,.41);
   const coil=Array.from({length:78},(_,i)=>[s*.679+.077*Math.cos(i*.524),.437+i*.0049,z+.077*Math.sin(i*.524)]);
   pipe(susp,steel,coil,.012);
   cyl(susp,black,[s*.677,.843,z],.123,.04);
  }
 }
 for(const z of [-2.42,-1.07,-.18,.813,1.62,2.298])box(frame,trim,[0,.467,z],[1.06,.108,.127]);
 for(const z of [front,rear]){
  const axle=inferred(z===front?"Front half shafts":"Rear axle");
  cyl(axle,black,[0,.405,z],.064,1.673,'x');
  cyl(diff,trim,[0,.406,z],.159,.223,'z',16,.13);
  cyl(diff,steel,[0,.406,z-.124],.121,.026,'z',12);
  for(const s of [-1,1])cyl(axle,trim,[s*.756,.405,z],.117,.13,'x');
 }
 for(const s of [-1,1])pipe(susp,steel,[[s*.48,.395,-.742],[s*.628,.368,rear]],.031);
 cyl(trans,steel,[0,.511,.797],.167,1.226,'z',14,.106);
 for(let i=0;i<8;i++)cyl(trans,alloy,[0,.515,.646+i*.092],.148+i*.006,.018,'z');
 box(trans,steel,[.079,.484,.11],[.458,.301,.348],.079);
 pipe(drive,steel,[[0,.437,.102],[0,.407,rear]],.054);
 pipe(drive,steel,[[.235,.463,.182],[.209,.414,1.46],[.018,.418,front]],.038);
 box(frame,black,[.326,.487,-.596],[.283,.291,1.127],.083);
 box(frame,steel,[0,.337,1.85],[.931,.094,1.051],.042);
 for(let i=-3;i<=3;i++)box(frame,trim,[i*.111,.281,1.94],[.039,.012,.413]);
 pipe(exhaust,steel,[[-.286,.687,1.89],[-.326,.423,1.026],[-.327,.387,-1.13],[-.312,.596,-1.56],[-.319,.485,-2.103],[-.856,.351,-2.268]],.042,true);
 cyl(exhaust,alloy,[-.323,.413,-.614],.106,.673,'z');
 cyl(exhaust,black,[-.837,.353,-2.27],.063,.203,'x');
 ring(frame,dark,[0,.514,-2.063],.268,.103,"y");cyl(frame,steel,[0,.578,-2.063],.202,.112);
 bay(k,inferred);
}
function bay(k,inferred){
 const {box,pipe,cyl,trim,dark,black,steel,silver,alloy,material}=k;
 const core=inferred("T24A-FTS layout"),air=inferred("Air intake"),battery=inferred("Battery"),cool=inferred("Cooling and reservoirs"),wires=inferred("Hoses and wiring");
 const resin=material("Translucent tank",0xdedbd0,.34),cap=material("Service caps",0xffb124,.46),blue=material("Washer",0x2d71cb,.42);
 box(core,dark,[0,.799,1.793],[1.598,.169,1.238]);
 box(core,steel,[0,.891,1.766],[.531,.472,.733],.072);
 box(core,trim,[0,1.14,1.751],[.465,.133,.632],.051);
 for(let i=0;i<4;i++){
  box(core,black,[0,1.215,1.526+i*.124],[.383,.056,.077]);
  pipe(core,steel,[[-.106,1.201,1.514+i*.114],[-.228,1.209,1.512+i*.114],[-.285,1.053,1.512+i*.114]],.033,true)
 }
 cyl(core,alloy,[-.336,1.044,1.797],.118,.192,'z');
 cyl(core,cap,[.137,1.246,1.994],.036,.031);
 for(const s of [-1,1]){
  box(core,silver,[s*.678,1.04,1.787],[.23,.235,1.227],.05);
  box(core,silver,[s*.758,1.191,1.804],[.089,.062,1.208]);
  for(let i=0;i<6;i++)cyl(core,steel,[s*.751,1.229,1.287+i*.185],.014,.015,'y',6);
  for(let i=0;i<5;i++)pipe(wires,i%3?dark:trim,[[s*(.71-i*.052),1.191,1.231],[s*(.411-i*.039),1.235,1.393+i*.023],[s*(.326-i*.026),1.143,1.674+i*.098],[s*.329,1.176,2.196],[s*.591,1.146,2.278+i*.011]],.009+i*.002,true)
 }
 box(battery,black,[-.497,1.121,1.463],[.321,.205,.245]);
 box(battery,resin,[-.497,1.192,1.463],[.298,.062,.234]);
 box(battery,dark,[-.497,1.227,1.463],[.331,.032,.253]);
 box(battery,k.red,[-.418,1.253,1.54],[.068,.046,.065]);
 box(air,trim,[-.527,1.102,2.017],[.338,.233,.415],.028);
 box(air,black,[-.527,1.182,2.017],[.353,.018,.437]);
 pipe(air,trim,[[-.514,1.143,2.242],[-.395,1.18,1.968],[-.241,1.156,2.051],[.034,1.074,2.129]],.071,true);
 for(let i=0;i<8;i++)cyl(air,dark,[-.256+i*.021,1.16-i*.007,2.035+i*.009],.078,.01,'x');
 for(const [x,z] of [[.514,1.453],[.604,2.122],[.085,2.222]]){
  box(cool,resin,[x,1.134,z],[x===.085?.412:.156,.135,.143],.041);
  cyl(cool,x===.604?blue:black,[x,1.217,z],.042,.034)
 }
 box(core,black,[.508,1.123,1.795],[.264,.216,.329],.037);
 box(cool,trim,[0,1.044,2.386],[1.495,.303,.163]);
 for(let i=-6;i<=6;i++)cyl(cool,steel,[i*.102,1.204,2.393],.013,.012,'y',6);
}
