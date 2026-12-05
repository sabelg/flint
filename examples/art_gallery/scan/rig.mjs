// Rest pose in units of body height. +X is the actor's left and +Z faces the lens.
export const joints = [
  ['Hips',-1,[0,.52,0]], ['Chest',0,[0,.73,0]], ['Neck',1,[0,.83,0]], ['Head',2,[0,.91,0]],
];
for (const [side,s] of [['Left',1],['Right',-1]]) {
  const i=joints.length;
  joints.push([side+'Shoulder',1,[s*.105,.8,0]],[side+'Elbow',i,[s*.20,.665,0]],
    [side+'Wrist',i+1,[s*.28,.525,.008]],[side+'Hand',i+2,[s*.3,.48,.018]],
    [side+'Hip',0,[s*.058,.52,0]],[side+'Knee',i+4,[s*.076,.29,.009]],
    [side+'Ankle',i+5,[s*.088,.055,0]],[side+'Toe',i+6,[s*.088,.025,.083]]);
}
export const sub=(a,b)=>a.map((v,i)=>v-b[i]);
export const add=(a,b)=>a.map((v,i)=>v+b[i]);
export const mul=(a,k)=>a.map(v=>v*k);
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
export const unit=v=>mul(v,1/(Math.hypot(...v)||1));
export const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const identity=[0,0,0,1];
const inverse=([x,y,z,w])=>[-x,-y,-z,w];
export function product(a,b) {
  return [...add(add(mul(a.slice(0,3),b[3]),mul(b.slice(0,3),a[3])),cross(a,b)),a[3]*b[3]-dot(a.slice(0,3),b)];
}
export const rotate=(q,v)=>product(product(q,[...v,0]),inverse(q)).slice(0,3);
export function aim(a,b) {
  a=unit(a);b=unit(b);
  if(Math.hypot(...b)<.5)return identity;
  const cosine=dot(a,b);
  if(cosine<-.99999)return [...unit(cross(a,Math.abs(a[0])<.8?[1,0,0]:[0,1,0])),0];
  return unit([...cross(a,b),1+cosine]);
}
function basis(up,left) {
  const pitch=aim([0,1,0],up);
  const local=rotate(inverse(pitch),left),yaw=Math.atan2(-local[2],local[0]);
  return product(pitch,[0,Math.sin(yaw/2),0,Math.cos(yaw/2)]);
}
const mid=(a,b)=>mul(add(a,b),.5);
function headOrientation(points,image){
  // A nod can move the eyes and mouth while both ears stay in place.
  if([2,5,9,10].some(i=>(image[i].visibility??1)<.35))return null;
  const eyeLine=sub(points[2],points[5]);
  const faceUp=sub(mid(points[2],points[5]),mid(points[9],points[10]));
  const left=unit(eyeLine),up=sub(faceUp,mul(left,dot(faceUp,left)));
  // Reject collapsed or collinear landmarks before constructing the frame.
  if(Math.hypot(...eyeLine)<.01||Math.hypot(...up)<.01)return null;
  return basis(up,left);
}
export function solveFrame(world,image,aspect) {
  if(world?.length!==33||image?.length!==33)return null;
  const anchors=[11,12,23,24];
  if(anchors.some(i=>(image[i].visibility??1)<.5))return null;
  const v=world.map(p=>[p.x,-p.y,-p.z]);
  if(v.some(p=>p.some(x=>!Number.isFinite(x))))return null;
  const hips=mid(v[23],v[24]), neck=mid(v[11],v[12]), head=mid(v[7],v[8]);
  const points=[hips,mid(hips,neck),neck,head];
  const confidence=[1,1,1,Math.min(image[7].visibility??1,image[8].visibility??1)];
  for(const side of [0,1])for(const n of [11,13,15,19,23,25,27,31]){
    points.push(v[n+side]);confidence.push(image[n+side].visibility??1);
  }
  const up=sub(neck,hips), globals=[],rotations=[];
  for(let i=0;i<joints.length;i++){
    const [,parent,rest]=joints[i],p=parent<0?identity:globals[parent];
    let local=identity;
    if(!p){
      // Its parent will hold the last local rotation. Without that parent
      // frame, a new world-space direction cannot be converted to local space.
      local=null;
    }else if(i===0||i===1){
      const right=i===0?sub(v[23],v[24]):sub(v[11],v[12]);
      local=product(inverse(p),basis(up,right));
    }else if(i===2){
      local=confidence[3]>.35?product(inverse(p),basis(sub(head,neck),sub(v[7],v[8]))):null;
    }else if(i===3){
      const orientation=headOrientation(v,image);
      local=orientation?product(inverse(p),orientation):null;
    }else{
      const child=joints.findIndex(j=>j[1]===i);
      if(child!==-1 && Math.min(confidence[i],confidence[child])>.35){
        local=aim(sub(joints[child][2],rest),rotate(inverse(p),sub(points[child],points[i])));
      }else if(child!==-1) local=null;
    }
    globals.push(local?product(p,local):null);rotations.push(local);
  }
  const center=mid([image[23].x*aspect,-image[23].y,0],[image[24].x*aspect,-image[24].y,0]);
  const shoulder=mid([image[11].x*aspect,-image[11].y,0],[image[12].x*aspect,-image[12].y,0]);
  return {rotations,center,torso:Math.hypot(...sub(shoulder,center))};
}
// Use the longest continuously observed section. Short occlusions hold joints.
export function makeTake(samples,preserveGaps=false){
  let best=[],section=[];
  const duration=s=>s.length?s.at(-1).time-s[0].time:0;
  for(const f of samples){
    if(section.length&&f.time-section.at(-1).time>.75){if(duration(section)>duration(best))best=section;section=[]}
    section.push(f);
  }
  if(duration(section)>duration(best))best=section;
  if(best.length<3||duration(best)<.35)throw Error('Too little tracked motion. Keep one person visible from head to feet and record again.');
  if(preserveGaps)best=samples;
  const base=best[0],scale=.28/Math.max(.06,base.torso);
  let previous=null;
  const frames=best.map(f=>{
    const alpha=previous?1-Math.exp(-16*(f.time-base.time-previous.time)):1;
    const blend=(a,b)=>add(mul(a,1-alpha),mul(b,alpha));
    const rotations=f.rotations.map((q,i)=>{
      const last=previous?.rotations[i]??identity;
      if(!q)return last;
      return unit(blend(last,dot(last,q)<0?mul(q,-1):q));
    });
    const move=mul(sub(f.center,base.center),scale);
    const frame={time:f.time-base.time,root:previous?blend(previous.root,move):move,rotations};
    previous=frame;return frame;
  });
  const issues=[];
  for(const [index,name] of [[5,'left wrist'],[13,'right wrist'],[9,'left ankle'],[17,'right ankle']]){
    let start=null;
    for(let i=0;i<=best.length;i++){
      if(i<best.length&&!best[i].rotations[index]){start??=i;continue}
      if(start!==null){const end=frames[Math.min(i,frames.length-1)].time;
        if(end-frames[start].time>.15)issues.push({joint:name,start:frames[start].time,end});
        start=null;
      }
    }
  }
  if(preserveGaps){
    for(let i=frames.length-1;i>0;i--){
      const a=frames[i-1],b=frames[i],span=b.time-a.time;
      if(span<=.75)continue;
      issues.push({joint:'full body',start:a.time,end:b.time});
      const held=[];
      for(let t=a.time+1/12;t<b.time-.02;t+=1/12)held.push({...a,time:t});
      frames.splice(i,0,...held);
    }
  }
  return {frames,dropped:samples.length-best.length,issues};
}
export function posed(frame){
  const position=[],rotation=[];
  for(let i=0;i<joints.length;i++){
    const [,parent,rest]=joints[i];
    position.push(parent<0?add(rest,frame.root):add(position[parent],rotate(rotation[parent],sub(rest,joints[parent][2]))));
    rotation.push(parent<0?frame.rotations[i]:product(rotation[parent],frame.rotations[i]));
  }
  return position;
}
