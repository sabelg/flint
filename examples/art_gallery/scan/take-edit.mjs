import {joints,posed,product,unit} from './rig.mjs';

function lerp(a,b,t){return a.map((v,i)=>v+(b[i]-v)*t)}
export function mixRotation(a,b,t){
  const sign=a.reduce((sum,x,i)=>sum+x*b[i],0)<0?-1:1;
  return unit(lerp(a,b.map(v=>sign*v),t));
}
function sample(frames,time){
  let hi=frames.findIndex(f=>f.time>=time);
  if(hi<=0)return hi===0?frames[0]:frames.at(-1);
  const a=frames[hi-1],b=frames[hi],t=(time-a.time)/(b.time-a.time);
  return {root:lerp(a.root,b.root,t),rotations:a.rotations.map((r,i)=>mixRotation(r,b.rotations[i],t))};
}
export function patchTake(original,insert,start,end){
  const limit=original.frames.at(-1).time;
  if(!(start>=0&&end<=limit+.001&&end-start>=.25))throw Error('Choose at least 0.25 seconds within the original take.');
  const a=sample(original.frames,start),b=sample(original.frames,end),clip=insert.frames,dt=clip.at(-1).time;
  const frames=original.frames.map(f=>{
    if(f.time<=start||f.time>=end)return f;
    const u=(f.time-start)/(end-start),point=sample(clip,u*dt);
    const centered=point.root.map((x,k)=>x-(clip[0].root[k]*(1-u)+clip.at(-1).root[k]*u));
    const root=lerp(a.root,b.root,u).map((x,k)=>x+centered[k]);
    const weight=Math.min(1,(f.time-start)/.15,(end-f.time)/.15);
    return {...f,root:lerp(f.root,root,weight),rotations:f.rotations.map((r,i)=>mixRotation(r,point.rotations[i],weight))};
  });
  const issues=(original.issues??[]).flatMap(r=>[
    ...(r.start<start?[{...r,end:Math.min(r.end,start)}]:[]),
    ...(r.end>end?[{...r,start:Math.max(r.start,end)}]:[])]);
  for(const issue of insert.issues??[])issues.push({...issue,start:start+(end-start)*issue.start/dt,end:start+(end-start)*issue.end/dt});
  return {...original,frames,issues};
}
export function adjustTake(take,spread,ground){
  if(!spread&&!ground)return take;
  return {...take,frames:take.frames.map(f=>{
    const rotations=[...f.rotations];
    for(const [i,side] of [[4,1],[12,-1]]){
      const a=side*spread*Math.PI/360;rotations[i]=product([0,0,Math.sin(a),Math.cos(a)],rotations[i]);
    }
    const frame={...f,rotations};
    if(ground){
      const points=posed(frame);
      const support=Math.min(...[10,11,18,19].map(i=>points[i][1]-joints[i][2][1]));
      frame.root=[frame.root[0],frame.root[1]-support,frame.root[2]];
    }
    return frame;
  })};
}
