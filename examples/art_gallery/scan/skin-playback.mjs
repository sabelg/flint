import {joints,add,sub,mul,rotate,product,unit} from './rig.mjs';

// Sample the same local transforms and inverse bind translations written to the GLB.
export function skinPlayback(take,height){
  const {frames}=take,duration=frames.at(-1).time,matrices=new Float32Array(joints.length*16);
  function sample(seconds){
    const time=seconds%duration;
    let low=0,high=frames.length-1;
    while(high-low>1){
      const middle=(low+high)>>1;
      if(frames[middle].time<=time)low=middle;else high=middle;
    }
    const a=frames[low],b=frames[high],t=(time-a.time)/(b.time-a.time);
    const mix=(v,w)=>v.map((x,k)=>x+(w[k]-x)*t);
    const positions=[],rotations=[];
    for(let i=0;i<joints.length;i++){
      const [,parent,rest]=joints[i],q=a.rotations[i],r=b.rotations[i];
      const local=unit(mix(q,q.reduce((s,x,k)=>s+x*r[k],0)<0?mul(r,-1):r));
      const rotation=parent<0?local:product(rotations[parent],local);
      const pos=parent<0?add(rest,mix(a.root,b.root)):add(positions[parent],rotate(rotations[parent],sub(rest,joints[parent][2])));
      positions.push(pos);rotations.push(rotation);
      const [x,y,z,w]=rotation,translation=mul(sub(pos,rotate(rotation,rest)),height);
      matrices.set([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y),0,
        2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x),0,
        2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y),0,...translation,1],16*i);
    }
    return matrices;
  }
  return sample;
}
