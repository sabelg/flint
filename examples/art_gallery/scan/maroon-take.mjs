import {add,aim,joints,mul,posed,product,rotate,sub,unit} from './rig.mjs';
import {packGLB} from './asset.mjs';

const names=['Pelvis','Chest','Neck','Head'];
for(const side of ['L','R'])names.push(...['UpperArm','Forearm','Hand','', 'Thigh','Shin','Foot',''].map(n=>n?n+'.'+side:''));
const identity=[0,0,0,1],zero=[0,0,0],inverse=q=>[-q[0],-q[1],-q[2],q[3]];
export function maroonRig(buffer){
  const dv=new DataView(buffer),len=dv.getUint32(12,true),doc=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,20,len)));
  const bytes=new Uint8Array(buffer,28+len,dv.getUint32(20+len,true));
  const ids=names.map(n=>n?doc.nodes.findIndex(node=>node.name===n):-1);
  if(ids.some((id,i)=>names[i]&&id<0))throw Error('Maroon’s joint map did not match the asset.');
  const parents=new Map(),order=[];
  function visit(i,p){order.push(i);parents.set(i,p);for(const child of doc.nodes[i].children??[])visit(child,i)}
  for(const root of doc.scenes[doc.scene??0].nodes)visit(root,-1);
  const rest=[],restQ=[];
  for(const i of order){
    const p=parents.get(i),pr=restQ[p]??identity,node=doc.nodes[i];
    rest[i]=add(rest[p]??zero,rotate(pr,node.translation??zero));restQ[i]=product(pr,node.rotation??identity);
  }
  const floor=Math.min(rest[ids[10]][1],rest[ids[18]][1]);
  const height=(rest[ids[3]][1]-floor)/.87;
  const source=new Map(ids.flatMap((id,i)=>id>=0?[[id,i]]:[]));
  function pose(frame,ground=false){
    const captured=posed(frame),globalHuman=[];
    joints.forEach((j,i)=>globalHuman[i]=product(globalHuman[j[1]]??identity,frame.rotations[i]));
    const world=[],positions=[],rotations=[];
    for(const i of order){
      const p=parents.get(i),parent=world[p]??identity,node=doc.nodes[i],j=source.get(i);
      positions[i]=add(positions[p]??zero,rotate(parent,node.translation??zero));
      if(j===0)positions[i]=add(positions[i],mul(frame.root,height));
      let local=node.rotation??identity;
      if(j!==undefined){
        let q=product(globalHuman[j],restQ[i]);
        // Match the captured limb direction even for characters with a different
        // bind pose; twist comes from the captured orientation.
        const child=[4,5,8,9,12,13,16,17].includes(j)?ids[j+1]:-1;
        if(child>=0){
          const predicted=rotate(globalHuman[j],sub(rest[child],rest[i]));
          q=product(aim(predicted,sub(captured[j+1],captured[j])),q);
        }
        local=unit(product(inverse(parent),q));
      }
      world[i]=product(parent,local);rotations[i]=local;
    }
    const correction=ground?floor-Math.min(positions[ids[10]][1],positions[ids[18]][1]):0;
    const delta=add(mul(frame.root,height),[0,correction,0]);
    const pelvis=add(doc.nodes[ids[0]].translation,rotate(inverse(world[parents.get(ids[0])]),delta));
    const points=ids.map((id,j)=>id>=0?positions[id]:add(positions[ids[j-1]],rotate(world[ids[j-1]],mul(sub(joints[j][2],joints[j-1][2]),height))));
    return {rotations,pelvis,points:points.map(v=>[v[0]/height,(v[1]+correction-floor)/height,v[2]/height])};
  }
  function exportTake(take,ground=false){
    const out=structuredClone(doc),chunks=[[0,bytes]];let size=(bytes.byteLength+3)&~3;
    function attribute(data,type,arity,minMax={}){
      const a=new Float32Array(data),view=out.bufferViews.push({buffer:0,byteOffset:size,byteLength:a.byteLength})-1;
      chunks.push([size,new Uint8Array(a.buffer)]);size+=a.byteLength;
      return out.accessors.push({bufferView:view,componentType:5126,type,count:data.length/arity,...minMax})-1;
    }
    const times=take.frames.map(f=>f.time),input=attribute(times,'SCALAR',1,{min:[0],max:[times.at(-1)]});
    const poses=take.frames.map(f=>pose(f,ground)),clip={name:'Acting',samplers:[],channels:[]};
    function addTrack(node,path,type,n,data){
      const output=attribute(data,type,n),sampler=clip.samplers.push({input,output,interpolation:'LINEAR'})-1;clip.channels.push({sampler,target:{node,path}});
    }
    addTrack(ids[0],'translation','VEC3',3,poses.flatMap(p=>p.pelvis));
    for(const id of source.keys()){
      let previous=null;
      const values=poses.flatMap(p=>{let q=p.rotations[id];if(previous&&q.reduce((d,x,i)=>d+x*previous[i],0)<0)q=mul(q,-1);previous=q;return q});
      addTrack(id,'rotation','VEC4',4,values);
    }
    out.animations=[clip];out.buffers[0].byteLength=size;return packGLB(out,chunks,size);
  }
  return {pose,exportTake};
}
