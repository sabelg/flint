import {packGLB} from './asset.mjs';
import {joints,add,sub,mul,unit,cross} from './rig.mjs';

export function readScan(buffer){
  const d=new DataView(buffer);
  const invalid=()=>{throw Error('Choose a static human GLB downloaded from the Flint 3D Scanner.')};
  if(buffer.byteLength<28||d.getUint32(0,true)!==0x46546c67||d.getUint32(4,true)!==2||d.getUint32(8,true)!==buffer.byteLength)invalid();
  const len=d.getUint32(12,true),offset=28+len;
  if(offset>buffer.byteLength||d.getUint32(16,true)!==0x4e4f534a||d.getUint32(offset-4,true)!==0x004e4942)invalid();
  const doc=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,20,len)));
  if(doc.asset?.generator!=='Flint Studio Scanner'||doc.nodes?.length!==1||doc.meshes?.length!==1||doc.buffers?.length!==1||doc.meshes[0].primitives?.length!==1)invalid();
  const attr=doc.accessors[doc.meshes[0].primitives[0].attributes.POSITION],view=doc.bufferViews[attr.bufferView];
  if(attr.componentType!==5126||attr.type!=='VEC3'||view.byteStride||attr.count>500000||attr.min[1]<-.001||attr.max[1]<=0)invalid();
  const bytes=new Uint8Array(buffer,offset,d.getUint32(offset-8,true));
  const points=new Float32Array(bytes.buffer,offset+(view.byteOffset??0)+(attr.byteOffset??0),attr.count*3);
  return {doc,bytes,points,height:attr.max[1]};
}

function mannequin(){
  const position=[],normal=[],indices=[],influences=[];
  function ellipse(center,axis,radius,length,joint,depth=1){
    const y=unit(axis),x=unit(cross(y,Math.abs(y[2])>.9?[0,1,0]:[0,0,1])),z=cross(x,y);
    const start=position.length/3,rows=12,cols=16;
    for(let row=0;row<=rows;row++)for(let col=0;col<=cols;col++){
      const lat=Math.PI*(row/rows-.5),angle=2*Math.PI*col/cols;
      const u=Math.cos(lat)*Math.cos(angle),v=Math.sin(lat),w=Math.cos(lat)*Math.sin(angle);
      position.push(...add(center,add(mul(x,radius*u),add(mul(y,length*v),mul(z,radius*w*depth)))));
      normal.push(...unit(add(mul(x,u/radius),add(mul(y,v/length),mul(z,w/(radius*depth))))));
      influences.push(joint);
      if(row<rows&&col<cols){
        const a=start+row*(cols+1)+col,b=a+cols+1;
        if(row>0)indices.push(a,b,a+1);
        if(row<rows-1)indices.push(a+1,b,b+1);
      }
    }
  }
  ellipse([0,.61,0],[0,1,0],.103,.15,0,.75);
  ellipse([0,.735,0],[0,1,0],.122,.11,1,.69);
  ellipse([0,.84,0],[0,1,0],.035,.053,2);
  ellipse([0,.921,0],[0,1,0],.058,.079,3,.98);
  for(let i=4;i<joints.length;i++){
    const child=joints.findIndex(j=>j[1]===i);
    if(child<0)continue;
    const a=joints[i][2],b=joints[child][2],dir=sub(b,a);
    const radii=[.034,.029,.025,0,.055,.038,.032,0];
    ellipse(mul(add(a,b),.5),dir,radii[(i-4)%8],Math.hypot(...dir)*.57,i);
  }
  return {position:new Float32Array(position),normal:new Float32Array(normal),indices:new Uint32Array(indices),influences};
}

// Smooth distance weights against each segment of the scanner's front-facing A-pose.
export function skinScan(points,height){
  const ids=new Uint16Array(points.length/3*4),weights=new Float32Array(ids.length);
  const segments=joints.flatMap((j,i)=>{
    const kids=joints.flatMap((n,k)=>n[1]===i?[k]:[]);
    const tip=i===3?[0,1,0]:j[2];
    const ends=i===0?[1]:i===1?[2]:kids;
    return (ends.length?ends.map(k=>joints[k][2]):[tip]).map(end=>{
      const delta=sub(end,j[2]),length2=delta.reduce((sum,x)=>sum+x*x,0);
      return {i,start:j[2],delta,length2};
    });
  });
  // Keep only the four nearest segments. Reusing four slots avoids allocating
  // and sorting a list of every joint for every vertex on the phone.
  const nearest=new Float64Array(4),inverseHeight=1/height;
  for(let vertex=0;vertex<points.length/3;vertex++){
    const offset=vertex*4;
    const x=points[vertex*3]*inverseHeight,y=points[vertex*3+1]*inverseHeight,z=points[vertex*3+2]*inverseHeight;
    nearest.fill(Infinity);
    for(const {i,start,delta,length2} of segments){
      const dx=x-start[0],dy=y-start[1],dz=z-start[2];
      const projection=dx*delta[0]+dy*delta[1]+dz*delta[2];
      const t=length2?Math.max(0,Math.min(1,projection/length2)):0;
      const ax=dx-t*delta[0],ay=dy-t*delta[1],az=dz-t*delta[2];
      const distance=Math.hypot(ax,ay,az);
      if(distance>=nearest[3])continue;
      let slot=3;
      while(slot>0&&distance<nearest[slot-1]){
        nearest[slot]=nearest[slot-1];ids[offset+slot]=ids[offset+slot-1];slot--;
      }
      nearest[slot]=distance;ids[offset+slot]=i;
    }
    let sum=0;
    for(let k=0;k<4;k++){nearest[k]=1/(.00009+nearest[k]*nearest[k])**2.5;sum+=nearest[k]}
    for(let k=0;k<4;k++)weights[offset+k]=nearest[k]/sum;
  }
  return [ids,weights];
}
export function actingGLB(take,scan=null,binding=null){
  const height=scan?.height??1.7;
  const doc=scan?structuredClone(scan.doc):{asset:{version:'2.0'},scene:0,scenes:[{nodes:[0]}],nodes:[{name:'Performer',mesh:0}],
    meshes:[{primitives:[{attributes:{},material:0}]}],materials:[{pbrMetallicRoughness:{baseColorFactor:[.23,.58,.44,1],metallicFactor:.08,roughnessFactor:.62}}],
    buffers:[{byteLength:0}],bufferViews:[],accessors:[]};
  const chunks=[];let size=0;
  if(scan){chunks.push([0,scan.bytes]);size=(scan.bytes.length+3)&~3}
  function put(data,type,n,componentType=5126,limits={}){
    const view=doc.bufferViews.push({buffer:0,byteOffset:size,byteLength:data.byteLength})-1;
    chunks.push([size,new Uint8Array(data.buffer,data.byteOffset,data.byteLength)]);size=(size+data.byteLength+3)&~3;
    return doc.accessors.push({bufferView:view,componentType,count:data.length/n,type,...limits})-1;
  }
  const prim=doc.meshes[0].primitives[0],attr=prim.attributes;
  let ids,weights;
  if(scan){[ids,weights]=binding??skinScan(scan.points,height)}
  else{
    const m=mannequin(),p=m.position.map(v=>v*height);
    const bounds=[0,1,2].map(k=>p.filter((_,i)=>i%3===k));
    attr.POSITION=put(p,'VEC3',3,5126,{min:bounds.map(a=>Math.min(...a)),max:bounds.map(a=>Math.max(...a))});
    attr.NORMAL=put(m.normal,'VEC3',3);prim.indices=put(m.indices,'SCALAR',1,5125);
    ids=new Uint16Array(m.influences.length*4);weights=new Float32Array(ids.length);
    m.influences.forEach((joint,i)=>{ids[4*i]=joint;weights[4*i]=1});
  }
  attr.JOINTS_0=put(ids,'VEC4',4,5123);attr.WEIGHTS_0=put(weights,'VEC4',4);
  const base=doc.nodes.length,mats=[];
  for(const [i,[name,parent,p]] of joints.entries()){
    const t=mul(parent<0?p:sub(p,joints[parent][2]),height);
    doc.nodes.push({name,translation:t});
    if(parent>=0)(doc.nodes[base+parent].children??=[]).push(base+i);
    mats.push(1,0,0,0, 0,1,0,0, 0,0,1,0, -height*p[0],-height*p[1],-height*p[2],1);
  }
  doc.scenes[0].nodes.push(base);doc.nodes[0].skin=0;
  doc.skins=[{name:'Actor',skeleton:base,joints:joints.map((_,i)=>base+i),inverseBindMatrices:put(new Float32Array(mats),'MAT4',16)}];
  const frames=take.frames,times=Float32Array.from(frames,f=>f.time);
  const input=put(times,'SCALAR',1,5126,{min:[0],max:[times.at(-1)]});
  const clip={name:'Acting',samplers:[],channels:[]};
  if(take.poseModel)clip.extras={poseModel:'MediaPipe Pose Landmarker '+take.poseModel};
  if(take.captureMode)(clip.extras??={}).captureMode=take.captureMode;
  function track(node,path,type,n,data){
    const output=put(new Float32Array(data),type,n);
    const sampler=clip.samplers.push({input,output,interpolation:'LINEAR'})-1;
    clip.channels.push({sampler,target:{node,path}});
  }
  track(base,'translation','VEC3',3,frames.flatMap(f=>mul(add(joints[0][2],f.root),height)));
  joints.forEach((_,i)=>track(base+i,'rotation','VEC4',4,frames.flatMap(f=>f.rotations[i])));
  doc.asset.generator='Flint Acting Capture';doc.animations=[clip];doc.buffers[0].byteLength=size;
  return packGLB(doc,chunks,size);
}

// Scale the complete rig as a unit, including animated translations and skin.
// Acting Capture's mannequin, Flint scans and the gallery Maroon bind mesh
// all store their rest vertices in the scene's metre-space coordinates.
export function setActorHeight(bytes,metres){
  if(metres==null)return bytes;
  if(!Number.isFinite(metres)||metres<.05||metres>10)throw Error('Enter a character height between 5 and 1,000 cm.');
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),length=view.getUint32(12,true);
  const doc=JSON.parse(new TextDecoder().decode(bytes.subarray(20,20+length)));
  let low=Infinity,high=-Infinity;
  for(const mesh of doc.meshes)for(const prim of mesh.primitives){
    const accessor=doc.accessors[prim.attributes.POSITION];
    low=Math.min(low,accessor.min[1]);high=Math.max(high,accessor.max[1]);
  }
  if(!(high>low))throw Error('Could not measure this character’s bind pose.');
  const scale=metres/(high-low),scene=doc.scenes[doc.scene??0];
  scene.nodes=[doc.nodes.push({name:'Character height',children:scene.nodes,scale:[scale,scale,scale]})-1];
  const bin=bytes.subarray(28+length);
  return packGLB(doc,[[0,bin]],bin.length);
}
