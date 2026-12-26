// Build immutable world-space index ranges and the gallery's actual LOD selections.
// The independent reference projects all eight AABB corners in double precision.
import {execFileSync} from 'node:child_process';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {inflateSync} from 'node:zlib';
import {createPlanner,decodePage,drawTable,weldPage} from '../../scene_stream/scene.mjs';
import {layout} from '../../scene_stream/renderer.mjs';
import {cameraPath} from '../cameras.mjs';
import {gpuDraws,gpuCamera} from '../../scene_stream/gpu.mjs';

const [src,out,chunk='128']=process.argv.slice(2),size=Number(chunk);
if(!src||!out||!Number.isSafeInteger(size)||size<1)throw Error('Expected packed directory, output directory and optional triangle count');
mkdirSync(out,{recursive:true});
const paths=JSON.parse(execFileSync('python3',[new URL('../paths.py',import.meta.url).pathname]));
const gallery=JSON.parse(readFileSync(new URL('../artworks.json',import.meta.url)));
const manifest={size,paths:Object.keys(paths),scenes:[]};
function bounds({pos,index},table,b,start,end){
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
  for(let j=start;j<end;j++){
    const k=index[j]*3,x=pos[k]/65535,y=pos[k+1]/65535,z=pos[k+2]/65535;
    for(let a=0;a<3;a++){
      const t=b+a*4,p=table[t]*x,q=table[t+1]*y,r=table[t+2]*z,s=table[t+3];
      const w=p+q+r+s;
      // Enclose normalized attribute conversion, world transform and f32 storage.
      const e=2e-6*(1+Math.abs(p)+Math.abs(q)+Math.abs(r)+Math.abs(s));
      lo[a]=Math.min(lo[a],w-e);hi[a]=Math.max(hi[a],w+e);
    }
  }
  return Float32Array.from([...lo,...hi]);
}
function intersects(box,v){
  let flags=63;
  for(let k=0;k<8&&flags;k++){
    const x=box[k&1?3:0],y=box[k&2?4:1],z=box[k&4?5:2];
    const X=v[0]*x+v[4]*y+v[8]*z+v[12],Y=v[1]*x+v[5]*y+v[9]*z+v[13];
    const Z=v[2]*x+v[6]*y+v[10]*z+v[14],W=v[3]*x+v[7]*y+v[11]*z+v[15];
    flags&=(X< -W?1:0)|(X>W?2:0)|(Y< -W?4:0)|(Y>W?8:0)|(Z< -W?16:0)|(Z>W?32:0);
  }
  return flags===0;
}
for(const [name,draws] of Object.entries(gallery)){
  const scene=JSON.parse(readFileSync(join(src,name.replaceAll('/','_')+'.scene.json'))),cache=new Map();
  if(scene.draws.length!==draws)throw Error(name);
  scene.pages=scene.meshes.flatMap(m=>[m.base,m.fine]).map(desc=>{
    if(!desc)return null;
    if(!cache.has(desc.url))cache.set(desc.url,inflateSync(readFileSync(join(src,desc.url))));
    const start=desc.offset||0;
    return decodePage(cache.get(desc.url).subarray(start,start+desc.bytes),desc);
  });
  const t=drawTable(scene),geometry=layout(scene),{pages}=geometry,plan=createPlanner(scene),ranges=[];
  const vertices=new Float32Array(geometry.vertices*3),indicesGPU=new Uint32Array(geometry.indices);
  scene.pages.forEach((page,i)=>{
    if(!page)return;
    const {vertex,first}=pages[i],{pos,index}=weldPage(page);
    for(let k=0;k<pos.length;k++)vertices[3*vertex+k]=pos[k]/65535;
    for(let k=0;k<index.length;k++)indicesGPU[first+k]=vertex+index[k];
  });
  for(let i=0;i<draws;i++)for(let level=2*scene.draws[i].mesh;level<2*scene.draws[i].mesh+2;level++){
    const page=scene.pages[level];
    if(!page)continue;
    const {first,count}=pages[level];
    for(let j=0;j<count;j+=3*size){
      const end=Math.min(count,j+3*size);
      ranges.push({box:bounds(page,t,36*i,j,end),draw:i,tag:level+1,first:first+j,end:first+end});
    }
  }
  const n=ranges.length,views=Object.values(paths).flat().length;
  const records=new Uint32Array(n*10),f=new Float32Array(records.buffer);
  ranges.forEach(({box,draw,tag,first,end},i)=>{
    for(let k=0;k<6;k++)f[k*n+i]=box[k];
    records[6*n+i]=draw;records[7*n+i]=tag;records[8*n+i]=first;records[9*n+i]=end;
  });
  const rows=new Uint32Array(views*(24+draws)),planes=new Float32Array(rows.buffer);
  const oracle=new Uint8Array(views*n),stats=[];
  const projection=new Float32Array(16*views),baseline=new Uint32Array((1+5*draws)*views);
  const cameras=new Float32Array(32*views);
  let j=0;
  for(const [path,offsets] of Object.entries(paths)){
    let triangles=0,visible=0;
    for(const eye of cameraPath(scene,path,offsets)){
      const frame=plan(eye,450,eye.camera),v=frame.vp,b=j*(24+draws);
      projection.set(v,j*16);
      gpuCamera(eye,eye.camera,450,2,cameras.subarray(32*j,32*j+32));
      const at=j*(1+5*draws);
      baseline[at]=frame.visible;
      for(let k=0;k<frame.visible;k++){
        const id=frame.order[k],page=pages[frame.levels[id]];
        baseline.set([page.count,1,page.first,0,id],at+1+5*k);
      }
      for(let i=0;i<6;i++)for(let k=0;k<4;k++)
        planes[b+4*i+k]=v[4*k+3]+(i&1?1:-1)*v[4*k+(i>>1)];
      for(let i=0;i<draws;i++)rows[b+24+i]=frame.levels[i]+1;
      let indices=0;
      for(let i=0;i<n;i++){
        const r=ranges[i];
        if(rows[b+24+r.draw]!==r.tag)continue;
        indices+=r.end-r.first;
        oracle[j*n+i]=intersects(r.box,v)?2:1;
      }
      if(indices!==frame.triangles*3)throw Error('LOD mismatch');
      triangles+=frame.triangles;visible+=frame.visible;j++;
    }
    stats.push({path,triangles,visible});
  }
  const id=manifest.scenes.length;
  manifest.scenes.push({id,name,draws,ranges:n,views,stats});
  const bytes=a=>Buffer.from(a.buffer,a.byteOffset,a.byteLength);
  writeFileSync(join(out,id+'.plan'),Buffer.concat([gpuDraws(scene),cameras].map(bytes)));
  writeFileSync(join(out,id+'.bin'),Buffer.concat([new Uint32Array([n,draws,views]),records,rows,oracle].map(bytes)));
  writeFileSync(join(out,id+'.mesh'),Buffer.concat([new Uint32Array([geometry.vertices,geometry.indices]),
    vertices,t,indicesGPU,projection,baseline].map(bytes)));
}
writeFileSync(join(out,'manifest.json'),JSON.stringify(manifest,null,2)+'\n');
console.log('Packed',manifest.scenes.length,'scenes with',manifest.scenes.reduce((s,x)=>s+x.ranges,0),'ranges');
