import {validateScene,orderedColumns} from './format.mjs';

// A page is immutable after decode. Composite scenes can share content URLs.
const arrays={Uint8Array,Int8Array,Uint16Array,Int16Array,Uint32Array};
export function decodePage(raw,{layout,bytes}) {
  if(raw.byteLength!==bytes) throw Error('Page length mismatch');
  let p=0;
  const out={};
  for(const key of orderedColumns(layout)){
    const [name,n]=layout[key];
    const Type=arrays[name],width=Type?.BYTES_PER_ELEMENT;
    if(!width||!Number.isSafeInteger(n)||n<0||n*width>bytes-p)throw Error('Bad column');
    const a=out[key]=new Type(n);
    for(let byte=0;byte<width;byte++)
      for(let i=0;i<n;i++)a[i]|=raw[p++]<<(byte*8);
    const stride=key==='index'?1:key==='uvs'?2:key==='color'||key==='rgba'?4:3;
    for(let i=stride;i<n;i++)a[i]+=a[i-stride];
  }
  if(p!==bytes)throw Error('Trailing page data');
  if(out.pos){
    const n=out.pos.length/3;
    if(out.normal?.length!==n*3||out.color?.length!==n*4||out.uvs?.length!==n*2||
      !out.index||out.index.length%3||out.index.some(i=>i>=n))throw Error('Invalid mesh page');
  }
  return out;
}

// Only for immutable decoded mesh pages. The snapshot shader consumes the
// full vertex tuple and never uses gl_VertexID. Keep the original ranges and
// triangle order so a streamed page still fits its reserved GPU slot.
const weldedPages=new WeakMap();
export function weldPage(page){
  const cached=weldedPages.get(page);
  if(cached)return cached;
  const {pos,normal,color,uvs,index}=page;
  // Position hashes are only candidates. Bound scratch to 4 MiB and keep
  // the original vertex on excessive collisions (including dense UV seams).
  const capacity=2**Math.min(20,Math.ceil(Math.log2(Math.max(2,2*Math.min(pos.length/3,index.length)))));
  const slots=new Uint32Array(capacity),mask=capacity-1;
  let remapped;
  for(let i=0;i<index.length;i++){
    const id=index[i],a=3*id;
    const hash=Math.imul(pos[a],73856093)^Math.imul(pos[a+1],19349663)^Math.imul(pos[a+2],83492791);
    let slot=(hash^(hash>>>16))&mask;
    for(let probe=0;probe<8;probe++,slot=(slot+1)&mask){
      const other=slots[slot]-1;
      if(other===id)break;
      if(other<0){slots[slot]=id+1;break;}
      const b=3*other,c=4*id,d=4*other;
      if(pos[a]!==pos[b]||pos[a+1]!==pos[b+1]||pos[a+2]!==pos[b+2]||
         normal[a]!==normal[b]||normal[a+1]!==normal[b+1]||normal[a+2]!==normal[b+2]||
         color[c]!==color[d]||color[c+1]!==color[d+1]||color[c+2]!==color[d+2]||color[c+3]!==color[d+3]||
         uvs[2*id]!==uvs[2*other]||uvs[2*id+1]!==uvs[2*other+1])continue;
      if(!remapped)remapped=index.slice();
      remapped[i]=other;
      break;
    }
  }
  const result=remapped?{...page,index:remapped}:page;
  weldedPages.set(page,result);
  if(remapped)weldedPages.set(result,result);
  return result;
}

async function parallel(jobs,limit=6) {
  let cursor=0;
  await Promise.all(Array.from({length:Math.min(limit,jobs.length)},async()=>{
    while(cursor<jobs.length)await jobs[cursor++]();
  }));
}

async function inflate(response,size){
  const reader=response.body.pipeThrough(new DecompressionStream('deflate')).getReader();
  const data=new Uint8Array(size);
  let pos=0;
  while(true){
    const {done,value}=await reader.read();
    if(done)break;
    if(pos+value.length>size){await reader.cancel();throw Error('Oversized page');}
    data.set(value,pos);pos+=value.length;
  }
  if(pos!==size)throw Error('Truncated page');
  return data;
}

export async function loadScene(url,{signal,fetcher=fetch,visibleFirst=true,cacheBytes=16*1024*1024}={}) {
  const res=await fetcher(url,{signal});
  if(!res.ok)throw Error('Scene HTTP '+res.status);
  const scene=validateScene(await (/\.deflate$/.test(new URL(res.url||url,globalThis.location?.href).pathname)
    ? new Response(res.body.pipeThrough(new DecompressionStream('deflate'))).json() : res.json()));
  const packets=new Map(),inflight=new Map(),active=new Map();
  if(!Number.isSafeInteger(cacheBytes)||cacheBytes<0)throw Error('Invalid cache size');
  scene.cacheBytes=0;
  async function packet(desc){
    const key=desc.url;
    if(packets.has(key)){
      const bytes=packets.get(key);
      packets.delete(key);packets.set(key,bytes);
      return bytes;
    }
    if(!inflight.has(key)){
      const promise=(async()=>{
        const response=await fetcher(new URL(key,res.url||url),{signal});
        if(!response.ok)throw Error('Page HTTP '+response.status);
        const bytes=await inflate(response,desc.bundleBytes??desc.bytes);
        // Retain reusable bundles only. Decoded mesh pages have their own
        // residency and can be dropped without keeping an extra full copy.
        if(desc.bundleBytes>desc.bytes&&bytes.length<=cacheBytes){
          while(packets.size&&scene.cacheBytes+bytes.length>cacheBytes){
            const oldest=packets.keys().next().value;
            scene.cacheBytes-=packets.get(oldest).length;packets.delete(oldest);
          }
          packets.set(key,bytes);scene.cacheBytes+=bytes.length;
        }
        return bytes;
      })();
      inflight.set(key,promise.finally(()=>inflight.delete(key)));
    }
    return inflight.get(key);
  }
  async function page(desc){
    const data=await packet(desc),start=desc.offset??0;
    return decodePage(data.subarray(start,start+desc.bytes),desc);
  }
  scene.pages=[];scene.revision=0;
  scene.loadedLayers=new Uint8Array(scene.layers.length+1);
  scene.loadedLayers[0]=1;
  const layerBytes=4*scene.textureSize**2;
  if(layerBytes*(1+scene.layers.length)>536870912)throw Error('Bad atlas size');
  if(scene.layers.length){
    scene.atlas=new Uint8Array((scene.layers.length+1)*layerBytes);
    scene.atlas.fill(255);
  }
  async function acquire(id,desc,put){
    if(active.has(id)){await active.get(id);return false;}
    const pending=page(desc).then(value=>{put(value);scene.revision++;});
    active.set(id,pending);
    try{await pending;return true;}finally{active.delete(id);}
  }
  scene.ensure=async id=>{
    const m=scene.meshes[id>>1],desc=id&1?m.fine:m.base;
    if(!desc||scene.pages[id])return false;
    return acquire(id,desc,v=>{scene.pages[id]=v;});
  };
  scene.refine=i=>scene.ensure(i*2+1);
  scene.release=id=>{
    if(scene.pages[id]){delete scene.pages[id];scene.revision++;}
  };
  scene.layer=async i=>{
    if(scene.loadedLayers[i])return false;
    return acquire(-i,scene.layers[i-1],v=>{
      scene.atlas.set(v.rgba,i*layerBytes);scene.loadedLayers[i]=1;
    });
  };
  const initial=visibleFirst?createPlanner(scene)(scene.view.eye,1).levels:null;
  const jobs=[],needed=new Set(),layers=new Set();
  for(let j=0;j<scene.draws.length;j++){
    if(initial&&initial[j]<0)continue;
    const draw=scene.draws[j];
    needed.add(draw.mesh);if(draw.layer)layers.add(draw.layer);
  }
  for(const i of needed)jobs.push(()=>scene.ensure(i*2));
  for(const i of layers)jobs.push(()=>scene.layer(i));
  await parallel(jobs);
  scene.preload=async()=>{
    const all=[];
    scene.meshes.forEach((m,i)=>{
      all.push(()=>scene.ensure(2*i));if(m.fine)all.push(()=>scene.refine(i));
    });
    scene.layers.forEach((_,i)=>all.push(()=>scene.layer(i+1)));
    await parallel(all);
  };
  return scene;
}

export function viewProjection(view,eye,out=new Float32Array(16)) {
  const {right,up,forward,aspect,halfHeight,slope,far}=view;
  const parallel=halfHeight>0, near=.01,sy=1/(parallel?halfHeight:slope);
  const z=parallel?2/far:(far+near)/(far-near);
  for(let i=0;i<3;i++){
    out[4*i]=right[i]*sy/aspect;out[4*i+1]=up[i]*sy;
    out[4*i+2]=forward[i]*z;out[4*i+3]=parallel?0:forward[i];
  }
  for(let k=0;k<4;k++)out[12+k]=-(out[k]*eye[0]+out[k+4]*eye[1]+out[k+8]*eye[2]);
  out[14]-=parallel?1:2*far*near/(far-near);
  if(parallel)out[15]=1;
  return out;
}

// The display list is immutable. Keep the transformed centers and three
// half-axes adjacent. Only compute support for planes reached by each box.
export function createPlanner(scene,{pixelError=2,cachePlans=true,frontToBack=false,depthBits=24}={}){
  const {draws,meshes}=scene,n=draws.length;
  const data=new Float64Array(13*n),meshIds=new Int32Array(n);
  const sort=frontToBack&&n>1&&depthBits>=16;
  const order=new Int32Array(n),starts=new Float64Array(sort?n:0),magnitude=new Float64Array(sort?n:0);
  const quantum=2/(2**Math.min(24,depthBits)-1);
  for(let j=0;j<n;j++){
    const d=draws[j],b=13*j,m=d.matrix,{lo,span,error}=meshes[d.mesh];
    meshIds[j]=d.mesh;
    for(let k=0;k<3;k++){
      data[b+k]=m[k+12];
      if(sort)magnitude[j]+=Math.abs(m[k+12]);
      for(let l=0;l<3;l++){
        data[b+k]+=m[4*l+k]*(lo[l]+span[l]*.5);
        data[b+3+3*l+k]=m[4*l+k]*span[l]*.5;
        if(sort)magnitude[j]+=Math.abs(m[4*l+k])*(Math.abs(lo[l])+span[l]);
      }
    }
    data[b+12]=error*Math.hypot(m[0],m[1],m[2],m[4],m[5],m[6],m[8],m[9],m[10]);
  }
  const levels=new Int32Array(n),wanted=new Float64Array(meshes.length),vp=new Float32Array(16);
  const planes=new Float64Array(24),radii=new Float64Array(5*n),stamps=new Float64Array(5*n);
  const key=new Float64Array(13);
  let epoch=0,ex,ey,ez,lastHeight,lastRevision;
  function project(v){
    const {right,up,forward,aspect,halfHeight,slope,far}=v;
    let changed=!epoch;
    for(let i=0;i<3;i++){
      if(key[i]!==forward[i]||key[i+3]!==right[i]||key[i+6]!==up[i])changed=true;
    }
    if(!changed&&key[9]===aspect&&key[10]===halfHeight&&key[11]===slope&&key[12]===far)return false;
    key.set(forward);key.set(right,3);key.set(up,6);
    key[9]=aspect;key[10]=halfHeight;key[11]=slope;key[12]=far;
    epoch++;
    const ortho=halfHeight>0;
    for(let k=0;k<3;k++){
      planes[k]=forward[k];planes[4+k]=-forward[k];
      const y=ortho?0:forward[k]*slope,x=y*aspect;
      planes[8+k]=x-right[k];planes[12+k]=x+right[k];
      planes[16+k]=y-up[k];planes[20+k]=y+up[k];
    }
    planes[3]=ortho?0:-.01;planes[7]=far;
    planes[11]=planes[15]=ortho?halfHeight*aspect:0;
    planes[19]=planes[23]=ortho?halfHeight:0;
    return true;
  }
  const result={levels,wanted,vp,order,visible:0,coarse:0,triangles:0,version:0};
  return function plan(eye,height,view=scene.view){
    const changed=project(view);
    if(cachePlans&&!changed&&height===lastHeight&&ex===eye[0]&&ey===eye[1]&&ez===eye[2]&&
       lastRevision===scene.revision)return result;
    ex=eye[0];ey=eye[1];ez=eye[2];lastHeight=height;lastRevision=scene.revision;
    viewProjection(view,eye,vp);wanted.fill(0);result.version++;
    result.visible=result.coarse=result.triangles=0;
    const eyeSize=Math.abs(ex)+Math.abs(ey)+Math.abs(ez);
    const s=height/(2*(view.halfHeight>0?view.halfHeight:view.slope));
    outer:for(let j=0,b=0;j<n;j++,b+=13){
      const x=data[b]-ex,y=data[b+1]-ey,z=data[b+2]-ez;
      let depth=0;
      for(let i=0;i<6;i++){
        const p=4*i,a=planes[p],c=planes[p+1],d=planes[p+2],off=planes[p+3];
        const slot=5*j+(i<2?0:i-1);
        if(stamps[slot]!==epoch){
          radii[slot]=Math.abs(data[b+3]*a+data[b+4]*c+data[b+5]*d)
            +Math.abs(data[b+6]*a+data[b+7]*c+data[b+8]*d)
            +Math.abs(data[b+9]*a+data[b+10]*c+data[b+11]*d);
          stamps[slot]=epoch;
        }
        const r=radii[slot],u=a*x,v=c*y,w=d*z,dist=u+v+w;
        if(!i)depth=dist-r;
        if(dist+off+r<-(.0001+1e-6*(Math.abs(u)+Math.abs(v)+Math.abs(w)+Math.abs(off)+r))){
          levels[j]=-1;continue outer;
        }
      }
      const id=meshIds[j],mesh=meshes[id];
      let level=id*2;
      if(mesh.fine){
        const pixels=s*data[b+12]/(view.halfHeight>0?1:Math.max(.01,depth));
        if(pixels>pixelError||pixelError===0){
          if(scene.pages[level+1])level++;
          wanted[id]=Math.max(wanted[id],pixels,1);
        }
        if(!(level&1))result.coarse++;
      }
      levels[j]=level;
      let at=result.visible++;
      if(sort){
        // Only swap opaque neighbors with strictly separated depth intervals.
        // The perspective window depth is A - B/d with B >= near. Using
        // near instead of B underestimates the gap. Pad for depth quantization
        // and float shader roundoff, including large world-space translations.
        const farDepth=depth+2*radii[5*j],ortho=view.halfHeight>0;
        const denom=ortho?view.far:Math.max(.01,depth);
        const pad=quantum+4e-6*(1+(magnitude[j]+eyeSize)/denom);
        const start=(ortho?depth/view.far:-.01/denom)-pad;
        const end=(ortho?farDepth/view.far:-.01/Math.max(.01,farDepth))+pad;
        // Limit insertion distance so reverse-sorted input stays linear.
        const stop=Math.max(0,at-8);
        while(at>stop&&end<starts[order[at-1]]){
          order[at]=order[at-1];at--;
        }
        starts[j]=start;
      }
      order[at]=j;
      result.triangles+=(level&1?mesh.fine:mesh.base).layout.index[1]/3;
    }
    return result;
  };
}

// Fixed-size table per draw. Each row encodes an affine dequantization,
// inverse-transpose normal transform, material tint, emission and UV scaling.
export function drawTable(scene){
  const data=new Float32Array(scene.draws.length*36);
  scene.draws.forEach((d,i)=>{
    const {lo,span,uvMax}=scene.meshes[d.mesh],a=d.matrix,b=i*36;
    const det=a[0]*(a[5]*a[10]-a[6]*a[9])-a[4]*(a[1]*a[10]-a[2]*a[9])+a[8]*(a[1]*a[6]-a[2]*a[5]);
    for(let k=0;k<3;k++){
      const u=(k+1)%3,v=(k+2)%3;
      for(let j=0;j<3;j++){
        const r=4*((j+1)%3),s=4*((j+2)%3);
        data[b+4*k+j]=a[4*j+k]*span[j];
        data[b+12+4*k+j]=(a[r+u]*a[s+v]-a[r+v]*a[s+u])*(det<0?-1:1);
      }
      data[b+4*k+3]=lo.reduce((t,x,j)=>t+x*a[4*j+k],a[k+12]);
    }
    data.set(d.color,b+24);data[b+27]=d.layer;data.set(d.emission,b+28);
    data[b+32]=uvMax[0]*d.uvScale[0];data[b+33]=uvMax[1]*d.uvScale[1];
  });
  return data;
}
