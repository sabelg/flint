// Import a self-contained glTF 2.0 binary without fetching sidecar resources.
// Geometry, scene graphs and animation samples stay local to this viewer.
function parseFlintGLB(buffer, decodeAccessor=null) {
  const view=new DataView(buffer);
  if(buffer.byteLength<28 || view.getUint32(0,true)!==0x46546c67 ||
      view.getUint32(4,true)!==2 || view.getUint32(8,true)!==buffer.byteLength)
    throw Error("Choose a complete glTF 2.0 binary (.glb)");
  let doc,bin;
  for(let p=12;p<buffer.byteLength;){
    const size=view.getUint32(p,true),tag=view.getUint32(p+4,true);p+=8;
    if(size%4 || size>buffer.byteLength-p)throw Error("Invalid GLB chunk length");
    const bytes=new Uint8Array(buffer,p,size);
    if(tag===0x4e4f534a) doc=JSON.parse(new TextDecoder().decode(bytes));
    if(tag===0x004e4942) bin=bytes;
    p+=size;
  }
  if(doc?.asset?.version!=="2.0" || !bin || !doc.buffers?.length || doc.buffers.some(b=>b.uri) || (doc.buffers.length>1 && !doc.extensionsRequired?.includes("EXT_meshopt_compression")) ||
      doc.buffers[0].byteLength>bin.length)throw Error("The GLB must contain its mesh data");
  const supported=new Set(["KHR_materials_clearcoat","KHR_materials_specular","KHR_materials_sheen","KHR_mesh_quantization","EXT_texture_webp","EXT_meshopt_compression"]);
  for(const extension of doc.extensionsRequired||[]) if(!supported.has(extension))
    throw Error("Unsupported required GLB extension: "+extension);
  const cache=new Map(),widths={SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT4:16};
  const formats={5120:[1,"getInt8",127],5121:[1,"getUint8",255],5122:[2,"getInt16",32767],
    5123:[2,"getUint16",65535],5125:[4,"getUint32",4294967295],5126:[4,"getFloat32",1]};
  const decodedViews=new Map();
  function bytesAt(id){
    const v=doc.bufferViews?.[id],offset=v?.byteOffset??0;
    const codec=v?.extensions?.EXT_meshopt_compression;
    if(codec){
      if(decodedViews.has(id))return decodedViews.get(id);
      const {count,byteStride:stride,mode,filter="NONE",byteOffset:start=0,byteLength}=codec;
      const validFilter=filter==="NONE" || (mode==="ATTRIBUTES" && (
        filter==="EXPONENTIAL" || (filter==="OCTAHEDRAL" && (stride===4 || stride===8)) ||
        (filter==="QUATERNION" && stride===8)));
      const attribute=mode==="ATTRIBUTES",index=mode==="TRIANGLES" || mode==="INDICES";
      if(!Number.isSafeInteger(count)||count<=0 || !Number.isSafeInteger(stride)||!validFilter ||
         !(attribute ? stride>=4 && stride<=256 && stride%4===0 : index && (stride===2 || stride===4)) ||
         (mode==="TRIANGLES" && count%3!==0) || codec.buffer!==0 ||
         !Number.isSafeInteger(start)||start<0||!Number.isSafeInteger(byteLength)||byteLength<=0||
         start+byteLength>doc.buffers[0].byteLength || count*stride!==v.byteLength ||
         (v.byteStride!==undefined && stride!==v.byteStride) || !doc.buffers[v.buffer] ||
         !Number.isSafeInteger(offset)||offset<0||offset+v.byteLength>doc.buffers[v.buffer].byteLength)
        throw Error("Invalid EXT_meshopt_compression buffer view");
      allocated+=v.byteLength;
      if(allocated>192*1024*1024)throw Error("Decoded GLB exceeds the memory budget");
      const decoded=new Uint8Array(v.byteLength);
      flintMeshoptDecoder(decoded,count,stride,bin.subarray(start,start+byteLength),mode,filter);
      decodedViews.set(id,decoded);return decoded;
    }
    if(!v || v.buffer!==0 || !Number.isSafeInteger(offset) || offset<0 ||
       !Number.isSafeInteger(v.byteLength) || v.byteLength<0 || offset+v.byteLength>doc.buffers[0].byteLength)
      throw Error("Invalid GLB buffer view");
    return bin.subarray(offset,offset+v.byteLength);
  }
  let allocated=0;
  function data(id,type){
    const a=doc.accessors?.[id],n=widths[type],fmt=formats[a?.componentType];
    if(!a || !n || a.type!==type || !fmt || !Number.isSafeInteger(a.count) || a.count<1)
      throw Error("Invalid "+type+" accessor "+id);
    if(cache.has(id))return cache.get(id);
    allocated+=n*a.count*4;
    if(allocated>192*1024*1024)throw Error("Decoded GLB exceeds the model memory budget");
    const out=type==="SCALAR" && a.componentType===5125 ? new Uint32Array(n*a.count) : new Float32Array(n*a.count);
    function read(viewId,offset,count,stride,f,w,put,normalize=false){
      const b=bytesAt(viewId),v=new DataView(b.buffer,b.byteOffset,b.byteLength);
      if(!Number.isSafeInteger(offset) || offset<0 || !Number.isSafeInteger(stride) || stride<w*f[0] ||
         offset+(count-1)*stride+w*f[0]>b.length)throw Error("GLB accessor exceeds its buffer view");
      for(let k=0;k<count;k++)for(let j=0;j<w;j++){
        const raw=v[f[1]](offset+k*stride+j*f[0],true);
        if(!Number.isFinite(raw))throw Error("Non-finite GLB data");
        put(k,j,normalize?Math.max(-1,raw/f[2]):raw);
      }
    }
    if(decodeAccessor && a.bufferView!==undefined) {
      decodeAccessor(bytesAt(a.bufferView), a.byteOffset??0, doc.bufferViews[a.bufferView]?.byteStride??n*fmt[0], a, n, out);
    } else if(a.bufferView!==undefined)read(a.bufferView,a.byteOffset??0,a.count,
      doc.bufferViews[a.bufferView]?.byteStride??n*fmt[0],fmt,n,(k,j,x)=>out[k*n+j]=x,a.normalized);
    if(a.sparse){
      const s=a.sparse,ix=s.indices,ifmt=formats[ix.componentType];
      if(!Number.isInteger(s.count)||s.count<1||s.count>a.count||![5121,5123,5125].includes(ix.componentType))
        throw Error("Invalid sparse GLB accessor");
      const ids=new Uint32Array(s.count);
      read(ix.bufferView,ix.byteOffset??0,s.count,ifmt[0],ifmt,1,(k,j,x)=>{
        if(x>=a.count || (k && x<=ids[k-1]))throw Error("Invalid sparse GLB index");
        ids[k]=x;
      });
      read(s.values.bufferView,s.values.byteOffset??0,s.count,n*fmt[0],fmt,n,(k,j,x)=>out[ids[k]*n+j]=x,a.normalized);
    }
    cache.set(id,out);return out;
  }
  return {doc,data,bytesAt};
}

function flintModelMatrix(t=[0,0,0],q=[0,0,0,1],s=[1,1,1]){
  const [x,y,z,w]=q;
  return [(1-2*(y*y+z*z))*s[0],2*(x*y+z*w)*s[0],2*(x*z-y*w)*s[0],0,
    2*(x*y-z*w)*s[1],(1-2*(x*x+z*z))*s[1],2*(y*z+x*w)*s[1],0,
    2*(x*z+y*w)*s[2],2*(y*z-x*w)*s[2],(1-2*(x*x+y*y))*s[2],0,...t,1];
}
function flintModelProduct(a,b,out=new Float32Array(16)){
  for(let c=0;c<4;c++)for(let r=0;r<4;r++)out[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];
  return out;
}

function flintModelQuatProduct(a,b){
  return [a[3]*b[0]+a[0]*b[3]+a[1]*b[2]-a[2]*b[1],
    a[3]*b[1]-a[0]*b[2]+a[1]*b[3]+a[2]*b[0],
    a[3]*b[2]+a[0]*b[3]-a[1]*b[0]+a[2]*b[3],
    a[3]*b[3]-a[0]*b[0]-a[1]*b[1]-a[2]*b[2]];
}

function flintModelGraph({doc,data}){
  const nodes=doc.nodes||[],parents=new Int32Array(nodes.length).fill(-1);
  for(const [i,node] of nodes.entries())for(const c of node.children||[]){
    if(!nodes[c]||parents[c]!==-1)throw Error("Invalid GLB node hierarchy");parents[c]=i;
  }
  const roots=doc.scenes?.[doc.scene??0]?.nodes??nodes.map((n,i)=>i).filter(i=>parents[i]===-1);
  const order=[],seen=new Set();
  function visit(i,depth){
    if(!nodes[i]||seen.has(i)||depth>256)throw Error("Invalid GLB scene hierarchy");
    seen.add(i);order.push(i);for(const c of nodes[i].children||[])visit(c,depth+1);
  }
  for(const root of roots)visit(root,0);
  const clips=(doc.animations||[]).map((clip,i)=>{
    let duration=0;
    const tracks=clip.channels.map(({sampler,target})=>{
      const s=clip.samplers[sampler],path=target.path,node=nodes[target.node];
      if(!node || !s)throw Error("Invalid GLB animation channel");
      const type={translation:"VEC3",rotation:"VEC4",scale:"VEC3",weights:"SCALAR"}[path];
      const times=data(s.input,"SCALAR"),values=data(s.output,type),mode=s.interpolation||"LINEAR";
      const factor=mode==="CUBICSPLINE"?3:1,width=values.length/(factor*times.length);
      if(!["LINEAR","STEP","CUBICSPLINE"].includes(mode)||!Number.isInteger(width)||width<1 ||
          (path!=="weights" && width!==(path==="rotation"?4:3)))throw Error("Invalid GLB animation samples");
      for(let k=1;k<times.length;k++)if(times[k]<=times[k-1])throw Error("Unordered GLB keyframes");
      duration=Math.max(duration,times.at(-1));return {node:target.node,path,times,values,mode,width,factor};
    });
    return {name:clip.name||"Clip "+(i+1),tracks,duration};
  });
  function sample(track,t){
    const {times,values,mode,width,factor,path}=track;
    let lo=0,hi=times.length-1;
    while(lo+1<hi){const mid=(lo+hi)>>1;if(times[mid]<=t)lo=mid;else hi=mid}
    if(t>=times[hi])lo=hi;
    const dt=times[hi]-times[lo],u=dt?Math.max(0,Math.min(1,(t-times[lo])/dt)):0;
    const a=(lo*factor+(factor===3?1:0))*width,b=(hi*factor+(factor===3?1:0))*width;
    let wa=1-u,wb=u;
    if(mode==="STEP"){wa=1;wb=0}
    if(mode==="LINEAR" && path==="rotation"){
      let dot=0;for(let k=0;k<4;k++)dot+=values[a+k]*values[b+k];
      const sign=dot<0?-1:1,theta=Math.acos(Math.min(1,Math.abs(dot)));
      if(theta>.0001){wa=Math.sin((1-u)*theta)/Math.sin(theta);wb=Math.sin(u*theta)/Math.sin(theta)}
      wb*=sign;
    }
    const out=new Float32Array(width);
    for(let k=0;k<width;k++){
      if(factor===3){
        const uu=u*u,uuu=uu*u;
        out[k]=(2*uuu-3*uu+1)*values[a+k]+(uuu-2*uu+u)*dt*values[a+width+k]+
          (-2*uuu+3*uu)*values[b+k]+(uuu-uu)*dt*values[b-width+k];
      } else out[k]=wa*values[a+k]+wb*values[b+k];
    }
    if(path==="rotation"){const length=Math.hypot(...out)||1;for(let k=0;k<4;k++)out[k]/=length}
    return out;
  }
  function pose(clip,t,layers=[],nodeRotations=new Map()){
    const world=[],local=nodes.map(n=>({...n}));
    for(const track of clip?.tracks||[])local[track.node][track.path]=sample(track,t);
    for(const layer of layers) for(const track of layer.clip.tracks) local[track.node][track.path]=sample(track,layer.time);
    for(const [index,relative] of nodeRotations){
      const n=local[index];if(!n||n.matrix)throw Error("Node cannot be articulated with a TRS pivot");
      n.rotation=flintModelQuatProduct(n.rotation||[0,0,0,1],relative);
    }
    for(const i of order){
      const n=local[i],m=n.matrix||flintModelMatrix(n.translation,n.rotation,n.scale);
      if(m.length!==16 || !m.every(Number.isFinite))throw Error("Invalid GLB node transform");
      world[i]=world[parents[i]]?flintModelProduct(world[parents[i]],m):m;
    }
    return {world,local};
  }
  return {order,clips,pose,parents};
}
