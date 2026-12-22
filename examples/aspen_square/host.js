'use strict';
const $=id=>document.getElementById(id);
let canvas=$('view');
const opts=new URLSearchParams(location.search);
const gpu=await FlintMaterialGPU.open(canvas,'@@WGSL@@',opts);
if(!gpu&&canvas.dataset.webgpuFallbackReason){
  const fresh=canvas.cloneNode(false);canvas.replaceWith(fresh);canvas=fresh;
}
const gl=gpu||canvas.getContext('webgl2',{alpha:false,powerPreference:'high-performance',antialias:false});
canvas.dataset.renderBackend=gpu?'webgpu':'webgl2';
function fail(e){$('failure').hidden=false;$('failure').textContent=String(e);throw new Error(e)}
if(!gl)fail('Enable WebGPU or WebGL 2 to walk through Aspen Square.');
const floats=gl.getExtension('EXT_color_buffer_float')||gl.getExtension('EXT_color_buffer_half_float');
const hdr=floats?gl.RGBA16F:gl.RGBA8;
const bytes=id=>Uint8Array.from(atob($(id).textContent.trim()),c=>c.charCodeAt(0));
const roomCatalog=null;
const instanceSpans=[];
const stream=new Blob([bytes('geometry')]).stream().pipeThrough(new DecompressionStream('gzip'));
const bin=new Uint8Array(await new Response(stream).arrayBuffer());
restoreInstanceSpans(bin,instanceSpans);
await Promise.all(['leaves','oushak','prints','highCountry','town','cloth'].map(id=>$(id).decode()));
let summer=!opts.has('winter');
const data=new DataView(bin.buffer);
let cursor=0;
const word=()=>{let v=data.getUint32(cursor,true);cursor+=4;return v};
const vec=(count=3)=>{let a=new Float32Array(bin.buffer,cursor,count);cursor+=4*count;return a};
const magic=word(),revision=word();
if(magic!==0x4153504E||revision!==6||word()!==bin.length-12)fail('Scene data incomplete');
const grade=vec(),pairs=()=>Array.from({length:word()},()=>[vec(),vec()]);
const bounds=pairs(),rooms=pairs(),lights=pairs(),shots=pairs(),arrivals=pairs();
const suiteKeys=new Map(rooms.map(([,r])=>[r[0],word()]));
if(rooms.length!==100||new Set(suiteKeys.values()).size!==rooms.length||arrivals.length!==rooms.length)
 fail('Suite register incomplete');
const bedrooms=new Map();
if(revision>=5){
  const number=word();
  for(let j=0;j<number;j++){
    const room=word();
    if(!bedrooms.has(room))bedrooms.set(room,[]);
    bedrooms.get(room).push([vec(),vec()]);
  }
  if(number!==129||bedrooms.size!==100||rooms.some(([,r])=>!bedrooms.has(r[0])))fail('Missing bedroom views');
}
const sub=(a,b)=>a.map((x,i)=>x-b[i]), norm=a=>a.map(x=>x/Math.hypot(...a));
function makeProgram(vs,fs,name){
  if(gpu){
    const p=gpu.programs[name];
    if(!p)throw Error('Missing WebGPU material '+name);
    return p;
  }
  const p=gl.createProgram();
  for(const [type,text] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
    const s=gl.createShader(type);gl.shaderSource(s,text);gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))fail(gl.getShaderInfoLog(s));
    gl.attachShader(p,s);gl.deleteShader(s);
  }
  gl.linkProgram(p);
  if(!gl.getProgramParameter(p,gl.LINK_STATUS))fail(gl.getProgramInfoLog(p));
  return p;
}
const stage=makeProgram($('vtx').textContent,$('frag').textContent,'stage');
// A depth-only view through the same reflection plane. The clip must
// match scene.frag, including cutouts that cannot occlude a solid surface.
const mirrorDepth=makeProgram($('vtx').textContent,`#version 300 es
precision highp float;
in vec3 wp;
flat in vec3 attrs;
uniform vec2 vanityPlane;
uniform float plane;
void main(){
    float clipDistance=vanityPlane.y!=0.?(wp.x-vanityPlane.x)*vanityPlane.y:wp.y-plane;
    int m=int(attrs.x+.5);
    if(clipDistance<.01||m==13||m==27||m==21||m==17||m==30)discard;
}`,'mirrorDepth');
const shadeDepth=makeProgram($('vtx').textContent,`#version 300 es
precision highp float;
in vec3 unitPos;
flat in vec3 attrs;
uniform sampler2D leafMap;
void main(){if(attrs.x==30.&&texture(leafMap,vec2(.5+unitPos.x,.5-unitPos.y)).a<.51)discard;}`,'shadeDepth');
const depth=makeProgram($('vtx').textContent,'#version 300 es\nprecision highp float; void main(){}','depth');
const post=makeProgram('#version 300 es\nvoid main(){gl_Position=vec4(float(gl_VertexID==2)*4.-1.,float(gl_VertexID==1)*4.-1.,0.,1.);}', $('post').textContent,'post');
const locations=new Map();
let active;
function use(p){gl.useProgram(active=p);if(!locations.has(p))locations.set(p,new Map())}
function loc(n){const map=locations.get(active);if(!map.has(n))map.set(n,gl.getUniformLocation(active,n));return map.get(n)}
const f=(n,v)=>gl.uniform1f(loc(n),v),i=(n,v)=>gl.uniform1i(loc(n),v),v3=(n,v)=>gl.uniform3fv(loc(n),v),v2=(n,a,b)=>gl.uniform2f(loc(n),a,b);
// Re-index existing meshes, preserving position and normal at each retained node.
function detailIndices(k,nv){
  if(k===14){
    // Keep the crown and fork silhouettes. Only the tiny secondary needle
    // sprays on distant trees are dropped during motion.
    if(nv!==316*3*17)fail('Unexpected conifer topology');
    const ids=[];
    for(let i=0;i<316;i++)for(let b=0;b<3;b++){
      const start=(i*3+b)*17;
      if(b===1)ids.push(start+12,start+13,start+14,start+12,start+14,start+15,
                         start+13,start+16,start+14,start+14,start+16,start+15);
      else ids.push(start+12,start+13,start+16,start+12,start+16,start+15);
    }
    return ids;
  }
  const layout={9:[73,19,3,3],15:[81,93,4,4],22:[35,77,2,4],28:[37,41,3,4],35:[25,33,3,4],37:[33,65,4,4]}[k];
  if(!layout)return null;
  const [u,v,a,b]=layout,ids=[];
  if(nv!==u*v)fail('Unexpected cloth topology');
  for(let i=0;i<u-1;i+=a)for(let j=0;j<v-1;j+=b){
    const l=i*v+j,r=l+a*v;
    ids.push(l,r,r+b,l,r+b,l+b);
  }
  return ids;
}
const batches=[];
let highCountryMesh;
let triangles=0,instances=0;
for(let k=0,n=word();k<n;k++){
  const nv=word(),ni=word(),vao=gl.createVertexArray();gl.bindVertexArray(vao);
  function send(target,values){const buf=gl.createBuffer();gl.bindBuffer(target,buf);gl.bufferData(target,values,gl.STATIC_DRAW);return buf}
  function attr(id,stride=0,off=0){gl.enableVertexAttribArray(id);gl.vertexAttribPointer(id,3,gl.FLOAT,false,stride,off);if(stride)gl.vertexAttribDivisor(id,1)}
  if(k===38){
    const cols=word(),rows=nv/cols;
    if(cols!==1024||rows!==193||ni!==cols*(rows-1)*6)fail('Incomplete elevation mesh');
    const dir=vec(cols*2),radius=vec(rows);
    const points=new Float32Array(3*nv),normals=new Float32Array(3*nv);
    for(let j=0,k=0;j<rows;j++)for(let i=0;i<cols;i++,k+=3){
      const h=word(),nx=(((h>>>16)&255)-127)/127,nz=((h>>>24)-127)/127;
      points[k]=radius[j]*dir[2*i];points[k+1]=(h&65535)/16-512;points[k+2]=radius[j]*dir[i*2+1];
      normals[k]=nx;normals[k+1]=Math.sqrt(Math.max(0,1-nx*nx-nz*nz));normals[k+2]=nz;
    }
    const indices=new Uint32Array(ni+ni/4);
    let q=0;
    for(const step of [1,2])for(let j=0;j<rows-1;j+=step)for(let i=0;i<cols;i+=step){
      const a=j*cols+i,b=j*cols+(i+step)%cols,c=b+step*cols,d=a+step*cols;
      indices[q++]=a;indices[q++]=b;indices[q++]=c;indices[q++]=a;indices[q++]=c;indices[q++]=d;
    }
    // Distribute roots inside the surveyed triangles. Interpolate against
    // each index set separately so the low-detail terrain cannot float a tree.
    const firCount=word(),trees=[new Float32Array(firCount*3),new Float32Array(firCount*3)];
    let state=775138;
    const random=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
    for(let i=0;i<firCount;i++){
      const k=word();
      if(k>=nv-cols)fail('Detached mountain tree');
      const x=k%cols+random(),z=Math.floor(k/cols)+random();
      for(let l=0;l<2;l++){
        const gap=l+1,u=Math.floor(x/gap)*gap,v=Math.floor(z/gap)*gap;
        const tx=(x-u)/gap,tz=(z-v)/gap;
        const a=v*cols+u,b=v*cols+(u+gap)%cols,c=b+gap*cols,d=a+gap*cols;
        const third=tx>tz?b:d;
        for(let h=0;h<3;h++)trees[l][i*3+h]=points[a*3+h]*(1-Math.max(tx,tz))+
          points[c*3+h]*Math.min(tx,tz)+points[third*3+h]*Math.abs(tx-tz);
      }
    }
    if(q!==indices.length||word()!==0)fail('Invalid terrain indices');
    send(gl.ARRAY_BUFFER,points);attr(0);send(gl.ARRAY_BUFFER,normals);attr(1);
    const indexBuffer=send(gl.ELEMENT_ARRAY_BUFFER,indices);
    const meshlets=gpu&&opts.get('meshlets')!=='off'?[
      new FlintViewMeshlets(gpu,points,indices,indexBuffer,0,ni),
      new FlintViewMeshlets(gpu,points,indices,indexBuffer,ni,q-ni)
    ]:null;
    const forest=trees.map(records=>{
      const v=gl.createVertexArray();gl.bindVertexArray(v);
      send(gl.ARRAY_BUFFER,records);attr(0);gl.vertexAttribDivisor(0,1);
      return v;
    });
    highCountryMesh={vao,meshlets,ni,shortCount:q-ni,firCount,forest};
    continue;
  }
  const xyz=vec(nv*3);
  let bound=0;
  for(let v=0;v<xyz.length;v+=3)bound=Math.max(bound,xyz[v]**2+xyz[v+1]**2+xyz[v+2]**2);
  const positions=send(gl.ARRAY_BUFFER,xyz);
  const normals=send(gl.ARRAY_BUFFER,vec(nv*3));
  let indices=new Uint32Array(bin.buffer,cursor,ni);cursor+=ni*4;
  const simple=detailIndices(k,nv);
  if(simple){
    const both=new Uint32Array(ni+simple.length);
    both.set(indices);both.set(simple,ni);indices=both;
  }
  const geometry={positions,normals,bound:Math.sqrt(bound),indices:send(gl.ELEMENT_ARRAY_BUFFER,indices)};
  gl.deleteVertexArray(vao);
  const count=word(),items=vec(count*15);

  for(const glass of [false,true]){
    let visible=0;
    const src=new Float32Array(items.length);
    for(let j=0;j<items.length;j+=15)if((items[j+12]===27)===glass){
      src.set(items.subarray(j,j+15),visible);visible+=15;
    }
    if(!visible)continue;
    const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,visible*4,gl.DYNAMIC_DRAW);
    batches.push({geometry,ni,simpleCount:simple?.length||0,buffer,glass,src:src.subarray(0,visible),k,count:0});
  }
  instances+=count;
}
const coarsePointer=matchMedia('(pointer:coarse)').matches;
let low=opts.has('low')||(!opts.has('high')&&coarsePointer);
// Preserve the full six-voxel-per-metre field on larger devices. On touch
// average 2x2x2 occupancy blocks before upload, including any thin barriers.
const halfField=gl.getParameter(gl.MAX_3D_TEXTURE_SIZE)<504||coarsePointer;
function densityVolume(){
  const density=gl.createTexture(),field=new Uint8Array(504*108*408);
  for(let at=0;at<field.length;){
    const n=data.getUint16(cursor,true)+1;
    if(at+n>field.length)fail('Invalid density run');
    field.fill(bin[cursor+2],at,at+n);at+=n;cursor+=3;
  }
  const stride=halfField?2:1;
  let values=field;
  if(halfField){
    values=new Uint8Array(252*54*204);
    let i=0;
    for(let z=0;z<408;z+=2)for(let y=0;y<108;y+=2)for(let x=0;x<504;x+=2){
      const l=(z*108+y)*504+x,r=l+504*108;
      values[i++]=(field[l]+field[l+1]+field[l+504]+field[l+505]+
                     field[r]+field[r+1]+field[r+504]+field[r+505]+4)>>3;
    }
  }
  gl.bindTexture(gl.TEXTURE_3D,density);
  gl.texStorage3D(gl.TEXTURE_3D,halfField?5:6,gl.R8,504/stride,108/stride,408/stride);
  gl.texSubImage3D(gl.TEXTURE_3D,0,0,0,0,504/stride,108/stride,408/stride,gl.RED,gl.UNSIGNED_BYTE,values);
  for(const mode of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R])
    gl.texParameteri(gl.TEXTURE_3D,mode,gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
  gl.generateMipmap(gl.TEXTURE_3D);
  return density;
}
const density=densityVolume();
const bounced=gl.createTexture(),probeHeight=revision>=4?72:36,countProbes=168*probeHeight*136*4;
gl.bindTexture(gl.TEXTURE_3D,bounced);
gl.texStorage3D(gl.TEXTURE_3D,1,gl.RGBA8,168,probeHeight,136);
gl.texSubImage3D(gl.TEXTURE_3D,0,0,0,0,168,probeHeight,136,gl.RGBA,gl.UNSIGNED_BYTE,bin.subarray(cursor,cursor+countProbes));
for(const wrap of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R])
  gl.texParameteri(gl.TEXTURE_3D,wrap,gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
cursor+=countProbes;
if(cursor!==bin.length)fail('Scene stream mismatch');
// Separate distant instances onto cheaper, already resident geometry.
const draws=batches.slice();
const coarseMesh={1:0,2:10,3:11,6:12,7:1,8:11,18:2,19:2,20:3,21:8,23:5,24:1,25:10,26:11,27:11,29:7,33:7,35:7,36:5};
for(const b of batches){
  const geom=b.simpleCount?b:batches.find(t=>t.k===coarseMesh[b.k]&&!t.glass);
  if(!geom||b.glass)continue;
  const buffer=gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,b.src.byteLength,gl.DYNAMIC_DRAW);
  b.far={k:b.k,geometry:geom.geometry,ni:b.simpleCount||geom.ni,offset:b.simpleCount?4*b.ni:0,buffer,count:0,glass:false};
  draws.push(b.far);
}
// A VAO includes the instance pointer bindings. Give each near, far and
// glass stream its own VAO, while sharing the actual vertex/index data.
function setupDraw(b){
  b.vao=gl.createVertexArray();gl.bindVertexArray(b.vao);
  const {positions,normals,indices}=b.geometry;
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,indices);
  for(let j=0;j<7;j++){
    gl.bindBuffer(gl.ARRAY_BUFFER,j===0?positions:j===1?normals:b.buffer);
    gl.enableVertexAttribArray(j);
    gl.vertexAttribPointer(j,3,gl.FLOAT,false,j<2?0:60,j<2?0:12*(j-2));
    if(j>=2)gl.vertexAttribDivisor(j,1);
  }
}
// Declare only materials shared by the entire immutable stream. Streamed
// slots can acquire another material, so they always keep the full shader.
for(const b of batches){
  const id=b.src[12];
  let fixed=true,sliding=false,opaque=true;
  for(let j=12;j<b.src.length;j+=15){
    const tag=b.src[j];
    if(tag!==id||tag<0)fixed=false;
    if(!Number.isInteger(tag)||tag<0||tag===17||tag===30)opaque=false;
    if(tag<0||tag===15||tag===25)sliding=true;
  }
  b.specialization=fixed&&([17,27,30].includes(id)||(opts.has('capture')&&opts.get('specialize')==='all'))?id:-1;
  b.opaque=opaque&&!b.glass;
  if(b.far)b.far.opaque=b.opaque;
  b.motionPadding=sliding?1.32:.24;
  if(b.far){b.far.specialization=b.specialization;b.far.motionPadding=b.motionPadding}
}
for(const [index,b] of draws.entries()){setupDraw(b);b.batchId=index+1}
// Single pass is a diagnostic for tile GPUs. The default and the
// opaque-winner variant both preserve equal-depth identity.
const tileOpaque=gpu&&opts.has('capture')&&opts.get('tile')==='single';
const splitOpaque=gpu&&opts.get('tile')==='winners';
const visibilityIDs=gpu&&!tileOpaque&&opts.get('visibility')!=='off'&&!opts.has('singlepass')&&
  draws.length<256&&batches.every(b=>b.src.length/15<262144);
const lampDraws=batches.filter(b=>!b.glass).map(b=>{
  const stream=new FlintTransientStream(gl);
  const pass=b.lamp={geometry:b.geometry,ni:b.ni,k:b.k,glass:false,buffer:stream.buffer,stream,count:0};
  setupDraw(pass);return pass;
});
gl.bindVertexArray(null);
// Build a stream of small spatial pages per geometry, separate from the shared
// mesh. The resident index costs no WebGL draw calls. Only visible records
// are streamed to the two per-mesh instance buffers when the view changes.
const roomCells=rooms.map(([[x,y,z],[id,d,w]])=>({x,y,z,d,w,sign:Math.sign(d),end:z+d,id}));
const occupied=Array.from({length:5},()=>[]);
for(const room of roomCells)occupied[Math.round(room.y/3.2)+1].push(room);
function pageIndex(batch){
  const groups=new Map(),src=batch.src;
  const slots=batch.slots=new Map();
  for(let j=0;j<src.length;j+=15){
    if(roomCatalog&&src[j+12]===-1){
      const id=src[j+9];
      if(!slots.has(id))slots.set(id,[]);
      src[j+10]=slots.get(id).length;
      slots.get(id).push(0);
    }
    const x=src[j],y=src[j+1],z=src[j+2],m=src[j+12];
    let r=Math.max(.76*Math.max(src[j+3],src[j+4],src[j+5]),
                   .55*Math.hypot(src[j+3],src[j+4],src[j+5]));
    if(m===15||m===25||(m===27&&src[j+13]!==0))r+=Math.max(1.264,src[j+3]);
    if(m===30)r+=.17;
    // Never put the shell, a door or a balcony in its own occluded interior.
    const floor=Math.floor(y/3.2)+1;
    const zone=r<1.5&&floor>0&&floor<5&&m!==27&&occupied[floor].find(q=>
      Math.abs(x-q.x)+r<q.w*.5&&y>q.y+.024&&y<q.y+2.982&&
      (z-q.z)*q.sign>r&&(z-q.end)*q.sign< -r);
    const key=zone?zone.id:Math.floor(x/6)+64*Math.floor(z/6)+4096*(Math.floor(y/3.2)+80);
    let cell=groups.get(key);
    if(!cell){
      cell={zone,ids:[],x:zone?zone.x:(Math.floor(x/6)+.5)*6,
        y:zone?zone.y+1.5:(floor-.5)*3.2,z:zone?zone.z+zone.d*.5:(Math.floor(z/6)+.5)*6,r:0};
      groups.set(key,cell);
    }
    cell.r=Math.max(cell.r,r+Math.hypot(x-cell.x,y-cell.y,z-cell.z));
    cell.ids.push(j);
  }
  const sorted=new Float32Array(src.length),pages=[];
  let offset=0;
  for(const c of groups.values()){
    const first=offset;
    for(const j of c.ids){
      if(src[j+12]===-1)slots.get(src[j+9])[src[j+10]]=offset;
      for(let k=0;k<15;k++)sorted[offset++]=src[j+k];
    }
    pages.push({x:c.x,y:c.y,z:c.z,r:c.r,zone:c.zone,first,end:offset});
  }
  batch.src=sorted;batch.pages=pages;
}
for(const b of batches)pageIndex(b);
const walkModule=new WebAssembly.Module(bytes('motion'));
const motion=new WebAssembly.Instance(walkModule,
  {env:{sinf:Math.sin,cosf:Math.cos,fmaxf:Math.max,fminf:Math.min}}).exports;
const address=motion.__heap_base.value;
const count=12+4*bounds.length;
if(address+4*count>motion.memory.buffer.byteLength)
 motion.memory.grow(Math.ceil((address+4*count-motion.memory.buffer.byteLength)/65536));

// Reserve all scratch before opening any typed views into Wasm memory.
const shellBatch=batches.find(b=>b.k===0&&!b.glass);
const scratchAddress=Math.ceil((address+count*4)/8)*8;
const spanCapacity=2*Math.max(1,...batches.map(b=>b.pages.length));
const solidAddress=scratchAddress+16*8+spanCapacity*4;
const jumpBase=solidAddress+shellBatch.src.byteLength/15;
let jumpEnd=jumpBase;
for(const b of batches){b.jumpAddress=jumpEnd;jumpEnd+=b.src.length/15}
const packed=new FlintInstanceStream(motion,jumpEnd,batches);
const hierarchical=visibilityIDs&&opts.has('hiz');
if(gpu&&(opts.get('instances')==='ids'||hierarchical))await FlintInstanceIds.attach(gpu,packed,batches,draws);
const occlusion=hierarchical&&packed.stats.instanceMode==='ids'?new FlintOcclusionGPU(gpu,draws,{
  animated:[15,25,27,30],eligible:b=>!b.glass&&b.k!==14&&b.k!==16
}):null;
const cameraParams=new Float64Array(motion.memory.buffer,scratchAddress,16);
const pagesToTest=new Int32Array(motion.memory.buffer,scratchAddress+16*8,spanCapacity);
const validateFilter=opts.has('validateFilter');
const useMojo=opts.get('filter')!=='js';
function startVisibility(){
  if(!useMojo||opts.get('ahead')==='off'||typeof Worker==='undefined')return null;
  const records=new Float32Array((jumpEnd-jumpBase)*5);
  let i=0;
  for(const b of batches){
    const s=b.src;
    for(let j=0;j<s.length;j+=15){
      const mat=s[j+12],r=.76*Math.max(s[j+3],s[j+4],s[j+5]);
      // The worker only sees static fields. Unknown room materials may
      // acquire any exemption, so use the most permissive distance.
      let limit=Infinity;
      if(mat>=0&&mat!==24){
        limit=r*153+6.26;
        if(b.k>0&&b.k!==14&&r<.83)limit=Math.min(limit,36);
      }
      if(mat>=0&&mat!==33&&b.ni>520&&b.k!==14&&r<1.38)limit=Math.min(limit,25);
      if(b.k===34)limit=Math.min(limit,11);
      records[i++]=s[j];records[i++]=s[j+1];records[i++]=s[j+2];
      // Round outward when converting the double precision bounds to f32.
      records[i++]=1.6*r*1.000001+.001;
      records[i++]=Number.isFinite(limit)?limit*1.000001+.001:-1;
    }
  }
  return new FlintVisibilityAhead(walkModule,records,
    new Uint8Array(motion.memory.buffer,jumpBase,jumpEnd-jumpBase),{slack:1.341});
}
const ahead=startVisibility();
const clock60=new FlintFrameClock();
const temporal=new FlintTemporalResolve();
const useBlockers=!opts.has('noocclusion');
const retainBuffers=!opts.has('noretain');
// Only solid, unrotated, non-animated boxes can block a sightline. Precompute
// candidates once. Rank the drawn subset by projected size at cull time.
const solidBySlot=new Int32Array(motion.memory.buffer,solidAddress,shellBatch.src.length/15).fill(-1);
const solidFaces=[];
for(let j=0;j<shellBatch.src.length;j+=15){
  const s=shellBatch.src,m=s[j+12];
  if(s[j+6]||s[j+7]||s[j+8]||m<0||[11,13,15,17,21,24,25,27,30,31,32,33].includes(m))continue;
  const w=s[j+3],h=s[j+4],d=s[j+5],axis=w<h&&w<d?0:h<d?1:2;
  const u=axis===0?2:0,v=axis===1?2:1,hu=s[j+u+3]*.5-.055,hv=s[j+v+3]*.5-.055;
  if(hu<.54||hv<.54)continue;
  solidBySlot[j/15]=solidFaces.length;
  solidFaces.push({axis,u,v,plane:s[j+axis],cu:s[j+u],cv:s[j+v],hu,hv});
}
function selectOccluders(eye,front,count){
  const b=shellBatch;
  for(let i=0;i<count;i++){
    const token=b.indices[i];
    if(token>=0)continue;
    const slot=solidBySlot[(~token)/15];
    if(slot<0)continue;
    const f=solidFaces[slot],d=f.plane-eye[f.axis];
    if(Math.abs(d)<.36||Math.abs(d)>14||d*front[f.axis]<-.35)continue;
    const x=Math.max(0,Math.abs(eye[f.u]-f.cu)-f.hu),y=Math.max(0,Math.abs(eye[f.v]-f.cv)-f.hv);
    const weight=Math.min(64,f.hu*f.hv)/(.2+d*d+x*x+y*y);
    packed.offer(f.axis,f.plane,f.cu,f.cv,f.hu,f.hv,weight);
  }
}

const spatial=!opts.has('unculled');
let streamed=0,rejected=0;
// A segment from the eye to a suite prop must enter through the sliding
// door or balcony. Between these two planes the slab and side walls seal
// adjacent rooms. Keep a margin for cull reuse and door animation.
function behindShell(q,eye){
  const t=(eye[2]-q.z)*q.sign;
  if(t>Math.abs(q.d)-.4)return false;
  if(t<.4)return Math.hypot(eye[0]-q.x,eye[1]-q.y-1.2,t)>3.24;
  return Math.abs(eye[0]-q.x)>q.w*.5+.36||eye[1]<q.y-.36||eye[1]>q.y+3.36;
}

// From a suite the sight line to the street or corridor must pass through
// an opening. Test the angular interval in the horizontal plane so the same
// test is conservative for floor reflections. Include the cull-reuse margin.
function opening(x,z,sign,half,eye){
  const span=(z-eye[2])*sign;
  if(span<.46)return ()=>true;
  const left=x-half-eye[0],right=x+half-eye[0];
  const a=Math.hypot(span,left),b=Math.hypot(span,right);
  return (dx,dz,r)=>{
    const t=dz*sign;
    return t+r>=span&&dx*span>=t*left-r*a&&dx*span<=t*right+r*b;
  };
}
function roomVisibility(eye){
  const row=occupied[Math.round((eye[1]-1.6)/3.2)+1];
  if(!row)return null;
  // The upper Cooper hall has solid end walls. Looking outside this
  // segment is possible through the lift lobby or a sliding suite door.
  const side=Math.sign(eye[0]),ax=Math.abs(eye[0]);
  if(eye[1]>3.2&&Math.abs(eye[2]-20)<.78&&ax>4&&ax<39.5){
    const lobby=opening(20,side*3.2,-side,1.48,[eye[2],eye[1],eye[0]]);
    const doors=row.filter(q=>Math.hypot(q.x-eye[0],q.z-eye[2])<2.55)
      .map(q=>opening(q.x,q.z,q.sign,1.04,eye));
    return (x,y,z,r)=>{
      if(Math.abs(z-20)<1.18+r&&Math.abs(y-eye[1])<1.88+r)return true;
      const dx=x-eye[0],dz=z-eye[2];
      if(lobby(dz,dx,r))return true;
      for(const door of doors)if(door(dx,dz,r))return true;
      return false;
    };
  }
  const room=row.find(q=>Math.abs(eye[0]-q.x)<q.w*.5-.16&&
    (eye[2]-q.z)*q.sign>.42&&(q.end-eye[2])*q.sign>.42);
  if(!room)return null;
  const {x,y,z,end,w,sign}=room;
  const entry=Math.hypot(eye[0]-x,eye[2]-z)<2.45?opening(x,z,-sign,.98,eye):null;
  const deck=opening(x,end,sign,.5*w+.27,eye);
  return (cx,cy,cz,r)=>{
    if(Math.abs(cx-x)<=w*.5+r&&Math.abs(cy-y-1.5)<=1.5+r&&
       (cz-z)*sign>=-r&&(cz-end)*sign<=r)return true;
    return deck(cx-eye[0],cz-eye[2],r)||!!(entry&&entry(cx-eye[0],cz-eye[2],r));
  };
}
let lastCull=null;
const resident=new Map(batches.filter(b=>!b.glass).map(b=>[b.k,b]));
const roomStream=roomCatalog?new FlintRoomStream(roomCatalog,roomCells,(q,rows)=>{
  if(rows){
    for(const [k,payload] of rows){
      const slots=resident.get(k)?.slots.get(q.id);
      if(!slots||payload.length!==slots.length*6)throw Error('Invalid detail capacity');
    }
    for(const b of resident.values())if(b.slots.has(q.id)&&!rows.has(b.k))throw Error('Missing detail batch');
  }
  for(const b of resident.values()){
    const slots=b.slots.get(q.id);
    if(!slots)continue;
    packed.invalidateOffsets(b,slots);
    const payload=rows?.get(b.k);
    for(let i=0;i<slots.length;i++){
      const j=slots[i];
      if(payload)b.src.set(payload.subarray(i*6,i*6+6),j+9);
      else b.src.set([q.id,i,0,-1,0,0],j+9);
    }
  }
  lastCull=null;
  previousPose='';
},{capacity:coarsePointer?6:10}):null;
let previousStreamEye=null;
function streamView(eye,dir,force=false){
  if(!roomStream)return;
  const t=performance.now(),old=previousStreamEye;
  if(!force&&old&&Math.hypot(eye[0]-old.x,eye[1]-old.y,eye[2]-old.z)<.18&&
    Math.abs(dir[0]-old.a)+Math.abs(dir[2]-old.b)<.18&&t-old.t<350)return;
  const dt=old?Math.max(.05,(t-old.t)/1000):1;
  const velocity=old&&Math.hypot(eye[0]-old.x,eye[2]-old.z)<1.6?
    [Math.max(-3,Math.min(3,(eye[0]-old.x)/dt)),0,Math.max(-3,Math.min(3,(eye[2]-old.z)/dt))]:[0,0,0];
  previousStreamEye={x:eye[0],y:eye[1],z:eye[2],a:dir[0],b:dir[2],t};
  roomStream.update(eye,dir,velocity);
}
async function detailReady(){
  if(!roomStream)return true;
  streamView(pos,[Math.sin(yaw),0,-Math.cos(yaw)],true);
  return roomStream.ready();
}
function prepare(eye,front,lens,all=false,wall=false,lamp=false,cruise=false,plane=null){
  // A padded cone contains the union of nearby view directions and their planar reflections.
  const c=lastCull;
  if(!all&&!lamp&&c&&c.wall===wall&&c.low===low&&c.cruise===cruise&&c.plane===plane&&lens[0]===c.h&&lens[1]===c.v&&
     Math.hypot(eye[0]-c.x,eye[1]-c.y,eye[2]-c.z)<.228&&
     Math.hypot(front[0]-c.dx,front[1]-c.dy,front[2]-c.dz)<.043)return;
  if(!lamp)lastCull=all?null:{plane,cruise,x:eye[0],y:eye[1],z:eye[2],dx:front[0],dy:front[1],dz:front[2],h:lens[0],v:lens[1],wall,low};
  if(!lamp){triangles=0;streamed=0;rejected=0}
  const local=cruise&&spatial&&!wall&&!opts.has('noportals')?roomVisibility(eye):null;
  const simple=low||cruise;
  const cone=1/Math.sqrt(1+lens[0]**2+lens[1]**2)-.046;
  // A horizontal mirror flips only the vertical coordinate. Test the
  // union of both frusta with enough padding for the cached camera, depth
  // jitter and wind. Keep the usual cone at a near-vertical pitch, in wall
  // mirrors, for dynamic doors and for lights.
  const horizontal=Math.hypot(front[0],front[2]);
  const tight=spatial&&plane!==null&&!wall&&!cruise&&horizontal>.56&&!opts.has('widecone');
  const fx=front[0]/(horizontal||1),fz=front[2]/(horizontal||1),fy=front[1];
  const wide=Math.hypot(1,lens[0]),high=Math.hypot(1,lens[1]);
  const lift=2*(plane-eye[1]);
  function visible(axial,side,y,r){
    const z=axial*horizontal+y*fy;
    return z+r>.02&&side<=z*lens[0]+wide*r&&Math.abs(horizontal*y-fy*axial)<=z*lens[1]+high*r;
  }
  const occlude=useBlockers&&spatial&&!all&&!lamp&&!wall&&!cruise&&plane!==null;
  const exact=useMojo&&!lamp&&!cruise&&!all;
  const jumps=exact&&!wall&&ahead?.select(eye,front,cone);
  if(exact)cameraParams.set([...eye,...front,...lens,cone,horizontal,fx,fz,wide,high,lift]);
  const flags=(+summer)|(+simple<<1)|(+wall<<2)|(+tight<<3)|(+occlude<<4);
  if(!lamp)packed.begin(eye,plane??0,.235);
  for(const b of batches){
    if(lamp&&b.glass)continue;
    const {src,indices,far}=b;let count=0,coarse=0;
    let pageCount=0;
    for(const page of b.pages){
      if(spatial&&!all){
        const x=page.x-eye[0],y=page.y-eye[1],z=page.z-eye[2],r=page.r;
        const d=Math.sqrt(x*x+y*y+z*z);
        const hidden=lamp?d>r+4.73:(!wall||d>r+6.3)&&
          (x*front[0]+z*front[2]+Math.abs(y*front[1])+r*2.18<d*cone-1.4||
          (page.zone&&!wall&&behindShell(page.zone,eye)));
        if(hidden||(local&&!local(page.x,page.y,page.z,r+.33))){if(!lamp)rejected+=(page.end-page.first)/15;continue}
      }
      if(exact){
        pagesToTest[2*pageCount]=page.first;pagesToTest[2*pageCount+1]=page.end;
        pageCount++;
        if(!validateFilter)continue;
      }
      for(let j=page.first;j<page.end;j+=15){
      const mat=src[j+12];
      if(mat===-1&&!all&&!lamp)continue;
      if(summer?(mat===11&&src[j+3]<150||mat===32||mat===24||mat===17&&src[j+13]>.5):
           (mat===30||mat===31||mat===33))continue;
      const dx=src[j]-eye[0],dy=src[j+1]-eye[1],dz=src[j+2]-eye[2];
      const d=Math.sqrt(dx*dx+dy*dy+dz*dz),r=.76*Math.max(src[j+3],src[j+4],src[j+5]);
      if(lamp){
        if(d>r+4.72||dy>r||mat===4||mat===7||mat===24||mat===27||mat===30||mat===25||mat===15)continue;
      }else if(!all){
        if(!(wall&&d<6+r)&&dx*front[0]+dz*front[2]+Math.abs(dy*front[1])+r*1.6<d*cone-1.34)continue;
        if(d>r*(simple?63:153)+6.26&&src[j+12]!==24)continue;
        if(d>(simple?19:25)&&b.ni>520&&b.k!==14&&r<1.38&&mat!==33)continue;
        if(b.k===34&&d>(simple?6:11))continue;
        if(d>36&&b.k>0&&b.k!==14&&r<.83&&src[j+12]!==24)continue;
        if(local&&mat!==15&&mat!==25&&mat!==27&&
          !local(src[j],src[j+1],src[j+2],r*1.16+.41))continue;
        if(tight&&mat!==15&&mat!==25&&mat!==27){
          const axial=dx*fx+dz*fz,side=Math.abs(dx*fz-dz*fx);
          // A .043 change in direction can swing the side planes farther
          // than the forward vector. Bound it separately for each eye.
          const margin=1.86*r+.52;
          if(!visible(axial,side,dy,margin+.096*d)&&
             (dy+margin<lift*.5||!visible(axial,side,lift-dy,margin+.096*(d+Math.abs(lift)))))continue;
        }
        const distance=b.k===14?(cruise?Math.max(12,r*2.25):Infinity):b.simpleCount?(simple?5.9:10.8):Math.max(simple?4.6:8.8,r*(simple?11.1:21.4));
        if(far&&d>distance){
          far.indices[coarse++]=occlude&&(mat===15||mat===25||mat===27||mat===30)?~j:j;continue;
        }
      }
      // Exempt moving parts and all potential blockers from their own test.
      indices[count++]=occlude&&(mat===15||mat===25||mat===27||mat===30||
        (b===shellBatch&&solidBySlot[j/15]>=0))?~j:j;
    }
    }
    if(lamp){
      b.lamp.count=count;
      if(count)b.lamp.stream.upload(gl,src,indices,count);
      continue;
    }
    if(exact){
      const reference=validateFilter&&indices.slice(0,count);
      const farReference=validateFilter&&far?.indices.slice(0,coarse);
      const n=motion.aspen_candidates(src.byteOffset,pagesToTest.byteOffset,pageCount,cameraParams.byteOffset,
        indices.byteOffset,far?.indices.byteOffset||0,b===shellBatch?solidBySlot.byteOffset:0,
        b.k,b.ni,b.simpleCount,flags,jumps?b.jumpAddress:0);
      if(validateFilter){
        if(n!==count||coarse!==pagesToTest[0]||reference.some((v,k)=>v!==indices[k])||
          farReference?.some((v,k)=>v!==far.indices[k]))throw Error('Draw list mismatch in batch '+b.k);
        packed.stats.validated+=count+coarse;
      }
      count=n;coarse=pagesToTest[0];
    }
    if(!retainBuffers)packed.invalidate(b);
    if(occlude&&b===shellBatch)selectOccluders(eye,front,count);
    const canHide=occlude&&!b.glass;
    packed.pack(b,count,canHide?b.geometry.bound:0);
    if(far)packed.pack(far,coarse,canHide?far.geometry.bound:0);
    streamed+=b.count+(far?far.count:0);
  }
  if(lamp)return;
  for(const b of draws)if(b.count){
    packed.upload(gl,b);
    triangles+=b.ni*b.count/3;
  }
}
function draw(glass=false,depthOnly=false,shell=false,list=draws,visible=false,secondary=false){
  for(const b of list){
    if(!b.count||b.glass!==glass||(shell&&b.k!==0&&b.k!==1)||(depthOnly&&(b.k===14||b.k===16)))continue;
    if(visible){
      const shader=tileOpaque?(b.opaque?gpu.programs.opaque:stage):
        b.k===14||b.k===16?stage:splitOpaque&&b.opaque?gpu.programs.opaqueWinner:gpu.programs.visible;
      if(active!==shader)use(shader);
      const covered=!tileOpaque&&shader!==stage;
      gl.depthMask(!covered);
      gl.depthFunc(covered?gl.EQUAL:gl.LEQUAL);
      if(covered)f('batchId',b.batchId);
    }else if(gpu&&active===gpu.programs.coverage)f('batchId',b.batchId);
    gl.bindVertexArray(b.filteredVAO&&(active===gpu.programs.coverage||active===gpu.programs.visible||active===gpu.programs.opaqueWinner)?b.filteredVAO:b.vao);
    if(gpu)gpu.materialId=b.specialization??-1;
    if(secondary){
      gpu.drawInstanceRanges(b.ni,(b.offset||0)/4,b.ranges);
    }else gl.drawElementsInstanced(gl.TRIANGLES,b.ni,gl.UNSIGNED_INT,b.offset||0,b.count);
  }
  if(visible){gl.depthMask(true);gl.depthFunc(gl.LEQUAL)}
  gl.bindVertexArray(null);
}
const tex2=gl.TEXTURE_2D,cube=gl.TEXTURE_CUBE_MAP,fb=gl.FRAMEBUFFER;
const bind=(n,t,obj,k=tex2)=>{gl.activeTexture(gl.TEXTURE0+t);gl.bindTexture(k,obj);i(n,t)};
function texture(w,h,fmt,levels=1,type=tex2){
  const t=gl.createTexture();gl.bindTexture(type,t);
  gl.texStorage2D(type,levels,fmt,w,h);
  const filter=fmt===gl.DEPTH_COMPONENT24&&type===tex2?gl.NEAREST:gl.LINEAR;
  gl.texParameteri(type,gl.TEXTURE_MAG_FILTER,filter);
  gl.texParameteri(type,gl.TEXTURE_MIN_FILTER,levels>1?gl.LINEAR_MIPMAP_LINEAR:filter);
  for(const param of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(type,param,gl.CLAMP_TO_EDGE);
  return t;
}
function checkFB(){if(gl.checkFramebufferStatus(fb)!==gl.FRAMEBUFFER_COMPLETE)fail('Unsupported framebuffer')}
const grain=texture(512,512,gl.R8,10);let seed=53523;
const pixels=Uint8Array.from({length:512*512},()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed>>>24});
gl.texSubImage2D(tex2,0,0,0,512,512,gl.RED,gl.UNSIGNED_BYTE,pixels);gl.generateMipmap(tex2);
for(const param of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(tex2,param,gl.REPEAT);
function target(w,h){
  const F=gl.createFramebuffer();gl.bindFramebuffer(fb,F);
  const color=texture(w,h,hdr,Math.min(7,1+Math.floor(Math.log2(Math.max(w,h))))),z=texture(w,h,gl.DEPTH_COMPONENT24);
  gl.framebufferTexture2D(fb,gl.COLOR_ATTACHMENT0,tex2,color,0);gl.framebufferTexture2D(fb,gl.DEPTH_ATTACHMENT,tex2,z,0);checkFB();
  return {F,color,z,w,h};
}
let main,ref,W,H,travel,travelRef;
let motionMode=opts.has('fast')?'fast':opts.has('auto')?'auto':'fixed';
let lean=motionMode==='fast';
function discardTarget(t){
  if(!t)return;
  if(t.winners)gpu.deleteTexture(t.winners);
  gl.deleteFramebuffer(t.F);gl.deleteTexture(t.color);gl.deleteTexture(t.z);
}
function travelTargets(){
  const budget=lean?(low?202000:650000):(low?359000:1100000);
  const scale=Math.min(lean?.605:.81,Math.sqrt(budget/(W*H)));
  travel=target(Math.max(2,Math.round(W*scale)),Math.max(2,Math.round(H*scale)));
  travelRef=target(Math.ceil(travel.w*.32),Math.ceil(travel.h*.32));
}
function imageTexture(pic,wrap){
  const tex=gl.createTexture();gl.bindTexture(tex2,tex);
  gl.texImage2D(tex2,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,pic);
  gl.texParameteri(tex2,gl.TEXTURE_WRAP_S,wrap);gl.texParameteri(tex2,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  gl.texParameteri(tex2,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);gl.generateMipmap(tex2);return tex;
}
// Albedo and normal-roughness pairs share mip selection and never cross atlas seams.
const regularMaps=@@MATERIALS@@,fineMaps=@@HIGHRES@@;
let materialSize=0,materialTicket=0;
async function materialArray(encoded){
  const layers=await Promise.all(encoded.map(async data=>{
    const im=new Image();im.src='data:image/webp;base64,'+data;await im.decode();return im;
  }));
  const target=gl.TEXTURE_2D_ARRAY,tex=gl.createTexture();
  gl.bindTexture(target,tex);
  const size=layers[0].naturalWidth;
  if(!layers.every(im=>im.naturalWidth===size&&im.naturalHeight===size))fail('Mismatched material layers');
  gl.texStorage3D(target,Math.log2(size)+1,gl.RGBA8,size,size,layers.length);
  layers.forEach((im,k)=>gl.texSubImage3D(target,0,0,0,k,size,size,1,gl.RGBA,gl.UNSIGNED_BYTE,im));
  gl.generateMipmap(target);
  gl.texParameteri(target,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
  const af=gl.getExtension('EXT_texture_filter_anisotropic');
  if(af&&!matchMedia('(pointer: coarse)').matches)
    gl.texParameterf(target,af.TEXTURE_MAX_ANISOTROPY_EXT,Math.min(4,gl.getParameter(af.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
  return tex;
}
// Request a single tier over the network. Keep a complete texture bound until
// every layer of a replacement has decoded, even during rapid tier switches.
const mapSet=()=>low||opts.has('economy')?regularMaps:fineMaps;
async function getMaps(){
  const wanted=mapSet();
  try{return [await materialArray(wanted),wanted===fineMaps?1024:512]}
  catch(error){
    if(wanted===regularMaps)throw error;
    return [await materialArray(regularMaps),512];
  }
}
let [materials,initialSize]=await getMaps();
materialSize=initialSize;
async function updateMaps(){
  const ticket=++materialTicket;
  if(materialSize===(mapSet()===fineMaps?1024:512))return;
  const [tex,size]=await getMaps();
  if(ticket!==materialTicket){gl.deleteTexture(tex);return}
  gl.deleteTexture(materials);materials=tex;materialSize=size;previousPose='';
}
// Keep the new surfaces within the 16 fragment texture units guaranteed by WebGL 2.
// An array keeps neighbouring tiles out of the smaller mip levels.
function sheetTextures(){
  const n=coarsePointer?256:512,canvas=document.createElement('canvas');
  canvas.width=canvas.height=n;
  const ctx=canvas.getContext('2d',{alpha:false,willReadFrequently:!!gpu}),target=gl.TEXTURE_2D_ARRAY;
  const tex=gl.createTexture();gl.bindTexture(target,tex);
  gl.texStorage3D(target,Math.log2(n)+1,gl.RGBA8,n,n,24);
  let layer=0;
  for(const [id,cols] of [['cloth',3],['town',2],['highCountry',3]]){
    const src=$(id),w=src.naturalWidth/cols,h=src.naturalHeight/3;
    for(let row=0;row<3;row++)for(let col=0;col<cols;col++){
      ctx.drawImage(src,col*w+5,row*h+5,w-10,h-10,0,0,n,n);
      gl.texSubImage3D(target,0,0,0,layer++,n,n,1,gl.RGBA,gl.UNSIGNED_BYTE,canvas);
    }
  }
  gl.texParameteri(target,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
  gl.texParameteri(target,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  gl.texParameteri(target,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
  gl.generateMipmap(target);canvas.width=canvas.height=1;
  return tex;
}
const decor=sheetTextures();
const printMap=imageTexture($('prints'),gl.CLAMP_TO_EDGE);
const rugMap=imageTexture($('oushak'),gl.CLAMP_TO_EDGE);
const leafMap=imageTexture($('leaves'),gl.CLAMP_TO_EDGE);
// Preserve normalized glyph coordinates at a quarter of the texture cost on touch.
const signScale=coarsePointer||gl.getParameter(gl.MAX_TEXTURE_SIZE)<3072?.5:1;
const atlas=document.createElement('canvas');atlas.width=3072*signScale;atlas.height=1260*signScale;
const pen=atlas.getContext('2d');pen.scale(signScale,signScale);pen.fillStyle='white';pen.textAlign='center';pen.textBaseline='middle';
const labels={500:'B  ·  GARAGE',501:'1   /   LOBBY',502:'2   /   LIFT',503:'3   /   LIFT',504:'4   /   LIFT',
 505:'ASPEN  SQUARE  HOTEL',510:'C O O P E R   C A F É',511:'S K I   W O R K S',512:'A L P I N E   W O O L',513:'P I N E   &   F L O U R',514:'D U R A N T   S P O R T',516:'F I T N E S S',517:'T H E   A S P E N   R O O M',
 518:'B A K E H O U S E',519:'N O R D I C',520:'S A D D L E R Y',521:'F L O R I S T',522:'B O O K S',523:'B I S T R O',524:'E S P R E S S O',525:'P Â T I S S E R I E'};
for(const n of [...rooms.map(r=>r[1][0]),...Object.keys(labels).map(Number)]){
  const slot=n>=500?n-500+144:(Math.floor(n/100)-1)*36+n%100-1;
  const x=(slot%8+.5)*384,y=(Math.floor(slot/8)+.5)*60;
  pen.save();pen.translate(x,y);pen.scale(n<500?2.45:1,1);pen.font=n<500?'bold 41px Georgia':n===505?'38px Georgia':'bold 37px Georgia';pen.fillText(labels[n]||n,0,1,349);pen.restore();
}
// One luminance channel, without 360 unused room numbers in the atlas.
function labelMap(){
  const ctx=pen.getImageData(0,0,atlas.width,atlas.height).data;
  const luma=new Uint8Array(atlas.width*atlas.height);
  for(let j=0;j<luma.length;j++)luma[j]=ctx[4*j+3];
  const tex=texture(atlas.width,atlas.height,gl.R8,8);
  gl.texSubImage2D(tex2,0,0,0,atlas.width,atlas.height,gl.RED,gl.UNSIGNED_BYTE,luma);
  gl.generateMipmap(tex2);return tex;
}
const signs=labelMap();
atlas.width=atlas.height=1;
// Each cell holds the center and half-width of the nearest balcony opening.
// A separate footprint per floor keeps daylight out of neighbouring suites.
const staticLighting=await new Response(new Blob([bytes('lighting')]).stream()
  .pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
const paneCount=104*96*5*4,nodeCount=8*(lights.length+1);
if(staticLighting.byteLength!==(paneCount+nodeCount)*4+104*20*96*8*2)fail('Invalid lighting bake');
function makeWindows(){
  const cells=new Float32Array(staticLighting,0,paneCount);
  const grid=gl.createTexture(),target=gl.TEXTURE_3D;
  gl.bindTexture(target,grid);gl.texStorage3D(target,1,gl.RGBA32F,104,96,5);
  gl.texSubImage3D(target,0,0,0,0,104,96,5,gl.RGBA,gl.FLOAT,cells);
  gl.texParameteri(target,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(target,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  return grid;
}
const windows=makeWindows();
// Clustered lighting. Store the eight strongest emitters in each cubic metre.
function makeGrid(){
  const nodes=new Float32Array(staticLighting,paneCount*4,nodeCount);
  const ids=new Uint16Array(staticLighting,(paneCount+nodeCount)*4);
  const table=texture(2,lights.length+1,gl.RGBA32F);
  gpu?.storageTable(table,nodes);
  gl.texParameteri(tex2,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(tex2,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  gl.texSubImage2D(tex2,0,0,0,2,lights.length+1,gl.RGBA,gl.FLOAT,nodes);
  const grid=gl.createTexture(),t=gl.TEXTURE_3D;
  gl.bindTexture(t,grid);gl.texStorage3D(t,1,gl.RGBA16UI,208,20,96);
  gl.texSubImage3D(t,0,0,0,0,208,20,96,gl.RGBA_INTEGER,gl.UNSIGNED_SHORT,ids);
  gl.texParameteri(t,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(t,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  return [table,grid];
}
const [emitters,grid]=makeGrid();
function bake(){
  const n=Math.min(low?2048:4096,gl.getParameter(gl.MAX_TEXTURE_SIZE)),map=texture(n,n,gl.DEPTH_COMPONENT24);
  gl.texParameteri(tex2,gl.TEXTURE_COMPARE_MODE,gl.COMPARE_REF_TO_TEXTURE);
  gl.texParameteri(tex2,gl.TEXTURE_COMPARE_FUNC,gl.LEQUAL);
  gl.texParameteri(tex2,gl.TEXTURE_MAG_FILTER,gl.LINEAR);gl.texParameteri(tex2,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
  const F=gl.createFramebuffer();gl.bindFramebuffer(fb,F);gl.drawBuffers([gl.NONE]);gl.readBuffer(gl.NONE);
  gl.framebufferTexture2D(fb,gl.DEPTH_ATTACHMENT,tex2,map,0);checkFB();
  gl.viewport(0,0,n,n);gl.enable(gl.DEPTH_TEST);gl.clear(gl.DEPTH_BUFFER_BIT);use(shadeDepth);i('shadowPass',1);bind('leafMap',10,leafMap);
  v3('viewer',[0,-100,0]);prepare([0,0,0],[0,0,0],[1,1],true);draw();gl.bindFramebuffer(fb,null);
  gl.deleteFramebuffer(F);return map;
}
let shadowMap=bake();
function resize(){
  const ratio=opts.has('capture')?1:Math.min(2,Math.max(1.12,window.devicePixelRatio||1));
  const scale=Math.min(ratio,Math.sqrt((low?698000:3410000)/(innerWidth*innerHeight)));
  W=canvas.width=Math.max(2,Math.round(innerWidth*scale));H=canvas.height=Math.max(2,Math.round(innerHeight*scale));
  for(const t of [main,ref,travel,travelRef])discardTarget(t);
  main=target(W,H);const r=low?.359:.48;ref=target(Math.ceil(W*r),Math.ceil(H*r));travelTargets();
}
resize();window.addEventListener('resize',resize);
function setDetail(compact){
  if(low!==compact){
    low=compact;gl.deleteTexture(shadowMap);shadowMap=bake();resize();updateMaps().catch(()=>{});
  }
  $('quality').value=low?'low':'high';
}
