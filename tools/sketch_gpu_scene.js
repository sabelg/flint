// Single-queue WebGPU scene passes. No CPU readback or submission inside encode().
const FLINT_PLAN_BASE = /* wgsl */ `
struct Draw { center:vec4f, u:vec4f, v:vec4f, w:vec4f, pages:vec4u }
struct View { eye:vec4f, planes:array<vec4f,6>, lod:vec4f }
struct Args { count:u32, instances:u32, first:u32, base:i32, id:u32 }
@group(0) @binding(0) var<storage,read> draws:array<Draw>;
@group(0) @binding(1) var<storage,read> views:array<View>;
@group(0) @binding(2) var<storage,read_write> commands:array<Args>;
fn selectDraw(gid:vec3u)->Args{
  let i=gid.x;
  let item=draws[i];
  let toCenter=item.center.xyz-views[gid.y].eye.xyz;
  var depth=1.0;
  var enabled=1u;
  for(var k=0u;k<6u;k++){
    let plane=views[gid.y].planes[k];
    let r=abs(dot(plane.xyz,item.u.xyz))+abs(dot(plane.xyz,item.v.xyz))+abs(dot(plane.xyz,item.w.xyz));
    let d=dot(plane.xyz,toCenter);
    if(k==0u && views[gid.y].lod.x==0.){depth=max(.01,d-r);}
    let eps=.0001+1e-6*(dot(abs(plane.xyz*toCenter),vec3f(1))+abs(plane.w)+r);
    if(d+plane.w+r < -eps){enabled=0u;break;}
  }
  let error=views[gid.y].lod.y;
  let fine=item.pages.w>0u && (error==0. || item.center.w*views[gid.y].eye.w>error*depth);
  let page=select(item.pages.xy,item.pages.zw,fine);
  return Args(page.y,enabled,page.x,0,i);
}`;

const FLINT_PLAN_WGSL=FLINT_PLAN_BASE+`
@compute @workgroup_size(64) fn plan(@builtin(global_invocation_id) gid:vec3u){
  if(gid.x<arrayLength(&draws)){commands[gid.y*arrayLength(&draws)+gid.x]=selectDraw(gid);}
}`;

// Stable compaction within a workgroup. A run owns a disjoint section of
// the ID stream, so a changing frustum never requires atomics or CPU reads.
const FLINT_INSTANCE_WGSL=FLINT_PLAN_BASE+`
@group(0) @binding(3) var<storage,read> runs:array<vec2u>;
@group(0) @binding(4) var<storage,read_write> ids:array<u32>;
var<workgroup> enabled:array<u32,64>;
@compute @workgroup_size(64) fn plan(@builtin(global_invocation_id) gid:vec3u,
                                   @builtin(local_invocation_index) lane:u32){
  let i=gid.x;let n=arrayLength(&draws);
  var cmd:Args;
  if(i<n){cmd=selectDraw(gid);enabled[lane]=cmd.instances;}
  workgroupBarrier();
  if(i>=n){return;}
  let run=runs[i];
  if(run.y==0u){return;}
  let base=gid.y*n+i;
  var visible=0u;
  for(var j=0u;j<run.y;j++){
    if(enabled[lane+j]!=0u){ids[base+visible]=i+j;visible++;}
  }
  let slots=runs[n-1u].x+1u;
  commands[gid.y*slots+run.x]=Args(cmd.count,visible,cmd.first,0,base);
}`;

// Only use this for draws with one shared pipeline/material. A draw with a
// second LOD keeps its own slot. Runs stop at workgroup boundaries.
function flintInstanceRuns(table){
  if(!(table instanceof Float32Array)||!table.length||table.length%20)throw RangeError('Invalid draw table');
  const pages=new Uint32Array(table.buffer,table.byteOffset,table.length);
  const n=table.length/20,runs=new Uint32Array(2*n);
  let count=0;
  for(let i=0;i<n;){
    const a=i*20+16;
    let end=i+1;
    while(end<n&&end%64&&!pages[a+3]&&!pages[20*end+19]&&
          pages[a]===pages[20*end+16]&&pages[a+1]===pages[20*end+17])end++;
    runs[2*i+1]=end-i;
    for(let j=i;j<end;j++)runs[2*j]=count;
    i=end;count++;
  }
  // The ID lookup and workgroup barrier cost more than a few skipped
  // indirect draws. Use four workgroups of savings as a conservative
  // starting point. A caller with a measured crossover can force either path.
  return {runs,count,recommended:n-count>=4*64};
}

async function flintScenePipeline(device,code,entryPoint){
  const module=device.createShaderModule({label:'flint-'+entryPoint,code});
  return device.createComputePipelineAsync({label:'flint-'+entryPoint,layout:'auto',compute:{module,entryPoint}});
}

function flintSceneBuffer(device,size,usage=0,data=null){
  if(!Number.isSafeInteger(size)||size<=0||size%4||size>device.limits.maxStorageBufferBindingSize||size>device.limits.maxBufferSize)
    throw RangeError('Invalid GPU scene buffer size');
  const b=device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|usage});
  if(data)device.queue.writeBuffer(b,0,data);
  return b;
}

function flintSceneGroup(device,pipeline,buffers){
  return device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
    entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))});
}

// 20 words per immutable oriented box, 32 per view, five per indirect draw.
// An optional external command buffer can be owned by another renderer.
async function createFlintDrawPlan(device,table,capacity=1,external=null,{instanceIds=null,instance=false}={}){
  const n=table.length/20,limit=device.limits.maxComputeWorkgroupsPerDimension;
  if(!device.features.has('indirect-first-instance'))throw Error('GPU draw planning needs indirect-first-instance');
  if(!(table instanceof Float32Array)||!Number.isInteger(n)||n<1||Math.ceil(n/64)>limit||
    !Number.isInteger(capacity)||capacity<1||capacity>limit)throw RangeError('Invalid GPU draw plan dimensions');
  if(![false,true,'auto'].includes(instance))throw RangeError('Invalid instancing mode');
  const candidate=instance||instanceIds?flintInstanceRuns(table):null;
  // External ID storage means the consuming vertex shader always remaps.
  const groups=instance==='auto'&&!instanceIds&&!candidate.recommended?null:candidate;
  const slots=groups?.count??n;
  const bytes=20*slots*capacity,usage=GPUBufferUsage.INDIRECT|GPUBufferUsage.STORAGE;
  if(external&&(external.size<bytes||external.size>device.limits.maxStorageBufferBindingSize||
    (external.usage&usage)!==usage))throw Error('Invalid indirect storage');
  if(instanceIds&&(instanceIds===external||instanceIds.size<4*n*capacity||
    instanceIds.size>device.limits.maxStorageBufferBindingSize||!(instanceIds.usage&GPUBufferUsage.STORAGE)))
    throw Error('Invalid instance ID storage');
  const pipeline=await flintScenePipeline(device,groups?FLINT_INSTANCE_WGSL:FLINT_PLAN_WGSL,'plan');
  const draws=flintSceneBuffer(device,table.byteLength,0,table);
  let views,commands,group,runTable,ids,ready=0,encoded=0,closed=false;
  function destroy(){
    if(closed)return;
    closed=true;draws.destroy();views?.destroy();if(!external)commands?.destroy();
    runTable?.destroy();if(!instanceIds)ids?.destroy();
  }
  try{
    views=flintSceneBuffer(device,128*capacity);
    commands=external||flintSceneBuffer(device,bytes,GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_SRC);
    const buffers=[draws,views,commands];
    if(groups){
      runTable=flintSceneBuffer(device,groups.runs.byteLength,0,groups.runs);
      ids=instanceIds||flintSceneBuffer(device,4*n*capacity,GPUBufferUsage.COPY_SRC);
      buffers.push(runTable,ids);
    }
    group=flintSceneGroup(device,pipeline,buffers);
  }catch(e){destroy();throw e;}
  function checkView(view){
    if(closed||!Number.isInteger(view)||view<0||view>=encoded)throw RangeError('Invalid indirect view');
  }
  return {commands,views,instanceIds:ids,count:slots,objects:n,capacity,destroy,checkView,
    upload(rows){
      if(closed||!(rows instanceof Float32Array)||!rows.length||rows.length%32||rows.length>32*capacity)
        throw RangeError('Invalid view rows');
      device.queue.writeBuffer(views,0,rows);ready=rows.length/32;encoded=0;
    },
    encode(encoder,count=ready,descriptor={}){
      if(closed||!Number.isInteger(count)||count<1||count>ready)throw RangeError('Invalid view batch');
      const pass=encoder.beginComputePass(descriptor);
      pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(Math.ceil(n/64),count);pass.end();
      encoded=count;
    },
    draw(pass,view=0){
      checkView(view);
      for(let i=0;i<slots;i++)pass.drawIndexedIndirect(commands,(view*slots+i)*20);
    }
  };
}

const FLINT_FIELD_WGSL=/* wgsl */`
struct Config {
  dims:vec2u, spacing:f32, dt:f32,
  speed:f32, relax:f32, drag:f32, level:f32,
  pulse:f32, px:f32, py:f32, radius:f32,
  reset:u32, seed:f32, height:f32, topology:u32,
}
struct Vertex { pos_u:vec4f, normal_v:vec4f }
@group(0) @binding(0) var<uniform> cfg:Config;
@group(0) @binding(1) var<storage,read> src:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> dst:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> terrain:array<Vertex>;
@group(0) @binding(4) var<storage,read_write> water:array<Vertex>;
@group(0) @binding(5) var<storage,read_write> indices:array<u32>;
@group(0) @binding(6) var<storage,read_write> particles:array<vec4f>;
fn neighbors(i:u32,p:vec2u)->vec4u{
  let w=cfg.dims.x;
  return vec4u(select(i-1u,i,p.x==0u),select(i+1u,i,p.x+1u>=w),
    select(i-w,i,p.y==0u),select(i+w,i,p.y+1u>=cfg.dims.y));
}
@compute @workgroup_size(64) fn integrate(@builtin(global_invocation_id) gid:vec3u){
  let i=gid.x;
  if(i>=arrayLength(&src)){return;}
  let p=vec2u(i%cfg.dims.x,i/cfg.dims.x);
  let d=(vec2f(p)-vec2f(cfg.px,cfg.py))/cfg.radius;
  let weight=max(0.,1.-dot(d,d));
  let impulse=cfg.pulse*weight*weight;
  if(cfg.reset==1u){
    let ridge=sin(f32(p.x)*.173+cfg.seed)*cos(f32(p.y)*.121-cfg.seed);
    let hills=sin(f32(p.x+p.y)*.043+cfg.seed);
    dst[i]=vec4f(cfg.height*(.35*ridge+.65*hills),impulse,0,0);
    return;
  }
  let n=neighbors(i,p);let cell=src[i];
  let lap=src[n.x].xy+src[n.y].xy+src[n.z].xy+src[n.w].xy-4.*cell.xy;
  let k=cfg.speed/cfg.spacing;
  let velocity=(cell.z+cfg.dt*k*k*lap.y)*max(0.,1.-cfg.dt*cfg.drag);
  dst[i]=vec4f(cell.x+lap.x*cfg.relax,cell.y+cfg.dt*velocity+impulse,velocity,0);
}
@compute @workgroup_size(64) fn mesh(@builtin(global_invocation_id) gid:vec3u){
  let i=gid.x;
  if(i>=arrayLength(&src)){return;}
  let w=cfg.dims.x;let p=vec2u(i%w,i/w);
  let n=neighbors(i,p);
  let dx=src[n.x].xy-src[n.y].xy;let dz=src[n.z].xy-src[n.w].xy;
  let xz=vec2f(p)*cfg.spacing;let uv=vec2f(p)/vec2f(cfg.dims-vec2u(1u));
  terrain[i]=Vertex(vec4f(xz.x,src[i].x,xz.y,uv.x),vec4f(normalize(vec3f(dx.x,2.*cfg.spacing,dz.x)),uv.y));
  water[i]=Vertex(vec4f(xz.x,src[i].y+cfg.level,xz.y,uv.x),vec4f(normalize(vec3f(dx.y,2.*cfg.spacing,dz.y)),uv.y));
  if(cfg.topology!=0u && all(p+vec2u(1u)<cfg.dims)){
    let at=(p.y*(w-1u)+p.x)*6u;
    indices[at]=i;indices[at+1u]=i+w;indices[at+2u]=i+1u;
    indices[at+3u]=i+1u;indices[at+4u]=i+w;indices[at+5u]=i+w+1u;
  }
}
@compute @workgroup_size(64) fn collide(@builtin(global_invocation_id) gid:vec3u){
  let i=gid.x*3u;if(i+2u>=arrayLength(&particles)){return;}
  var p=particles[i];var v=particles[i+1u];
  let cell=vec2u(clamp(p.xz/cfg.spacing,vec2f(0),vec2f(cfg.dims-vec2u(1))));
  let h=src[cell.y*cfg.dims.x+cell.x];
  let floorY=max(h.x,h.y+cfg.level);
  if(p.y<floorY){p.y=floorY;v.y=abs(v.y)*.35;particles[i]=p;particles[i+1u]=v;}
}`;

// Record once per simulation tick, before scene drawing, on the same encoder.
// Each tick must be submitted before queueing another update to the uniforms.
async function createFlintGpuSurface(device,{width=128,height=128,spacing=1,seed=0,amplitude=2}={}){
  const cells=width*height,count=6*(width-1)*(height-1),groups=Math.ceil(cells/64);
  if(!Number.isInteger(width)||!Number.isInteger(height)||width<2||height<2||
    groups>device.limits.maxComputeWorkgroupsPerDimension||!(spacing>0)||
    ![spacing,seed,amplitude].every(Number.isFinite))throw RangeError('Invalid surface dimensions');
  const [integrate,mesh,collide]=await Promise.all(['integrate','mesh','collide'].map(k=>flintScenePipeline(device,FLINT_FIELD_WGSL,k)));
  const B=GPUBufferUsage,owned=[];
  const allocate=(size,usage=0)=>{
    const b=flintSceneBuffer(device,size,usage|B.COPY_SRC);owned.push(b);return b;
  };
  let closed=false;
  function destroy(){if(!closed)for(const b of owned)b.destroy();closed=true;}
  try{
    const fields=[allocate(16*cells),allocate(16*cells)];
    const terrain=allocate(32*cells,B.VERTEX),water=allocate(32*cells,B.VERTEX),indices=allocate(4*count,B.INDEX);
    const uniform=device.createBuffer({size:64,usage:B.UNIFORM|B.COPY_DST});owned.push(uniform);
    function bind(pipeline,entries){
      return device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:entries.map(([binding,buffer,size])=>({binding,resource:{buffer,size}}))});
    }
    const steps=fields.map((src,i)=>bind(integrate,[[0,uniform],[1,src],[2,fields[1-i]]]));
    const grids=fields.map(src=>bind(mesh,[[0,uniform],[1,src],[3,terrain],[4,water],[5,indices]]));
    let front=0,first=true,collisionGroups=null,previousBuffer,previousCount;
    const params=new Float32Array(16),words=new Uint32Array(params.buffer);
    function encode(encoder,{dt=1/60,speed=3,relax=0,drag=.4,level=0,pulse=0,px=width/2,py=height/2,radius=3,reset=false}={}){
      if(closed||![dt,speed,relax,drag,level,pulse,px,py,radius].every(Number.isFinite)||
        dt<0||speed<0||speed*dt/spacing>.7||relax<0||relax>.25||drag<0||radius<=0)
        throw RangeError('Invalid surface step or unstable time step');
      words[0]=width;words[1]=height;
      params.set([spacing,dt,speed,relax,drag,level,pulse,px,py,radius],2);
      words[12]=Number(first||reset);params[13]=seed;params[14]=amplitude;words[15]=Number(first);
      device.queue.writeBuffer(uniform,0,params);
      const pass=encoder.beginComputePass({label:'flint-surface'});
      pass.setPipeline(integrate);pass.setBindGroup(0,steps[front]);pass.dispatchWorkgroups(groups);
      front=1-front;first=false;
      pass.setPipeline(mesh);pass.setBindGroup(0,grids[front]);pass.dispatchWorkgroups(groups);pass.end();
    }
    function collideParticles(encoder,buffer,n){
      if(first||closed||!Number.isInteger(n)||n<0||48*n>buffer.size||48*n>device.limits.maxStorageBufferBindingSize||
        Math.ceil(n/64)>device.limits.maxComputeWorkgroupsPerDimension)throw RangeError('Invalid surface particles');
      if(!n)return;
      if(previousBuffer!==buffer||previousCount!==n){
        collisionGroups=fields.map(src=>bind(collide,[[0,uniform],[1,src],[6,buffer,48*n]]));
        previousBuffer=buffer;previousCount=n;
      }
      const pass=encoder.beginComputePass({label:'flint-surface-collision'});
      pass.setPipeline(collide);pass.setBindGroup(0,collisionGroups[front]);pass.dispatchWorkgroups(Math.ceil(n/64));pass.end();
    }
    return {encode,collideParticles,terrain,water,indices,indexCount:count,get field(){return fields[front]},destroy};
  }catch(err){destroy();throw err;}
}

const FLINT_POSE_WGSL=/* wgsl */`
struct Params { bones:u32, a:u32, b:u32, weight:f32 }
@group(0) @binding(0) var<uniform> cfg:Params;
@group(0) @binding(1) var<storage,read> clip:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> palette:array<vec4f>;
@compute @workgroup_size(64) fn samplePose(@builtin(global_invocation_id) gid:vec3u){
  let i=gid.x;let n=cfg.bones*4u;if(i>=n){return;}
  palette[i]=mix(clip[cfg.a*n+i],clip[cfg.b*n+i],cfg.weight);
}`;

async function createFlintGpuClip(device,palette,{matrices,bones,fps=30}){
  if(!(matrices instanceof Float32Array)||!Number.isInteger(bones)||bones<1||64*bones>palette.size||
    !matrices.length||matrices.length%(16*bones)||!Number.isFinite(fps)||fps<=0)throw RangeError('Invalid matrix clip');
  const frames=matrices.length/(16*bones);
  const pipeline=await flintScenePipeline(device,FLINT_POSE_WGSL,'samplePose');
  const clip=flintSceneBuffer(device,matrices.byteLength,0,matrices);
  const uniform=device.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
  const group=flintSceneGroup(device,pipeline,[uniform,clip,palette]);
  const words=new Uint32Array(4),params=new Float32Array(words.buffer);
  let closed=false;
  return {bones,frames,palette,encode(encoder,time){
    if(closed||!Number.isFinite(time*fps))throw Error('Invalid clip playback');
    const f=((time*fps)%frames+frames)%frames;
    words[0]=bones;words[1]=Math.floor(f);words[2]=(words[1]+1)%frames;params[3]=f-words[1];
    device.queue.writeBuffer(uniform,0,words);
    const pass=encoder.beginComputePass({label:'flint-resident-pose'});
    pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(Math.ceil(bones/16));pass.end();
  },destroy(){if(!closed){clip.destroy();uniform.destroy();closed=true}}};
}
