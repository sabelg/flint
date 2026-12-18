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

// Global scene-wide bucketed compaction with parallel workgroup Blelloch prefix scan
// (or hardware `subgroupExclusiveAdd` when `subgroups` is available) and 1 global atomic
// per active bucket per workgroup. Eliminates the 64-element workgroup cutoff and serial scan!
function _flintBuildInstanceWGSL(useSubgroups){
  const header=useSubgroups?'enable subgroups;\n':'';
  return header+`
struct Draw { center:vec4f, u:vec4f, v:vec4f, w:vec4f, pages:vec4u }
struct View { eye:vec4f, planes:array<vec4f,6>, lod:vec4f }
struct Args { count:u32, instances:u32, first:u32, base:i32, id:u32 }
struct AtomicArgs { count:u32, instances:atomic<u32>, first:u32, base:i32, id:u32 }
struct BucketMeta { pageFirst:u32, pageCount:u32, idOffset:u32, capacity:u32 }

@group(0) @binding(0) var<storage,read> draws:array<Draw>;
@group(0) @binding(1) var<storage,read> views:array<View>;
@group(0) @binding(2) var<storage,read_write> commands:array<AtomicArgs>;
@group(0) @binding(3) var<storage,read> drawBuckets:array<u32>;
@group(0) @binding(4) var<storage,read_write> ids:array<u32>;
@group(0) @binding(5) var<storage,read> buckets:array<BucketMeta>;

var<workgroup> wgActiveBucket:atomic<u32>;
var<workgroup> wgCurBucket:u32;
var<workgroup> wgGlobalOff:u32;
var<workgroup> wgScan:array<u32,64>;
${useSubgroups?'var<workgroup> wgSgTotals:array<u32,16>;':''}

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
}

fn wgExclusiveScan(val:u32,lane:u32${useSubgroups?',sgIdx:u32,sgSize:u32':''})->vec2u{
${useSubgroups?`
  let sgOff=subgroupExclusiveAdd(val);
  let sgTot=subgroupAdd(val);
  let sgId=lane/sgSize;
  let numSg=(64u+sgSize-1u)/sgSize;
  if(sgIdx==0u){wgSgTotals[sgId]=sgTot;}
  workgroupBarrier();
  var sgBase=0u;
  var wgTot=0u;
  for(var s=0u;s<numSg;s++){
    let t=wgSgTotals[s];
    if(s<sgId){sgBase+=t;}
    wgTot+=t;
  }
  workgroupBarrier();
  return vec2u(sgBase+sgOff,wgTot);
`:`
  wgScan[lane]=val;
  workgroupBarrier();
  for(var stride=1u;stride<64u;stride<<=1u){
    let idx=(lane+1u)*(stride<<1u)-1u;
    if(idx<64u){wgScan[idx]+=wgScan[idx-stride];}
    workgroupBarrier();
  }
  let wgTot=wgScan[63u];
  workgroupBarrier();
  if(lane==0u){wgScan[63u]=0u;}
  workgroupBarrier();
  for(var stride=32u;stride>=1u;stride>>=1u){
    let idx=(lane+1u)*(stride<<1u)-1u;
    if(idx<64u){
      let t=wgScan[idx-stride];
      wgScan[idx-stride]=wgScan[idx];
      wgScan[idx]+=t;
    }
    workgroupBarrier();
  }
  let off=wgScan[lane];
  workgroupBarrier();
  return vec2u(off,wgTot);
`}
}

@compute @workgroup_size(64)
fn resetBuckets(@builtin(global_invocation_id) gid:vec3u){
  let b=gid.x;
  let slots=arrayLength(&buckets);
  if(b>=slots){return;}
  let n=arrayLength(&draws);
  let binfo=buckets[b];
  let cmdIdx=gid.y*slots+b;
  commands[cmdIdx].count=binfo.pageCount;
  atomicStore(&commands[cmdIdx].instances,0u);
  commands[cmdIdx].first=binfo.pageFirst;
  commands[cmdIdx].base=0;
  commands[cmdIdx].id=gid.y*n+binfo.idOffset;
}

@compute @workgroup_size(64)
fn plan(@builtin(global_invocation_id) gid:vec3u,
        @builtin(local_invocation_index) lane:u32
        ${useSubgroups?',@builtin(subgroup_invocation_id) sgIdx:u32,@builtin(subgroup_size) sgSize:u32':''}){
  let i=gid.x;
  let n=arrayLength(&draws);
  let slots=arrayLength(&buckets);
  if(lane==0u){atomicStore(&wgActiveBucket,0xffffffffu);}
  var vis=0u;
  var myBucket=0xffffffffu;
  var cmd=Args(0u,0u,0u,0,0u);
  if(i<n){
    cmd=selectDraw(gid);
    vis=cmd.instances;
    myBucket=drawBuckets[i];
  }
  workgroupBarrier();

  loop{
    if(vis!=0u){atomicMin(&wgActiveBucket,myBucket);}
    workgroupBarrier();
    if(lane==0u){wgCurBucket=atomicLoad(&wgActiveBucket);}
    let curB=workgroupUniformLoad(&wgCurBucket);
    if(curB==0xffffffffu){break;}

    let matchVis=select(0u,1u,vis!=0u && myBucket==curB);
    let scanRes=wgExclusiveScan(matchVis,lane${useSubgroups?',sgIdx,sgSize':''});
    let cmdIdx=gid.y*slots+curB;
    if(lane==0u){
      wgGlobalOff=atomicAdd(&commands[cmdIdx].instances,scanRes.y);
      atomicStore(&wgActiveBucket,0xffffffffu);
    }
    workgroupBarrier();

    if(matchVis!=0u){
      let binfo=buckets[curB];
      ids[gid.y*n+binfo.idOffset+wgGlobalOff+scanRes.x]=i;
      if(draws[i].pages.w>0u){
        commands[cmdIdx].count=cmd.count;
        commands[cmdIdx].first=cmd.first;
      }
      vis=0u;
    }
    workgroupBarrier();
  }
}`;
}

const FLINT_INSTANCE_WGSL=_flintBuildInstanceWGSL(false);
const FLINT_INSTANCE_SUBGROUPS_WGSL=_flintBuildInstanceWGSL(true);

// Scene-wide bucketing of identical (pageFirst, pageCount) draws with NO 64-draw workgroup cutoff.
// Draws with a second fine LOD keep their own dedicated bucket so coarse/fine switching stays exact.
function flintInstanceRuns(table){
  if(!(table instanceof Float32Array)||!table.length||table.length%20)throw RangeError('Invalid draw table');
  const pages=new Uint32Array(table.buffer,table.byteOffset,table.length);
  const n=table.length/20;
  const drawBuckets=new Uint32Array(n);
  const runs=new Uint32Array(2*n);
  const keyToBucket=new Map();
  const bucketFirst=[];
  const bucketCount=[];
  const bucketCap=[];

  for(let i=0;i<n;i++){
    const a=i*20+16;
    const pFirst=pages[a],pCount=pages[a+1],fineCount=pages[a+3];
    let b;
    if(fineCount>0){
      // Dedicated bucket for dynamic coarse/fine LOD draw
      b=bucketFirst.length;
      bucketFirst.push(pFirst);
      bucketCount.push(pCount);
      bucketCap.push(1);
    }else{
      const key=`${pFirst}:${pCount}`;
      b=keyToBucket.get(key);
      if(b===undefined){
        b=bucketFirst.length;
        keyToBucket.set(key,b);
        bucketFirst.push(pFirst);
        bucketCount.push(pCount);
        bucketCap.push(1);
      }else{
        bucketCap[b]++;
      }
    }
    drawBuckets[i]=b;
    runs[2*i]=b;
  }

  const count=bucketFirst.length;
  const buckets=new Uint32Array(count*4);
  let idOffset=0;
  for(let b=0;b<count;b++){
    buckets[b*4]=bucketFirst[b];
    buckets[b*4+1]=bucketCount[b];
    buckets[b*4+2]=idOffset;
    buckets[b*4+3]=bucketCap[b];
    idOffset+=bucketCap[b];
  }
  // Populate legacy runs[2*i+1] with contiguous run lengths for diagnostic inspection
  for(let i=0;i<n;){
    let end=i+1;
    while(end<n&&drawBuckets[end]===drawBuckets[i])end++;
    runs[2*i+1]=end-i;
    i=end;
  }
  return {runs,drawBuckets,buckets,count,recommended:n-count>=4*64};
}

async function flintScenePipeline(device,code,entryPoint,layout='auto'){
  const module=device.createShaderModule({label:'flint-'+entryPoint,code});
  return device.createComputePipelineAsync({label:'flint-'+entryPoint,layout,compute:{module,entryPoint}});
}

function flintSceneBuffer(device,size,usage=0,data=null){
  if(!Number.isSafeInteger(size)||size<=0||size%4||size>device.limits.maxStorageBufferBindingSize||size>device.limits.maxBufferSize)
    throw RangeError('Invalid GPU scene buffer size');
  const b=device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|usage});
  if(data)device.queue.writeBuffer(b,0,data);
  return b;
}

function flintSceneGroup(device,pipelineOrLayout,buffers){
  const layout=typeof pipelineOrLayout.getBindGroupLayout==='function'
    ?pipelineOrLayout.getBindGroupLayout(0):pipelineOrLayout;
  return device.createBindGroup({layout,
    entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))});
}

// 20 words per immutable oriented box, 32 per view, five per indirect draw.
// An optional external command buffer can be owned by another renderer.
async function createFlintDrawPlan(device,table,capacity=1,external=null,{instanceIds=null,instance=false,useSubgroups='auto'}={}){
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
  const subgroupsEnabled=useSubgroups==='auto'?Boolean(device.features?.has?.('subgroups')):Boolean(useSubgroups);
  let pipeline,resetPipeline=null,bgl=null;
  if(groups){
    bgl=device.createBindGroupLayout({
      label:'flint-draw-plan-bgl',
      entries:[
        {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
        {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
        {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
        {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
        {binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
        {binding:5,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
      ],
    });
    const pLayout=device.createPipelineLayout({bindGroupLayouts:[bgl]});
    const wgsl=subgroupsEnabled?FLINT_INSTANCE_SUBGROUPS_WGSL:FLINT_INSTANCE_WGSL;
    const mod=device.createShaderModule({label:subgroupsEnabled?'flint-plan-subgroups':'flint-plan-blelloch',code:wgsl});
    [resetPipeline,pipeline]=await Promise.all([
      device.createComputePipelineAsync({label:'flint-resetBuckets',layout:pLayout,compute:{module:mod,entryPoint:'resetBuckets'}}),
      device.createComputePipelineAsync({label:'flint-plan',layout:pLayout,compute:{module:mod,entryPoint:'plan'}}),
    ]);
  }else{
    pipeline=await flintScenePipeline(device,FLINT_PLAN_WGSL,'plan');
  }
  const draws=flintSceneBuffer(device,table.byteLength,0,table);
  let views,commands,group,drawBucketBuf,bucketMetaBuf,ids,ready=0,encoded=0,closed=false;
  function destroy(){
    if(closed)return;
    closed=true;draws.destroy();views?.destroy();if(!external)commands?.destroy();
    drawBucketBuf?.destroy();bucketMetaBuf?.destroy();if(!instanceIds)ids?.destroy();
  }
  try{
    views=flintSceneBuffer(device,128*capacity);
    commands=external||flintSceneBuffer(device,bytes,GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_SRC);
    const buffers=[draws,views,commands];
    if(groups){
      drawBucketBuf=flintSceneBuffer(device,groups.drawBuckets.byteLength,0,groups.drawBuckets);
      ids=instanceIds||flintSceneBuffer(device,4*n*capacity,GPUBufferUsage.COPY_SRC);
      bucketMetaBuf=flintSceneBuffer(device,groups.buckets.byteLength,0,groups.buckets);
      buffers.push(drawBucketBuf,ids,bucketMetaBuf);
    }
    group=flintSceneGroup(device,bgl||pipeline,buffers);
  }catch(e){destroy();throw e;}
  function checkView(view){
    if(closed||!Number.isInteger(view)||view<0||view>=encoded)throw RangeError('Invalid indirect view');
  }
  return {commands,views,instanceIds:ids,count:slots,objects:n,capacity,subgroupsEnabled:Boolean(groups&&subgroupsEnabled),destroy,checkView,
    upload(rows){
      if(closed||!(rows instanceof Float32Array)||!rows.length||rows.length%32||rows.length>32*capacity)
        throw RangeError('Invalid view rows');
      device.queue.writeBuffer(views,0,rows);ready=rows.length/32;encoded=0;
    },
    encode(encoder,count=ready,descriptor={}){
      if(closed||!Number.isInteger(count)||count<1||count>ready)throw RangeError('Invalid view batch');
      const pass=encoder.beginComputePass(descriptor);
      if(resetPipeline){
        pass.setPipeline(resetPipeline);pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(Math.ceil(slots/64),count);
      }
      pass.setPipeline(pipeline);pass.setBindGroup(0,group);
      pass.dispatchWorkgroups(Math.ceil(n/64),count);
      pass.end();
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
