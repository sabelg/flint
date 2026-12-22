// Run with Node and Playwright. Pass a freshly baked Stage3D HTML file to
// additionally check the public viewer API and pack its actual display list.
const fs=require('node:fs'),http=require('node:http'),path=require('node:path');
const {chromium}=require('playwright');
const tools=path.resolve(__dirname,'../tools');
const fixture=process.argv[2];
const server=http.createServer((req,res)=>{
  if(req.url==='/')return res.end('<!doctype html><script src="/sketch_meshlets.js"></script><script src="/sketch_pick.js"></script><script src="/sketch_draws.js"></script>');
  // Hosted exports keep detailed meshes and textures beside the page.
  // Only the fixture's content-addressed pages belong to this server.
  if(fixture){
    const name=path.parse(fixture).name+'.assets';
    const prefix='/'+name+'/';
    if(req.url.startsWith(prefix)&&/^[a-f0-9]{64}\.deflate$/.test(req.url.slice(prefix.length))){
      const file=path.resolve(path.dirname(fixture),name,req.url.slice(prefix.length));
      if(!fs.existsSync(file)||!fs.statSync(file).isFile()||fs.realpathSync(file)!==file)
        return res.writeHead(404).end();
      res.setHeader('Content-Type','application/octet-stream');
      return fs.createReadStream(file).pipe(res);
    }
  }
  if(req.url.startsWith('/fixture')&&fixture){
    res.setHeader('Content-Type','text/html');
    return fs.createReadStream(fixture).pipe(res);
  }
  if(!/^\/(sketch_(meshlets|pick|draws)\.js|scene_stream\/[a-z]+\.mjs)$/.test(req.url))return res.writeHead(404).end();
  res.setHeader('Content-Type','text/javascript');
  fs.createReadStream(path.join(tools,req.url)).pipe(res);
});
async function streamTest(){
  const {loadScene,createPlanner,decodePage}=await import('/scene_stream/scene.mjs');
  const {publishSnapshot,filterColumns}=await import('/scene_stream/pack.mjs');
  const {createRenderer,drawMode,drawTableMode,selectionChanged,SMALL_DRAW_LIMIT}=await import('/scene_stream/renderer.mjs');
  check(drawMode(1,true)==='single'&&drawMode(2,false)==='fallback','single and no extension');
  check(drawMode(SMALL_DRAW_LIMIT,true)==='compact'&&drawMode(SMALL_DRAW_LIMIT+1,true)==='multi','draw ID table boundary');
  const caps=vectors=>({getParameter:()=>vectors});
  check(drawTableMode(caps(16),17,true).width===32&&drawTableMode(caps(15),17,true).mode==='multi','uniform capacity');
  check(drawTableMode(caps(264),1024,true).width===1024&&drawTableMode(caps(2048),1025,true).mode==='multi','packed size cap');
  check(drawTableMode(caps(512),64,false).mode==='fallback'&&drawTableMode(caps(512),64,true,false).mode==='multi','device fallbacks');
  const changed=selectionChanged(3);
  const list={visible:2,levels:[2,-1,2],order:[0,2]};
  check(changed(list,0)&&!changed(list,0),'reuse stable ordered commands');
  list.order.reverse();
  check(changed(list,0)&&!changed(list,0),'shared geometry still needs the correct draw ID');
  list.levels[2]=3;
  check(changed(list,0)&&changed(list,1)&&changed(list,1,1)&&!changed(list,1,1),'page, revision and address invalidation');
  list.visible=0;
  check(changed(list,1,1)&&!changed(list,1,1),'empty draw list');
  function check(ok,msg){if(!ok)throw Error(msg);}
  const sample={index:new Uint32Array([0,65536,10,4294967295,0]),uvs:new Int16Array([-32768,32767,222,-100]),normal:new Int8Array([-127,25,80,125,-120,18])};
  const {raw,layout}=filterColumns(sample),out=decodePage(raw,{layout:Object.fromEntries(Object.entries(layout).sort()),bytes:raw.length});
  for(const key in sample)check(out[key].join()===sample[key].join(),'column round trip');
  let refused=false;
  try{decodePage(raw.subarray(1),{layout,bytes:raw.length});}catch{refused=true;}
  check(refused,'truncated page');
  const positions=[],indices=[];
  for(let y=0;y<=40;y++)for(let x=0;x<=40;x++){
    positions.push(x/20-1,y/20-1,0);
    const i=y*41+x;
    if(x*y)indices.push(i-42,i-41,i,i-42,i,i-1);
  }
  const identity=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
  const view={eye:[0,0,3],forward:[0,0,-1],right:[1,0,0],up:[0,1,0],slope:1,aspect:1,halfHeight:0,far:1000,sun:[0,1,0]};
  const offset=identity.slice();offset[12]=2;
  const source={...view,meshes:[{positions,indices}],draws:[{id:0,matrix:identity},{id:0,matrix:offset,color:[1,.4,.3]}]};
  const files=await publishSnapshot(source,{grid:8});
  const manifest=JSON.parse(await files.get('scene.json').text());
  check(files.size===3&&manifest.meshes.length===1,'geometry dedup');
  const fine=manifest.meshes[0].fine.url;
  let requests=0,simulateError=false;
  async function fetcher(url){
    const name=new URL(url,location.href).pathname.slice(1);
    if(name===fine){requests++;if(simulateError)return new Response(null,{status:503});}
    const r=new Response(files.get(name));
    Object.defineProperty(r,'url',{value:new URL(url,location.href).href});
    return r;
  }
  const scene=await loadScene('/scene.json',{fetcher});
  const plan=createPlanner(scene);
  check(plan([0,0,100],128).coarse===2&&!requests,'distant LOD');
  check(!plan([0,0,3],128,{...view,forward:[0,0,1]}).visible,'rotated basis');
  check(plan([0,0,3],128,{...view,halfHeight:.5}).visible===1,'orthographic frustum');
  function context(){
    const c=document.createElement('canvas');c.width=c.height=128;
    return c.getContext('webgl2',{preserveDrawingBuffer:true,antialias:false});
  }
  const gl=context();
  let done;
  const event=()=>new Promise(r=>{done=r;});
  const player=createRenderer(gl,scene,{pixelError:0,invalidate:()=>done()});
  simulateError=true;
  const failed=event();
  const coarse=player.render(view.eye).triangles;
  await failed;
  check(player.stats.failed===1&&player.stats.pending===0,'nonblocking failure');
  player.retry();simulateError=false;
  const ready=event();
  player.render(view.eye);
  await Promise.all([ready,scene.refine(0),scene.refine(0)]);
  check(requests===2,'coalesced requests');
  const frame=player.render(view.eye);
  check(frame.triangles===6400&&coarse<frame.triangles&&player.stats.uploaded===player.stats.gpuBytes,'fine geometry');
  function pixels(){
    const p=new Uint8Array(128*128*4);
    gl.readPixels(0,0,128,128,gl.RGBA,gl.UNSIGNED_BYTE,p);
    check(gl.getError()===gl.NO_ERROR&&p[64*128*4+64*4]===255,'nonempty frame');
    return p;
  }
  const a=pixels(),mode=player.stats.mode;
  player.dispose();player.dispose();
  const table=createRenderer(gl,scene,{compactIds:false,pixelError:0});
  table.render(view.eye);
  const tablePixels=pixels();
  check(a.every((x,i)=>x===tablePixels[i]),'texture table pixel parity');
  if(gl.getExtension('WEBGL_multi_draw'))check(mode==='compact'&&table.stats.mode==='multi','both multi-draw modes');
  table.dispose();
  const fallback=createRenderer(gl,scene,{multiDraw:false,pixelError:0});
  fallback.render(view.eye);
  const b=pixels();check(a.every((x,i)=>x===b[i]),'fallback pixel parity');
  fallback.dispose();
  // One distant quad followed by coplanar quads. The last near quad must
  // still win LEQUAL, including across an ivec4 lane and a hidden object.
  const stack={...scene,draws:Array.from({length:19},(_,i)=>{
    const matrix=identity.slice();matrix[14]=i===0?-2:1;
    if(i===6)matrix[12]=30;
    return {...scene.draws[0],matrix,color:i===18?[1,0,0]:[0,1,0]};
  })};
  const ordered=createPlanner(stack,{frontToBack:true});
  const first=ordered(view.eye,128);
  check(first.visible===18&&first.order[0]===1&&first.order[16]===18&&first.order[17]===0,'front-to-back with stable ties');
  check(ordered(view.eye,128,{...view,halfHeight:2}).order[0]===1,'orthographic depth intervals');
  check(createPlanner(stack,{frontToBack:true,depthBits:0})(view.eye,128).order[0]===0,'no depth attachment');
  const nearly={...stack,draws:stack.draws.slice(0,2).map((d,i)=>{
    const matrix=identity.slice();matrix[14]=-800+i*.01;return {...d,matrix};
  })};
  check(createPlanner(nearly,{frontToBack:true})(view.eye,128).order[0]===0,'quantized depth tie');
  const sourceOrder=createRenderer(gl,stack,{frontToBack:false,compactIds:false,stream:false});
  sourceOrder.render(view.eye);
  const baseline=pixels();
  sourceOrder.dispose();
  const cached=createRenderer(gl,stack,{owned:true,stream:false,frontToBack:true});
  check(!cached.stats.instanced,'a mesh with multiple detail pages uses independent draws');
  cached.render(view.eye);
  check(pixels().every((x,i)=>x===baseline[i]),'packed ID and ordering parity');
  if(gl.getExtension('WEBGL_multi_draw'))check(cached.stats.packedIds===32,'packed uniforms');
  cached.render([.1,0,3]);
  check(cached.stats.commandBuilds===1&&cached.stats.commandReuses===1&&cached.stats.stateBinds===1,'camera-only update');
  check(pixels().some((x,i)=>x!==baseline[i]),'projection changed despite command reuse');
  cached.render(view.eye);
  gl.disable(gl.DEPTH_TEST);gl.useProgram(null);gl.bindVertexArray(null);
  gl.viewport(1,1,1,1);gl.enable(gl.SCISSOR_TEST);gl.scissor(0,0,0,0);
  gl.colorMask(false,false,false,false);gl.clearColor(1,0,1,1);
  cached.invalidateState();cached.render(view.eye);
  check(cached.stats.stateBinds===2&&pixels().every((x,i)=>x===baseline[i]),'restore after external GL use');
  gl.canvas.width=131;cached.render(view.eye);
  check(gl.getParameter(gl.VIEWPORT)[2]===131&&cached.stats.stateBinds===3,'automatic resize invalidation');
  gl.canvas.width=128;
  const moved=stack.draws.map(d=>d.matrix.slice());
  moved[0][14]=1.5;
  cached.setTransforms(moved);
  check(cached.render(view.eye).order[0]===0&&cached.stats.commandBuilds===2,'transform changes reorder commands');
  cached.dispose();
  // A repeated page can instance directly, including nonconsecutive draw IDs.
  // Compare all pixels against individual draws with the original shader.
  function instanceFrames(count,compactIds,emissive){
    const draws=stack.draws.slice(0,count).map((d,i)=>({
      ...d,matrix:d.matrix.slice(),emission:emissive&&i===count-1?[0,.1,.2]:[0,0,0]
    }));
    const repeated={...stack,draws,meshes:[{...stack.meshes[0],fine:null}],pages:[scene.pages[0]]};
    const eyes=[view.eye,[100,0,3],[30,0,3],[.2,0,3],view.eye];
    function frames(options){
      const player=createRenderer(gl,repeated,{stream:false,owned:true,compactIds,...options});
      try{
        const images=eyes.map(eye=>{
          player.render(eye);
          const pixels=new Uint8Array(128*128*4);
          gl.readPixels(0,0,128,128,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
          check(!gl.getError(),'instancing GL error');
          return pixels;
        });
        return {images,stats:player.stats};
      }finally{player.dispose();}
    }
    const reference=frames({multiDraw:false,specializeEmission:false,weldVertices:false});
    const candidate=frames({});
    check(candidate.stats.instanced&&candidate.stats.glow===emissive,'single page shader policy');
    check(!reference.stats.instanced&&reference.stats.glow,'individual reference shader');
    for(let i=0;i<eyes.length;i++)
      check(candidate.images[i].every((x,j)=>x===reference.images[i][j]),'instance ID and emission parity');
  }
  instanceFrames(10,true,false);
  instanceFrames(19,true,true);
  instanceFrames(19,false,false);
  const {mountScene}=await import('/scene_stream/viewer.mjs');
  const canvas=document.createElement('canvas');
  canvas.style.cssText='width:128px;height:128px';document.body.append(canvas);
  const viewer=await mountScene(canvas,'/scene.json',{fetcher,pixelRatio:1});
  viewer.setView({eye:[0,0,100]});
  await new Promise(requestAnimationFrame);
  check(viewer.stats.uploaded<viewer.stats.gpuBytes&&viewer.view.aspect===1,'responsive mount');
  viewer.setView({eye:[0,0,2]});
  for(let i=0;i<40&&viewer.stats.uploaded<viewer.stats.gpuBytes;i++)await new Promise(requestAnimationFrame);
  check(viewer.stats.uploaded===viewer.stats.gpuBytes,'asynchronous detail redraw');
  check(viewer.stats.stateBinds===1,'dedicated canvas retains GL state');
  viewer.invalidateState();await new Promise(requestAnimationFrame);
  check(viewer.stats.stateBinds===2,'viewer invalidation');
  viewer.dispose();canvas.remove();
  check(!viewer.stats,'mount teardown');
  // Camera turns, in-place mutations, fresh positions, and disabling cache
  // must produce the same visibility as the original scalar OBB test.
  const liveMesh={source:{positions}},mutable=identity.slice();
  const planners=[createFlintDrawPlanner(null),createFlintDrawPlanner(null,false)];
  for(let i=0;i<90;i++){
    const a=i*.08;
    const planes=flintClipPlanes(view.eye,[Math.sin(a),0,-Math.cos(a)],[Math.cos(a),0,Math.sin(a)],view.up,1,1,0,100);
    mutable[12]=4*Math.sin(a*2);
    if(i===43)liveMesh.source.positions=positions.map((n,j)=>j%3===0?n+2:n);
    for(const p of planners){
      check(Boolean(p.classify(planes,liveMesh,mutable))===flintVisibleInFrustum(planes,liveMesh,mutable),'live bounds');
    }
  }
  const wide=identity.slice();wide[12]=40;
  const dual=await publishSnapshot({...view,meshes:[source.meshes[0],source.meshes[0]],
    draws:[{id:0,matrix:identity},{id:1,matrix:wide,tex:1}],
    images:{1:{w:1,h:1,rgba:[127,126,125,255]}},
    clip:{fps:10,matrices:[[identity,wide],[wide,identity]]}},{grid:8,textureSize:4});
  const local=async url=>{
    const r=new Response(dual.get(new URL(url,location.href).pathname.slice(1)));
    Object.defineProperty(r,'url',{value:new URL(url,location.href).href});return r;
  };
  const dualScene=await loadScene('/scene.json',{fetcher:local});
  check(dualScene.pages[0]&&!dualScene.pages[2]&&!dualScene.loadedLayers[1],'defer hidden geometry and albedo');
  // Base and albedo arrivals do not necessarily change any selected IDs.
  const late=createRenderer(gl,dualScene,{stream:false,owned:true});
  const color=new Uint8Array(4);
  const center=()=>{
    late.render([40,0,3]);
    gl.readPixels(64,64,1,1,gl.RGBA,gl.UNSIGNED_BYTE,color);
    return color[0];
  };
  const empty=center();
  await dualScene.ensure(2);
  const white=center();
  await dualScene.layer(1);
  const shaded=center();
  check(empty<shaded&&shaded<white&&late.stats.commandBuilds===3,'late geometry and material uploads');
  dualScene.release(2);
  check(center()===empty,'released page no longer submitted');
  late.dispose();
  const {validateScene}=await import('/scene_stream/format.mjs');
  for(const mutate of [s=>s.meshes[0].base.offset=-1,s=>s.view.clip.matrices[0].pop()]){
    const broken=JSON.parse(await dual.get('scene.json').text());mutate(broken);
    let caught=false;try{validateScene(broken);}catch{caught=true;}check(caught,'invalid range or clip');
  }
  await dualScene.preload();
  const estimate=createRenderer(gl,dualScene,{stream:false});
  const {minimumBytes,fullBytes}=estimate.stats;
  estimate.dispose();
  const gpuBudgetBytes=Math.ceil((minimumBytes+fullBytes)/2);
  const bounded=createRenderer(gl,dualScene,{stream:false,ownPages:true,pixelError:0,gpuBudgetBytes});
  check(bounded.render(view.eye).triangles===3200&&!dualScene.pages[3],'evict unneeded detail');
  await dualScene.refine(1);
  check(bounded.render([40,0,3]).triangles===3200&&!dualScene.pages[1],'evict old view');
  await dualScene.refine(0);
  check(bounded.render(view.eye).triangles===3200&&bounded.stats.evictions===2,'reload detail');
  check(bounded.stats.generation>=3,'eviction invalidates command addresses');
  check(bounded.stats.totalGpuBytes<=gpuBudgetBytes&&gl.getError()===gl.NO_ERROR,'GPU capacity');
  bounded.setTransforms(dualScene.view.clip.matrices[1]);
  check(bounded.render(view.eye).levels[0]===-1,'animated visibility');
  bounded.dispose();
  // Same position and near-identical UV in one cell, with independent
  // chart and color discontinuities. Each needs a distinct vertex.
  const xy=positions.slice(0,3),expanded=positions.concat(xy,xy);
  const uv=new Float32Array(expanded.length/3*2),colors=new Uint8Array(expanded.length/3*4).fill(255);
  uv[uv.length-4]=.002;colors[colors.length-4]=0;
  const seam=await publishSnapshot({...view,meshes:[{positions:expanded,uvs:uv,colors,indices:indices.concat(1681,5,205,1682,5,205)}],
    draws:[{id:0,matrix:identity}]},{grid:8});
  const s=await loadScene('/scene.json',{fetcher:async url=>{
    const r=new Response(seam.get(new URL(url,location.href).pathname.slice(1)));
    Object.defineProperty(r,'url',{value:new URL(url,location.href).href});return r;
  }});
  const base=s.pages[0];
  check(s.meshes[0].fine&&base.color.includes(0)&&base.uvs.includes(66),'seam data');
  const visibleUV=new Set(Array.from(base.index,i=>base.uvs[2*i]+','+base.color[4*i]));
  check(visibleUV.size>=3,'seam vertices referenced');
  return {mode,coarse,fine:frame.triangles,requests};
}
async function gpuTest(){
  function check(ok,msg){if(!ok)throw Error(msg);}
  const adapter=await navigator.gpu?.requestAdapter();
  check(adapter?.features.has('indirect-first-instance'),'WebGPU indirect adapter missing');
  const device=await adapter.requestDevice({requiredFeatures:['indirect-first-instance']});
  const errors=[];
  device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
  device.pushErrorScope('validation');
  const identity=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
  const xform=new Float32Array(3*28);
  for(let i=0;i<3;i++)xform.set(identity,i*28);
  xform[28+12]=3;xform[56]=-2;xform[56+4]=.25;
  function init(data,usage){
    const b=device.createBuffer({size:data.byteLength,usage:usage|GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(b,0,data);return b;
  }
  const frame=init(new Float32Array(identity),GPUBufferUsage.UNIFORM);
  const transforms=init(xform,GPUBufferUsage.STORAGE);
  const pass=createFlintMeshletPass(device,frame,transforms);
  const mesh={source:{positions:[],indices:[]}};
  for(let i=0;i<4;i++){
    mesh.source.positions.push(i*10,0,0,i*10+1,0,0,i*10,1,0);
    mesh.source.indices.push(3*i,3*i+1,3*i+2);
  }
  check(flintBuildMeshlets(mesh,1)?.length===32&&!flintBuildMeshlets({...mesh,mutable:true},1),'automatic partition');
  const candidate={id:0,matrix:identity},gpuMesh={automaticMeshlets:true,indexCount:12288};
  const large={source:{positions:mesh.source.positions,indices:Array.from({length:12288},(_,i)=>3*Math.floor(i/3072)+i%3)}};
  const automatic={draw:candidate,gpuMesh},eligible=new Set([candidate]);
  const choose=(items,set,budget=64)=>flintSelectMeshlets(items,[large],[[-1,0,0,2]],set,budget);
  check(!choose([automatic],new Set()).length&&gpuMesh.meshlets===undefined,'inside stays direct');
  check(!choose([automatic],eligible,0).length&&!choose([automatic,automatic],eligible).length,'command cap and instancing');
  check(choose([automatic],eligible).length===1&&gpuMesh.meshlets.length===32,'partial visibility');
  const visible=[-.5,-.5,.1,0,.5,.5,.9,3],hidden=[2,1,.2,0,3,2,.7,3];
  const item=(boxes,slot=0)=>({gpuMesh:{meshlets:new Float32Array(boxes.flat())},slot});
  const first=item([visible]),second=item([hidden]);
  const pipeline=device.createRenderPipeline({layout:'auto',
    vertex:{module:device.createShaderModule({code:`
      @vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{
        return vec4f(array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3))[i],0.5,1);
      }`}),entryPoint:'vs'},
    fragment:{module:device.createShaderModule({code:'@fragment fn fs()->@location(0) vec4f{return vec4f(1,0,0,1);}'}),entryPoint:'fs',targets:[{format:'rgba8unorm'}]}});
  const target=device.createTexture({size:[4,4],format:'rgba8unorm',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
  const index=init(new Uint32Array([0,1,2]),GPUBufferUsage.INDEX);
  async function submit(items,expected,draw=false){
    const encoder=device.createCommandEncoder();
    const result=pass.prepare(encoder,items);
    let read;
    if(draw){
      const rp=encoder.beginRenderPass({colorAttachments:[{view:target.createView(),loadOp:'clear',storeOp:'store',clearValue:[0,0,0,1]}]});
      rp.setPipeline(pipeline);rp.setIndexBuffer(index,'uint32');rp.drawIndexedIndirect(result.commands,0);rp.end();
      read=device.createBuffer({size:256,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      encoder.copyTextureToBuffer({texture:target},{buffer:read,bytesPerRow:256},[1,1]);
    }
    device.queue.submit([encoder.finish()]);
    const error=await device.popErrorScope();
    check(!error,error?.message);device.pushErrorScope('validation');
    const v=await pass.visibility();
    check(v.visible===expected&&v.total===(result?.count||0),'visibility '+JSON.stringify(v)+' expected '+expected);
    if(read){
      await read.mapAsync(GPUMapMode.READ);
      check(new Uint8Array(read.getMappedRange())[0]===(expected?255:0),'indirect pixel');read.destroy();
    }
  }
  await submit([item(Array.from({length:71},(_,i)=>i%2?visible:hidden))],35);
  await submit([first,second],1,true);
  await submit([first,second],1,true);
  first.slot=1;await submit([first,second],0,true);
  await submit([item([[1,0,.4,0,1.2,.2,.6,3],[0,0,-2,0,1,1,-.1,3],[0,0,1.1,0,1,1,2,3]]),item([visible],2)],2);
  await submit([],0);
  const error=await device.popErrorScope();
  check(!error&&!errors.length,error?.message||errors.join());
  pass.destroy();device.destroy();return [adapter.info.vendor,adapter.info.architecture];
}
(async()=>{
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',
    args:['--use-angle=gl','--enable-unsafe-webgpu','--ignore-gpu-blocklist','--no-sandbox']});
  try{
    const p=await browser.newPage();
    p.on('pageerror',e=>console.error(e.message.slice(0,400)));
    const url='http://127.0.0.1:'+server.address().port;
    await p.goto(url);
    console.log('PASS WebGL streaming',await p.evaluate(streamTest));
    console.log('PASS WebGPU visibility and indirect draws',await p.evaluate(gpuTest));
    if(fixture){
      await p.goto(url+'/fixture?flintBackend=webgl2');
      await p.waitForFunction(()=>!!window.flintViewer?.getRenderSnapshot?.()?.draws.length,null,{timeout:12000});
      console.log('PASS snapshot',await p.evaluate(async()=>{
        const {publishSnapshot}=await import('/scene_stream/pack.mjs');
        const s=flintViewer.getRenderSnapshot();
        const first=s.draws[0];s.meshes[first.id].positions[0]=NaN;
        const fresh=await flintViewer.getRenderSnapshot({complete:true});
        const files=await publishSnapshot(fresh);
        return [fresh.draws.length,files.size];
      }));
    }
  }finally{await browser.close();server.close();}
})();
