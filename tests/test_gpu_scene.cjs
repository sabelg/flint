'use strict';
// Hardware-only regression. Run from the worktree root with Playwright.
const {chromium}=require('playwright'),http=require('node:http'),assert=require('node:assert/strict');
(async()=>{
  const server=http.createServer((req,res)=>{res.setHeader('Content-Type','text/html');res.end('<canvas width="256" height="144"></canvas>')});
  await new Promise(ok=>server.listen(0,'127.0.0.1',ok));
  let browser;
  try{
    browser=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
      args:['--no-sandbox','--enable-unsafe-webgpu','--use-angle=gl','--ignore-gpu-blocklist']});
    const page=await browser.newPage(),failures=[];
    page.on('pageerror',e=>failures.push(e.message));
    page.on('console',m=>{if(['warning','error'].includes(m.type()))failures.push(m.text().slice(0,450))});
    await page.goto('http://127.0.0.1:'+server.address().port);
    // Use the same scope, script order and exports as an actual packaged sketch.
    const runtime=require('node:child_process').execFileSync('python3',['-c',`
from pathlib import Path
from tools.sketch_web import CORE_RUNTIME_FILES, wrap_scoped_runtime
print(wrap_scoped_runtime(chr(10).join((Path("tools")/f).read_text() for f in CORE_RUNTIME_FILES)))
`],{encoding:'utf8',maxBuffer:8<<20});
    await page.addScriptTag({content:runtime});
    const check=await page.evaluate(async()=>{
      const adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
      if(!adapter||adapter.info.isFallbackAdapter)throw Error('Hardware WebGPU required');
      const device=await adapter.requestDevice({requiredFeatures:['indirect-first-instance']});
      device.pushErrorScope('validation');
      const {createFlintDrawPlan,createFlintWebGPUComputeEngine,createFlintWebGPURenderer,flintInstanceRuns}=FlintWebRuntime;
      const plan=await createFlintDrawPlan(device,new Float32Array(20),2);
      const rows=new Float32Array(64),partial=device.createCommandEncoder();
      const mustReject=view=>{
        try{plan.draw(null,view)}catch(e){if(e instanceof RangeError)return;throw e}
        throw Error('Unencoded view accepted');
      };
      plan.upload(rows);mustReject(0);
      plan.encode(partial,1);mustReject(1);
      device.queue.submit([partial.finish()]);
      plan.upload(rows);mustReject(0);plan.destroy();
      async function read(buffer,Type=Float32Array){
        const b=device.createBuffer({size:buffer.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const e=device.createCommandEncoder();e.copyBufferToBuffer(buffer,0,b,0,b.size);device.queue.submit([e.finish()]);
        await b.mapAsync(GPUMapMode.READ);
        const result=new Type(b.getMappedRange().slice(0));b.destroy();return result;
      }
      // A fine page splits a run. Exercise an offset table, a workgroup
      // boundary, hidden objects at the start and a partial final group.
      const table=new Float32Array(20*66+1).subarray(1);
      const bits=new Uint32Array(table.buffer,table.byteOffset,table.length);
      for(let i=0;i<66;i++){
        bits.set([2,9,0,0],20*i+16);
        table[20*i]=i%3?1:-1;
      }
      bits.set([15,12],20*3+18);
      const groups=flintInstanceRuns(table);
      if(groups.recommended||groups.count!==4||groups.runs[1]!==3||groups.runs[7]!==1||
          groups.runs[9]!==60||groups.runs[129]!==2)throw Error('Invalid instance groups');
      const small=await createFlintDrawPlan(device,table,1,null,{instance:'auto'});
      if(small.count!==66||small.instanceIds)throw Error('Should preserve direct indexing');
      small.destroy();
      const big=await createFlintDrawPlan(device,new Float32Array(20*512),1,null,{instance:'auto'});
      if(big.count!==8||!big.instanceIds)throw Error('Expected instancing for large runs');
      big.destroy();
      const compact=await createFlintDrawPlan(device,table,2,null,{instance:true});
      const cam=new Float32Array(64);cam[4]=1;cam[36]=-1;
      compact.upload(cam);
      const cmd=device.createCommandEncoder();compact.encode(cmd);device.queue.submit([cmd.finish()]);
      const args=await read(compact.commands,Uint32Array),ids=await read(compact.instanceIds,Uint32Array);
      for(let view=0;view<2;view++){
        const visible=[];
        for(let k=0;k<4;k++){
          const off=(view*4+k)*5;
          if(k===1&&(args[off]!==12||args[off+2]!==15))throw Error('Lost fine page');
          for(let j=0;j<args[off+1];j++)visible.push(ids[args[off+4]+j]);
        }
        const expected=Array.from({length:66},(_,i)=>i).filter(i=>view?i%3===0:i%3!==0);
        if(visible.join()!==expected.join())throw Error('Unstable instance order');
      }
      compact.destroy();
      const config={width:11,height:9,seed:1,amplitude:0.1};
      const step={pulse:1,px:5,py:4,radius:1,dt:0.05,level:2,drag:0,speed:2,relax:.1};
      const rest=new Float32Array(16*3),ints=new Uint32Array(rest.buffer);
      for(let i=0;i<3;i++){
        rest.set([i,0,0,.3,0,1,0,.7],i*16);ints[i*16+9]=1;rest.set([.25,.75,0,0],i*16+12);
      }
      const matrices=new Float32Array(64);
      for(let i=0;i<4;i++)for(let k=0;k<4;k++)matrices[i*16+k*5]=1;
      matrices[60]=4;
      async function resources(engine){
        engine.uploadSkinRest(rest);
        const clip=await engine.createAnimationClip({matrices,bones:2,fps:1});
        const grid=await engine.createSurface(config);
        return {clip,grid};
      }
      const opts={maxSkinVerts:128,maxBones:4,particleCount:64,maxFoliage:64};
      const engine=await createFlintWebGPUComputeEngine(device,opts);
      // Cross a workgroup boundary, include padding and replace all depth
      // keys between frames. Verify both schedules against a CPU sort.
      const splats=new Float32Array(79*16);
      const splatDataBuffer=device.createBuffer({size:splats.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
      const splatIndexBuffer=device.createBuffer({size:128*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
      for(const groupSplatSort of [true,false,true]){
        const count=groupSplatSort?79:73;
        const dir=groupSplatSort?1:-1;
        for(let i=0;i<count;i++)splats[16*i+2]=((17*i+count)%83)*dir;
        device.queue.writeBuffer(splatDataBuffer,0,splats);
        const sort=device.createCommandEncoder();
        const sorted=engine.dispatchSplatSort(sort,{count,forward:[0,0,1],splatDataBuffer,splatIndexBuffer,groupSplatSort});
        if(sorted.paddedN!==128||sorted.passes!==29||sorted.computePasses!==(groupSplatSort?1:29))
          throw Error('Incorrect grouped sort schedule');
        device.queue.submit([sort.finish()]);
        const actual=await read(splatIndexBuffer,Uint32Array);
        const expected=Array.from({length:count},(_,i)=>i).sort((a,b)=>splats[16*b+2]-splats[16*a+2]);
        if(expected.some((id,i)=>actual[i]!==id))throw Error('Animated splat depth order');
      }
      splatIndexBuffer.destroy();splatDataBuffer.destroy();
      const {clip,grid}=await resources(engine);
      let rejected=0;
      try{grid.encode(device.createCommandEncoder(),{...step,dt:2})}catch(e){if(e instanceof RangeError)rejected++}
      const particles=new Float32Array(12*64);
      particles.set([5,0,4,1,0,-1,0,.4,1,1,1,.5]);
      device.queue.writeBuffer(engine.getGpuBuffers().particleBuf,0,particles);
      for(let i=0;i<2;i++){
        const enc=device.createCommandEncoder();
        grid.encode(enc,{...step,pulse:1-i});
        engine.dispatchParticles64K(enc,{count:64,groundY:-50,dt:.02});
        grid.collideParticles(enc,engine.getGpuBuffers().particleBuf,64);
        engine.dispatchSkinning(enc,{clip,time:i*.5});
        device.queue.submit([enc.finish()]);
      }
      const center=4*11+5;
      const [land,wave,indices,particle,skin]=await Promise.all([
        read(grid.terrain),read(grid.water),read(grid.indices,Uint32Array),read(engine.getGpuBuffers().particleBuf),read(engine.getGpuBuffers().skinOutBuf)]);
      const error=await device.popErrorScope();if(error)throw Error(error.message);
      if(![land,wave,particle,skin].every(arr=>arr.every(Number.isFinite)))throw Error('Non-finite GPU data');
      const offsets=[0,11,1,1,11,12];
      for(let i=0;i<indices.length;i++){
        const q=Math.floor(i/6);
        if(indices[i]!==q+Math.floor(q/10)+offsets[i%6])throw Error('Unexpected grid topology');
      }
      const result={rejected,triangles:indices.length/3,lastIndex:Math.max(...indices),wave:wave[8*center+1],
        neighbor:wave[8*(center+1)+1],land:land[1],particle:particle[1],skin:skin[0],ny:skin[5],u:skin[3]};
      engine.dispose();device.destroy();
      const renderer=await createFlintWebGPURenderer(document.querySelector('canvas'));
      if(!renderer)throw Error('Live WebGPU renderer unavailable');
      const live=await renderer.initComputeEngine(opts),work=await resources(live);
      renderer.setComputeWorkload({surface:{...step,grid:work.grid},particles:{count:64},skinning:{clip:work.clip,vertexCount:3}});
      for(let i=0;i<3;i++)renderer.renderFrame({time:.5*i});
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      const stats=renderer.getStats();
      result.draws=stats.computeDraws;result.dispatches=stats.computeDispatches;
      // Compute extensions with their own queue writes must stay ordered.
      const submits=stats.frameSubmissions;
      renderer.renderViews([{time:2},{time:2.5}]);
      if(renderer.getStats().frameSubmissions!==submits+2||renderer.getStats().batchedViews)
        throw Error('External compute writes entered a shared encoder');
      renderer.dispose();

      // Include an attribute seam, odd index count and a subsequent mutable
      // replacement. Test the real sun depth map and post-processed image.
      const makeTexture=GPUDevice.prototype.createTexture,configure=GPUCanvasContext.prototype.configure;
      let shadow;
      GPUDevice.prototype.createTexture=function(desc){
        if(desc.format==='depth32float'&&desc.size[0]===1024){
          shadow=makeTexture.call(this,{...desc,usage:desc.usage|GPUTextureUsage.COPY_SRC});
          return shadow;
        }
        return makeTexture.call(this,desc);
      };
      GPUCanvasContext.prototype.configure=function(desc){
        configure.call(this,{...desc,usage:GPUTextureUsage.COPY_SRC|GPUTextureUsage.RENDER_ATTACHMENT});
      };
      async function snapshot(compactIndices){
        const canvas=document.createElement('canvas');canvas.width=256;canvas.height=144;
        const gpu=await createFlintWebGPURenderer(canvas,{compactIndices,instanceColors:compactIndices,
          renderBundles:compactIndices,profile:true});
        const d=globalThis.flintWebGPUDevice;
        d.pushErrorScope('validation');
        const mesh={source:{
          positions:new Float32Array([-.8,-.8,.4, .8,-.8,.4, -.8,.8,.4, -.8,.8,.4, .8,-.8,.4, .8,.8,.4]),
          colors:new Uint8Array([255,0,0,255,255,0,0,255,255,0,0,255,0,0,255,255,0,0,255,255,0,0,255,255]),
          indices:new Uint32Array([0,1,2,3,4,5,0,1,2])
        }};
        const uploaded=gpu.uploadMesh(0,mesh);
        if(uploaded.indexCount!==9||uploaded.indexBuffer.size!==(compactIndices?20:36)||
           !!uploaded.shadowIndexBuffer!==compactIndices)throw Error('Unexpected index layout');
        const copy=(x,color,emission)=>({id:0,color,emission,
          matrix:[.6,0,0,0, 0,.6,0,0, 0,0,1,0, x,0,0,1]});
        const draws=[copy(-.4,[.3,1,.9],[0,.3,0]),copy(.4,[.8,.2,.1],[.2,0,.2])];
        for(let i=0;i<3;i++){
          draws[0].matrix[12]=-.3-.1*i;draws[1].color[0]=.4+.2*i;
          gpu.renderFrame({draws,geometry:[mesh]});
        }
        const cached=gpu.getStats();
        if(compactIndices && (cached.bundleHits<2||cached.instancedDraws!==2||cached.drawCalls!==1))
          throw Error('Opaque bundle or color instancing not used '+JSON.stringify(cached));
        if(!compactIndices && (cached.bundleHits||cached.drawCalls!==2))throw Error('Expected direct draws');
        const output=canvas.getContext('webgpu').getCurrentTexture();
        const a=d.createBuffer({size:4*(1024*1024+256*144),usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
        const enc=d.createCommandEncoder();
        enc.copyTextureToBuffer({texture:shadow,aspect:'depth-only'},{buffer:a,bytesPerRow:4096},[1024,1024]);
        enc.copyTextureToBuffer({texture:output},{buffer:a,bytesPerRow:1024,offset:4*1024*1024},[256,144]);
        d.queue.submit([enc.finish()]);await a.mapAsync(GPUMapMode.READ);
        const words=new Uint32Array(a.getMappedRange().slice(0));a.destroy();
        for(let i=0;i<30&&!gpu.getStats().profiledFrame;i++)await new Promise(requestAnimationFrame);
        const profile=gpu.getStats();
        if(!profile.profiledFrame||!(profile.gpuFrameMs>0)||profile.gpuPassesSkipped||
            !(profile.gpuPassMs.main>0&&profile.gpuPassMs.shadow>0&&profile.gpuPassMs.post>0))
          throw Error('Missing pass timestamps '+JSON.stringify(profile));
        const hits=profile.bundleHits;
        gpu.renderFrame({draws:draws.slice(0,1),geometry:[mesh]});
        if(gpu.getStats().bundleHits!==hits)throw Error('Reused stale instance count');
        mesh.mutable=true;
        const dynamic=gpu.uploadMesh(0,mesh);
        if(dynamic.indexFormat!=='uint32'||dynamic.shadowIndexBuffer||
           gpu.uploadMesh(0,mesh).indexBuffer!==dynamic.indexBuffer)throw Error('Mutable index reuse');
        if(compactIndices){
          // An effect registered after rendering must see the preceding
          // main target on its first frame, even after several skipped copies.
          async function pixel(frame){
            gpu.renderFrame(frame);
            const target=canvas.getContext('webgpu').getCurrentTexture();
            const readback=d.createBuffer({size:4,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
            const cmd=d.createCommandEncoder();
            cmd.copyTextureToBuffer({texture:target,origin:[128,72]}, {buffer:readback}, [1,1]);
            d.queue.submit([cmd.finish()]);
            await readback.mapAsync(GPUMapMode.READ);
            const word=new Uint32Array(readback.getMappedRange())[0];readback.destroy();
            return word;
          }
          const solid=emission=>({draws:[{id:0,emission}],geometry:[mesh],
            lookdevState:{imageEffectsEnabled:false,bloomIntensity:0}});
          const red=await pixel(solid([4,0,0])),green=await pixel(solid([0,4,0]));
          if(red===green||gpu.getStats().historyCopies)throw Error('Expected distinct frames without history');
          await gpu.registerImageEffect({name:'previous',wgsl:`
            @group(0) @binding(3) var previous: texture_2d<f32>;
            @vertex fn vs_image_effect(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
              let uv=vec2f(f32((i<<1u)&2u),f32(i&2u));
              return vec4f(uv*2.0-1.0,0.0,1.0);
            }
            @fragment fn fs_image_effect(@builtin(position) p:vec4f) -> @location(0) vec4f {
              return textureLoad(previous,vec2i(p.xy),0);
            }`});
          const previous={lookdevState:{bloomIntensity:0}};
          if(await pixel(previous)!==green||gpu.getStats().historyCopies!==2)
            throw Error('First effect lost the previous frame');
          await pixel(solid([4,0,0]));
          if(await pixel(previous)!==red||gpu.getStats().historyCopies!==4)
            throw Error('Disabled effect did not retain history');
          const cold=await pixel({...previous,width:160,height:96});
          if(cold===red||gpu.getStats().historyCopies!==5)throw Error('Stale history after resize');
        }
        const problem=await d.popErrorScope();if(problem)throw Error(problem.message);
        gpu.dispose();return words;
      }
      try{
        const before=await snapshot(false),after=await snapshot(true);
        let filled=0;
        for(let i=0;i<before.length;i++){
          if(before[i]!==after[i])throw Error('Live shading or shadow mismatch '+i);
          if(i<1024*1024&&before[i]!==0x3f800000)filled++;
        }
        if(!filled||new Set(after.subarray(1024*1024)).size<2)throw Error('Empty shadow or frame');
        result.shadowPixels=filled;
      }finally{
        GPUDevice.prototype.createTexture=makeTexture;GPUCanvasContext.prototype.configure=configure;
      }
      // Non-power-of-two depth pyramid. Both draws are inside the frustum.
      // Only the depth hierarchy can hide the rear rectangle.
      const screen=document.createElement('canvas');screen.width=257;screen.height=149;
      const configZ={hierarchicalZ:true,renderBundles:true,profile:true};
      const z=await createFlintWebGPURenderer(screen,configZ);
      const dev=globalThis.flintWebGPUDevice;
      dev.pushErrorScope('validation');
      const rect=(s,d)=>({source:{positions:new Float32Array([-s,-s,d,s,-s,d,s,s,d,-s,s,d]),
        indices:new Uint32Array([0,1,2,0,2,3])}});
      const geometry=[rect(1,.2),rect(.2,.7)],draws=[{id:0},{id:1}];
      const submit=async(rearVisible,eye=[0,0,0],frame={})=>{
        z.renderFrame({draws,geometry,width:257,height:149,eye,frame});
        const count=await z.getMeshletVisibility();
        // The near rectangle was already shaded. Only the rear range is indirect.
        if(count.visible!==rearVisible||count.total!==1||!z.getStats().hierarchicalZ)
          throw Error('Depth hierarchy mismatch '+JSON.stringify([rearVisible,count,z.getStats()]));
      };
      await submit(0);await submit(0);
      if(z.getStats().shadowHits!==1||z.getStats().specializedDraws!==2||
         z.getStats().earlyDraws!==2)throw Error('Missing optimized opaque path');
      draws[0].matrix=[1,0,0,0, 0,1,0,0, 0,0,1,0, .97,0,0,1];
      await submit(1);
      await submit(1,[1,0,0]);
      await submit(1,[1,0,0],{sun:[1,.5,.3]});
      if(z.getStats().shadowRenders!==4)throw Error('Stale light or caster');
      geometry[0]=rect(.1,.3);
      await submit(1,[1,0,0],{sun:[1,.5,.3]});
      if(z.getStats().shadowRenders!==5)throw Error('Stale geometry cache');
      draws[0].surface=[.5,0,.999,0];
      z.renderFrame({draws,geometry,width:259,height:151});
      if(z.getStats().depthPrefix||z.getStats().hierarchicalZ)throw Error('Unsafe alpha depth seed');
      draws[0].surface[2]=1;
      z.renderFrame({draws,geometry,width:259,height:151});
      if((await z.getMeshletVisibility()).visible!==1)throw Error('Stale pyramid after resize');
      configZ.hierarchicalZ=undefined;
      z.renderFrame({draws,geometry,width:259,height:151});
      if(z.getStats().depthPrefix)throw Error('Tiny scene scheduled a depth hierarchy');
      const cover=rect(1,.2),hidden=rect(.2,.7);
      const repeated=new Uint32Array(19200);
      for(let i=0;i<repeated.length;i+=6)repeated.set(hidden.source.indices,i);
      hidden.source.indices=repeated;
      const heavy={draws:Array.from({length:32},(_,i)=>({id:i<16?0:1})),
        geometry:[cover,hidden],width:257,height:149};
      z.renderFrame(heavy);
      const auto=await z.getMeshletVisibility();
      if(auto.total!==16||auto.visible!==0||z.getStats().depthPrefix!==16)
        throw Error('Automatic hierarchy did not reject hidden ranges');
      configZ.hierarchicalZ=configZ.earlyDepth=configZ.specialize=configZ.shadowCache=false;
      const prior=z.getStats().shadowRenders;
      z.renderFrame(heavy);
      const disabled=z.getStats();
      if(disabled.hierarchicalZ||disabled.earlyDraws||disabled.specializedDraws||disabled.shadowRenders!==prior+1)
        throw Error('Optimization flags did not restore ordinary shading');
      configZ.earlyDepth=configZ.specialize=true;
      const stable={draws:[{id:0,color:[1,.5,.25]},{id:1}],geometry,width:257,height:149,
        lookdevState:{bloomIntensity:.2}};
      z.renderFrame(stable);
      const initial=z.getStats();
      z.renderFrame(stable);
      const steady=z.getStats();
      if(steady.uploadBytes!==initial.uploadBytes||steady.uploadSkips===initial.uploadSkips||
         steady.fastDraws-initial.fastDraws!==2||steady.bloomPasses-initial.bloomPasses!==1||
         steady.bloomDispatches-initial.bloomDispatches!==9)throw Error('Persistent frame state');
      stable.draws[0].color[1]=.125;
      z.renderFrame(stable);
      const patch=z.getStats();
      if(patch.uploadBytes-steady.uploadBytes!==4||patch.uploadPartial-steady.uploadPartial!==1)
        throw Error('Expected a single changed material word');
      z.renderFrame({...stable,draws:stable.draws.slice(0,1)});
      const shorter=z.getStats();
      z.renderFrame(stable);
      if(z.getStats().uploadBytes!==shorter.uploadBytes)throw Error('Lost unchanged tail');
      configZ.dirtyUploads=configZ.groupBloom=configZ.fastShading=false;
      stable.draws[1].sheen=[1,0,0,.5];
      const old=z.getStats();
      z.renderFrame(stable);
      const fallback=z.getStats();
      if(fallback.uploadSkips!==old.uploadSkips||fallback.fastDraws!==old.fastDraws||
         fallback.bloomPasses-old.bloomPasses!==9)throw Error('Live opt-outs');
      configZ.dirtyUploads=configZ.fastShading=true;
      z.renderFrame(stable);
      const restored=z.getStats();
      if(restored.fastDraws!==fallback.fastDraws+1||restored.uploadBytes===fallback.uploadBytes)
        throw Error('Sheen fallback or upload invalidation');
      // Multi-view calls must keep every view's own transforms and post data,
      // including the final partial batch. Read all outputs, not just the last.
      const translation=x=>[1,0,0,0, 0,1,0,0, 0,0,1,0, x,0,0,1];
      function output(width,height){
        return dev.createTexture({format:z.capabilities.preferredFormat,size:[width,height],
          usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
      }
      async function readTexture(texture){
        const {width,height}=texture,stride=Math.ceil(width/64)*256;
        const data=dev.createBuffer({size:stride*height,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
        const encoder=dev.createCommandEncoder();
        encoder.copyTextureToBuffer({texture},{buffer:data,bytesPerRow:stride},[width,height]);
        dev.queue.submit([encoder.finish()]);
        await data.mapAsync(GPUMapMode.READ);
        const pixels=new Uint8Array(data.getMappedRange()).slice();
        data.destroy();
        return pixels;
      }
      for(const [width,height,dirty] of [[96,64,true],[111,77,false],[11,7,true]]){
        const views=Array.from({length:11},(_,i)=>({
          width,height,geometry,draws:[{id:1,matrix:translation((i-5)/7),
            emission:[i%2?4:0,i%2?0:2,.125*i]}],
          lookdevState:{bloomIntensity:.32,bloomThreshold:i*.13},
          outputTexture:output(width,height),
        }));
        configZ.dirtyUploads=dirty;
        configZ.tiledBloom=false;
        configZ.groupBloom=true;
        const reference=[];
        for(const view of views){
          z.renderFrame(view);
          reference.push(await readTexture(view.outputTexture));
        }
        if(!reference[0].some((b,i)=>b!==reference[1][i]))throw Error("No distinct camera outputs");
        const prior=z.getStats();
        configZ.tiledBloom=true;
        const batch=z.renderViews(views);
        const after=z.getStats();
        if(batch.length!==11||after.viewBatches-prior.viewBatches!==2||
           after.batchedViews-prior.batchedViews!==11||after.frameSubmissions-prior.frameSubmissions!==2||
           after.stagedBytes<=prior.stagedBytes||(after.tiledBloomDispatches>prior.tiledBloomDispatches)!==(width>=32))
          throw Error("Incorrect batch or bloom schedule");
        for(let i=0;i<views.length;i++){
          const result=await readTexture(views[i].outputTexture);
          for(let k=0;k<result.length;k++)if(Math.abs(result[k]-reference[i][k])>1)
            throw Error("Offscreen view mismatch "+[width,height,i,k,result[k],reference[i][k]]);
          views[i].outputTexture.destroy();
        }
      }
      configZ.dirtyUploads=true;
      if(z.renderViews([]).length)throw Error("Unexpected empty batch output");
      for(const size of [0,1.5,65]){
        let invalid=false;
        try{z.renderViews([],{batchSize:size});}catch(e){invalid=e instanceof RangeError;}
        if(!invalid)throw Error("Accepted invalid batch size");
      }
      const scene={width:96,height:64,geometry,lookdevState:{bloomIntensity:0}};
      const visible={id:0,matrix:translation(0)},far={id:1,matrix:translation(300)};
      const water={id:1,isWater:true,matrix:translation(3)};
      const cullStart=z.getStats();
      z.renderFrame({...scene,draws:[visible,far,water]});
      const culled=z.getStats();
      if(culled.shadowCulled-cullStart.shadowCulled!==1||culled.reflectionSkips-cullStart.reflectionSkips!==1)
        throw Error('Missing light or water culling');
      // An edge intersects the viewport. Keep the pass even if the center
      // is off screen, and never cull a mixed visible/hidden instance group.
      water.matrix=translation(1.1);
      const mixed={id:1,isInstancedBatch:true,instanceCount:2,
        instanceMatrices:new Float32Array([...translation(300),...translation(0)])};
      z.renderFrame({...scene,draws:[mixed,water]});
      if(z.getStats().reflectionSkips!==culled.reflectionSkips||z.getStats().shadowCulled!==culled.shadowCulled)
        throw Error('Clipped visible water or a visible instance');
      configZ.shadowCulling=configZ.reflectionCulling=false;
      water.matrix=translation(3);
      z.renderFrame({...scene,draws:[visible,far,water]});
      if(z.getStats().reflectionSkips!==culled.reflectionSkips||z.getStats().shadowCulled!==culled.shadowCulled)
        throw Error('Culling opt-out ignored');
      configZ.shadowCulling=configZ.reflectionCulling=true;

      // Reusing a slot must not reuse a retired texture or a changed map.
      const mapped={...scene,draws:[{...visible,maps:[1,0,0,0]}],outputTexture:output(96,64)};
      z.uploadTexture(1,1,1,new Uint8Array([255,0,0,255]));
      z.renderFrame(mapped);
      const firstMap=await readTexture(mapped.outputTexture);
      const beforeHit=z.getStats();
      z.renderFrame(mapped);
      if(z.getStats().drawRecordHits!==beforeHit.drawRecordHits+1)throw Error("Missing resident draw");
      z.uploadTexture(1,1,1,new Uint8Array([0,255,0,255]));
      z.renderFrame(mapped);
      const newMap=await readTexture(mapped.outputTexture);
      if(!firstMap.some((b,i)=>b!==newMap[i]))throw Error("Stale texture after replacement");
      const update=z.getStats().drawRecordUpdates;
      mapped.draws[0].maps[0]=0;
      z.renderFrame(mapped);
      if(z.getStats().drawRecordUpdates!==update+1)throw Error("In-place map change not seen");
      mapped.outputTexture.destroy();
      z.removeTexture(1);

      // Two changed records far apart must not upload all intervening slots.
      const sparse={...scene,draws:Array.from({length:96},()=>({id:0,specular:.75}))};
      z.renderFrame(sparse);
      const cold=z.getStats();
      sparse.draws[0].specular=.4;sparse.draws[95].specular=.6;
      z.renderFrame(sparse);
      const edited=z.getStats();
      if(edited.uploadBytes-cold.uploadBytes!==8||edited.drawUploadSpans-cold.drawUploadSpans!==2)
        throw Error('Sparse draw invalidation copied a clean range');
      const startBatches=edited.viewBatches;
      z.renderViews([scene,{...scene,width:88},{...scene,width:88,draws:[visible]}]);
      if(z.getStats().viewBatches-startBatches!==2)throw Error("Views crossed a target resize");
      configZ.batchViews=false;
      z.renderViews([scene,scene]);
      if(z.getStats().viewBatches-startBatches!==2)throw Error("Batch opt-out ignored");
      result.batchedViews=z.getStats().batchedViews;
      const err=await dev.popErrorScope();if(err)throw Error(err.message);
      result.shadowCacheHits=z.getStats().shadowHits;
      z.dispose();
      return result;
    });
    console.log(check);assert.deepEqual(failures,[]);
    assert.equal(check.rejected,1);assert.equal(check.triangles,160);assert.equal(check.lastIndex,98);
    assert.ok(Math.abs(check.wave-2.96)<1e-5&&Math.abs(check.neighbor-2.01)<1e-5);
    assert.ok(Math.abs(check.land)>.001&&check.particle>=3&&check.particle<3.01);
    assert.ok(Math.abs(check.skin-1.5)<1e-5&&check.ny===1&&Math.abs(check.u-.3)<1e-5);
    assert.equal(check.draws,12);assert.equal(check.dispatches,18);
  }finally{await browser?.close();server.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
