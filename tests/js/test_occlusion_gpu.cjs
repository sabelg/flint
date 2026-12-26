// Exercise the real compute shader with known depth including a one-pixel hole.
// Run with an installed Chromium WebGPU browser and Playwright on NODE_PATH.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
(async()=>{
  const browser=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
    args:['--window-position=-2800,-1800','--disable-backgrounding-occluded-windows']});
  try{
    const p=await browser.newPage();
    await p.route('http://localhost/',r=>r.fulfill({contentType:'text/html',body:'<!doctype html><title>Visibility</title>'}));
    await p.goto('http://localhost/');
    await p.addScriptTag({path:require.resolve('../../tools/flint_occlusion_gpu.js')});
    const results=await p.evaluate(async()=>{
      const adapter=await navigator.gpu.requestAdapter();
      if(!adapter||adapter.info.isFallbackAdapter)throw Error('Hardware WebGPU required');
      const device=await adapter.requestDevice(),d=device,queue=device.queue,errors=[];
      d.onuncapturederror=e=>errors.push(e.error.message);
      const g={device,stats:{},disposal:[],epoch:1,
        endPass(){},commands(){return this.encoder??=d.createCommandEncoder()},
        submit(){queue.submit([this.encoder.finish()]);this.epoch++;this.encoder=null}};
      const source=values=>{
        const buffer=d.createBuffer({size:values.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
        queue.writeBuffer(buffer,0,values);return buffer;
      };
      const count=395,records=new Float32Array(count*15),ids=new Uint32Array(count);
      const b={vao:{attributes:[{stepMode:'instance'}]},geometry:{bound:1},previous:ids,
        ni:18,offset:116,count};
      for(let i=0;i<count;i++){
        const j=i*15;
        // The near, animated, edge and near-plane cases must be retained.
        records.set([i%6===3?4.99:0,0,i%6===1?1:i%6===4?.04:5,
                     .01,.01,.01,0,0,0,1,1,1,i%6===2?30:0,0,0],j);
        ids[i]=(i*137%count)*15;
      }
      b.buffer={handle:source(ids)};b.instanceRecords={buffer:source(records)};
      const filter=new FlintOcclusionGPU(g,[{},b],{animated:[30]});
      const module=d.createShaderModule({code:`
        @vertex fn vert(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{
          return vec4f(vec2f(f32(i&2u),f32((i<<1u)&2u))*2.-1.,.97,1.);
        }
        @fragment fn frag(@builtin(position) p:vec4f){
          if(u32(p.x)==128u && u32(p.y)==75u){discard;}
        }`});
      const pipe=d.createRenderPipeline({layout:'auto',vertex:{module,entryPoint:'vert'},
        fragment:{module,entryPoint:'frag',targets:[]},
        depthStencil:{format:'depth24plus',depthCompare:'always',depthWriteEnabled:true}});
      const results=[];
      for(const hole of [false,true,false]){
        const w=257,h=151;
        const map=d.createTexture({format:'depth24plus',size:[w,h],
          usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING});
        const depth=map.createView(),encoder=g.commands();
        const pass=encoder.beginRenderPass({colorAttachments:[],depthStencilAttachment:{
          view:depth,depthLoadOp:'clear',depthClearValue:hole?1:.97,depthStoreOp:'store'}});
        if(hole){pass.setPipeline(pipe);pass.draw(3)}
        pass.end();
        filter.filter({w,h,F:{depth}},[0,0,0],[1,0,0],[0,1,0],[0,0,1],1,1,0,0,.046,169);
        const read=d.createBuffer({size:20+ids.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        encoder.copyBufferToBuffer(b.visibilityArgs,0,read,0,20);
        encoder.copyBufferToBuffer(b.keptIds,0,read,20,ids.byteLength);
        g.submit();
        await read.mapAsync(GPUMapMode.READ);
        const words=new Uint32Array(read.getMappedRange());
        const expected=ids.filter(id=>hole||![0,5].includes((id/15)%6));
        const actual=words.slice(5,5+words[1]);
        results.push({hole,args:Array.from(words.slice(0,5)),expected:expected.length,
          ordered:expected.length===actual.length&&expected.every((id,i)=>id===actual[i])});
        read.unmap();read.destroy();map.destroy();
        for(const item of g.disposal.splice(0))item.destroy();
      }
      await queue.onSubmittedWorkDone();device.destroy();return {results,errors};
    });
    assert.deepEqual(results.errors,[]);
    for(const r of results.results){
      assert.deepEqual(r.args,[18,r.expected,29,0,0]);
      assert.ok(r.ordered);
    }
    assert.ok(results.results[0].expected<395);
    assert.equal(results.results[1].expected,395);
    console.log('PASS depth tile holes, near plane, screen edges, animated records, stable ID order, resize and indirect arguments');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
