// Exercise backpressure and pass-local state without needing a GPU or a timer.
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(require.resolve('../../tools/flint_material_gpu.js'),'utf8');
const DeviceHost=vm.runInNewContext(source+'\nFlintMaterialGPU',{GPUBufferUsage:{UNIFORM:1,COPY_DST:2,VERTEX:4},console,performance});
async function test(){
  const complete=[],written=[],bound=[],offsets=[],replayed=[];
  let setPipeline=0,indexBindings=0,made=0,variants=0,submitVariant;
  const pass={
    setViewport(){},setScissorRect(){},setBindGroup(index,group,data,start,length){
      if(!index&&data){
        assert.ok(ArrayBuffer.isView(data));assert.equal(start,0);assert.equal(length,1);
        offsets.push(data);
      }
    },executeBundles(list){replayed.push(list[0])},setVertexBuffer(){},
    setPipeline(){setPipeline++},setIndexBuffer(){indexBindings++},
    drawIndexed(...args){bound.push(args)},draw(){},end(){}
  };
  const d={
    queue:{onSubmittedWorkDone:()=>new Promise(resolve=>complete.push(resolve)),
      submit(){},writeBuffer(buffer){written.push(buffer)}},
    createBindGroupLayout:()=>({}),createSampler:()=>({}),createBuffer:()=>({}),
    createBindGroup:()=>({id:++made}),createShaderModule:()=>({}),
    createCommandEncoder:()=>({beginRenderPass:()=>pass,finish:()=>({})}),
    createRenderBundleEncoder({colorFormats}){
      return {setPipeline(){},setBindGroup(){},draw(n){assert.equal(n,3)},finish(){return {colorFormats}}};
    },
    createRenderPipeline:()=>({getBindGroupLayout:()=>({})}),
    createRenderPipelineAsync:desc=>{
      assert.equal(desc.fragment.constants.flintFlag0,1);
      assert.equal(desc.fragment.constants.flintMaterial,17);
      variants++;return new Promise(resolve=>{submitVariant=resolve});
    }
  };
  const g=new DeviceHost({},d,new URLSearchParams('queue=2'));
  g.output={format:'rgba8unorm',color:{}};
  g.viewport(0,0,128,128);
  g.vao.indices={handle:{}};
  const p={name:'test',values:new Float32Array(192),currentGroup:{},variantCache:new Map(),
    variants:{slots:[0],material:true},slots:{flag:0}};
  g.useProgram(p);g.materialId=17;g.uniform1i('flag',true);
  const draw=()=>g.drawInstanceRanges(123,6,new Int32Array([2,1,4,9,10]));
  assert.ok(g.beginFrame());draw();draw();
  assert.deepEqual(bound.slice(0,2),[[123,3,6,0,1],[123,1,6,0,9]]);
  assert.equal(setPipeline,1);assert.equal(indexBindings,1);assert.equal(variants,1);
  submitVariant({});await g.warmVariants();
  draw();assert.equal(g.stats.specializedDraws,1);
  assert.equal(setPipeline,2);
  g.finish();
  assert.ok(g.beginFrame());draw();g.finish();
  assert.equal(indexBindings,2);
  assert.equal(g.beginFrame(),false);assert.equal(g.stats.backpressure,1);
  assert.notEqual(written[0],written[1]);
  complete[0]();await Promise.resolve();
  assert.ok(g.beginFrame());draw();g.finish();
  assert.equal(written[2],written[0]);assert.equal(g.stats.peakInflight,2);
  complete[1]();complete[2]();await Promise.resolve();
  assert.equal(g.inflight,0);
  let retried=0;
  for(const deadline of [Infinity,0,Infinity]){
    for(let i=0;i<2;i++){assert.ok(g.beginFrame());draw();g.finish()}
    assert.ok(!g.beginFrame());
    assert.ok(g.onFrameAvailable(deadline,()=>retried++));
    if(g.stats.expired===1)g.cancelRetry();
    complete.at(-2)();complete.at(-1)();await Promise.resolve();
    assert.equal(g.inflight,0);
  }
  assert.equal(retried,1);assert.equal(g.stats.recovered,1);assert.equal(g.stats.expired,2);
  const src={},dst={};
  g.copyPass(src,dst,'rgba8unorm');g.copyPass(src,{},'rgba8unorm');
  g.copyPass(src,dst,'rgba8unorm',false,false,1,false);
  g.copyPass(src,dst,'rgba16float');
  g.copyPass({},dst,'rgba8unorm');
  assert.equal(g.stats.copyBinds,4);assert.equal(g.stats.copyHits,1);
  assert.ok(offsets.length>2&&offsets.every(o=>o===g.dynamicOffset));
  const bundles=new DeviceHost({},d,new URLSearchParams('bundles'));
  bundles.copyPass(src,dst,'rgba8unorm');bundles.copyPass(src,{},'rgba8unorm');
  bundles.copyPass(src,dst,'rgba16float');bundles.copyPass({},dst,'rgba8unorm');
  bundles.copyPass(src,dst,'rgba8unorm',true);
  bundles.copyPass(src,dst,'rgba8unorm',false,true,3);
  assert.equal(replayed.length,5);
  assert.equal(replayed[0],replayed[1]);assert.equal(new Set(replayed).size,4);
  console.log('PASS async variants, bounded queue, uniform rotation, typed offsets, copy bundles and binding caches');
}
test().catch(e=>{console.error(e);process.exitCode=1});
