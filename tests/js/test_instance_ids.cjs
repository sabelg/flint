// node tests/js/test_instance_ids.cjs build/aspen/walk.wasm
// Real Mojo packer, cached shader sources and a byte-exact mock upload queue.
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {gunzipSync}=require('node:zlib');
const {FlintInstanceStream}=require('../../tools/frame_delivery.js');
const {FlintInstanceIds,compileInstanceIds}=require('../../tools/flint_instance_ids.js');
const mod=new WebAssembly.Module(readFileSync(process.argv[2]));
const cache=JSON.parse(gunzipSync(readFileSync(require.resolve('../../examples/aspen_square/materials.wgsl.gz'))));
// These programs share stage uniforms, but only the diagnostic single
// pass can omit the equal-depth winner test. Dynamic cutouts must retain
// both alpha thresholds and the reflection clip.
for(const [name,kills] of [['opaque',0],['opaqueWinner',1],['stage',3],['visible',4]]){
  const p=cache[name];
  assert.equal((p.fs.match(/\bdiscard\b/g)||[]).length,kills);
  assert.equal((p.fs.match(/textureSampleCompareLevel\(/g)||[]).length,3);
  assert.ok(p.textures.filter(t=>!t.storage).length<=16);
}
assert.deepEqual(cache.opaqueWinner.slots,cache.visible.slots);
assert.deepEqual(cache.opaque.slots,cache.stage.slots);
assert.deepEqual(cache.opaqueWinner.when,['tile','winners']);
assert.deepEqual(cache.opaque.when,['tile','single']);
const shaders=Object.fromEntries(Object.entries(cache).map(([k,p])=>[k,{vs:p.vs,fs:p.fs}]));
compileInstanceIds(shaders);
for(const name of ['stage','mirrorDepth','shadeDepth','depth','visible','coverage','opaque','opaqueWinner']){
  const p=shaders[name];
  assert.match(p.instanceVS,/@location\(2\) flintWord: u32/);
  assert.match(p.instanceVS,/let surface = vec3<f32>\(flintRecords\[flintWord\+12u\],flintRecords\[flintWord\+13u\],flintRecords\[flintWord\+14u\]\)/);
  assert.equal(p.instanceVS.includes('@builtin(instance_index)'),p.vs.includes('@builtin(instance_index)'));
  assert.equal(p.fs,cache[name].fs);
  assert.equal(p.vs,cache[name].vs);
  if(cache[name].instanceVS)assert.equal(p.instanceVS,cache[name].instanceVS);
}
for(const name of ['sky','spruce','weather','post','gaussian'])assert.equal(shaders[name].instanceVS,undefined);
assert.throws(()=>compileInstanceIds({stage:{vs:cache.stage.vs.replace('@location(2) centre','@location(9) centre')}}),/Invalid instance/);

globalThis.GPUBufferUsage={VERTEX:1,COPY_DST:2,STORAGE:4};
globalThis.GPUShaderStage={VERTEX:1};
function fixture(){
  const runtime=new WebAssembly.Instance(mod,{env:{sinf:Math.sin,cosf:Math.cos,fmaxf:Math.max,fminf:Math.min}}).exports;
  const allocated=[],events=[];
  const device={
    limits:{maxBindGroups:4,maxStorageBuffersPerShaderStage:8,maxStorageBufferBindingSize:1<<20,maxBufferSize:1<<20},
    errors:[],pushErrorScope(){},async popErrorScope(){return this.errors.pop()||null},
    createBindGroupLayout:x=>x,createPipelineLayout:x=>x,createBindGroup:x=>x,
    createShaderModule(){return {getCompilationInfo:async()=>({messages:this.messages||[]})}},
    createBuffer({size,label}){
      const b={bytes:new ArrayBuffer(size),label,destroy(){this.dead=true}};
      allocated.push(b);return b;
    },
    queue:{writeBuffer(b,offset,src,start=0,len=src.length-start){
      assert.ok(!b.dead);events.push(b.label);
      new Uint8Array(b.bytes).set(new Uint8Array(src.buffer,src.byteOffset+4*start,4*len),offset);
    }}
  };
  const gpu={
    device,programs:{stage:{...shaders.stage},sky:{...shaders.sky}},epoch:1,
    submit(){events.push('submit');this.epoch++},
    bindBuffer(_,b){this.bound=b},
    bufferSubData(_,offset,src,start,len){device.queue.writeBuffer(this.bound.handle,offset,src,start,len)}
  };
  const src=Float32Array.from({length:100*15},(_,i)=>i+.25);
  const batch={src,far:{}},draws=[batch,batch.far];
  const stream=new FlintInstanceStream(runtime,runtime.__heap_base.value+32,[batch]);
  stream.begin([0,2,0],0,.01);
  for(const d of draws){
    d.buffer={handle:device.createBuffer({size:src.byteLength,label:'original'})};
    d.vao={attributes:[{stepMode:'vertex'},{stepMode:'instance',buffer:d.buffer,arrayStride:60}]};
  }
  const attach=()=>FlintInstanceIds.attach(gpu,stream,[batch],draws);
  return {device,gpu,stream,batch,allocated,events,attach};
}

(async()=>{
  // Failure at each stage must leave the original packed path intact.
  for(const fail of [f=>f.device.limits.maxStorageBufferBindingSize=1,
                      f=>f.device.messages=[{type:'error',message:'bad shader'}],
                      f=>f.device.errors=[{message:'out of memory'}]]){
    const f=fixture();fail(f);
    assert.equal(await f.attach(),false);
    assert.equal(f.stream.stats.instanceMode,'packed');
    assert.ok(f.stream.stats.instanceFallback);
    assert.ok(f.allocated.slice(2).every(b=>b.dead));
    assert.ok(f.allocated.slice(0,2).every(b=>!b.dead));
    assert.equal(f.batch.vao.instanceGroup,undefined);
    assert.equal(f.gpu.programs.stage.instanceVariant,undefined);
    f.batch.indices.set([15]);f.stream.pack(f.batch,1);f.stream.upload(f.gpu,f.batch);
    assert.equal(new Float32Array(f.batch.buffer.handle.bytes)[12],f.batch.src[27]);
  }
  const {batch:b,gpu,stream,events,allocated,attach}=fixture();
  const {stats}=stream;
  assert.equal(await attach(),true);
  assert.equal(stats.instanceMode,'ids');
  assert.ok(allocated.slice(0,2).every(b=>b.dead));
  assert.ok(gpu.programs.stage.instanceVariant);
  assert.equal(gpu.programs.sky.instanceVariant,undefined);
  assert.equal(b.vao.instanceGroup,b.far.vao.instanceGroup);
  assert.equal(b.vao.attributes[1].arrayStride,4);
  assert.equal(stats.initialSourceBytes,b.src.byteLength);
  const records=new Float32Array(b.instanceRecords.buffer.bytes);
  assert.deepEqual(records,b.src);
  function draw(d,offsets){
    d.indices.set(offsets);stream.pack(d,offsets.length);
    if(d.count)stream.upload(gpu,d);
    assert.equal(d.count,offsets.length);
    const ids=new Uint32Array(d.buffer.handle.bytes);
    for(let i=0;i<d.count;i++){
      const j=offsets[i]<0?~offsets[i]:offsets[i];
      assert.equal(ids[i],j);
      const expected=b.src.subarray(j,j+15);
      assert.deepEqual(records.subarray(ids[i],ids[i]+15),expected);
      assert.deepEqual(d.dst.subarray(i*15,i*15+15),expected);
    }
  }
  const near=[~0,75,15,75],far=[75,0];
  draw(b,near);draw(b.far,far);
  assert.equal(stats.changedBytes,6*4);
  draw(b,[]);draw(b,[0]);draw(b,near);draw(b.far,far);
  assert.equal(stats.changedBytes,6*4);
  // Invalidate before the room stream patches tags. First use can be far
  // only, following a draw that still references the old shared table.
  b.buffer.epoch=gpu.epoch;
  stream.invalidateOffsets(b,[75,90,75,1200]);
  b.src[75+12]=27;b.src[90+12]=17;b.src[1200+12]=-1;
  events.length=0;draw(b.far,far);draw(b,near);
  assert.deepEqual(events.slice(0,3),['submit','Persistent instances','Persistent instances']);
  assert.equal(stats.sourceBytes,3*60);assert.equal(stats.sourceWrites,2);
  assert.deepEqual(records,b.src);
  stream.invalidate(b);b.src[3]=.5;draw(b,near);draw(b.far,far);
  assert.deepEqual(records,b.src);
  assert.equal(stats.sourceBytes,b.src.byteLength+3*60);
  assert.equal(stats.changedBytes,stats.sourceBytes+stats.idBytes);
  console.log('PASS instance IDs, shader layouts, Mojo order, shared room edits, retained mirrors, queue hazards and packed fallback');
})().catch(e=>{console.error(e);process.exitCode=1});
