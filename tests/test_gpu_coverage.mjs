// CPU checks for the memory layout and command recording contract.
import assert from 'node:assert/strict';
import {createGPUCoverage} from '../tools/scene_stream/gpu_coverage.mjs';
import {recordCoverageViews} from '../tools/scene_stream/gpu.mjs';

globalThis.GPUBufferUsage={VERTEX:1,INDEX:2,UNIFORM:4,STORAGE:8,COPY_DST:16};
globalThis.GPUShaderStage={VERTEX:1};
function mockDevice(alignment){
  const buffers=[];
  return {
    limits:{maxBufferSize:1<<20,maxStorageBufferBindingSize:1<<20,
      maxUniformBufferBindingSize:128,minUniformBufferOffsetAlignment:alignment},
    createBindGroupLayout:d=>d,createPipelineLayout:d=>d,createShaderModule:d=>d,
    createRenderPipelineAsync:async d=>d,createBindGroup:d=>d,buffers,
    createBuffer(d){
      const bytes=new ArrayBuffer(d.size);
      const b={...d,bytes,getMappedRange:()=>bytes,unmap(){},destroy(){this.destroyed=true}};
      buffers.push(b);return b;
    },
    queue:{writeBuffer(buffer,offset,data,start=0,n=data.length){
      new Float32Array(buffer.bytes,offset,n).set(data.subarray(start,start+n));
    }}
  };
}
const mesh={pos:new Float32Array(9),idx:new Uint16Array([0,1,2]),indexFormat:'uint16',models:new Float32Array(32)};
const matrices=Float32Array.from({length:48},(_,i)=>i+.25);
for(const alignment of [32,64,256,512]){
  const device=mockDevice(alignment),coverage=await createGPUCoverage(device,mesh,{capacity:3});
  assert.equal(coverage.modelMode,'uniform');
  assert.equal(coverage.viewStride,Math.max(64,alignment));
  assert.deepEqual(new Uint16Array(device.buffers[1].bytes),new Uint16Array([0,1,2,0]));
  assert.throws(()=>coverage.bind({},0),RangeError);
  const events=[];
  const plan={capacity:3,encode(e,n){events.push(['compute',n])},draw(p,j){events.push(['draw',j])}};
  const encoder={beginRenderPass(target){
    return {setPipeline(){},setBindGroup(slot,g,offsets,i,count){
      assert.equal(slot,0);assert.equal(count,1);assert.equal(target,i);
      const vp=g.entries[1].resource.buffer;
      assert.deepEqual(new Float32Array(vp.bytes,offsets[i],16),matrices.subarray(i*16,i*16+16));
    },setVertexBuffer(){},setIndexBuffer(b,format){assert.equal(format,'uint16')},end(){}};
  }};
  recordCoverageViews(encoder,plan,coverage,matrices,j=>j);
  assert.deepEqual(events,[['compute',3],['draw',0],['draw',1],['draw',2]]);
  // Camera contents can change without changing the bundle. The dynamic
  // offset and command storage are fixed for the lifetime of a bundle.
  let encoded=3,recording=0;
  plan.checkView=i=>{if(i>=encoded)throw RangeError('plan needs encode')};
  const bundles=[],target={executeBundles(list){bundles.push(...list)}};
  device.createRenderBundleEncoder=desc=>{
    assert.equal(desc.depthStencilFormat,'depth32float');
    const index=recording++;
    return {...encoder.beginRenderPass(index===1?2:0),finish:()=>index};
  };
  coverage.draw(target,plan,0);
  coverage.draw(target,plan,2);
  coverage.setViews(matrices);
  coverage.draw(target,plan,0);
  coverage.draw(target,{...plan},0);
  assert.deepEqual(bundles,[0,1,0,2]);
  encoded=1;
  assert.throws(()=>coverage.draw(target,plan,2),/needs encode/);
  assert.throws(()=>coverage.draw(target,{...plan,instanceIds:{}},0),/Mismatched/);
  coverage.draw(encoder.beginRenderPass(0),plan,0,false);
  assert.equal(recording,3);
  coverage.setView(matrices.subarray(0,16));
  assert.throws(()=>coverage.bind({},1),RangeError);
  assert.throws(()=>recordCoverageViews(encoder,plan,coverage,new Float32Array(64),{}),RangeError);
  coverage.destroy();coverage.destroy();
  assert.ok(device.buffers.every(b=>b.destroyed));
  assert.throws(()=>coverage.setViews(matrices),/disposed/);
}
const device=mockDevice(256),large={...mesh,models:new Float32Array(48)};
await assert.rejects(createGPUCoverage(device,large,{modelMode:'uniform'}),RangeError);
const storage=await createGPUCoverage(device,large);
assert.equal(storage.modelMode,'storage');
storage.destroy();
console.log('PASS WebGPU view offsets, short batches, index padding, storage fallback and disposal');
