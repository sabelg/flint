// Pure renderer regressions use Khronos meshopt streams produced by meshoptimizer v0.23.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
const ctx=vm.createContext({TextDecoder,Uint8Array,Uint16Array,Uint32Array,Float32Array,DataView});
for(const file of ['vendor/meshopt_reference.js','sketch_glb.js','sketch_draws.js','sketch_pick.js'])
  vm.runInContext(readFileSync(new URL('../../../tools/'+file,import.meta.url),'utf8'),ctx);
const decode=vm.runInContext('flintMeshoptDecoder',ctx);
for(const [mode,src,count,stride,expected] of [
  ['ATTRIBUTES','oAE///8AUFBwMFCQMDDQL3ABP///AFBwMFCQMDBQ0HBPAT//PwBgQGCAIECgYMAfAT///wBQUHAwUJAwsC/QcAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAChQi',12,4,
    Uint8Array.from({length:48},(_,i)=>(i*11)^i)],
  ['INDICES','0QAIAgAEBAAAAAA=',6,2,new Uint8Array(Uint16Array.of(0,2,1,1,2,3).buffer)],
  ['TRIANGLES','4f4e8AQAdodWZ3iphmWJaJgBaQAA',6,2,null]
]){
  const bytes=Buffer.from(src,'base64'),out=new Uint8Array(count*stride);
  decode(out,count,stride,bytes,mode,'NONE');
  if(expected)assert.deepEqual(out,expected);
  else {
    const [a,b,c,d,e,f]=new Uint16Array(out.buffer);
    assert.deepEqual([a,b,c],[0,2,1]);
    assert.ok([[1,2,3],[2,3,1],[3,1,2]].some(v=>v.every((x,i)=>x===[d,e,f][i])));
  }
  assert.throws(()=>decode(out,count,stride,bytes.subarray(0,1),mode,'NONE'));
}
const adaptive=ctx.flintAdaptiveResolution(true),fixed=ctx.flintAdaptiveResolution(false);
const sample=(controller,ms,n)=>Array.from({length:n},()=>controller.sample(ms)).at(-1);
assert.equal(sample(adaptive,40,24),1);
assert.equal(sample(adaptive,40,36),.875);
assert.equal(adaptive.sample(2000),.875);
assert.equal(sample(adaptive,18,248),.9375);
assert.equal(sample(fixed,55,300),1);
for(const [path,group] of [['examples/art_gallery/deepsong-assets/Aspen_Gold.glb','tree'],['examples/art_gallery/deepsong-assets/Fir_Subalpine.glb','tree'],['examples/sketches/maroon_glade/crossing/belfry.glb','bell']]){
  const bytes=Uint8Array.from(readFileSync(new URL('../../../'+path,import.meta.url)));
  const glb=ctx.parseFlintGLB(bytes.buffer),primitive=glb.doc.meshes[0].primitives[0],atts=primitive.attributes;
  const positions=glb.data(atts.POSITION,'VEC3'),indices=glb.data(primitive.indices,'SCALAR');
  const geometry=[{source:{positions,indices,normals:glb.data(atts.NORMAL,'VEC3'),uvs:atts.TEXCOORD_0===undefined?null:glb.data(atts.TEXCOORD_0,'VEC2')},vertices:positions.length/3}];
  const choose=ctx.flintSceneryDetail([{name:group,distance:20}],geometry,()=>{});
  const d={id:0,owner:4,names:[group],matrix:ctx.flintModelMatrix()};
  assert.equal(choose(d,[0,0,21]).id,0);assert.equal(choose(d,[0,0,23]).id,1);
  assert.equal(choose(d,[0,0,19]).id,1);assert.equal(choose(d,[0,0,17]).id,0);
  assert.ok(geometry[1].indices<indices.length);
}
console.log('Meshopt attribute/triangle/index data, quality hysteresis, idle gaps and native asset LOD boundaries passed.');
