// Load an indexed-influence GLB through the live gallery importer. The fifth
// bone rotates and translates the triangle while four other bones hold it.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import vm from 'node:vm';
import {packGLB} from '../../../examples/art_gallery/scan/asset.mjs';

function makeGLB(edit = () => {}) {
  const chunks = [], bufferViews = [], accessors = [];
  let size = 0;
  function accessor(values, type, width, As = Float32Array, normalized = false) {
    const bytes = new Uint8Array(new As(values).buffer);
    chunks.push([size, bytes]);
    bufferViews.push({buffer: 0, byteOffset: size, byteLength: bytes.length});
    size += (bytes.length + 3) & ~3;
    accessors.push({bufferView: bufferViews.length - 1, type, count: values.length / width,
      componentType: As === Uint8Array ? 5121 : 5126, normalized});
    return accessors.length - 1;
  }
  const repeat = a => [...a, ...a, ...a];
  const attributes = {
    POSITION: accessor([0, 0, 0, 1, 0, 0, 0, 1, 0], 'VEC3', 3),
    NORMAL: accessor(repeat([1, 0, 0]), 'VEC3', 3),
    JOINTS_0: accessor(repeat([0, 1, 2, 3]), 'VEC4', 4, Uint8Array),
    WEIGHTS_0: accessor(repeat([51, 51, 51, 51]), 'VEC4', 4, Uint8Array, true),
    JOINTS_1: accessor(repeat([4, 0, 0, 0]), 'VEC4', 4, Uint8Array),
    WEIGHTS_1: accessor(repeat([51, 0, 0, 0]), 'VEC4', 4, Uint8Array, true),
  };
  edit(attributes);
  Object.assign(accessors[attributes.POSITION], {min: [0, 0, 0], max: [1, 1, 0]});
  const input = accessor([0, 1], 'SCALAR', 1);
  Object.assign(accessors[input], {min: [0], max: [1]});
  const translation = accessor([0, 0, 0, 2, 0, 0], 'VEC3', 3);
  const q = Math.SQRT1_2;
  const rotation = accessor([0, 0, 0, 1, 0, 0, q, q], 'VEC4', 4);
  return packGLB({
    asset: {version: '2.0'}, scene: 0, scenes: [{nodes: [0, 1]}],
    nodes: [{mesh: 0, skin: 0}, {children: [2, 3, 4, 5]}, {}, {}, {}, {}],
    skins: [{joints: [1, 2, 3, 4, 5]}], meshes: [{primitives: [{attributes}]}],
    animations: [{name: 'Reach', samplers: [{input, output: translation}, {input, output: rotation}],
      channels: [{sampler: 0, target: {node: 5, path: 'translation'}},
                 {sampler: 1, target: {node: 5, path: 'rotation'}}]}],
    buffers: [{byteLength: size}], bufferViews, accessors,
  }, chunks, size);
}

const context = vm.createContext({TextDecoder});
for (const file of ['sketch_glb.js', 'sketch_models.js']) {
  vm.runInContext(await readFile(new URL('../../../tools/' + file, import.meta.url), 'utf8'), context);
}
const positions = new Float32Array(9), normals = new Float32Array(9);
const allocated = new Set();
const meshes = {
  importMesh() { const draw = {handle: allocated.size}; allocated.add(draw.handle); return draw; },
  skinTarget() { return {positions, normals, commit() {}}; },
  remove(handle) { allocated.delete(handle); }, flush() {},
};
const loader = context.createFlintModels(meshes, {flush() {}}, {registerModel() { return () => {}; }}, () => {});
const rig = await loader.loadModel(makeGLB().buffer);
assert.equal(rig.grip,null);
rig.play('Reach', {loop: false});
loader.advance(1);
function near(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-5, `expected ${expected}, got ${actual}`);
}
near(positions[0], .4);
near(positions[3], 1.2);
near(positions[4], .2);
near(normals[0], .8 / Math.hypot(.8, .2));
near(normals[1], .2 / Math.hypot(.8, .2));
rig.remove();
const incomplete = makeGLB(attrs => { delete attrs.WEIGHTS_1; });
await assert.rejects(loader.loadModel(incomplete.buffer), /skin influences/);
assert.equal(allocated.size, 0, 'failed load left a mesh behind');
console.log('Multi-set GLB skinning preserved the fifth bone in positions and normals, and released an incomplete rig.');

// A picked scanner grip follows the complete authored node hierarchy before fit.
// Pose the same flat triangle at a non-origin parent to catch mixing coordinate spaces.
const pts=Float32Array.of(0,0,0,2,0,0,0,1,0),norm=Float32Array.of(0,0,1,0,0,1,0,0,1);
const chunks=[[0,new Uint8Array(pts.buffer)],[36,new Uint8Array(norm.buffer)]];
const doc={asset:{version:'2.0'},scene:0,scenes:[{nodes:[0]}],
  nodes:[{children:[1],translation:[7,3,2],scale:[2,2,2]},
    {mesh:0,rotation:[0,0,Math.SQRT1_2,Math.SQRT1_2],extras:{flintGrip:[2,0,0]}}],
  meshes:[{primitives:[{attributes:{POSITION:0,NORMAL:1}}]}],buffers:[{byteLength:72}],
  bufferViews:[{buffer:0,byteOffset:0,byteLength:36},{buffer:0,byteOffset:36,byteLength:36}],
  accessors:[0,1].map(bufferView=>({bufferView,componentType:5126,count:3,type:'VEC3'}))};
const scan=await loader.loadModel(packGLB(doc,chunks,72).buffer,{fitSize:2});
near(scan.grip[0],.5);near(scan.grip[1],1);near(scan.grip[2],0);
assert.ok(Object.isFrozen(scan.grip));scan.remove();
doc.nodes[1].extras.flintGrip=[1,2];
const ordinary=await loader.loadModel(packGLB(doc,chunks,72).buffer);assert.equal(ordinary.grip,null);ordinary.remove();
console.log('Scanner grip preserved its fitted collider-center offset through rotated, scaled parent transforms.');
