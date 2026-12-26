// Run the shipped freestanding Mojo module, without a browser or GPU.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const read = path => readFileSync(new URL(path, import.meta.url));
const env = runInNewContext(read('../../tools/sketch_wasm_math.js') + '\nflintWasmMathImports()');
const {instance: {exports: W}} = await WebAssembly.instantiate(read('./nature_villa.wasm'), {env});
const sp = (Number(W.__heap_base.value) + 63) & ~63;
const end = sp + W.flint_nv_state_size() + 65536;
if (end > W.memory.buffer.byteLength) W.memory.grow(Math.ceil((end - W.memory.buffer.byteLength) / 65536));
W.flint_nv_init(sp);
const floats = (at, n) => new Float32Array(W.memory.buffer, at(sp), n);
const meshes = [];
let triangles = 0;
for (let id = 0; id < 13; ++id) {
  const n = W.flint_nv_build_mesh(sp, id);
  const count = W.flint_nv_static_idx_count(sp);
  assert(n > 0 && count > 0 && count % 3 === 0, 'empty or incomplete mesh ' + id);
  const indices = new Uint32Array(W.memory.buffer, W.flint_nv_static_idx_ptr(sp), count).slice();
  const positions = floats(W.flint_nv_static_pos_ptr, n * 3).slice();
  const colors = new Uint8Array(W.memory.buffer, W.flint_nv_static_rgba_ptr(sp), n * 4);
  assert(colors.every((x,i) => i%4 !== 3 || x === 255), 'invalid alpha in ' + id);
  if (id === 1 || id === 6) {
    assert(colors.some((x,i) => i%4 === 0 && x < 145), 'missing baked shadows in ' + id);
    assert(colors.some((x,i) => i%4 === 0 && x > 200), 'no open surfaces in ' + id);
  }
  const normals = floats(W.flint_nv_static_norm_ptr, n * 3);
  assert(indices.every(x => x < n), 'out-of-range index in ' + id);
  assert(positions.every(x => Number.isFinite(x) && Math.abs(x) <= 32), 'world bounds in ' + id);
  for (const ptr of [W.flint_nv_static_uv_ptr, W.flint_nv_static_uv1_ptr]) {
    assert(floats(ptr, n * 2).every(Number.isFinite), 'invalid UVs in ' + id);
  }
  for (let i = 0; i < normals.length; i += 3) {
    const length = Math.hypot(normals[i], normals[i+1], normals[i+2]);
    assert(Math.abs(length - 1) < .002, 'normal length ' + length + ' in ' + id);
  }
  meshes.push({positions, indices});
  triangles += count / 3;
  if (process.argv.includes('--verbose')) console.log(id, n, count / 3);
}

// Test the brick courses, tilted screen, roof contact and street-level doorway.
function hasVertex(id, x, y, z, tolerance = .003) {
  const {positions: p} = meshes[id];
  for (let j = 0; j < p.length; j += 3)
    if (Math.hypot(p[j]-x, p[j+1]-y, p[j+2]-z) < tolerance) return true;
  return false;
}
for (const x of [-4.19, -1.01]) {
  assert(hasVertex(0, x, 4.90, 5.46) && hasVertex(0, x, 7.95, 5.46), 'arch jamb seam');
}
assert(hasVertex(0, -2.60, 6.49, 5.46), 'arch keystone');
assert(hasVertex(0, 3.49, 9.15, 5.36), 'concave brick screen');
assert(hasVertex(2, 4.675, 9.79, 5.05) && hasVertex(3, 4.74, 9.79, 5.11), 'roof and timber soffit must meet');
// Exercise each material triplet, including the lightmap gap between leaves and bark.
const signatures = new Set();
for (let id = 0; id < 25; id++) {
  const size = W.flint_nv_gen_texture(sp,id);
  assert.equal(size, 256);
  const tex = new Uint8Array(W.memory.buffer, W.flint_nv_tex_ptr(sp), size*size*4);
  let clear = 0, solid = 0, hash = 0;
  for (let i = 0; i < tex.length; i += 4) {
    if (tex[i+3] === 0) clear++;
    if (tex[i+3] === 255) solid++;
    hash = Math.imul(hash ^ (tex[i] | tex[i+1]<<8 | tex[i+2]<<16), 16777619);
  }
  if (id === 15) assert(clear > 1000 && solid > 1000, 'leaf cutout coverage');
  else assert.equal(solid, size*size, 'texture alpha in ' + id);
  assert(!signatures.has(hash), 'repeated texture ' + id);
  signatures.add(hash);
}
for (const id of [-1,25]) assert.equal(W.flint_nv_gen_texture(sp,id),0);
const cam = floats(W.flint_nv_camera_ptr, 32);
const hud = floats(W.flint_nv_hud_ptr, 10);
function tick(aspect) {
  W.flint_nv_step(sp, 1/60, 0, 0, 0, 0, 0, 0, aspect);
  assert(cam.every(Number.isFinite) && hud.every(Number.isFinite));
}
for (const aspect of [16/9, 390/844]) {
  for (let i = 0; i < 12; ++i) {
    W.flint_nv_walk_to(sp, i, 1);
    tick(aspect);
    assert.equal(hud[7], i < 2 ? 0 : i < 7 ? 1 : i < 10 ? 2 : 3);
    assert(Math.abs(Math.hypot(...cam.slice(19,22))-1) < 1e-5);
    if (i === 0) {
      for (const [x,y,z] of [[-4.95,3.15,5.46], [4.74,9.93,5.11], [-1.96,9.93,5.11], [4.6,0,7.7]]) {
        const project = r => cam[r]*x + cam[4+r]*y + cam[8+r]*z + cam[12+r];
        assert(Math.abs(project(0)) < project(3) && Math.abs(project(1)) < project(3), 'street framing');
      }
    }
  }
}
// Gallery projections must leave the active room, style, lighting and walk intact.
W.flint_nv_walk_to(sp,0,1);
W.flint_nv_set_style(sp,2);
W.flint_nv_set_dusk(sp,1,1);
tick(1.5);
const street = cam.slice(0, 29);
const initial = hud.slice();
for (let id = 0; id < 12; id++) {
  assert.equal(W.flint_nv_preview(sp,id,1.5),0);
  assert.deepEqual(hud, initial);
  assert(cam.every(Number.isFinite));
}
assert.equal(W.flint_nv_preview(sp, 12, 1.5), -1);
assert.equal(W.flint_nv_preview(sp, 2, 0), -1);
tick(1.5);
assert.deepEqual(cam.slice(0,29),street);
assert.equal(hud[5], 1);
assert.equal(hud[6], 2);
const lit = floats(W.flint_nv_lights_ptr, 16*28);
assert(lit.every(Number.isFinite));
for (let i = 0; i < 28; i++) assert(lit[i*16+3] > 0 && lit[i*16+7] > 0);

for (const id of [3,0,4,1,6,2,5]) {
  W.flint_nv_walk_to(sp,id,0);
  let passedDoor = false;
  for (let j = 0; j < 200; j++) {
    const before = hud.slice(0,3);
    tick(1.5);
    assert(Math.hypot(...hud.slice(0,3).map((x,i) => x-before[i])) < 0.26, 'teleport on walk to ' + id);
    if (hud[2] >= 3.93 && hud[2] <= 4.53) {
      assert(hud[0] >= 1.20 && hud[0] <= 1.92, 'camera crossed a door jamb');
      passedDoor = true;
    }
    if (j === 14) {
      W.flint_nv_preview(sp,10,1.5);
      assert.equal(hud[9],1);
    }
    if (!hud[9]) break;
  }
  assert(passedDoor && hud[8] === id && hud[9] === 0, 'route did not complete ' + id);
}
W.flint_nv_walk_to(sp,0,0);
tick(1.5);
W.flint_nv_step(sp,1/60,1,0,0,0,0,0,1.5);
assert.equal(hud[9],0,'manual movement must interrupt guided travel');

// Walk by ordinary controls, including the return passage between flights.
function move(axis, target) {
  for (let i = 0; i < 220; i++) {
    const delta = target-hud[axis];
    if (Math.abs(delta) < .004) return;
    const speed = Math.max(-1,Math.min(1,delta*60/3.2));
    W.flint_nv_step(sp,1/60,axis===2 ? -speed : 0,axis===0 ? speed : 0,0,0,0,0,1.5);
  }
  assert.fail('blocked route to ' + target + ' at ' + hud.slice(0,3));
}
W.flint_nv_walk_to(sp,6,1);
tick(1.5);
W.flint_nv_step(sp,1/60,0,0,0,-hud[3],0,0,1.5);
move(0,3.25);
move(2,-4.36);
assert.equal(hud[7],2);
move(0,4.33);
move(2,0.42);
move(0,3.25);
move(2,-4.36);
assert.equal(hud[7],3);
move(2,0.42);
assert.equal(hud[7],2);
move(0,4.33);
move(2,-4.36);
move(0,3.25);
move(2,0.42);
assert.equal(hud[7],1);
console.log('PASS: ' + meshes.length + ' meshes, ' + triangles + ' triangles, 25 textures, 28 lights, 12 stops in portrait and landscape, entrance routes and stairs');
