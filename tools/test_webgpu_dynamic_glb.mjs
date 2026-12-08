import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const context = vm.createContext({Float32Array, Uint32Array, Uint8Array, Float64Array, Set, Map});
for (const file of ["sketch_geometry.js", "sketch_webgpu_assets.js"])
  vm.runInContext(readFileSync(new URL(file, import.meta.url), "utf8"), context);
const removedMeshes = [], removedTextures = [], uploadedTextures = [];
const gpu = {
  removeMesh(slot) { removedMeshes.push(slot); },
  uploadTexture(slot, width, height, rgba) { uploadedTextures.push({slot,width,height,bytes:rgba.length}); return {slot}; },
  removeTexture(slot) { removedTextures.push(slot); },
};
const geometry = [], draws = [];
const meshes = vm.runInContext("makeFlintGeometry", context)(null, geometry, draws, 0x40000000, gpu);
const source = {positions:Float32Array.of(0,0,0,1,0,0,0,1,0),normals:Float32Array.of(0,0,1,0,0,1,0,0,1),indices:Uint32Array.of(0,1,2)};
const draw = meshes.importMesh(source);
assert.equal(draw.handle,0x40000000);
assert.equal(geometry[draw.id].vertices,3);
meshes.flush();
const before = geometry[draw.id].topologyRevision;
const skin = meshes.skinTarget(draw.handle,3);
skin.positions[0] = 0.25;skin.commit();meshes.flush();
assert.ok(geometry[draw.id].topologyRevision > before,"WebGPU must reupload altered vertex data");
assert.equal(meshes.remove(draw.handle),1);
assert.deepEqual(removedMeshes,[draw.id]);
const textures = Array(1).fill({white:true});
const paint = vm.runInContext("createFlintWebGPUTextures", context)(gpu,textures,1);
const texture = paint.importImage(2,2,new Uint8Array(16));
assert.equal(texture.slot,1);assert.equal(uploadedTextures[0].bytes,16);
texture.remove();texture.remove();assert.deepEqual(removedTextures,[1]);
console.log("WebGPU dynamic GLB geometry, deformed mesh revision, texture ownership and cleanup OK");
