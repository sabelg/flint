// Run a copy from the disposable npm directory described in the research report.
// The compared packages are research tools. The scene and Flint run without them.
import fs from "node:fs";
import path from "node:path";
import * as THREE from "three";
import { MeshBVH, acceleratedRaycast } from "three-mesh-bvh";
import { performance } from "node:perf_hooks";
import { inflateSync } from "node:zlib";
import assert from "node:assert/strict";

const [repo, exportFile] = process.argv.slice(2);
if (!repo || !exportFile) {
  throw Error("Usage: node farm-picking.mjs FLINT_ROOT FARM_HTML");
}
const pickSource = fs.readFileSync(path.join(repo, "tools/sketch_pick.js"), "utf8");
const createPicker = new Function(pickSource + "\nreturn createFlintPicker;")();

// The reviewed v4 export's second geometry is the farm's Walking surface.
const html = fs.readFileSync(exportFile, "utf8");
const capture = html.match(/<script id="take"[^>]*>([\s\S]*?)<\/script>/);
assert(capture, "Missing embedded Flint take");
const bytes = inflateSync(Buffer.from(capture[1], "base64"));
const version = bytes.readUInt32LE(0);
assert(version === 4 || version === 5, "Expected v4 or v5 take");
let cursor = 44;
function uint() {
  const n = bytes.readUInt32LE(cursor);
  cursor += 4;
  return n;
}
function array(Type) {
  const count = uint();
  const values = new Type(bytes.buffer, bytes.byteOffset + cursor, count);
  cursor += count * Type.BYTES_PER_ELEMENT;
  return values;
}
function geometry() {
  const positions = array(Float32Array), normals = array(Float32Array);
  const uvs = array(Float32Array), colors = array(Uint8Array);
  const indices = array(Uint32Array);
  const uvs1 = version >= 5 ? array(Float32Array) : null;
  return { vertices: positions.length / 3, source: { positions, normals, uvs, uvs1, colors, indices } };
}
assert(uint() >= 2);
geometry();
const walking = geometry();
assert.equal(walking.source.indices.length / 3, 61952, "Unexpected walking mesh");
const { positions, uvs, indices } = walking.source;
const draw = { id: 0, handle: 0, matrix: new THREE.Matrix4().toArray() };
const resolve = d => d;
const picker = createPicker([walking], [draw], resolve);
const flintStart = performance.now();
assert(picker.intersect(0,100,0,0,-1,0,resolve), "Cold Flint pick missed the terrain");
const flintFirstMs = performance.now() - flintStart;
const model = new THREE.BufferGeometry();
model.setAttribute("position", new THREE.BufferAttribute(positions, 3));
model.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
model.setIndex(new THREE.BufferAttribute(indices, 1));
const original = new THREE.Mesh(model, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
const indexed = new THREE.Mesh(model.clone(), original.material);
const buildStart = performance.now();
indexed.geometry.boundsTree = new MeshBVH(indexed.geometry, { indirect: true });
const buildMs = performance.now() - buildStart;
indexed.raycast = acceleratedRaycast;
const ray = new THREE.Raycaster();
ray.ray.direction.set(0, -1, 0);
ray.firstHitOnly = true; // Read by the BVH add-on. Core returns the sorted hit list.
const hits = [];
function threePick(mesh, x, z) {
  hits.length = 0;
  ray.ray.origin.set(x, 100, z);
  ray.intersectObject(mesh, false, hits);
  return hits[0]?.distance;
}
const methods = [
  ["Flint", (x, z) => picker.intersect(x, 100, z, 0, -1, 0, resolve)?.values[3]],
  ["Three core", (x, z) => threePick(original, x, z)],
  ["Three with BVH", (x, z) => threePick(indexed, x, z)],
];
let seed = 42;
function random() {
  seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
  return seed / 4294967296;
}
const rays = Array.from({ length: 256 }, () => [-131 + random() * 350, -163 + random() * 350]);
for (const [x, z] of rays) {
  const distances = methods.map(([, pick]) => pick(x, z));
  assert(distances.every(d => Number.isFinite(d) && Math.abs(d - distances[0]) < .0001));
}
const timings = methods.map(() => []);
for (let round = 0; round < 3; round++) {
  for (let k = 0; k < methods.length; k++) {
    const i = (k + round) % methods.length;
    for (const [x, z] of rays) {
      const start = performance.now();
      methods[i][1](x, z);
      timings[i].push(performance.now() - start);
    }
  }
}
console.log("Node", process.version, process.arch, "Three r" + THREE.REVISION,
            "triangles", indices.length / 3, "Flint first hit including build ms", flintFirstMs.toFixed(2),
            "Three add-on build ms", buildMs.toFixed(2));
for (const [i, [name]] of methods.entries()) {
  const sorted = timings[i].sort((a, b) => a - b);
  const percentile = p => sorted[Math.ceil(p * sorted.length) - 1].toFixed(4);
  console.log(name, "queries", sorted.length, "median ms", percentile(.5), "p95 ms", percentile(.95));
}
