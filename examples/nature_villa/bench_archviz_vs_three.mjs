#!/usr/bin/env node
// A moving-camera WebGPU workload using common geometry and 24 material maps.
// Lighting models and postprocessing differ. This is not a pixel-equivalence test.
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import path from "node:path";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const DIST = path.dirname(fileURLToPath(import.meta.url));
const WT = path.resolve(DIST, "../..");
const THREE_DIR = process.env.THREE_DIR || path.resolve(path.dirname(require.resolve("three")), "..");
const materialMaps = [[1,2,3],[7,8,9],[4,5,6],[0,0,0],[10,11,12],[13,14,15],[23,24,25],
                      [0,0,0],[20,21,22],[16,17,18],[16,17,18],[0,0,0],[0,0,0]];

const HTML_FLINT = `<!doctype html><html><link rel="icon" href="data:,"><body style="margin:0;background:#000;overflow:hidden">
<canvas id="c" width="1280" height="720"></canvas>
<script src="/tools/sketch_wasm_math.js"></script>
<script src="/tools/sketch_meshlets.js"></script>
<script src="/tools/sketch_megabuffer.js"></script>
<script src="/tools/sketch_visbuffer.js"></script>
<script src="/tools/sketch_webgpu.js"></script>
<script src="/bench_webgpu.js"></script>
<script type="module">
window.runVilla = async ({lightCount, room, bloomOn, policy, presentation, depth, wideBloom}) => {
  const c = document.getElementById("c");
  const wasmBytes = await (await fetch("/nature_villa.wasm")).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(wasmBytes, { env: globalThis.flintWasmMathImports() });
  const W = instance.exports;
  const mem = W.memory;
  const hb = (typeof W.__heap_base === "object" ? W.__heap_base.value : W.__heap_base) >>> 0;
  const sp = ((hb + 63) & ~63) >>> 0;
  const need = sp + (W.flint_nv_state_size() >>> 0) + 65536;
  if (mem.buffer.byteLength < need) mem.grow(Math.ceil((need - mem.buffer.byteLength) / 65536));
  W.flint_nv_init(sp);
  W.flint_nv_set_dusk(sp, 1.0, 1); if(room)W.flint_nv_walk_to(sp,room,1);
  W.flint_nv_step(sp, 1/60, 0, 0, 0, 0, 0, 0, 1280/720);

  const renderer = await globalThis.createFlintWebGPURenderer(c, { preferredBackend: "webgpu", profile: false, shadowCache: true,
    presentation, onPresent:benchPresent, maxPresentationBatches:depth, wideBloom });
  renderer.setStylizedPost({ exposure: 2.0, bloomStrength: bloomOn?0.45:0, lutStrength: 0, inkStrength: 0, kuwaharaStrength: 0, hatchStrength: 0 });

  const buf = mem.buffer;
  const texPtr = W.flint_nv_tex_ptr(sp) >>> 0;
  for (let t = 0; t < 25; t++) {
    if (t === 18) continue; // The WebGPU comparison excludes the tour-only lightmap.
    const d = W.flint_nv_gen_texture(sp, t);
    renderer.uploadTexture(t + 1, d, d, new Uint8Array(buf, texPtr, d * d * 4).slice());
  }
  const pPtr = W.flint_nv_static_pos_ptr(sp) >>> 0;
  const nPtr = W.flint_nv_static_norm_ptr(sp) >>> 0;
  const uPtr = W.flint_nv_static_uv_ptr(sp) >>> 0;
  const iPtr = W.flint_nv_static_idx_ptr(sp) >>> 0;
  const geometry = [];
  for (let m = 0; m < 13; m++) {
    const vc = W.flint_nv_build_mesh(sp, m);
    if (vc <= 0) throw new Error("Villa mesh is empty or exceeds staging capacity");
    const ic = W.flint_nv_static_idx_count(sp);
    const rec = {
      source: {
        positions: new Float32Array(buf, pPtr, vc * 3).slice(),
        colors: new Uint8Array(buf, W.flint_nv_static_rgba_ptr(sp), vc * 4).slice(),
        normals: new Float32Array(buf, nPtr, vc * 3).slice(),
        uvs: new Float32Array(buf, uPtr, vc * 2).slice(),
        indices: new Uint32Array(buf, iPtr, ic).slice(),
      },
      topologyRevision: 1, uploadRevision: 1,
    };
    geometry.push(rec);
    renderer.uploadMesh(m, rec);
  }
  const cameraBuf = new Float32Array(buf, W.flint_nv_camera_ptr(sp) >>> 0, 32);
  const vp = new Float32Array(buf, W.flint_nv_camera_ptr(sp) >>> 0, 16);
  const baseLights = new Float32Array(buf, W.flint_nv_lights_ptr(sp) >>> 0, 28 * 16);
  const lights = new Float32Array(lightCount * 16);
  lights.set(baseLights, 0);
  for (let li = 28; li < lightCount; li++) {
    const o = li * 16;
    const a = (li / lightCount) * Math.PI * 2;
    lights[o] = Math.cos(a) * 5.2; lights[o + 1] = 1.6 + (li % 3) * 3.1; lights[o + 2] = Math.sin(a) * 5.2;
    lights[o + 3] = 7.0; lights[o + 4] = 1.0; lights[o + 5] = 0.74; lights[o + 6] = 0.42; lights[o + 7] = 2.2;
    lights[o + 9] = -1.0;
  }
  const idMat = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  const mapSpec = ${JSON.stringify(materialMaps.map(m => [...m,0]))};
  const draws = [];
  for (let m = 0; m < 13; m++) {
    const isGlass = m === 7;
    draws.push({
      id: m, handle: m + 1, matrix: idMat, color: [0.95, 0.92, 0.88],
      surface: [0.75, m === 3 ? 0.8 : 0.0, isGlass ? 0.28 : 1.0, (m === 9 || m === 10) ? 0.65 : 0.0],
      opacity: isGlass ? 0.28 : 1.0, coat: [0.1, 0.2],
      emission: m === 11 ? [5.5, 4.0, 2.2] : [0,0,0],
      maps: mapSpec[m],
      alphaCutoff: (m === 9 || m === 10) ? 0.44 : 0.0,
      doubleSided: isGlass || m === 9 || m === 10, transparent: isGlass, blend: isGlass,
    });
  }

  function draw(f) {
    W.flint_nv_step(sp, 1/60, 0, 0, 0, Math.sin(f * 0.03) * 0.002, 0, 0, 1280/720);
    renderer.renderFrame({
      width: 1280, height: 720, viewProj: vp,
      eye: [cameraBuf[16], cameraBuf[17], cameraBuf[18]], forward: [cameraBuf[19], cameraBuf[20], cameraBuf[21]],
      right: [cameraBuf[22], cameraBuf[23], cameraBuf[24]], up: [cameraBuf[25], cameraBuf[26], cameraBuf[27]],
      tanHalfFov: cameraBuf[28], aspect: 1280/720, halfHeight: 0, time: f / 60,
      frame: { sun: [-0.72, 0.18, -0.66], sunlight: [0.22, 0.16, 0.24], sky: [0xff1e2742, 0xff66586b], environment: [0.35, 0.52], fogDensity: 0.008, lights },
      draws, geometry, lightRows: lights,
    });
  }
  return measure(renderer.device, renderer, draw, cameraBuf, () => {
    const st = renderer.getStats();
    return { shadowHits: st.shadowHits, shadowRenders: st.shadowRenders, draws: st.drawCalls,
      triangles: st.triangles, prepass: st.depthPrepassActive, lights: st.lightCount, wideBloom:st.wideBloom };
  }, () => W.flint_nv_walk_to(sp, room, 1), policy);
};
</script></body></html>`;

const HTML_THREE = `<!doctype html><html><link rel="icon" href="data:,"><body style="margin:0;background:#000;overflow:hidden">
<canvas id="c" width="1280" height="720"></canvas>
<script src="/tools/sketch_wasm_math.js"></script>
<script src="/tools/sketch_webgpu.js"></script>
<script type="importmap">{"imports":{"three":"/three/build/three.webgpu.js","three/webgpu":"/three/build/three.webgpu.js","three/tsl":"/three/build/three.tsl.js","three/addons/":"/three/examples/jsm/"}}</script>
<script src="/bench_webgpu.js"></script>
<script type="module">
import * as THREE from "three/webgpu";
import { ClusteredLighting } from "three/addons/lighting/ClusteredLighting.js";
import { pass } from "three/tsl";
import { bloom } from "three/addons/tsl/display/BloomNode.js";

window.runVilla = async ({lightCount, room, tile, bloomOn, policy, presentation, depth, wideBloom}) => {
  const c = document.getElementById("c");
  const wasmBytes = await (await fetch("/nature_villa.wasm")).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(wasmBytes, { env: globalThis.flintWasmMathImports() });
  const W = instance.exports;
  const mem = W.memory;
  const hb = (typeof W.__heap_base === "object" ? W.__heap_base.value : W.__heap_base) >>> 0;
  const sp = ((hb + 63) & ~63) >>> 0;
  const need = sp + (W.flint_nv_state_size() >>> 0) + 65536;
  if (mem.buffer.byteLength < need) mem.grow(Math.ceil((need - mem.buffer.byteLength) / 65536));
  W.flint_nv_init(sp);
  W.flint_nv_set_dusk(sp, 1.0, 1); if(room)W.flint_nv_walk_to(sp,room,1);
  W.flint_nv_step(sp, 1/60, 0, 0, 0, 0, 0, 0, 1280/720);

  const context = presentation === "direct" ? undefined : createFlintPresentationContext(c, {
    mode:presentation, maxPending:depth, onPresent:benchPresent,
  });
  const renderer = new THREE.WebGPURenderer({ canvas: c, context, antialias: false, powerPreference: "high-performance", trackTimestamp: false });
  renderer.lighting = new ClusteredLighting(64,tile,24,64);
  renderer.setPixelRatio(1);
  renderer.setSize(1280, 720, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.15;
  await renderer.init(); renderer.info.autoReset=false;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x16192a);
  scene.fog = new THREE.FogExp2(0x28202c, 0.008);
  const camera = new THREE.PerspectiveCamera(49, 1280/720, 0.12, 180);

  const sun = new THREE.DirectionalLight(0x3a2a40, 0.35);
  const startCam=new Float32Array(W.memory.buffer,W.flint_nv_camera_ptr(sp)>>>0,32);
  camera.fov=2*Math.atan(startCam[28])*180/Math.PI;
  camera.updateProjectionMatrix();
  sun.target.position.set(startCam[16],startCam[17],startCam[18]);
  scene.add(sun.target);
  sun.position.set(-0.72,0.18,-0.66).normalize().multiplyScalar(28).add(sun.target.position);
  Object.assign(sun.shadow.camera,{left:-28,right:28,top:28,bottom:-28,near:0.001,far:56});
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.autoUpdate=false; sun.shadow.needsUpdate=true;
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  scene.add(sun);
  scene.add(new THREE.HemisphereLight(0x243255, 0x1a151c, 0.45));

  const buf = mem.buffer;
  const texPtr = W.flint_nv_tex_ptr(sp) >>> 0;
  const texs = [null];
  for (let t = 0; t < 25; t++) {
    if (t === 18) continue; // The WebGPU comparison excludes the tour-only lightmap.
    const d = W.flint_nv_gen_texture(sp, t);
    const data = new Uint8Array(buf, texPtr, d * d * 4).slice();
    const dt = new THREE.DataTexture(data, d, d, THREE.RGBAFormat);
    dt.wrapS = dt.wrapT = THREE.RepeatWrapping;
    dt.magFilter=THREE.LinearFilter; dt.generateMipmaps = true;
    dt.minFilter = THREE.LinearMipmapLinearFilter;
    dt.needsUpdate = true;
    texs[t+1] = dt;
  }

  const pPtr = W.flint_nv_static_pos_ptr(sp) >>> 0;
  const nPtr = W.flint_nv_static_norm_ptr(sp) >>> 0;
  const uPtr = W.flint_nv_static_uv_ptr(sp) >>> 0;
  const iPtr = W.flint_nv_static_idx_ptr(sp) >>> 0;
  const mapSpec = ${JSON.stringify(materialMaps)};
  for (let m = 0; m < 13; m++) {
    const vc = W.flint_nv_build_mesh(sp, m);
    if (vc <= 0) throw new Error("Villa mesh is empty or exceeds staging capacity");
    const ic = W.flint_nv_static_idx_count(sp);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("color", new THREE.BufferAttribute(new Uint8Array(buf, W.flint_nv_static_rgba_ptr(sp), vc * 4).slice(), 4, true));
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buf, pPtr, vc * 3).slice(), 3));
    geo.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(buf, nPtr, vc * 3).slice(), 3));
    geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(buf, uPtr, vc * 2).slice(), 2));
    geo.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, iPtr, ic).slice(), 1));
    const ms = mapSpec[m];
    const isGlass = m === 7;
    const isFoliage = m === 9 || m === 10;
    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true, color: 0xf2ebe0, roughness: 0.75, metalness: m === 3 ? 0.8 : 0.0,
      map: ms[0] ? texs[ms[0]] : null,
      normalMap: ms[1] ? texs[ms[1]] : null,
      roughnessMap: ms[2] ? texs[ms[2]] : null,
      emissive: m === 11 ? new THREE.Color(0xffc068) : new THREE.Color(0x000000),
      emissiveIntensity: m === 11 ? 4.5 : 0.0,
      transparent: isGlass, opacity: isGlass ? 0.28 : 1.0,
      alphaTest: isFoliage ? 0.44 : 0.0,
      side: (isGlass || isFoliage) ? THREE.DoubleSide : THREE.FrontSide,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = !isGlass;
    mesh.receiveShadow = true;
    mesh.matrixAutoUpdate = false;
    scene.add(mesh);
  }

  const baseLights = new Float32Array(buf, W.flint_nv_lights_ptr(sp) >>> 0, 28 * 16);
  for (let li = 0; li < lightCount; li++) {
    const pl = new THREE.PointLight(0xffbd6b, 2.2, 7.5, 2.0);
    if (li < 28) {
      const o = li * 16;
      pl.position.set(baseLights[o], baseLights[o+1], baseLights[o+2]);
      pl.color.setRGB(baseLights[o+4],baseLights[o+5],baseLights[o+6]);
      pl.distance = baseLights[o+3];
      pl.intensity = baseLights[o+7];
    } else {
      const a = (li / lightCount) * Math.PI * 2;
      pl.distance=7;pl.color.setRGB(1,0.74,0.42);
      pl.position.set(Math.cos(a) * 5.2, 1.6 + (li % 3) * 3.1, Math.sin(a) * 5.2);
    }
    scene.add(pl);
  }

  const post = new THREE.RenderPipeline(renderer);
  const scenePass = pass(scene, camera);
  const sceneCol = scenePass.getTextureNode("output");
  post.outputNode = sceneCol.add(bloom(sceneCol, 0.45, 0.4, 0.85));

  const cameraBuf = new Float32Array(buf, W.flint_nv_camera_ptr(sp) >>> 0, 32);
  function draw(f) {
    W.flint_nv_step(sp, 1/60, 0, 0, 0, Math.sin(f * 0.03) * 0.002, 0, 0, 1280/720);
    camera.position.set(cameraBuf[16], cameraBuf[17], cameraBuf[18]);
    camera.lookAt(cameraBuf[16] + cameraBuf[19]*10, cameraBuf[17] + cameraBuf[20]*10, cameraBuf[18] + cameraBuf[21]*10);
    renderer.info.reset();
    if (renderer._nodes?.nodeFrame) {
      renderer._nodes.nodeFrame.update();
      renderer.info.frame = renderer._nodes.nodeFrame.frameId;
    }

    if(bloomOn)post.render(); else renderer.render(scene,camera);
  }
  const device = renderer.backend.device;
  const scheduler = createFlintFrameScheduler(device.queue, globalThis, null, context);
  return measure(device, scheduler, draw, cameraBuf, () => ({
    renderCalls: renderer.info.render.calls, triangles: renderer.info.render.triangles,
    lighting: renderer.lighting.constructor.name, revision: THREE.REVISION,
    lights: scene.children.filter(c => c.isPointLight).length,
  }), () => W.flint_nv_walk_to(sp, room, 1), policy);
};
</script></body></html>`;

const mimes = { ".html": "text/html", ".js": "application/javascript", ".wasm": "application/wasm" };
const srv = http.createServer((req, res) => {
  res.setHeader("Cross-Origin-Opener-Policy","same-origin");res.setHeader("Cross-Origin-Embedder-Policy","require-corp");
  const u = (req.url || "/").split("?")[0];
  if (u === "/flint.html") { res.writeHead(200, { "Content-Type": "text/html" }); res.end(HTML_FLINT); return; }
  if (u === "/three.html") { res.writeHead(200, { "Content-Type": "text/html" }); res.end(HTML_THREE); return; }
  const [base, rel] = u.startsWith("/three/") ? [THREE_DIR, u.slice(7)]
    : u.startsWith("/tools/") ? [path.join(WT,"tools"), u.slice(7)] : [DIST, u.slice(1)];
  const fp = path.resolve(base, rel);
  if (!fp.startsWith(path.resolve(base) + path.sep) || !fs.statSync(fp, {throwIfNoEntry:false})?.isFile()) { res.writeHead(404); res.end("404"); return; }
  res.writeHead(200, { "Content-Type": mimes[path.extname(fp)] || "application/octet-stream" });
  fs.createReadStream(fp).pipe(res);
});

function schedule(depth, tile, policy) {
  const cases = [];
  for (let r = 0; r < 4; r++) {
    const views = [[0,28], [3,28], [0,64], [3,64]];
    if (r % 2) views.reverse();
    for (const [i, [room, lightCount]] of views.entries()) {
      const order = ["flint", "three"];
      if ((r === 1 || r === 2) !== ((i + r) % 2 === 1)) order.reverse();
      for (const bloomOn of (r + i) % 2 ? [true, false] : [false, true]) {
        for (const mode of order)
          cases.push({ rep: r + 1, room, lightCount, bloomOn, mode, depth, tile, policy });
      }
    }
  }
  return cases;
}

function validate(row) {
  const { mode, wall, trace, depth, warnings, adapter } = row;
  assert.deepEqual(warnings, []);
  assert(!/swiftshader|llvmpipe|software/i.test(adapter.join(" ")), "Software adapter");
  for (const phase of [wall, trace]) {
    assert.deepEqual(phase.queue, { frames: 160, batches: 80, peakBatches: depth });
    const q = phase.scheduling;
    assert.equal(q.completions, 80);
    assert(q.minimumUsed >= Math.min(depth, 2) && q.limit <= depth);
    assert(phase.gpuActiveMs > 0 && q.busyFraction >= 0 && q.busyFraction <= 1);
    assert.equal(phase.completionTrace.length, 80);
    assert(phase.completionTrace.every(v => v > 0));
    if (row.policy.adaptive === false) assert.equal(q.reductions + q.increases, 0);
    if (row.policy.pacing === false) assert.equal(q.midpointFences, 0);
    if (row.presentation !== "direct") {
      assert.equal(q.presentation.mode,row.presentation);
      assert.equal(q.presentation.rendered,160);
      assert.equal(q.presentation.presented,phase.presentations.length);
      assert(q.presentation.peakTextures<=depth+1 && !q.presentation.backpressure);
    }
    if (row.presentation === "latest") {
      assert.equal(q.presentation.lastIndex,159);
      assert(phase.presentations.every((v,i,a)=>v.startToCopyDone>=v.startToSubmit &&
        (!i || v.index>a[i-1].index)));
      assert(phase.presentationLatency.p95>0);
    } else assert.equal(phase.presentations.length,0);
    const d = phase.details;
    if (mode === "flint") {
      assert.equal(d.shadowRenders, 1);
      assert(d.shadowHits >= 219);
      assert.equal(d.draws, 13);
      assert.equal(d.lights, row.lightCount);
      assert.equal(d.triangles, 244198);
      assert.equal(Boolean(trace.passes.bloom), row.bloomOn);
    } else {
      assert.equal(d.revision, "187");
      assert.equal(d.lighting, "ClusteredLighting");
      assert(d.triangles >= 244198);
      assert.equal(d.lights, row.lightCount);
    }
  }
  assert.deepEqual(wall.pose, trace.pose);
  assert.equal(wall.completionTrace.length, 80);
  assert.equal(wall.latencyTrace.length, 160);
  assert.equal(trace.sample.length, 160);
  assert.equal(trace.timeline.length, 80);
  assert.equal(trace.copyMs.length, trace.presentations.length);
  for (const point of trace.timeline.slice(1)) {
    assert(point.gpuIntervalMs > 0 && point.notificationIntervalMs >= 0);
    assert(Number.isFinite(point.deliveryDeltaMs));
  }
  for (const [span, active, , submits, , waits] of trace.sample) {
    assert(span > 0 && active > 0 && submits >= 1 && waits === 0);
    if (mode === "flint") assert.equal(submits, 1);
  }
}

function paired(a, b) {
  const [f, t] = a.mode === "flint" ? [a, b] : [b, a];
  assert.equal(f.mode, "flint");
  assert.equal(t.mode, "three");
  for (const key of ["room", "lightCount", "bloomOn", "rep", "depth", "tile", "policy", "adapter", "presentation"])
    assert.deepEqual(f[key], t[key]);
  assert.deepEqual(f.wall.pose, t.wall.pose);
  const pair = { view: f.room ? "living" : "street", lights: f.lightCount, bloom: +f.bloomOn,
    repeat: f.rep, first: a.mode, batches: f.depth, tile: t.tile, presentation:f.presentation };
  for (const { mode, wall, trace } of [f, t]) {
    pair[mode+"_presented"]=wall.presentations.length;
    pair[mode+"_superseded"]=wall.scheduling.presentation?.superseded ?? "";
    pair[mode+"_copy_done_p95"]=wall.presentationLatency?.p95 ?? "";
    pair[mode+"_fallbacks"]=wall.scheduling.presentation?.fallbacks ?? 0;
    const values = { elapsed: wall.elapsed, gpu_mean_with_copies:trace.gpuMeanWithCopies, gpu: trace.gpu.p50, gpu_p95: trace.gpu.p95,
      completion_p95: wall.completion.p95, frame_p95: wall.latency.p95, submits: trace.submits };
    for (const [name, value] of Object.entries(values)) {
      assert(Number.isFinite(value) && value > 0);
      pair[mode + "_" + name] = value;
    }
  }
  return pair;
}

function summarize(pairs, out) {
  assert.equal(pairs.length, 32);
  assert.equal(new Set(pairs.map(p => [p.view,p.lights,p.bloom,p.repeat].join("/"))).size, 32);
  const median = values => {
    const a = values.slice().sort((x, y) => x - y);
    return (a[(a.length - 1) >> 1] + a[a.length >> 1]) / 2;
  };
  const groups = {};
  for (const name of ["off", "on", "all"]) {
    const rows = pairs.filter(p => name === "all" || p.bloom === +(name === "on"));
    const metrics = ["elapsed", "gpu", "completion_p95", "frame_p95", "gpu_p95", "gpu_mean_with_copies"];
    if (rows[0].presentation === "latest") metrics.push("copy_done_p95");
    const wins = (p, k) => p["flint_" + k] < p["three_" + k];
    const group = groups[name] = { pairs: rows.length };
    for (const k of metrics) {
      const flint = median(rows.map(p => p["flint_" + k]));
      const three = median(rows.map(p => p["three_" + k]));
      group[k] = { flint, three, wins: rows.filter(p => wins(p, k)).length };
    }
    group.elapsedAndGPU = rows.filter(p => wins(p, "elapsed") && wins(p, "gpu")).length;
    group.allThree = rows.filter(p => metrics.slice(0, 3).every(k => wins(p, k))).length;
  }
  const csv = [Object.keys(pairs[0]), ...pairs.map(p => Object.values(p))];
  fs.writeFileSync(path.join(out, "pairs.csv"), csv.map(r => r.join(",")).join("\n") + "\n");
  fs.writeFileSync(path.join(out, "summary.json"), JSON.stringify(groups, null, 2) + "\n");
  console.log(groups);
}

async function main() {
  const depth = Number(process.env.QUEUE_DEPTH || 3);
  const policy = {};
  // Empty options exercise the shipping defaults on both renderers.
  if (process.env.QUEUE_DEPTH) policy.maxBatchesInFlight = depth;
  if (process.env.FIXED_QUEUE === "1") Object.assign(policy, {adaptive:false, pacing:false});
  const tile = Number(process.env.THREE_TILE || 80);
  assert(Number.isInteger(depth) && depth >= 1 && depth <= 64);
  assert(Number.isInteger(tile) && tile >= 1 && tile <= 1280);
  const out = path.resolve(process.argv[2] || "build/villa/bench-" + Date.now());
  fs.mkdirSync(out, { recursive: true });
  const raw = path.join(out, "runs.jsonl");
  fs.writeFileSync(raw, "", { flag: "wx" });
  const presentation = process.env.PRESENTATION || "latest";
  assert(["direct","offscreen","latest"].includes(presentation));
  const wideBloom = process.env.WIDE_BLOOM !== "0";
  const cases = schedule(depth, tile, policy).map(job=>({...job,presentation,wideBloom}));
  fs.writeFileSync(path.join(out, "schedule.json"), JSON.stringify(cases, null, 2));
  await new Promise(resolve => srv.listen(0, "127.0.0.1", resolve));
  const url = "http://127.0.0.1:" + srv.address().port;
  const env = { ...process.env };
  const icd = "/usr/share/vulkan/icd.d/nvidia_icd.json";
  if (!env.VK_ICD_FILENAMES && fs.existsSync(icd)) env.VK_ICD_FILENAMES = icd;
  const hasDisplay = Boolean(env.DISPLAY || env.WAYLAND_DISPLAY);
  const browser = await chromium.launch({
    executablePath: process.env.CHROME || "/usr/bin/google-chrome", headless: !hasDisplay, env,
    args: [ ...(hasDisplay ? ["--ozone-platform=x11"] : ["--headless=new"]),
      "--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-gl=angle", "--use-angle=vulkan",
      "--ignore-gpu-blocklist", "--disable-gpu-vsync",
      "--window-size=1320,820", "--window-position=2000,2000" ],
  });
  try {
    console.log(browser.version(), out);
    const pairs = [];
    let previous;
    for (const [i, job] of cases.entries()) {
      const context = await browser.newContext({viewport: {width: 1280, height: 720}});
      const page = await context.newPage();
      const warnings = [];
      page.on("pageerror", e => warnings.push(e.message.slice(0, 300)));
      page.on("console", msg => {
        if (["error","warning"].includes(msg.type())) warnings.push(msg.text().slice(0, 300));
      });
      await page.goto(url + "/" + job.mode + ".html", {waitUntil: "domcontentloaded"});
      const report = await page.evaluate(o => window.runVilla(o), job);
      await context.close();
      const row = { ...job, ...report, warnings, browser: browser.version() };
      fs.appendFileSync(raw, JSON.stringify(row) + "\n");
      validate(row);
      if (previous) { pairs.push(paired(previous, row)); previous = null; }
      else previous = row;
      console.log(i + 1, job.mode, job.room, job.lightCount, +job.bloomOn,
        ...[row.wall.elapsed, row.trace.gpu.p50, row.wall.completion.p95].map(x => x.toFixed(3)));
    }
    summarize(pairs, out);
  } finally {
    await browser.close();
    srv.close();
  }
}

main().catch(e => { console.error(e); process.exit(1); });
