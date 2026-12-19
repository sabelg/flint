#!/usr/bin/env node
// A moving-camera WebGPU workload using common geometry and 24 material maps.
// Lighting models and postprocessing differ. This is not a pixel-equivalence test.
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

const HTML_FLINT = `<!doctype html><html><body style="margin:0;background:#000">
<canvas id="c" width="1280" height="720"></canvas>
<script src="/tools/sketch_wasm_math.js"></script>
<script src="/tools/sketch_meshlets.js"></script>
<script src="/tools/sketch_megabuffer.js"></script>
<script src="/tools/sketch_visbuffer.js"></script>
<script src="/tools/sketch_webgpu.js"></script>
<script type="module">
window.__runFlintArchViz = async (lightCount) => {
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
  W.flint_nv_set_dusk(sp, 1.0, 1);
  W.flint_nv_step(sp, 1/60, 0, 0, 0, 0, 0, 0, 1280/720);

  const renderer = await globalThis.createFlintWebGPURenderer(c, { preferredBackend: "webgpu", profile: true, shadowCache: false });
  renderer.setStylizedPost({ exposure: 2.0, bloomStrength: 0.45, lutStrength: 0, inkStrength: 0, kuwaharaStrength: 0, hatchStrength: 0 });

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

  const gpuSamples = [];
  const cpuSamples = [];
  let lastProf = -1;
  for (let f = 0; f < 60 + 120; f++) {
    W.flint_nv_step(sp, 1/60, 0, 0, 0, Math.sin(f * 0.03) * 0.002, 0, 0, 1280/720);
    lights.set(baseLights, 0);
    for (let li = 28; li < lightCount; li++) {
      const o = li * 16;
      const a = (li / lightCount) * Math.PI * 2;
      lights[o] = Math.cos(a) * 5.2; lights[o + 1] = 1.6 + (li % 3) * 3.1; lights[o + 2] = Math.sin(a) * 5.2;
      lights[o + 3] = 7.0; lights[o + 4] = 1.0; lights[o + 5] = 0.74; lights[o + 6] = 0.42; lights[o + 7] = 2.2;
      lights[o + 9] = -1.0;
    }
    const t0 = performance.now();
    renderer.renderFrame({
      width: 1280, height: 720, viewProj: vp,
      eye: [cameraBuf[16], cameraBuf[17], cameraBuf[18]], forward: [cameraBuf[19], cameraBuf[20], cameraBuf[21]],
      right: [cameraBuf[22], cameraBuf[23], cameraBuf[24]], up: [cameraBuf[25], cameraBuf[26], cameraBuf[27]],
      tanHalfFov: cameraBuf[28], aspect: 1280/720, halfHeight: 0, time: f / 60,
      frame: { sun: [-0.72, 0.18, -0.66], sunlight: [0.22, 0.16, 0.24], sky: [0xff1e2742, 0xff66586b], environment: [0.35, 0.52], fogDensity: 0.008, lights },
      draws, geometry, lightRows: lights,
    });
    const cpu = performance.now() - t0;
    if ((f & 1) === 1) await renderer.device.queue.onSubmittedWorkDone();
    const st = renderer.getStats();
    if (f >= 60) {
      cpuSamples.push(cpu);
      if (Number.isFinite(st.profiledFrame) && st.profiledFrame > lastProf && Number.isFinite(st.gpuFrameMs)) {
        lastProf = st.profiledFrame;
        gpuSamples.push(st.gpuFrameMs);
      }
    }
  }
  await renderer.device.queue.onSubmittedWorkDone();
  await new Promise((r) => setTimeout(r, 30));
  gpuSamples.sort((a,b) => a - b); cpuSamples.sort((a,b) => a - b);
  return {
    arm: "flint-v37-webgpu", lightCount,
    gpuMedianMs: +(gpuSamples[gpuSamples.length >> 1] || 0).toFixed(4),
    cpuMedianMs: +(cpuSamples[cpuSamples.length >> 1] || 0).toFixed(4),
    samples: gpuSamples.length,
  };
};
</script></body></html>`;

const HTML_THREE = `<!doctype html><html><body style="margin:0;background:#000">
<canvas id="c" width="1280" height="720"></canvas>
<script src="/tools/sketch_wasm_math.js"></script>
<script type="importmap">{"imports":{"three":"/three/build/three.webgpu.js","three/webgpu":"/three/build/three.webgpu.js","three/tsl":"/three/build/three.tsl.js","three/addons/":"/three/examples/jsm/"}}</script>
<script type="module">
import * as THREE from "three/webgpu";
import { pass } from "three/tsl";
import { bloom } from "three/addons/tsl/display/BloomNode.js";

window.__runThreeArchViz = async (lightCount) => {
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
  W.flint_nv_set_dusk(sp, 1.0, 1);
  W.flint_nv_step(sp, 1/60, 0, 0, 0, 0, 0, 0, 1280/720);

  const renderer = new THREE.WebGPURenderer({ canvas: c, antialias: false, powerPreference: "high-performance", trackTimestamp: true });
  renderer.setPixelRatio(1);
  renderer.setSize(1280, 720, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.15;
  await renderer.init();

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x16192a);
  scene.fog = new THREE.FogExp2(0x28202c, 0.008);
  const camera = new THREE.PerspectiveCamera(49, 1280/720, 0.12, 180);

  const sun = new THREE.DirectionalLight(0x3a2a40, 0.35);
  sun.position.set(-14, 4, -13);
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
    dt.generateMipmaps = true;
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
      pl.distance = baseLights[o+3];
      pl.intensity = baseLights[o+7];
    } else {
      const a = (li / lightCount) * Math.PI * 2;
      pl.position.set(Math.cos(a) * 5.2, 1.6 + (li % 3) * 3.1, Math.sin(a) * 5.2);
    }
    scene.add(pl);
  }

  const post = new THREE.PostProcessing(renderer);
  const scenePass = pass(scene, camera);
  const sceneCol = scenePass.getTextureNode("output");
  post.outputNode = sceneCol.add(bloom(sceneCol, 0.45, 0.4, 0.85));

  const cameraBuf = new Float32Array(buf, W.flint_nv_camera_ptr(sp) >>> 0, 32);
  const gpuSamples = [];
  const cpuSamples = [];
  let resolveInFlight = false;
  const gpuDevice = renderer.backend?.device;

  for (let f = 0; f < 60 + 120; f++) {
    W.flint_nv_step(sp, 1/60, 0, 0, 0, Math.sin(f * 0.03) * 0.002, 0, 0, 1280/720);
    camera.position.set(cameraBuf[16], cameraBuf[17], cameraBuf[18]);
    camera.lookAt(cameraBuf[16] + cameraBuf[19]*10, cameraBuf[17] + cameraBuf[20]*10, cameraBuf[18] + cameraBuf[21]*10);
    if (renderer.info?.autoReset) renderer.info.reset();
    if (renderer._nodes?.nodeFrame) {
      renderer._nodes.nodeFrame.update();
      renderer.info.frame = renderer._nodes.nodeFrame.frameId;
    }
    const t0 = performance.now();
    post.render();
    const cpu = performance.now() - t0;
    if (f >= 60) {
      cpuSamples.push(cpu);
      if (!resolveInFlight && renderer.backend?.trackTimestamp) {
        resolveInFlight = true;
        const pR = renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER);
        const pC = renderer.backend?.timestampQueryPool?.compute ? renderer.resolveTimestampsAsync(THREE.TimestampQuery.COMPUTE) : Promise.resolve(0);
        Promise.all([pR, pC]).then(([rMs, cMs]) => {
          const tot = (Number.isFinite(rMs) && rMs > 0 ? rMs : 0) + (Number.isFinite(cMs) && cMs > 0 ? cMs : 0);
          if (tot > 0) gpuSamples.push(tot);
        }).finally(() => { resolveInFlight = false; });
      }
    }
    if ((f & 1) === 1 && gpuDevice) await gpuDevice.queue.onSubmittedWorkDone();
  }
  if (gpuDevice) await gpuDevice.queue.onSubmittedWorkDone();
  await new Promise((r) => setTimeout(r, 40));
  gpuSamples.sort((a,b) => a - b); cpuSamples.sort((a,b) => a - b);
  return {
    arm: "three-r187-webgpu", lightCount,
    gpuMedianMs: +(gpuSamples[gpuSamples.length >> 1] || 0).toFixed(4),
    cpuMedianMs: +(cpuSamples[cpuSamples.length >> 1] || 0).toFixed(4),
    samples: gpuSamples.length,
  };
};
</script></body></html>`;

const mimes = { ".html": "text/html", ".js": "application/javascript", ".wasm": "application/wasm" };
const srv = http.createServer((req, res) => {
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

async function main() {
  await new Promise((r) => srv.listen(8798, "127.0.0.1", r));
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
    const results = [];
    for (const lightCount of [28, 64]) {
      const ctxF = await browser.newContext({ viewport: { width: 1280, height: 720 } });
      const pF = await ctxF.newPage();
      await pF.goto("http://127.0.0.1:8798/flint.html", { waitUntil: "domcontentloaded" });
      const resF = await pF.evaluate((n) => window.__runFlintArchViz(n), lightCount);
      await ctxF.close();

      const ctxT = await browser.newContext({ viewport: { width: 1280, height: 720 } });
      const pT = await ctxT.newPage();
      await pT.goto("http://127.0.0.1:8798/three.html", { waitUntil: "domcontentloaded" });
      const resT = await pT.evaluate((n) => window.__runThreeArchViz(n), lightCount);
      await ctxT.close();

      results.push({
        lightCount,
        flint: resF,
        three: resT,
        gpuSpeedupX: resT.gpuMedianMs && resF.gpuMedianMs ? +(resT.gpuMedianMs / resF.gpuMedianMs).toFixed(2) : null,
        cpuSpeedupX: resT.cpuMedianMs && resF.cpuMedianMs ? +(resT.cpuMedianMs / resF.cpuMedianMs).toFixed(2) : null,
      });
    }
    console.log(JSON.stringify(results, null, 2));
  } finally {
    await browser.close();
    srv.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
