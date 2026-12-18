// Browser-side Stock Three.js r187 WebGPURenderer benchmark harness.
//
// Zero-cheat / zero-strawman best-practice setup:
// - Unmodified stock Three.js r187 WebGPURenderer, MeshStandardMaterial / MeshPhysicalMaterial,
//   DirectionalLight 1024x1024 PCF shadow map, PointLight/SpotLight, PostProcessing + BloomNode,
//   and AgXToneMapping.
// - Static meshes set `matrixAutoUpdate = false` and share BufferGeometries per meshId.
// - Identical geometry+material prop groups use `THREE.InstancedMesh`.
// - Hardware WebGPU `timestamp-query` via `trackTimestamp: true` + `resolveTimestampsAsync()`.

import * as THREE from "three/webgpu";
import { pass } from "three/tsl";
import { bloom } from "three/addons/tsl/display/BloomNode.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import {
  BENCH_SHADOW_EXTENT,
  BENCH_SHADOW_SIZE,
  BENCH_VIEWPORT,
  buildHeavyScene,
  computeStats,
  evaluateFramePose,
} from "./scenes_heavy.mjs";

function nextAnimationFrame() {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

function nextMacrotask() {
  return new Promise((resolve) => {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => resolve(performance.now());
    ch.port2.postMessage(null);
  });
}

function captureCanvasVisuals(canvas) {
  const dataUrl = canvas.toDataURL("image/png");
  const w = 160;
  const h = 90;
  const probe = document.createElement("canvas");
  probe.width = w;
  probe.height = h;
  const ctx2d = probe.getContext("2d", { willReadFrequently: true });
  ctx2d.drawImage(canvas, 0, 0, w, h);
  const rgba = ctx2d.getImageData(0, 0, w, h).data;
  let lumaSum = 0;
  let nonBlack = 0;
  let bright = 0;
  const pixels = w * h;
  for (let i = 0; i < rgba.length; i += 4) {
    const r = rgba[i] / 255;
    const g = rgba[i + 1] / 255;
    const b = rgba[i + 2] / 255;
    const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    lumaSum += y;
    if (y > 0.015) nonBlack++;
    if (y > 0.75) bright++;
  }
  return {
    pngDataUrl: dataUrl,
    meanLuma: lumaSum / pixels,
    nonBlackRatio: nonBlack / pixels,
    brightRatio: bright / pixels,
  };
}

function makeThreeGeometry(mesh) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(mesh.positions, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(mesh.normals, 3));
  geo.setAttribute("uv", new THREE.BufferAttribute(mesh.uvs, 2));
  geo.setIndex(new THREE.BufferAttribute(mesh.indices, 1));
  geo.computeBoundingSphere();
  geo.computeBoundingBox();
  return geo;
}

function makeThreeMaterial(desc) {
  const hasEmissive =
    desc.emission && (desc.emission[0] > 0 || desc.emission[1] > 0 || desc.emission[2] > 0);
  const emissiveColor = hasEmissive
    ? new THREE.Color(desc.emission[0], desc.emission[1], desc.emission[2])
    : new THREE.Color(0, 0, 0);
  const baseParams = {
    color: new THREE.Color(desc.color[0], desc.color[1], desc.color[2]),
    roughness: desc.roughness,
    metalness: desc.metallic,
    emissive: emissiveColor,
    emissiveIntensity: hasEmissive ? 1.0 : 0.0,
  };
  if (desc.coat && desc.coat > 0.01) {
    return new THREE.MeshPhysicalMaterial({
      ...baseParams,
      clearcoat: desc.coat,
      clearcoatRoughness: 0.12,
    });
  }
  return new THREE.MeshStandardMaterial(baseParams);
}

function createPostPipeline(renderer, scene, camera, bloomStrength, bloomRadius, bloomThreshold) {
  const PipelineCtor = THREE.PostProcessing || THREE.RenderPipeline;
  const post = new PipelineCtor(renderer);
  const scenePass = pass(scene, camera);
  const scenePassColor = scenePass.getTextureNode("output");
  if (bloomStrength > 0.001) {
    const bloomPass = bloom(scenePassColor, bloomStrength, bloomRadius, bloomThreshold);
    post.outputNode = scenePassColor.add(bloomPass);
  } else {
    post.outputNode = scenePassColor;
  }
  return post;
}

function summarizeThreePassTimestamps(renderer, passBuckets) {
  const pools = renderer?.backend?.timestampQueryPool;
  if (!pools) return;
  for (const kind of ["render", "compute"]) {
    const pool = pools[kind];
    if (!pool || !pool.timestamps) continue;
    // Group per-frame pass durations for the latest frame present in pool.timestamps
    let latestFrame = -1;
    for (const uid of pool.timestamps.keys()) {
      const m = /:f(\d+)$/.exec(uid);
      if (m) {
        const f = parseInt(m[1], 10);
        if (f > latestFrame) latestFrame = f;
      }
    }
    if (latestFrame < 0) continue;
    const perKind = Object.create(null);
    for (const [uid, ms] of pool.timestamps.entries()) {
      if (!uid.endsWith(`:f${latestFrame}`) || !Number.isFinite(ms) || ms < 0) continue;
      // Normalize uid label (strip numeric instance suffix)
      const label = `${kind}:${uid.replace(/:f\d+$/, "").replace(/\d+/g, "#")}`;
      perKind[label] = (perKind[label] || 0) + ms;
    }
    for (const [label, ms] of Object.entries(perKind)) {
      if (!passBuckets[label]) passBuckets[label] = [];
      passBuckets[label].push(ms);
    }
  }
}

export async function runThreeStockTrial(config = {}) {
  const {
    tierId = "tier1",
    warmup = 60,
    frames = 180,
    width = BENCH_VIEWPORT.width,
    height = BENCH_VIEWPORT.height,
    armLabel = "three-stock",
  } = config;

  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    throw new Error("No WebGPU adapter available");
  }
  const adapterInfo = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});

  const canvas = document.getElementById("bench-canvas") || document.createElement("canvas");
  canvas.id = "bench-canvas";
  canvas.width = width;
  canvas.height = height;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  if (!canvas.parentElement) document.body.appendChild(canvas);

  const renderer = new THREE.WebGPURenderer({
    canvas,
    antialias: false,
    powerPreference: "high-performance",
    trackTimestamp: true,
  });
  renderer.setPixelRatio(1);
  renderer.setSize(width, height, false);
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  await renderer.init();

  const heavy = buildHeavyScene(tierId);
  renderer.toneMappingExposure = heavy.exposure;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(
    heavy.skyHorizon[0],
    heavy.skyHorizon[1],
    heavy.skyHorizon[2],
  );
  scene.fog = new THREE.FogExp2(
    new THREE.Color(heavy.skyHorizon[0], heavy.skyHorizon[1], heavy.skyHorizon[2]),
    0.004,
  );

  const camera = new THREE.PerspectiveCamera(
    heavy.camera.fovY,
    width / height,
    heavy.camera.near,
    heavy.camera.far,
  );

  // Matching hemisphere sky fill + directional sun with 1024x1024 shadow frustum [-28, 28]
  const hemi = new THREE.HemisphereLight(
    new THREE.Color(heavy.skyZenith[0], heavy.skyZenith[1], heavy.skyZenith[2]),
    new THREE.Color(heavy.skyHorizon[0], heavy.skyHorizon[1], heavy.skyHorizon[2]),
    0.85,
  );
  scene.add(hemi);

  const sunLum = Math.max(heavy.sunColor[0], heavy.sunColor[1], heavy.sunColor[2], 1e-4);
  const sunLight = new THREE.DirectionalLight(
    new THREE.Color(heavy.sunColor[0] / sunLum, heavy.sunColor[1] / sunLum, heavy.sunColor[2] / sunLum),
    sunLum,
  );
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(BENCH_SHADOW_SIZE, BENCH_SHADOW_SIZE);
  sunLight.shadow.camera.left = -BENCH_SHADOW_EXTENT;
  sunLight.shadow.camera.right = BENCH_SHADOW_EXTENT;
  sunLight.shadow.camera.top = BENCH_SHADOW_EXTENT;
  sunLight.shadow.camera.bottom = -BENCH_SHADOW_EXTENT;
  sunLight.shadow.camera.near = 0.5;
  sunLight.shadow.camera.far = BENCH_SHADOW_EXTENT * 4.0;
  sunLight.shadow.bias = -0.0005;
  scene.add(sunLight);
  scene.add(sunLight.target);

  // Build shared BufferGeometries once
  const geometries = heavy.meshes.map(makeThreeGeometry);
  const materials = [];
  const tmpMat4 = new THREE.Matrix4();

  // Distinct meshes (best-practice: matrixAutoUpdate = false on static geometry)
  for (let i = 0; i < heavy.draws.length; i++) {
    const d = heavy.draws[i];
    const mat = makeThreeMaterial(d);
    materials.push(mat);
    const mesh = new THREE.Mesh(geometries[d.meshId], mat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    tmpMat4.fromArray(d.matrix);
    mesh.matrix.copy(tmpMat4);
    mesh.matrixAutoUpdate = false;
    mesh.matrixWorldNeedsUpdate = true;
    scene.add(mesh);
  }

  // Identical-geometry + identical-material prop groups use THREE.InstancedMesh (best practice!)
  for (let g = 0; g < heavy.instancedGroups.length; g++) {
    const grp = heavy.instancedGroups[g];
    const mat = makeThreeMaterial(grp);
    materials.push(mat);
    const im = new THREE.InstancedMesh(geometries[grp.meshId], mat, grp.count);
    im.castShadow = true;
    im.receiveShadow = true;
    for (let k = 0; k < grp.count; k++) {
      tmpMat4.fromArray(grp.matrices, k * 16);
      im.setMatrixAt(k, tmpMat4);
    }
    im.instanceMatrix.needsUpdate = true;
    im.matrixAutoUpdate = false;
    im.updateMatrix();
    scene.add(im);
  }

  // Dynamic point and spot lights (exact positions/colors/radii/falloff parity)
  const dynamicLights = [];
  for (let i = 0; i < heavy.lights.length; i++) {
    const l = heavy.lights[i];
    const col = new THREE.Color(l.color[0], l.color[1], l.color[2]);
    let obj;
    if (l.type === "spot") {
      const outerAngle = Math.acos(Math.max(-1, Math.min(1, l.outerCos)));
      const innerAngle = Math.acos(Math.max(-1, Math.min(1, l.innerCos)));
      const penumbra = outerAngle > 1e-4 ? Math.max(0, Math.min(1, 1 - innerAngle / outerAngle)) : 0.25;
      obj = new THREE.SpotLight(col, l.intensity, l.radius, outerAngle, penumbra, 2.0);
      obj.castShadow = false;
      scene.add(obj);
      scene.add(obj.target);
    } else {
      obj = new THREE.PointLight(col, l.intensity, l.radius, 2.0);
      obj.castShadow = false;
      scene.add(obj);
    }
    dynamicLights.push({ obj, spec: l });
  }

  const post = createPostPipeline(
    renderer,
    scene,
    camera,
    heavy.bloomStrength,
    heavy.bloomRadius,
    heavy.bloomThreshold,
  );

  const gpuPassSumSamples = [];
  const cpuSubmitSamples = [];
  const wallFrameSamples = [];
  const passBuckets = Object.create(null);

  let resolveInFlight = false;
  let visualCapture = null;
  let lastRenderCalls = 0;
  let lastRenderTris = 0;

  const totalFrames = warmup + frames;
  let prevFrameTs = null;
  const gpuDevice = renderer.backend?.device;

  for (let f = 0; f < totalFrames; f++) {
    const loopNow = performance.now();
    const pose = evaluateFramePose(heavy, f, totalFrames);

    camera.position.set(pose.eye[0], pose.eye[1], pose.eye[2]);
    camera.lookAt(pose.target[0], pose.target[1], pose.target[2]);
    camera.updateMatrixWorld(true);

    // Match Flint's camera-centered directional shadow frustum
    sunLight.position.set(
      pose.eye[0] + pose.sunDir[0] * BENCH_SHADOW_EXTENT,
      pose.eye[1] + pose.sunDir[1] * BENCH_SHADOW_EXTENT,
      pose.eye[2] + pose.sunDir[2] * BENCH_SHADOW_EXTENT,
    );
    sunLight.target.position.set(pose.eye[0], pose.eye[1], pose.eye[2]);
    sunLight.target.updateMatrixWorld();

    for (let i = 0; i < dynamicLights.length; i++) {
      const { obj, spec } = dynamicLights[i];
      const ph = spec.phase + pose.timeSec * 1.4;
      const x = spec.basePos[0] + Math.sin(ph) * spec.amp[0];
      const y = spec.basePos[1] + Math.cos(ph * 1.3) * spec.amp[1];
      const z = spec.basePos[2] + Math.cos(ph * 0.8) * spec.amp[2];
      obj.position.set(x, y, z);
      if (spec.type === "spot") {
        obj.target.position.set(x + spec.dir[0] * 4.0, y + spec.dir[1] * 4.0, z + spec.dir[2] * 4.0);
        obj.target.updateMatrixWorld();
      }
    }

    const t0 = performance.now();
    // Advance Three.js's per-frame counter when driving frames faster than rAF so PassNode
    // (shadow + main PBR pass) and BloomNode execute 100% of their real per-frame GPU work.
    if (renderer.info?.autoReset) renderer.info.reset();
    if (renderer._nodes?.nodeFrame) {
      renderer._nodes.nodeFrame.update();
      renderer.info.frame = renderer._nodes.nodeFrame.frameId;
    }
    post.render();
    const cpuMs = performance.now() - t0;

    if (f >= warmup) {
      cpuSubmitSamples.push(cpuMs);
      if (prevFrameTs !== null) {
        wallFrameSamples.push(loopNow - prevFrameTs);
      }
      lastRenderCalls = renderer.info?.render?.calls ?? 0;
      lastRenderTris = renderer.info?.render?.triangles ?? 0;
      if (lastRenderTris < heavy.summary.totalTriangles * 0.5) {
        throw new Error(
          `ZERO-CHEAT WORK AUDIT FAILED on Three.js frame ${f}: rendered only ${lastRenderTris} tris vs scene ${heavy.summary.totalTriangles} tris`,
        );
      }

      // Non-blocking hardware timestamp resolution (matches Flint's exact cadence)
      if (!resolveInFlight && renderer.backend?.trackTimestamp) {
        resolveInFlight = true;
        const pRender = renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER);
        const hasCompute = Boolean(renderer.backend?.timestampQueryPool?.compute);
        const pCompute = hasCompute
          ? renderer.resolveTimestampsAsync(THREE.TimestampQuery.COMPUTE)
          : Promise.resolve(0);
        Promise.all([pRender, pCompute])
          .then(([renderMs, computeMs]) => {
            const totalMs =
              (Number.isFinite(renderMs) && renderMs > 0 ? renderMs : 0) +
              (Number.isFinite(computeMs) && computeMs > 0 ? computeMs : 0);
            if (totalMs > 0) {
              gpuPassSumSamples.push(totalMs);
              summarizeThreePassTimestamps(renderer, passBuckets);
            }
          })
          .catch(() => {})
          .finally(() => {
            resolveInFlight = false;
          });
      }
    } else if (f === warmup - 1 && renderer.backend?.trackTimestamp) {
      // Flush warmup queries so measured window starts clean
      await renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER).catch(() => {});
      if (renderer.backend?.timestampQueryPool?.compute) {
        await renderer.resolveTimestampsAsync(THREE.TimestampQuery.COMPUTE).catch(() => {});
      }
    }

    // Identical 2-frame steady-clock GPU pacing as flint_harness.mjs (keeps GB10 at P0 boost clock)
    if ((f & 1) === 1 || f === warmup - 1) {
      if (gpuDevice?.queue?.onSubmittedWorkDone) {
        await gpuDevice.queue.onSubmittedWorkDone();
      }
      await nextMacrotask();
    }
    prevFrameTs = loopNow;
  }

  // Wait for final submitted GPU work + timestamp readback to settle
  if (gpuDevice?.queue?.onSubmittedWorkDone) {
    await gpuDevice.queue.onSubmittedWorkDone();
  }
  await new Promise((r) => setTimeout(r, 30));

  // Render one final frame inside rAF so the WebGPU swapchain image is cleanly captured to PNG
  await nextAnimationFrame();
  if (renderer.info?.autoReset) renderer.info.reset();
  if (renderer._nodes?.nodeFrame) {
    renderer._nodes.nodeFrame.update();
    renderer.info.frame = renderer._nodes.nodeFrame.frameId;
  }
  post.render();
  visualCapture = captureCanvasVisuals(canvas);

  const passMedians = {};
  for (const [name, vals] of Object.entries(passBuckets)) {
    passMedians[name] = computeStats(vals).median;
  }

  const result = {
    arm: armLabel,
    engine: `three-r${THREE.REVISION}-webgpu`,
    tierId,
    sceneSummary: heavy.summary,
    viewport: { width, height },
    adapter: {
      vendor: adapterInfo.vendor || "",
      architecture: adapterInfo.architecture || "",
      device: adapterInfo.device || "",
      description: adapterInfo.description || "",
      isFallbackAdapter: Boolean(adapter.isFallbackAdapter),
      features: [...adapter.features],
    },
    limits: {
      requestedLights: heavy.lights.length,
      activeLights: heavy.lights.length,
      lightsCapped: false,
      drawsCapped: false,
    },
    renderCounts: {
      drawCalls: lastRenderCalls,
      triangles: lastRenderTris,
      trackTimestamp: Boolean(renderer.backend?.trackTimestamp),
    },
    timings: {
      gpuPassSumMs: computeStats(gpuPassSumSamples),
      gpuSpanMs: computeStats(gpuPassSumSamples),
      cpuSubmitMs: computeStats(cpuSubmitSamples),
      wallFrameMs: computeStats(wallFrameSamples),
      passMediansMs: passMedians,
      gpuSampleCount: gpuPassSumSamples.length,
    },
    visual: visualCapture,
  };

  for (const g of geometries) g.dispose();
  for (const m of materials) m.dispose();
  renderer.dispose();
  return result;
}

// Track C helper: Load a real glTF/GLB scene (Sponza / Bistro / Forest) in Stock Three.js r187
// at matched resolution, camera, sun direction, and exposure from CAMERAS.md.
export async function runThreeGltfTrial(config = {}) {
  const {
    sceneName = "sponza",
    gltfUrl,
    eye = [9.5, 1.7, -0.4],
    target = [-9.0, 3.6, 0.2],
    sunDir = [0.18, 0.95, 0.25],
    fovY = 60,
    exposure = 3.0,
    bloomStrength = 0.18,
    warmup = 30,
    frames = 90,
    width = BENCH_VIEWPORT.width,
    height = BENCH_VIEWPORT.height,
  } = config;

  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter available");
  const adapterInfo = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});

  const canvas = document.getElementById("bench-canvas") || document.createElement("canvas");
  canvas.id = "bench-canvas";
  canvas.width = width;
  canvas.height = height;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  if (!canvas.parentElement) document.body.appendChild(canvas);

  const renderer = new THREE.WebGPURenderer({
    canvas,
    antialias: false,
    powerPreference: "high-performance",
    trackTimestamp: true,
  });
  renderer.setPixelRatio(1);
  renderer.setSize(width, height, false);
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = exposure * 0.45; // align physical candela exposure to Flint's linear sun scale
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  await renderer.init();

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0.24, 0.34, 0.50);

  const camera = new THREE.PerspectiveCamera(fovY, width / height, 0.1, 400);
  camera.position.set(eye[0], eye[1], eye[2]);
  camera.lookAt(target[0], target[1], target[2]);
  camera.updateMatrixWorld(true);

  const hemi = new THREE.HemisphereLight(0xbcd8ff, 0x554c44, 0.9);
  scene.add(hemi);

  const loader = new GLTFLoader();
  const loadStart = performance.now();
  const gltf = await loader.loadAsync(gltfUrl);
  const loadMs = performance.now() - loadStart;

  let meshCount = 0;
  let triCount = 0;
  gltf.scene.traverse((obj) => {
    if (obj.isMesh) {
      meshCount++;
      obj.castShadow = true;
      obj.receiveShadow = true;
      obj.matrixAutoUpdate = false;
      obj.updateMatrix();
      const geo = obj.geometry;
      if (geo) {
        triCount += geo.index ? Math.floor(geo.index.count / 3) : Math.floor((geo.attributes.position?.count || 0) / 3);
      }
    }
  });
  scene.add(gltf.scene);

  const box = new THREE.Box3().setFromObject(gltf.scene);
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const extent = Math.max(16, size.length() * 0.55);

  const sun = new THREE.DirectionalLight(0xfff6e8, 3.2);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.left = -extent;
  sun.shadow.camera.right = extent;
  sun.shadow.camera.top = extent;
  sun.shadow.camera.bottom = -extent;
  sun.shadow.camera.near = 0.5;
  sun.shadow.camera.far = extent * 4;
  sun.shadow.bias = -0.0006;
  const sn = new THREE.Vector3(sunDir[0], sunDir[1], sunDir[2]).normalize();
  sun.position.copy(center).addScaledVector(sn, extent);
  sun.target.position.copy(center);
  scene.add(sun);
  scene.add(sun.target);

  const post = createPostPipeline(renderer, scene, camera, bloomStrength, 0.35, 1.0);

  const gpuSamples = [];
  const cpuSamples = [];
  const wallSamples = [];
  const passBuckets = Object.create(null);
  let resolveInFlight = false;
  let visualCapture = null;
  let prevRaf = null;
  let lastRenderCalls = 0;
  let lastRenderTris = 0;

  const totalFrames = warmup + frames;
  const gpuDevice = renderer.backend?.device;
  for (let f = 0; f < totalFrames; f++) {
    const loopNow = performance.now();
    const t0 = performance.now();
    if (renderer.info?.autoReset) renderer.info.reset();
    if (renderer._nodes?.nodeFrame) {
      renderer._nodes.nodeFrame.update();
      renderer.info.frame = renderer._nodes.nodeFrame.frameId;
    }
    post.render();
    const cpuMs = performance.now() - t0;

    if (f >= warmup) {
      cpuSamples.push(cpuMs);
      if (prevRaf !== null) wallSamples.push(loopNow - prevRaf);
      lastRenderCalls = renderer.info?.render?.calls ?? 0;
      lastRenderTris = renderer.info?.render?.triangles ?? 0;
      if (lastRenderTris <= 0) {
        throw new Error(
          `ZERO-CHEAT WORK AUDIT FAILED on Three.js glTF (${sceneName}) frame ${f}: rendered ${lastRenderTris} triangles`,
        );
      }
      if (!resolveInFlight && renderer.backend?.trackTimestamp) {
        resolveInFlight = true;
        Promise.all([
          renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER),
          renderer.backend?.timestampQueryPool?.compute
            ? renderer.resolveTimestampsAsync(THREE.TimestampQuery.COMPUTE)
            : Promise.resolve(0),
        ])
          .then(([rMs, cMs]) => {
            const totalMs = (Number.isFinite(rMs) ? rMs : 0) + (Number.isFinite(cMs) ? cMs : 0);
            if (totalMs > 0) {
              gpuSamples.push(totalMs);
              summarizeThreePassTimestamps(renderer, passBuckets);
            }
          })
          .catch(() => {})
          .finally(() => {
            resolveInFlight = false;
          });
      }
    } else if (f === warmup - 1 && renderer.backend?.trackTimestamp) {
      await renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER).catch(() => {});
    }
    if ((f & 1) === 1 || f === warmup - 1) {
      if (gpuDevice?.queue?.onSubmittedWorkDone) {
        await gpuDevice.queue.onSubmittedWorkDone();
      }
      await nextMacrotask();
    }
    prevRaf = loopNow;
  }

  if (gpuDevice?.queue?.onSubmittedWorkDone) {
    await gpuDevice.queue.onSubmittedWorkDone();
  }
  await new Promise((r) => setTimeout(r, 30));

  await nextAnimationFrame();
  if (renderer.info?.autoReset) renderer.info.reset();
  if (renderer._nodes?.nodeFrame) {
    renderer._nodes.nodeFrame.update();
    renderer.info.frame = renderer._nodes.nodeFrame.frameId;
  }
  post.render();
  visualCapture = captureCanvasVisuals(canvas);

  const passMedians = {};
  for (const [k, v] of Object.entries(passBuckets)) passMedians[k] = computeStats(v).median;

  const res = {
    arm: "three-stock-webgpu",
    engine: `three-r${THREE.REVISION}-webgpu`,
    sceneName,
    gltfUrl,
    viewport: { width, height },
    loadMs,
    meshCount,
    triangleCount: triCount,
    renderCounts: {
      drawCalls: lastRenderCalls,
      triangles: lastRenderTris,
      trackTimestamp: Boolean(renderer.backend?.trackTimestamp),
    },
    adapter: {
      vendor: adapterInfo.vendor || "",
      architecture: adapterInfo.architecture || "",
      description: adapterInfo.description || "",
      isFallbackAdapter: Boolean(adapter.isFallbackAdapter),
    },
    timings: {
      gpuPassSumMs: computeStats(gpuSamples),
      cpuSubmitMs: computeStats(cpuSamples),
      wallFrameMs: computeStats(wallSamples),
      passMediansMs: passMedians,
      gpuSampleCount: gpuSamples.length,
    },
    visual: visualCapture,
  };

  renderer.dispose();
  return res;
}
