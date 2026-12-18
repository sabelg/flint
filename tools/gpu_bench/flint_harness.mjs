// Browser-side WebGPU benchmark harness for Flint's `tools/sketch_webgpu.js`.
// Measures real hardware WebGPU `timestamp-query` GPU timings, per-pass breakdown,
// CPU submission time, wall frame pacing, and captures a verified frame PNG.

import {
  BENCH_VIEWPORT,
  buildHeavyScene,
  buildWebGPUViewProj,
  computeStats,
  evaluateFramePose,
  packFlintLights,
  packSkyRgbU32,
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

async function detectFlintCapabilities(renderer, flintScriptUrl) {
  const live = renderer?.getInternalState?.() || {};
  let maxLights = Number(live.maxLights) || Number(renderer?.capabilities?.maxLights) || 0;
  let maxDraws = Number(live.maxDraws) || Number(renderer?.capabilities?.maxDraws) || 0;
  if (!maxLights || !maxDraws) {
    try {
      const resp = await fetch(flintScriptUrl);
      const src = await resp.text();
      if (!maxLights) {
        const m = src.match(/(?:const|let)\s+maxLights\s*=\s*(\d+)/);
        if (m) maxLights = parseInt(m[1], 10);
      }
      if (!maxDraws) {
        const m = src.match(/(?:const|let)\s+maxDraws\s*=\s*(\d+)/);
        if (m) maxDraws = parseInt(m[1], 10);
      }
    } catch {
      // ignore
    }
  }
  return {
    maxLights: maxLights || 64,
    maxDraws: maxDraws || 1024,
  };
}

export async function runFlintTrial(config = {}) {
  const {
    tierId = "tier1",
    warmup = 60,
    frames = 180,
    width = BENCH_VIEWPORT.width,
    height = BENCH_VIEWPORT.height,
    allowShadowCache = false,
    flintScriptUrl = "/flint/sketch_webgpu.js",
    armLabel = "flint",
  } = config;

  if (typeof globalThis.createFlintWebGPURenderer !== "function") {
    throw new Error("createFlintWebGPURenderer is not loaded on globalThis");
  }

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

  const renderer = await globalThis.createFlintWebGPURenderer(canvas, {
    preferredBackend: "webgpu",
    profile: true,
    shadowCache: Boolean(allowShadowCache),
  });
  if (!renderer) {
    throw new Error("createFlintWebGPURenderer returned null");
  }

  const limits = await detectFlintCapabilities(renderer, flintScriptUrl);
  const scene = buildHeavyScene(tierId);

  // Build Flint geometry array & upload once
  const geometry = scene.meshes.map((m) => ({
    source: {
      positions: m.positions,
      normals: m.normals,
      uvs: m.uvs,
      indices: m.indices,
    },
    topologyRevision: 1,
    uploadRevision: 1,
  }));
  for (let i = 0; i < geometry.length; i++) {
    renderer.uploadMesh(i, geometry[i]);
  }

  // Build Flint draw list (static model matrices + PBR params; instanced groups use isInstancedBatch)
  // Solid closed meshes use `doubleSided: false` matching Stock Three.js `MeshStandardMaterial` default (`THREE.FrontSide`).
  const flintDraws = [];
  for (let i = 0; i < scene.draws.length; i++) {
    const d = scene.draws[i];
    flintDraws.push({
      id: d.meshId,
      handle: i + 1,
      matrix: d.matrix,
      color: d.color,
      surface: [d.roughness, d.metallic, 1.0, 0.0],
      coat: [d.coat, 0.12],
      emission: d.emission,
      maps: [0, 0, 0, 0],
      doubleSided: false,
    });
  }
  for (let g = 0; g < scene.instancedGroups.length; g++) {
    const grp = scene.instancedGroups[g];
    flintDraws.push({
      id: grp.meshId,
      handle: scene.draws.length + g + 1,
      isInstancedBatch: true,
      instanceCount: grp.count,
      instanceMatrices: grp.matrices,
      color: grp.color,
      surface: [grp.roughness, grp.metallic, 1.0, 0.0],
      coat: [grp.coat, 0.12],
      emission: grp.emission,
      maps: [0, 0, 0, 0],
      doubleSided: false,
    });
  }

  // Calibrate Flint AgX Punchy (18 EV, gamma=2.816) mid-grey to match Three.js Khronos AgX Base
  // (16.5 EV, gamma=2.2). Pure post-pass tone scalar only — zero geometry/shading work reduction.
  const FLINT_AGX_EXPOSURE_PARITY = 2.80;
  renderer.setStylizedPost({
    exposure: scene.exposure * FLINT_AGX_EXPOSURE_PARITY,
    bloomStrength: scene.bloomStrength,
    lutStrength: 0.0,
    inkStrength: 0.0,
    kuwaharaStrength: 0.0,
    hatchStrength: 0.0,
  });

  const skyPacked = [packSkyRgbU32(scene.skyZenith), packSkyRgbU32(scene.skyHorizon)];
  const viewProj = new Float32Array(16);
  const lightScratch = new Float32Array(scene.lights.length * 16);
  const aspect = width / height;

  const gpuPassSumSamples = [];
  const gpuSpanSamples = [];
  const cpuSubmitSamples = [];
  const wallFrameSamples = [];
  const passBuckets = Object.create(null);

  let lastProfiledFrame = -1;
  let lastRenderInfo = null;
  let visualCapture = null;
  let shadowRendersBeforeMeasure = 0;

  function harvestTimestampSample(st) {
    if (
      Number.isFinite(st.profiledFrame) &&
      st.profiledFrame > lastProfiledFrame &&
      st.profiledFrame > warmup &&
      Number.isFinite(st.gpuFrameMs) &&
      st.gpuFrameMs >= 0
    ) {
      lastProfiledFrame = st.profiledFrame;
      gpuSpanSamples.push(st.gpuFrameMs);
      let passSum = 0;
      const passes = st.gpuPassMs || {};
      for (const [name, ms] of Object.entries(passes)) {
        if (!Number.isFinite(ms) || ms < 0) continue;
        passSum += ms;
        if (!passBuckets[name]) passBuckets[name] = [];
        passBuckets[name].push(ms);
      }
      if (passSum > 0) {
        gpuPassSumSamples.push(passSum);
      }
    }
  }

  const totalFrames = warmup + frames;
  let prevFrameTs = null;

  for (let f = 0; f < totalFrames; f++) {
    const loopNow = performance.now();
    const pose = evaluateFramePose(scene, f, totalFrames);
    const cam = buildWebGPUViewProj(
      viewProj,
      pose.eye,
      pose.target,
      scene.camera.fovY,
      aspect,
      scene.camera.near,
      scene.camera.far,
    );
    packFlintLights(scene, pose.timeSec, lightScratch);

    const frameObj = {
      sun: pose.sunDir,
      sunlight: scene.sunColor,
      sky: skyPacked,
      environment: [0.85, 1.0],
      fogDensity: 0.004,
      lights: lightScratch,
    };

    const t0 = performance.now();
    lastRenderInfo = renderer.renderFrame({
      width,
      height,
      viewProj: cam.viewProj,
      eye: pose.eye,
      forward: cam.forward,
      right: cam.right,
      up: cam.up,
      tanHalfFov: cam.tanHalf,
      aspect,
      halfHeight: 0,
      time: pose.timeSec,
      frame: frameObj,
      draws: flintDraws,
      geometry,
      lightRows: lightScratch,
    });
    const cpuMs = performance.now() - t0;

    // Keep GB10 GPU at steady boost clock P0 (no 33ms idle rAF gaps) while bounding queue depth
    // and letting async timestamp mapAsync callbacks drain cleanly every 2 frames.
    if ((f & 1) === 1 || f === warmup - 1) {
      await renderer.device.queue.onSubmittedWorkDone();
      await nextMacrotask();
    }

    const st = renderer.getStats();
    if (f === warmup - 1) {
      shadowRendersBeforeMeasure = st.shadowRenders || 0;
      if (Number.isFinite(st.profiledFrame)) {
        lastProfiledFrame = st.profiledFrame;
      }
    } else if (f >= warmup) {
      cpuSubmitSamples.push(Number.isFinite(st.cpuSubmitMs) ? st.cpuSubmitMs : cpuMs);
      if (prevFrameTs !== null) {
        wallFrameSamples.push(loopNow - prevFrameTs);
      }
      harvestTimestampSample(st);
    }
    prevFrameTs = loopNow;
  }

  // Wait for final submitted GPU work + pending timestamp mapAsync to settle
  await renderer.device.queue.onSubmittedWorkDone();
  await new Promise((r) => setTimeout(r, 30));
  const finalStats = renderer.getStats();
  harvestTimestampSample(finalStats);

  // Render one final frame inside rAF so the WebGPU swapchain image is cleanly captured to PNG
  await nextAnimationFrame();
  const finalPose = evaluateFramePose(scene, totalFrames - 1, totalFrames);
  const finalCam = buildWebGPUViewProj(
    viewProj,
    finalPose.eye,
    finalPose.target,
    scene.camera.fovY,
    aspect,
    scene.camera.near,
    scene.camera.far,
  );
  packFlintLights(scene, finalPose.timeSec, lightScratch);
  renderer.renderFrame({
    width,
    height,
    viewProj: finalCam.viewProj,
    eye: finalPose.eye,
    forward: finalCam.forward,
    right: finalCam.right,
    up: finalCam.up,
    tanHalfFov: finalCam.tanHalf,
    aspect,
    halfHeight: 0,
    time: finalPose.timeSec,
    frame: {
      sun: finalPose.sunDir,
      sunlight: scene.sunColor,
      sky: skyPacked,
      environment: [0.85, 1.0],
      fogDensity: 0.004,
      lights: lightScratch,
    },
    draws: flintDraws,
    geometry,
    lightRows: lightScratch,
  });
  visualCapture = captureCanvasVisuals(canvas);

  const passMedians = {};
  for (const [name, vals] of Object.entries(passBuckets)) {
    const s = computeStats(vals);
    passMedians[name] = s.median;
  }

  // Inspect live post-render internal state so dynamic 2x growable maxDraws (e.g. tier4 4,000 draws)
  // is reflected accurately rather than falsely flagging drawsCapped from initial capacity.
  const liveState = renderer.getInternalState?.() || {};
  const liveMaxDraws = Math.max(limits.maxDraws, Number(liveState.maxDraws) || 0);
  const liveMaxLights = Math.max(limits.maxLights, Number(liveState.maxLights) || 0);

  const result = {
    arm: armLabel,
    engine: "flint-webgpu",
    tierId,
    sceneSummary: scene.summary,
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
      maxLights: liveMaxLights,
      maxDraws: liveMaxDraws,
      requestedLights: scene.lights.length,
      activeLights: Math.min(scene.lights.length, liveMaxLights),
      lightsCapped: scene.lights.length > liveMaxLights,
      drawsCapped: flintDraws.length > liveMaxDraws,
    },
    renderCounts: {
      drawCalls: lastRenderInfo?.drawCalls ?? finalStats.drawCalls ?? 0,
      triangles: lastRenderInfo?.triangles ?? finalStats.triangles ?? 0,
      instancedBatches: lastRenderInfo?.instancedBatches ?? finalStats.instancedBatches ?? 0,
      instancedDraws: lastRenderInfo?.instancedDraws ?? finalStats.instancedDraws ?? 0,
      shadowRendersMeasured: (finalStats.shadowRenders || 0) - shadowRendersBeforeMeasure,
      shadowHits: finalStats.shadowHits || 0,
      hierarchicalZ: Boolean(finalStats.hierarchicalZ),
      indirectMeshlets: finalStats.indirectMeshlets || 0,
      deviceLost: Boolean(finalStats.deviceLost),
    },
    timings: {
      gpuPassSumMs: computeStats(gpuPassSumSamples),
      gpuSpanMs: computeStats(gpuSpanSamples),
      cpuSubmitMs: computeStats(cpuSubmitSamples),
      wallFrameMs: computeStats(wallFrameSamples),
      passMediansMs: passMedians,
      gpuSampleCount: gpuPassSumSamples.length,
    },
    visual: visualCapture,
  };

  renderer.dispose();
  return result;
}
