// Flint Engine v5 — Joe Higan 3D Bust WebGPU Studio Controller
import { BG_WGSL, OUTLINE_WGSL, SURFACE_WGSL } from "./shaders.js";
import { exportVisibleObj, loadFlintGlb, triggerDownload } from "./glb_loader.js";

// --- Compact Mat4 Math (column-major Float32Array) ---
function mat4Identity() {
  const m = new Float32Array(16);
  m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
  return m;
}

function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function mat4Perspective(fovyRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovyRad * 0.5);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = far / (near - far);
  m[11] = -1.0;
  m[14] = (far * near) / (near - far);
  return m;
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  let xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  const m = new Float32Array(16);
  m[0] = xx; m[1] = yx; m[2] = zx; m[3] = 0;
  m[4] = xy; m[5] = yy; m[6] = zy; m[7] = 0;
  m[8] = xz; m[9] = yz; m[10] = zz; m[11] = 0;
  m[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  m[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  m[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  m[15] = 1;
  return m;
}

function mat4RotY(rad) {
  const c = Math.cos(rad), s = Math.sin(rad);
  const m = mat4Identity();
  m[0] = c; m[2] = -s;
  m[8] = s; m[10] = c;
  return m;
}

const CAMERA_PRESETS = {
  front: { yaw: 0.0, pitch: 0.03, dist: 0.80, targetY: 0.245 },
  hero: { yaw: 0.56, pitch: 0.09, dist: 0.78, targetY: 0.245 },
  profile: { yaw: 1.48, pitch: 0.04, dist: 0.80, targetY: 0.248 },
  left34: { yaw: -0.58, pitch: 0.08, dist: 0.78, targetY: 0.245 },
  closeup: { yaw: 0.12, pitch: 0.03, dist: 0.48, targetY: 0.270 },
  back: { yaw: Math.PI, pitch: 0.10, dist: 0.82, targetY: 0.248 },
};

const PART_LABELS = {
  head_face: "Head & Sculpted Face",
  eyes_and_lids: "Eyes, Lashes & Mouth Line",
  brows: "Furrowed Eyebrows",
  ears: "Stylized Anime Ears",
  hair_spikes: "Spiky Hair & 84 Blades",
  neck_traps: "Neck & SCM Tendons",
  hoodie_collar: "Rolled Hoodie Collar",
};

const state = {
  mode: 0, // 0=Graphite Sketch, 1=Anime Cel, 2=Split, 3=Studio PBR, 4=Part MatID
  pbrFinish: 0, // 0=Anime Color, 1=ZBrush Clay, 2=Graphite Bronze
  hatchDensity: 1.15,
  outlineWidth: 1.05,
  paperGrain: 1.0,
  splitX: 0.52,
  lightAzimuth: 34,
  lightElevation: 36,
  hairWind: 0.35,
  turntable: false,
  idleMotion: true,
  showOutlines: true,
  camYaw: CAMERA_PRESETS.front.yaw,
  camPitch: CAMERA_PRESETS.front.pitch,
  camDist: CAMERA_PRESETS.front.dist,
  targetYaw: CAMERA_PRESETS.front.yaw,
  targetPitch: CAMERA_PRESETS.front.pitch,
  targetDist: CAMERA_PRESETS.front.dist,
  targetY: CAMERA_PRESETS.front.targetY,
  goalTargetY: CAMERA_PRESETS.front.targetY,
  capturePng: false,
};

const UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment = 256 bytes

async function main() {
  const canvas = document.getElementById("viewport");
  const statusEl = document.getElementById("status-badge");
  const statsEl = document.getElementById("mesh-stats");
  const fpsEl = document.getElementById("fps-readout");
  const partListEl = document.getElementById("parts-list");
  const errBox = document.getElementById("error-banner");

  const showError = (msg) => {
    errBox.textContent = msg;
    errBox.style.display = "block";
    statusEl.textContent = "WebGPU Error";
  };

  if (!navigator.gpu) {
    showError("WebGPU is not supported in this browser. Launch in Chrome/Edge/Chromium with WebGPU enabled.");
    return;
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    showError("No WebGPU GPU adapter found.");
    return;
  }
  const device = await adapter.requestDevice();
  const ctx = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: "opaque" });

  statusEl.textContent = "Loading Pure-Mojo GLB...";
  let model;
  try {
    model = await loadFlintGlb("./assets/joe_higan_bust.glb");
  } catch (e) {
    showError(`Could not load ./assets/joe_higan_bust.glb: ${e.message}`);
    return;
  }

  statsEl.textContent = `${model.totalVerts.toLocaleString()} verts · ${model.totalTris.toLocaleString()} tris · ${model.parts.length} parts · 84 hair blades`;
  statusEl.textContent = "WebGPU Live · Pure-Mojo GLB";

  // Build GPU buffers for each of the 7 named parts
  const gpuParts = model.parts.map((p) => {
    const vb = device.createBuffer({
      size: p.interleaved.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vb, 0, p.interleaved);

    const ib = device.createBuffer({
      size: p.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(ib, 0, p.indices);
    return { ...p, vb, ib };
  });

  // Populate interactive Part Visibility checkboxes
  partListEl.innerHTML = "";
  for (let i = 0; i < gpuParts.length; i++) {
    const p = gpuParts[i];
    const row = document.createElement("label");
    row.className = "part-row";
    row.innerHTML = `
      <span class="part-left">
        <input type="checkbox" checked data-part-idx="${i}" />
        <span>${PART_LABELS[p.name] || p.name}</span>
      </span>
      <span class="part-tris">${p.triCount.toLocaleString()} tris</span>
    `;
    const cb = row.querySelector("input");
    cb.addEventListener("change", () => {
      p.visible = cb.checked;
      model.parts[i].visible = cb.checked;
    });
    partListEl.appendChild(row);
  }

  // Uniform buffer with 1 slot for BG + 1 slot per part (dynamic offset = 256 B)
  const slotCount = gpuParts.length + 1;
  const uniformBuf = device.createBuffer({
    size: slotCount * UNIFORM_STRIDE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 208 },
      },
    ],
  });

  const bindGroup = device.createBindGroup({
    layout: bindGroupLayout,
    entries: [{ binding: 0, resource: { buffer: uniformBuf, size: 208 } }],
  });

  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });

  const vertexLayout = {
    arrayStride: 48,
    attributes: [
      { shaderLocation: 0, offset: 0, format: "float32x3" },
      { shaderLocation: 1, offset: 12, format: "float32x3" },
      { shaderLocation: 2, offset: 24, format: "float32x2" },
      { shaderLocation: 3, offset: 32, format: "float32x4" },
    ],
  };

  const bgMod = device.createShaderModule({ code: BG_WGSL });
  const outMod = device.createShaderModule({ code: OUTLINE_WGSL });
  const surfMod = device.createShaderModule({ code: SURFACE_WGSL });

  const bgPipeline = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: { module: bgMod, entryPoint: "vs_bg" },
    fragment: { module: bgMod, entryPoint: "fs_bg", targets: [{ format }] },
    primitive: { topology: "triangle-list", cullMode: "none" },
    depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
  });

  const outlinePipeline = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: { module: outMod, entryPoint: "vs_outline", buffers: [vertexLayout] },
    fragment: { module: outMod, entryPoint: "fs_outline", targets: [{ format }] },
    primitive: { topology: "triangle-list", cullMode: "front" },
    depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
  });

  const surfacePipeline = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: { module: surfMod, entryPoint: "vs_main", buffers: [vertexLayout] },
    fragment: { module: surfMod, entryPoint: "fs_main", targets: [{ format }] },
    primitive: { topology: "triangle-list", cullMode: "none" },
    depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
  });

  let depthTex = null;
  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h || !depthTex) {
      canvas.width = w;
      canvas.height = h;
      if (depthTex) depthTex.destroy();
      depthTex = device.createTexture({
        size: [w, h],
        format: "depth24plus",
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
  };
  window.addEventListener("resize", resize);
  resize();

  // --- Mouse & Wheel Orbit Controls ---
  let dragging = false;
  let lastX = 0, lastY = 0;
  canvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    state.targetYaw += dx * 0.0085;
    state.targetPitch = Math.max(-0.75, Math.min(0.85, state.targetPitch + dy * 0.0075));
  });
  canvas.addEventListener("pointerup", (e) => {
    dragging = false;
    canvas.releasePointerCapture(e.pointerId);
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    state.targetDist = Math.max(0.34, Math.min(1.8, state.targetDist * (1 + e.deltaY * 0.001)));
  }, { passive: false });

  // --- Bind UI Controls ---
  const syncModeUI = () => {
    document.querySelectorAll("[data-mode]").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.mode) === state.mode);
    });
    document.getElementById("split-row").style.display = state.mode === 2 ? "block" : "none";
    document.getElementById("finish-row").style.display = (state.mode === 2 || state.mode === 3) ? "block" : "none";
  };

  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = Number(btn.dataset.mode);
      syncModeUI();
    });
  });

  document.querySelectorAll("[data-finish]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.pbrFinish = Number(btn.dataset.finish);
      document.querySelectorAll("[data-finish]").forEach((b) =>
        b.classList.toggle("active", Number(b.dataset.finish) === state.pbrFinish)
      );
    });
  });

  document.querySelectorAll("[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = CAMERA_PRESETS[btn.dataset.cam];
      if (!p) return;
      state.turntable = false;
      document.getElementById("chk-turntable").checked = false;
      state.targetYaw = p.yaw;
      state.targetPitch = p.pitch;
      state.targetDist = p.dist;
      state.goalTargetY = p.targetY;
      document.querySelectorAll("[data-cam]").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  const bindRange = (id, key, fmt) => {
    const el = document.getElementById(id);
    const valEl = document.getElementById(`${id}-val`);
    const update = () => {
      state[key] = parseFloat(el.value);
      if (valEl) valEl.textContent = fmt(state[key]);
    };
    el.addEventListener("input", update);
    update();
  };

  bindRange("rng-split", "splitX", (v) => `${Math.round(v * 100)}%`);
  bindRange("rng-hatch", "hatchDensity", (v) => `${v.toFixed(2)}×`);
  bindRange("rng-outline", "outlineWidth", (v) => `${v.toFixed(2)}px`);
  bindRange("rng-grain", "paperGrain", (v) => `${Math.round(v * 100)}%`);
  bindRange("rng-azim", "lightAzimuth", (v) => `${Math.round(v)}°`);
  bindRange("rng-elev", "lightElevation", (v) => `${Math.round(v)}°`);
  bindRange("rng-wind", "hairWind", (v) => `${Math.round(v * 100)}%`);

  document.getElementById("chk-outlines").addEventListener("change", (e) => (state.showOutlines = e.target.checked));
  document.getElementById("chk-turntable").addEventListener("change", (e) => (state.turntable = e.target.checked));
  document.getElementById("chk-idle").addEventListener("change", (e) => (state.idleMotion = e.target.checked));

  document.getElementById("btn-export-glb").addEventListener("click", () => {
    triggerDownload(new Blob([model.rawGlb], { type: "model/gltf-binary" }), "joe_higan_bust.glb");
  });
  document.getElementById("btn-export-obj").addEventListener("click", () => {
    const objStr = exportVisibleObj(model);
    triggerDownload(new Blob([objStr], { type: "text/plain" }), "joe_higan_bust.obj");
  });
  document.getElementById("btn-snapshot").addEventListener("click", () => {
    state.capturePng = true;
  });

  syncModeUI();

  // Expose debug handle for automated verification
  window.__FLINT_JOE_HIGAN__ = {
    state,
    model,
    setMode(m) {
      state.mode = m;
      syncModeUI();
    },
    setCamera(name) {
      const p = CAMERA_PRESETS[name];
      if (!p) return;
      state.turntable = false;
      state.camYaw = state.targetYaw = p.yaw;
      state.camPitch = state.targetPitch = p.pitch;
      state.camDist = state.targetDist = p.dist;
      state.targetY = state.goalTargetY = p.targetY;
    },
  };

  // --- Main Render Loop ---
  const staging = new Float32Array((slotCount * UNIFORM_STRIDE) / 4);
  let t0 = performance.now();
  let lastFrame = t0;
  let fpsAccum = 0, fpsFrames = 0;

  function frame(now) {
    const dt = Math.min(0.05, (now - lastFrame) * 0.001);
    lastFrame = now;
    const time = (now - t0) * 0.001;

    fpsAccum += dt;
    fpsFrames++;
    if (fpsAccum >= 0.4) {
      fpsEl.textContent = `${Math.round(fpsFrames / fpsAccum)} FPS`;
      fpsAccum = 0;
      fpsFrames = 0;
    }

    resize();

    if (state.turntable && !dragging) {
      state.targetYaw += dt * 0.52;
    }
    const lerpK = 1.0 - Math.exp(-dt * 11.0);
    state.camYaw += (state.targetYaw - state.camYaw) * lerpK;
    state.camPitch += (state.targetPitch - state.camPitch) * lerpK;
    state.camDist += (state.targetDist - state.camDist) * lerpK;
    state.targetY += (state.goalTargetY - state.targetY) * lerpK;

    const cp = Math.cos(state.camPitch);
    const camPos = [
      Math.sin(state.camYaw) * cp * state.camDist,
      state.targetY + Math.sin(state.camPitch) * state.camDist,
      Math.cos(state.camYaw) * cp * state.camDist,
    ];
    const view = mat4LookAt(camPos, [0, state.targetY, 0], [0, 1, 0]);
    const proj = mat4Perspective((34 * Math.PI) / 180, canvas.width / canvas.height, 0.05, 20.0);
    const viewProj = mat4Multiply(proj, view);

    const idleYaw = state.idleMotion ? Math.sin(time * 0.85) * 0.045 : 0.0;
    const modelMat = mat4RotY(idleYaw);

    const az = (state.lightAzimuth * Math.PI) / 180;
    const el = (state.lightElevation * Math.PI) / 180;
    const lightDir = [
      Math.sin(az) * Math.cos(el),
      Math.sin(el),
      Math.cos(az) * Math.cos(el),
    ];

    const writeSlot = (slotIdx, partId, roughness) => {
      const f = (slotIdx * UNIFORM_STRIDE) / 4;
      staging.set(viewProj, f + 0);
      staging.set(modelMat, f + 16);
      staging[f + 32] = camPos[0]; staging[f + 33] = camPos[1]; staging[f + 34] = camPos[2]; staging[f + 35] = 1.0;
      staging[f + 36] = lightDir[0]; staging[f + 37] = lightDir[1]; staging[f + 38] = lightDir[2]; staging[f + 39] = 0.0;
      staging[f + 40] = state.mode;
      staging[f + 41] = state.hatchDensity;
      staging[f + 42] = state.outlineWidth;
      staging[f + 43] = state.paperGrain;
      staging[f + 44] = state.splitX;
      staging[f + 45] = time;
      staging[f + 46] = state.pbrFinish;
      staging[f + 47] = state.hairWind;
      staging[f + 48] = partId;
      staging[f + 49] = roughness;
      staging[f + 50] = canvas.width;
      staging[f + 51] = canvas.height;
    };

    writeSlot(0, -1, 0.5);
    for (let i = 0; i < gpuParts.length; i++) {
      writeSlot(i + 1, gpuParts[i].partId, gpuParts[i].roughness);
    }
    device.queue.writeBuffer(uniformBuf, 0, staging);

    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: ctx.getCurrentTexture().createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0.92, g: 0.91, b: 0.89, a: 1.0 },
        },
      ],
      depthStencilAttachment: {
        view: depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });

    // 1. Background pass
    pass.setPipeline(bgPipeline);
    pass.setBindGroup(0, bindGroup, [0]);
    pass.draw(3);

    // 2. Inverted-hull ink/graphite contour pass (Pencil, Cel & Split modes)
    const drawOutlines = state.showOutlines && (state.mode === 0 || state.mode === 1 || state.mode === 2) && state.outlineWidth > 0.05;
    if (drawOutlines) {
      pass.setPipeline(outlinePipeline);
      for (let i = 0; i < gpuParts.length; i++) {
        const p = gpuParts[i];
        if (!p.visible) continue;
        pass.setBindGroup(0, bindGroup, [(i + 1) * UNIFORM_STRIDE]);
        pass.setVertexBuffer(0, p.vb);
        pass.setIndexBuffer(p.ib, "uint32");
        pass.drawIndexed(p.indices.length);
      }
    }

    // 3. Main surface pass
    pass.setPipeline(surfacePipeline);
    for (let i = 0; i < gpuParts.length; i++) {
      const p = gpuParts[i];
      if (!p.visible) continue;
      pass.setBindGroup(0, bindGroup, [(i + 1) * UNIFORM_STRIDE]);
      pass.setVertexBuffer(0, p.vb);
      pass.setIndexBuffer(p.ib, "uint32");
      pass.drawIndexed(p.indices.length);
    }

    pass.end();
    device.queue.submit([enc.finish()]);

    if (state.capturePng) {
      state.capturePng = false;
      canvas.toBlob((blob) => {
        if (blob) triggerDownload(blob, "joe_higan_webgpu_render.png");
      }, "image/png");
    }

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

main();
