// Flint Character Studio — WebGPU "Vesper / Motion Study" Controller
import { BG_WGSL, FLOOR_WGSL, SKINNED_PBR_WGSL } from "./shaders.js";
import { BONE_COUNT, evaluateChapterPose, MOTION_CHAPTERS } from "./skeleton.js";
import { loadSkinnedGlb, triggerDownload } from "./glb_skin_loader.js";

function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return o;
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
  const zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  const xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  const m = new Float32Array(16);
  m[0] = xx; m[1] = yx; m[2] = zx;
  m[4] = xy; m[5] = yy; m[6] = zy;
  m[8] = xz; m[9] = yz; m[10] = zz;
  m[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  m[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  m[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  m[15] = 1;
  return m;
}

const MATERIAL_NAMES = [
  "Portrait Skin (DECA)",
  "Short Bob Hair (3DGS)",
  "Cropped Top Fabric",
  "Harness Strap Leather",
  "Body Skin SSS",
  "Glove Leather",
  "Tailored Trousers",
  "Boot Leather",
];

const UNIFORM_STRIDE = 256;

const state = {
  chapterId: 3, // Runway Walk by default so motion is immediately alive!
  selectedPartId: 5, // Leather Gloves
  renderMode: 0, // 0=Principled PBR, 1=MatID, 2=SkinWeights
  darkStudio: false, // Bright white studio cyclorama matching Vesper video
  playing: true,
  speed: 1.0,
  detailStrength: 0.65,
  wrinkleAmt: 0.45,
  camYaw: MOTION_CHAPTERS[3].cam.yaw,
  camPitch: MOTION_CHAPTERS[3].cam.pitch,
  camDist: MOTION_CHAPTERS[3].cam.dist,
  targetYaw: MOTION_CHAPTERS[3].cam.yaw,
  targetPitch: MOTION_CHAPTERS[3].cam.pitch,
  targetDist: MOTION_CHAPTERS[3].cam.dist,
  targetY: MOTION_CHAPTERS[3].cam.targetY,
  goalTargetY: MOTION_CHAPTERS[3].cam.targetY,
  animTime: 0,
  capturePng: false,
};

async function main() {
  const canvas = document.getElementById("viewport");
  const statusEl = document.getElementById("status-badge");
  const vpHeaderEl = document.getElementById("vp-header-text");
  const fpsEl = document.getElementById("fps-readout");
  const statsEl = document.getElementById("mesh-stats");
  const outlinerEl = document.getElementById("outliner-list");
  const chaptersEl = document.getElementById("chapters-list");
  const consoleEl = document.getElementById("qa-console");
  const errEl = document.getElementById("error-banner");

  const showError = (msg) => {
    errEl.textContent = msg;
    errEl.style.display = "block";
    statusEl.textContent = "WebGPU Error";
  };

  if (!navigator.gpu) {
    showError("WebGPU is unavailable in this browser.");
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

  let model;
  try {
    model = await loadSkinnedGlb("./assets/vesper_character.glb");
  } catch (e) {
    showError(`Failed to load ./assets/vesper_character.glb: ${e.message}`);
    return;
  }

  statusEl.textContent = "WebGPU Live · 28-Bone GPU-LBS";
  statsEl.textContent = `${model.totalVerts.toLocaleString()} verts · ${model.totalTris.toLocaleString()} tris · 8 parts · 28 bones`;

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

  // Uniform buffers: per-part dynamic uniforms + 28-bone skin palette
  const slotCount = gpuParts.length + 1;
  const frameBuf = device.createBuffer({
    size: slotCount * UNIFORM_STRIDE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const boneBuf = device.createBuffer({
    size: BONE_COUNT * 64,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const bgLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 160 } },
    ],
  });
  const skinLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 160 } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform", minBindingSize: BONE_COUNT * 64 } },
    ],
  });

  const bgGroup = device.createBindGroup({
    layout: bgLayout,
    entries: [{ binding: 0, resource: { buffer: frameBuf, size: 160 } }],
  });
  const skinGroup = device.createBindGroup({
    layout: skinLayout,
    entries: [
      { binding: 0, resource: { buffer: frameBuf, size: 160 } },
      { binding: 1, resource: { buffer: boneBuf, size: BONE_COUNT * 64 } },
    ],
  });

  const bgMod = device.createShaderModule({ code: BG_WGSL });
  const floorMod = device.createShaderModule({ code: FLOOR_WGSL });
  const skinMod = device.createShaderModule({ code: SKINNED_PBR_WGSL });

  const bgPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgLayout] }),
    vertex: { module: bgMod, entryPoint: "vs_bg" },
    fragment: { module: bgMod, entryPoint: "fs_bg", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
    depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
  });

  const floorPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgLayout] }),
    vertex: { module: floorMod, entryPoint: "vs_floor" },
    fragment: {
      module: floorMod,
      entryPoint: "fs_floor",
      targets: [
        {
          format,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        },
      ],
    },
    primitive: { topology: "triangle-list" },
    depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less" },
  });

  const skinPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [skinLayout] }),
    vertex: {
      module: skinMod,
      entryPoint: "vs_skinned",
      buffers: [
        {
          arrayStride: 80,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
            { shaderLocation: 2, offset: 24, format: "float32x2" },
            { shaderLocation: 3, offset: 32, format: "float32x4" },
            { shaderLocation: 4, offset: 48, format: "float32x4" },
            { shaderLocation: 5, offset: 64, format: "float32x4" },
          ],
        },
      ],
    },
    fragment: { module: skinMod, entryPoint: "fs_skinned", targets: [{ format }] },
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

  // --- UI Sync Helpers ---
  const syncMaterialUI = () => {
    const part = gpuParts.find((p) => p.partId === state.selectedPartId) || gpuParts[0];
    document.getElementById("mat-title").textContent = MATERIAL_NAMES[part.partId] || part.name;
    document.getElementById("node-mat-badge").textContent = `${MATERIAL_NAMES[part.partId]} / ${MOTION_CHAPTERS[state.chapterId].name}`;
    vpHeaderEl.textContent = `User Perspective · VESPER | ${part.name}`;
    const rEl = document.getElementById("rng-rough");
    const mEl = document.getElementById("rng-metal");
    rEl.value = part.roughness.toFixed(2);
    mEl.value = part.metallic.toFixed(2);
    document.getElementById("rng-rough-val").textContent = part.roughness.toFixed(2);
    document.getElementById("rng-metal-val").textContent = part.metallic.toFixed(2);
    document.querySelectorAll(".outliner-row").forEach((el) => {
      el.classList.toggle("selected", Number(el.dataset.partId) === state.selectedPartId);
    });
  };

  const selectChapter = (id, snapCam = false) => {
    const ch = MOTION_CHAPTERS[id];
    if (!ch) return;
    state.chapterId = id;
    state.selectedPartId = ch.focusPart;
    state.targetYaw = ch.cam.yaw;
    state.targetPitch = ch.cam.pitch;
    state.targetDist = ch.cam.dist;
    state.goalTargetY = ch.cam.targetY;
    if (snapCam) {
      state.camYaw = ch.cam.yaw;
      state.camPitch = ch.cam.pitch;
      state.camDist = ch.cam.dist;
      state.targetY = ch.cam.targetY;
    }
    document.querySelectorAll(".chapter-row").forEach((el) => {
      el.classList.toggle("active", Number(el.dataset.chapterId) === id);
    });
    syncMaterialUI();
  };

  // Populate Outliner
  outlinerEl.innerHTML = "";
  for (const p of gpuParts) {
    const row = document.createElement("div");
    row.className = "outliner-row";
    row.dataset.partId = p.partId;
    row.innerHTML = `
      <span class="ol-left">
        <span class="ol-icon">▲</span>
        <span class="ol-name">${p.name}</span>
      </span>
      <span class="ol-right">
        <span class="ol-tris">${p.triCount.toLocaleString()}</span>
        <input type="checkbox" checked title="Toggle visibility" />
      </span>
    `;
    row.addEventListener("click", (e) => {
      if (e.target.tagName === "INPUT") return;
      state.selectedPartId = p.partId;
      syncMaterialUI();
    });
    row.querySelector("input").addEventListener("change", (e) => {
      p.visible = e.target.checked;
    });
    outlinerEl.appendChild(row);
  }

  // Populate 6 Motion Chapters
  chaptersEl.innerHTML = "";
  for (const ch of MOTION_CHAPTERS) {
    const row = document.createElement("button");
    row.className = "chapter-row";
    row.dataset.chapterId = ch.id;
    row.innerHTML = `<span>${ch.name}</span><span class="ch-tc">${ch.timecode}</span>`;
    row.addEventListener("click", () => selectChapter(ch.id, false));
    chaptersEl.appendChild(row);
  }

  // Bind sliders & buttons
  document.getElementById("rng-rough").addEventListener("input", (e) => {
    const p = gpuParts.find((x) => x.partId === state.selectedPartId);
    if (!p) return;
    p.roughness = parseFloat(e.target.value);
    document.getElementById("rng-rough-val").textContent = p.roughness.toFixed(2);
  });
  document.getElementById("rng-metal").addEventListener("input", (e) => {
    const p = gpuParts.find((x) => x.partId === state.selectedPartId);
    if (!p) return;
    p.metallic = parseFloat(e.target.value);
    document.getElementById("rng-metal-val").textContent = p.metallic.toFixed(2);
  });
  document.getElementById("rng-detail").addEventListener("input", (e) => {
    state.detailStrength = parseFloat(e.target.value);
    document.getElementById("rng-detail-val").textContent = `${Math.round(state.detailStrength * 100)}%`;
  });
  document.getElementById("rng-wrinkle").addEventListener("input", (e) => {
    state.wrinkleAmt = parseFloat(e.target.value);
    document.getElementById("rng-wrinkle-val").textContent = `${Math.round(state.wrinkleAmt * 100)}%`;
  });

  document.querySelectorAll("[data-rmode]").forEach((b) => {
    b.addEventListener("click", () => {
      state.renderMode = Number(b.dataset.rmode);
      document.querySelectorAll("[data-rmode]").forEach((x) => x.classList.toggle("active", Number(x.dataset.rmode) === state.renderMode));
    });
  });

  document.getElementById("btn-backdrop").addEventListener("click", (e) => {
    state.darkStudio = !state.darkStudio;
    e.target.textContent = state.darkStudio ? "Studio: Dark" : "Studio: White";
  });
  document.getElementById("btn-play").addEventListener("click", (e) => {
    state.playing = !state.playing;
    e.target.textContent = state.playing ? "Pause Motion" : "Play Motion";
  });
  document.getElementById("btn-glb").addEventListener("click", () => {
    triggerDownload(new Blob([model.rawGlb], { type: "model/gltf-binary" }), "vesper_character.glb");
  });
  document.getElementById("btn-png").addEventListener("click", () => (state.capturePng = true));

  // Orbit / Zoom controls
  let drag = false, lx = 0, ly = 0;
  canvas.addEventListener("pointerdown", (e) => {
    drag = true; lx = e.clientX; ly = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    state.targetYaw += (e.clientX - lx) * 0.008;
    state.targetPitch = Math.max(-0.55, Math.min(0.85, state.targetPitch + (e.clientY - ly) * 0.007));
    lx = e.clientX; ly = e.clientY;
  });
  canvas.addEventListener("pointerup", (e) => {
    drag = false;
    canvas.releasePointerCapture(e.pointerId);
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    state.targetDist = Math.max(0.65, Math.min(4.2, state.targetDist * (1 + e.deltaY * 0.001)));
  }, { passive: false });

  selectChapter(3, true);

  window.__FLINT_CHAR_STUDIO__ = {
    state,
    selectChapter,
    setRenderMode(m) {
      state.renderMode = m;
      document.querySelectorAll("[data-rmode]").forEach((x) => x.classList.toggle("active", Number(x.dataset.rmode) === m));
    },
  };

  // --- Main Render Loop ---
  const staging = new Float32Array((slotCount * UNIFORM_STRIDE) / 4);
  const bonePalette = new Float32Array(BONE_COUNT * 16);
  let lastT = performance.now();
  let fpsA = 0, fpsF = 0, consoleTimer = 0;

  function frame(now) {
    const dt = Math.min(0.05, (now - lastT) * 0.001);
    lastT = now;
    if (state.playing) state.animTime += dt * state.speed;

    fpsA += dt; fpsF++;
    if (fpsA >= 0.4) {
      fpsEl.textContent = `${Math.round(fpsF / fpsA)} FPS`;
      fpsA = 0; fpsF = 0;
    }

    resize();

    const k = 1.0 - Math.exp(-dt * 9.5);
    state.camYaw += (state.targetYaw - state.camYaw) * k;
    state.camPitch += (state.targetPitch - state.camPitch) * k;
    state.camDist += (state.targetDist - state.camDist) * k;
    state.targetY += (state.goalTargetY - state.targetY) * k;

    const cp = Math.cos(state.camPitch);
    const camPos = [
      Math.sin(state.camYaw) * cp * state.camDist,
      state.targetY + Math.sin(state.camPitch) * state.camDist,
      Math.cos(state.camYaw) * cp * state.camDist,
    ];
    const view = mat4LookAt(camPos, [0, state.targetY, 0], [0, 1, 0]);
    const proj = mat4Perspective((34 * Math.PI) / 180, canvas.width / canvas.height, 0.05, 30.0);
    const viewProj = mat4Mul(proj, view);

    // Evaluate 28-bone GPU-LBS pose + live QA metrics
    const qa = evaluateChapterPose(state.chapterId, state.animTime, bonePalette);
    device.queue.writeBuffer(boneBuf, 0, bonePalette);

    const lightDir = [0.58, 0.72, 0.65];
    const writeSlot = (slotIdx, partId, rough, metal, selected) => {
      const f = (slotIdx * UNIFORM_STRIDE) / 4;
      staging.set(viewProj, f + 0);
      staging[f + 16] = camPos[0]; staging[f + 17] = camPos[1]; staging[f + 18] = camPos[2]; staging[f + 19] = 1.0;
      staging[f + 20] = lightDir[0]; staging[f + 21] = lightDir[1]; staging[f + 22] = lightDir[2]; staging[f + 23] = 0.0;
      staging[f + 24] = state.renderMode;
      staging[f + 25] = state.darkStudio ? 1.0 : 0.0;
      staging[f + 26] = state.detailStrength;
      staging[f + 27] = state.wrinkleAmt;
      staging[f + 28] = state.animTime;
      staging[f + 29] = state.selectedPartId;
      staging[f + 30] = rough;
      staging[f + 31] = metal;
      staging[f + 32] = partId;
      staging[f + 33] = rough;
      staging[f + 34] = metal;
      staging[f + 35] = selected ? 1.0 : 0.0;
    };

    writeSlot(0, -1, 0.5, 0.0, false);
    for (let i = 0; i < gpuParts.length; i++) {
      const p = gpuParts[i];
      writeSlot(i + 1, p.partId, p.roughness, p.metallic, p.partId === state.selectedPartId && state.renderMode === 0);
    }
    device.queue.writeBuffer(frameBuf, 0, staging);

    // Update synchronized Motion QA Console at 6 Hz
    consoleTimer += dt;
    if (consoleTimer >= 0.16) {
      consoleTimer = 0;
      const ch = MOTION_CHAPTERS[state.chapterId];
      const part = gpuParts.find((x) => x.partId === state.selectedPartId) || gpuParts[0];
      consoleEl.innerHTML = `
        <div class="con-cmd">&gt;&gt;&gt; inspect("VESPER.${part.name}") <span class="con-tag">Chapter ${ch.id + 1}/6 · ${ch.name}</span></div>
        <div class="con-line"><span class="k">Surface</span> ${MATERIAL_NAMES[part.partId]} · rough=${part.roughness.toFixed(2)} metal=${part.metallic.toFixed(2)} detail=${Math.round(state.detailStrength * 100)}%</div>
        <div class="con-line"><span class="k">WHAM</span> ${qa.footContact} · foot_slide=<b>${qa.footSlideMm.toFixed(2)} mm</b> · ECON clearance=<b>+${qa.clothClearanceMm.toFixed(2)} mm</b></div>
        <div class="con-line"><span class="k">Kinematics</span> shoulder_twist=${qa.shoulderTwistDeg.toFixed(1)}° · hip_sway=${qa.hipSwayCm.toFixed(1)}cm · HaMeR_curl=${qa.fingerCurlDeg.toFixed(1)}° · 3DGS_hair=${qa.hairSwingDeg.toFixed(1)}°</div>
        <div class="con-note">${ch.reviewNote}</div>
      `;
    }

    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: ctx.getCurrentTexture().createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0.94, g: 0.95, b: 0.96, a: 1.0 },
        },
      ],
      depthStencilAttachment: {
        view: depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });

    pass.setPipeline(bgPipeline);
    pass.setBindGroup(0, bgGroup, [0]);
    pass.draw(3);

    pass.setPipeline(floorPipeline);
    pass.setBindGroup(0, bgGroup, [0]);
    pass.draw(6);

    pass.setPipeline(skinPipeline);
    for (let i = 0; i < gpuParts.length; i++) {
      const p = gpuParts[i];
      if (!p.visible) continue;
      pass.setBindGroup(0, skinGroup, [(i + 1) * UNIFORM_STRIDE]);
      pass.setVertexBuffer(0, p.vb);
      pass.setIndexBuffer(p.ib, "uint32");
      pass.drawIndexed(p.indices.length);
    }

    pass.end();
    device.queue.submit([enc.finish()]);

    if (state.capturePng) {
      state.capturePng = false;
      canvas.toBlob((b) => b && triggerDownload(b, "vesper_motion_study.png"), "image/png");
    }

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

main();
