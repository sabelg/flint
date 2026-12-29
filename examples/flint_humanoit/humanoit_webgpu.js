// Flint Humanoit — Strict WebGPU 4x MSAA Character, Anisotropic Hair & Garment PBR Renderer
// Zero Three.js / Zero Companion App.

const HUMANOIT_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj : mat4x4<f32>,
  camPos   : vec4<f32>, // xyz, time
};

@group(0) @binding(0) var<uniform> uFrame : FrameUniforms;

struct CharIn {
  @location(0) pos : vec3<f32>,
  @location(1) nrm : vec3<f32>,
  @location(2) col : vec3<f32>,
  @location(3) mat : f32,
};

struct CharOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos : vec3<f32>,
  @location(1) worldNrm : vec3<f32>,
  @location(2) col      : vec3<f32>,
  @location(3) mat      : f32,
};

@vertex
fn vsMain(in : CharIn) -> CharOut {
  var out : CharOut;
  out.clipPos = uFrame.viewProj * vec4<f32>(in.pos, 1.0);
  out.worldPos = in.pos;
  out.worldNrm = in.nrm;
  out.col = in.col;
  out.mat = in.mat;
  return out;
}

@fragment
fn fsMain(in : CharOut, @builtin(front_facing) isFront : bool) -> @location(0) vec4<f32> {
  var N = normalize(in.worldNrm);
  if (!isFront) {
    N = -N;
  }
  let V = normalize(uFrame.camPos.xyz - in.worldPos);
  let L1 = normalize(vec3<f32>(0.52, 0.72, 0.70));
  let L2 = normalize(vec3<f32>(-0.68, 0.35, -0.45));
  let H1 = normalize(L1 + V);
  let ndv = max(dot(N, V), 0.0);
  let rim = pow(1.0 - ndv, 3.0);

  let matId = i32(round(in.mat));
  var albedo = in.col;
  var spec : f32 = 0.0;
  var sss = vec3<f32>(0.0);

  if (matId == 0) {
    // Soft Porcelain Studio Skin with warm subsurface wrap
    sss = vec3<f32>(0.18, 0.07, 0.05) * (0.4 + 0.6 * rim);
    spec = pow(max(dot(N, H1), 0.0), 32.0) * 0.16;
  } else if (matId == 1) {
    // Glossy Corneal Eye Shader with crisp dual studio catchlight
    let H2 = normalize(L2 + V);
    spec = pow(max(dot(N, H1), 0.0), 140.0) * 1.4 + pow(max(dot(N, H2), 0.0), 90.0) * 0.45;
  } else if (matId == 2) {
    // Anisotropic Strand Hair (Kajiya-Kay-like shifted sheen band)
    let T = normalize(vec3<f32>(0.0, -1.0, 0.15));
    let tdh = dot(T, H1);
    let aniso = sqrt(max(0.0, 1.0 - tdh * tdh));
    spec = pow(aniso, 22.0) * 0.48 + rim * 0.20;
  } else if (matId == 3) {
    // Ribbed Knit Foldover Sweater
    let rib = sin(in.worldPos.x * 110.0) * 0.035 + sin(in.worldPos.y * 95.0) * 0.02;
    albedo = albedo + vec3<f32>(rib);
    spec = rim * 0.22;
  } else if (matId == 4) {
    // Knife-Pleated Skirt Tailored Wool
    let weave = sin(in.worldPos.x * 130.0 + in.worldPos.y * 130.0) * 0.02;
    albedo = albedo + vec3<f32>(weave);
    spec = pow(max(dot(N, H1), 0.0), 18.0) * 0.14 + rim * 0.18;
  } else {
    // Matte studio footwear
    spec = pow(max(dot(N, H1), 0.0), 48.0) * 0.35;
  }

  let wrap1 = clamp((dot(N, L1) + 0.32) / 1.32, 0.0, 1.0);
  let diff2 = max(dot(N, L2), 0.0);
  let hemi = mix(vec3<f32>(0.16, 0.18, 0.24), vec3<f32>(0.30, 0.33, 0.40), N.y * 0.5 + 0.5);
  let lit = albedo * (hemi + vec3<f32>(0.98, 0.95, 0.91) * wrap1 * 0.84 + vec3<f32>(0.42, 0.56, 0.78) * diff2 * 0.36)
          + sss + vec3<f32>(1.0, 0.97, 0.94) * spec;

  let mapped = lit / (lit + vec3<f32>(0.40));
  return vec4<f32>(clamp(mapped * 1.24, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

const LINE_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj : mat4x4<f32>,
  camPos   : vec4<f32>,
};

@group(0) @binding(0) var<uniform> uFrame : FrameUniforms;

struct LineIn {
  @location(0) pos : vec3<f32>,
  @location(1) col : vec4<f32>,
};

struct LineOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) col : vec4<f32>,
};

@vertex
fn vsMain(in : LineIn) -> LineOut {
  var out : LineOut;
  out.clipPos = uFrame.viewProj * vec4<f32>(in.pos, 1.0);
  out.col = in.col;
  return out;
}

@fragment
fn fsMain(in : LineOut) -> @location(0) vec4<f32> {
  return in.col;
}
`;

function mat4Perspective(fovyRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovyRad * 0.5);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect; out[5] = f; out[10] = far * nf; out[11] = -1.0; out[14] = far * near * nf;
  return out;
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1.0;
  zx /= len; zy /= len; zz /= len;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1.0;
  xx /= len; xy /= len; xz /= len;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  const out = new Float32Array(16);
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4 + 0], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
    out[col * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

export class HumanoitRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.device = null;
    this.context = null;
    this.format = "bgra8unorm";
    this.sampleCount = 4;

    this.uniformBuffer = null;
    this.bindGroup = null;
    this.meshPipeline = null;
    this.linePipeline = null;
    this.msaaTex = null;
    this.depthTex = null;
    this.texW = 0;
    this.texH = 0;

    this.meshVertBuf = null;
    this.meshIdxBuf = null;
    this.meshIdxCount = 0;
    this.floorBuf = null;
    this.floorVerts = 0;
    this.measureBuf = null;
    this.measureVerts = 0;
    this.wireBuf = null;
    this.wireVerts = 0;

    this.yaw = 0.24;
    this.pitch = 0.14;
    this.distance = 2.68;
    this.target = [0.0, 0.92, 0.0];
    this.turntable = false;
    this.showMeasure = true;
    this.showWire = false;

    this.fps = 60;
    this._frames = 0;
    this._lastFpsTs = performance.now();
    this._lastTs = performance.now();
    this.gpuErrors = [];

    this._bindControls();
  }

  async init() {
    if (!navigator.gpu) throw new Error("WebGPU is not supported in this browser.");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("Unable to acquire WebGPU adapter.");
    this.device = await adapter.requestDevice();
    this.device.addEventListener("uncapturederror", (ev) => {
      const msg = ev.error ? ev.error.message : String(ev);
      this.gpuErrors.push(msg);
      console.error("[Flint Humanoit WebGPU Error]", msg);
    });

    this.context = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: "opaque",
    });

    this.uniformBuffer = this.device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bgl = this.device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
    });
    this.bindGroup = this.device.createBindGroup({
      layout: bgl,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
    });
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [bgl] });

    const meshMod = await this._compile("humanoit", HUMANOIT_WGSL);
    const lineMod = await this._compile("line", LINE_WGSL);

    this.meshPipeline = this.device.createRenderPipeline({
      layout,
      vertex: {
        module: meshMod,
        entryPoint: "vsMain",
        buffers: [{
          arrayStride: 40,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
            { shaderLocation: 2, offset: 24, format: "float32x3" },
            { shaderLocation: 3, offset: 36, format: "float32" },
          ],
        }],
      },
      fragment: { module: meshMod, entryPoint: "fsMain", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: this.sampleCount },
    });

    this.linePipeline = this.device.createRenderPipeline({
      layout,
      vertex: {
        module: lineMod,
        entryPoint: "vsMain",
        buffers: [{
          arrayStride: 28,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x4" },
          ],
        }],
      },
      fragment: {
        module: lineMod,
        entryPoint: "fsMain",
        targets: [{
          format: this.format,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: { count: this.sampleCount },
    });

    this.meshVertBuf = this.device.createBuffer({ size: 6144 * 40, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.meshIdxBuf = this.device.createBuffer({ size: 18432 * 4, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    this.measureBuf = this.device.createBuffer({ size: 128 * 2 * 28, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.wireBuf = this.device.createBuffer({ size: 6144 * 6 * 28, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });

    this._buildTurntableFloor();
    this._ensureSize();
  }

  async _compile(label, code) {
    const mod = this.device.createShaderModule({ label, code });
    const info = await mod.getCompilationInfo();
    for (const m of info.messages) {
      if (m.type === "error") {
        const msg = `WGSL(${label}:${m.lineNum}:${m.linePos}): ${m.message}`;
        this.gpuErrors.push(msg);
        throw new Error(msg);
      }
    }
    return mod;
  }

  _buildTurntableFloor() {
    const v = [];
    const seg = (ax, ay, az, bx, by, bz, r, g, b, a) => v.push(ax, ay, az, r, g, b, a, bx, by, bz, r, g, b, a);
    // Concentric atelier turntable rings + crosshairs
    for (const rad of [0.35, 0.70, 1.15]) {
      const n = 48;
      for (let i = 0; i < n; i++) {
        const a0 = (i / n) * Math.PI * 2;
        const a1 = ((i + 1) / n) * Math.PI * 2;
        seg(Math.sin(a0) * rad, 0.002, Math.cos(a0) * rad, Math.sin(a1) * rad, 0.002, Math.cos(a1) * rad, 0.45, 0.56, 0.74, 0.28);
      }
    }
    seg(-1.2, 0.002, 0, 1.2, 0.002, 0, 0.45, 0.56, 0.74, 0.22);
    seg(0, 0.002, -1.2, 0, 0.002, 1.2, 0.45, 0.56, 0.74, 0.22);

    const arr = new Float32Array(v);
    this.floorBuf = this.device.createBuffer({ size: arr.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.floorBuf, 0, arr);
    this.floorVerts = v.length / 7;
  }

  _ensureSize() {
    if (!this.device) return false;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width * dpr));
    const h = Math.max(1, Math.floor(rect.height * dpr));
    if (w === this.texW && h === this.texH && this.msaaTex && this.depthTex) return true;
    this.canvas.width = w;
    this.canvas.height = h;
    this.texW = w;
    this.texH = h;
    if (this.msaaTex) this.msaaTex.destroy();
    if (this.depthTex) this.depthTex.destroy();
    this.msaaTex = this.device.createTexture({ size: [w, h], sampleCount: this.sampleCount, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.depthTex = this.device.createTexture({ size: [w, h], sampleCount: this.sampleCount, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    return true;
  }

  frameView(which) {
    if (which === "face") {
      this.yaw = 0.14;
      this.pitch = 0.05;
      this.distance = 0.82;
      this.target = [0.0, 1.54, 0.0];
    } else {
      this.yaw = 0.24;
      this.pitch = 0.14;
      this.distance = 2.68;
      this.target = [0.0, 0.92, 0.0];
    }
  }

  uploadCharacter(vertsF32, vertCount, indicesU32, idxCount, mlinesF32, mlineCount) {
    if (!this.device) return;
    if (vertCount > 0) {
      this.device.queue.writeBuffer(this.meshVertBuf, 0, vertsF32.buffer, vertsF32.byteOffset, vertCount * 40);
    }
    this.meshIdxCount = idxCount;
    if (idxCount > 0) {
      this.device.queue.writeBuffer(this.meshIdxBuf, 0, indicesU32.buffer, indicesU32.byteOffset, idxCount * 4);
    }

    this.measureVerts = mlineCount * 2;
    if (mlineCount > 0) {
      const packed = new Float32Array(mlineCount * 2 * 7);
      for (let i = 0; i < mlineCount; i++) {
        const s = i * 6, d = i * 14;
        packed[d + 0] = mlinesF32[s + 0]; packed[d + 1] = mlinesF32[s + 1]; packed[d + 2] = mlinesF32[s + 2];
        packed[d + 3] = 0.98; packed[d + 4] = 0.80; packed[d + 5] = 0.28; packed[d + 6] = 0.92;
        packed[d + 7] = mlinesF32[s + 3]; packed[d + 8] = mlinesF32[s + 4]; packed[d + 9] = mlinesF32[s + 5];
        packed[d + 10] = 0.98; packed[d + 11] = 0.80; packed[d + 12] = 0.28; packed[d + 13] = 0.92;
      }
      this.device.queue.writeBuffer(this.measureBuf, 0, packed);
    }

    if (this.showWire && idxCount > 0) {
      const tris = Math.min(6000, Math.floor(idxCount / 3));
      const wire = new Float32Array(tris * 6 * 7);
      let k = 0;
      const edge = (ia, ib) => {
        const oa = ia * 10, ob = ib * 10;
        wire[k++] = vertsF32[oa]; wire[k++] = vertsF32[oa + 1]; wire[k++] = vertsF32[oa + 2];
        wire[k++] = 0.52; wire[k++] = 0.86; wire[k++] = 1.0; wire[k++] = 0.24;
        wire[k++] = vertsF32[ob]; wire[k++] = vertsF32[ob + 1]; wire[k++] = vertsF32[ob + 2];
        wire[k++] = 0.52; wire[k++] = 0.86; wire[k++] = 1.0; wire[k++] = 0.24;
      };
      for (let t = 0; t < tris; t++) {
        const a = indicesU32[t * 3 + 0], b = indicesU32[t * 3 + 1], c = indicesU32[t * 3 + 2];
        edge(a, b); edge(b, c); edge(c, a);
      }
      this.device.queue.writeBuffer(this.wireBuf, 0, wire);
      this.wireVerts = tris * 6;
    } else {
      this.wireVerts = 0;
    }
  }

  _bindControls() {
    let drag = 0, lx = 0, ly = 0;
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    this.canvas.addEventListener("pointerdown", (e) => {
      drag = e.button === 2 || e.shiftKey ? 2 : 1;
      lx = e.clientX; ly = e.clientY;
      this.turntable = false;
      const chk = document.getElementById("chk-turntable");
      if (chk) chk.checked = false;
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - lx, dy = e.clientY - ly;
      lx = e.clientX; ly = e.clientY;
      if (drag === 1) {
        this.yaw -= dx * 0.007;
        this.pitch = Math.max(-0.35, Math.min(1.25, this.pitch + dy * 0.007));
      } else {
        const s = this.distance * 0.0018;
        this.target[0] -= Math.cos(this.yaw) * dx * s;
        this.target[2] += Math.sin(this.yaw) * dx * s;
        this.target[1] += dy * s;
      }
    });
    const end = () => { drag = 0; };
    this.canvas.addEventListener("pointerup", end);
    this.canvas.addEventListener("pointercancel", end);
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.distance = Math.max(0.55, Math.min(5.5, this.distance * (1.0 + Math.sign(e.deltaY) * 0.09)));
    }, { passive: false });
  }

  renderFrame(simTime) {
    if (!this.device || !this.context) return;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    this._ensureSize();

    const now = performance.now();
    const dt = Math.min(0.05, Math.max(0.001, (now - this._lastTs) / 1000));
    this._lastTs = now;
    if (this.turntable) this.yaw += dt * 0.34;

    this._frames++;
    if (now - this._lastFpsTs >= 500) {
      this.fps = Math.round((this._frames * 1000) / (now - this._lastFpsTs));
      this._frames = 0;
      this._lastFpsTs = now;
    }

    const eye = [
      this.target[0] + Math.sin(this.yaw) * Math.cos(this.pitch) * this.distance,
      this.target[1] + Math.sin(this.pitch) * this.distance,
      this.target[2] + Math.cos(this.yaw) * Math.cos(this.pitch) * this.distance,
    ];
    const proj = mat4Perspective((40 * Math.PI) / 180, this.texW / Math.max(1, this.texH), 0.05, 40.0);
    const view = mat4LookAt(eye, this.target, [0, 1, 0]);
    const vp = mat4Mul(proj, view);

    const u = new Float32Array(20);
    u.set(vp, 0);
    u[16] = eye[0]; u[17] = eye[1]; u[18] = eye[2]; u[19] = simTime;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, u);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.msaaTex.createView(),
        resolveTarget: this.context.getCurrentTexture().createView(),
        clearValue: { r: 0.062, g: 0.078, b: 0.112, a: 1.0 },
        loadOp: "clear",
        storeOp: "discard",
      }],
      depthStencilAttachment: {
        view: this.depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
      },
    });
    pass.setBindGroup(0, this.bindGroup);

    if (this.floorBuf && this.floorVerts > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.floorBuf);
      pass.draw(this.floorVerts);
    }

    if (this.meshIdxCount > 0) {
      pass.setPipeline(this.meshPipeline);
      pass.setVertexBuffer(0, this.meshVertBuf);
      pass.setIndexBuffer(this.meshIdxBuf, "uint32");
      pass.drawIndexed(this.meshIdxCount);
    }

    if (this.showWire && this.wireVerts > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.wireBuf);
      pass.draw(this.wireVerts);
    }

    if (this.showMeasure && this.measureVerts > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.measureBuf);
      pass.draw(this.measureVerts);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
