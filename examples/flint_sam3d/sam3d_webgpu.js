// Flint SAM-3D — Strict WebGPU 4x MSAA MHR Body, FlexiCubes Object & 3D Skeleton Renderer
// Zero external dependencies (no Three.js / WebGL wrappers).

const MESH_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj : mat4x4<f32>,
  camPos   : vec4<f32>, // xyz, shadeMode (0=PBR Vertex Color, 1=Normals, 2=Clay)
};

@group(0) @binding(0) var<uniform> uFrame : FrameUniforms;

struct MeshIn {
  @location(0) pos  : vec3<f32>,
  @location(1) nrm  : vec3<f32>,
  @location(2) col  : vec3<f32>,
  @location(3) part : f32,
};

struct MeshOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos : vec3<f32>,
  @location(1) worldNrm : vec3<f32>,
  @location(2) col      : vec3<f32>,
  @location(3) part     : f32,
};

@vertex
fn vsMain(in : MeshIn) -> MeshOut {
  var out : MeshOut;
  out.clipPos = uFrame.viewProj * vec4<f32>(in.pos, 1.0);
  out.worldPos = in.pos;
  out.worldNrm = in.nrm;
  out.col = in.col;
  out.part = in.part;
  return out;
}

@fragment
fn fsMain(in : MeshOut, @builtin(front_facing) isFront : bool) -> @location(0) vec4<f32> {
  var N = normalize(in.worldNrm);
  if (!isFront) {
    N = -N;
  }
  let shadeMode = uFrame.camPos.w;
  if (shadeMode > 0.5 && shadeMode < 1.5) {
    return vec4<f32>(N * 0.5 + vec3<f32>(0.5), 1.0);
  }

  let V = normalize(uFrame.camPos.xyz - in.worldPos);
  let L1 = normalize(vec3<f32>(0.55, 0.78, 0.62));
  let L2 = normalize(vec3<f32>(-0.62, 0.35, -0.58));
  let H1 = normalize(L1 + V);

  let diff1 = clamp((dot(N, L1) + 0.25) / 1.25, 0.0, 1.0);
  let diff2 = max(dot(N, L2), 0.0);
  let rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  let spec = pow(max(dot(N, H1), 0.0), 40.0) * 0.32;

  var albedo = in.col;
  if (shadeMode > 1.5) {
    albedo = vec3<f32>(0.76, 0.79, 0.84);
  }
  let hemi = mix(vec3<f32>(0.12, 0.15, 0.20), vec3<f32>(0.24, 0.29, 0.36), N.y * 0.5 + 0.5);
  let lit = albedo * (hemi + vec3<f32>(0.96, 0.94, 0.90) * diff1 * 0.84 + vec3<f32>(0.34, 0.52, 0.78) * diff2 * 0.38)
          + vec3<f32>(0.92, 0.96, 1.0) * (spec + rim * 0.22);

  let mapped = lit / (lit + vec3<f32>(0.42));
  return vec4<f32>(clamp(mapped * 1.28, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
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
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1.0;
  out[14] = far * near * nf;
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

export class Sam3dRenderer {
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
    this.xrayLinePipeline = null;

    this.msaaTex = null;
    this.depthTex = null;
    this.texW = 0;
    this.texH = 0;

    this.meshVertBuf = null;
    this.meshIdxBuf = null;
    this.meshIdxCount = 0;

    this.gridBuf = null;
    this.gridVerts = 0;

    this.skelBuf = null;
    this.skelVerts = 0;

    this.wireBuf = null;
    this.wireVerts = 0;

    this.yaw = 0.48;
    this.pitch = 0.22;
    this.distance = 2.85;
    this.target = [0.0, 0.88, 0.0];
    this.turntable = true;

    this.shadeMode = 0; // 0=PBR, 1=Normals, 2=Clay
    this.showMesh = true;
    this.showSkeleton = true;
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
      console.error("[Flint SAM-3D WebGPU Error]", msg);
    });

    this.context = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: "opaque",
    });

    this.uniformBuffer = this.device.createBuffer({
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const bgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      ],
    });
    this.bindGroup = this.device.createBindGroup({
      layout: bgl,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
    });
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [bgl] });

    const meshMod = await this._compile("mesh", MESH_WGSL);
    const lineMod = await this._compile("line", LINE_WGSL);

    this.meshPipeline = this.device.createRenderPipeline({
      layout,
      vertex: {
        module: meshMod,
        entryPoint: "vsMain",
        buffers: [
          {
            arrayStride: 40,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x3" },
              { shaderLocation: 2, offset: 24, format: "float32x3" },
              { shaderLocation: 3, offset: 36, format: "float32" },
            ],
          },
        ],
      },
      fragment: {
        module: meshMod,
        entryPoint: "fsMain",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: this.sampleCount },
    });

    const lineCommon = {
      layout,
      vertex: {
        module: lineMod,
        entryPoint: "vsMain",
        buffers: [
          {
            arrayStride: 28,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x4" },
            ],
          },
        ],
      },
      fragment: {
        module: lineMod,
        entryPoint: "fsMain",
        targets: [
          {
            format: this.format,
            blend: {
              color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "line-list" },
      multisample: { count: this.sampleCount },
    };

    this.linePipeline = this.device.createRenderPipeline({
      ...lineCommon,
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
    });

    this.xrayLinePipeline = this.device.createRenderPipeline({
      ...lineCommon,
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
    });

    this.meshVertBuf = this.device.createBuffer({ size: 3072 * 40, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.meshIdxBuf = this.device.createBuffer({ size: 5600 * 3 * 4, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    this.skelBuf = this.device.createBuffer({ size: 128 * 2 * 28, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.wireBuf = this.device.createBuffer({ size: 5600 * 6 * 28, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });

    this._buildStudioGrid();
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

  _buildStudioGrid() {
    const v = [];
    const seg = (ax, ay, az, bx, by, bz, r, g, b, a) => v.push(ax, ay, az, r, g, b, a, bx, by, bz, r, g, b, a);
    for (let i = -5; i <= 5; i++) {
      const p = i * 0.4;
      const maj = i === 0;
      const a = maj ? 0.36 : 0.16;
      seg(p, 0, -2.0, p, 0, 2.0, 0.35, 0.50, 0.72, a);
      seg(-2.0, 0, p, 2.0, 0, p, 0.35, 0.50, 0.72, a);
    }
    // Estimated camera frustum sitting at z = +2.4 looking toward subject
    const cz = 2.35, cy = 0.95, d = 0.42, hw = 0.24, hh = 0.18;
    const apex = [0, cy, cz];
    const cs = [
      [-hw, cy + hh, cz - d],
      [hw, cy + hh, cz - d],
      [hw, cy - hh, cz - d],
      [-hw, cy - hh, cz - d],
    ];
    for (const c of cs) seg(apex[0], apex[1], apex[2], c[0], c[1], c[2], 0.22, 0.78, 0.98, 0.55);
    for (let i = 0; i < 4; i++) {
      const a = cs[i], b = cs[(i + 1) % 4];
      seg(a[0], a[1], a[2], b[0], b[1], b[2], 0.22, 0.78, 0.98, 0.55);
    }

    const arr = new Float32Array(v);
    this.gridBuf = this.device.createBuffer({ size: arr.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.gridBuf, 0, arr);
    this.gridVerts = v.length / 7;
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
    this.msaaTex = this.device.createTexture({
      size: [w, h], sampleCount: this.sampleCount, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthTex = this.device.createTexture({
      size: [w, h], sampleCount: this.sampleCount, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    return true;
  }

  uploadGeometry(vertsF32, vertCount, indicesU32, idxCount, skelLinesF32, skelSegs) {
    if (!this.device) return;
    if (vertCount > 0) {
      this.device.queue.writeBuffer(this.meshVertBuf, 0, vertsF32.buffer, vertsF32.byteOffset, vertCount * 40);
    }
    this.meshIdxCount = idxCount;
    if (idxCount > 0) {
      this.device.queue.writeBuffer(this.meshIdxBuf, 0, indicesU32.buffer, indicesU32.byteOffset, idxCount * 4);
    }

    // 3D MHR Skeleton bones (glowing gold/cyan X-ray bones)
    this.skelVerts = skelSegs * 2;
    if (skelSegs > 0) {
      const packed = new Float32Array(skelSegs * 2 * 7);
      for (let i = 0; i < skelSegs; i++) {
        const s = i * 6, d = i * 14;
        const isSpine = i < 4;
        const r = isSpine ? 1.0 : 0.20;
        const g = isSpine ? 0.82 : 0.92;
        const b = isSpine ? 0.24 : 0.98;
        packed[d + 0] = skelLinesF32[s + 0]; packed[d + 1] = skelLinesF32[s + 1]; packed[d + 2] = skelLinesF32[s + 2];
        packed[d + 3] = r; packed[d + 4] = g; packed[d + 5] = b; packed[d + 6] = 0.96;
        packed[d + 7] = skelLinesF32[s + 3]; packed[d + 8] = skelLinesF32[s + 4]; packed[d + 9] = skelLinesF32[s + 5];
        packed[d + 10] = r; packed[d + 11] = g; packed[d + 12] = b; packed[d + 13] = 0.96;
      }
      this.device.queue.writeBuffer(this.skelBuf, 0, packed);
    }

    // Optional wireframe built from mesh triangles
    if (this.showWire && idxCount > 0) {
      const tris = Math.min(5500, Math.floor(idxCount / 3));
      const wire = new Float32Array(tris * 6 * 7);
      let k = 0;
      const pushEdge = (ia, ib) => {
        const oa = ia * 10, ob = ib * 10;
        wire[k++] = vertsF32[oa]; wire[k++] = vertsF32[oa + 1]; wire[k++] = vertsF32[oa + 2];
        wire[k++] = 0.62; wire[k++] = 0.90; wire[k++] = 1.0; wire[k++] = 0.28;
        wire[k++] = vertsF32[ob]; wire[k++] = vertsF32[ob + 1]; wire[k++] = vertsF32[ob + 2];
        wire[k++] = 0.62; wire[k++] = 0.90; wire[k++] = 1.0; wire[k++] = 0.28;
      };
      for (let t = 0; t < tris; t++) {
        const a = indicesU32[t * 3 + 0], b = indicesU32[t * 3 + 1], c = indicesU32[t * 3 + 2];
        pushEdge(a, b); pushEdge(b, c); pushEdge(c, a);
      }
      this.device.queue.writeBuffer(this.wireBuf, 0, wire);
      this.wireVerts = tris * 6;
    } else {
      this.wireVerts = 0;
    }
  }

  resetCamera(mode) {
    this.yaw = mode === 0 ? 0.56 : 0.44;
    this.pitch = 0.20;
    this.distance = mode === 0 ? 3.40 : 2.45;
    this.target = [0.0, 0.92, 0.0];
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
        this.pitch = Math.max(-0.2, Math.min(1.35, this.pitch + dy * 0.007));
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
      this.distance = Math.max(1.1, Math.min(7.5, this.distance * (1.0 + Math.sign(e.deltaY) * 0.09)));
    }, { passive: false });
  }

  renderFrame() {
    if (!this.device || !this.context) return;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    this._ensureSize();

    const now = performance.now();
    const dt = Math.min(0.05, Math.max(0.001, (now - this._lastTs) / 1000));
    this._lastTs = now;
    if (this.turntable) this.yaw += dt * 0.36;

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
    const proj = mat4Perspective((42 * Math.PI) / 180, this.texW / Math.max(1, this.texH), 0.1, 60.0);
    const view = mat4LookAt(eye, this.target, [0, 1, 0]);
    const vp = mat4Mul(proj, view);

    const u = new Float32Array(20);
    u.set(vp, 0);
    u[16] = eye[0]; u[17] = eye[1]; u[18] = eye[2]; u[19] = this.shadeMode;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, u);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.msaaTex.createView(),
          resolveTarget: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.047, g: 0.062, b: 0.090, a: 1.0 },
          loadOp: "clear",
          storeOp: "discard",
        },
      ],
      depthStencilAttachment: {
        view: this.depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
      },
    });

    pass.setBindGroup(0, this.bindGroup);

    // 1. Studio Grid + Camera Frustum
    if (this.gridBuf && this.gridVerts > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.gridBuf);
      pass.draw(this.gridVerts);
    }

    // 2. Sculpted MHR Body or Watertight Vertex-Colored FlexiCubes Object
    if (this.showMesh && this.meshIdxCount > 0) {
      pass.setPipeline(this.meshPipeline);
      pass.setVertexBuffer(0, this.meshVertBuf);
      pass.setIndexBuffer(this.meshIdxBuf, "uint32");
      pass.drawIndexed(this.meshIdxCount);
    }

    // 3. Optional Wireframe
    if (this.showWire && this.wireVerts > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.wireBuf);
      pass.draw(this.wireVerts);
    }

    // 4. X-Ray 3D MHR Skeleton Overlay (Body mode)
    if (this.showSkeleton && this.skelVerts > 0) {
      pass.setPipeline(this.xrayLinePipeline);
      pass.setVertexBuffer(0, this.skelBuf);
      pass.draw(this.skelVerts);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
