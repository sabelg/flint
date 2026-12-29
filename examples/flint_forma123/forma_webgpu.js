// Flint Forma123 — Strict WebGPU 4x MSAA GGX Metallic PBR, Crease Edge & 4-View Quad CAD Renderer
// Zero external dependencies (no Three.js / babylon / regl).

const PBR_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj : mat4x4<f32>,
  eyePos   : vec4<f32>, // xyz = camera world pos, w = clipEnabled (0 or 1)
  clipInfo : vec4<f32>, // x = yCutWorld, y = wireAlpha, z = pad, w = pad
};

@group(0) @binding(0) var<uniform> uFrame : FrameUniforms;

struct VsIn {
  @location(0) pos   : vec3<f32>,
  @location(1) nrm   : vec3<f32>,
  @location(2) color : vec3<f32>,
  @location(3) mat   : vec3<f32>, // x = metallic, y = roughness, z = part_id
};

struct VsOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos : vec3<f32>,
  @location(1) normal   : vec3<f32>,
  @location(2) albedo   : vec3<f32>,
  @location(3) mat      : vec2<f32>,
  @location(4) partId   : f32,
};

@vertex
fn vsMain(in : VsIn) -> VsOut {
  var out : VsOut;
  out.clipPos = uFrame.viewProj * vec4<f32>(in.pos, 1.0);
  out.worldPos = in.pos;
  out.normal = in.nrm;
  out.albedo = in.color;
  out.mat = in.mat.xy;
  out.partId = in.mat.z;
  return out;
}

fn fresnelSchlick(cosTheta : f32, f0 : vec3<f32>) -> vec3<f32> {
  return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

fn ggxSpec(n : vec3<f32>, v : vec3<f32>, l : vec3<f32>, rough : f32, f0 : vec3<f32>) -> vec3<f32> {
  let h = normalize(v + l);
  let ndh = max(dot(n, h), 0.0);
  let ndv = max(dot(n, v), 0.001);
  let ndl = max(dot(n, l), 0.0);
  let a = max(0.06, rough * rough);
  let a2 = a * a;
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  let d = a2 / (3.14159265 * denom * denom + 1e-5);
  let k = (rough + 1.0) * (rough + 1.0) * 0.125;
  let gv = ndv / (ndv * (1.0 - k) + k);
  let gl = ndl / (ndl * (1.0 - k) + k);
  let f = fresnelSchlick(max(dot(h, v), 0.0), f0);
  return (d * gv * gl * f) / max(4.0 * ndv * ndl, 0.001);
}

@fragment
fn fsMain(in : VsOut, @builtin(front_facing) isFront : bool) -> @location(0) vec4<f32> {
  if (uFrame.eyePos.w > 0.5 && in.worldPos.y > uFrame.clipInfo.x) {
    discard;
  }
  let nRaw = normalize(in.normal);
  let n = select(-nRaw, nRaw, isFront);
  let v = normalize(uFrame.eyePos.xyz - in.worldPos);
  let metallic = clamp(in.mat.x, 0.0, 1.0);
  let rough = clamp(in.mat.y, 0.08, 0.95);
  let f0 = mix(vec3<f32>(0.04), in.albedo, metallic);

  // Studio 3-point CAD lighting (warm key + cool cyan rim + soft studio overhead fill)
  let lKey = normalize(vec3<f32>(0.58, 0.74, 0.34));
  let lRim = normalize(vec3<f32>(-0.68, 0.42, -0.60));
  let lFill = normalize(vec3<f32>(-0.22, 0.88, 0.42));

  let ndlKey = max(dot(n, lKey), 0.0);
  let ndlRim = max(dot(n, lRim), 0.0);
  let ndlFill = max(dot(n, lFill), 0.0);

  let diffTint = in.albedo * (1.0 - metallic * 0.72);
  let keySpec = ggxSpec(n, v, lKey, rough, f0);
  let rimSpec = ggxSpec(n, v, lRim, rough * 1.15, f0);

  // Subtle studio environment reflection ramp
  let refl = reflect(-v, n);
  let envGrad = mix(vec3<f32>(0.10, 0.14, 0.20), vec3<f32>(0.78, 0.86, 0.96), smoothstep(-0.35, 0.65, refl.y));
  let envF = fresnelSchlick(max(dot(n, v), 0.0), f0);
  let ibl = envGrad * envF * (1.0 - rough * 0.62) * 0.75 + diffTint * (0.20 + 0.16 * max(n.y, 0.0));

  var col = ibl
    + (diffTint * 0.95 + keySpec * 0.85) * vec3<f32>(1.04, 1.00, 0.94) * ndlKey
    + (diffTint * 0.30 + rimSpec * 0.55) * vec3<f32>(0.48, 0.82, 1.05) * ndlRim
    + diffTint * vec3<f32>(0.72, 0.80, 0.92) * ndlFill * 0.35;

  // Highlight interior cross-section cutaway walls in warm copper tint when clipped
  if (!isFront && uFrame.eyePos.w > 0.5) {
    col = mix(col, vec3<f32>(0.18, 0.72, 0.88), 0.35);
  }

  // Highlight selected 3D CAD part with crisp sky-cyan Fresnel rim glow
  if (uFrame.clipInfo.z >= 0.0 && abs(in.partId - uFrame.clipInfo.z) < 0.25) {
    let rim = pow(clamp(1.0 - max(dot(n, v), 0.0), 0.0, 1.0), 2.2);
    col = mix(col, vec3<f32>(0.22, 0.88, 1.0), 0.22 + 0.55 * rim);
  }

  // Filmic ACES-like tone map + sRGB gamma
  col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  col = pow(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.15));
  return vec4<f32>(col, 1.0);
}
`;

const LINE_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj : mat4x4<f32>,
  eyePos   : vec4<f32>,
  clipInfo : vec4<f32>,
};

@group(0) @binding(0) var<uniform> uFrame : FrameUniforms;

struct LineIn {
  @location(0) pos : vec3<f32>,
  @location(1) col : vec4<f32>,
};

struct LineOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) col      : vec4<f32>,
  @location(1) worldPos : vec3<f32>,
};

@vertex
fn vsMain(in : LineIn) -> LineOut {
  var out : LineOut;
  out.clipPos = uFrame.viewProj * vec4<f32>(in.pos, 1.0);
  out.col = in.col;
  out.worldPos = in.pos;
  return out;
}

@fragment
fn fsMain(in : LineOut) -> @location(0) vec4<f32> {
  if (uFrame.eyePos.w > 0.5 && in.worldPos.y > uFrame.clipInfo.x + 0.015) {
    discard;
  }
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

function mat4Ortho(left, right, bottom, top, near, far) {
  const rl = 1.0 / (right - left);
  const tb = 1.0 / (top - bottom);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = 2.0 * rl;
  out[5] = 2.0 * tb;
  out[10] = nf;
  out[12] = -(right + left) * rl;
  out[13] = -(top + bottom) * tb;
  out[14] = near * nf;
  out[15] = 1.0;
  return out;
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1.0;
  zx /= len; zy /= len; zz /= len;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1.0;
  xx /= len; xy /= len; xz /= len;
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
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

export class FormaWebGpuRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.device = null;
    this.context = null;
    this.format = "bgra8unorm";
    this.sampleCount = 4;

    this.uniformBuffers = [];
    this.bindGroups = [];
    this.pbrPipeline = null;
    this.linePipeline = null;
    this.msaaTex = null;
    this.depthTex = null;
    this.texW = 0;
    this.texH = 0;

    this.meshBuffer = null;
    this.vertCount = 0;
    this.edgeBuffer = null;
    this.edgeVertCount = 0;
    this.gridBuffer = null;
    this.gridVertCount = 0;
    this.measureBuffer = null;
    this.measureVertCount = 0;
    this.lastVerts = null; // CPU copy of currently displayed (possibly exploded) verts for exact ray picking
    this.selectedPart = -1;
    this.onTurntableChange = null;
    this.onPickClick = null;

    // Camera & viewport options
    this.viewMode = "iso"; // "iso" | "quad"
    this.yaw = 0.68;
    this.pitch = 0.46;
    this.distance = 6.2;
    this.target = [0.0, 0.75, 0.0];
    this.turntable = true;
    this.showEdges = true;
    this.showGrid = true;
    this.clipAbove = false;
    this.yCutWorld = 0.5;

    this.fps = 60;
    this._frames = 0;
    this._lastFpsTs = performance.now();
    this._lastTs = performance.now();
    this.gpuErrors = [];
    this._initPointerControls();
  }

  async init() {
    if (!navigator.gpu) throw new Error("WebGPU is not supported in this browser.");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("Unable to acquire a WebGPU adapter.");
    this.device = await adapter.requestDevice();
    this.device.addEventListener("uncapturederror", (ev) => {
      const msg = ev.error ? ev.error.message : String(ev);
      this.gpuErrors.push(msg);
      console.error("[Flint Forma123 WebGPU Error]", msg);
    });

    this.context = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.format, alphaMode: "opaque" });

    const bgl = this.device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
    });
    // 4 dedicated uniform buffers so 4-View Quad can render all 4 cameras in a single pass!
    for (let i = 0; i < 4; i++) {
      const ub = this.device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const bg = this.device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: ub } }] });
      this.uniformBuffers.push(ub);
      this.bindGroups.push(bg);
    }

    const pipeLayout = this.device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    const pbrMod = await this._compileModule("pbr", PBR_WGSL);
    const lineMod = await this._compileModule("line", LINE_WGSL);

    this.pbrPipeline = this.device.createRenderPipeline({
      layout: pipeLayout,
      vertex: {
        module: pbrMod,
        entryPoint: "vsMain",
        buffers: [{
          arrayStride: 48, // 12 floats: pos(3) + nrm(3) + col(3) + mat(3)
          stepMode: "vertex",
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
            { shaderLocation: 2, offset: 24, format: "float32x3" },
            { shaderLocation: 3, offset: 36, format: "float32x3" },
          ],
        }],
      },
      fragment: { module: pbrMod, entryPoint: "fsMain", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: this.sampleCount },
    });

    this.linePipeline = this.device.createRenderPipeline({
      layout: pipeLayout,
      vertex: {
        module: lineMod,
        entryPoint: "vsMain",
        buffers: [{
          arrayStride: 28,
          stepMode: "vertex",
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

    this._buildCadGrid();
    this._ensureSize();
  }

  async _compileModule(label, code) {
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

  _buildCadGrid() {
    const verts = [];
    const seg = (ax, ay, az, bx, by, bz, r, g, b, a) => verts.push(ax, ay, az, r, g, b, a, bx, by, bz, r, g, b, a);
    const half = 5;
    for (let i = -half; i <= half; i++) {
      const maj = i === 0;
      const a = maj ? 0.32 : 0.14;
      const c = maj ? 0.42 : 0.28;
      seg(i, -0.01, -half, i, -0.01, half, c * 0.7, c * 0.9, c * 1.2, a);
      seg(-half, -0.01, i, half, -0.01, i, c * 0.7, c * 0.9, c * 1.2, a);
    }
    // RGB CAD origin triad
    seg(0, 0.0, 0, 1.4, 0.0, 0, 0.96, 0.32, 0.36, 0.92);
    seg(0, 0.0, 0, 0, 1.4, 0, 0.24, 0.90, 0.56, 0.92);
    seg(0, 0.0, 0, 0, 0.0, 1.4, 0.28, 0.68, 0.98, 0.92);
    const data = new Float32Array(verts);
    this.gridBuffer = this.device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.gridBuffer, 0, data);
    this.gridVertCount = verts.length / 7;
  }

  uploadGeometry(vertsF32, vertCount, edgesF32, edgeVertCount, yCutWorld, centerY) {
    if (!this.device) return;
    this.vertCount = Math.max(0, vertCount | 0);
    this.edgeVertCount = Math.max(0, edgeVertCount | 0);
    this.yCutWorld = yCutWorld;
    this.target[1] = Number.isFinite(centerY) ? centerY : 0.75;

    if (this.meshBuffer) this.meshBuffer.destroy();
    const mBytes = Math.max(48, this.vertCount * 12 * 4);
    this.meshBuffer = this.device.createBuffer({ size: mBytes, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    if (this.vertCount > 0) {
      this.lastVerts = new Float32Array(vertsF32.subarray(0, this.vertCount * 12));
      this.device.queue.writeBuffer(this.meshBuffer, 0, this.lastVerts.buffer, 0, this.vertCount * 12 * 4);
    } else {
      this.lastVerts = null;
    }

    if (this.edgeBuffer) this.edgeBuffer.destroy();
    const eBytes = Math.max(28, this.edgeVertCount * 7 * 4);
    this.edgeBuffer = this.device.createBuffer({ size: eBytes, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    if (this.edgeVertCount > 0) {
      this.device.queue.writeBuffer(this.edgeBuffer, 0, edgesF32.buffer, edgesF32.byteOffset, this.edgeVertCount * 7 * 4);
    }
  }

  setSelectedPart(pid) {
    this.selectedPart = Number.isFinite(pid) ? pid : -1;
  }

  setMeasurePoints(pA, pB) {
    if (!this.device) return;
    if (this.measureBuffer) { this.measureBuffer.destroy(); this.measureBuffer = null; }
    this.measureVertCount = 0;
    const verts = [];
    const seg = (a, b, r, g, bl, al) => verts.push(a[0], a[1], a[2], r, g, bl, al, b[0], b[1], b[2], r, g, bl, al);
    const cross = (p, s) => {
      seg([p[0]-s, p[1], p[2]], [p[0]+s, p[1], p[2]], 1.0, 0.80, 0.18, 1.0);
      seg([p[0], p[1]-s, p[2]], [p[0], p[1]+s, p[2]], 1.0, 0.80, 0.18, 1.0);
      seg([p[0], p[1], p[2]-s], [p[0], p[1], p[2]+s], 1.0, 0.80, 0.18, 1.0);
    };
    if (pA) cross(pA, 0.12);
    if (pB) {
      cross(pB, 0.12);
      seg(pA, pB, 1.0, 0.84, 0.22, 1.0);
    }
    if (verts.length > 0) {
      const data = new Float32Array(verts);
      this.measureBuffer = this.device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(this.measureBuffer, 0, data);
      this.measureVertCount = verts.length / 7;
    }
  }

  _getRayAtClient(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return null;
    let nx = (clientX - rect.left) / rect.width;
    let ny = (clientY - rect.top) / rect.height;
    let slot = 0;
    let asp = rect.width / rect.height;
    if (this.viewMode === "quad") {
      const right = nx >= 0.5 ? 1 : 0;
      const bottom = ny >= 0.5 ? 1 : 0;
      slot = bottom * 2 + right;
      nx = (nx - right * 0.5) * 2.0;
      ny = (ny - bottom * 0.5) * 2.0;
    }
    const ndcX = nx * 2.0 - 1.0;
    const ndcY = 1.0 - ny * 2.0;

    if (slot === 0) {
      const eye = [
        this.target[0] + Math.sin(this.yaw) * Math.cos(this.pitch) * this.distance,
        this.target[1] + Math.sin(this.pitch) * this.distance,
        this.target[2] + Math.cos(this.yaw) * Math.cos(this.pitch) * this.distance,
      ];
      let fx = this.target[0] - eye[0], fy = this.target[1] - eye[1], fz = this.target[2] - eye[2];
      const fl = Math.hypot(fx, fy, fz) || 1;
      fx /= fl; fy /= fl; fz /= fl;
      // right = normalize(f x up)
      let rx = -fz, ry = 0, rz = fx;
      const rl = Math.hypot(rx, ry, rz) || 1;
      rx /= rl; rz /= rl;
      // camUp = r x f
      const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
      const tanH = Math.tan((42 * Math.PI) / 360);
      let dx = fx + rx * (ndcX * asp * tanH) + ux * (ndcY * tanH);
      let dy = fy + ry * (ndcX * asp * tanH) + uy * (ndcY * tanH);
      let dz = fz + rz * (ndcX * asp * tanH) + uz * (ndcY * tanH);
      const dl = Math.hypot(dx, dy, dz) || 1;
      return { orig: eye, dir: [dx / dl, dy / dl, dz / dl] };
    }
    const orthoR = this.distance * 0.44;
    const orthoDist = Math.max(16.0, this.distance * 2.4);
    if (slot === 1) { // Front +Z
      return { orig: [this.target[0] + ndcX * orthoR * asp, this.target[1] + ndcY * orthoR, this.target[2] + orthoDist], dir: [0, 0, -1] };
    }
    if (slot === 2) { // Top +Y
      return { orig: [this.target[0] + ndcX * orthoR * asp, this.target[1] + orthoDist, this.target[2] - ndcY * orthoR], dir: [0, -1, 0] };
    }
    // Right +X
    return { orig: [this.target[0] + orthoDist, this.target[1] + ndcY * orthoR, this.target[2] - ndcX * orthoR * asp], dir: [-1, 0, 0] };
  }

  pickAtClient(clientX, clientY) {
    if (!this.lastVerts || this.vertCount < 3) return null;
    const ray = this._getRayAtClient(clientX, clientY);
    if (!ray) return null;
    const [ox, oy, oz] = ray.orig;
    const [dx, dy, dz] = ray.dir;
    const v = this.lastVerts;
    const nTri = Math.floor(this.vertCount / 3);
    let bestT = Infinity, bestPid = -1;
    for (let t = 0; t < nTri; t++) {
      const o0 = (t * 3) * 12, o1 = o0 + 12, o2 = o0 + 24;
      const ax = v[o0], ay = v[o0 + 1], az = v[o0 + 2];
      const e1x = v[o1] - ax, e1y = v[o1 + 1] - ay, e1z = v[o1 + 2] - az;
      const e2x = v[o2] - ax, e2y = v[o2 + 1] - ay, e2z = v[o2 + 2] - az;
      const hx = dy * e2z - dz * e2y, hy = dz * e2x - dx * e2z, hz = dx * e2y - dy * e2x;
      const a = e1x * hx + e1y * hy + e1z * hz;
      if (Math.abs(a) < 1e-7) continue;
      const f = 1.0 / a;
      const sx = ox - ax, sy = oy - ay, sz = oz - az;
      const u = f * (sx * hx + sy * hy + sz * hz);
      if (u < 0.0 || u > 1.0) continue;
      const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
      const w = f * (dx * qx + dy * qy + dz * qz);
      if (w < 0.0 || u + w > 1.0) continue;
      const dist = f * (e2x * qx + e2y * qy + e2z * qz);
      if (dist > 0.05 && dist < bestT) {
        const hitY = oy + dy * dist;
        if (this.clipAbove && hitY > this.yCutWorld) continue;
        bestT = dist;
        bestPid = Math.round(v[o0 + 11]);
      }
    }
    if (bestPid < 0) return null;
    return { partId: bestPid, point: [ox + dx * bestT, oy + dy * bestT, oz + dz * bestT], dist: bestT };
  }

  resetCamera() {
    this.yaw = 0.68;
    this.pitch = 0.46;
    this.distance = 6.2;
    this.target[0] = 0.0;
    this.target[2] = 0.0;
  }

  _initPointerControls() {
    let dragMode = 0, lx = 0, ly = 0, sx = 0, sy = 0, moved = false;
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    this.canvas.addEventListener("pointerdown", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const inOrthoQuad = this.viewMode === "quad" && ((e.clientX - rect.left) >= rect.width * 0.5 || (e.clientY - rect.top) >= rect.height * 0.5);
      dragMode = (e.button === 2 || e.shiftKey || inOrthoQuad) ? 2 : 1;
      lx = sx = e.clientX; ly = sy = e.clientY;
      moved = false;
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!dragMode) return;
      const dx = e.clientX - lx, dy = e.clientY - ly;
      if (Math.hypot(e.clientX - sx, e.clientY - sy) > 4) {
        moved = true;
        if (this.turntable) {
          this.turntable = false;
          if (this.onTurntableChange) this.onTurntableChange(false);
        }
      }
      lx = e.clientX; ly = e.clientY;
      if (dragMode === 1) {
        this.yaw -= dx * 0.007;
        this.pitch = Math.max(-0.4, Math.min(1.48, this.pitch + dy * 0.007));
      } else {
        const sc = this.distance * 0.002;
        this.target[0] -= Math.cos(this.yaw) * dx * sc;
        this.target[2] += Math.sin(this.yaw) * dx * sc;
        this.target[1] += dy * sc;
      }
    });
    const end = (e) => {
      if (dragMode === 1 && !moved && this.onPickClick) {
        const hit = this.pickAtClient(e.clientX, e.clientY);
        this.onPickClick(hit);
      }
      dragMode = 0;
    };
    this.canvas.addEventListener("pointerup", end);
    this.canvas.addEventListener("pointercancel", () => { dragMode = 0; });
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.distance = Math.max(2.0, Math.min(22.0, this.distance * (1.0 + Math.sign(e.deltaY) * 0.09)));
    }, { passive: false });
  }

  _writeUniforms(slot, vp, eye) {
    const u = new Float32Array(24);
    u.set(vp, 0);
    u[16] = eye[0]; u[17] = eye[1]; u[18] = eye[2]; u[19] = this.clipAbove ? 1.0 : 0.0;
    u[20] = this.yCutWorld; u[21] = 1.0; u[22] = this.selectedPart; u[23] = 0.0;
    this.device.queue.writeBuffer(this.uniformBuffers[slot], 0, u);
  }

  _drawScene(pass, slot) {
    pass.setBindGroup(0, this.bindGroups[slot]);
    if (this.showGrid && this.gridBuffer && this.gridVertCount > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.gridBuffer);
      pass.draw(this.gridVertCount);
    }
    if (this.vertCount > 0 && this.meshBuffer) {
      pass.setPipeline(this.pbrPipeline);
      pass.setVertexBuffer(0, this.meshBuffer);
      pass.draw(this.vertCount);
    }
    if (this.showEdges && this.edgeVertCount > 0 && this.edgeBuffer) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.edgeBuffer);
      pass.draw(this.edgeVertCount);
    }
    if (this.measureVertCount > 0 && this.measureBuffer) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.measureBuffer);
      pass.draw(this.measureVertCount);
    }
  }

  renderFrame() {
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

    const eyeIso = [
      this.target[0] + Math.sin(this.yaw) * Math.cos(this.pitch) * this.distance,
      this.target[1] + Math.sin(this.pitch) * this.distance,
      this.target[2] + Math.cos(this.yaw) * Math.cos(this.pitch) * this.distance,
    ];

    const W = this.texW;
    const H = this.texH;
    if (this.viewMode === "quad") {
      const hw = Math.floor(W / 2);
      const hh = Math.floor(H / 2);
      const asp = hw / Math.max(1, hh);
      const orthoR = this.distance * 0.44;
      const orthoDist = Math.max(16.0, this.distance * 2.4);
      const orthoFar = orthoDist * 3.0;
      // 0: Perspective ISO (top-left)
      this._writeUniforms(0, mat4Mul(mat4Perspective((42 * Math.PI) / 180, asp, 0.1, 100.0), mat4LookAt(eyeIso, this.target, [0, 1, 0])), eyeIso);
      // 1: Front Ortho +Z (top-right)
      const eyeF = [this.target[0], this.target[1], this.target[2] + orthoDist];
      this._writeUniforms(1, mat4Mul(mat4Ortho(-orthoR * asp, orthoR * asp, -orthoR, orthoR, 0.1, orthoFar), mat4LookAt(eyeF, this.target, [0, 1, 0])), eyeF);
      // 2: Top Plan Ortho +Y (bottom-left)
      const eyeT = [this.target[0], this.target[1] + orthoDist, this.target[2] + 0.001];
      this._writeUniforms(2, mat4Mul(mat4Ortho(-orthoR * asp, orthoR * asp, -orthoR, orthoR, 0.1, orthoFar), mat4LookAt(eyeT, this.target, [0, 0, -1])), eyeT);
      // 3: Right Elevation Ortho +X (bottom-right)
      const eyeR = [this.target[0] + orthoDist, this.target[1], this.target[2]];
      this._writeUniforms(3, mat4Mul(mat4Ortho(-orthoR * asp, orthoR * asp, -orthoR, orthoR, 0.1, orthoFar), mat4LookAt(eyeR, this.target, [0, 1, 0])), eyeR);
    } else {
      const asp = W / Math.max(1, H);
      this._writeUniforms(0, mat4Mul(mat4Perspective((42 * Math.PI) / 180, asp, 0.1, 80.0), mat4LookAt(eyeIso, this.target, [0, 1, 0])), eyeIso);
    }

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.msaaTex.createView(),
        resolveTarget: this.context.getCurrentTexture().createView(),
        clearValue: { r: 0.045, g: 0.062, b: 0.092, a: 1.0 },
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

    if (this.viewMode === "quad") {
      const hw = Math.floor(W / 2);
      const hh = Math.floor(H / 2);
      const quads = [
        [0, 0, hw, hh, 0],
        [hw, 0, W - hw, hh, 1],
        [0, hh, hw, H - hh, 2],
        [hw, hh, W - hw, H - hh, 3],
      ];
      for (const [vx, vy, vw, vh, slot] of quads) {
        pass.setViewport(vx, vy, vw, vh, 0, 1);
        pass.setScissorRect(vx, vy, vw, vh);
        this._drawScene(pass, slot);
      }
    } else {
      pass.setViewport(0, 0, W, H, 0, 1);
      pass.setScissorRect(0, 0, W, H);
      this._drawScene(pass, 0);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
