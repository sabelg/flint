// Flint MeshOpt — Zero-Framework WebGPU 4× MSAA Renderer (Zero Three.js)

const WGSL_MESH = /* wgsl */ `
struct Uniforms {
  mvp: mat4x4<f32>,
  cam_pos: vec4<f32>,
  params: vec4<f32>, // x=viz_mode, y=wireframe, z=time, w=hide_culled
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) col: vec3<f32>,
  @location(3) flag: f32,
};

struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) col: vec3<f32>,
  @location(3) flag: f32,
};

@vertex
fn vs_main(v: VIn) -> VOut {
  var o: VOut;
  o.clip = u.mvp * vec4<f32>(v.pos, 1.0);
  o.wpos = v.pos;
  o.nrm = v.nrm;
  o.col = v.col;
  o.flag = v.flag;
  return o;
}

@fragment
fn fs_main(i: VOut) -> @location(0) vec4<f32> {
  if (u.params.w > 0.5 && i.flag > 0.5) {
    discard;
  }

  let N = normalize(i.nrm);
  let V = normalize(u.cam_pos.xyz - i.wpos);
  let L1 = normalize(vec3<f32>(2.4, 3.6, 2.8));
  let L2 = normalize(vec3<f32>(-2.8, 1.6, -2.2));
  let H1 = normalize(L1 + V);

  let ndl1 = max(dot(N, L1), 0.0);
  let ndl2 = max(dot(N, L2), 0.0);
  let ndv = max(dot(N, V), 0.0);
  let rim = pow(1.0 - ndv, 2.8);
  let spec = pow(max(dot(N, H1), 0.0), 42.0);

  let hemi = mix(vec3<f32>(0.10, 0.13, 0.20), vec3<f32>(0.28, 0.34, 0.44), N.y * 0.5 + 0.5);
  var base = i.col;

  // Wireframe tint override
  if (u.params.y > 0.5) {
    let wc = mix(vec3<f32>(0.22, 0.85, 0.98), vec3<f32>(1.0, 0.36, 0.46), i.flag);
    return vec4<f32>(wc, 1.0);
  }

  var lit = base * (hemi + vec3<f32>(0.92, 0.90, 0.86) * ndl1 + vec3<f32>(0.36, 0.52, 0.78) * ndl2 * 0.55);
  if (u.params.x < 0.5) {
    // Lit Studio PBR metallic sheen
    lit = lit + vec3<f32>(0.88, 0.93, 1.0) * spec * 0.55 + vec3<f32>(0.22, 0.56, 0.92) * rim * 0.26;
  } else {
    // Crisp analytical shading for Meshlet / Cone-Cull / Fetch / Overdraw modes
    lit = lit + vec3<f32>(0.75, 0.85, 0.98) * spec * 0.22 + base * rim * 0.22;
    if (i.flag > 0.5) {
      // Subtle animated hatch pulse on backface-cone culled meshlets
      let pulse = 0.82 + 0.18 * sin(u.params.z * 3.8);
      lit = lit * pulse;
    }
  }

  // ACES-like filmic curve + gamma
  let mapped = (lit * (2.51 * lit + vec3<f32>(0.03))) / (lit * (2.43 * lit + vec3<f32>(0.59)) + vec3<f32>(0.14));
  let gamma = pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(gamma, 1.0);
}
`;

const WGSL_LINES = /* wgsl */ `
struct Uniforms {
  mvp: mat4x4<f32>,
  cam_pos: vec4<f32>,
  params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct LVOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) col: vec3<f32>,
};

@vertex
fn vs_line(@location(0) pos: vec3<f32>, @location(1) col: vec3<f32>) -> LVOut {
  var o: LVOut;
  o.clip = u.mvp * vec4<f32>(pos, 1.0);
  o.col = col;
  return o;
}

@fragment
fn fs_line(i: LVOut) -> @location(0) vec4<f32> {
  return vec4<f32>(i.col, 1.0);
}
`;

function mat4Perspective(fovy, aspect, near, far) {
  const f = 1.0 / Math.tan(fovy * 0.5);
  const nf = 1.0 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / aspect; m[5] = f; m[10] = far * nf; m[11] = -1; m[14] = far * near * nf;
  return m;
}

function mat4LookAt(eye, tgt, up) {
  let zx = eye[0] - tgt[0], zy = eye[1] - tgt[1], zz = eye[2] - tgt[2];
  let zl = Math.hypot(zx, zy, zz) || 1; zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  let xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return o;
}

export class MeshOptWebGPU {
  constructor(canvas) {
    this.canvas = canvas;
    this.device = null;
    this.ctx = null;
    this.format = null;
    this.msaaTex = null;
    this.depthTex = null;
    this.meshPipe = null;
    this.wirePipe = null;
    this.linePipe = null;
    this.uniBuf = null;
    this.uniBG = null;
    this.vtxBuf = null;
    this.vtxCap = 0;
    this.vtxCount = 0;
    this.gridBuf = null;
    this.gridCount = 0;
    this.frustBuf = null;
    this.frustCount = 0;
    this.yaw = 0.58;
    this.pitch = 0.34;
    this.dist = 4.25;
  }

  async init() {
    if (!navigator.gpu) throw new Error("WebGPU not supported in this browser");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("No WebGPU adapter found");
    this.device = await adapter.requestDevice();
    this.device.addEventListener("uncapturederror", (e) => console.error("[WebGPU]", e.error));

    this.ctx = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device: this.device, format: this.format, alphaMode: "opaque" });

    const meshMod = this.device.createShaderModule({ code: WGSL_MESH });
    const lineMod = this.device.createShaderModule({ code: WGSL_LINES });
    for (const [label, mod] of [["mesh", meshMod], ["lines", lineMod]]) {
      const info = await mod.getCompilationInfo();
      for (const m of info.messages) {
        if (m.type === "error") throw new Error(`WGSL(${label}): ${m.message}`);
      }
    }

    this.uniBuf = this.device.createBuffer({
      size: 96,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const bgl = this.device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
    });
    this.uniBG = this.device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: this.uniBuf } }] });
    const pl = this.device.createPipelineLayout({ bindGroupLayouts: [bgl] });

    const meshVBL = [{
      arrayStride: 40,
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" },
        { shaderLocation: 1, offset: 12, format: "float32x3" },
        { shaderLocation: 2, offset: 24, format: "float32x3" },
        { shaderLocation: 3, offset: 36, format: "float32" },
      ],
    }];

    this.meshPipe = this.device.createRenderPipeline({
      layout: pl,
      vertex: { module: meshMod, entryPoint: "vs_main", buffers: meshVBL },
      fragment: { module: meshMod, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: 4 },
    });

    this.wirePipe = this.device.createRenderPipeline({
      layout: pl,
      vertex: { module: meshMod, entryPoint: "vs_main", buffers: meshVBL },
      fragment: { module: meshMod, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: { count: 4 },
    });

    this.linePipe = this.device.createRenderPipeline({
      layout: pl,
      vertex: {
        module: lineMod,
        entryPoint: "vs_line",
        buffers: [{
          arrayStride: 24,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
          ],
        }],
      },
      fragment: { module: lineMod, entryPoint: "fs_line", targets: [{ format: this.format }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: { count: 4 },
    });

    this._buildFloorGrid();
    this.frustBuf = this.device.createBuffer({
      size: 64 * 2 * 24,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.resize();
  }

  _buildFloorGrid() {
    const pts = [];
    const y = -1.55;
    const n = 10;
    const step = 0.55;
    const lim = n * step;
    for (let i = -n; i <= n; i++) {
      const c = i === 0 ? [0.20, 0.34, 0.52] : [0.11, 0.16, 0.25];
      const p = i * step;
      pts.push(p, y, -lim, ...c, p, y, lim, ...c);
      pts.push(-lim, y, p, ...c, lim, y, p, ...c);
    }
    const arr = new Float32Array(pts);
    this.gridCount = arr.length / 6;
    this.gridBuf = this.device.createBuffer({ size: arr.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.gridBuf, 0, arr);
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width === w && this.canvas.height === h && this.msaaTex) return;
    this.canvas.width = w;
    this.canvas.height = h;
    this.msaaTex?.destroy();
    this.depthTex?.destroy();
    this.msaaTex = this.device.createTexture({
      size: [w, h], sampleCount: 4, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthTex = this.device.createTexture({
      size: [w, h], sampleCount: 4, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  uploadMesh(f32Verts, vertCount, f32Lines, lineCount) {
    const bytes = vertCount * 40;
    if (!this.vtxBuf || bytes > this.vtxCap) {
      this.vtxBuf?.destroy();
      this.vtxCap = Math.max(bytes, 4096 * 40);
      this.vtxBuf = this.device.createBuffer({
        size: this.vtxCap, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
    }
    if (vertCount > 0) {
      this.device.queue.writeBuffer(this.vtxBuf, 0, f32Verts.buffer, f32Verts.byteOffset, bytes);
    }
    this.vtxCount = vertCount;

    if (lineCount > 0) {
      const ld = new Float32Array(lineCount * 2 * 6);
      for (let i = 0; i < lineCount; i++) {
        const s = i * 6;
        const d = i * 12;
        const isSight = i === lineCount - 1;
        const r = isSight ? 0.98 : 0.22;
        const g = isSight ? 0.78 : 0.88;
        const b = isSight ? 0.26 : 1.0;
        ld[d + 0] = f32Lines[s + 0]; ld[d + 1] = f32Lines[s + 1]; ld[d + 2] = f32Lines[s + 2];
        ld[d + 3] = r; ld[d + 4] = g; ld[d + 5] = b;
        ld[d + 6] = f32Lines[s + 3]; ld[d + 7] = f32Lines[s + 4]; ld[d + 8] = f32Lines[s + 5];
        ld[d + 9] = r; ld[d + 10] = g; ld[d + 11] = b;
      }
      this.device.queue.writeBuffer(this.frustBuf, 0, ld);
    }
    this.frustCount = lineCount * 2;
  }

  render(opts) {
    this.resize();
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const eye = [this.dist * cp * Math.sin(this.yaw), this.dist * sp, this.dist * cp * Math.cos(this.yaw)];
    const proj = mat4Perspective(0.76, aspect, 0.08, 80.0);
    const view = mat4LookAt(eye, [0, 0, 0], [0, 1, 0]);
    const mvp = mat4Mul(proj, view);

    const uni = new Float32Array(24);
    uni.set(mvp, 0);
    uni[16] = eye[0]; uni[17] = eye[1]; uni[18] = eye[2]; uni[19] = 1.0;
    uni[20] = opts.vizMode;
    uni[21] = opts.wireframe ? 1.0 : 0.0;
    uni[22] = opts.time;
    uni[23] = opts.hideCulled ? 1.0 : 0.0;
    this.device.queue.writeBuffer(this.uniBuf, 0, uni);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.msaaTex.createView(),
        resolveTarget: this.ctx.getCurrentTexture().createView(),
        clearValue: { r: 0.032, g: 0.048, b: 0.082, a: 1.0 },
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

    // 1. Studio ground grid
    pass.setPipeline(this.linePipe);
    pass.setBindGroup(0, this.uniBG);
    pass.setVertexBuffer(0, this.gridBuf);
    pass.draw(this.gridCount);

    // 2. Active mesh
    if (this.vtxCount > 0 && this.vtxBuf) {
      pass.setPipeline(opts.wireframe ? this.wirePipe : this.meshPipe);
      pass.setBindGroup(0, this.uniBG);
      pass.setVertexBuffer(0, this.vtxBuf);
      pass.draw(this.vtxCount);
    }

    // 3. Virtual camera frustum lines (visible in Cone-Culling & Overdraw modes or when toggled)
    if (opts.showFrustum && this.frustCount > 0) {
      pass.setPipeline(this.linePipe);
      pass.setBindGroup(0, this.uniBG);
      pass.setVertexBuffer(0, this.frustBuf);
      pass.draw(this.frustCount);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
