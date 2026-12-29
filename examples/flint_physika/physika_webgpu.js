// Flint Physika — Zero-Framework WebGPU 4× MSAA Multi-Physics Renderer (Zero Three.js)

const WGSL_SOLID = /* wgsl */ `
struct Uniforms {
  mvp: mat4x4<f32>,
  cam_pos: vec4<f32>,
  params: vec4<f32>, // x=wireframe, y=time
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) col: vec3<f32>,
  @location(3) mat: f32, // 0=concrete, 1=glass, 2=gold metal, 3=cloth, 4=water
};
struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) col: vec3<f32>,
  @location(3) mat: f32,
};

@vertex fn vs_main(v: VIn) -> VOut {
  var o: VOut;
  o.clip = u.mvp * vec4<f32>(v.pos, 1.0);
  o.wpos = v.pos; o.nrm = v.nrm; o.col = v.col; o.mat = v.mat;
  return o;
}

@fragment fn fs_main(i: VOut) -> @location(0) vec4<f32> {
  if (u.params.x > 0.5) {
    return vec4<f32>(0.24, 0.88, 0.98, 1.0);
  }
  let N = normalize(i.nrm);
  let V = normalize(u.cam_pos.xyz - i.wpos);
  let L1 = normalize(vec3<f32>(3.0, 4.8, 3.2));
  let L2 = normalize(vec3<f32>(-3.2, 2.0, -2.5));
  let H1 = normalize(L1 + V);

  let ndl1 = max(dot(N, L1), 0.0);
  let ndl2 = max(dot(N, L2), 0.0);
  let ndv = max(dot(N, V), 0.0);
  let fres = pow(1.0 - ndv, 3.0);

  var specPow = 28.0;
  var specStr = 0.25;
  var rimStr = 0.16;
  if (i.mat > 0.5 && i.mat < 1.5) { specPow = 96.0; specStr = 0.85; rimStr = 0.45; } // glass
  else if (i.mat > 1.5 && i.mat < 2.5) { specPow = 64.0; specStr = 0.95; rimStr = 0.32; } // gold metal
  else if (i.mat > 2.5 && i.mat < 3.5) { specPow = 12.0; specStr = 0.14; rimStr = 0.30; } // silky cloth
  else if (i.mat > 3.5) { specPow = 110.0; specStr = 0.92; rimStr = 0.48; } // glossy water

  let spec = pow(max(dot(N, H1), 0.0), specPow);
  let hemi = mix(vec3<f32>(0.10, 0.14, 0.22), vec3<f32>(0.32, 0.38, 0.50), N.y * 0.5 + 0.5);
  var lit = i.col * (hemi + vec3<f32>(0.94, 0.91, 0.86) * ndl1 + vec3<f32>(0.36, 0.54, 0.82) * ndl2 * 0.52);
  lit = lit + vec3<f32>(0.92, 0.96, 1.0) * spec * specStr + mix(vec3<f32>(0.30, 0.72, 1.0), i.col, 0.35) * fres * rimStr;

  let mapped = (lit * (2.51 * lit + vec3<f32>(0.03))) / (lit * (2.43 * lit + vec3<f32>(0.59)) + vec3<f32>(0.14));
  let gamma = pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(gamma, 1.0);
}
`;

const WGSL_LINES = /* wgsl */ `
struct Uniforms { mvp: mat4x4<f32>, cam_pos: vec4<f32>, params: vec4<f32> };
@group(0) @binding(0) var<uniform> u: Uniforms;
struct LOut { @builtin(position) clip: vec4<f32>, @location(0) col: vec3<f32> };
@vertex fn vs_l(@location(0) p: vec3<f32>, @location(1) c: vec3<f32>) -> LOut {
  var o: LOut; o.clip = u.mvp * vec4<f32>(p, 1.0); o.col = c; return o;
}
@fragment fn fs_l(i: LOut) -> @location(0) vec4<f32> { return vec4<f32>(i.col, 1.0); }
`;

function mat4Persp(fovy, asp, near, far) {
  const f = 1.0 / Math.tan(fovy * 0.5), nf = 1.0 / (near - far), m = new Float32Array(16);
  m[0] = f / asp; m[5] = f; m[10] = far * nf; m[11] = -1; m[14] = far * near * nf;
  return m;
}
function mat4Look(eye, tgt, up) {
  let zx = eye[0] - tgt[0], zy = eye[1] - tgt[1], zz = eye[2] - tgt[2];
  let zl = Math.hypot(zx, zy, zz) || 1; zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  let xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return new Float32Array([
    xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]), 1,
  ]);
}
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  return o;
}

export class PhysikaWebGPU {
  constructor(canvas) {
    this.canvas = canvas;
    this.device = null; this.ctx = null; this.format = null;
    this.msaaTex = null; this.depthTex = null;
    this.solidPipe = null; this.wirePipe = null; this.linePipe = null;
    this.uniBuf = null; this.uniBG = null;
    this.vtxBuf = null; this.vtxCap = 0; this.vtxCount = 0;
    this.gridBuf = null; this.gridCount = 0;
    this.tankBuf = null; this.tankCount = 0;
    this.yaw = 0.62; this.pitch = 0.36; this.dist = 5.6;
  }

  async init() {
    if (!navigator.gpu) throw new Error("WebGPU not supported");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("No WebGPU adapter");
    this.device = await adapter.requestDevice();
    this.device.addEventListener("uncapturederror", (e) => console.error("[WebGPU]", e.error));

    this.ctx = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device: this.device, format: this.format, alphaMode: "opaque" });

    const sMod = this.device.createShaderModule({ code: WGSL_SOLID });
    const lMod = this.device.createShaderModule({ code: WGSL_LINES });
    for (const [n, m] of [["solid", sMod], ["lines", lMod]]) {
      const info = await m.getCompilationInfo();
      for (const msg of info.messages) if (msg.type === "error") throw new Error(`WGSL(${n}): ${msg.message}`);
    }

    this.uniBuf = this.device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bgl = this.device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
    });
    this.uniBG = this.device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: this.uniBuf } }] });
    const pl = this.device.createPipelineLayout({ bindGroupLayouts: [bgl] });

    const vbl = [{
      arrayStride: 40,
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" },
        { shaderLocation: 1, offset: 12, format: "float32x3" },
        { shaderLocation: 2, offset: 24, format: "float32x3" },
        { shaderLocation: 3, offset: 36, format: "float32" },
      ],
    }];

    this.solidPipe = this.device.createRenderPipeline({
      layout: pl,
      vertex: { module: sMod, entryPoint: "vs_main", buffers: vbl },
      fragment: { module: sMod, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: 4 },
    });
    this.wirePipe = this.device.createRenderPipeline({
      layout: pl,
      vertex: { module: sMod, entryPoint: "vs_main", buffers: vbl },
      fragment: { module: sMod, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: { count: 4 },
    });
    this.linePipe = this.device.createRenderPipeline({
      layout: pl,
      vertex: {
        module: lMod, entryPoint: "vs_l",
        buffers: [{ arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" }] }],
      },
      fragment: { module: lMod, entryPoint: "fs_l", targets: [{ format: this.format }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: { count: 4 },
    });

    const pts = [];
    const n = 10, st = 0.55, lim = n * st;
    for (let i = -n; i <= n; i++) {
      const c = i === 0 ? [0.18, 0.34, 0.52] : [0.09, 0.14, 0.22];
      const p = i * st;
      pts.push(p, 0, -lim, ...c, p, 0, lim, ...c, -lim, 0, p, ...c, lim, 0, p, ...c);
    }
    const gArr = new Float32Array(pts);
    this.gridCount = gArr.length / 6;
    this.gridBuf = this.device.createBuffer({ size: gArr.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.gridBuf, 0, gArr);
    this.tankBuf = this.device.createBuffer({ size: 64 * 2 * 24, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.resize();
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width === w && this.canvas.height === h && this.msaaTex) return;
    this.canvas.width = w; this.canvas.height = h;
    this.msaaTex?.destroy(); this.depthTex?.destroy();
    this.msaaTex = this.device.createTexture({ size: [w, h], sampleCount: 4, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.depthTex = this.device.createTexture({ size: [w, h], sampleCount: 4, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
  }

  upload(f32Verts, count, f32Lines, lineCount) {
    const bytes = count * 40;
    if (!this.vtxBuf || bytes > this.vtxCap) {
      this.vtxBuf?.destroy();
      this.vtxCap = Math.max(bytes, 4096 * 40);
      this.vtxBuf = this.device.createBuffer({ size: this.vtxCap, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    }
    if (count > 0) this.device.queue.writeBuffer(this.vtxBuf, 0, f32Verts.buffer, f32Verts.byteOffset, bytes);
    this.vtxCount = count;

    if (lineCount > 0) {
      const ld = new Float32Array(lineCount * 12);
      for (let i = 0; i < lineCount; i++) {
        const s = i * 6, d = i * 12;
        ld[d + 0] = f32Lines[s]; ld[d + 1] = f32Lines[s + 1]; ld[d + 2] = f32Lines[s + 2];
        ld[d + 3] = 0.22; ld[d + 4] = 0.78; ld[d + 5] = 0.96;
        ld[d + 6] = f32Lines[s + 3]; ld[d + 7] = f32Lines[s + 4]; ld[d + 8] = f32Lines[s + 5];
        ld[d + 9] = 0.22; ld[d + 10] = 0.78; ld[d + 11] = 0.96;
      }
      this.device.queue.writeBuffer(this.tankBuf, 0, ld);
    }
    this.tankCount = lineCount * 2;
  }

  render(opts) {
    this.resize();
    const asp = this.canvas.width / Math.max(1, this.canvas.height);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const eye = [this.dist * cp * Math.sin(this.yaw), this.dist * sp + 0.9, this.dist * cp * Math.cos(this.yaw)];
    const mvp = mat4Mul(mat4Persp(0.72, asp, 0.08, 80.0), mat4Look(eye, [0, 0.85, 0], [0, 1, 0]));

    const uni = new Float32Array(24);
    uni.set(mvp, 0);
    uni[16] = eye[0]; uni[17] = eye[1]; uni[18] = eye[2]; uni[19] = 1.0;
    uni[20] = opts.wireframe ? 1.0 : 0.0;
    uni[21] = opts.time;
    this.device.queue.writeBuffer(this.uniBuf, 0, uni);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.msaaTex.createView(),
        resolveTarget: this.ctx.getCurrentTexture().createView(),
        clearValue: { r: 0.032, g: 0.048, b: 0.082, a: 1.0 },
        loadOp: "clear", storeOp: "discard",
      }],
      depthStencilAttachment: {
        view: this.depthTex.createView(),
        depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "discard",
      },
    });
    pass.setPipeline(this.linePipe);
    pass.setBindGroup(0, this.uniBG);
    pass.setVertexBuffer(0, this.gridBuf);
    pass.draw(this.gridCount);

    if (this.vtxCount > 0 && this.vtxBuf) {
      pass.setPipeline(opts.wireframe ? this.wirePipe : this.solidPipe);
      pass.setBindGroup(0, this.uniBG);
      pass.setVertexBuffer(0, this.vtxBuf);
      pass.draw(this.vtxCount);
    }

    if (this.tankCount > 0) {
      pass.setPipeline(this.linePipe);
      pass.setBindGroup(0, this.uniBG);
      pass.setVertexBuffer(0, this.tankBuf);
      pass.draw(this.tankCount);
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
