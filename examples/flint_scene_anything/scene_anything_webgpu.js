// Flint Scene-Anything — Zero-Framework WebGPU 4× MSAA Editable True-Scale Room Renderer

const WGSL_ROOM = /* wgsl */ `
struct Uniforms {
  mvp: mat4x4<f32>,
  cam_pos: vec4<f32>,
  sun_dir: vec4<f32>, // xyz=sun dir, w=exposure
  params: vec4<f32>,  // x=wireframe, y=viz_mode
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) col: vec3<f32>,
  @location(3) mat: f32,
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
  let L1 = normalize(u.sun_dir.xyz);
  let L2 = normalize(vec3<f32>(-L1.x, 1.8, -L1.z));
  let H1 = normalize(L1 + V);

  let ndl1 = max(dot(N, L1), 0.0);
  let ndl2 = max(dot(N, L2), 0.0);
  let ndv = max(dot(N, V), 0.0);
  let spec = pow(max(dot(N, H1), 0.0), mix(18.0, 92.0, i.mat));
  let fres = pow(1.0 - ndv, 3.0);

  // Subtle procedural 30cm architectural tile grid on floor (y < 0.07)
  var base = i.col;
  if (i.wpos.y < 0.075 && abs(N.y) > 0.8) {
    let gx = abs(fract(i.wpos.x / 0.30 + 0.5) - 0.5);
    let gz = abs(fract(i.wpos.z / 0.30 + 0.5) - 0.5);
    let grout = select(1.0, 0.82, gx > 0.475 || gz > 0.475);
    base = base * grout;
  }

  let hemi = mix(vec3<f32>(0.14, 0.16, 0.22), vec3<f32>(0.38, 0.42, 0.50), N.y * 0.5 + 0.5);
  var lit = base * (hemi + vec3<f32>(0.98, 0.92, 0.82) * ndl1 * 0.95 + vec3<f32>(0.42, 0.56, 0.78) * ndl2 * 0.45);
  lit = lit + vec3<f32>(0.95, 0.95, 0.98) * spec * (0.14 + i.mat * 0.65) + vec3<f32>(0.25, 0.65, 0.95) * fres * 0.12;
  lit = lit * u.sun_dir.w;

  let mapped = (lit * (2.51 * lit + vec3<f32>(0.03))) / (lit * (2.43 * lit + vec3<f32>(0.59)) + vec3<f32>(0.14));
  let gamma = pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(gamma, 1.0);
}
`;

const WGSL_LINES = /* wgsl */ `
struct Uniforms { mvp: mat4x4<f32>, cam_pos: vec4<f32>, sun_dir: vec4<f32>, params: vec4<f32> };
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

export class SceneAnythingWebGPU {
  constructor(canvas) {
    this.canvas = canvas;
    this.device = null; this.ctx = null; this.format = null;
    this.msaaTex = null; this.depthTex = null;
    this.roomPipe = null; this.wirePipe = null; this.linePipe = null;
    this.uniBuf = null; this.uniBG = null;
    this.vtxBuf = null; this.vtxCap = 0; this.vtxCount = 0;
    this.lineBuf = null; this.lineCount = 0;
    this.yaw = 0.68; this.pitch = 0.42; this.dist = 6.2;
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

    const rMod = this.device.createShaderModule({ code: WGSL_ROOM });
    const lMod = this.device.createShaderModule({ code: WGSL_LINES });
    for (const [n, m] of [["room", rMod], ["lines", lMod]]) {
      const info = await m.getCompilationInfo();
      for (const msg of info.messages) if (msg.type === "error") throw new Error(`WGSL(${n}): ${msg.message}`);
    }

    this.uniBuf = this.device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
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

    this.roomPipe = this.device.createRenderPipeline({
      layout: pl,
      vertex: { module: rMod, entryPoint: "vs_main", buffers: vbl },
      fragment: { module: rMod, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: 4 },
    });
    this.wirePipe = this.device.createRenderPipeline({
      layout: pl,
      vertex: { module: rMod, entryPoint: "vs_main", buffers: vbl },
      fragment: { module: rMod, entryPoint: "fs_main", targets: [{ format: this.format }] },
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

    this.lineBuf = this.device.createBuffer({ size: 256 * 2 * 24, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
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

  upload(vF32, vCount, lF32, lCount) {
    const bytes = vCount * 40;
    if (!this.vtxBuf || bytes > this.vtxCap) {
      this.vtxBuf?.destroy();
      this.vtxCap = Math.max(bytes, 4096 * 40);
      this.vtxBuf = this.device.createBuffer({ size: this.vtxCap, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    }
    if (vCount > 0) this.device.queue.writeBuffer(this.vtxBuf, 0, vF32.buffer, vF32.byteOffset, bytes);
    this.vtxCount = vCount;

    if (lCount > 0) {
      const ld = new Float32Array(lCount * 12);
      for (let i = 0; i < lCount; i++) {
        const s = i * 9, d = i * 12;
        ld[d + 0] = lF32[s + 0]; ld[d + 1] = lF32[s + 1]; ld[d + 2] = lF32[s + 2];
        ld[d + 3] = lF32[s + 6]; ld[d + 4] = lF32[s + 7]; ld[d + 5] = lF32[s + 8];
        ld[d + 6] = lF32[s + 3]; ld[d + 7] = lF32[s + 4]; ld[d + 8] = lF32[s + 5];
        ld[d + 9] = lF32[s + 6]; ld[d + 10] = lF32[s + 7]; ld[d + 11] = lF32[s + 8];
      }
      this.device.queue.writeBuffer(this.lineBuf, 0, ld);
    }
    this.lineCount = lCount * 2;
  }

  render(opts) {
    this.resize();
    const asp = this.canvas.width / Math.max(1, this.canvas.height);
    let eye, tgt;
    if (opts.rideCam && opts.camPose) {
      eye = [opts.camPose[0], opts.camPose[1], opts.camPose[2]];
      tgt = [opts.camPose[3], opts.camPose[4], opts.camPose[5]];
    } else {
      const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      eye = [this.dist * cp * Math.sin(this.yaw), this.dist * sp + 1.0, this.dist * cp * Math.cos(this.yaw)];
      tgt = [0, 0.9, -0.35];
    }
    const mvp = mat4Mul(mat4Persp(0.76, asp, 0.08, 80.0), mat4Look(eye, tgt, [0, 1, 0]));

    const sunRad = (opts.sunDeg * Math.PI) / 180.0;
    const uni = new Float32Array(28);
    uni.set(mvp, 0);
    uni[16] = eye[0]; uni[17] = eye[1]; uni[18] = eye[2]; uni[19] = 1.0;
    uni[20] = Math.cos(sunRad) * 3.0; uni[21] = 3.8; uni[22] = Math.sin(sunRad) * 3.0; uni[23] = opts.exposure;
    uni[24] = opts.wireframe ? 1.0 : 0.0;
    uni[25] = opts.vizMode;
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

    if (this.vtxCount > 0 && this.vtxBuf) {
      pass.setPipeline(opts.wireframe ? this.wirePipe : this.roomPipe);
      pass.setBindGroup(0, this.uniBG);
      pass.setVertexBuffer(0, this.vtxBuf);
      pass.draw(this.vtxCount);
    }

    if (opts.showGuides && this.lineCount > 0) {
      pass.setPipeline(this.linePipe);
      pass.setBindGroup(0, this.uniBG);
      pass.setVertexBuffer(0, this.lineBuf);
      pass.draw(this.lineCount);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
