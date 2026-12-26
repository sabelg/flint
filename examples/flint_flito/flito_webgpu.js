// Flint FLiTo — Zero-Framework Dual-Pipeline WebGPU 4× MSAA Renderer (3DGS Splats + SDF PBR Mesh)

const WGSL_MESH = /* wgsl */ `
struct Uniforms {
  mvp: mat4x4<f32>,
  cam_pos: vec4<f32>,
  cam_right: vec4<f32>,
  cam_up: vec4<f32>,
  params: vec4<f32>, // x=split_ndc_x, y=split_mode (0=full, 1=mesh_right, 2=splat_left), z=wireframe, w=time
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) col: vec3<f32>,
  @location(3) metal: f32,
};
struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) col: vec3<f32>,
  @location(3) metal: f32,
  @location(4) ndc_x: f32,
};

@vertex fn vs_mesh(v: VIn) -> VOut {
  var o: VOut;
  let c = u.mvp * vec4<f32>(v.pos, 1.0);
  o.clip = c;
  o.wpos = v.pos; o.nrm = v.nrm; o.col = v.col; o.metal = v.metal;
  o.ndc_x = c.x / max(abs(c.w), 0.0001);
  return o;
}

@fragment fn fs_mesh(i: VOut) -> @location(0) vec4<f32> {
  if (u.params.y > 0.5 && i.ndc_x < u.params.x) {
    discard;
  }
  if (u.params.z > 0.5) {
    return vec4<f32>(0.24, 0.88, 0.98, 1.0);
  }
  let N = normalize(i.nrm);
  let V = normalize(u.cam_pos.xyz - i.wpos);
  let L1 = normalize(vec3<f32>(2.8, 4.2, 3.0));
  let L2 = normalize(vec3<f32>(-3.0, 1.8, -2.4));
  let H1 = normalize(L1 + V);

  let ndl1 = max(dot(N, L1), 0.0);
  let ndl2 = max(dot(N, L2), 0.0);
  let ndv = max(dot(N, V), 0.0);
  let fres = pow(1.0 - ndv, 3.0);

  let specPow = mix(24.0, 110.0, i.metal);
  let specStr = mix(0.28, 0.95, i.metal);
  let spec = pow(max(dot(N, H1), 0.0), specPow);

  let hemi = mix(vec3<f32>(0.10, 0.14, 0.22), vec3<f32>(0.34, 0.40, 0.52), N.y * 0.5 + 0.5);
  let specCol = mix(vec3<f32>(0.92, 0.96, 1.0), i.col, i.metal * 0.6);
  var lit = i.col * (hemi + vec3<f32>(0.94, 0.91, 0.86) * ndl1 + vec3<f32>(0.36, 0.54, 0.84) * ndl2 * 0.55);
  lit = lit + specCol * spec * specStr + mix(vec3<f32>(0.30, 0.72, 1.0), i.col, 0.4) * fres * (0.20 + i.metal * 0.35);

  let mapped = (lit * (2.51 * lit + vec3<f32>(0.03))) / (lit * (2.43 * lit + vec3<f32>(0.59)) + vec3<f32>(0.14));
  let gamma = pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(gamma, 1.0);
}
`;

const WGSL_SPLAT = /* wgsl */ `
struct Uniforms {
  mvp: mat4x4<f32>,
  cam_pos: vec4<f32>,
  cam_right: vec4<f32>,
  cam_up: vec4<f32>,
  params: vec4<f32>, // x=split_ndc_x, y=split_mode, z=is_token, w=time
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct SIn {
  @location(0) corner: vec2<f32>,
  @location(1) pos: vec3<f32>,
  @location(2) nrm: vec3<f32>,
  @location(3) col: vec3<f32>,
  @location(4) rad: f32,
};
struct SOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) col: vec3<f32>,
  @location(2) ndc_x: f32,
};

@vertex fn vs_splat(v: SIn) -> SOut {
  var o: SOut;
  let wpos = v.pos + (u.cam_right.xyz * v.corner.x + u.cam_up.xyz * v.corner.y) * v.rad;
  let c = u.mvp * vec4<f32>(wpos, 1.0);
  o.clip = c;
  o.uv = v.corner;
  o.ndc_x = c.x / max(abs(c.w), 0.0001);

  // View-dependent Surface Light Field SH specular sheen!
  let N = normalize(v.nrm);
  let V = normalize(u.cam_pos.xyz - v.pos);
  let L = normalize(vec3<f32>(2.8, 4.2, 3.0));
  let H = normalize(L + V);
  let ndl = max(dot(N, L), 0.0);
  let spec = pow(max(dot(N, H), 0.0), 48.0);
  let fres = pow(1.0 - max(dot(N, V), 0.0), 2.6);
  var lit = v.col * (0.34 + 0.72 * ndl) + vec3<f32>(0.85, 0.94, 1.0) * (spec * 0.55 + fres * 0.34);
  if (u.params.z > 0.5) {
    lit = v.col * (0.95 + 0.25 * sin(u.params.w * 3.0 + v.pos.y * 4.0));
  }
  o.col = clamp(lit, vec3<f32>(0.0), vec3<f32>(1.2));
  return o;
}

@fragment fn fs_splat(i: SOut) -> @location(0) vec4<f32> {
  if (u.params.y > 0.5 && i.ndc_x > u.params.x) {
    discard;
  }
  let r2 = dot(i.uv, i.uv);
  if (r2 > 1.0) { discard; }
  let g = exp(-3.4 * r2);
  let core = i.col * (0.85 + 0.30 * g);
  let gamma = pow(clamp(core, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(gamma, clamp(g * 1.15, 0.0, 0.96));
}
`;

const WGSL_GRID = /* wgsl */ `
struct Uniforms { mvp: mat4x4<f32>, cam_pos: vec4<f32>, cam_right: vec4<f32>, cam_up: vec4<f32>, params: vec4<f32> };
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
  return {
    mat: new Float32Array([
      xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]), 1,
    ]),
    right: [xx, xy, xz],
    up: [yx, yy, yz],
  };
}
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  return o;
}

export class FlitoWebGPU {
  constructor(canvas) {
    this.canvas = canvas;
    this.device = null; this.ctx = null; this.format = null;
    this.msaaTex = null; this.depthTex = null;
    this.meshPipe = null; this.wirePipe = null; this.splatPipe = null; this.gridPipe = null;
    this.uniBuf = null; this.uniBG = null;
    this.meshBuf = null; this.meshCap = 0; this.meshCount = 0;
    this.splatBuf = null; this.splatCap = 0; this.splatCount = 0;
    this.tokBuf = null; this.tokCount = 0;
    this.quadBuf = null; this.gridBuf = null; this.gridCount = 0;
    this.yaw = 0.56; this.pitch = 0.28; this.dist = 3.85;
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

    const mMod = this.device.createShaderModule({ code: WGSL_MESH });
    const sMod = this.device.createShaderModule({ code: WGSL_SPLAT });
    const gMod = this.device.createShaderModule({ code: WGSL_GRID });
    for (const [n, m] of [["mesh", mMod], ["splat", sMod], ["grid", gMod]]) {
      const info = await m.getCompilationInfo();
      for (const msg of info.messages) if (msg.type === "error") throw new Error(`WGSL(${n}): ${msg.message}`);
    }

    this.uniBuf = this.device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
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
      vertex: { module: mMod, entryPoint: "vs_mesh", buffers: meshVBL },
      fragment: { module: mMod, entryPoint: "fs_mesh", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: 4 },
    });
    this.wirePipe = this.device.createRenderPipeline({
      layout: pl,
      vertex: { module: mMod, entryPoint: "vs_mesh", buffers: meshVBL },
      fragment: { module: mMod, entryPoint: "fs_mesh", targets: [{ format: this.format }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: { count: 4 },
    });

    this.splatPipe = this.device.createRenderPipeline({
      layout: pl,
      vertex: {
        module: sMod,
        entryPoint: "vs_splat",
        buffers: [
          { arrayStride: 8, stepMode: "vertex", attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }] },
          {
            arrayStride: 40, stepMode: "instance",
            attributes: [
              { shaderLocation: 1, offset: 0, format: "float32x3" },
              { shaderLocation: 2, offset: 12, format: "float32x3" },
              { shaderLocation: 3, offset: 24, format: "float32x3" },
              { shaderLocation: 4, offset: 36, format: "float32" },
            ],
          },
        ],
      },
      fragment: {
        module: sMod, entryPoint: "fs_splat",
        targets: [{
          format: this.format,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: 4 },
    });

    this.gridPipe = this.device.createRenderPipeline({
      layout: pl,
      vertex: {
        module: gMod, entryPoint: "vs_l",
        buffers: [{ arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" }] }],
      },
      fragment: { module: gMod, entryPoint: "fs_l", targets: [{ format: this.format }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: { count: 4 },
    });

    const quad = new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]);
    this.quadBuf = this.device.createBuffer({ size: quad.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.quadBuf, 0, quad);

    const pts = [];
    const y = -1.12, n = 10, st = 0.5, lim = n * st;
    for (let i = -n; i <= n; i++) {
      const c = i === 0 ? [0.18, 0.34, 0.52] : [0.09, 0.14, 0.22];
      const p = i * st;
      pts.push(p, y, -lim, ...c, p, y, lim, ...c, -lim, y, p, ...c, lim, y, p, ...c);
    }
    const gArr = new Float32Array(pts);
    this.gridCount = gArr.length / 6;
    this.gridBuf = this.device.createBuffer({ size: gArr.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.gridBuf, 0, gArr);

    this.tokBuf = this.device.createBuffer({ size: 256 * 40, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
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

  upload(meshF32, meshCnt, splatF32, splatCnt, tokF32, tokCnt) {
    const mBytes = meshCnt * 40;
    if (!this.meshBuf || mBytes > this.meshCap) {
      this.meshBuf?.destroy();
      this.meshCap = Math.max(mBytes, 4096 * 40);
      this.meshBuf = this.device.createBuffer({ size: this.meshCap, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    }
    if (meshCnt > 0) this.device.queue.writeBuffer(this.meshBuf, 0, meshF32.buffer, meshF32.byteOffset, mBytes);
    this.meshCount = meshCnt;

    const sBytes = splatCnt * 40;
    if (!this.splatBuf || sBytes > this.splatCap) {
      this.splatBuf?.destroy();
      this.splatCap = Math.max(sBytes, 2400 * 40);
      this.splatBuf = this.device.createBuffer({ size: this.splatCap, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    }
    if (splatCnt > 0) this.device.queue.writeBuffer(this.splatBuf, 0, splatF32.buffer, splatF32.byteOffset, sBytes);
    this.splatCount = splatCnt;

    if (tokCnt > 0) this.device.queue.writeBuffer(this.tokBuf, 0, tokF32.buffer, tokF32.byteOffset, tokCnt * 40);
    this.tokCount = tokCnt;
  }

  render(opts) {
    this.resize();
    const asp = this.canvas.width / Math.max(1, this.canvas.height);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const eye = [this.dist * cp * Math.sin(this.yaw), this.dist * sp, this.dist * cp * Math.cos(this.yaw)];
    const lk = mat4Look(eye, [0, 0, 0], [0, 1, 0]);
    const mvp = mat4Mul(mat4Persp(0.72, asp, 0.08, 80.0), lk.mat);

    const uni = new Float32Array(32);
    uni.set(mvp, 0);
    uni[16] = eye[0]; uni[17] = eye[1]; uni[18] = eye[2]; uni[19] = 1.0;
    uni[20] = lk.right[0]; uni[21] = lk.right[1]; uni[22] = lk.right[2]; uni[23] = 0.0;
    uni[24] = lk.up[0]; uni[25] = lk.up[1]; uni[26] = lk.up[2]; uni[27] = 0.0;
    uni[28] = opts.splitNdc;
    uni[29] = opts.viewMode === 0 ? 1.0 : 0.0; // Split A/B active!
    uni[30] = (opts.viewMode === 3 || opts.wireframe) ? 1.0 : 0.0;
    uni[31] = opts.time;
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

    pass.setPipeline(this.gridPipe);
    pass.setBindGroup(0, this.uniBG);
    pass.setVertexBuffer(0, this.gridBuf);
    pass.draw(this.gridCount);

    // viewMode: 0=Split A/B (3DGS left | PBR Mesh right), 1=3DGS Only, 2=PBR Mesh Only, 3=Surface Tokens
    if ((opts.viewMode === 0 || opts.viewMode === 2) && this.meshCount > 0 && this.meshBuf) {
      pass.setPipeline(opts.wireframe ? this.wirePipe : this.meshPipe);
      pass.setBindGroup(0, this.uniBG);
      pass.setVertexBuffer(0, this.meshBuf);
      pass.draw(this.meshCount);
    }

    if ((opts.viewMode === 0 || opts.viewMode === 1) && this.splatCount > 0 && this.splatBuf) {
      pass.setPipeline(this.splatPipe);
      pass.setBindGroup(0, this.uniBG);
      pass.setVertexBuffer(0, this.quadBuf);
      pass.setVertexBuffer(1, this.splatBuf);
      pass.draw(6, this.splatCount);
    }

    if (opts.viewMode === 3 && this.tokCount > 0) {
      pass.setPipeline(this.splatPipe);
      pass.setBindGroup(0, this.uniBG);
      pass.setVertexBuffer(0, this.quadBuf);
      pass.setVertexBuffer(1, this.tokBuf);
      pass.draw(6, this.tokCount);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
