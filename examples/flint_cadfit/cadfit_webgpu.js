// Flint CADFit — Zero-Dependency WebGPU 4x MSAA Renderer (Recovered PBR B-Rep + Ghost Scan Overlay)

const SOLID_WGSL = `
struct Uniforms {
  mvp: mat4x4<f32>,
  camPos: vec4<f32>,
  params: vec4<f32>, // x = alpha, y = ghostMode
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) col: vec3<f32>,
  @location(3) mat: vec3<f32>, // x=met, y=rough, z=pid
};
struct VOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) wPos: vec3<f32>,
  @location(1) wNrm: vec3<f32>,
  @location(2) col: vec3<f32>,
  @location(3) mat: vec3<f32>,
};

@vertex
fn vs_main(v: VIn) -> VOut {
  var o: VOut;
  o.clipPos = u.mvp * vec4<f32>(v.pos, 1.0);
  o.wPos = v.pos;
  o.wNrm = v.nrm;
  o.col = v.col;
  o.mat = v.mat;
  return o;
}

@fragment
fn fs_main(f: VOut) -> @location(0) vec4<f32> {
  let N = normalize(f.wNrm);
  let V = normalize(u.camPos.xyz - f.wPos);
  if (u.params.y > 0.5) {
    let fres = pow(1.0 - max(dot(N, V), 0.0), 2.1);
    let c = f.col * (0.55 + 0.75 * fres);
    return vec4<f32>(c, clamp(u.params.x * (0.38 + 0.62 * fres), 0.08, 0.75));
  }
  let L1 = normalize(vec3<f32>(0.65, 0.92, 0.58));
  let L2 = normalize(vec3<f32>(-0.70, 0.45, -0.60));
  let H1 = normalize(L1 + V);
  let H2 = normalize(L2 + V);
  let met = f.mat.x;
  let rough = clamp(f.mat.y, 0.08, 0.95);
  let shin = mix(96.0, 14.0, rough);
  let ndl1 = max(dot(N, L1), 0.0);
  let ndl2 = max(dot(N, L2), 0.0);
  let spec1 = pow(max(dot(N, H1), 0.0), shin) * (0.45 + 0.65 * met);
  let spec2 = pow(max(dot(N, H2), 0.0), shin * 0.6) * 0.25;
  let hemi = mix(vec3<f32>(0.10, 0.14, 0.20), vec3<f32>(0.24, 0.30, 0.38), N.y * 0.5 + 0.5);
  let diff = f.col * (hemi + vec3<f32>(0.95, 0.96, 1.0) * ndl1 * 0.85 + vec3<f32>(0.42, 0.66, 0.95) * ndl2 * 0.36);
  let specCol = mix(vec3<f32>(1.0), f.col, met);
  var col = diff * (1.0 - 0.35 * met) + specCol * (spec1 + spec2);
  let rim = pow(1.0 - max(dot(N, V), 0.0), 3.2) * 0.20;
  col += vec3<f32>(0.35, 0.75, 1.0) * rim;
  col = col / (col + vec3<f32>(0.62));
  col = pow(max(col, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(col, 1.0);
}
`;

const LINE_WGSL = `
struct Uniforms {
  mvp: mat4x4<f32>,
  camPos: vec4<f32>,
  params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;
struct VIn { @location(0) pos: vec3<f32>, @location(1) col: vec4<f32> };
struct VOut { @builtin(position) clipPos: vec4<f32>, @location(0) col: vec4<f32> };
@vertex
fn vs_main(v: VIn) -> VOut {
  var o: VOut;
  o.clipPos = u.mvp * vec4<f32>(v.pos, 1.0);
  o.col = v.col;
  return o;
}
@fragment
fn fs_main(f: VOut) -> @location(0) vec4<f32> { return f.col; }
`;

function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return o;
}

function mat4Persp(fovy, aspect, near, far) {
  const f = 1.0 / Math.tan(fovy * 0.5);
  const o = new Float32Array(16);
  o[0] = f / aspect; o[5] = f;
  o[10] = far / (near - far); o[11] = -1;
  o[14] = (near * far) / (near - far);
  return o;
}

function mat4LookAt(eye, tgt) {
  let zx = eye[0] - tgt[0], zy = eye[1] - tgt[1], zz = eye[2] - tgt[2];
  let zl = Math.hypot(zx, zy, zz) || 1; zx /= zl; zy /= zl; zz /= zl;
  // right = normalize(cross(up(0,1,0), z)) = (zz, 0, -zx)
  let xx = zz, xy = 0, xz = -zx;
  let xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xz /= xl;
  // trueUp = cross(z, right)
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

export class CadFitWebGPU {
  constructor(canvas) {
    this.canvas = canvas;
    this.yaw = 0.62;
    this.pitch = 0.46;
    this.dist = 3.85;
    this.turntable = true;
    this.showGhost = true;
    this.showEdges = true;
    this.ghostAlpha = 0.48;
    this.fitVertCount = 0;
    this.tgtVertCount = 0;
    this.edgeVertCount = 0;
    this.gridVertCount = 0;
  }

  async init() {
    if (!navigator.gpu) throw new Error("WebGPU not available");
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("No WebGPU adapter");
    this.device = await adapter.requestDevice();
    this.ctx = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device: this.device, format: this.format, alphaMode: "opaque" });

    this.uSolid = this.device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uGhost = this.device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    const solidMod = this.device.createShaderModule({ code: SOLID_WGSL });
    const lineMod = this.device.createShaderModule({ code: LINE_WGSL });

    const solidLayout = [{
      arrayStride: 48,
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" },
        { shaderLocation: 1, offset: 12, format: "float32x3" },
        { shaderLocation: 2, offset: 24, format: "float32x3" },
        { shaderLocation: 3, offset: 36, format: "float32x3" },
      ],
    }];

    this.pipeSolid = this.device.createRenderPipeline({
      layout: "auto",
      vertex: { module: solidMod, entryPoint: "vs_main", buffers: solidLayout },
      fragment: { module: solidMod, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: 4 },
    });

    this.pipeGhost = this.device.createRenderPipeline({
      layout: "auto",
      vertex: { module: solidMod, entryPoint: "vs_main", buffers: solidLayout },
      fragment: {
        module: solidMod,
        entryPoint: "fs_main",
        targets: [{
          format: this.format,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: { count: 4 },
    });

    this.pipeLine = this.device.createRenderPipeline({
      layout: "auto",
      vertex: {
        module: lineMod,
        entryPoint: "vs_main",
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
        entryPoint: "fs_main",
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
      multisample: { count: 4 },
    });

    this.bgSolid = this.device.createBindGroup({ layout: this.pipeSolid.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.uSolid } }] });
    this.bgGhost = this.device.createBindGroup({ layout: this.pipeGhost.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.uGhost } }] });
    this.bgLine = this.device.createBindGroup({ layout: this.pipeLine.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.uSolid } }] });

    this._buildGrid();
    this._bindOrbit();
    this._ensureTargets();
  }

  _buildGrid() {
    const g = [];
    const ext = 2.4, step = 0.4;
    for (let i = -6; i <= 6; i++) {
      const v = i * step;
      const major = i === 0;
      const c = major ? [0.22, 0.50, 0.78, 0.55] : [0.14, 0.24, 0.38, 0.35];
      g.push(-ext, -0.002, v, ...c, ext, -0.002, v, ...c);
      g.push(v, -0.002, -ext, ...c, v, -0.002, ext, ...c);
    }
    const f = new Float32Array(g);
    this.gridVertCount = f.length / 7;
    this.gridBuf = this.device.createBuffer({ size: f.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.gridBuf, 0, f);
  }

  _bindOrbit() {
    let dragging = false, lx = 0, ly = 0;
    this.canvas.addEventListener("pointerdown", (e) => { dragging = true; lx = e.clientX; ly = e.clientY; this.canvas.setPointerCapture(e.pointerId); });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      this.yaw -= (e.clientX - lx) * 0.007;
      this.pitch = Math.max(-1.1, Math.min(1.45, this.pitch + (e.clientY - ly) * 0.007));
      lx = e.clientX; ly = e.clientY;
    });
    this.canvas.addEventListener("pointerup", () => { dragging = false; });
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.dist = Math.max(1.8, Math.min(8.0, this.dist * (1 + e.deltaY * 0.001)));
    }, { passive: false });
  }

  _ensureTargets() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(2, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width === w && this.canvas.height === h && this.msaaTex) return;
    this.canvas.width = w; this.canvas.height = h;
    this.msaaTex?.destroy(); this.depthTex?.destroy();
    this.msaaTex = this.device.createTexture({ size: [w, h], sampleCount: 4, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.depthTex = this.device.createTexture({ size: [w, h], sampleCount: 4, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
  }

  uploadGeometry(fitVerts, tgtVerts, edgeVerts) {
    this.fitVertCount = (fitVerts.length / 12) | 0;
    this.tgtVertCount = (tgtVerts.length / 12) | 0;
    this.edgeVertCount = (edgeVerts.length / 7) | 0;
    if (fitVerts.byteLength > 0) {
      if (!this.fitBuf || this.fitBuf.size < fitVerts.byteLength) {
        this.fitBuf?.destroy();
        this.fitBuf = this.device.createBuffer({ size: Math.max(1024, fitVerts.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      }
      this.device.queue.writeBuffer(this.fitBuf, 0, fitVerts);
    }
    if (tgtVerts.byteLength > 0) {
      if (!this.tgtBuf || this.tgtBuf.size < tgtVerts.byteLength) {
        this.tgtBuf?.destroy();
        this.tgtBuf = this.device.createBuffer({ size: Math.max(1024, tgtVerts.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      }
      this.device.queue.writeBuffer(this.tgtBuf, 0, tgtVerts);
    }
    if (edgeVerts.byteLength > 0) {
      if (!this.edgeBuf || this.edgeBuf.size < edgeVerts.byteLength) {
        this.edgeBuf?.destroy();
        this.edgeBuf = this.device.createBuffer({ size: Math.max(1024, edgeVerts.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      }
      this.device.queue.writeBuffer(this.edgeBuf, 0, edgeVerts);
    }
  }

  render(dt) {
    this._ensureTargets();
    if (this.turntable) this.yaw += dt * 0.28;
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    const cy = Math.cos(this.pitch) * this.dist;
    const eye = [Math.sin(this.yaw) * cy, Math.sin(this.pitch) * this.dist + 0.48, Math.cos(this.yaw) * cy];
    const mvp = mat4Mul(mat4Persp(0.74, aspect, 0.05, 40.0), mat4LookAt(eye, [0, 0.42, 0]));

    const uS = new Float32Array(24);
    uS.set(mvp, 0); uS.set([eye[0], eye[1], eye[2], 1], 16); uS.set([1.0, 0.0, 0, 0], 20);
    this.device.queue.writeBuffer(this.uSolid, 0, uS);

    const uG = new Float32Array(24);
    uG.set(mvp, 0); uG.set([eye[0], eye[1], eye[2], 1], 16); uG.set([this.ghostAlpha, 1.0, 0, 0], 20);
    this.device.queue.writeBuffer(this.uGhost, 0, uG);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.msaaTex.createView(),
        resolveTarget: this.ctx.getCurrentTexture().createView(),
        clearValue: { r: 0.035, g: 0.058, b: 0.098, a: 1.0 },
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

    pass.setPipeline(this.pipeLine);
    pass.setBindGroup(0, this.bgLine);
    pass.setVertexBuffer(0, this.gridBuf);
    pass.draw(this.gridVertCount);

    if (this.fitVertCount > 0 && this.fitBuf) {
      pass.setPipeline(this.pipeSolid);
      pass.setBindGroup(0, this.bgSolid);
      pass.setVertexBuffer(0, this.fitBuf);
      pass.draw(this.fitVertCount);
    }

    if (this.showEdges && this.edgeVertCount > 0 && this.edgeBuf) {
      pass.setPipeline(this.pipeLine);
      pass.setBindGroup(0, this.bgLine);
      pass.setVertexBuffer(0, this.edgeBuf);
      pass.draw(this.edgeVertCount);
    }

    if (this.showGhost && this.tgtVertCount > 0 && this.tgtBuf) {
      pass.setPipeline(this.pipeGhost);
      pass.setBindGroup(0, this.bgGhost);
      pass.setVertexBuffer(0, this.tgtBuf);
      pass.draw(this.tgtVertCount);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
