// Flint Taper — Zero-Dependency WebGPU 4x MSAA + Automatic WebGL2 Fallback Industrial Design Renderer

const SOLID_WGSL = `
struct Uniforms {
  mvp: mat4x4<f32>,
  camPos: vec4<f32>,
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
  o.wPos = v.pos; o.wNrm = v.nrm; o.col = v.col; o.mat = v.mat;
  return o;
}
@fragment
fn fs_main(f: VOut) -> @location(0) vec4<f32> {
  let N = normalize(f.wNrm);
  let V = normalize(u.camPos.xyz - f.wPos);
  let albedo = pow(max(f.col, vec3<f32>(0.0)), vec3<f32>(2.2));
  let met = clamp(f.mat.x, 0.0, 1.0);
  let rough = clamp(f.mat.y, 0.08, 0.95);
  let L1 = normalize(vec3<f32>(0.55, 0.88, 0.62));
  let L2 = normalize(vec3<f32>(-0.72, 0.42, -0.58));
  let shin = mix(96.0, 12.0, rough);
  let ndl1 = max(dot(N, L1), 0.0);
  let ndl2 = max(dot(N, L2), 0.0);
  let spec1 = pow(max(dot(N, normalize(L1 + V)), 0.0), shin) * (0.35 + 0.65 * met);
  let spec2 = pow(max(dot(N, normalize(L2 + V)), 0.0), shin * 0.6) * 0.14;
  let hemi = mix(vec3<f32>(0.09, 0.11, 0.15), vec3<f32>(0.26, 0.28, 0.32), N.y * 0.5 + 0.5);
  let diff = albedo * (hemi + vec3<f32>(1.04, 1.00, 0.95) * ndl1 * 1.08 + vec3<f32>(0.42, 0.62, 0.92) * ndl2 * 0.34);
  let specCol = mix(vec3<f32>(1.0), albedo, met);
  var col = diff * (1.0 - 0.30 * met) + specCol * (spec1 + spec2);
  let rim = pow(1.0 - max(dot(N, V), 0.0), 3.6) * 0.12;
  col += vec3<f32>(0.40, 0.72, 1.0) * rim * (0.35 + 0.65 * max(albedo.r, max(albedo.g, albedo.b)));
  col = col / (col + vec3<f32>(0.76));
  col = pow(max(col, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(col, 1.0);
}
`;

const LINE_WGSL = `
struct Uniforms { mvp: mat4x4<f32>, camPos: vec4<f32> };
@group(0) @binding(0) var<uniform> u: Uniforms;
struct VIn { @location(0) pos: vec3<f32>, @location(1) col: vec4<f32> };
struct VOut { @builtin(position) clipPos: vec4<f32>, @location(0) col: vec4<f32> };
@vertex
fn vs_main(v: VIn) -> VOut { var o: VOut; o.clipPos = u.mvp * vec4<f32>(v.pos, 1.0); o.col = v.col; return o; }
@fragment
fn fs_main(f: VOut) -> @location(0) vec4<f32> { return f.col; }
`;

const SOLID_VS_GL = `#version 300 es
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNrm; layout(location=2) in vec3 aCol; layout(location=3) in vec3 aMat;
uniform mat4 uMvp; out vec3 vPos; out vec3 vNrm; out vec3 vCol; out vec3 vMat;
void main() { gl_Position = uMvp * vec4(aPos, 1.0); vPos = aPos; vNrm = aNrm; vCol = aCol; vMat = aMat; }`;

const SOLID_FS_GL = `#version 300 es
precision highp float; uniform vec4 uCamPos;
in vec3 vPos; in vec3 vNrm; in vec3 vCol; in vec3 vMat; out vec4 oCol;
void main() {
  vec3 N = normalize(vNrm); vec3 V = normalize(uCamPos.xyz - vPos);
  vec3 albedo = pow(max(vCol, vec3(0.0)), vec3(2.2));
  float met = clamp(vMat.x, 0.0, 1.0); float rough = clamp(vMat.y, 0.08, 0.95);
  vec3 L1 = normalize(vec3(0.55, 0.88, 0.62)); vec3 L2 = normalize(vec3(-0.72, 0.42, -0.58));
  float shin = mix(96.0, 12.0, rough);
  float ndl1 = max(dot(N, L1), 0.0); float ndl2 = max(dot(N, L2), 0.0);
  float spec1 = pow(max(dot(N, normalize(L1 + V)), 0.0), shin) * (0.35 + 0.65 * met);
  float spec2 = pow(max(dot(N, normalize(L2 + V)), 0.0), shin * 0.6) * 0.14;
  vec3 hemi = mix(vec3(0.09, 0.11, 0.15), vec3(0.26, 0.28, 0.32), N.y * 0.5 + 0.5);
  vec3 diff = albedo * (hemi + vec3(1.04, 1.00, 0.95) * ndl1 * 1.08 + vec3(0.42, 0.62, 0.92) * ndl2 * 0.34);
  vec3 specCol = mix(vec3(1.0), albedo, met);
  vec3 col = diff * (1.0 - 0.30 * met) + specCol * (spec1 + spec2);
  col += vec3(0.40, 0.72, 1.0) * pow(1.0 - max(dot(N, V), 0.0), 3.6) * 0.12 * (0.35 + 0.65 * max(albedo.r, max(albedo.g, albedo.b)));
  col = col / (col + vec3(0.76));
  col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));
  oCol = vec4(col, 1.0);
}`;

const LINE_VS_GL = `#version 300 es
layout(location=0) in vec3 aPos; layout(location=1) in vec4 aCol;
uniform mat4 uMvp; out vec4 vCol;
void main() { gl_Position = uMvp * vec4(aPos, 1.0); vCol = aCol; }`;

const LINE_FS_GL = `#version 300 es
precision highp float; in vec4 vCol; out vec4 oCol;
void main() { oCol = vCol; }`;

function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++)
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  return o;
}

function mat4Persp(fovRad, aspect, near, far, zeroToOne) {
  const f = 1 / Math.tan(fovRad * 0.5);
  const o = new Float32Array(16);
  o[0] = f / aspect; o[5] = f; o[11] = -1;
  if (zeroToOne) { o[10] = far / (near - far); o[14] = (far * near) / (near - far); }
  else { o[10] = (far + near) / (near - far); o[14] = (2 * far * near) / (near - far); }
  return o;
}

function mat4LookAt(eye, tgt, up) {
  let zx = eye[0] - tgt[0], zy = eye[1] - tgt[1], zz = eye[2] - tgt[2];
  let zl = Math.hypot(zx, zy, zz) || 1; zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  let xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  const o = new Float32Array(16);
  o[0] = xx; o[4] = xy; o[8] = xz; o[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  o[1] = yx; o[5] = yy; o[9] = yz; o[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  o[2] = zx; o[6] = zy; o[10] = zz; o[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  o[15] = 1;
  return o;
}

export class TaperRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.backend = "none";
    this.vertCount = 0;
    this.edgeCount = 0;
    this.gridCount = 0;
  }

  async init() {
    if (navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          this.device = await adapter.requestDevice();
          this.ctx = this.canvas.getContext("webgpu");
          this.format = navigator.gpu.getPreferredCanvasFormat();
          this.ctx.configure({ device: this.device, format: this.format, alphaMode: "premultiplied" });
          this._initWebGPU();
          this.backend = "WebGPU 4× MSAA";
          return this.backend;
        }
      } catch (_e) {}
    }
    const gl = this.canvas.getContext("webgl2", { antialias: true, alpha: false });
    if (!gl) throw new Error("No WebGPU or WebGL2 available");
    this.gl = gl;
    this._initWebGL2();
    this.backend = "WebGL2 MSAA";
    return this.backend;
  }

  _initWebGPU() {
    const dev = this.device;
    this.uBuf = dev.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bgl = dev.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
    });
    this.bg = dev.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: this.uBuf } }] });
    const pl = dev.createPipelineLayout({ bindGroupLayouts: [bgl] });

    const sMod = dev.createShaderModule({ code: SOLID_WGSL });
    this.solidPipe = dev.createRenderPipeline({
      layout: pl,
      vertex: {
        module: sMod, entryPoint: "vs_main",
        buffers: [{
          arrayStride: 48,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
            { shaderLocation: 2, offset: 24, format: "float32x3" },
            { shaderLocation: 3, offset: 36, format: "float32x3" },
          ],
        }],
      },
      fragment: { module: sMod, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: 4 },
    });

    const lMod = dev.createShaderModule({ code: LINE_WGSL });
    this.linePipe = dev.createRenderPipeline({
      layout: pl,
      vertex: {
        module: lMod, entryPoint: "vs_main",
        buffers: [{
          arrayStride: 28,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x4" },
          ],
        }],
      },
      fragment: {
        module: lMod, entryPoint: "fs_main",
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
    this._w = 0; this._h = 0;
  }

  _compileGL(vs, fs) {
    const gl = this.gl;
    const mk = (t, s) => {
      const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      return sh;
    };
    const p = gl.createProgram();
    gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  _initWebGL2() {
    const gl = this.gl;
    this.glSolidProg = this._compileGL(SOLID_VS_GL, SOLID_FS_GL);
    this.glLineProg = this._compileGL(LINE_VS_GL, LINE_FS_GL);
    this.glSolidVao = gl.createVertexArray(); this.glSolidVbo = gl.createBuffer();
    gl.bindVertexArray(this.glSolidVao); gl.bindBuffer(gl.ARRAY_BUFFER, this.glSolidVbo);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 48, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 48, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 48, 24);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 48, 36);
    this.glLineVao = gl.createVertexArray(); this.glLineVbo = gl.createBuffer();
    gl.bindVertexArray(this.glLineVao); gl.bindBuffer(gl.ARRAY_BUFFER, this.glLineVbo);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
  }

  upload(vertsSlice, edgesSlice, showEdges) {
    this.vertCount = vertsSlice.length / 12;
    // Build subtle studio grid + optional CAD edges
    const grid = [];
    for (let i = -8; i <= 8; i++) {
      const x = i * 0.04;
      const c = i === 0 ? 0.24 : 0.14;
      const a = i === 0 ? 0.42 : 0.22;
      grid.push(x, -0.0005, -0.32, c, c + 0.06, c + 0.14, a, x, -0.0005, 0.32, c, c + 0.06, c + 0.14, a);
      grid.push(-0.32, -0.0005, x, c, c + 0.06, c + 0.14, a, 0.32, -0.0005, x, c, c + 0.06, c + 0.14, a);
    }
    const combinedLines = new Float32Array(grid.length + (showEdges ? edgesSlice.length : 0));
    combinedLines.set(grid, 0);
    if (showEdges && edgesSlice.length > 0) combinedLines.set(edgesSlice, grid.length);
    this.edgeCount = combinedLines.length / 7;

    if (this.device) {
      if (vertsSlice.byteLength > 0) {
        if (!this.vBuf || this.vBuf.size < vertsSlice.byteLength) {
          if (this.vBuf) this.vBuf.destroy();
          this.vBuf = this.device.createBuffer({ size: Math.max(64, vertsSlice.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
        }
        this.device.queue.writeBuffer(this.vBuf, 0, vertsSlice);
      }
      if (combinedLines.byteLength > 0) {
        if (!this.lBuf || this.lBuf.size < combinedLines.byteLength) {
          if (this.lBuf) this.lBuf.destroy();
          this.lBuf = this.device.createBuffer({ size: Math.max(64, combinedLines.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
        }
        this.device.queue.writeBuffer(this.lBuf, 0, combinedLines);
      }
    } else if (this.gl) {
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.glSolidVbo); gl.bufferData(gl.ARRAY_BUFFER, vertsSlice, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.glLineVbo); gl.bufferData(gl.ARRAY_BUFFER, combinedLines, gl.DYNAMIC_DRAW);
    }
  }

  render(cam) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(2, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const eye = [cam.target[0] + cam.dist * cp * sy, cam.target[1] + cam.dist * sp, cam.target[2] + cam.dist * cp * cy];
    const mvp = mat4Mul(mat4Persp(0.68, w / h, 0.005, 10.0, !!this.device), mat4LookAt(eye, cam.target, [0, 1, 0]));

    if (this.device) {
      if (this._w !== w || this._h !== h) {
        if (this.msaaTex) this.msaaTex.destroy();
        if (this.depthTex) this.depthTex.destroy();
        this.msaaTex = this.device.createTexture({ size: [w, h], sampleCount: 4, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
        this.depthTex = this.device.createTexture({ size: [w, h], sampleCount: 4, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
        this._w = w; this._h = h;
      }
      const u = new Float32Array(20);
      u.set(mvp, 0); u[16] = eye[0]; u[17] = eye[1]; u[18] = eye[2]; u[19] = 1.0;
      this.device.queue.writeBuffer(this.uBuf, 0, u);
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [{
          view: this.msaaTex.createView(), resolveTarget: this.ctx.getCurrentTexture().createView(),
          clearValue: { r: 0.045, g: 0.062, b: 0.095, a: 1.0 }, loadOp: "clear", storeOp: "discard",
        }],
        depthStencilAttachment: { view: this.depthTex.createView(), depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "discard" },
      });
      pass.setBindGroup(0, this.bg);
      if (this.vertCount > 0 && this.vBuf) {
        pass.setPipeline(this.solidPipe); pass.setVertexBuffer(0, this.vBuf); pass.draw(this.vertCount);
      }
      if (this.edgeCount > 0 && this.lBuf) {
        pass.setPipeline(this.linePipe); pass.setVertexBuffer(0, this.lBuf); pass.draw(this.edgeCount);
      }
      pass.end();
      this.device.queue.submit([enc.finish()]);
    } else if (this.gl) {
      const gl = this.gl;
      gl.viewport(0, 0, w, h); gl.clearColor(0.045, 0.062, 0.095, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
      if (this.vertCount > 0) {
        gl.useProgram(this.glSolidProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.glSolidProg, "uMvp"), false, mvp);
        gl.uniform4f(gl.getUniformLocation(this.glSolidProg, "uCamPos"), eye[0], eye[1], eye[2], 1.0);
        gl.bindVertexArray(this.glSolidVao); gl.drawArrays(gl.TRIANGLES, 0, this.vertCount);
      }
      if (this.edgeCount > 0) {
        gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
        gl.useProgram(this.glLineProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.glLineProg, "uMvp"), false, mvp);
        gl.bindVertexArray(this.glLineVao); gl.drawArrays(gl.LINES, 0, this.edgeCount);
        gl.depthMask(true); gl.disable(gl.BLEND);
      }
      gl.bindVertexArray(null);
    }
  }
}
