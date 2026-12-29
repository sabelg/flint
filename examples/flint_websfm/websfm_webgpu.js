// Flint WebSfM — Strict WebGPU 4x MSAA Textured 3D Mesh, Point Cloud, Camera Frustum & GCP Renderer
// Zero external dependencies (no Three.js / regl / babylon).

const MESH_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj : mat4x4<f32>,
  viewport : vec4<f32>, // width, height, pointSizePx, colorMode (0=RGB, 1=Elevation)
  elevRange : vec4<f32>, // minY, maxY, opacity, pad
};

@group(0) @binding(0) var<uniform> uFrame : FrameUniforms;

struct MeshIn {
  @location(0) worldPos : vec3<f32>,
  @location(1) worldNormal : vec3<f32>,
  @location(2) albedo : vec3<f32>,
};

struct MeshOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) normal : vec3<f32>,
  @location(1) color : vec3<f32>,
  @location(2) worldY : f32,
};

fn hypsometricMesh(tRaw : f32) -> vec3<f32> {
  let t = clamp(tRaw, 0.0, 1.0);
  let r = clamp(0.12 + t * 1.42 - select(0.0, 0.58, t < 0.35), 0.0, 1.0);
  let g = clamp(sin(t * 3.14159265) * 0.86 + 0.14, 0.0, 1.0);
  let b = clamp(0.90 - t * 0.94, 0.0, 1.0);
  return vec3<f32>(r, g, b);
}

@vertex
fn vsMain(in : MeshIn) -> MeshOut {
  var out : MeshOut;
  out.clipPos = uFrame.viewProj * vec4<f32>(in.worldPos, 1.0);
  out.normal = in.worldNormal;
  out.color = in.albedo;
  out.worldY = in.worldPos.y;
  return out;
}

@fragment
fn fsMain(in : MeshOut) -> @location(0) vec4<f32> {
  let n = normalize(in.normal);
  let sunDir = normalize(vec3<f32>(0.54, 0.78, 0.32));
  let fillDir = normalize(vec3<f32>(-0.62, 0.42, -0.66));
  let ndl = max(0.0, dot(n, sunDir));
  let fill = max(0.0, dot(n, fillDir)) * 0.24;
  let hemi = 0.28 + 0.14 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
  let shade = hemi + ndl * 0.66 + fill;

  let span = max(uFrame.elevRange.y - uFrame.elevRange.x, 0.1);
  let normY = (in.worldY - uFrame.elevRange.x) / span;
  let baseCol = select(in.color, hypsometricMesh(normY), uFrame.viewport.w > 0.5);
  let lit = clamp(baseCol * shade, vec3<f32>(0.0), vec3<f32>(1.0));
  return vec4<f32>(lit, 1.0);
}
`;

const SPLAT_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj : mat4x4<f32>,
  viewport : vec4<f32>, // width, height, pointSizePx, colorMode (0=RGB, 1=Elevation)
  elevRange : vec4<f32>, // minY, maxY, opacity, pad
};

@group(0) @binding(0) var<uniform> uFrame : FrameUniforms;

struct VsIn {
  @builtin(vertex_index) vid : u32,
  @location(0) worldPos : vec3<f32>,
  @location(1) ptColor : vec4<f32>,
};

struct VsOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) localUv : vec2<f32>,
  @location(1) color : vec3<f32>,
};

fn hypsometric(tRaw : f32) -> vec3<f32> {
  let t = clamp(tRaw, 0.0, 1.0);
  let r = clamp(0.12 + t * 1.42 - select(0.0, 0.58, t < 0.35), 0.0, 1.0);
  let g = clamp(sin(t * 3.14159265) * 0.86 + 0.14, 0.0, 1.0);
  let b = clamp(0.90 - t * 0.94, 0.0, 1.0);
  return vec3<f32>(r, g, b);
}

@vertex
fn vsMain(in : VsIn) -> VsOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0)
  );
  let corner = corners[in.vid];
  let clip = uFrame.viewProj * vec4<f32>(in.worldPos, 1.0);
  let ndcOffset = vec2<f32>(
    corner.x * (uFrame.viewport.z * 2.0 / max(uFrame.viewport.x, 1.0)),
    corner.y * (uFrame.viewport.z * 2.0 / max(uFrame.viewport.y, 1.0))
  ) * clip.w;

  var out : VsOut;
  out.clipPos = vec4<f32>(clip.xy + ndcOffset, clip.z, clip.w);
  out.localUv = corner;

  let span = max(uFrame.elevRange.y - uFrame.elevRange.x, 0.1);
  let normY = (in.worldPos.y - uFrame.elevRange.x) / span;
  let elevCol = hypsometric(normY);
  let rgbCol = in.ptColor.rgb;
  out.color = select(rgbCol, elevCol, uFrame.viewport.w > 0.5);
  return out;
}

@fragment
fn fsMain(in : VsOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.localUv, in.localUv);
  if (r2 > 1.0) {
    discard;
  }
  // Subtle dome shading on each circular splat for crisp 3D depth perception
  let shade = 0.84 + 0.22 * sqrt(max(0.0, 1.0 - r2));
  let rim = smoothstep(1.0, 0.65, r2);
  let col = min(vec3<f32>(1.0), in.color * shade * (0.90 + 0.10 * rim));
  return vec4<f32>(col, 1.0);
}
`;

const LINE_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj : mat4x4<f32>,
  viewport : vec4<f32>,
  elevRange : vec4<f32>,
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
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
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
    const b0 = b[col * 4 + 0];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    out[col * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

export class WebSfmRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.device = null;
    this.context = null;
    this.format = "bgra8unorm";
    this.sampleCount = 4;

    this.uniformBuffer = null;
    this.bindGroup = null;
    this.meshPipeline = null;
    this.splatPipeline = null;
    this.linePipeline = null;

    this.msaaTex = null;
    this.depthTex = null;
    this.texW = 0;
    this.texH = 0;

    this.pointPosBuffer = null;
    this.pointColBuffer = null;
    this.pointCount = 0;

    this.meshVertexBuffer = null;
    this.meshIndexBuffer = null;
    this.meshIndexCount = 0;
    this.meshVertCount = 0;
    this.meshData = null;

    this.gridBuffer = null;
    this.gridVertCount = 0;

    this.frustumBuffer = null;
    this.frustumVertCount = 0;

    this.gcpBuffer = null;
    this.gcpVertCount = 0;

    // Interactive orbit camera state
    this.yaw = 0.68;
    this.pitch = 0.62;
    this.distance = 32.5;
    this.target = [0.0, 2.2, 0.0];
    this.turntable = true;

    // Display options
    this.renderMode = "mesh"; // "mesh" | "dense" | "sparse"
    this.pointSize = 4.6;
    this.colorMode = 0; // 0 = RGB, 1 = Elevation
    this.showFrustums = true;
    this.showGcps = true;
    this.showGrid = true;
    this.elevMin = -1.0;
    this.elevMax = 5.5;

    this.fps = 0;
    this._frames = 0;
    this._lastFpsTs = performance.now();
    this._lastTs = performance.now();
    this.gpuErrors = [];

    this._initPointerControls();
  }

  async init() {
    if (!navigator.gpu) {
      throw new Error("WebGPU is not supported in this browser.");
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      throw new Error("Unable to acquire a WebGPU adapter.");
    }
    this.device = await adapter.requestDevice();
    this.device.addEventListener("uncapturederror", (ev) => {
      const msg = ev.error ? ev.error.message : String(ev);
      this.gpuErrors.push(msg);
      console.error("[Flint WebSfM WebGPU Error]", msg);
    });

    this.context = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: "opaque",
    });

    this.uniformBuffer = this.device.createBuffer({
      size: 96, // mat4 (64) + vec4 (16) + vec4 (16)
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const bgl = this.device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
      ],
    });

    this.bindGroup = this.device.createBindGroup({
      layout: bgl,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
    });

    const pipeLayout = this.device.createPipelineLayout({ bindGroupLayouts: [bgl] });

    const meshMod = await this._compileModule("mesh", MESH_WGSL);
    const splatMod = await this._compileModule("splat", SPLAT_WGSL);
    const lineMod = await this._compileModule("line", LINE_WGSL);

    this.meshPipeline = this.device.createRenderPipeline({
      layout: pipeLayout,
      vertex: {
        module: meshMod,
        entryPoint: "vsMain",
        buffers: [
          {
            arrayStride: 36, // pos(12) + normal(12) + albedo(12)
            stepMode: "vertex",
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x3" },
              { shaderLocation: 2, offset: 24, format: "float32x3" },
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
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
      multisample: { count: this.sampleCount },
    });

    this.splatPipeline = this.device.createRenderPipeline({
      layout: pipeLayout,
      vertex: {
        module: splatMod,
        entryPoint: "vsMain",
        buffers: [
          {
            arrayStride: 12,
            stepMode: "instance",
            attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }],
          },
          {
            arrayStride: 16,
            stepMode: "instance",
            attributes: [{ shaderLocation: 1, offset: 0, format: "float32x4" }],
          },
        ],
      },
      fragment: {
        module: splatMod,
        entryPoint: "fsMain",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
      multisample: { count: this.sampleCount },
    });

    this.linePipeline = this.device.createRenderPipeline({
      layout: pipeLayout,
      vertex: {
        module: lineMod,
        entryPoint: "vsMain",
        buffers: [
          {
            arrayStride: 28,
            stepMode: "vertex",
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
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: false,
        depthCompare: "less-equal",
      },
      multisample: { count: this.sampleCount },
    });

    this._buildMetricGrid();
    this._ensureSize();
  }

  async _compileModule(label, code) {
    const mod = this.device.createShaderModule({ label, code });
    const info = await mod.getCompilationInfo();
    for (const m of info.messages) {
      if (m.type === "error") {
        const msg = `WGSL(${label}:${m.lineNum}:${m.linePos}): ${m.message}`;
        this.gpuErrors.push(msg);
        console.error(msg);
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
    if (w === this.texW && h === this.texH && this.msaaTex && this.depthTex) {
      return true;
    }
    this.canvas.width = w;
    this.canvas.height = h;
    this.texW = w;
    this.texH = h;

    if (this.msaaTex) this.msaaTex.destroy();
    if (this.depthTex) this.depthTex.destroy();

    this.msaaTex = this.device.createTexture({
      size: [w, h],
      sampleCount: this.sampleCount,
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthTex = this.device.createTexture({
      size: [w, h],
      sampleCount: this.sampleCount,
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    return true;
  }

  _buildMetricGrid() {
    const verts = [];
    const pushSeg = (ax, ay, az, bx, by, bz, r, g, b, a) => {
      verts.push(ax, ay, az, r, g, b, a, bx, by, bz, r, g, b, a);
    };
    const half = 12;
    const y0 = -1.25;
    for (let i = -half; i <= half; i += 2) {
      const major = i === 0 || i % 6 === 0;
      const a = major ? 0.34 : 0.16;
      const c = major ? 0.42 : 0.28;
      pushSeg(i, y0, -half, i, y0, half, c * 0.7, c * 0.9, c * 1.2, a);
      pushSeg(-half, y0, i, half, y0, i, c * 0.7, c * 0.9, c * 1.2, a);
    }
    // RGB world axis triad at origin
    pushSeg(0, y0 + 0.02, 0, 2.4, y0 + 0.02, 0, 0.95, 0.34, 0.34, 0.90);
    pushSeg(0, y0 + 0.02, 0, 0, y0 + 2.42, 0, 0.30, 0.92, 0.56, 0.90);
    pushSeg(0, y0 + 0.02, 0, 0, y0 + 0.02, 2.4, 0.32, 0.68, 0.98, 0.90);

    const data = new Float32Array(verts);
    this.gridBuffer = this.device.createBuffer({
      size: data.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.gridBuffer, 0, data);
    this.gridVertCount = verts.length / 7;
  }

  uploadPointCloud(xyzFloat32, rgbaFloat32, count, minY, maxY) {
    if (!this.device) return;
    this.elevMin = Number.isFinite(minY) ? minY : -1.0;
    this.elevMax = Number.isFinite(maxY) && maxY > this.elevMin + 0.05 ? maxY : this.elevMin + 4.0;
    this.pointCount = Math.max(0, count | 0);
    if (this.pointCount === 0) return;

    const posBytes = this.pointCount * 3 * 4;
    const colBytes = this.pointCount * 4 * 4;

    if (this.pointPosBuffer) this.pointPosBuffer.destroy();
    if (this.pointColBuffer) this.pointColBuffer.destroy();

    this.pointPosBuffer = this.device.createBuffer({
      size: Math.max(16, posBytes),
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.pointColBuffer = this.device.createBuffer({
      size: Math.max(16, colBytes),
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    this.device.queue.writeBuffer(this.pointPosBuffer, 0, xyzFloat32.buffer, xyzFloat32.byteOffset, posBytes);
    this.device.queue.writeBuffer(this.pointColBuffer, 0, rgbaFloat32.buffer, rgbaFloat32.byteOffset, colBytes);
  }

  uploadSurfaceMesh(demH, demCnt, orthoRgba, demN, isUserDataset, minY, maxY) {
    if (!this.device) return;
    this.elevMin = Number.isFinite(minY) ? minY : -1.0;
    this.elevMax = Number.isFinite(maxY) && maxY > this.elevMin + 0.05 ? maxY : this.elevMin + 4.0;

    const halfSpan = isUserDataset ? 10.0 : 9.6;
    const cellM = (halfSpan * 2.0) / Math.max(1, demN - 1);
    const vertCount = demN * demN;
    const interleaved = new Float32Array(vertCount * 9);
    const posArr = new Float32Array(vertCount * 3);
    const nrmArr = new Float32Array(vertCount * 3);
    const colArr = new Float32Array(vertCount * 3);

    for (let gz = 0; gz < demN; gz++) {
      const wz = ((gz / (demN - 1)) * 2.0 - 1.0) * halfSpan;
      for (let gx = 0; gx < demN; gx++) {
        const wx = ((gx / (demN - 1)) * 2.0 - 1.0) * halfSpan;
        const gid = gz * demN + gx;
        const valid = demCnt[gid] > 0;
        const wy = valid ? demH[gid] : this.elevMin;

        const xl = Math.max(0, gx - 1);
        const xr = Math.min(demN - 1, gx + 1);
        const zd = Math.max(0, gz - 1);
        const zu = Math.min(demN - 1, gz + 1);
        const hl = demCnt[gz * demN + xl] > 0 ? demH[gz * demN + xl] : wy;
        const hr = demCnt[gz * demN + xr] > 0 ? demH[gz * demN + xr] : wy;
        const hd = demCnt[zd * demN + gx] > 0 ? demH[zd * demN + gx] : wy;
        const hu = demCnt[zu * demN + gx] > 0 ? demH[zu * demN + gx] : wy;

        const dhx = (hr - hl) / Math.max(1e-4, (xr - xl) * cellM);
        const dhz = (hu - hd) / Math.max(1e-4, (zu - zd) * cellM);
        let nx = -dhx;
        let ny = 1.0;
        let nz = -dhz;
        const nlen = Math.hypot(nx, ny, nz) || 1.0;
        nx /= nlen; ny /= nlen; nz /= nlen;

        const r = orthoRgba[gid * 4 + 0] / 255.0;
        const g = orthoRgba[gid * 4 + 1] / 255.0;
        const b = orthoRgba[gid * 4 + 2] / 255.0;

        const v9 = gid * 9;
        interleaved[v9 + 0] = wx; interleaved[v9 + 1] = wy; interleaved[v9 + 2] = wz;
        interleaved[v9 + 3] = nx; interleaved[v9 + 4] = ny; interleaved[v9 + 5] = nz;
        interleaved[v9 + 6] = r;  interleaved[v9 + 7] = g;  interleaved[v9 + 8] = b;

        const v3 = gid * 3;
        posArr[v3 + 0] = wx; posArr[v3 + 1] = wy; posArr[v3 + 2] = wz;
        nrmArr[v3 + 0] = nx; nrmArr[v3 + 1] = ny; nrmArr[v3 + 2] = nz;
        colArr[v3 + 0] = r;  colArr[v3 + 1] = g;  colArr[v3 + 2] = b;
      }
    }

    const idxList = [];
    for (let gz = 0; gz < demN - 1; gz++) {
      for (let gx = 0; gx < demN - 1; gx++) {
        const i00 = gz * demN + gx;
        const i10 = i00 + 1;
        const i01 = i00 + demN;
        const i11 = i01 + 1;
        if (demCnt[i00] > 0 && demCnt[i10] > 0 && demCnt[i01] > 0 && demCnt[i11] > 0) {
          idxList.push(i00, i01, i10, i10, i01, i11);
        }
      }
    }

    const indices = new Uint32Array(idxList);
    this.meshVertCount = vertCount;
    this.meshIndexCount = indices.length;
    this.meshData = {
      pos: posArr,
      nrm: nrmArr,
      col: colArr,
      indices,
      vertCount,
      triCount: indices.length / 3,
    };

    if (this.meshVertexBuffer) this.meshVertexBuffer.destroy();
    if (this.meshIndexBuffer) this.meshIndexBuffer.destroy();

    this.meshVertexBuffer = this.device.createBuffer({
      size: Math.max(36, interleaved.byteLength),
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.meshVertexBuffer, 0, interleaved);

    this.meshIndexBuffer = this.device.createBuffer({
      size: Math.max(16, indices.byteLength),
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    if (indices.byteLength > 0) {
      this.device.queue.writeBuffer(this.meshIndexBuffer, 0, indices);
    }
  }

  uploadGcpMarkers(gcpXyz, gcpKind, count) {
    if (!this.device) return;
    const verts = [];
    const pushSeg = (a, b, r, g, bl, al) => {
      verts.push(a[0], a[1], a[2], r, g, bl, al, b[0], b[1], b[2], r, g, bl, al);
    };

    for (let i = 0; i < count; i++) {
      const x = gcpXyz[i * 3 + 0];
      const y = gcpXyz[i * 3 + 1];
      const z = gcpXyz[i * 3 + 2];
      const isChk = gcpKind[i] === 1;
      // Gold (#fbbf24) for RTK/GCP Control Stations · Magenta (#f472b6) for Surveyed Checkpoints
      const r = isChk ? 0.96 : 0.99;
      const g = isChk ? 0.45 : 0.78;
      const b = isChk ? 0.72 : 0.16;

      // Ground survey crosshair + vertical plumb mast
      const cr = 0.55;
      pushSeg([x - cr, y + 0.04, z], [x + cr, y + 0.04, z], r, g, b, 0.95);
      pushSeg([x, y + 0.04, z - cr], [x, y + 0.04, z + cr], r, g, b, 0.95);
      const mastTop = y + 1.55;
      pushSeg([x, y + 0.04, z], [x, mastTop, z], r, g, b, 0.95);

      // 3D Octahedral diamond beacon at top of mast
      const dm = 0.42;
      const top = [x, mastTop + dm, z];
      const bot = [x, mastTop - dm, z];
      const e0 = [x + dm, mastTop, z];
      const e1 = [x, mastTop, z + dm];
      const e2 = [x - dm, mastTop, z];
      const e3 = [x, mastTop, z - dm];
      for (const e of [e0, e1, e2, e3]) {
        pushSeg(top, e, r, g, b, 1.0);
        pushSeg(bot, e, r, g, b, 1.0);
      }
      pushSeg(e0, e1, r, g, b, 1.0);
      pushSeg(e1, e2, r, g, b, 1.0);
      pushSeg(e2, e3, r, g, b, 1.0);
      pushSeg(e3, e0, r, g, b, 1.0);
    }

    if (this.gcpBuffer) this.gcpBuffer.destroy();
    if (verts.length === 0) {
      this.gcpVertCount = 0;
      return;
    }
    const data = new Float32Array(verts);
    this.gcpBuffer = this.device.createBuffer({
      size: data.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.gcpBuffer, 0, data);
    this.gcpVertCount = verts.length / 7;
  }

  uploadCameras(camsFloat32, viewCount, activePair = [0, 1]) {
    if (!this.device) return;
    const verts = [];
    const pushSeg = (a, b, r, g, bl, al) => {
      verts.push(a[0], a[1], a[2], r, g, bl, al, b[0], b[1], b[2], r, g, bl, al);
    };

    const centers = [];
    for (let ci = 0; ci < viewCount; ci++) {
      const cb = ci * 8;
      const ox = camsFloat32[cb + 3];
      const oy = camsFloat32[cb + 4];
      const oz = camsFloat32[cb + 5];
      const yaw = camsFloat32[cb + 6];
      const pitch = camsFloat32[cb + 7];
      const sy = Math.sin(yaw);
      const cyw = Math.cos(yaw);
      const sp = Math.sin(pitch);
      const cp = Math.cos(pitch);

      const fwd = [-sy * cp, -sp, -cyw * cp];
      const right = [cyw, 0.0, -sy];
      const up = [-sy * sp, cp, -cyw * sp];

      const apex = [ox, oy, oz];
      centers.push(apex);

      const d = 1.65;
      const hw = 0.667 * d;
      const hh = 0.50 * d;

      const corner = (sx, sySign) => [
        ox + fwd[0] * d + right[0] * sx * hw + up[0] * sySign * hh,
        oy + fwd[1] * d + right[1] * sx * hw + up[1] * sySign * hh,
        oz + fwd[2] * d + right[2] * sx * hw + up[2] * sySign * hh,
      ];

      const c0 = corner(-1, 1);
      const c1 = corner(1, 1);
      const c2 = corner(1, -1);
      const c3 = corner(-1, -1);
      const upTip = [
        ox + fwd[0] * d + up[0] * (hh * 1.42),
        oy + fwd[1] * d + up[1] * (hh * 1.42),
        oz + fwd[2] * d + up[2] * (hh * 1.42),
      ];

      const isHi = ci === activePair[0] || ci === activePair[1];
      const r = isHi ? 0.98 : 0.22;
      const g = isHi ? 0.78 : 0.80;
      const b = isHi ? 0.22 : 0.98;
      const al = isHi ? 0.98 : 0.78;

      pushSeg(apex, c0, r, g, b, al);
      pushSeg(apex, c1, r, g, b, al);
      pushSeg(apex, c2, r, g, b, al);
      pushSeg(apex, c3, r, g, b, al);
      pushSeg(c0, c1, r, g, b, al);
      pushSeg(c1, c2, r, g, b, al);
      pushSeg(c2, c3, r, g, b, al);
      pushSeg(c3, c0, r, g, b, al);
      // Up orientation chevron
      pushSeg(c0, upTip, 0.28, 0.94, 0.64, 0.85);
      pushSeg(c1, upTip, 0.28, 0.94, 0.64, 0.85);
    }

    // Closed orbital drone trajectory connecting calibrated camera centers
    if (centers.length >= 2) {
      for (let i = 0; i < centers.length; i++) {
        const a = centers[i];
        const b = centers[(i + 1) % centers.length];
        pushSeg(a, b, 0.22, 0.88, 0.68, 0.45);
      }
    }

    if (this.frustumBuffer) this.frustumBuffer.destroy();
    if (verts.length === 0) {
      this.frustumVertCount = 0;
      return;
    }
    const data = new Float32Array(verts);
    this.frustumBuffer = this.device.createBuffer({
      size: data.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.frustumBuffer, 0, data);
    this.frustumVertCount = verts.length / 7;
  }

  resetCamera() {
    this.yaw = 0.68;
    this.pitch = 0.62;
    this.distance = 32.5;
    this.target = [0.0, 2.2, 0.0];
  }

  _initPointerControls() {
    let dragMode = 0; // 1=orbit, 2=pan
    let lastX = 0;
    let lastY = 0;

    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    this.canvas.addEventListener("pointerdown", (e) => {
      dragMode = e.button === 2 || e.shiftKey ? 2 : 1;
      lastX = e.clientX;
      lastY = e.clientY;
      this.turntable = false;
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!dragMode) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      if (dragMode === 1) {
        this.yaw -= dx * 0.0065;
        this.pitch = Math.max(0.08, Math.min(1.48, this.pitch + dy * 0.0065));
      } else {
        const scale = this.distance * 0.0018;
        const rx = Math.cos(this.yaw);
        const rz = -Math.sin(this.yaw);
        this.target[0] -= rx * dx * scale;
        this.target[2] -= rz * dx * scale;
        this.target[1] += dy * scale;
      }
    });
    const endDrag = () => { dragMode = 0; };
    this.canvas.addEventListener("pointerup", endDrag);
    this.canvas.addEventListener("pointercancel", endDrag);
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.distance = Math.max(6.0, Math.min(62.0, this.distance * (1.0 + Math.sign(e.deltaY) * 0.09)));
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
    if (this.turntable) {
      this.yaw += dt * 0.24;
    }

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
    const proj = mat4Perspective((46 * Math.PI) / 180, this.texW / Math.max(1, this.texH), 0.2, 220.0);
    const view = mat4LookAt(eye, this.target, [0, 1, 0]);
    const vp = mat4Mul(proj, view);

    const u = new Float32Array(24);
    u.set(vp, 0);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    u[16] = this.texW;
    u[17] = this.texH;
    u[18] = this.pointSize * dpr;
    u[19] = this.colorMode;
    u[20] = this.elevMin;
    u[21] = this.elevMax;
    u[22] = 1.0;
    u[23] = 0.0;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, u);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.msaaTex.createView(),
          resolveTarget: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.043, g: 0.063, b: 0.094, a: 1.0 },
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

    if (this.showGrid && this.gridBuffer && this.gridVertCount > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.gridBuffer);
      pass.draw(this.gridVertCount);
    }

    if (this.renderMode === "mesh" && this.meshIndexCount > 0 && this.meshVertexBuffer && this.meshIndexBuffer) {
      pass.setPipeline(this.meshPipeline);
      pass.setVertexBuffer(0, this.meshVertexBuffer);
      pass.setIndexBuffer(this.meshIndexBuffer, "uint32");
      pass.drawIndexed(this.meshIndexCount);
    } else if (this.pointCount > 0 && this.pointPosBuffer && this.pointColBuffer) {
      pass.setPipeline(this.splatPipeline);
      pass.setVertexBuffer(0, this.pointPosBuffer);
      pass.setVertexBuffer(1, this.pointColBuffer);
      pass.draw(6, this.pointCount);
    }

    if (this.showFrustums && this.frustumBuffer && this.frustumVertCount > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.frustumBuffer);
      pass.draw(this.frustumVertCount);
    }

    if (this.showGcps && this.gcpBuffer && this.gcpVertCount > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.gcpBuffer);
      pass.draw(this.gcpVertCount);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
