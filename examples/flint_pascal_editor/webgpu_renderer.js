// Flint Pascal Scan-to-BIM Editor — Pure WebGPU Architectural & Point-Cloud Renderer (Zero Three.js)

const WGSL_MESH = /* wgsl */ `
struct Uniforms {
  vp: mat4x4<f32>,
  camPos: vec4<f32>,
  sunDir: vec4<f32>,
  params: vec4<f32>, // x=pointSize, y=scanOpacity, z=edgeOpacity, w=time
};
@group(0) @binding(0) var<uniform> U: Uniforms;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) norm: vec3<f32>,
  @location(2) col: vec4<f32>,
};
struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) norm: vec3<f32>,
  @location(2) col: vec4<f32>,
};

@vertex fn vs_mesh(v: VIn) -> VOut {
  var o: VOut;
  o.clip = U.vp * vec4<f32>(v.pos, 1.0);
  o.wpos = v.pos;
  o.norm = v.norm;
  o.col = v.col;
  return o;
}

@fragment fn fs_mesh(i: VOut) -> @location(0) vec4<f32> {
  let N = normalize(i.norm);
  let L = normalize(U.sunDir.xyz);
  let V = normalize(U.camPos.xyz - i.wpos);
  let isLight = U.params.w > 0.5;
  let ndl = max(dot(N, L), 0.0);
  let backFill = max(dot(N, normalize(vec3<f32>(-0.6, 0.5, -0.5))), 0.0);
  let hemi = 0.5 + 0.5 * N.y;
  let sky = select(
    mix(vec3<f32>(0.24, 0.27, 0.33), vec3<f32>(0.64, 0.76, 0.92), hemi),
    mix(vec3<f32>(0.66, 0.64, 0.61), vec3<f32>(0.96, 0.98, 1.02), hemi),
    isLight
  );
  let sun = select(
    vec3<f32>(1.05, 0.98, 0.88) * (0.28 + 0.72 * abs(dot(N, L))),
    vec3<f32>(1.06, 1.01, 0.92) * (0.38 + 0.62 * ndl) + vec3<f32>(0.22, 0.24, 0.28) * backFill,
    isLight
  );
  let H = normalize(L + V);
  let spec = pow(max(abs(dot(N, H)), 0.0), 38.0) * select(0.06, 0.40, i.col.a < 0.9);
  // Architectural contact AO near floor and subtle corner darkening
  let heightAo = clamp(0.84 + 0.16 * clamp((i.wpos.y + 0.08) * 0.75, 0.0, 1.0), 0.84, 1.0);
  var rgb = i.col.rgb * select(sun * 0.76 + sky * 0.44, sun * 0.56 + sky * 0.56, isLight) * heightAo + vec3<f32>(spec);
  if (isLight) {
    // Gentle studio filmic curve preserving warm whites and oak tones
    rgb = rgb / (rgb + vec3<f32>(0.42)) * 1.38;
  } else {
    rgb = rgb / (rgb + vec3<f32>(0.28)) * 1.18;
  }
  return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), i.col.a);
}

struct LineIn {
  @location(0) pos: vec3<f32>,
  @location(1) col: vec4<f32>,
};
struct LineOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) col: vec4<f32>,
};

@vertex fn vs_line(v: LineIn) -> LineOut {
  var o: LineOut;
  var p = U.vp * vec4<f32>(v.pos, 1.0);
  p.z -= 0.00018 * p.w;
  o.clip = p;
  o.col = v.col;
  return o;
}

@fragment fn fs_line(i: LineOut) -> @location(0) vec4<f32> {
  return i.col;
}

@vertex fn vs_edge(@location(0) pos: vec3<f32>) -> LineOut {
  var o: LineOut;
  var p = U.vp * vec4<f32>(pos, 1.0);
  p.z -= 0.00025 * p.w;
  o.clip = p;
  let isLight = U.params.w > 0.5;
  o.col = select(
    vec4<f32>(0.07, 0.09, 0.13, U.params.z),
    vec4<f32>(0.22, 0.24, 0.28, U.params.z * 0.55),
    isLight
  );
  return o;
}

struct PtOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) col: vec4<f32>,
};

@vertex fn vs_point(@location(0) pos: vec3<f32>, @location(1) col: vec4<f32>) -> PtOut {
  var o: PtOut;
  o.clip = U.vp * vec4<f32>(pos, 1.0);
  o.col = vec4<f32>(col.rgb, col.a * U.params.y);
  return o;
}

@fragment fn fs_point(i: PtOut) -> @location(0) vec4<f32> {
  return i.col;
}
`;

function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far * nf, -1,
    0, 0, far * near * nf, 0,
  ]);
}

function mat4Ortho(halfW, halfH, near, far) {
  const nf = 1.0 / (near - far);
  return new Float32Array([
    1 / halfW, 0, 0, 0,
    0, 1 / halfH, 0, 0,
    0, 0, nf, 0,
    0, 0, near * nf, 1,
  ]);
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  let xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl; xy /= xl; xz /= xl;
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
      o[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return o;
}

function mat4Invert(m) {
  const inv = new Float32Array(16);
  inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
  inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
  inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
  inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
  inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
  inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
  inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
  inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
  inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
  inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
  inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
  inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
  inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
  inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
  inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
  inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
  let det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
  if (Math.abs(det) < 1e-10) return null;
  det = 1.0 / det;
  for (let i = 0; i < 16; i++) inv[i] *= det;
  return inv;
}

export class FlintPascalRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.backend = "none";
    this.camera = {
      yaw: 0.42,
      pitch: 0.68,
      dist: 17.5,
      target: [0, 0.8, 0.2],
      mode: "persp", // "persp" | "iso" | "plan"
    };
    this.theme = "studio"; // "studio" (daylight Pascal look) | "dark" (CAD X-Ray)
    this.showScan = false;
    this.showEdges = true;
    this.scanOpacity = 0.85;
    this.edgeOpacity = 0.45;
    this.idxCount = 0;
    this.edgeVertCount = 0;
    this.scanPtCount = 0;
    this.previewLineVerts = 0;
    this.vp = new Float32Array(16);
    this.invVp = null;
    this.frameMs = 0;
  }

  async init() {
    if (navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          this.device = await adapter.requestDevice();
          this.context = this.canvas.getContext("webgpu");
          this.format = navigator.gpu.getPreferredCanvasFormat();
          this.context.configure({ device: this.device, format: this.format, alphaMode: "premultiplied" });
          this._buildPipelines();
          this._buildGridBuffer();
          this.backend = "WebGPU";
          return true;
        }
      } catch (e) {
        console.warn("[FlintPascalRenderer] WebGPU init failed, using 2D fallback:", e);
      }
    }
    this.ctx2d = this.canvas.getContext("2d");
    this.backend = "Canvas2D";
    return false;
  }

  _buildPipelines() {
    const dev = this.device;
    const mod = dev.createShaderModule({ code: WGSL_MESH });
    this.uniformBuf = dev.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bgl = dev.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
    });
    this.bindGroup = dev.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: this.uniformBuf } }] });
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [bgl] });

    const blend = {
      color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
      alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    };

    this.meshPipe = dev.createRenderPipeline({
      layout,
      vertex: {
        module: mod,
        entryPoint: "vs_mesh",
        buffers: [
          { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] },
          { arrayStride: 12, attributes: [{ shaderLocation: 1, offset: 0, format: "float32x3" }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 2, offset: 0, format: "float32x4" }] },
        ],
      },
      fragment: { module: mod, entryPoint: "fs_mesh", targets: [{ format: this.format, blend }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    this.linePipe = dev.createRenderPipeline({
      layout,
      vertex: {
        module: mod,
        entryPoint: "vs_line",
        buffers: [
          { arrayStride: 28, attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x4" },
          ]},
        ],
      },
      fragment: { module: mod, entryPoint: "fs_line", targets: [{ format: this.format, blend }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
    });

    this.edgePipe = dev.createRenderPipeline({
      layout,
      vertex: {
        module: mod,
        entryPoint: "vs_edge",
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }],
      },
      fragment: { module: mod, entryPoint: "fs_line", targets: [{ format: this.format, blend }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
    });

    this.pointPipe = dev.createRenderPipeline({
      layout,
      vertex: {
        module: mod,
        entryPoint: "vs_point",
        buffers: [
          { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: "float32x4" }] },
        ],
      },
      fragment: { module: mod, entryPoint: "fs_point", targets: [{ format: this.format, blend }] },
      primitive: { topology: "point-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
    });

    // Allocate generous reusable GPU buffers
    this.posBuf = dev.createBuffer({ size: 65536 * 12, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.normBuf = dev.createBuffer({ size: 65536 * 12, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.rgbaBuf = dev.createBuffer({ size: 65536 * 16, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.idxBuf = dev.createBuffer({ size: 131072 * 4, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    this.edgeBuf = dev.createBuffer({ size: 65536 * 12, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.scanPosBuf = dev.createBuffer({ size: 16384 * 12, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.scanColBuf = dev.createBuffer({ size: 16384 * 16, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.previewBuf = dev.createBuffer({ size: 256 * 28, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  }

  _buildGridBuffer() {
    const verts = [];
    const extent = 16;
    const push = (x0, y0, z0, x1, y1, z1, r, g, b, a) => {
      verts.push(x0, y0, z0, r, g, b, a, x1, y1, z1, r, g, b, a);
    };
    for (let i = -extent; i <= extent; i++) {
      const major = i % 5 === 0;
      const a = major ? 0.35 : 0.14;
      const c = major ? 0.45 : 0.34;
      push(i, -0.002, -extent, i, -0.002, extent, c, c + 0.04, c + 0.10, a);
      push(-extent, -0.002, i, extent, -0.002, i, c, c + 0.04, c + 0.10, a);
    }
    // World axis gizmo (X=red, Y=green, Z=blue)
    push(0, 0.004, 0, 2.5, 0.004, 0, 0.95, 0.28, 0.32, 0.95);
    push(0, 0.004, 0, 0, 2.5, 0, 0.25, 0.90, 0.48, 0.95);
    push(0, 0.004, 0, 0, 0.004, 2.5, 0.28, 0.62, 0.98, 0.95);
    const data = new Float32Array(verts);
    this.gridVertCount = verts.length / 7;
    this.gridBuf = this.device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.gridBuf, 0, data);
  }

  uploadMesh(pos, norm, rgba, indices, edgePos, vertCount, idxCount, edgeVertCount) {
    this.idxCount = idxCount;
    this.edgeVertCount = edgeVertCount;
    this._cpuMesh = { pos, rgba, indices, idxCount };
    if (this.backend !== "WebGPU") return;
    if (vertCount > 0) {
      this.device.queue.writeBuffer(this.posBuf, 0, pos.subarray(0, vertCount * 3));
      this.device.queue.writeBuffer(this.normBuf, 0, norm.subarray(0, vertCount * 3));
      this.device.queue.writeBuffer(this.rgbaBuf, 0, rgba.subarray(0, vertCount * 4));
    }
    if (idxCount > 0) this.device.queue.writeBuffer(this.idxBuf, 0, indices.subarray(0, idxCount));
    if (edgeVertCount > 0) this.device.queue.writeBuffer(this.edgeBuf, 0, edgePos.subarray(0, edgeVertCount * 3));
  }

  uploadScan(scanXyz, scanRgba, count) {
    this.scanPtCount = count;
    this._cpuScan = { scanXyz, scanRgba, count };
    if (this.backend !== "WebGPU" || count <= 0) return;
    this.device.queue.writeBuffer(this.scanPosBuf, 0, scanXyz.subarray(0, count * 3));
    this.device.queue.writeBuffer(this.scanColBuf, 0, scanRgba.subarray(0, count * 4));
  }

  setPreviewWall(p0, p1) {
    if (!p0 || !p1) { this.previewLineVerts = 0; return; }
    const h = 3.0;
    const c = [0.22, 0.95, 0.65, 1.0];
    const segs = [
      p0[0], 0.02, p0[1], ...c, p1[0], 0.02, p1[1], ...c,
      p0[0], h, p0[1], ...c, p1[0], h, p1[1], ...c,
      p0[0], 0.02, p0[1], ...c, p0[0], h, p0[1], ...c,
      p1[0], 0.02, p1[1], ...c, p1[0], h, p1[1], ...c,
    ];
    this.previewLineVerts = segs.length / 7;
    if (this.backend === "WebGPU") {
      this.device.queue.writeBuffer(this.previewBuf, 0, new Float32Array(segs));
    }
  }

  getEyePosition() {
    const cam = this.camera;
    if (cam.mode === "plan") {
      return [cam.target[0], cam.dist * 1.15, cam.target[2] + 0.01];
    }
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    return [
      cam.target[0] + cam.dist * cp * Math.sin(cam.yaw),
      cam.target[1] + cam.dist * sp,
      cam.target[2] + cam.dist * cp * Math.cos(cam.yaw),
    ];
  }

  projectWorldToScreen(wx, wy, wz) {
    const m = this.vp;
    const cx = m[0]*wx + m[4]*wy + m[8]*wz + m[12];
    const cy = m[1]*wx + m[5]*wy + m[9]*wz + m[13];
    const cz = m[2]*wx + m[6]*wy + m[10]*wz + m[14];
    const cw = m[3]*wx + m[7]*wy + m[11]*wz + m[15];
    if (cw <= 0.05) return null;
    const nx = cx / cw, ny = cy / cw;
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: (nx * 0.5 + 0.5) * rect.width,
      y: (0.5 - ny * 0.5) * rect.height,
      visible: nx >= -1.05 && nx <= 1.05 && ny >= -1.05 && ny <= 1.05 && cz >= -cw,
    };
  }

  screenToGroundPlane(clientX, clientY, planeY = 0) {
    if (!this.invVp) return null;
    const rect = this.canvas.getBoundingClientRect();
    const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ny = 1 - ((clientY - rect.top) / rect.height) * 2;
    const unproj = (ndcZ) => {
      const m = this.invVp;
      const x = m[0]*nx + m[4]*ny + m[8]*ndcZ + m[12];
      const y = m[1]*nx + m[5]*ny + m[9]*ndcZ + m[13];
      const z = m[2]*nx + m[6]*ny + m[10]*ndcZ + m[14];
      const w = m[3]*nx + m[7]*ny + m[11]*ndcZ + m[15];
      return [x / w, y / w, z / w];
    };
    const pNear = unproj(0.0);
    const pFar = unproj(1.0);
    const dy = pFar[1] - pNear[1];
    if (Math.abs(dy) < 1e-6) return null;
    const t = (planeY - pNear[1]) / dy;
    if (t < 0) return null;
    return [pNear[0] + t * (pFar[0] - pNear[0]), pNear[2] + t * (pFar[2] - pNear[2])];
  }

  render() {
    const t0 = performance.now();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      if (this.backend === "WebGPU") {
        if (this.depthTex) this.depthTex.destroy();
        this.depthTex = this.device.createTexture({ size: [w, h], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
      }
    }

    const aspect = w / h;
    const eye = this.getEyePosition();
    const up = this.camera.mode === "plan" ? [0, 0, -1] : [0, 1, 0];
    const view = mat4LookAt(eye, this.camera.target, up);
    const proj =
      this.camera.mode === "persp"
        ? mat4Perspective((44 * Math.PI) / 180, aspect, 0.1, 200)
        : mat4Ortho(this.camera.dist * 0.55 * aspect, this.camera.dist * 0.55, 0.1, 200);
    this.vp = mat4Mul(proj, view);
    this.invVp = mat4Invert(this.vp);

    if (this.backend !== "WebGPU") {
      this._render2D(w, h);
      this.frameMs = performance.now() - t0;
      return;
    }

    if (!this.depthTex) {
      this.depthTex = this.device.createTexture({ size: [w, h], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    }
    const isLight = this.theme === "studio";
    const u = new Float32Array(32);
    u.set(this.vp, 0);
    u.set([eye[0], eye[1], eye[2], 1], 16);
    u.set([0.52, 0.86, 0.44, 0], 20);
    u.set([2.5, this.scanOpacity, this.edgeOpacity, isLight ? 1.0 : 0.0], 24);
    this.device.queue.writeBuffer(this.uniformBuf, 0, u);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        clearValue: isLight
          ? { r: 0.905, g: 0.912, b: 0.922, a: 1.0 }
          : { r: 0.062, g: 0.075, b: 0.102, a: 1.0 },
        loadOp: "clear",
        storeOp: "store",
      }],
      depthStencilAttachment: {
        view: this.depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });

    // 1. Ground Grid
    pass.setPipeline(this.linePipe);
    pass.setBindGroup(0, this.bindGroup);
    pass.setVertexBuffer(0, this.gridBuf);
    pass.draw(this.gridVertCount);

    // 2. Architectural Mesh
    if (this.idxCount > 0) {
      pass.setPipeline(this.meshPipe);
      pass.setBindGroup(0, this.bindGroup);
      pass.setVertexBuffer(0, this.posBuf);
      pass.setVertexBuffer(1, this.normBuf);
      pass.setVertexBuffer(2, this.rgbaBuf);
      pass.setIndexBuffer(this.idxBuf, "uint32");
      pass.drawIndexed(this.idxCount);
    }

    // 3. CAD Edges
    if (this.showEdges && this.edgeVertCount > 0) {
      pass.setPipeline(this.edgePipe);
      pass.setBindGroup(0, this.bindGroup);
      pass.setVertexBuffer(0, this.edgeBuf);
      pass.draw(this.edgeVertCount);
    }

    // 4. Measured Scan Point Cloud
    if (this.showScan && this.scanPtCount > 0) {
      pass.setPipeline(this.pointPipe);
      pass.setBindGroup(0, this.bindGroup);
      pass.setVertexBuffer(0, this.scanPosBuf);
      pass.setVertexBuffer(1, this.scanColBuf);
      pass.draw(this.scanPtCount);
    }

    // 5. Interactive Wall Draw Preview
    if (this.previewLineVerts > 0) {
      pass.setPipeline(this.linePipe);
      pass.setBindGroup(0, this.bindGroup);
      pass.setVertexBuffer(0, this.previewBuf);
      pass.draw(this.previewLineVerts);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.frameMs = performance.now() - t0;
  }

  _render2D(w, h) {
    const ctx = this.ctx2d;
    ctx.fillStyle = "#10131a";
    ctx.fillRect(0, 0, w, h);
    const project = (x, y, z) => {
      const m = this.vp;
      const cx = m[0]*x + m[4]*y + m[8]*z + m[12];
      const cy = m[1]*x + m[5]*y + m[9]*z + m[13];
      const cw = m[3]*x + m[7]*y + m[11]*z + m[15];
      if (cw <= 0.01) return null;
      return [(cx / cw * 0.5 + 0.5) * w, (0.5 - cy / cw * 0.5) * h];
    };
    if (this.showScan && this._cpuScan) {
      ctx.fillStyle = "rgba(45,220,248,0.6)";
      const s = this._cpuScan.scanXyz;
      for (let i = 0; i < this._cpuScan.count; i += 2) {
        const p = project(s[i*3], s[i*3+1], s[i*3+2]);
        if (p) ctx.fillRect(p[0], p[1], 2, 2);
      }
    }
    if (this._cpuMesh) {
      const { pos, rgba, indices, idxCount } = this._cpuMesh;
      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      for (let i = 0; i < idxCount; i += 3) {
        const a = indices[i], b = indices[i+1], c = indices[i+2];
        const p0 = project(pos[a*3], pos[a*3+1], pos[a*3+2]);
        const p1 = project(pos[b*3], pos[b*3+1], pos[b*3+2]);
        const p2 = project(pos[c*3], pos[c*3+1], pos[c*3+2]);
        if (!p0 || !p1 || !p2) continue;
        ctx.fillStyle = `rgba(${rgba[a*4]*255|0},${rgba[a*4+1]*255|0},${rgba[a*4+2]*255|0},0.65)`;
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]);
        ctx.closePath(); ctx.fill(); ctx.stroke();
      }
    }
  }
}
