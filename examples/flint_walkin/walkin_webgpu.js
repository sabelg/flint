// Flint Walk-In — Strict WebGPU 4x MSAA Architectural PBR & Dynamic Point-Light Renderer
// Zero Three.js / Zero MP4 video bloat.

const WALKIN_WGSL = /* wgsl */ `
struct LightData {
  posRad : vec4<f32>, // xyz, radius
  colInt : vec4<f32>, // rgb, intensity
};

struct FrameUniforms {
  viewProj : mat4x4<f32>,
  camPos   : vec4<f32>, // xyz, time
  envInfo  : vec4<f32>, // venueId, lightCount, pad, pad
  lights   : array<LightData, 6>,
};

@group(0) @binding(0) var<uniform> uFrame : FrameUniforms;

struct ArchIn {
  @location(0) pos : vec3<f32>,
  @location(1) nrm : vec3<f32>,
  @location(2) col : vec3<f32>,
  @location(3) mat : f32,
};

struct ArchOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos : vec3<f32>,
  @location(1) worldNrm : vec3<f32>,
  @location(2) col      : vec3<f32>,
  @location(3) mat      : f32,
};

@vertex
fn vsMain(in : ArchIn) -> ArchOut {
  var out : ArchOut;
  out.clipPos = uFrame.viewProj * vec4<f32>(in.pos, 1.0);
  out.worldPos = in.pos;
  out.worldNrm = in.nrm;
  out.col = in.col;
  out.mat = in.mat;
  return out;
}

@fragment
fn fsMain(in : ArchOut, @builtin(front_facing) isFront : bool) -> @location(0) vec4<f32> {
  var N = normalize(in.worldNrm);
  if (!isFront) {
    N = -N;
  }
  let V = normalize(uFrame.camPos.xyz - in.worldPos);
  let matId = i32(round(in.mat));
  let simT = uFrame.camPos.w;

  // Emissive lamps, marquee sign, deck ovens, architectural light strips
  if (matId == 6) {
    let glow = in.col * 1.45;
    let mapped = glow / (glow + vec3<f32>(0.35));
    return vec4<f32>(clamp(mapped * 1.25, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  var albedo = in.col;
  var rough : f32 = 0.55;
  var metal : f32 = 0.0;

  if (matId == 1) {
    // Checkered polished marble floor
    let cx = floor(in.worldPos.x * 2.1 + 0.001);
    let cz = floor(in.worldPos.z * 2.1 + 0.001);
    let chk = abs((cx + cz) - 2.0 * floor((cx + cz) * 0.5));
    let vein = sin(in.worldPos.x * 9.0 + sin(in.worldPos.z * 5.0)) * 0.04;
    albedo = select(vec3<f32>(0.12, 0.13, 0.16), vec3<f32>(0.90, 0.87, 0.82), chk > 0.5) + vec3<f32>(vein);
    rough = 0.18;
  } else if (matId == 2) {
    // Rain-glossed night street asphalt with shimmering puddles
    let pud = sin(in.worldPos.x * 2.4 + sin(in.worldPos.z * 1.9)) * 0.5 + 0.5;
    albedo = in.col * (0.75 + 0.30 * pud);
    rough = mix(0.58, 0.12, smoothstep(0.45, 0.72, pud));
  } else if (matId == 3) {
    // Warm oak / walnut wood grain
    let grain = sin(in.worldPos.x * 22.0 + in.worldPos.z * 4.0 + sin(in.worldPos.y * 8.0)) * 0.055;
    albedo = in.col + vec3<f32>(grain);
    rough = 0.42;
  } else if (matId == 4) {
    // Brushed gold brass
    rough = 0.22;
    metal = 0.85;
  } else if (matId == 5) {
    // Glass / Mirror / Turquoise Infinity Pool Water
    let rip = sin(in.worldPos.x * 8.0 + simT * 2.2) * cos(in.worldPos.z * 7.0 - simT * 1.8) * 0.06;
    albedo = in.col + vec3<f32>(rip * 0.4, rip * 0.7, rip);
    rough = 0.09;
    metal = 0.25;
  } else if (matId == 7) {
    // Parisian terracotta tile with mortar grout
    let gx = abs(fract(in.worldPos.x * 2.6) - 0.5);
    let gz = abs(fract(in.worldPos.z * 2.6) - 0.5);
    let grout = smoothstep(0.45, 0.48, max(gx, gz));
    albedo = mix(in.col, vec3<f32>(0.30, 0.24, 0.20), grout * 0.65);
    rough = 0.48;
  } else if (matId == 8) {
    // Snow-capped alpine peaks bathed in sunset alpenglow
    let h = clamp((in.worldPos.y - 4.0) / 18.0, 0.0, 1.0);
    let rock = vec3<f32>(0.24, 0.28, 0.38);
    let snow = vec3<f32>(0.96, 0.84, 0.82);
    albedo = mix(rock, snow, smoothstep(0.28, 0.72, h));
    rough = 0.75;
  }

  let venueId = i32(round(uFrame.envInfo.x));
  var amb = vec3<f32>(0.10, 0.11, 0.14);
  if (venueId == 1) {
    amb = vec3<f32>(0.22, 0.19, 0.16);
  } else if (venueId == 2) {
    amb = vec3<f32>(0.20, 0.22, 0.28);
  }

  // Soft directional key sunlight / moonlight
  let sunDir = normalize(select(vec3<f32>(0.35, 0.75, 0.55), vec3<f32>(-0.25, 0.55, 0.78), venueId == 2));
  let sunCol = select(vec3<f32>(0.42, 0.48, 0.62), vec3<f32>(1.0, 0.78, 0.58), venueId >= 1);
  let sunDiff = max(dot(N, sunDir), 0.0);
  var totalLit = albedo * (amb + sunCol * sunDiff * 0.55);

  // Accumulate up to 4 dynamic 3D point lights controlled by live room switches!
  let nLights = i32(round(uFrame.envInfo.y));
  let ndv = max(dot(N, V), 0.001);
  let specPow = mix(96.0, 10.0, rough);
  let f0 = mix(vec3<f32>(0.04), albedo, metal);
  let fres = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndv, 4.0);

  for (var i : i32 = 0; i < 6; i = i + 1) {
    if (i >= nLights) {
      break;
    }
    let lp = uFrame.lights[i].posRad.xyz;
    let lrad = max(uFrame.lights[i].posRad.w, 0.5);
    let lcol = uFrame.lights[i].colInt.rgb;
    let lint = uFrame.lights[i].colInt.w;
    let toL = lp - in.worldPos;
    let dist = length(toL);
    let L = toL / max(dist, 0.001);
    let atten = clamp(1.0 - (dist / lrad), 0.0, 1.0);
    let falloff = atten * atten * lint;

    let ndl = max(dot(N, L), 0.0);
    let H = normalize(L + V);
    let spec = pow(max(dot(N, H), 0.0), specPow) * (1.2 - rough * 0.8);
    let diffTerm = albedo * (1.0 - metal * 0.75) * ndl;
    let specTerm = fres * spec * 0.85;
    totalLit = totalLit + lcol * (diffTerm + specTerm) * falloff;
  }

  // Subtle atmospheric depth fog matching venue mood
  let camDist = length(uFrame.camPos.xyz - in.worldPos);
  let fogAmt = clamp((camDist - 8.0) / 28.0, 0.0, 0.78);
  var fogCol = vec3<f32>(0.05, 0.07, 0.11);
  if (venueId == 1) { fogCol = vec3<f32>(0.18, 0.14, 0.11); }
  else if (venueId == 2) { fogCol = vec3<f32>(0.32, 0.24, 0.30); }
  totalLit = mix(totalLit, fogCol, fogAmt);

  // Filmic ACES-like tonemap
  let mapped = (totalLit * 1.15) / (totalLit + vec3<f32>(0.42));
  return vec4<f32>(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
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

export class WalkInRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.device = null;
    this.context = null;
    this.format = "bgra8unorm";
    this.sampleCount = 4;

    this.uniformBuffer = null;
    this.bindGroup = null;
    this.pipeline = null;
    this.msaaTex = null;
    this.depthTex = null;
    this.texW = 0;
    this.texH = 0;

    this.vertBuf = null;
    this.idxBuf = null;
    this.idxCount = 0;

    this.fps = 60;
    this._frames = 0;
    this._lastFpsTs = performance.now();
    this.gpuErrors = [];
  }

  async init() {
    if (!navigator.gpu) throw new Error("WebGPU is not supported in this browser.");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("Unable to acquire WebGPU adapter.");
    this.device = await adapter.requestDevice();
    this.device.addEventListener("uncapturederror", (ev) => {
      const msg = ev.error ? ev.error.message : String(ev);
      this.gpuErrors.push(msg);
      console.error("[Flint Walk-In WebGPU Error]", msg);
    });

    this.context = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: "opaque",
    });

    // Uniform size: mat4 (64) + camPos (16) + envInfo (16) + 6 * 32 (192) = 288 bytes
    this.uniformBuffer = this.device.createBuffer({
      size: 288,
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

    const mod = this.device.createShaderModule({ label: "walkin", code: WALKIN_WGSL });
    const info = await mod.getCompilationInfo();
    for (const m of info.messages) {
      if (m.type === "error") {
        const msg = `WGSL(walkin:${m.lineNum}:${m.linePos}): ${m.message}`;
        this.gpuErrors.push(msg);
        throw new Error(msg);
      }
    }

    this.pipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      vertex: {
        module: mod,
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
        module: mod,
        entryPoint: "fsMain",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: this.sampleCount },
    });

    this.vertBuf = this.device.createBuffer({ size: 4096 * 40, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.idxBuf = this.device.createBuffer({ size: 9216 * 4, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    this._ensureSize();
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

  uploadGeometry(vertsF32, vertCount, indicesU32, idxCount) {
    if (!this.device) return;
    if (vertCount > 0) {
      this.device.queue.writeBuffer(this.vertBuf, 0, vertsF32.buffer, vertsF32.byteOffset, vertCount * 40);
    }
    this.idxCount = idxCount;
    if (idxCount > 0) {
      this.device.queue.writeBuffer(this.idxBuf, 0, indicesU32.buffer, indicesU32.byteOffset, idxCount * 4);
    }
  }

  renderFrame(venueId, eye, target, lightsF32, lightCount, simTime) {
    if (!this.device || !this.context) return;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    this._ensureSize();

    const now = performance.now();
    this._frames++;
    if (now - this._lastFpsTs >= 500) {
      this.fps = Math.round((this._frames * 1000) / (now - this._lastFpsTs));
      this._frames = 0;
      this._lastFpsTs = now;
    }

    const proj = mat4Perspective((52 * Math.PI) / 180, this.texW / Math.max(1, this.texH), 0.1, 80.0);
    const view = mat4LookAt(eye, target, [0, 1, 0]);
    const vp = mat4Mul(proj, view);

    const u = new Float32Array(72);
    u.set(vp, 0);
    u[16] = eye[0]; u[17] = eye[1]; u[18] = eye[2]; u[19] = simTime;
    u[20] = venueId; u[21] = lightCount; u[22] = 0; u[23] = 0;
    const lc = Math.min(6, lightCount);
    for (let i = 0; i < lc * 8; i++) {
      u[24 + i] = lightsF32[i];
    }
    this.device.queue.writeBuffer(this.uniformBuffer, 0, u);

    const clearColors = [
      { r: 0.045, g: 0.062, b: 0.100, a: 1.0 }, // Barbershop night street
      { r: 0.160, g: 0.125, b: 0.100, a: 1.0 }, // Parisian bakery warm
      { r: 0.240, g: 0.200, b: 0.290, a: 1.0 }, // Alpine twilight dusk
    ];

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.msaaTex.createView(),
          resolveTarget: this.context.getCurrentTexture().createView(),
          clearValue: clearColors[venueId] || clearColors[0],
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
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    if (this.idxCount > 0) {
      pass.setVertexBuffer(0, this.vertBuf);
      pass.setIndexBuffer(this.idxBuf, "uint32");
      pass.drawIndexed(this.idxCount);
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
