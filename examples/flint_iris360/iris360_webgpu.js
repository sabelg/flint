// Flint Iris-360 — Strict WebGPU 360° Equirectangular, Little-Planet & Live PBR IBL Orb Renderer
// Zero external dependencies (no Three.js / pannellum / marzipano).

const IRIS360_WGSL = /* wgsl */ `
struct ViewUniforms {
  camParams : vec4<f32>, // yaw, pitch, fovRad, aspect
  viewFlags : vec4<f32>, // projMode (0=360, 1=LittlePlanet, 2=IBL Orbs), time, pad, pad
};

@group(0) @binding(0) var<uniform> uView : ViewUniforms;
@group(0) @binding(1) var uSampler : sampler;
@group(0) @binding(2) var uPano : texture_2d<f32>;

struct VsOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) ndc : vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) vid : u32) -> VsOut {
  var pts = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  var out : VsOut;
  out.pos = vec4<f32>(pts[vid], 0.0, 1.0);
  out.ndc = pts[vid];
  return out;
}

fn sampleEquirect(dRaw : vec3<f32>) -> vec3<f32> {
  let d = normalize(dRaw);
  let pi = 3.141592653589793;
  let lon = atan2(d.x, d.z);
  let lat = atan2(d.y, sqrt(d.x * d.x + d.z * d.z));
  let u = lon / (2.0 * pi) + 0.5;
  let v = 0.5 - lat / pi;
  return textureSampleLevel(uPano, uSampler, vec2<f32>(u, clamp(v, 0.002, 0.998)), 0.0).rgb;
}

fn sampleEnvBlurred(dRaw : vec3<f32>, spread : f32) -> vec3<f32> {
  let d = normalize(dRaw);
  let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(d.y) > 0.9);
  let t1 = normalize(cross(up, d)) * spread;
  let t2 = normalize(cross(d, t1)) * spread;
  var acc = sampleEquirect(d) * 0.40;
  acc = acc + sampleEquirect(d + t1) * 0.15;
  acc = acc + sampleEquirect(d - t1) * 0.15;
  acc = acc + sampleEquirect(d + t2) * 0.15;
  acc = acc + sampleEquirect(d - t2) * 0.15;
  return acc;
}

fn hitSphere(ro : vec3<f32>, rd : vec3<f32>, center : vec3<f32>, rad : f32) -> f32 {
  let oc = ro - center;
  let b = dot(oc, rd);
  let c = dot(oc, oc) - rad * rad;
  let h = b * b - c;
  if (h < 0.0) {
    return -1.0;
  }
  return -b - sqrt(h);
}

fn rotYawPitch(v : vec3<f32>, yaw : f32, pitch : f32) -> vec3<f32> {
  let cp = cos(pitch);
  let sp = sin(pitch);
  let p = vec3<f32>(v.x, v.y * cp + v.z * sp, -v.y * sp + v.z * cp);
  let cy = cos(yaw);
  let sy = sin(yaw);
  return vec3<f32>(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);
}

@fragment
fn fsMain(in : VsOut) -> @location(0) vec4<f32> {
  let yaw = uView.camParams.x;
  let pitch = uView.camParams.y;
  let fov = uView.camParams.z;
  let aspect = uView.camParams.w;
  let projMode = uView.viewFlags.x;

  if (projMode > 0.5 && projMode < 1.5) {
    // Little Planet Stereographic Projection
    let p = vec2<f32>(in.ndc.x * aspect, in.ndc.y) * 1.45;
    let r2 = dot(p, p);
    let denom = r2 + 1.0;
    let sx = (2.0 * p.x) / denom;
    let sz = (2.0 * p.y) / denom;
    let sy = (r2 - 1.0) / denom;
    let cy = cos(yaw);
    let syw = sin(yaw);
    let dir = vec3<f32>(sx * cy + sz * syw, sy, -sx * syw + sz * cy);
    return vec4<f32>(sampleEquirect(dir), 1.0);
  }

  let tanHalf = tan(fov * 0.5);
  let localRay = normalize(vec3<f32>(in.ndc.x * aspect * tanHalf, in.ndc.y * tanHalf, 1.0));
  let rd = rotYawPitch(localRay, yaw, pitch);
  var col = sampleEquirect(rd);

  if (projMode > 1.5) {
    // Live PBR IBL Reflection & Refraction Orbs floating in front of camera
    let ro = vec3<f32>(0.0, 0.0, 0.0);
    let fwd = rotYawPitch(vec3<f32>(0.0, 0.0, 1.0), yaw, pitch);
    let rgt = rotYawPitch(vec3<f32>(1.0, 0.0, 0.0), yaw, pitch);
    let upv = rotYawPitch(vec3<f32>(0.0, 1.0, 0.0), yaw, pitch);
    let bob = sin(uView.viewFlags.y * 1.6) * 0.04;

    let cChrome = fwd * 2.55 + upv * bob;
    let cGold   = fwd * 2.75 - rgt * 1.08 - upv * (bob * 0.6);
    let cGlass  = fwd * 2.75 + rgt * 1.08 - upv * (bob * 0.6);

    let t0 = hitSphere(ro, rd, cChrome, 0.44);
    let t1 = hitSphere(ro, rd, cGold, 0.36);
    let t2 = hitSphere(ro, rd, cGlass, 0.36);

    var tBest : f32 = 1e9;
    var which : i32 = -1;
    var center = vec3<f32>(0.0);
    if (t0 > 0.0 && t0 < tBest) { tBest = t0; which = 0; center = cChrome; }
    if (t1 > 0.0 && t1 < tBest) { tBest = t1; which = 1; center = cGold; }
    if (t2 > 0.0 && t2 < tBest) { tBest = t2; which = 2; center = cGlass; }

    if (which >= 0) {
      let hp = ro + rd * tBest;
      let N = normalize(hp - center);
      let V = -rd;
      let R = reflect(rd, N);
      let ndv = clamp(dot(N, V), 0.0, 1.0);
      let fres = pow(1.0 - ndv, 4.0);

      if (which == 0) {
        // Mirror Chrome IBL Orb
        let envR = sampleEquirect(R);
        col = envR * (vec3<f32>(0.90, 0.92, 0.96) + vec3<f32>(0.10) * fres);
      } else if (which == 1) {
        // Brushed Satin Gold IBL Orb
        let envBlur = sampleEnvBlurred(R, 0.14);
        let goldTint = vec3<f32>(1.0, 0.78, 0.38);
        col = envBlur * goldTint * (0.95 + 0.25 * fres);
      } else {
        // Refractive Crystal Glass Orb (Snell + chromatic offset + Fresnel)
        let refrR = refract(rd, N, 1.0 / 1.48);
        let refrG = refract(rd, N, 1.0 / 1.50);
        let refrB = refract(rd, N, 1.0 / 1.53);
        let transCol = vec3<f32>(
          sampleEquirect(refrR).r,
          sampleEquirect(refrG).g,
          sampleEquirect(refrB).b
        );
        let reflCol = sampleEquirect(R);
        let fGlass = 0.06 + 0.94 * fres;
        col = mix(transCol * vec3<f32>(0.94, 0.98, 1.0), reflCol, fGlass);
      }
    }
  }

  return vec4<f32>(col, 1.0);
}
`;

export class Iris360Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.device = null;
    this.context = null;
    this.format = "bgra8unorm";
    this.pipeline = null;
    this.uniformBuffer = null;
    this.panoTex = null;
    this.sampler = null;
    this.bindGroup = null;
    this.texW = 0;
    this.texH = 0;

    this.yaw = 0.0;
    this.pitch = 0.04;
    this.fovDeg = 76;
    this.projMode = 0; // 0=360 Sphere, 1=Little Planet, 2=IBL Orbs
    this.autoPan = true;

    this.fps = 60;
    this._frames = 0;
    this._lastFpsTs = performance.now();
    this._lastTs = performance.now();
    this._t = 0;
    this.gpuErrors = [];

    this._bindControls();
  }

  async init() {
    if (!navigator.gpu) throw new Error("WebGPU is not supported in this browser.");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("Failed to acquire WebGPU adapter.");
    this.device = await adapter.requestDevice();
    this.device.addEventListener("uncapturederror", (ev) => {
      const msg = ev.error ? ev.error.message : String(ev);
      this.gpuErrors.push(msg);
      console.error("[Flint Iris-360 WebGPU Error]", msg);
    });

    this.context = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: "opaque",
    });

    this.uniformBuffer = this.device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.panoTex = this.device.createTexture({
      size: [512, 256],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    this.sampler = this.device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "repeat",
      addressModeV: "clamp-to-edge",
    });

    const bgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      ],
    });

    this.bindGroup = this.device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.panoTex.createView() },
      ],
    });

    const mod = this.device.createShaderModule({ label: "iris360", code: IRIS360_WGSL });
    const info = await mod.getCompilationInfo();
    for (const m of info.messages) {
      if (m.type === "error") {
        const msg = `WGSL(iris360:${m.lineNum}:${m.linePos}): ${m.message}`;
        this.gpuErrors.push(msg);
        throw new Error(msg);
      }
    }

    this.pipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      vertex: { module: mod, entryPoint: "vsMain" },
      fragment: {
        module: mod,
        entryPoint: "fsMain",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list" },
    });

    this._ensureSize();
  }

  uploadPanorama(rgbaU8, w = 512, h = 256) {
    if (!this.device || !this.panoTex) return;
    this.device.queue.writeTexture(
      { texture: this.panoTex },
      rgbaU8,
      { bytesPerRow: w * 4, rowsPerImage: h },
      [w, h]
    );
  }

  _ensureSize() {
    if (!this.device) return false;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width * dpr));
    const h = Math.max(1, Math.floor(rect.height * dpr));
    if (w === this.texW && h === this.texH) return true;
    this.canvas.width = w;
    this.canvas.height = h;
    this.texW = w;
    this.texH = h;
    return true;
  }

  _bindControls() {
    let dragging = false, lx = 0, ly = 0;
    this.canvas.addEventListener("pointerdown", (e) => {
      dragging = true; lx = e.clientX; ly = e.clientY;
      this.autoPan = false;
      const chk = document.getElementById("chk-autopan");
      if (chk) chk.checked = false;
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - lx, dy = e.clientY - ly;
      lx = e.clientX; ly = e.clientY;
      this.yaw -= dx * 0.0055;
      this.pitch = Math.max(-1.42, Math.min(1.42, this.pitch + dy * 0.0055));
    });
    const end = () => { dragging = false; };
    this.canvas.addEventListener("pointerup", end);
    this.canvas.addEventListener("pointercancel", end);
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.fovDeg = Math.max(40, Math.min(108, this.fovDeg + Math.sign(e.deltaY) * 4));
      const el = document.getElementById("hud-fov");
      if (el) el.textContent = `FOV ${Math.round(this.fovDeg)}°`;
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
    this._t += dt;
    if (this.autoPan) this.yaw += dt * 0.18;

    this._frames++;
    if (now - this._lastFpsTs >= 500) {
      this.fps = Math.round((this._frames * 1000) / (now - this._lastFpsTs));
      this._frames = 0;
      this._lastFpsTs = now;
    }

    const u = new Float32Array(8);
    u[0] = this.yaw;
    u[1] = this.pitch;
    u[2] = (this.fovDeg * Math.PI) / 180;
    u[3] = this.texW / Math.max(1, this.texH);
    u[4] = this.projMode;
    u[5] = this._t;
    u[6] = 0.0;
    u[7] = 0.0;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, u);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.03, g: 0.05, b: 0.08, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
