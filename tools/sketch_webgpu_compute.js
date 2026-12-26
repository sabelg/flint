// Flint Engine v5 — Zero-Dependency WebGPU Compute Engine (`tools/sketch_webgpu_compute.js`).
// Implements WGSL compute pipelines for:
//   1. GPU Instanced Grass/Foliage Wind, Trample & Frustum/LOD Indirect Culling
//   2. 64K (65,536) GPU Compute Particles with Curl Turbulence & Audio-Reactive Beat Bursts
//   3. Linear-Blend (LBS) & Dual-Quaternion (DQS) GPU Skeletal Skinning
//   4. Zero-Copy `pcg_runtime.wasm` Live Client-Side `#remix=` Mesh & Instance GPU Upload
// Zero npm / Emscripten / Three.js / COOP-COEP dependencies.

const FLINT_COMPUTE_PARTICLE_COUNT_64K = 65536;
const FLINT_SKIN_MODE_LBS = 0;
const FLINT_SKIN_MODE_DQS = 1;

const FLINT_PCG_PARAM_IDS = Object.freeze({
  seed: 0,
  grid_res: 1,
  world_size: 2,
  height_scale: 3,
  erosion_iters: 4,
  erosion_strength: 5,
  river_meander: 6,
  river_width: 7,
  river_depth: 8,
  road_width: 9,
  rock_count: 10,
  arch_count: 11,
  scatter_density: 12,
  biome_id: 13,
  water_level: 14,
  wind_strength: 15,
});

function buildFoliageComputeWGSL(useSubgroups = false) {
  return /* wgsl */ `${useSubgroups ? "enable subgroups;\n" : ""}struct FoliageComputeParams {
  time_wind: vec4<f32>,      // (time, wind_strength, wind_dir_x, wind_dir_z)
  cam_pos_dist: vec4<f32>,   // (cam_x, cam_y, cam_z, max_cull_dist)
  trample_pos_rad: vec4<f32>,// (player_x, player_y, player_z, trample_radius)
  counts: vec4<u32>,         // (total_instances, index_count, lod_bias, 0)
};

struct FoliageInputInstance {
  pos_yaw: vec4<f32>,        // (px, py, pz, yaw)
  scale_kind: vec4<f32>,     // (sx, sy, sz, kind)
};

struct FoliageVisibleInstance {
  pos_sway_x: vec4<f32>,     // (px, py, pz, sway_x)
  scale_sway_z: vec4<f32>,   // (sx, sy, sz, sway_z)
  yaw_bend_kind: vec4<f32>,  // (yaw, trample_bend, kind, lod_fade)
};

struct DrawIndexedIndirectArgs {
  index_count: u32,
  instance_count: atomic<u32>,
  first_index: u32,
  base_vertex: i32,
  first_instance: u32,
};

@group(0) @binding(0) var<uniform> params: FoliageComputeParams;
@group(0) @binding(1) var<storage, read> src_instances: array<FoliageInputInstance>;
@group(0) @binding(2) var<storage, read_write> visible_instances: array<FoliageVisibleInstance>;
@group(0) @binding(3) var<storage, read_write> indirect_args: DrawIndexedIndirectArgs;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let total = min(params.counts.x, arrayLength(&src_instances));
  var is_vis = false;
  var out_inst: FoliageVisibleInstance;
  if (idx < total) {
    let inst = src_instances[idx];
    let pos = inst.pos_yaw.xyz;
    let to_cam = pos - params.cam_pos_dist.xyz;
    let dist_sq = dot(to_cam, to_cam);
    let max_dist = max(4.0, params.cam_pos_dist.w);
    if (dist_sq <= max_dist * max_dist) {
      is_vis = true;
      let dist = sqrt(dist_sq);
      let lod_fade = clamp(1.0 - (dist / max_dist - 0.72) / 0.28, 0.0, 1.0);

      // Multi-frequency travelling gust wind wave
      let t = params.time_wind.x;
      let w_amp = params.time_wind.y;
      let w_dir = vec2<f32>(params.time_wind.z, params.time_wind.w);
      let phase = dot(pos.xz, w_dir) * 0.24 - t * 2.4 + f32(idx & 63u) * 0.13;
      let gust = sin(phase) * 0.65 + sin(phase * 2.13 + 1.1) * 0.35;
      var sway_x = w_dir.x * gust * w_amp * 0.38;
      var sway_z = w_dir.y * gust * w_amp * 0.38;

      // Player / vehicle radial trample deflection
      let to_trample = pos.xz - params.trample_pos_rad.xz;
      let tr_r = max(0.01, params.trample_pos_rad.w);
      let tr_d_sq = dot(to_trample, to_trample);
      var bend = 0.0;
      if (tr_d_sq < tr_r * tr_r) {
        let tr_d = sqrt(tr_d_sq);
        bend = 1.0 - tr_d / tr_r;
        let push = to_trample / max(0.001, tr_d);
        sway_x = sway_x + push.x * bend * 0.85;
        sway_z = sway_z + push.y * bend * 0.85;
      }

      out_inst = FoliageVisibleInstance(
        vec4<f32>(pos, sway_x),
        vec4<f32>(inst.scale_kind.xyz, sway_z),
        vec4<f32>(inst.pos_yaw.w, bend, inst.scale_kind.w, lod_fade),
      );
    }
  }
${useSubgroups ? `  let vis_u32 = select(0u, 1u, is_vis);
  let sg_total = subgroupAdd(vis_u32);
  let sg_offset = subgroupExclusiveAdd(vis_u32);
  var sg_base = 0u;
  if (subgroupElect() && sg_total > 0u) {
    sg_base = atomicAdd(&indirect_args.instance_count, sg_total);
  }
  sg_base = subgroupBroadcastFirst(sg_base);
  if (is_vis) {
    let out_slot = sg_base + sg_offset;
    if (out_slot < arrayLength(&visible_instances)) {
      visible_instances[out_slot] = out_inst;
    }
  }` : `  if (is_vis) {
    let out_slot = atomicAdd(&indirect_args.instance_count, 1u);
    if (out_slot < arrayLength(&visible_instances)) {
      visible_instances[out_slot] = out_inst;
    }
  }`}
}
`;
}

const FLINT_COMPUTE_FOLIAGE_WGSL = buildFoliageComputeWGSL(false);
const FLINT_COMPUTE_FOLIAGE_SUBGROUPS_WGSL = buildFoliageComputeWGSL(true);

const FLINT_COMPUTE_PARTICLES_64K_WGSL = /* wgsl */ `
struct Particles64kParams {
  dt_time_grav_wind: vec4<f32>, // (dt, time, gravity_y, wind_strength)
  wind_dir_count: vec4<f32>,    // (wx, wy, wz, active_count)
  emitter_pos_rad: vec4<f32>,   // (ex, ey, ez, emitter_radius)
  audio_beat_ground: vec4<f32>, // (beat_pulse, sub_band, ground_y, drag)
};

struct GpuParticle64k {
  pos_life: vec4<f32>,   // (x, y, z, remaining_life_sec)
  vel_size: vec4<f32>,   // (vx, vy, vz, size_m)
  color_seed: vec4<f32>, // (r, g, b, seed_phase)
};

@group(0) @binding(0) var<uniform> sim: Particles64kParams;
@group(0) @binding(1) var<storage, read_write> particles: array<GpuParticle64k>;

fn flint_hash_u32(x_in: u32) -> u32 {
  var x = x_in;
  x = x ^ (x >> 16u);
  x = x * 0x7feb352du;
  x = x ^ (x >> 15u);
  x = x * 0x846ca68bu;
  x = x ^ (x >> 16u);
  return x;
}

fn flint_hash_f32(x: u32) -> f32 {
  return f32(flint_hash_u32(x) & 0x00ffffffu) * (1.0 / 16777216.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let max_count = min(u32(sim.wind_dir_count.w), arrayLength(&particles));
  if (idx >= max_count) {
    return;
  }
  var p = particles[idx];
  let dt = clamp(sim.dt_time_grav_wind.x, 0.0, 0.05);
  let t = sim.dt_time_grav_wind.y;
  let beat_boost = 1.0 + sim.audio_beat_ground.x * 0.65 + sim.audio_beat_ground.y * 0.4;

  // Curl-inspired divergence-free 3D turbulence + directional wind
  let ph = p.color_seed.w + t * 1.35;
  let curl = vec3<f32>(
    sin(p.pos_life.y * 0.55 + ph) - cos(p.pos_life.z * 0.48 - ph),
    cos(p.pos_life.x * 0.51 + ph * 0.7) * 0.45,
    sin(p.pos_life.x * 0.48 - ph) + cos(p.pos_life.y * 0.55 + ph),
  ) * sim.dt_time_grav_wind.w * 0.45 * beat_boost;

  let drag = clamp(1.0 - sim.audio_beat_ground.w * dt, 0.5, 1.0);
  var vel = p.vel_size.xyz * drag;
  vel.y = vel.y + sim.dt_time_grav_wind.z * dt;
  vel = vel + (sim.wind_dir_count.xyz * sim.dt_time_grav_wind.w * 0.25 + curl) * dt;
  var pos = p.pos_life.xyz + vel * dt;

  // Ground plane elastic bounce
  let ground_y = sim.audio_beat_ground.z;
  if (pos.y < ground_y) {
    pos.y = ground_y;
    vel.y = abs(vel.y) * 0.35;
    vel.x = vel.x * 0.75;
    vel.z = vel.z * 0.75;
  }

  var life = p.pos_life.w - dt;
  if (life <= 0.0) {
    let s0 = idx * 1664525u + u32(t * 1000.0) + 1013904223u;
    let a = flint_hash_f32(s0) * 6.2831853;
    let rad = sqrt(flint_hash_f32(s0 + 17u)) * max(0.5, sim.emitter_pos_rad.w);
    pos = sim.emitter_pos_rad.xyz + vec3<f32>(cos(a) * rad, flint_hash_f32(s0 + 31u) * 2.5, sin(a) * rad);
    vel = vec3<f32>(
      (flint_hash_f32(s0 + 47u) - 0.5) * 1.4,
      0.8 + flint_hash_f32(s0 + 61u) * 2.6 * beat_boost,
      (flint_hash_f32(s0 + 79u) - 0.5) * 1.4,
    );
    life = 1.2 + flint_hash_f32(s0 + 97u) * 2.8;
  }

  p.pos_life = vec4<f32>(pos, life);
  p.vel_size = vec4<f32>(vel, p.vel_size.w);
  particles[idx] = p;
}
`;

const FLINT_COMPUTE_SKINNING_WGSL = /* wgsl */ `
struct SkinComputeParams {
  vertex_count: u32,
  bone_count: u32,
  skin_mode: u32,   // 0 = Linear-Blend Skinning (LBS), 1 = Dual-Quaternion Skinning (DQS)
  instance_offset: u32,
};

struct RestSkinVertex {
  pos_u: vec4<f32>,         // (px, py, pz, u)
  normal_v: vec4<f32>,      // (nx, ny, nz, v)
  joints: vec4<u32>,        // 4 bone indices
  weights: vec4<f32>,       // 4 normalized bone weights
};

struct SkinnedVertexOut {
  pos_u: vec4<f32>,
  normal_v: vec4<f32>,
};

struct DualQuatBone {
  real: vec4<f32>,          // unit rotation quaternion (x, y, z, w)
  dual: vec4<f32>,          // translation dual part (dx, dy, dz, dw)
};

@group(0) @binding(0) var<uniform> cfg: SkinComputeParams;
@group(0) @binding(1) var<storage, read> rest_verts: array<RestSkinVertex>;
@group(0) @binding(2) var<storage, read> bone_mats: array<mat4x4<f32>>;
@group(0) @binding(3) var<storage, read> bone_dqs: array<DualQuatBone>;
@group(0) @binding(4) var<storage, read_write> out_verts: array<SkinnedVertexOut>;

fn quat_rotate_vec(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let total = min(cfg.vertex_count, min(arrayLength(&rest_verts), arrayLength(&out_verts)));
  if (idx >= total) {
    return;
  }
  let rv = rest_verts[idx];
  let p = rv.pos_u.xyz;
  let n = rv.normal_v.xyz;
  let max_bone = max(1u, cfg.bone_count) - 1u;
  let j0 = min(rv.joints.x, max_bone);
  let j1 = min(rv.joints.y, max_bone);
  let j2 = min(rv.joints.z, max_bone);
  let j3 = min(rv.joints.w, max_bone);
  let w = rv.weights;

  var skinned_pos = p;
  var skinned_nrm = n;

  if (cfg.skin_mode == 1u) {
    // Dual-Quaternion Skinning (DQS) with hemisphere sign alignment to prevent candy-wrapper collapse
    let dq0 = bone_dqs[j0];
    let dq1 = bone_dqs[j1];
    let dq2 = bone_dqs[j2];
    let dq3 = bone_dqs[j3];
    let s1 = select(1.0, -1.0, dot(dq0.real, dq1.real) < 0.0);
    let s2 = select(1.0, -1.0, dot(dq0.real, dq2.real) < 0.0);
    let s3 = select(1.0, -1.0, dot(dq0.real, dq3.real) < 0.0);

    var blend_r = dq0.real * w.x + dq1.real * (w.y * s1) + dq2.real * (w.z * s2) + dq3.real * (w.w * s3);
    var blend_d = dq0.dual * w.x + dq1.dual * (w.y * s1) + dq2.dual * (w.z * s2) + dq3.dual * (w.w * s3);
    let inv_len = 1.0 / max(1e-6, length(blend_r));
    blend_r = blend_r * inv_len;
    blend_d = blend_d * inv_len;

    let trans = 2.0 * (blend_r.w * blend_d.xyz - blend_d.w * blend_r.xyz + cross(blend_r.xyz, blend_d.xyz));
    skinned_pos = quat_rotate_vec(blend_r, p) + trans;
    skinned_nrm = normalize(quat_rotate_vec(blend_r, n));
  } else {
    // Linear-Blend Skinning (LBS)
    let m = bone_mats[j0] * w.x + bone_mats[j1] * w.y + bone_mats[j2] * w.z + bone_mats[j3] * w.w;
    skinned_pos = (m * vec4<f32>(p, 1.0)).xyz;
    skinned_nrm = normalize((m * vec4<f32>(n, 0.0)).xyz);
  }

  out_verts[idx] = SkinnedVertexOut(
    vec4<f32>(skinned_pos, rv.pos_u.w),
    vec4<f32>(skinned_nrm, rv.normal_v.w),
  );
}
`;

function _buildWasmMathEnv() {
  const m = Math;
  const ops = {
    sin: m.sin, cos: m.cos, tan: m.tan, asin: m.asin, acos: m.acos, atan: m.atan, atan2: m.atan2,
    pow: m.pow, exp: m.exp, exp2: (x) => m.pow(2, x), expm1: m.expm1, log: m.log, log2: m.log2,
    log10: m.log10, log1p: m.log1p, sqrt: m.sqrt, floor: m.floor, ceil: m.ceil, fabs: m.abs,
    fmod: (a, b) => a % b, hypot: m.hypot, fmin: m.min, fmax: m.max,
    copysign: (x, y) => (y < 0 || (y === 0 && 1 / y < 0) ? -m.abs(x) : m.abs(x)),
    fma: (a, b, c) => a * b + c, trunc: m.trunc, round: m.round, rint: m.round,
  };
  const env = {};
  for (const [k, fn] of Object.entries(ops)) {
    env[k] = fn;
    env[k + "f"] = fn;
  }
  return env;
}

function encodeRemixV2Hash(params) {
  const canonical = { v: 2, ...params };
  const json = JSON.stringify(canonical);
  let b64;
  if (typeof Buffer !== "undefined") {
    b64 = Buffer.from(json, "utf8").toString("base64");
  } else {
    const bytes = new TextEncoder().encode(json);
    let bin = "";
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    b64 = btoa(bin);
  }
  return b64.replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function decodeRemixV2Hash(hashStr) {
  let token = String(hashStr || "").trim();
  if (token.startsWith("#")) token = token.slice(1);
  if (token.includes("remix=")) {
    for (const part of token.split("&")) {
      if (part.startsWith("remix=")) {
        token = part.slice("remix=".length);
        break;
      }
    }
  }
  if (!token) return null;
  const std = token.replace(/-/g, "+").replace(/_/g, "/");
  const padded = std + "=".repeat((4 - (std.length % 4)) % 4);
  let jsonStr;
  if (typeof Buffer !== "undefined") {
    jsonStr = Buffer.from(padded, "base64").toString("utf8");
  } else {
    const bin = atob(padded);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    jsonStr = new TextDecoder().decode(bytes);
  }
  const obj = JSON.parse(jsonStr);
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
    throw new Error("Decoded #remix= payload is not a JSON object");
  }
  return obj;
}

async function loadFlintPcgWasm(wasmSource, opts = {}) {
  const bytes = wasmSource instanceof Uint8Array || wasmSource instanceof ArrayBuffer
    ? wasmSource
    : new Uint8Array(wasmSource);
  const { instance } = await WebAssembly.instantiate(bytes, { env: _buildWasmMathEnv() });
  const ex = instance.exports;
  const worldSize = ex.flint_pcg_world_size();
  const paramsSize = ex.flint_pcg_params_size();
  const heapBase = Number(ex.__heap_base?.value ?? 65536);
  const worldPtr = (Math.max(65536, heapBase) + 63) & ~63;
  const neededBytes = worldPtr + worldSize + 4096;
  if (neededBytes > ex.memory.buffer.byteLength) {
    ex.memory.grow(Math.ceil((neededBytes - ex.memory.buffer.byteLength) / 65536));
  }
  const initialSeed = (opts.seed ?? 1337) >>> 0;
  if (ex.flint_pcg_init(worldPtr, initialSeed) !== 0) {
    throw new Error("flint_pcg_init failed");
  }

  function setParam(nameOrId, value) {
    const pid = typeof nameOrId === "number" ? nameOrId : FLINT_PCG_PARAM_IDS[nameOrId];
    if (pid === undefined) return false;
    return ex.flint_pcg_set_param(worldPtr, pid, Number(value)) === 0;
  }

  function applyRemixParams(params) {
    if (!params || typeof params !== "object") return;
    for (const [k, v] of Object.entries(params)) {
      if (Object.prototype.hasOwnProperty.call(FLINT_PCG_PARAM_IDS, k) && Number.isFinite(Number(v))) {
        setParam(k, Number(v));
      }
    }
  }

  function cook(params) {
    if (params) applyRemixParams(params);
    const triCount = ex.flint_pcg_cook(worldPtr);
    if (triCount < 0) throw new Error("flint_pcg_cook failed: " + triCount);
    const buf = ex.memory.buffer;
    const vertexCount = ex.flint_pcg_vertex_count(worldPtr);
    const indexCount = ex.flint_pcg_index_count(worldPtr);
    const instanceCount = ex.flint_pcg_instance_count(worldPtr);
    const vPtr = ex.flint_pcg_vertex_ptr(worldPtr) >>> 0;
    const iPtr = ex.flint_pcg_index_ptr(worldPtr) >>> 0;
    const instPtr = ex.flint_pcg_instance_ptr(worldPtr) >>> 0;
    const riverPtr = ex.flint_pcg_river_spline_ptr(worldPtr) >>> 0;
    const roadPtr = ex.flint_pcg_road_spline_ptr(worldPtr) >>> 0;
    const hashRaw = ex.flint_pcg_world_hash(worldPtr);
    const worldHash = typeof hashRaw === "bigint" ? hashRaw.toString(16) : String(hashRaw >>> 0);
    return {
      triCount,
      vertexCount,
      indexCount,
      instanceCount,
      worldHash,
      vertices: new Float32Array(buf, vPtr, vertexCount * 12),
      indices: new Uint32Array(buf, iPtr, indexCount),
      instances: new Float32Array(buf, instPtr, instanceCount * 12),
      riverSpline: new Float32Array(buf, riverPtr, 64 * 4),
      roadSpline: new Float32Array(buf, roadPtr, 64 * 4),
    };
  }

  return {
    exports: ex,
    memory: ex.memory,
    worldPtr,
    worldSize,
    paramsSize,
    setParam,
    applyRemixParams,
    cook,
    sampleHeight: (x, z) => ex.flint_pcg_sample_height(worldPtr, Number(x), Number(z)),
    evalSdf: (x, y, z) => ex.flint_pcg_eval_sdf(worldPtr, Number(x), Number(y), Number(z)),
  };
}

function _bufUsage() {
  return typeof GPUBufferUsage !== "undefined"
    ? GPUBufferUsage
    : { UNIFORM: 64, STORAGE: 128, COPY_DST: 8, COPY_SRC: 4, INDIRECT: 256, VERTEX: 32, INDEX: 16 };
}

async function _createValidatedComputeShaderModule(device, descriptor, fallbackLabel = "flint-compute-wgsl") {
  const label = (descriptor && descriptor.label) ? descriptor.label : fallbackLabel;
  const hasScope = typeof device.pushErrorScope === "function" && typeof device.popErrorScope === "function";
  if (hasScope) device.pushErrorScope("validation");
  const mod = device.createShaderModule({ ...descriptor, label });
  const scopeErr = hasScope ? await device.popErrorScope() : null;
  if (mod && typeof mod.getCompilationInfo === "function") {
    const info = await mod.getCompilationInfo();
    const msgs = Array.isArray(info && info.messages) ? info.messages : [];
    const errors = msgs.filter((m) => m && m.type === "error");
    if (errors.length > 0) {
      const formatted = errors
        .map((m) => `line ${m.lineNum ?? "?"}:${m.linePos ?? "?"}: ${m.message}`)
        .join("; ");
      const err = new Error(`[Flint WebGPU Compute] WGSL compilation error in '${label}': ${formatted}`);
      console.error(err.message);
      throw err;
    }
  }
  if (scopeErr) {
    const err = new Error(`[Flint WebGPU Compute] Shader module validation error in '${label}': ${scopeErr.message || scopeErr}`);
    console.error(err.message);
    throw err;
  }
  return mod;
}

async function createFlintWebGPUComputeEngine(device, opts = {}) {
  if (!device) throw new Error("WebGPU device is required for createFlintWebGPUComputeEngine");
  const BU = _bufUsage();
  const maxParticles = Math.max(64, Math.min(262144, opts.particleCount ?? FLINT_COMPUTE_PARTICLE_COUNT_64K));
  const maxFoliage = Math.max(64, opts.maxFoliage ?? 16384);
  const maxSkinVerts = Math.max(64, opts.maxSkinVerts ?? 8192);
  const maxBones = Math.max(4, opts.maxBones ?? 128);

  const wantSubgroups = opts.subgroups !== false && Boolean(opts.subgroups === true || device.features?.has?.("subgroups"));
  let foliageUsesSubgroups = false;
  let foliageMod = null;
  if (wantSubgroups) {
    try {
      foliageMod = await _createValidatedComputeShaderModule(device, { label: "flint-compute-foliage-subgroups", code: FLINT_COMPUTE_FOLIAGE_SUBGROUPS_WGSL });
      foliageUsesSubgroups = true;
    } catch (_sgErr) {
      foliageMod = null;
      foliageUsesSubgroups = false;
    }
  }
  const [resolvedFoliageMod, particlesMod, skinningMod] = await Promise.all([
    foliageMod ? Promise.resolve(foliageMod) : _createValidatedComputeShaderModule(device, { label: "flint-compute-foliage", code: FLINT_COMPUTE_FOLIAGE_WGSL }),
    _createValidatedComputeShaderModule(device, { label: "flint-compute-particles-64k", code: FLINT_COMPUTE_PARTICLES_64K_WGSL }),
    _createValidatedComputeShaderModule(device, { label: "flint-compute-skinning", code: FLINT_COMPUTE_SKINNING_WGSL }),
  ]);

  const [foliagePipeline, particles64kPipeline, skinningPipeline] = await Promise.all([
    device.createComputePipelineAsync({ label: foliageUsesSubgroups ? "flint-foliage-sg-pipe" : "flint-foliage-pipe", layout: "auto", compute: { module: resolvedFoliageMod, entryPoint: "main" } }),
    device.createComputePipelineAsync({ label: "flint-particles-64k-pipe", layout: "auto", compute: { module: particlesMod, entryPoint: "main" } }),
    device.createComputePipelineAsync({ label: "flint-skinning-pipe", layout: "auto", compute: { module: skinningMod, entryPoint: "main" } }),
  ]);

  // Foliage buffers
  const foliageParamsBuf = device.createBuffer({ size: 64, usage: BU.UNIFORM | BU.COPY_DST });
  const foliageSrcBuf = device.createBuffer({ size: maxFoliage * 32, usage: BU.STORAGE | BU.COPY_DST });
  const foliageVisBuf = device.createBuffer({ size: maxFoliage * 48, usage: BU.STORAGE | BU.COPY_SRC });
  const foliageIndirectBuf = device.createBuffer({ size: 20, usage: BU.STORAGE | BU.INDIRECT | BU.COPY_DST });

  // 64K particle buffers (48 B per particle -> 3 MiB @ 65,536 particles)
  const particleParamsBuf = device.createBuffer({ size: 64, usage: BU.UNIFORM | BU.COPY_DST });
  const particleBuf = device.createBuffer({ size: maxParticles * 48, usage: BU.STORAGE | BU.COPY_DST | BU.COPY_SRC });

  // Skinning buffers (LBS mat4 + DQS dual-quat palette)
  const skinParamsBuf = device.createBuffer({ size: 16, usage: BU.UNIFORM | BU.COPY_DST });
  const skinRestBuf = device.createBuffer({ size: maxSkinVerts * 64, usage: BU.STORAGE | BU.COPY_DST });
  const skinBoneMatBuf = device.createBuffer({ size: maxBones * 64, usage: BU.STORAGE | BU.COPY_DST });
  const skinBoneDqBuf = device.createBuffer({ size: maxBones * 32, usage: BU.STORAGE | BU.COPY_DST });
  const skinOutBuf = device.createBuffer({ size: maxSkinVerts * 32, usage: BU.STORAGE | BU.VERTEX | BU.COPY_SRC });

  const foliageBg = device.createBindGroup({
    layout: foliagePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: foliageParamsBuf } },
      { binding: 1, resource: { buffer: foliageSrcBuf } },
      { binding: 2, resource: { buffer: foliageVisBuf } },
      { binding: 3, resource: { buffer: foliageIndirectBuf } },
    ],
  });
  const particlesBg = device.createBindGroup({
    layout: particles64kPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: particleParamsBuf } },
      { binding: 1, resource: { buffer: particleBuf } },
    ],
  });
  const skinBg = device.createBindGroup({
    layout: skinningPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: skinParamsBuf } },
      { binding: 1, resource: { buffer: skinRestBuf } },
      { binding: 2, resource: { buffer: skinBoneMatBuf } },
      { binding: 3, resource: { buffer: skinBoneDqBuf } },
      { binding: 4, resource: { buffer: skinOutBuf } },
    ],
  });

  // Dynamic PCG mesh GPU buffers updated live on `#remix=` slider drag
  let pcgVertBuf = null;
  let pcgVertCap = 0;
  let pcgIdxBuf = null;
  let pcgIdxCap = 0;
  let pcgInstBuf = null;
  let pcgInstCap = 0;
  let lastPcgHash = "";
  let splatSortPipeline = null;
  let splatSortBindGroupLayout = null;
  let splatSortUsesDynamicOffset = false;
  try {
    const COMPUTE_VIS = (typeof GPUShaderStage !== "undefined" && GPUShaderStage.COMPUTE) ? GPUShaderStage.COMPUTE : 0x4;
    if (typeof device.createBindGroupLayout === "function" && typeof device.createPipelineLayout === "function") {
      splatSortBindGroupLayout = device.createBindGroupLayout({
        label: "flint-3dgs-sort-bgl",
        entries: [
          { binding: 0, visibility: COMPUTE_VIS, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 48 } },
          { binding: 1, visibility: COMPUTE_VIS, buffer: { type: "read-only-storage" } },
          { binding: 2, visibility: COMPUTE_VIS, buffer: { type: "storage" } },
          { binding: 3, visibility: COMPUTE_VIS, buffer: { type: "storage" } },
        ],
      });
      const splatSortPipelineLayout = device.createPipelineLayout({
        label: "flint-3dgs-sort-pl",
        bindGroupLayouts: [splatSortBindGroupLayout],
      });
      const splatSortMod = await _createValidatedComputeShaderModule(
        device,
        { label: "flint-compute-3dgs-sort", code: FLINT_COMPUTE_3DGS_SORT_WGSL }
      );
      splatSortPipeline = await device.createComputePipelineAsync({
        layout: splatSortPipelineLayout,
        compute: { module: splatSortMod, entryPoint: "main" },
      });
      splatSortUsesDynamicOffset = true;
    } else {
      const splatSortMod = await _createValidatedComputeShaderModule(
        device,
        { label: "flint-compute-3dgs-sort", code: FLINT_COMPUTE_3DGS_SORT_WGSL }
      );
      splatSortPipeline = await device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: splatSortMod, entryPoint: "main" },
      });
    }
  } catch (sortErr) {
    if (sortErr && typeof sortErr.message === "string" && (sortErr.message.includes("WGSL compilation error") || sortErr.message.includes("Shader module validation error"))) {
      throw sortErr;
    }
    console.warn("[Flint WebGPU Compute] 3DGS sort pipeline unavailable:", sortErr);
  }
  const splatParamAlign = Math.max(256, Number(device.limits?.minUniformBufferOffsetAlignment || 256));
  let splatSortParamsCap = splatParamAlign * 4;
  let splatSortParamsBuf = device.createBuffer({ size: splatSortParamsCap, usage: BU.UNIFORM | BU.COPY_DST });
  let splatSortKeysBuf = null;
  let splatSortKeysCap = 0;
  let cachedSplatSortBg = null;
  let cachedSplatSortKey = { paramsBuf: null, dataBuf: null, keysBuf: null, idxBuf: null };
  let cachedStaticSplatSortBgs = [];
  let cachedStaticSplatSortPasses = 0;
  // Pre-allocated CPU scratch buffers (zero per-frame allocations)
  const foliageParamsBufCpu = new ArrayBuffer(64);
  const foliageParamsF32 = new Float32Array(foliageParamsBufCpu);
  const foliageParamsU32 = new Uint32Array(foliageParamsBufCpu);
  const foliageResetIndirect = new Uint32Array(5);
  const particleParamsF32 = new Float32Array(16);
  const skinCfgU32 = new Uint32Array(4);
  let splatAllParams = new Uint8Array(splatSortParamsCap);
  let splatAllParamsF32 = new Float32Array(splatAllParams.buffer);
  let splatAllParamsU32 = new Uint32Array(splatAllParams.buffer);
  const splatPassStages = [];
  let pcgPackedFoliage = null;
  let stats = {
    foliageDispatches: 0,
    particleDispatches: 0,
    skinDispatches: 0,
    splatSortDispatches: 0,
    splatSortBindGroupCreates: 0,
    pcgUploads: 0,
    lastUploadBytes: 0,
  };

  function _resolveSharedPass(encoder, optsObj) {
    if (optsObj && optsObj.pass && typeof optsObj.pass.dispatchWorkgroups === "function") return optsObj.pass;
    if (encoder && typeof encoder.beginComputePass !== "function" && typeof encoder.dispatchWorkgroups === "function") return encoder;
    return null;
  }

  function uploadPcgWorldToGpu(pcgResult) {
    const vBytes = Math.max(48, pcgResult.vertices.byteLength);
    const iBytes = Math.max(12, pcgResult.indices.byteLength);
    const instBytes = Math.max(48, pcgResult.instances.byteLength);
    if (!pcgVertBuf || vBytes > pcgVertCap) {
      if (pcgVertBuf && pcgVertBuf.destroy) pcgVertBuf.destroy();
      pcgVertCap = Math.ceil(vBytes / 4096) * 4096;
      pcgVertBuf = device.createBuffer({ size: pcgVertCap, usage: BU.VERTEX | BU.STORAGE | BU.COPY_DST });
    }
    if (!pcgIdxBuf || iBytes > pcgIdxCap) {
      if (pcgIdxBuf && pcgIdxBuf.destroy) pcgIdxBuf.destroy();
      pcgIdxCap = Math.ceil(iBytes / 4096) * 4096;
      pcgIdxBuf = device.createBuffer({ size: pcgIdxCap, usage: BU.INDEX | BU.COPY_DST });
    }
    if (!pcgInstBuf || instBytes > pcgInstCap) {
      if (pcgInstBuf && pcgInstBuf.destroy) pcgInstBuf.destroy();
      pcgInstCap = Math.ceil(instBytes / 4096) * 4096;
      pcgInstBuf = device.createBuffer({ size: pcgInstCap, usage: BU.STORAGE | BU.COPY_DST });
    }

    device.queue.writeBuffer(pcgVertBuf, 0, pcgResult.vertices.buffer, pcgResult.vertices.byteOffset, pcgResult.vertices.byteLength);
    device.queue.writeBuffer(pcgIdxBuf, 0, pcgResult.indices.buffer, pcgResult.indices.byteOffset, pcgResult.indices.byteLength);
    if (pcgResult.instances.byteLength > 0) {
      device.queue.writeBuffer(pcgInstBuf, 0, pcgResult.instances.buffer, pcgResult.instances.byteOffset, pcgResult.instances.byteLength);
    }

    // Also mirror scattered foliage transforms into `foliageSrcBuf` (pos_yaw + scale_kind)
    const nInst = Math.min(maxFoliage, pcgResult.instanceCount);
    if (nInst > 0) {
      if (!pcgPackedFoliage || pcgPackedFoliage.length < nInst * 8) {
        pcgPackedFoliage = new Float32Array(nInst * 8);
      }
      const packed = pcgPackedFoliage;
      for (let i = 0; i < nInst; i++) {
        const s = i * 12;
        const d = i * 8;
        packed[d + 0] = pcgResult.instances[s + 2]; // px
        packed[d + 1] = pcgResult.instances[s + 3]; // py
        packed[d + 2] = pcgResult.instances[s + 4]; // pz
        packed[d + 3] = 2.0 * Math.atan2(pcgResult.instances[s + 6], pcgResult.instances[s + 8]); // yaw
        packed[d + 4] = pcgResult.instances[s + 9]; // sx
        packed[d + 5] = pcgResult.instances[s + 10]; // sy
        packed[d + 6] = pcgResult.instances[s + 11]; // sz
        packed[d + 7] = pcgResult.instances[s + 0]; // kind
      }
      device.queue.writeBuffer(foliageSrcBuf, 0, packed.buffer, packed.byteOffset, nInst * 8 * 4);
    }

    lastPcgHash = pcgResult.worldHash || "";
    const uploadBytes = pcgResult.vertices.byteLength + pcgResult.indices.byteLength + pcgResult.instances.byteLength;
    stats.pcgUploads += 1;
    stats.lastUploadBytes = uploadBytes;
    return {
      vertexBuffer: pcgVertBuf,
      indexBuffer: pcgIdxBuf,
      instanceBuffer: pcgInstBuf,
      vertexCount: pcgResult.vertexCount,
      indexCount: pcgResult.indexCount,
      instanceCount: pcgResult.instanceCount,
      worldHash: lastPcgHash,
      uploadBytes,
    };
  }

  function dispatchFoliage(encoder, optsF = {}) {
    const total = Math.min(maxFoliage, Math.max(0, optsF.instanceCount ?? 1024));
    const indexCount = optsF.indexCount ?? 15;
    foliageParamsF32[0] = optsF.time ?? 0;
    foliageParamsF32[1] = optsF.windStrength ?? 0.5;
    foliageParamsF32[2] = optsF.windDirX ?? 1.0;
    foliageParamsF32[3] = optsF.windDirZ ?? 0.2;
    foliageParamsF32[4] = optsF.camX ?? 0;
    foliageParamsF32[5] = optsF.camY ?? 6;
    foliageParamsF32[6] = optsF.camZ ?? 14;
    foliageParamsF32[7] = optsF.maxCullDist ?? 96;
    foliageParamsF32[8] = optsF.trampleX ?? 0;
    foliageParamsF32[9] = optsF.trampleY ?? 0;
    foliageParamsF32[10] = optsF.trampleZ ?? 0;
    foliageParamsF32[11] = optsF.trampleRadius ?? 1.8;
    foliageParamsU32[12] = total;
    foliageParamsU32[13] = indexCount;
    foliageParamsU32[14] = 0;
    foliageParamsU32[15] = 0;
    device.queue.writeBuffer(foliageParamsBuf, 0, foliageParamsBufCpu);
    // Reset DrawIndexedIndirectArgs: instance_count = 0
    foliageResetIndirect[0] = indexCount;
    foliageResetIndirect[1] = 0;
    foliageResetIndirect[2] = 0;
    foliageResetIndirect[3] = 0;
    foliageResetIndirect[4] = 0;
    device.queue.writeBuffer(foliageIndirectBuf, 0, foliageResetIndirect);

    const wg = Math.ceil(total / 64);
    if (wg > 0) {
      const sharedPass = _resolveSharedPass(encoder, optsF);
      const pass = sharedPass || encoder.beginComputePass({ label: "flint-foliage-compute" });
      pass.setPipeline(foliagePipeline);
      pass.setBindGroup(0, foliageBg);
      pass.dispatchWorkgroups(wg);
      if (!sharedPass) pass.end();
      stats.foliageDispatches += 1;
    }
    return { workgroups: wg, instanceCount: total, indirectBuffer: foliageIndirectBuf, visibleBuffer: foliageVisBuf };
  }

  function dispatchParticles64K(encoder, optsP = {}) {
    const count = Math.min(maxParticles, Math.max(0, optsP.count ?? maxParticles));
    particleParamsF32[0] = optsP.dt ?? (1 / 60);
    particleParamsF32[1] = optsP.time ?? 0;
    particleParamsF32[2] = optsP.gravityY ?? -2.2;
    particleParamsF32[3] = optsP.windStrength ?? 0.6;
    particleParamsF32[4] = optsP.windDirX ?? 1.0;
    particleParamsF32[5] = optsP.windDirY ?? 0.1;
    particleParamsF32[6] = optsP.windDirZ ?? 0.3;
    particleParamsF32[7] = count;
    particleParamsF32[8] = optsP.emitterX ?? 0;
    particleParamsF32[9] = optsP.emitterY ?? 1.5;
    particleParamsF32[10] = optsP.emitterZ ?? 0;
    particleParamsF32[11] = optsP.emitterRadius ?? 18.0;
    particleParamsF32[12] = optsP.beatPulse ?? 0.0;
    particleParamsF32[13] = optsP.subBand ?? 0.0;
    particleParamsF32[14] = optsP.groundY ?? 0.0;
    particleParamsF32[15] = optsP.drag ?? 0.45;
    device.queue.writeBuffer(particleParamsBuf, 0, particleParamsF32);

    const wg = Math.ceil(count / 64);
    if (wg > 0) {
      const sharedPass = _resolveSharedPass(encoder, optsP);
      const pass = sharedPass || encoder.beginComputePass({ label: "flint-particles-64k-compute" });
      pass.setPipeline(particles64kPipeline);
      pass.setBindGroup(0, particlesBg);
      pass.dispatchWorkgroups(wg);
      if (!sharedPass) pass.end();
      stats.particleDispatches += 1;
    }
    return { workgroups: wg, count, buffer: particleBuf };
  }

  const owned = new Set();
  let restCount = 0;
  function uploadSkinRest(vertices) {
    if (!ArrayBuffer.isView(vertices) || !vertices.byteLength || vertices.byteLength % 64 ||
        vertices.byteLength > 64 * maxSkinVerts) throw RangeError("Invalid packed rest vertices");
    device.queue.writeBuffer(skinRestBuf, 0, vertices);
    restCount = vertices.byteLength / 64;
  }
  async function createAnimationClip(config) {
    const clip = await createFlintGpuClip(device, skinBoneMatBuf, config);
    owned.add(clip);
    return clip;
  }
  async function createSurface(config) {
    const surface = await createFlintGpuSurface(device, config);
    owned.add(surface);
    return surface;
  }
  function dispatchSkinning(encoder, optsS = {}) {
    const clip = optsS.clip;
    if (clip && (!owned.has(clip) || clip.palette !== skinBoneMatBuf || !restCount ||
        optsS.boneMatrices || optsS.boneDualQuats || optsS.mode === "dqs" || optsS.mode === FLINT_SKIN_MODE_DQS ||
        (optsS.vertexCount ?? restCount) > restCount)) throw Error("Clip requires this engine's LBS mesh");
    const sharedPass = !clip ? _resolveSharedPass(encoder, optsS) : null;
    if (clip) clip.encode(encoder, optsS.time ?? 0);
    const vertexCount = Math.min(maxSkinVerts, Math.max(0, optsS.vertexCount ?? (restCount || 512)));
    const boneCount = Math.min(maxBones, Math.max(1, clip?.bones ?? optsS.boneCount ?? 32));
    const mode = optsS.mode === "dqs" || optsS.mode === FLINT_SKIN_MODE_DQS ? FLINT_SKIN_MODE_DQS : FLINT_SKIN_MODE_LBS;
    if (optsS.boneMatrices) {
      device.queue.writeBuffer(skinBoneMatBuf, 0, optsS.boneMatrices);
    }
    if (optsS.boneDualQuats) {
      device.queue.writeBuffer(skinBoneDqBuf, 0, optsS.boneDualQuats);
    }
    skinCfgU32[0] = vertexCount;
    skinCfgU32[1] = boneCount;
    skinCfgU32[2] = mode;
    skinCfgU32[3] = optsS.instanceOffset ?? 0;
    device.queue.writeBuffer(skinParamsBuf, 0, skinCfgU32);

    const wg = Math.ceil(vertexCount / 64);
    if (wg > 0) {
      const pass = sharedPass || encoder.beginComputePass({ label: "flint-skinning-compute" });
      pass.setPipeline(skinningPipeline);
      pass.setBindGroup(0, skinBg);
      pass.dispatchWorkgroups(wg);
      if (!sharedPass) pass.end();
      stats.skinDispatches += 1;
    }
    return { workgroups: wg, vertexCount, mode: mode === FLINT_SKIN_MODE_DQS ? "dqs" : "lbs", outputBuffer: skinOutBuf };
  }

  function dispatchSplatSort(encoder, optsG = {}) {
    const count = Math.max(0, optsG.count | 0);
    if (!splatSortPipeline || count <= 1 || !optsG.splatDataBuffer || !optsG.splatIndexBuffer) {
      return { workgroups: 0, count, passes: 0 };
    }
    let paddedN = 1;
    while (paddedN < count) paddedN <<= 1;
    const keysBytes = Math.max(64, paddedN * 4);
    if (!splatSortKeysBuf || keysBytes > splatSortKeysCap) {
      if (splatSortKeysBuf && splatSortKeysBuf.destroy) splatSortKeysBuf.destroy();
      splatSortKeysCap = keysBytes;
      splatSortKeysBuf = device.createBuffer({ size: splatSortKeysCap, usage: BU.STORAGE | BU.COPY_DST });
    }

    // Fuse key generation + all bitonic stages k <= 512 into 1 workgroup-shared-memory dispatch
    // (mode=0), global steps j >= 512 as mode=1, and trailing j = 256..1 merges into 1 local
    // shared-memory dispatch per outer k >= 1024 (mode=2) — cutting global dispatches by >3x..8x.
    splatPassStages.length = 0;
    splatPassStages.push(0, 0, 0);
    for (let k = 1024; k <= paddedN; k <<= 1) {
      for (let j = k >> 1; j >= 512; j >>= 1) {
        splatPassStages.push(k, j, 1);
      }
      splatPassStages.push(k, 256, 2);
    }
    const totalPasses = splatPassStages.length / 3;
    const paramsBytes = totalPasses * splatParamAlign;
    if (paramsBytes > splatSortParamsCap) {
      if (splatSortParamsBuf && splatSortParamsBuf.destroy) splatSortParamsBuf.destroy();
      splatSortParamsCap = paramsBytes;
      splatSortParamsBuf = device.createBuffer({ size: splatSortParamsCap, usage: BU.UNIFORM | BU.COPY_DST });
    }
    if (paramsBytes > splatAllParams.byteLength) {
      splatAllParams = new Uint8Array(splatSortParamsCap);
      splatAllParamsF32 = new Float32Array(splatAllParams.buffer);
      splatAllParamsU32 = new Uint32Array(splatAllParams.buffer);
    }

    const eye = optsG.eye || [0, 0, 0];
    const fwd = optsG.forward || [0, 0, -1];
    const stride = Math.max(4, optsG.vec4Stride || 4);
    const wordsPerSlice = splatParamAlign >> 2;
    for (let pIdx = 0; pIdx < totalPasses; pIdx++) {
      const wOff = pIdx * wordsPerSlice;
      const sOff = pIdx * 3;
      splatAllParamsF32[wOff + 0] = eye[0];
      splatAllParamsF32[wOff + 1] = eye[1];
      splatAllParamsF32[wOff + 2] = eye[2];
      splatAllParamsF32[wOff + 3] = count;
      splatAllParamsF32[wOff + 4] = fwd[0];
      splatAllParamsF32[wOff + 5] = fwd[1];
      splatAllParamsF32[wOff + 6] = fwd[2];
      splatAllParamsF32[wOff + 7] = stride;
      splatAllParamsU32[wOff + 8] = splatPassStages[sOff + 0];
      splatAllParamsU32[wOff + 9] = splatPassStages[sOff + 1];
      splatAllParamsU32[wOff + 10] = paddedN;
      splatAllParamsU32[wOff + 11] = splatPassStages[sOff + 2];
    }
    // Single queue write before encoding any compute passes (zero per-pass overwrite race).
    if (optsG.stageWords) optsG.stageWords(splatSortParamsBuf, 0, splatAllParamsU32, 0, paramsBytes >> 2);
    else device.queue.writeBuffer(splatSortParamsBuf, 0, splatAllParams.buffer, 0, paramsBytes);

    const layout0 = splatSortBindGroupLayout || splatSortPipeline.getBindGroupLayout(0);
    const wg = Math.max(1, Math.ceil(paddedN / 512));
    const buffersChanged =
      cachedSplatSortKey.paramsBuf !== splatSortParamsBuf ||
      cachedSplatSortKey.dataBuf !== optsG.splatDataBuffer ||
      cachedSplatSortKey.keysBuf !== splatSortKeysBuf ||
      cachedSplatSortKey.idxBuf !== optsG.splatIndexBuffer;
    if (splatSortUsesDynamicOffset) {
      if (!cachedSplatSortBg || buffersChanged) {
        cachedSplatSortBg = device.createBindGroup({
          label: "flint-3dgs-sort-dyn-bg",
          layout: layout0,
          entries: [
            { binding: 0, resource: { buffer: splatSortParamsBuf, offset: 0, size: 48 } },
            { binding: 1, resource: { buffer: optsG.splatDataBuffer } },
            { binding: 2, resource: { buffer: splatSortKeysBuf } },
            { binding: 3, resource: { buffer: optsG.splatIndexBuffer } },
          ],
        });
        cachedSplatSortKey = {
          paramsBuf: splatSortParamsBuf,
          dataBuf: optsG.splatDataBuffer,
          keysBuf: splatSortKeysBuf,
          idxBuf: optsG.splatIndexBuffer,
        };
        stats.splatSortBindGroupCreates += 1;
      }
    } else {
      if (buffersChanged || cachedStaticSplatSortPasses !== totalPasses) {
        cachedStaticSplatSortBgs = new Array(totalPasses);
        for (let pIdx = 0; pIdx < totalPasses; pIdx++) {
          const byteOff = pIdx * splatParamAlign;
          cachedStaticSplatSortBgs[pIdx] = device.createBindGroup({
            layout: layout0,
            entries: [
              { binding: 0, resource: { buffer: splatSortParamsBuf, offset: byteOff, size: 48 } },
              { binding: 1, resource: { buffer: optsG.splatDataBuffer } },
              { binding: 2, resource: { buffer: splatSortKeysBuf } },
              { binding: 3, resource: { buffer: optsG.splatIndexBuffer } },
            ],
          });
          stats.splatSortBindGroupCreates += 1;
        }
        cachedSplatSortKey = {
          paramsBuf: splatSortParamsBuf,
          dataBuf: optsG.splatDataBuffer,
          keysBuf: splatSortKeysBuf,
          idxBuf: optsG.splatIndexBuffer,
        };
        cachedStaticSplatSortPasses = totalPasses;
      }
    }
    const sharedPass = _resolveSharedPass(encoder, optsG);
    const chain = sharedPass || (optsG.groupSplatSort !== false ? encoder.beginComputePass({ label: "sortChain" }) : null);
    if (chain) chain.setPipeline(splatSortPipeline);
    for (let pIdx = 0; pIdx < totalPasses; pIdx++) {
      const cPass = chain || encoder.beginComputePass({
        label: pIdx === 0 ? "flint-3dgs-sort-local" : "flint-3dgs-sort-bitonic",
      });
      if (!chain) cPass.setPipeline(splatSortPipeline);
      if (splatSortUsesDynamicOffset) cPass.setBindGroup(0, cachedSplatSortBg, [pIdx * splatParamAlign]);
      else cPass.setBindGroup(0, cachedStaticSplatSortBgs[pIdx]);
      cPass.dispatchWorkgroups(wg);
      if (!chain) cPass.end();
    }
    if (!sharedPass && chain) chain.end();
    stats.splatSortDispatches += 1;
    return {
      workgroups: wg,
      count,
      paddedN,
      passes: totalPasses,
      computePasses: chain ? 1 : totalPasses,
      uniformStride: splatParamAlign,
      dynamicOffset: splatSortUsesDynamicOffset,
      fusedSharedMemory: true,
    };
  }

  function dispose() {
    for (const resource of owned) resource.destroy();
    owned.clear();
    for (const b of [
      foliageParamsBuf, foliageSrcBuf, foliageVisBuf, foliageIndirectBuf,
      particleParamsBuf, particleBuf,
      skinParamsBuf, skinRestBuf, skinBoneMatBuf, skinBoneDqBuf, skinOutBuf,
      pcgVertBuf, pcgIdxBuf, pcgInstBuf,
      splatSortParamsBuf, splatSortKeysBuf,
    ]) {
      if (b && typeof b.destroy === "function") b.destroy();
    }
  }

  return {
    capabilities: {
      foliageIndirectCompute: true,
      foliageSubgroups: foliageUsesSubgroups,
      particles64k: true,
      skinningLbs: true,
      skinningDqs: true,
      splatGpuSort: Boolean(splatSortPipeline),
      splatSharedMemorySort: Boolean(splatSortPipeline),
      sharedComputePass: true,
      liveWasmPcgUpload: true,
      maxParticles,
      maxFoliage,
      maxSkinVerts,
    },
    createSurface,
    createAnimationClip,
    uploadSkinRest,
    uploadPcgWorldToGpu,
    dispatchFoliage,
    dispatchParticles64K,
    dispatchSkinning,
    stagedSplatSort: true,
    dispatchSplatSort,
    getGpuBuffers: () => ({
      foliageIndirectBuf,
      foliageVisBuf,
      particleBuf,
      skinOutBuf,
      pcgVertBuf,
      pcgIdxBuf,
      pcgInstBuf,
    }),
    getStats: () => ({ ...stats, lastPcgHash }),
    dispose,
  };
}

// GPU 3D Gaussian Splatting (3DGS) fused workgroup-shared-memory depth-key + bitonic sort WGSL compute kernels
// Mode 0: fused depth-key generation + local bitonic sort up to k <= 512 (512 elements per 256-thread workgroup)
// Mode 1: global compare-exchange step for j >= 512 (every thread handles 1 pair, 0 idle lanes)
// Mode 2: fused local bitonic merge for j = 256..1 within 512-element shared memory tile
const FLINT_COMPUTE_3DGS_SORT_WGSL = /* wgsl */ `
struct SplatSortParams {
  cam_eye_count: vec4<f32>,  // (eye.x, eye.y, eye.z, count)
  cam_fwd_stride: vec4<f32>, // (fwd.x, fwd.y, fwd.z, vec4_stride)
  stage_step: vec4<u32>,     // (k_stage, j_step, padded_n, mode: 0=local_keys_sort, 1=global_step, 2=local_merge)
};

@group(0) @binding(0) var<uniform> params: SplatSortParams;
@group(0) @binding(1) var<storage, read> splat_data: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> sort_keys: array<f32>;
@group(0) @binding(3) var<storage, read_write> sort_indices: array<u32>;

var<workgroup> sh_keys: array<f32, 512>;
var<workgroup> sh_idx: array<u32, 512>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let tid = lid.x;
  let padded_n = params.stage_step.z;
  let mode = params.stage_step.w;

  if (mode == 0u) {
    let base = wid.x * 512u;
    let g0 = base + tid;
    let g1 = base + tid + 256u;
    let count = u32(params.cam_eye_count.w);
    let stride = max(4u, u32(params.cam_fwd_stride.w));
    let eye = params.cam_eye_count.xyz;
    let fwd = params.cam_fwd_stride.xyz;

    if (g0 < count) {
      sh_keys[tid] = dot(splat_data[g0 * stride].xyz - eye, fwd);
    } else {
      sh_keys[tid] = -1e30;
    }
    sh_idx[tid] = g0;

    if (g1 < count) {
      sh_keys[tid + 256u] = dot(splat_data[g1 * stride].xyz - eye, fwd);
    } else {
      sh_keys[tid + 256u] = -1e30;
    }
    sh_idx[tid + 256u] = g1;
    workgroupBarrier();

    let local_max = min(512u, padded_n);
    for (var k = 2u; k <= local_max; k = k << 1u) {
      for (var j = k >> 1u; j > 0u; j = j >> 1u) {
        let lo_mask = j - 1u;
        let p = ((tid & ~lo_mask) << 1u) | (tid & lo_mask);
        let q = p | j;
        let ascending = ((base + p) & k) == 0u;
        let ka = sh_keys[p];
        let kb = sh_keys[q];
        let should_swap = select(ka > kb, ka < kb, ascending);
        if (should_swap) {
          sh_keys[p] = kb;
          sh_keys[q] = ka;
          let ia = sh_idx[p];
          sh_idx[p] = sh_idx[q];
          sh_idx[q] = ia;
        }
        workgroupBarrier();
      }
    }

    if (g0 < padded_n) {
      sort_keys[g0] = sh_keys[tid];
      sort_indices[g0] = sh_idx[tid];
    }
    if (g1 < padded_n) {
      sort_keys[g1] = sh_keys[tid + 256u];
      sort_indices[g1] = sh_idx[tid + 256u];
    }
    return;
  }

  if (mode == 2u) {
    let base = wid.x * 512u;
    let g0 = base + tid;
    let g1 = base + tid + 256u;
    if (g0 < padded_n) {
      sh_keys[tid] = sort_keys[g0];
      sh_idx[tid] = sort_indices[g0];
    } else {
      sh_keys[tid] = -1e30;
      sh_idx[tid] = g0;
    }
    if (g1 < padded_n) {
      sh_keys[tid + 256u] = sort_keys[g1];
      sh_idx[tid + 256u] = sort_indices[g1];
    } else {
      sh_keys[tid + 256u] = -1e30;
      sh_idx[tid + 256u] = g1;
    }
    workgroupBarrier();

    let k = params.stage_step.x;
    for (var j = 256u; j > 0u; j = j >> 1u) {
      let lo_mask = j - 1u;
      let p = ((tid & ~lo_mask) << 1u) | (tid & lo_mask);
      let q = p | j;
      let ascending = ((base + p) & k) == 0u;
      let ka = sh_keys[p];
      let kb = sh_keys[q];
      let should_swap = select(ka > kb, ka < kb, ascending);
      if (should_swap) {
        sh_keys[p] = kb;
        sh_keys[q] = ka;
        let ia = sh_idx[p];
        sh_idx[p] = sh_idx[q];
        sh_idx[q] = ia;
      }
      workgroupBarrier();
    }

    if (g0 < padded_n) {
      sort_keys[g0] = sh_keys[tid];
      sort_indices[g0] = sh_idx[tid];
    }
    if (g1 < padded_n) {
      sort_keys[g1] = sh_keys[tid + 256u];
      sort_indices[g1] = sh_idx[tid + 256u];
    }
    return;
  }

  // Mode 1: Global bitonic compare-exchange for j >= 512 (each thread handles 1 pair)
  let k = params.stage_step.x;
  let j = params.stage_step.y;
  let gtid = gid.x;
  let lo_mask = j - 1u;
  let p = ((gtid & ~lo_mask) << 1u) | (gtid & lo_mask);
  let q = p | j;
  if (q < padded_n) {
    let ascending = (p & k) == 0u;
    let ka = sort_keys[p];
    let kb = sort_keys[q];
    let should_swap = select(ka > kb, ka < kb, ascending);
    if (should_swap) {
      let ia = sort_indices[p];
      sort_keys[p] = kb;
      sort_keys[q] = ka;
      sort_indices[p] = sort_indices[q];
      sort_indices[q] = ia;
    }
  }
}
`;

const FlintWebGPUCompute = {
  FLINT_COMPUTE_PARTICLE_COUNT_64K,
  FLINT_SKIN_MODE_LBS,
  FLINT_SKIN_MODE_DQS,
  FLINT_PCG_PARAM_IDS,
  buildFoliageComputeWGSL,
  FLINT_COMPUTE_FOLIAGE_WGSL,
  FLINT_COMPUTE_FOLIAGE_SUBGROUPS_WGSL,
  FLINT_COMPUTE_PARTICLES_64K_WGSL,
  FLINT_COMPUTE_SKINNING_WGSL,
  FLINT_COMPUTE_3DGS_SORT_WGSL,
  encodeRemixV2Hash,
  decodeRemixV2Hash,
  loadFlintPcgWasm,
  createFlintWebGPUComputeEngine,
};

if (typeof globalThis !== "undefined") {
  globalThis.FlintWebGPUCompute = FlintWebGPUCompute;
  globalThis.loadFlintPcgWasm = loadFlintPcgWasm;
  globalThis.createFlintWebGPUComputeEngine = createFlintWebGPUComputeEngine;
  globalThis.encodeRemixV2Hash = encodeRemixV2Hash;
  globalThis.decodeRemixV2Hash = decodeRemixV2Hash;
}
if (typeof module !== "undefined" && module.exports) {
  module.exports = FlintWebGPUCompute;
}
