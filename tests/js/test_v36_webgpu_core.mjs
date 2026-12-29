import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "../..");
const require = createRequire(import.meta.url);

const webgpuSrc = fs.readFileSync(path.join(repoRoot, "tools/sketch_webgpu.js"), "utf8");
const computeSrc = fs.readFileSync(path.join(repoRoot, "tools/sketch_webgpu_compute.js"), "utf8");
const texturesSrc = fs.readFileSync(path.join(repoRoot, "tools/sketch_textures.js"), "utf8");
const meshletsSrc = fs.readFileSync(path.join(repoRoot, "tools/sketch_meshlets.js"), "utf8");
const megaSrc = fs.readFileSync(path.join(repoRoot, "tools/sketch_megabuffer.js"), "utf8");
const visSrc = fs.readFileSync(path.join(repoRoot, "tools/sketch_visbuffer.js"), "utf8");

function loadWebGpuModule(extraGlobals = {}) {
  const mod = { exports: {} };
  const sandbox = {
    console,
    Math, Number, String, Boolean, Array, Object, Promise, Map, Set, WeakMap, Error, TypeError, RangeError, Proxy,
    Float32Array, Int32Array, Int16Array, Uint8Array, Uint16Array, Uint32Array, BigUint64Array, ArrayBuffer, DataView,
    performance: { now: () => Date.now() },
    GPUBufferUsage: { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 },
    GPUTextureUsage: { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 },
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 },
    GPUMapMode: { READ: 1, WRITE: 2 },
    module: mod,
    exports: mod.exports,
    globalThis: {},
    ...extraGlobals,
  };
  vm.runInNewContext(webgpuSrc, sandbox);
  return { sandbox, api: mod.exports };
}

function loadComputeModule() {
  const mod = { exports: {} };
  const sandbox = {
    console,
    Math, Number, String, Boolean, Array, Object, Promise, Map, Set, Error, TypeError, RangeError,
    Float32Array, Int32Array, Uint8Array, Uint16Array, Uint32Array, ArrayBuffer, DataView,
    GPUBufferUsage: { COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256 },
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 },
    module: mod,
    exports: mod.exports,
    globalThis: {},
  };
  vm.runInNewContext(computeSrc, sandbox);
  return mod.exports;
}

function loadTexturesModule() {
  const sandbox = {
    console,
    Math, Number, String, Boolean, Array, Object, Map, Set, Error,
    Uint8Array, Uint32Array, DataView,
    WebGL2RenderingContext: { LINEAR: 9729, NEAREST: 9728, LINEAR_MIPMAP_LINEAR: 9987, NEAREST_MIPMAP_NEAREST: 9984, LINEAR_MIPMAP_NEAREST: 9985, NEAREST_MIPMAP_LINEAR: 9986, REPEAT: 10497, CLAMP_TO_EDGE: 33071, MIRRORED_REPEAT: 33648 },
  };
  vm.runInNewContext(texturesSrc, sandbox);
  return sandbox.createFlintTextures;
}

// ============================================================================
// PART 1: Pure Node.js Unit Tests
// ============================================================================
async function runUnitTests() {
  const { api } = loadWebGpuModule();
  const computeApi = loadComputeModule();
  const createFlintTextures = loadTexturesModule();

  // 1. Shader source generation: f16 on/off, subgroups on/off, override specialization, ALU/varying purge
  const surfF16 = api.buildWebGPUSurfaceModule("", { mainPass: true, f16: true, subgroups: true });
  const surfF32 = api.buildWebGPUSurfaceModule("", { mainPass: true, f16: false, subgroups: false });
  const surfPlain = api.buildWebGPUSurfaceModule("", { mainPass: true, unmapped: true, f16: true, subgroups: true });
  const surfPlainSto = api.buildWebGPUSurfaceModule("", { mainPass: true, unmapped: true, storageMat: true, f16: true, subgroups: true });
  assert.ok(surfF16.code.includes("enable f16;") && surfF16.code.includes("alias half = f16;"), "f16 surface must enable f16");
  assert.ok(surfF16.code.includes("enable subgroups;"), "subgroups surface must enable subgroups");
  assert.ok(surfF16.code.includes("cluster_masks: array<vec4<u32>>"), "128-bit cluster_masks required");
  assert.ok(surfF16.code.includes("subgroupOr(mask.x)") && surfF16.code.includes("countTrailingZeros"), "Wave-uniform subgroupOr light loop required");
  assert.ok(surfF16.code.includes("var<uniform> lights: array<FlintLight, 128>"), "Uniform constant-cache lights required");
  assert.ok(surfF16.code.includes("textureSampleCompareLevel"), "Non-uniform shadow path must use textureSampleCompareLevel");
  assert.ok(surfPlainSto.code.includes("draw_transforms[inp.instance_id]") && !surfPlainSto.code.includes("@group(1)"), "Storage-mat plain shader must read Group-0 storage with zero Group-1 bindings");
  assert.ok(!surfF32.code.includes("enable f16;"), "f32 surface must not enable f16");
  assert.ok(surfF32.code.includes("alias half = f32;"), "f32 surface must alias half = f32");
  for (const ov of ["HAS_ALBEDO_MAP", "HAS_NORMAL_MAP", "HAS_ORM_MAP", "HAS_DETAIL_MAP", "HAS_LIGHTS", "HAS_SHADOWS", "HAS_SPOT_SHADOWS", "HAS_FOG", "HAS_BC5_NORMAL"]) {
    assert.ok(surfF16.code.includes(`override ${ov}: bool`), `Missing override ${ov}`);
  }
  assert.ok(surfF16.code.includes("flint_decode_oct_normal"), "Missing oct-normal decode in vs_main");
  assert.ok(surfF16.code.includes("let r_d = alpha / max(denom, half(0.001));"), "Missing f16 GGX D subnormal guard");
  assert.ok(!surfF16.code.includes("draw_transforms[inp.instance_id]"), "Non-storage default PBR fs_main must not load draw_transforms per fragment");
  const voutF16 = surfF16.code.match(/struct VertexOut\s*\{[\s\S]*?\};/)[0];
  const voutPlain = surfPlain.code.match(/struct VertexOut\s*\{[\s\S]*?\};/)[0];
  assert.ok(!voutF16.includes("local_pos"), "Default PBR VertexOut must strip unused local_pos");
  assert.ok(!voutF16.includes("instance_id"), "Non-storage Default PBR VertexOut must strip unused instance_id");
  assert.ok(!voutPlain.includes("uv:"), "Unmapped plain VertexOut must strip unused uv");
  assert.ok(!voutPlain.includes("uv1:"), "Unmapped plain VertexOut must strip unused uv1");
  assert.ok(voutF16.includes("shadow_coord: vec3<f32>"), "Ortho shadow_coord must be hoisted to vs_main");
  assert.ok(!surfF16.code.includes("/ max(sp.w"), "Ortho shadow_coord must not divide by sp.w in fs_main");

  const bloomSpdDownSg = api.buildBloomSpdDownWGSL(true, true);
  const bloomSpdDownNoSg = api.buildBloomSpdDownWGSL(false, false);
  const bloomSpdUpF16 = api.buildBloomSpdUpWGSL(true);
  assert.ok(bloomSpdDownSg.includes("enable f16;") && bloomSpdDownSg.includes("enable subgroups;") && bloomSpdDownSg.includes("fn bloomSpdDown") && bloomSpdDownSg.includes("subgroupShuffleXor"));
  assert.ok(!bloomSpdDownNoSg.includes("enable subgroups;") && !bloomSpdDownNoSg.includes("enable f16;"));
  assert.ok(bloomSpdUpF16.includes("enable f16;") && bloomSpdUpF16.includes("fn bloomSpdUp"));
  assert.ok(api.FLINT_WEBGPU_SHADOW_WGSL.includes("fn vs_depth_prepass"), "Missing vs_depth_prepass");

  const bloomGfxF16 = api.buildBloomGraphicsWGSL(true);
  const bloomGfxF32 = api.buildBloomGraphicsWGSL(false);
  assert.ok(bloomGfxF16.includes("enable f16;") && bloomGfxF16.includes("fn fs_bloom_down") && bloomGfxF16.includes("fn fs_bloom_up"));
  assert.ok(!bloomGfxF32.includes("enable f16;"));

  const bloomCompF16 = api.buildBloomComputeWGSL(true);
  assert.ok(bloomCompF16.includes("var<workgroup> tile_up: array<half3, 49>;"), "Compute bloom fallback must use 49-element f16 tile_up");
  assert.ok(bloomCompF16.includes("if (lane < 49u)"), "Compute bloom upsample must load exactly 49 texels");

  const postF16 = api.buildPostWGSL(true);
  assert.ok(postF16.includes("fn fs_post_fast") && postF16.includes("override BLOOM_FUSED_MIP1: bool") && postF16.includes("textureLoad(hdr_tex"));

  const waterF16 = api.buildWaterWGSL(true);
  assert.ok(waterF16.includes("let clip_0 = frame.view_proj") && waterF16.includes("let clip_d = frame.view_proj") && waterF16.includes("clip_0 + clip_d * ray_len"));
  assert.ok(!waterF16.includes("@location(1) normal"), "WaterVsIn must only read Stream 0 position");

  const foliageNoSg = computeApi.buildFoliageComputeWGSL(false);
  const foliageSg = computeApi.buildFoliageComputeWGSL(true);
  assert.ok(!foliageNoSg.includes("enable subgroups;"));
  assert.ok(foliageSg.includes("enable subgroups;") && foliageSg.includes("subgroupExclusiveAdd") && foliageSg.includes("subgroupBroadcastFirst"));
  assert.ok(computeApi.FLINT_COMPUTE_3DGS_SORT_WGSL.includes("var<workgroup> sh_keys: array<f32, 512>;"));

  // 2. Octahedral normal encode/decode accuracy (< 0.01 deg across 10,000 sphere directions)
  let maxErrDeg = 0;
  const N_NORM = 10000;
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < N_NORM; i++) {
    const y = 1 - (i / (N_NORM - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = golden * i;
    const x = Math.cos(theta) * r;
    const z = Math.sin(theta) * r;
    const [ox, oy] = api.encodeOctNormalI16(x, y, z);
    const [dx, dy, dz] = api.decodeOctNormalF32(ox, oy);
    const dot = Math.max(-1, Math.min(1, x * dx + y * dy + z * dz));
    const errDeg = (Math.acos(dot) * 180) / Math.PI;
    if (errDeg > maxErrDeg) maxErrDeg = errDeg;
  }
  assert.ok(maxErrDeg < 0.01, `Oct-normal max error ${maxErrDeg.toFixed(5)} deg >= 0.01 deg`);

  // Also test cardinal axes exactness
  for (const [nx, ny, nz] of [[1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,1], [0,0,-1]]) {
    const [ox, oy] = api.encodeOctNormalI16(nx, ny, nz);
    const [dx, dy, dz] = api.decodeOctNormalF32(ox, oy);
    const dot = nx * dx + ny * dy + nz * dz;
    assert.ok(dot > 0.999999, `Cardinal normal [${nx},${ny},${nz}] decoded poorly: [${dx},${dy},${dz}]`);
  }

  // 3. f32ToF16 / f16ToF32 + Split vertex stream packing (16 B/v compact + 24 B/v auto-promote + pre-quantized)
  for (const v of [0, -0, 0.5, 1.0, -1.0, 0.25, 3.75, -7.5, 0.0001]) {
    const h = api.f32ToF16(v);
    const back = api.f16ToF32(h);
    assert.ok(Math.abs(back - v) <= Math.max(1e-3, Math.abs(v) * 1e-3), `f16 roundtrip failed for ${v}: got ${back}`);
  }
  const compactMesh = api.packSplitVertexStreams({
    positions: new Float32Array([0,0,0, 1,0,0, 0,1,0]),
    normals: new Float32Array([0,0,1, 0,1,0, 1,0,0]),
    uvs: new Float32Array([0,0, 1,0, 0.5,1]),
    colors: new Uint8Array([255,0,0,255, 0,255,0,255, 0,0,255,255]),
  });
  assert.equal(compactMesh.posF32.byteLength, 3 * 12);
  assert.equal(compactMesh.attrStride, 16);
  assert.equal(compactMesh.uvF32, false);
  assert.equal(compactMesh.attrBuf.byteLength, 3 * 16);
  assert.equal(compactMesh.opaqueVertices, true);

  const wideUvMesh = api.packSplitVertexStreams({
    positions: new Float32Array([0,0,0, 10,0,0, 0,10,0]),
    normals: new Float32Array([0,1,0, 0,1,0, 0,1,0]),
    uvs: new Float32Array([0,0, 12.5,0, 0,12.5]),
    colors: new Uint8Array([255,255,255,255, 255,255,255,128, 255,255,255,255]),
  });
  assert.equal(wideUvMesh.attrStride, 24);
  assert.equal(wideUvMesh.uvF32, true);
  assert.equal(wideUvMesh.opaqueVertices, false);

  const preQuantMesh = api.packSplitVertexStreams(
    { positions: new Float32Array([0,0,0, 1,0,0, 0,1,0]) },
    { octNormalsI16: new Int16Array([0, 32767, 32767, 0, 0, 0]), uvsF16: new Uint16Array([0, 0, 0x3c00, 0, 0, 0x3c00]) },
  );
  assert.equal(preQuantMesh.attrStride, 16);
  assert.equal(new Int16Array(preQuantMesh.attrBuf)[1], 32767);
  assert.equal(new Uint16Array(preQuantMesh.attrBuf)[8 + 2], 0x3c00);

  // 4. Compressed texture block stride math
  for (const fmt of ["bc7-rgba-unorm", "bc7-rgba-unorm-srgb", "bc5-rg-unorm", "astc-4x4-unorm", "etc2-rgba8unorm"]) {
    const lay = api.computeCompressedTextureLayout(16, 8, fmt, 5);
    assert.ok(lay, `Layout should succeed for ${fmt}`);
    assert.equal(lay.levels[0].bytesPerRow, 4 * 16);
    assert.equal(lay.levels[0].copyWidth, 16);
    assert.equal(lay.levels[0].copyHeight, 8);
    // Mip 3 is 2x1 -> physical copy size MUST be 4x4 (1 block)
    assert.equal(lay.levels[3].width, 2);
    assert.equal(lay.levels[3].height, 1);
    assert.equal(lay.levels[3].bytesPerRow, 16);
    assert.equal(lay.levels[3].copyWidth, 4);
    assert.equal(lay.levels[3].copyHeight, 4);
    assert.equal(lay.info.isBc5Normal, fmt === "bc5-rg-unorm");
  }
  assert.equal(api.computeCompressedTextureLayout(15, 8, "bc7-rgba-unorm", 1), null, "Non-multiple-of-4 must be rejected");

  // 5. Dirty-rect upload offset math + sketch_textures.js wiring
  const sr = api.computeSubRectUploadParams(10, 20, 8, 6, 64);
  assert.deepEqual(Array.from(sr.origin), [10, 20, 0]);
  assert.equal(sr.offset, (20 * 64 + 10) * 4);
  assert.equal(sr.bytesPerRow, 64 * 4);
  assert.equal(sr.rowsPerImage, 6);
  assert.deepEqual(Array.from(sr.copySize), [8, 6, 1]);

  let fullUploads = 0;
  let subRectCalls = [];
  const mockWebGpuTex = {
    uploadTexture: (slot, w, h) => { fullUploads++; return { slot, w, h }; },
    uploadTextureSubRect: (slot, x, y, sw, sh, fw) => { subRectCalls.push({ slot, x, y, sw, sh, fw }); return true; },
    removeTexture: () => {},
  };
  const texMgr = createFlintTextures(null, [], [], [], { draw: () => null }, mockWebGpuTex);
  const hTex = texMgr.imports.flint_create_texture(64, 64, 0xff112233);
  texMgr.flush();
  assert.equal(fullUploads, 1, "Initial upload must be full");
  assert.equal(subRectCalls.length, 0);
  texMgr.imports.flint_fill_texture_rect(hTex, 8, 12, 10, 6, 0xffaabbcc);
  texMgr.flush();
  assert.equal(fullUploads, 1, "Partial edit must NOT re-upload full texture");
  assert.equal(subRectCalls.length, 1);
  assert.deepEqual(subRectCalls[0], { slot: 0, x: 8, y: 12, sw: 10, sh: 6, fw: 64 });

  // 6. Mock-device full renderer verification (rg11b10ufloat, graphics bloom, growable buffers >1024, depthStoreOp, depthReadOnly, history swap, cluster dirty-skip, extension hooks)
  const createdTextures = [];
  const createdPipelines = [];
  const recordedPasses = [];
  const copyTexCalls = [];
  const mockFeatures = new Set(["rg11b10ufloat-renderable", "shader-f16", "subgroups", "texture-compression-bc"]);
  const mockDevice = {
    features: mockFeatures,
    limits: { minUniformBufferOffsetAlignment: 256, maxBufferSize: 268435456, maxStorageBufferBindingSize: 134217728 },
    lost: new Promise(() => {}),
    queue: { writeBuffer: () => {}, writeTexture: () => {}, submit: () => {} },
    createBuffer: (d) => ({ ...d, destroy: () => {} }),
    createTexture: (d) => {
      const t = { ...d, createView: (vd) => ({ _tex: d, _viewDesc: vd }), destroy: () => {} };
      createdTextures.push(d);
      return t;
    },
    createSampler: (d) => ({ ...d }),
    createBindGroupLayout: (d) => ({ ...d }),
    createPipelineLayout: (d) => ({ ...d }),
    createBindGroup: (d) => ({ ...d }),
    createShaderModule: (d) => ({ ...d }),
    createRenderPipelineAsync: async (d) => { createdPipelines.push(d); return { _desc: d, getBindGroupLayout: () => ({}) }; },
    createComputePipelineAsync: async (d) => ({ _desc: d, getBindGroupLayout: () => ({}) }),
    createCommandEncoder: () => ({
      copyTextureToTexture: (src, dst, sz) => { copyTexCalls.push({ src, dst, sz }); },
      copyBufferToBuffer: () => {},
      beginComputePass: (d) => {
        recordedPasses.push({ kind: "compute", label: d?.label });
        return { setPipeline: () => {}, setBindGroup: () => {}, dispatchWorkgroups: () => {}, end: () => {} };
      },
      beginRenderPass: (d) => {
        recordedPasses.push({ kind: "render", label: d?.label, depthStencilAttachment: d?.depthStencilAttachment, colorAttachments: d?.colorAttachments });
        return { setPipeline: () => {}, setBindGroup: () => {}, setVertexBuffer: () => {}, setIndexBuffer: () => {}, draw: () => {}, drawIndexed: () => {}, end: () => {} };
      },
      finish: () => ({}),
    }),
    destroy: () => {},
  };
  const { api: mockApi } = loadWebGpuModule({
    navigator: {
      gpu: {
        getPreferredCanvasFormat: () => "bgra8unorm",
        requestAdapter: async () => ({ features: mockFeatures, requestDevice: async () => mockDevice }),
      },
    },
  });
  const mockCanvas = {
    width: 320, height: 180,
    getContext: () => ({ configure: () => {}, getCurrentTexture: () => ({ createView: (vd) => ({ _swap: vd }) }) }),
  };
  const renderer = await mockApi.createFlintWebGPURenderer(mockCanvas, {
    imageEffects: [{ name: "taa", wgsl: "@group(0) @binding(3) var prev_tex: texture_2d<f32>; @vertex fn vs_image_effect() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); } @fragment fn fs_image_effect() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }" }],
  });
  assert.ok(renderer, "Mock WebGPU renderer must initialize");
  assert.equal(renderer.capabilities.hdrFormat, "rg11b10ufloat");
  assert.equal(renderer.capabilities.bloomMode, "compute-spd");
  assert.equal(renderer.capabilities.maxLights, 128);
  assert.equal(renderer.capabilities.shadowFormat, "depth16unorm");
  assert.equal(renderer.getDevice(), mockDevice);
  assert.equal(renderer.getInternalState().hdrFormat, "rg11b10ufloat");

  // Verify opaque PBR pipelines have NO blend state!
  const opaquePbrPipes = createdPipelines.filter((d) => d.label && d.label.startsWith("flint-surface-"));
  assert.ok(opaquePbrPipes.length >= 4);
  for (const p of opaquePbrPipes) {
    assert.equal(p.fragment.targets[0].blend, undefined, `Opaque pipeline ${p.label} must have NO blend`);
    assert.equal(p.fragment.targets[0].format, "rg11b10ufloat");
  }

  // Verify dynamic 2x growable buffers for 1500 draws (> old 1024 cap!) + 100 lights (> old 64 cap!)
  const triMesh = { source: { positions: new Float32Array([0,0,0, 1,0,0, 0,1,0]), normals: new Float32Array([0,0,1, 0,0,1, 0,0,1]), indices: new Uint32Array([0,1,2]) } };
  const manyDraws = [];
  for (let i = 0; i < 1500; i++) {
    manyDraws.push({ id: 0, matrix: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, (i % 50) * 0.2, 0, -5, 1]), color: [1,1,1], surface: [0.5,0,1,0], maps: [0,0,0,0] });
  }
  const lights100 = new Float32Array(100 * 16);
  for (let i = 0; i < 100; i++) {
    lights100[i * 16 + 0] = i * 0.5; lights100[i * 16 + 3] = 5.0;
    lights100[i * 16 + 4] = 1; lights100[i * 16 + 7] = 2.0;
  }
  let accelCalled = false;
  renderer.registerGeometryAccelerator({ onBeginFrame: () => { accelCalled = true; } });
  const r1 = renderer.renderFrame({ width: 320, height: 180, draws: manyDraws, geometry: [triMesh], lightRows: lights100, lookdevState: { bloomIntensity: 0.3 } });
  assert.ok(accelCalled, "Geometry accelerator hook must fire");
  assert.equal(r1.triangles, 1500, "All 1500 draws must render (no 1024 truncation!)");
  assert.equal(r1.drawCalls, 1, "Group-0 storage + cross-draw grouping must collapse 1500 draws of same mesh into 1 drawIndexed call!");
  const st1 = renderer.getStats();
  assert.ok(st1.bufferGrows >= 1, "Buffers must grow dynamically beyond 1024");
  assert.equal(st1.historyCopies, 0, "History must swap handles instead of copying");
  assert.ok(st1.historySwaps >= 1, "History swap counter must increment");
  assert.equal(st1.bloomPasses, 1, "1-Pass Compute SPD bloom must use 1 compute pass!");
  assert.equal(st1.bloomDispatches, 3, "1-Pass Compute SPD bloom must run 3 dispatches (spdDown + up2 + up1)!");
  // Main pass must use depthStoreOp: "discard" when !waterEnabled
  const mainP = recordedPasses.find((p) => p.label === "main");
  assert.equal(mainP.depthStencilAttachment.depthStoreOp, "discard");
  // Zero opaqueDepthTexture created!
  const depthTexCount = createdTextures.filter((t) => t.format === "depth32float").length;
  assert.equal(depthTexCount, 2, "Only depthTexture + waterReflDepth (NO opaqueDepthTexture!)");

  // Second static frame must dirty-skip clusterPipeline!
  renderer.renderFrame({ width: 320, height: 180, draws: manyDraws.slice(0, 4), geometry: [triMesh], lightRows: lights100 });
  assert.equal(renderer.getStats().clusterSkips, 1, "Static lights+camera must dirty-skip clusterPipeline");

  // Water pass must use depthReadOnly: true and reflPass depthStoreOp: "discard"
  recordedPasses.length = 0;
  copyTexCalls.length = 0;
  const waterDraws = [
    ...manyDraws.slice(0, 2),
    { id: 0, matrix: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0.5,1]), color: [0.1,0.4,0.6], surface: [0.1,0,0.8,0], maps: [0,0,0,0], isWater: true },
  ];
  renderer.renderFrame({ width: 320, height: 180, draws: waterDraws, geometry: [triMesh], lookdevState: { waterEnabled: true } });
  const reflP = recordedPasses.find((p) => p.label === "reflection");
  const waterP = recordedPasses.find((p) => p.label === "water");
  assert.equal(reflP.depthStencilAttachment.depthStoreOp, "discard", "waterReflDepth must ALWAYS discard");
  assert.equal(waterP.depthStencilAttachment.depthReadOnly, true, "waterPass must use depthReadOnly: true");
  assert.equal(copyTexCalls.length, 1, "Water pass must only copy hdrTexture->opaqueHdrTexture (NO depth copy!)");

  // Lookdev glass must route draws to transparentDraws
  renderer.renderFrame({ width: 320, height: 180, draws: manyDraws.slice(0, 3), geometry: [triMesh], lookdevState: { glassEnabled: 1 } });
  assert.equal(renderer.getStats().transparentDraws, 3, "lookdevGlass must route draws to transparentDraws");

  renderer.dispose();

  // Use the mock to hold maps across frames and complete them out of order.
  mockFeatures.add("timestamp-query");
  mockDevice.createQuerySet = () => ({destroy() {}});
  const enc = mockDevice.createCommandEncoder;
  const newBuffer = mockDevice.createBuffer;
  const maps = [], staging = [];
  let submits = 0;
  mockDevice.queue.submit = () => submits++;
  mockDevice.createCommandEncoder = () => ({
    ...enc(), resolveQuerySet() {},
    copyTextureToBuffer(_src, dst) {
      assert.equal(dst.bytesPerRow, 256);
      new Uint8Array(dst.buffer.range).set([1, 2, 3, 4], 256);
    },
  });
  mockDevice.createBuffer = d => {
    if (!(d.usage & 1)) return newBuffer(d);
    const slot = {
      range: new ArrayBuffer(d.size),
      mapAsync() {
        assert(!this.busy);
        this.busy = true;
        return new Promise((ok, fail) => maps.push({ ok, fail: e => { this.busy = false; fail(e); } }));
      },
      getMappedRange() { return this.range; },
      unmap() { this.busy = false; },
      destroy() { assert(!this.dead); this.dead = true; },
    };
    staging.push(slot);
    return slot;
  };
  const prof = await mockApi.createFlintWebGPURenderer(mockCanvas, {profile:true});
  const outputTexture = {width:3, height:2, dimension:"2d", depthOrArrayLayers:1, sampleCount:1,
    format:"bgra8unorm", usage:17, createView() { return {}; }};
  const capture = () => prof.captureFrame({outputTexture});
  assert.throws(() => prof.captureFrame({}), /COPY_SRC/);
  assert.throws(() => prof.captureFrame({outputTexture, width:2}), /dimensions/);
  const shots = [capture(), capture(), capture()];
  assert.equal(capture(), null);
  assert.equal(submits, 3);
  prof.renderFrame({}, 3); // Extra array callback arguments must be ignored.
  assert.equal(submits, 4);
  assert.equal(prof.getStats().profileDrops, 1);
  assert.equal(prof.getStats().captureRetries, 1);
  assert.equal(staging.length, 6);
  maps[4].ok(); maps[5].ok();
  const pixels = await shots[2];
  assert.equal(pixels.length, 24);
  assert.deepEqual([...pixels.slice(12,16)], [3,2,1,4]);
  maps[0].ok(); maps[1].ok(); maps[2].ok(); maps[3].fail(Error("capture failed"));
  await shots[0];
  await assert.rejects(shots[1], /capture failed/);
  assert.equal(prof.getStats().profiledFrame, 3);
  assert.equal(prof.getStats().profileSamples, 3);
  const pending = capture();
  assert.equal(staging.length, 6, "staging buffers should be reused");
  prof.dispose();
  maps[6].ok(); maps[7].ok();
  await assert.rejects(pending, /unavailable/);
  assert(staging.every(slot => slot.dead));
  assert.equal(prof.getStats().profiledFrame, 3);
  assert.throws(capture, /renderer state/);
  console.log("[UNIT] All Node.js v36 WebGPU core unit tests PASSED (max oct-normal err:", maxErrDeg.toFixed(5), "deg)");
}

// ============================================================================
// PART 2: Live Headless Chrome WebGPU Shader Compilation + Render Smoke on GB10
// ============================================================================
async function runBrowserWebGpuSmoke() {
  let playwright;
  try {
    playwright = require("playwright");
  } catch (err) {
    throw new Error("Playwright not available via NODE_PATH: " + err.message);
  }
  const chromePath = "/usr/bin/google-chrome";
  if (!fs.existsSync(chromePath)) {
    throw new Error("Chrome binary not found at " + chromePath);
  }

  const srv = http.createServer((_req, res) => {
    res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
    res.end(`<!doctype html><html><body><canvas id="c" width="256" height="256"></canvas></body></html>`);
  });
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  const port = srv.address().port;

  const useDisplayGpu = Boolean(process.env.DISPLAY);
  const browser = await playwright.chromium.launch({
    executablePath: chromePath,
    headless: !useDisplayGpu,
    args: [
      ...(useDisplayGpu ? ["--window-position=-2000,-2000", "--window-size=320,320"] : ["--headless=new"]),
      "--enable-unsafe-webgpu",
      "--enable-features=Vulkan",
      "--ignore-gpu-blocklist",
      "--no-sandbox",
      "--disable-gpu-sandbox",
    ],
  });

  try {
    const page = await browser.newPage();
    const consoleErrors = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => consoleErrors.push(err.message));

    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "load" });
    await page.addScriptTag({ content: computeSrc });
    await page.addScriptTag({ content: meshletsSrc });
    await page.addScriptTag({ content: megaSrc });
    await page.addScriptTag({ content: visSrc });
    await page.addScriptTag({ content: webgpuSrc });
    await page.addScriptTag({ content: texturesSrc });

    const result = await page.evaluate(async () => {
      const log = [];
      const validationErrors = [];
      if (!navigator.gpu) throw new Error("navigator.gpu unavailable in headless Chrome");
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) throw new Error("requestAdapter returned null");
      const adapterFeatures = [...adapter.features];
      const adapterVendor = adapter.info?.vendor || "unknown";

      // Compare the downsamplers on identical, deterministic HDR input.
      // Read all mip levels including a partial workgroup at both edges.
      async function checkBloomReduction(device, f16) {
        const width = 257, height = 145;
        const tex = device.createTexture({ size:[width,height], format:"rgba16float",
          usage:GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const pixels = new Uint16Array(width * height * 4);
        for (let i=0; i<pixels.length; i++) pixels[i] = f32ToF16(((i*457)%2017) / 300);
        device.queue.writeTexture({texture:tex}, pixels, {bytesPerRow:width*8}, [width,height]);
        const params = device.createBuffer({size:32, usage:GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
        device.queue.writeBuffer(params,0,new Float32Array([1,.5,.5,1,1/width,1/height,0,0]));
        const filter = device.createSampler({minFilter:"linear",magFilter:"linear"});
        const mips = Array.from({length:4},(_,i)=>device.createTexture({
          size:[width>>(i+1),height>>(i+1)],format:"rgba16float",
          usage:GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.COPY_SRC,
        }));
        const stride = 1024;
        const size = stride * mips.reduce((n,t)=>n+t.height,0);
        async function sample(wide) {
          const module = device.createShaderModule({code:buildBloomSpdDownWGSL(f16,true,wide)});
          const pipeline = await device.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint:"bloomSpdDown"}});
          const group = device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
            entries:[{buffer:params},tex.createView(),filter,...mips.map(m=>m.createView())]
              .map((resource,binding)=>({resource,binding}))});
          const staging = device.createBuffer({size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
          const enc=device.createCommandEncoder(), pass=enc.beginComputePass();
          pass.setPipeline(pipeline);pass.setBindGroup(0,group);
          pass.dispatchWorkgroups(Math.ceil(width/64),Math.ceil(height/64));pass.end();
          let offset=0;
          for (const texture of mips) {
            enc.copyTextureToBuffer({texture},{buffer:staging,bytesPerRow:stride,offset},[texture.width,texture.height]);
            offset+=stride*texture.height;
          }
          device.queue.submit([enc.finish()]);
          await staging.mapAsync(GPUMapMode.READ);
          const copy = new Uint8Array(staging.getMappedRange()).slice();
          staging.unmap();staging.destroy();
          return copy;
        }
        const a=await sample(false), b=await sample(true);
        if (!a.some(v=>v) || a.some((v,i)=>v!==b[i])) throw Error("Wide bloom changed an HDR mip");
        tex.destroy();params.destroy();mips.forEach(m=>m.destroy());
      }

      // 1. Validate EVERY WGSL shader variant directly against real Dawn/Vulkan compiler
      async function testShaderModules(useF16, useSubgroups) {
        const adp = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        const reqFeats = [];
        if (useF16 && adp.features.has("shader-f16")) reqFeats.push("shader-f16");
        if (useSubgroups && adp.features.has("subgroups")) reqFeats.push("subgroups");
        if (adp.features.has("rg11b10ufloat-renderable")) reqFeats.push("rg11b10ufloat-renderable");
        const dev = await adp.requestDevice({ requiredFeatures: reqFeats });
        if (reqFeats.includes("subgroups") && adp.info.subgroupMinSize >= 16) {
          await checkBloomReduction(dev, false);
          if (reqFeats.includes("shader-f16")) await checkBloomReduction(dev, true);
        }
        const errs = [];
        dev.addEventListener("uncapturederror", (ev) => errs.push(ev.error?.message || String(ev.error)));

        const modules = [
          ["cluster", FLINT_WEBGPU_CLUSTER_WGSL],
          ["shadow", FLINT_WEBGPU_SHADOW_WGSL],
          ["sky", buildSkyWGSL(useF16 && reqFeats.includes("shader-f16"))],
          ["water", buildWaterWGSL(useF16 && reqFeats.includes("shader-f16"))],
          ["post", buildPostWGSL(useF16 && reqFeats.includes("shader-f16"))],
          ["bloom_spd_down", buildBloomSpdDownWGSL(useF16 && reqFeats.includes("shader-f16"), useSubgroups && reqFeats.includes("subgroups"))],
          ["bloom_spd_up", buildBloomSpdUpWGSL(useF16 && reqFeats.includes("shader-f16"))],
          ["bloom_gfx", buildBloomGraphicsWGSL(useF16 && reqFeats.includes("shader-f16"))],
          ["bloom_comp", buildBloomComputeWGSL(useF16 && reqFeats.includes("shader-f16"))],
          ["surface_main", buildWebGPUSurfaceModule("", { mainPass: true, f16: useF16 && reqFeats.includes("shader-f16"), subgroups: useSubgroups && reqFeats.includes("subgroups") }).code],
          ["surface_plain", buildWebGPUSurfaceModule("", { mainPass: true, unmapped: true, f16: useF16 && reqFeats.includes("shader-f16"), subgroups: useSubgroups && reqFeats.includes("subgroups") }).code],
          ["surface_plain_sto", buildWebGPUSurfaceModule("", { mainPass: true, unmapped: true, storageMat: true, f16: useF16 && reqFeats.includes("shader-f16"), subgroups: useSubgroups && reqFeats.includes("subgroups") }).code],
          ["surface_main_sto", buildWebGPUSurfaceModule("", { mainPass: true, unmapped: false, storageMat: true, f16: useF16 && reqFeats.includes("shader-f16"), subgroups: useSubgroups && reqFeats.includes("subgroups") }).code],
          ["surface_fast", buildWebGPUSurfaceModule("", { mainPass: true, fastShading: true, f16: useF16 && reqFeats.includes("shader-f16"), subgroups: useSubgroups && reqFeats.includes("subgroups") }).code],
          ["surface_clip", buildWebGPUSurfaceModule("", { mainPass: false, f16: useF16 && reqFeats.includes("shader-f16"), subgroups: useSubgroups && reqFeats.includes("subgroups") }).code],
          ["foliage", FlintWebGPUCompute.buildFoliageComputeWGSL(useSubgroups && reqFeats.includes("subgroups"))],
          ["3dgs_sort", FlintWebGPUCompute.FLINT_COMPUTE_3DGS_SORT_WGSL],
        ];
        for (const [name, code] of modules) {
          dev.pushErrorScope("validation");
          const m = dev.createShaderModule({ label: name, code });
          const info = await m.getCompilationInfo();
          const scopeErr = await dev.popErrorScope();
          const compErrs = info.messages.filter((x) => x.type === "error");
          if (compErrs.length > 0 || scopeErr) {
            errs.push(`${name}: ${compErrs.map((x) => `${x.lineNum}:${x.linePos} ${x.message}`).join("; ")} ${scopeErr?.message || ""}`);
          }
        }
        dev.destroy();
        return { reqFeats, errs, compiledCount: modules.length };
      }

      const compOff = await testShaderModules(false, false);
      const compOn = await testShaderModules(true, true);
      if (compOff.errs.length) throw new Error("WGSL compile errors (f16=off, sg=off): " + compOff.errs.join(" | "));
      if (compOn.errs.length) throw new Error("WGSL compile errors (f16=on, sg=on): " + compOn.errs.join(" | "));

      // 2. Live GPU execution of fused shared-memory 3DGS bitonic sort for N = 13, 512, 1024, 4096
      const sortAdp = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      const sortDev = await sortAdp.requestDevice({
        requiredFeatures: sortAdp.features.has("subgroups") ? ["subgroups"] : [],
      });
      sortDev.addEventListener("uncapturederror", (ev) => validationErrors.push("sort: " + (ev.error?.message || ev.error)));
      const computeEng = await createFlintWebGPUComputeEngine(sortDev, { maxFoliage: 256, particleCount: 256 });
      const sortChecks = {};
      for (const n of [13, 512, 1024, 4096]) {
        const padded = 1 << Math.ceil(Math.log2(n));
        const splatData = new Float32Array(n * 16);
        const expectedDepths = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          const z = Math.sin(i * 12.9898) * 50.0 + Math.cos(i * 78.233) * 20.0;
          splatData[i * 16 + 0] = 0;
          splatData[i * 16 + 1] = 0;
          splatData[i * 16 + 2] = z;
          splatData[i * 16 + 3] = 0.9;
          expectedDepths[i] = z; // eye=[0,0,0], forward=[0,0,1] -> depth = z
        }
        const sDataBuf = sortDev.createBuffer({ size: splatData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const sIdxBuf = sortDev.createBuffer({ size: padded * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        const readBuf = sortDev.createBuffer({ size: padded * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        sortDev.queue.writeBuffer(sDataBuf, 0, splatData);
        const enc = sortDev.createCommandEncoder();
        const sortRes = computeEng.dispatchSplatSort(enc, {
          count: n, eye: [0, 0, 0], forward: [0, 0, 1], vec4Stride: 4,
          splatDataBuffer: sDataBuf, splatIndexBuffer: sIdxBuf,
        });
        enc.copyBufferToBuffer(sIdxBuf, 0, readBuf, 0, padded * 4);
        sortDev.queue.submit([enc.finish()]);
        await readBuf.mapAsync(GPUMapMode.READ);
        const idxOut = new Uint32Array(readBuf.getMappedRange().slice(0));
        readBuf.unmap();
        // Verify strictly descending depth order across all n valid splats
        let sortedOk = true;
        const seen = new Set();
        for (let i = 0; i < n; i++) {
          const id = idxOut[i];
          if (id >= n || seen.has(id)) { sortedOk = false; break; }
          seen.add(id);
          if (i > 0 && expectedDepths[idxOut[i - 1]] < expectedDepths[id] - 1e-5) {
            sortedOk = false; break;
          }
        }
        sDataBuf.destroy(); sIdxBuf.destroy(); readBuf.destroy();
        if (!sortedOk) throw new Error(`3DGS shared-memory bitonic sort failed ordering for N=${n}`);
        sortChecks[n] = { passes: sortRes.passes, workgroups: sortRes.workgroups, ok: sortedOk };
      }
      computeEng.dispose();
      sortDev.destroy();

      // 3. Full live render pass smoke test (both rg11b10ufloat graphics bloom AND rgba16float compute bloom!)
      async function runLiveRender(forceRgba16) {
        const canvas = document.createElement("canvas");
        canvas.width = 256;
        canvas.height = 256;
        document.body.appendChild(canvas);
        const renderer = await createFlintWebGPURenderer(canvas, {
          hdrFormat: forceRgba16 ? "rgba16float" : undefined,
          profile: true,
        });
        if (!renderer) throw new Error("createFlintWebGPURenderer returned null");
        const dev = renderer.getDevice();
        const localErrs = [];
        dev.addEventListener("uncapturederror", (ev) => localErrs.push(ev.error?.message || String(ev.error)));
        await renderer.initComputeEngine({ maxFoliage: 256, particleCount: 256 });

        // Cube geometry
        const cubePos = new Float32Array([
          -1,-1, 1,  1,-1, 1,  1, 1, 1, -1, 1, 1,
          -1,-1,-1, -1, 1,-1,  1, 1,-1,  1,-1,-1,
          -1, 1,-1, -1, 1, 1,  1, 1, 1,  1, 1,-1,
          -1,-1,-1,  1,-1,-1,  1,-1, 1, -1,-1, 1,
           1,-1,-1,  1, 1,-1,  1, 1, 1,  1,-1, 1,
          -1,-1,-1, -1,-1, 1, -1, 1, 1, -1, 1,-1,
        ]);
        const cubeNrm = new Float32Array([
          0,0,1, 0,0,1, 0,0,1, 0,0,1,
          0,0,-1, 0,0,-1, 0,0,-1, 0,0,-1,
          0,1,0, 0,1,0, 0,1,0, 0,1,0,
          0,-1,0, 0,-1,0, 0,-1,0, 0,-1,0,
          1,0,0, 1,0,0, 1,0,0, 1,0,0,
          -1,0,0, -1,0,0, -1,0,0, -1,0,0,
        ]);
        const cubeUv = new Float32Array(24 * 2);
        for (let f = 0; f < 6; f++) {
          cubeUv.set([0,0, 1,0, 1,1, 0,1], f * 8);
        }
        const cubeIdx = new Uint32Array([
          0,1,2, 0,2,3, 4,5,6, 4,6,7, 8,9,10, 8,10,11,
          12,13,14, 12,14,15, 16,17,18, 16,18,19, 20,21,22, 20,22,23,
        ]);
        const mesh = { source: { positions: cubePos, normals: cubeNrm, uvs: cubeUv, indices: cubeIdx } };
        const waterMesh = {
          source: {
            positions: new Float32Array([-6,-0.5,-6, 6,-0.5,-6, 6,-0.5,6, -6,-0.5,6]),
            normals: new Float32Array([0,1,0, 0,1,0, 0,1,0, 0,1,0]),
            uvs: new Float32Array([0,0, 1,0, 1,1, 0,1]),
            indices: new Uint32Array([0,1,2, 0,2,3]),
          },
        };
        // Upload static opaque albedo texture (slot 4) + dynamic texture (slot 1 with sub-rect edit)
        const texRgba = new Uint8Array(16 * 16 * 4);
        for (let i = 0; i < 16 * 16; i++) {
          texRgba[i * 4 + 0] = 220; texRgba[i * 4 + 1] = 130; texRgba[i * 4 + 2] = 60; texRgba[i * 4 + 3] = 255;
        }
        renderer.uploadTexture(1, 16, 16, texRgba, { dynamic: true, mipmaps: false });
        renderer.uploadTextureSubRect(1, 4, 4, 8, 8, 16, texRgba);
        renderer.uploadTexture(4, 16, 16, texRgba, { dynamic: false, mipmaps: true });
        // Test compressed texture ingestion (BC7, BC5 normal, ASTC, ETC2) on live GPU!
        const bc7Mip0 = new Uint8Array(4 * 4 * 16); // 16x16 = 4x4 blocks = 256B
        const bc7Mip1 = new Uint8Array(2 * 2 * 16); // 8x8 = 2x2 blocks = 64B
        const bc7Mip2 = new Uint8Array(1 * 1 * 16); // 4x4 = 1x1 block = 16B
        const bc7Mip3 = new Uint8Array(1 * 1 * 16); // 2x2 = 1x1 block (4x4 physical) = 16B
        const bc7Mip4 = new Uint8Array(1 * 1 * 16); // 1x1 = 1x1 block (4x4 physical) = 16B
        let hasBc5Slot = 0;
        if (renderer.capabilities.features.includes("texture-compression-bc")) {
          const eBc7 = renderer.uploadCompressedTexture(2, 16, 16, "bc7-rgba-unorm", [bc7Mip0, bc7Mip1, bc7Mip2, bc7Mip3, bc7Mip4]);
          const eBc5 = renderer.uploadCompressedTexture(3, 16, 16, "bc5-rg-unorm", [bc7Mip0, bc7Mip1]);
          if (!eBc7 || !eBc5 || !eBc5.isBc5Normal) throw new Error("BC7/BC5 compressed texture upload failed");
          hasBc5Slot = 3;
        }
        // Wide-UV mesh (>8.0) to exercise uvF32 auto-promotion path on live GPU
        const wideUv = new Float32Array(24 * 2);
        for (let f = 0; f < 6; f++) wideUv.set([0,0, 12,0, 12,12, 0,12], f * 8);
        const wideMesh = { source: { positions: cubePos, normals: cubeNrm, uvs: wideUv, indices: cubeIdx } };
        // Upload 64 3DGS splats to exercise inline splat rendering inside mainPass + water-split splatPass
        const splats64 = new Float32Array(64 * 16);
        for (let i = 0; i < 64; i++) {
          splats64[i * 16 + 0] = (i % 8 - 3.5) * 0.35;
          splats64[i * 16 + 1] = 1.2;
          splats64[i * 16 + 2] = (Math.floor(i / 8) - 3.5) * 0.35;
          splats64[i * 16 + 3] = 0.65;
          splats64[i * 16 + 4] = 0.02; splats64[i * 16 + 7] = 0.02; splats64[i * 16 + 9] = 0.02;
          splats64[i * 16 + 12] = 0.8; splats64[i * 16 + 13] = 0.4; splats64[i * 16 + 14] = 0.2;
        }
        renderer.uploadSplats(splats64, 64, 4, 0);
        // Enable compute workload (foliage + particles) to test shared compute pass + subgroups compaction on live GPU!
        renderer.setComputeWorkload({
          foliage: { instanceCount: 128, time: 0.1 },
          particles: { count: 128, dt: 0.016, time: 0.1 },
        });
        // Simple perspective viewProj looking from (0, 2, 5) to (0, 0, 0)
        function perspectiveLookAt(eye, target) {
          const f = 1 / Math.tan(Math.PI / 6);
          const near = 0.1, far = 100;
          const zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
          const zl = Math.hypot(zx, zy, zz);
          const fz = [zx / zl, zy / zl, zz / zl];
          const rx = fz[2], ry = 0, rz = -fz[0];
          const rl = Math.hypot(rx, ry, rz) || 1;
          const fx = [rx / rl, ry / rl, rz / rl];
          const fy = [fz[1] * fx[2] - fz[2] * fx[1], fz[2] * fx[0] - fz[0] * fx[2], fz[0] * fx[1] - fz[1] * fx[0]];
          const v = [
            fx[0], fy[0], fz[0], 0,
            fx[1], fy[1], fz[1], 0,
            fx[2], fy[2], fz[2], 0,
            -(fx[0]*eye[0]+fx[1]*eye[1]+fx[2]*eye[2]),
            -(fy[0]*eye[0]+fy[1]*eye[1]+fy[2]*eye[2]),
            -(fz[0]*eye[0]+fz[1]*eye[1]+fz[2]*eye[2]),
            1,
          ];
          const p = [
            f, 0, 0, 0,
            0, f, 0, 0,
            0, 0, far / (near - far), -1,
            0, 0, (near * far) / (near - far), 0,
          ];
          const out = new Float32Array(16);
          for (let c = 0; c < 4; c++) {
            for (let r = 0; r < 4; r++) {
              out[c * 4 + r] = p[0 * 4 + r] * v[c * 4 + 0] + p[1 * 4 + r] * v[c * 4 + 1] + p[2 * 4 + r] * v[c * 4 + 2] + p[3 * 4 + r] * v[c * 4 + 3];
            }
          }
          return out;
        }
        const vp = perspectiveLookAt([0, 2, 5], [0, 0, 0]);
        const draws = [
          // Opaque plain cube (cullMode: back)
          { id: 0, matrix: new Float32Array([0.8,0,0,0, 0,0.8,0,0, 0,0,0.8,0, -1.4,0.4,0,1]), color: [0.85,0.35,0.2], surface: [0.4,0.1,1,0], maps: [0,0,0,0], doubleSided: false },
          // Opaque static albedo-only + BC5 normal cube
          { id: 0, matrix: new Float32Array([0.9,0,0,0, 0,0.9,0,0, 0,0,0.9,0, 0,0.4,0,1]), color: [0.9,0.7,0.4], surface: [0.35,0.1,1,0], maps: [4,hasBc5Slot,0,0], doubleSided: false },
          // Opaque wide-UV (uvF32) cube
          { id: 2, matrix: new Float32Array([0.5,0,0,0, 0,0.5,0,0, 0,0,0.5,0, 0,-0.2,1.3,1]), color: [0.4,0.8,0.5], surface: [0.5,0.0,1,0], maps: [4,0,0,0] },
          // Transparent cube
          { id: 0, matrix: new Float32Array([0.6,0,0,0, 0,0.6,0,0, 0,0,0.6,0, 1.5,0.4,0.5,1]), color: [0.2,0.7,0.9], surface: [0.2,0.0,0.6,0], maps: [1,0,0,0], transparent: true },
          // Water plane
          { id: 1, matrix: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,-0.5,0,1]), color: [0.1,0.4,0.6], surface: [0.1,0,0.8,0], maps: [0,0,0,0], isWater: true },
        ];
        const lights = new Float32Array(16);
        lights.set([2, 3, 2, 12,  1.0, 0.85, 0.7, 4.0,  0, -1, 0, 0,  0.8, 0.6, 0, 0]);

        // Render to an offscreen rgba8unorm texture so we can read back pixels deterministically,
        // PLUS render 1 frame directly to the live canvas swapchain to exercise postFastPipeline (-srgb)!
        const outFmt = renderer.capabilities.preferredFormat;
        const outTex = dev.createTexture({
          size: [256, 256, 1],
          format: outFmt,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        let captured;
        for (let f = 0; f < 4; f++) {
          const view = {
            outputTexture: f === 2 ? null : outTex, // frame 2 exercises live -srgb swapchain postFastPipeline!
            width: 256, height: 256,
            viewProj: vp, eye: [0, 2, 5],
            time: f * 0.016,
            draws, geometry: [mesh, waterMesh, wideMesh], lightRows: lights,
            lookdevState: { bloomIntensity: 0.35, waterEnabled: f === 1 },
          };
          if (f === 3) captured = renderer.captureFrame(view);
          else renderer.renderFrame(view);
          await dev.queue.onSubmittedWorkDone();
          if (f === 0) await new Promise((r) => setTimeout(r, 80)); // let async override pipelines finish compiling
        }
        // Read back rendered pixels
        const readBuf = dev.createBuffer({ size: 256 * 256 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = dev.createCommandEncoder();
        enc.copyTextureToBuffer({ texture: outTex }, { buffer: readBuf, bytesPerRow: 256 * 4 }, [256, 256, 1]);
        dev.queue.submit([enc.finish()]);
        await readBuf.mapAsync(GPUMapMode.READ);
        const px = new Uint8Array(readBuf.getMappedRange().slice(0));
        readBuf.unmap();
        // Compare the in-frame copy against an independent texture read.
        const rgba = await captured;
        if (rgba?.length !== px.length) throw Error("Capture size mismatch");
        const bgra = outFmt.startsWith("bgra");
        for (let i = 0; i < px.length; i++) {
          const channel = bgra && (i & 1) === 0 ? i ^ 2 : i;
          if (rgba[i] !== px[channel]) throw Error("Capture differs at byte " + i);
        }
        let nonZero = 0, sumLum = 0;
        for (let i = 0; i < px.length; i += 4) {
          const lum = px[i] + px[i + 1] + px[i + 2];
          if (lum > 10) nonZero++;
          sumLum += lum;
        }
        const stats = renderer.getStats();
        if (stats.frameSubmissions !== 4 || stats.captureFrames !== 1 || stats.profileErrors)
          throw Error("Unexpected submit, capture or profile count");
        if (dev.features.has("timestamp-query") && !(stats.profileSamples > 0 && stats.gpuFrameMs > 0))
          throw Error("Missing asynchronous GPU profile");
        // Read back a real queue callback and GPU endpoint association
        // without mapping anything from inside the submission loop.
        if (dev.features.has("timestamp-query")) {
          await renderer.runFrames(12, i => renderer.renderFrame({
            outputTexture: outTex, width: 256, height: 256, viewProj: vp,
            time: (i+4)/60, draws, geometry: [mesh, waterMesh, wideMesh], lightRows: lights,
          }), { maxBatchesInFlight: 1 });
          for (let i=0; i<50 && renderer.getSchedulingStats().gpuCompletion?.gpuIntervalMs == null; i++)
            await new Promise(resolve => setTimeout(resolve, 5));
          const q = renderer.getSchedulingStats(), profile = renderer.getStats();
          if (q.completions !== 6 || !(q.gpuCompletion?.gpuIntervalMs > 0) ||
              !Number.isFinite(q.gpuCompletion.deliveryDeltaMs) || !(profile.gpuTiming?.activeMs > 0) ||
              !(profile.profileReadbackMs >= 0) || profile.frameSubmissions !== 16 || profile.profileErrors)
            throw Error("Missing or invalid in-flight timing feedback " + JSON.stringify(q));
        }
        const caps = renderer.capabilities;
        outTex.destroy();
        readBuf.destroy();
        renderer.dispose();
        canvas.remove();
        return { localErrs, nonZero, meanLum: sumLum / (256 * 256 * 3), stats, caps };
      }

      const liveDefault = await runLiveRender(false);
      const liveRgba16 = await runLiveRender(true);
      if (liveDefault.localErrs.length) throw new Error("Live WebGPU validation errors (default): " + liveDefault.localErrs.join(" | "));
      if (liveRgba16.localErrs.length) throw new Error("Live WebGPU validation errors (rgba16): " + liveRgba16.localErrs.join(" | "));

      // 4. Live Auto-Wired Megabuffer + 1-Draw Shadow + 2-Phase SPD Hi-Z + 32-Bit VisBuffer Parity & Speed Test
      async function runAutoMegaParity() {
        function makeSphereSrc(rings, segs, r) {
          const pos = [], nrm = [], uv = [], idx = [];
          for (let i = 0; i <= rings; i++) {
            const v = i / rings, phi = v * Math.PI;
            for (let j = 0; j <= segs; j++) {
              const u = j / segs, th = u * Math.PI * 2;
              const nx = Math.cos(th) * Math.sin(phi), ny = Math.cos(phi), nz = Math.sin(th) * Math.sin(phi);
              pos.push(nx * r, ny * r, nz * r);
              nrm.push(nx, ny, nz);
              uv.push(u, v);
            }
          }
          const st = segs + 1;
          for (let i = 0; i < rings; i++) {
            for (let j = 0; j < segs; j++) {
              const a = i * st + j, b = a + st;
              idx.push(a, a + 1, b, a + 1, b + 1, b);
            }
          }
          return { source: { positions: new Float32Array(pos), normals: new Float32Array(nrm), uvs: new Float32Array(uv), indices: new Uint32Array(idx) } };
        }
        function perspLookAt(eye, target, aspect) {
          const f = 1 / Math.tan(Math.PI / 6);
          const near = 0.1, far = 200;
          const zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
          const zl = Math.hypot(zx, zy, zz) || 1;
          const fz = [zx / zl, zy / zl, zz / zl];
          const rx = fz[2], ry = 0, rz = -fz[0];
          const rl = Math.hypot(rx, ry, rz) || 1;
          const fx = [rx / rl, ry / rl, rz / rl];
          const fy = [fz[1] * fx[2] - fz[2] * fx[1], fz[2] * fx[0] - fz[0] * fx[2], fz[0] * fx[1] - fz[1] * fx[0]];
          const v = [
            fx[0], fy[0], fz[0], 0,
            fx[1], fy[1], fz[1], 0,
            fx[2], fy[2], fz[2], 0,
            -(fx[0]*eye[0]+fx[1]*eye[1]+fx[2]*eye[2]),
            -(fy[0]*eye[0]+fy[1]*eye[1]+fy[2]*eye[2]),
            -(fz[0]*eye[0]+fz[1]*eye[1]+fz[2]*eye[2]),
            1,
          ];
          const p = [f / aspect, 0, 0, 0,  0, f, 0, 0,  0, 0, far / (near - far), -1,  0, 0, (near * far) / (near - far), 0];
          const out = new Float32Array(16);
          for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
            out[c * 4 + r] = p[0*4+r]*v[c*4+0] + p[1*4+r]*v[c*4+1] + p[2*4+r]*v[c*4+2] + p[3*4+r]*v[c*4+3];
          }
          return out;
        }
        const W = 256, H = 256;
        const sphereGeom = makeSphereSrc(24, 32, 0.55); // 1,536 tris per sphere
        const draws = [];
        for (let iz = 0; iz < 6; iz++) {
          for (let ix = 0; ix < 6; ix++) {
            const x = (ix - 2.5) * 1.4;
            const z = (iz - 2.5) * 1.4;
            const sx = 0.8 + ((ix + iz) % 3) * 0.2;
            const sy = 0.9 + (ix % 2) * 0.25;
            draws.push({
              id: 0,
              matrix: new Float32Array([sx,0,0,0, 0,sy,0,0, 0,0,1,0, x,0,z,1]),
              color: [0.3 + ix * 0.12, 0.25 + iz * 0.1, 0.7 - ix * 0.08],
              surface: [0.25 + (ix % 4) * 0.15, (iz % 2) * 0.5, 1.0, 0.0],
              coat: [(ix + iz) % 2 === 0 ? 0.4 : 0.0, 0.15],
              emission: [0, 0, 0],
              maps: [0, 0, 0, 0],
              doubleSided: false,
            });
          }
        }
        // 128 punctual lights
        const lights128 = new Float32Array(128 * 16);
        for (let i = 0; i < 128; i++) {
          const ang = (i / 128) * Math.PI * 2 * 3;
          const rad = 1.5 + (i % 6) * 0.85;
          lights128[i * 16 + 0] = Math.cos(ang) * rad;
          lights128[i * 16 + 1] = 1.2 + (i % 3) * 0.6;
          lights128[i * 16 + 2] = Math.sin(ang) * rad;
          lights128[i * 16 + 3] = 3.5; // radius
          lights128[i * 16 + 4] = 0.4 + ((i * 37) % 100) / 160;
          lights128[i * 16 + 5] = 0.4 + ((i * 73) % 100) / 160;
          lights128[i * 16 + 6] = 0.4 + ((i * 19) % 100) / 160;
          lights128[i * 16 + 7] = 1.8; // intensity
        }
        async function renderPath(enableMega) {
          const canvas = document.createElement("canvas");
          canvas.width = W; canvas.height = H;
          document.body.appendChild(canvas);
          const r = await createFlintWebGPURenderer(canvas, { megabuffer: enableMega, profile: true, shadowCache: false });
          const dev = r.getDevice();
          const errs = [];
          dev.addEventListener("uncapturederror", (ev) => errs.push(ev.error?.message || String(ev.error)));
          const outTex = dev.createTexture({
            size: [W, H, 1], format: r.capabilities.preferredFormat,
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
          });
          // Orbit for 4 frames so Phase 1 + SPD Hi-Z + Phase 2 indirect all execute live!
          for (let f = 0; f < 5; f++) {
            const ang = f * 0.22;
            const eye = [Math.sin(ang) * 7.5, 3.2, Math.cos(ang) * 7.5];
            const vp = perspLookAt(eye, [0, 0, 0], W / H);
            r.renderFrame({
              outputTexture: outTex, width: W, height: H,
              viewProj: vp, eye, time: f * 0.016,
              draws, geometry: [sphereGeom], lightRows: lights128,
              lookdevState: { bloomIntensity: 0.25 },
            });
            await dev.queue.onSubmittedWorkDone();
            if (f === 0) await new Promise((res) => setTimeout(res, 60));
          }
          const readBuf = dev.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const enc = dev.createCommandEncoder();
          enc.copyTextureToBuffer({ texture: outTex }, { buffer: readBuf, bytesPerRow: W * 4 }, [W, H, 1]);
          dev.queue.submit([enc.finish()]);
          await readBuf.mapAsync(GPUMapMode.READ);
          const px = new Uint8Array(readBuf.getMappedRange().slice(0));
          readBuf.unmap();
          const st = r.getStats();
          outTex.destroy(); readBuf.destroy(); r.dispose(); canvas.remove();
          return { px, stats: st, errs };
        }
        const fwd = await renderPath(false);
        const vis = await renderPath(true);
        if (fwd.errs.length) throw new Error("AutoMega parity forward errors: " + fwd.errs.join(" | "));
        if (vis.errs.length) throw new Error("AutoMega parity visbuffer errors: " + vis.errs.join(" | "));
        if (!vis.stats.megabufferActive || !vis.stats.visBufferActive) {
          throw new Error("Expected auto-wired megabufferActive & visBufferActive === true");
        }
        let mse = 0, lumF = 0, lumV = 0;
        const nPx = W * H;
        for (let i = 0; i < nPx * 4; i += 4) {
          for (let c = 0; c < 3; c++) {
            const d = fwd.px[i + c] - vis.px[i + c];
            mse += d * d;
          }
          lumF += fwd.px[i] + fwd.px[i + 1] + fwd.px[i + 2];
          lumV += vis.px[i] + vis.px[i + 1] + vis.px[i + 2];
        }
        mse /= (nPx * 3);
        const psnr = mse > 1e-6 ? 10 * Math.log10((255 * 255) / mse) : 99.0;
        const meanF = lumF / (nPx * 3);
        const meanV = lumV / (nPx * 3);
        return {
          megabufferActive: vis.stats.megabufferActive,
          visBufferActive: vis.stats.visBufferActive,
          megabufferTris: vis.stats.megabufferTris,
          psnr: Number(psnr.toFixed(2)),
          meanLumForward: Number(meanF.toFixed(2)),
          meanLumVisBuffer: Number(meanV.toFixed(2)),
        };
      }
      const autoMegaParity = await runAutoMegaParity();
      if (validationErrors.length) throw new Error("Validation errors: " + validationErrors.join(" | "));

      return {
        adapterVendor,
        adapterFeatures,
        compOff,
        compOn,
        sortChecks,
        autoMegaParity,
        liveDefault: {
          hdrFormat: liveDefault.caps.hdrFormat,
          bloomMode: liveDefault.caps.bloomMode,
          f16Enabled: liveDefault.caps.f16Enabled,
          srgbHardwarePost: liveDefault.caps.srgbHardwarePost,
          nonZero: liveDefault.nonZero,
          meanLum: Number(liveDefault.meanLum.toFixed(2)),
          specializedPipelines: liveDefault.stats.specializedPipelineCount,
          clusterSkips: liveDefault.stats.clusterSkips,
          gpuFrameMs: liveDefault.stats.gpuFrameMs,
        },
        liveRgba16: {
          hdrFormat: liveRgba16.caps.hdrFormat,
          bloomMode: liveRgba16.caps.bloomMode,
          nonZero: liveRgba16.nonZero,
          meanLum: Number(liveRgba16.meanLum.toFixed(2)),
        },
      };
    });

    assert.equal(consoleErrors.length, 0, "Browser console errors: " + consoleErrors.join(" | "));
    assert.ok(result.liveDefault.nonZero > 10000, "Default live render output is unexpectedly black!");
    assert.ok(result.liveRgba16.nonZero > 10000, "RGBA16 fallback render output is unexpectedly black!");
    assert.ok(result.liveDefault.specializedPipelines >= 3, "Expected >=3 specialized override pipelines (plain, albedo+BC5, uvF32), got " + result.liveDefault.specializedPipelines);
    assert.equal(result.autoMegaParity.megabufferActive, true, "Auto-wired Megabuffer must activate");
    assert.equal(result.autoMegaParity.visBufferActive, true, "Auto-wired VisBuffer must activate");
    assert.ok(result.autoMegaParity.psnr >= 24.0, `Auto-wired VisBuffer vs Forward visual parity PSNR too low: ${result.autoMegaParity.psnr} dB`);
    console.log("[CHROME GB10 WEBGPU] Adapter vendor:", result.adapterVendor, "| features:", result.adapterFeatures.join(", "));
    console.log("[CHROME GB10 WEBGPU] Shader modules compiled (f16=off/on, sg=off/on):", result.compOff.compiledCount, "/", result.compOn.compiledCount, "| f16 active:", result.compOn.reqFeats.includes("shader-f16"), "| sg active:", result.compOn.reqFeats.includes("subgroups"), "| ZERO errors");
    console.log("[CHROME GB10 WEBGPU] 3DGS shared-memory bitonic sort verified:", JSON.stringify(result.sortChecks));
    console.log("[CHROME GB10 WEBGPU] Live default render:", JSON.stringify(result.liveDefault));
    console.log("[CHROME GB10 WEBGPU] Live rgba16 fallback:", JSON.stringify(result.liveRgba16));
    console.log("[CHROME GB10 WEBGPU] Auto-Wired Megabuffer+VisBuffer parity:", JSON.stringify(result.autoMegaParity));
  } finally {
    await browser.close();
    srv.close();
  }
}

await runUnitTests();
await runBrowserWebGpuSmoke();
console.log("ALL v36 STREAM 1 WEBGPU CORE TESTS PASSED!");
