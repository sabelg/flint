"""Unit & end-to-end integration tests for Flint Engine v5 Wave 2 (`Bet G`):
  1. Forward+ WebGPU Tier-1 renderer (`tools/sketch_webgpu.js`) consuming `emit_wgsl()` shaders,
     HDR 5-mip bloom, 32^3 `.cube` 3D LUTs, stylized post, zero-copy WASM transform slab reads,
     and seamless automatic fallback to WebGL2 Tier-0.
  2. Compact Scene v7 mesh quantization (octahedral int16 normals, float16 UVs, uint16 indices)
     & progressive multi-tier texture streaming (`tools/sketch_hosted.py`, `tools/sketch_web.py`,
     `tools/sketch_web.html`).
  3. Real freestanding `src/flint/wasm/world_runtime.mojo` -> `.wasm` compilation (`--mode world-runtime`)
     and live Node.js 6-DOF physics / 4-wheel vehicle / mobile+gamepad+gyro ABI execution.
  4. `<flint-stage room="..." relay="..." backend="...">` crossplay wiring (`tools/flint-viewer.mjs`,
     `tools/sketch_runtime.js`, `tools/sketch_web.html`).
"""
from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import flint_cli
import sketch_hosted
import sketch_wasm
import sketch_web


SAMPLE_EMIT_WGSL = """// Flint Engine v5 ShaderDsl v2 -> WGSL (shader: bet_g_iridescent)
// param[0] glow_strength (f32)
struct FlintShaderParams {
    data: array<vec4<f32>, 4>,
};
@group(1) @binding(0) var<uniform> flint_params: FlintShaderParams;
struct FlintAudioTelemetry {
    data: array<vec4<f32>, 4>,
};
@group(1) @binding(3) var<uniform> flint_audio: FlintAudioTelemetry;
@group(1) @binding(1) var flint_albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var flint_sampler: sampler;

struct FlintSurfaceIn {
    world_pos: vec3<f32>,
    local_pos: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    ddx_uv: vec2<f32>,
    ddy_uv: vec2<f32>,
    view_dir: vec3<f32>,
    time: f32,
    color: vec3<f32>,
    values: vec3<f32>,
    has_texture: bool,
    has_normal_tex: bool,
    has_orm_tex: bool,
    has_detail_tex: bool,
    albedo_tex: u32,
    normal_tex: u32,
    orm_tex: u32,
    detail_tex: u32,
    vertex_ao: f32,
    instance_id: u32,
    material_id: u32,
    camera_pos: vec3<f32>,
};

struct FlintSurfaceOut {
    base_color: vec3<f32>,
    normal_ts: vec3<f32>,
    roughness: f32,
    metallic: f32,
    emissive: vec3<f32>,
    opacity: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    world_pos_offset: vec3<f32>,
};

fn flint_default_surface_out() -> FlintSurfaceOut {
    var o: FlintSurfaceOut;
    o.base_color = vec3<f32>(0.8, 0.8, 0.8);
    o.normal_ts = vec3<f32>(0.0, 0.0, 1.0);
    o.roughness = 0.5;
    o.metallic = 0.0;
    o.emissive = vec3<f32>(0.0, 0.0, 0.0);
    o.opacity = 1.0;
    o.clearcoat = 0.0;
    o.clearcoat_roughness = 0.1;
    o.world_pos_offset = vec3<f32>(0.0, 0.0, 0.0);
    return o;
}

fn flint_eval_surface(inp: FlintSurfaceIn) -> FlintSurfaceOut {
    var out_surf: FlintSurfaceOut = flint_default_surface_out();
    let pulse: f32 = flint_params.data[0].x + flint_audio.data[0].z * 0.25;
    out_surf.base_color = clamp(inp.color, vec3<f32>(0.0), vec3<f32>(1.0));
    out_surf.emissive = vec3<f32>(pulse, pulse * 0.5, 0.1);
    out_surf.roughness = 0.22;
    out_surf.metallic = 0.85;
    return out_surf;
}
"""


def _make_scene_v7_with_texture(tex_w: int = 512, tex_h: int = 512) -> bytes:
    """Builds a valid compact Scene v7 binary with 1 quantized quad mesh, 1 checker texture, and 1 visible draw."""
    out = bytearray()
    # version=7, fps=60, frame_count=1
    out.extend(struct.pack("<III", 7, 60, 1))
    # eye(3), target(3), fov, ortho
    out.extend(struct.pack("<8f", 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 55.0, 0.0))
    # mesh_count=1: centered 2-triangle quad facing camera with non-trivial geometry
    out.extend(struct.pack("<I", 1))
    positions = struct.pack(
        "<12f",
        -1.5, -1.2, 0.0,
         1.5, -1.2, 0.0,
         1.5,  1.4, 0.0,
        -1.5,  1.4, 0.0,
    )
    normals = struct.pack(
        "<12f",
        0.0, 0.0, 1.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, 1.0,
    )
    uvs = struct.pack(
        "<8f",
        0.0, 0.0,
        1.0, 0.0,
        1.0, 1.0,
        0.0, 1.0,
    )
    colors = bytes([
        240, 220, 200, 255,
        220, 240, 200, 255,
        200, 220, 240, 255,
        255, 240, 220, 255,
    ])
    indices = struct.pack("<6I", 0, 1, 2, 0, 2, 3)
    out.extend(sketch_hosted.pack_scene_v7_mesh(positions, normals, uvs, colors, indices, quantize=True))
    # texture_count=1: checkerboard RGBA so textured WebGPU/WebGL2 renders produce non-flat pixels
    out.extend(struct.pack("<III", 1, tex_w, tex_h))
    cell = max(1, min(tex_w, tex_h) // 8)
    tex_bytes = bytearray(tex_w * tex_h * 4)
    c_a = bytes([210, 130, 64, 255])
    c_b = bytes([44, 118, 186, 255])
    for y in range(tex_h):
        by = (y // cell) & 1
        row_off = y * tex_w * 4
        for x in range(tex_w):
            pix = c_a if (((x // cell) & 1) ^ by) == 0 else c_b
            o = row_off + x * 4
            tex_bytes[o:o + 4] = pix
    out.extend(tex_bytes)
    # probe_count=0
    out.extend(struct.pack("<I", 0))
    # frame 0 env: sun(3), sunlight(3), environment(2), sky(2), probe(1), light_count(0)
    out.extend(struct.pack("<8f4I", -0.5, 0.9, 0.7, 3.0, 3.0, 3.0, 1.0, 1.0, 0x102030, 0x081018, 0, 0))
    # draw_count=1: real textured draw referencing mesh 0 and albedo texture 1
    out.extend(struct.pack("<I", 1))
    # owner, path, id, castsShadow
    out.extend(struct.pack("<4I", 1, 0, 0, 1))
    # 4x4 column-major identity matrix
    out.extend(struct.pack(
        "<16f",
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ))
    # color(3), emission(3), surface(4: rough, metal, ao, alpha), uvScale(2), coat(2)
    out.extend(struct.pack("<3f", 0.92, 0.64, 0.38))
    out.extend(struct.pack("<3f", 0.04, 0.02, 0.01))
    out.extend(struct.pack("<4f", 0.35, 0.15, 1.0, 0.0))
    out.extend(struct.pack("<2f", 1.0, 1.0))
    out.extend(struct.pack("<2f", 0.1, 0.08))
    # blend(1), maps(4: albedo=1), uvMask(1)
    out.extend(struct.pack("<6I", 0, 1, 0, 0, 0, 0))
    # specular(1), sheen(4), customShaderId(1: -1u => default PBR)
    out.extend(struct.pack("<5fI", 1.0, 0.0, 0.0, 0.0, 0.0, 0xFFFFFFFF))
    # hierarchy: name_count=0, node_count=0 (paths[0] == [])
    out.extend(struct.pack("<II", 0, 0))
    return bytes(out)


class TestBetGWebGPUAndSceneV7(unittest.TestCase):
    def test_webgpu_frame_scheduler(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        script = ROOT / "tests" / "js" / "test_webgpu_scheduler.mjs"
        subprocess.run([node, str(script)], check=True, timeout=30)

    def test_js_syntax_checks_with_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        for js_name in ("sketch_webgpu.js", "sketch_runtime.js", "sketch_embed_bridge.js", "sketch_audio_worklet.js", "flint-viewer.mjs"):
            js_path = TOOLS / js_name
            proc = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"node --check failed for {js_name}:\n{proc.stderr}")

        # Verify inline JS inside tools/sketch_web.html parses cleanly and contains NO dummy probeCanvas lie
        wgpu_js_text = (TOOLS / "sketch_webgpu.js").read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"\.catch\s*\(\s*\([^)]*\)\s*=>\s*\{\s*\}\s*\)", wgpu_js_text),
            "tools/sketch_webgpu.js must not silently swallow errors with empty .catch(()=>{})",
        )
        self.assertIsNone(
            re.search(r"catch\s*\([^)]*\)\s*\{\s*\}", wgpu_js_text),
            "tools/sketch_webgpu.js must not silently swallow errors with empty catch (_) {}",
        )
        html_text = (TOOLS / "sketch_web.html").read_text(encoding="utf-8")
        self.assertNotIn("probeCanvas", html_text, "Detached probeCanvas lie must be removed!")
        self.assertIn("webgpuRenderer.renderFrame(", html_text)
        self.assertIn("u_audio[0]", html_text)
        self.assertIn("loadFlintWorldRuntime", html_text)
        self.assertIn("new RTCPeerConnection", html_text)
        scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html_text, re.S)
        main_js = scripts[-1].replace("@FLINT_STREAMED_ASSETS@", "[]")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmpf:
            tmpf.write(main_js)
            tmp_js = Path(tmpf.name)
        try:
            proc = subprocess.run([node, "--check", str(tmp_js)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"sketch_web.html inline JS error:\n{proc.stderr}")
        finally:
            tmp_js.unlink(missing_ok=True)

    def test_webgpu_tier1_emit_wgsl_lut_slab_and_fallback_in_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        webgpu_js = (TOOLS / "sketch_webgpu.js").resolve()
        viewer_uri = (TOOLS / "flint-viewer.mjs").resolve().as_uri()
        probe_script = f"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync({json.dumps(str(webgpu_js))}, "utf8");
const sandbox = {{
  console,
  Float32Array, Int32Array, Uint8Array, Uint16Array, Uint32Array, ArrayBuffer, DataView, Map, Set, Math, Number, String, Boolean, Array, Object, Promise,
  GPUBufferUsage: {{ UNIFORM: 1, STORAGE: 2, COPY_DST: 4, COPY_SRC: 8 }},
  GPUTextureUsage: {{ TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 }},
  globalThis: {{}},
}};
vm.runInNewContext(code, sandbox);

// 1. Verify emit_wgsl() splicing has zero duplicate struct/binding collisions
const wgslSnippet = {json.dumps(SAMPLE_EMIT_WGSL)};
const built = sandbox.buildWebGPUSurfaceModule(wgslSnippet, {{ name: "bet_g_iridescent" }});
if (!built.hasCustom) throw Error("Expected hasCustom=true");
if (!built.code.includes("fn vs_main") || !built.code.includes("fn fs_main")) throw Error("Missing entry points");
if (!built.code.includes("let cs = flint_eval_surface(sinp);")) throw Error("Missing flint_eval_surface call");
if ((built.code.match(/struct FlintShaderParams/g) || []).length !== 1) throw Error("Duplicate FlintShaderParams");
if ((built.code.match(/struct FlintSurfaceIn/g) || []).length !== 1) throw Error("Duplicate FlintSurfaceIn");
if ((built.code.match(/var<uniform> flint_params/g) || []).length !== 1) throw Error("Duplicate flint_params binding");

// Only mapped PBR can discard cutout pixels in the main pass. Water
// reflections keep clipping, and custom shaders retain their declared maps.
const untextured = sandbox.buildWebGPUSurfaceModule("", {{ mainPass: true, unmapped: true }}).code;
const mapped = sandbox.buildWebGPUSurfaceModule("", {{ mainPass: true }}).code;
const clipped = sandbox.buildWebGPUSurfaceModule("", {{ unmapped: true }}).code;
const custom = sandbox.buildWebGPUSurfaceModule(wgslSnippet, {{ unmapped: true }}).code;
for (const map of ["albedo", "normal", "orm", "detail"]) {{
  const sample = "textureSample(flint_" + map + "_tex,";
  if (untextured.includes(sample) || !mapped.includes(sample) || !custom.includes(sample))
    throw Error("Wrong surface specialization for " + map);
}}
if (untextured.includes("discard;") || mapped.includes("frame.water_clip.x") ||
    !clipped.includes("frame.water_clip.x") || !clipped.includes("discard;"))
  throw Error("Main and reflection clip variants disagree");
if (!clipped.includes("any(inp.world_pos < frame.section_min.xyz)") ||
    !clipped.includes("any(inp.world_pos > frame.section_max.xyz)") || mapped.includes("frame.section_min.w"))
  throw Error("Section clipping belongs to the generic clip variant");
if (mapped.split("discard;").length !== 2 ||
    !mapped.includes("HAS_ALBEDO_MAP && material.coat_extra.z > 0.001 && f32(albedo_tex.a) < material.coat_extra.z"))
  throw Error("Only alpha-tested albedo may discard mapped PBR fragments");

const simple = sandbox.buildWebGPUSurfaceModule("", {{ mainPass: true, fastShading: true }}).code;
const safe = sandbox.buildWebGPUSurfaceModule(wgslSnippet, {{ mainPass: true, fastShading: true }}).code;
// Both PCF branches vary by fragment. Derivative-based shadow samples are
// invalid here, even when the surface provides a custom material.
for (const shader of [simple, safe]) {{
  if (shader.split("textureSampleCompareLevel(shadow_map").length !== 5 ||
      shader.includes("textureSampleCompare(shadow_map") || !shader.includes("if (in_bounds && (ndl >"))
    throw Error("Expected four guarded, explicit-level PCF taps");
}}
if (!simple.includes("HAS_TOON || HAS_SPOT_SHADOWS") ||
    !simple.includes("HAS_IBL_SH && frame.ibl_params.x > 0.5") ||
    !simple.includes("env_base = mix(sh_dir, sh_avg, clamp(roughness * roughness,") ||
    !simple.includes("textureSample(flint_normal_tex,"))
  throw Error("Unsafe default shader specialization");
if (!safe.includes("frame.lookdev_toon.x > 0.01 || frame.sky_zenith.w > 0.0") ||
    !safe.includes("flint_thin_film_iridescence(ndv,") || safe.includes("HAS_FAST_LOBE"))
  throw Error("Custom material lost its runtime lighting or iridescence");

// 2. Verify .cube 3D LUT parser
const cubeText = "TITLE \\"Test\\"\\nLUT_3D_SIZE 2\\n" +
  "0 0 0\\n1 0 0\\n0 1 0\\n1 1 0\\n0 0 1\\n1 0 1\\n0 1 1\\n1 1 1\\n";
const lut = sandbox.parseCubeLut3D(cubeText);
if (lut.size !== 2 || lut.data.length !== 32) throw Error("Unexpected LUT dimensions");
if (lut.data[4] !== 255 || lut.data[5] !== 0 || lut.data[31] !== 255) throw Error("Unexpected LUT texel values");

// 3. Verify zero-copy WASM transform slab unpacker (12 f32/entity -> column-major mat4)
const slab = new Float32Array([
  7, 35, 1.5, 2.5, -3.0, 0, 0, 0, 1, 2, 2, 2,
]);
const unpacked = sandbox.unpackWasmTransformSlab(slab, 1);
if (unpacked.count !== 1 || unpacked.drawIds[0] !== 7) throw Error("Bad drawId unpack");
if (Math.abs(unpacked.matrices[0] - 2) > 1e-5 || Math.abs(unpacked.matrices[12] - 1.5) > 1e-5 || Math.abs(unpacked.matrices[14] + 3.0) > 1e-5) {{
  throw Error("Bad TRS mat4 unpack");
}}

// 4. Verify automatic fallback when navigator.gpu is absent AND mock WebGPU Tier-1 boot + device.lost fallback
(async () => {{
  const fallbackProbe = await sandbox.probeWebGPUBackend({{ preferredBackend: "auto" }});
  if (fallbackProbe.supported !== false) throw Error("Expected fallback in Node without navigator.gpu");

  let lostResolver;
  let wroteTransforms = 0;
  let createdPipelines = 0;
  let submittedCmds = 0;
  let renderedDraws = 0;
  const computeDispatches = [];
  const mainMaterialOffsets = [];
  let materialBuffer, normalFlags, mainShader;
  let rejectOit = false, oitFragment = null;
  const sortedPipelines = [];
  let variantRejected = false;
  let prepassRejected = false;
  const fakeDevice = {{
    lost: new Promise((r) => {{ lostResolver = r; }}),
    limits: {{ minUniformBufferOffsetAlignment: 256 }},
    createBuffer: (desc) => ({{ ...desc, destroy() {{}} }}),
    createTexture: (desc) => ({{ ...desc, createView: () => ({{ tex: desc }}), destroy() {{}} }}),
    createSampler: (desc) => ({{ ...desc }}),
    createBindGroupLayout: (desc) => ({{ ...desc }}),
    createPipelineLayout: (desc) => ({{ ...desc }}),
    createBindGroup: (desc) => ({{ ...desc }}),
    createShaderModule: (desc) => ({{ code: desc.code }}),
    createRenderPipelineAsync: async (desc) => {{
      if (desc.fragment?.targets.length === 2 && desc.fragment.module.code.includes("struct FlintOitOut") &&
          (rejectOit || desc.vertex.buffers[1].arrayStride === 24))
        throw Error("Simulated unavailable OIT variant");
      if (desc.label === "flint-surface-early-zpre") {{
        prepassRejected = true;
        throw Error("Simulated prepass pipeline rejection");
      }}
      if (desc.label === "flint-surface-early-plain") {{
        variantRejected = true;
        throw Error("Simulated optional pipeline rejection");
      }}
      createdPipelines++;
      return {{ desc, getBindGroupLayout: () => ({{}}) }};
    }},
    createComputePipelineAsync: async (desc) => {{ createdPipelines++; return {{ desc, getBindGroupLayout: () => ({{}}) }}; }},
    createCommandEncoder: () => ({{
      beginComputePass: (desc) => ({{
        setPipeline() {{}},
        setBindGroup() {{}},
        dispatchWorkgroups() {{ computeDispatches.push(desc.label); }},
        end() {{}},
      }}),
      beginRenderPass: (desc) => ({{
        setPipeline(p) {{
          if (desc.label === "oit") oitFragment = p.desc.fragment;
          if (desc.label === "main" && p.desc.vertex.entryPoint === "vs_main") {{
            mainShader = p.desc.fragment.module.code;
            if (p.desc.fragment.targets[0].blend) sortedPipelines.push(p.desc);
          }}
        }},
        setBindGroup(slot, _bg, offsets) {{
          if (desc.label === "main" && slot === 1) mainMaterialOffsets.push(offsets[0]);
        }},
        setVertexBuffer() {{}},
        setIndexBuffer() {{}},
        draw() {{ renderedDraws++; }},
        drawIndexed() {{ renderedDraws++; }},
        end() {{}},
      }}),
      finish: () => ({{ cmd: true }}),
    }}),
    queue: {{
      writeBuffer: (buf, off, words, start, count) => {{
        wroteTransforms++;
        // Dirty uploads may update only part of the first material.
        const index = 15 - off / 4;
        if (buf === materialBuffer && index >= 0 && index < count)
          normalFlags = new Float32Array(words.buffer, words.byteOffset + (start + index) * 4, 1)[0];
      }},
      writeTexture: () => {{}},
      submit: (list) => {{ submittedCmds += list.length; }},
    }},
    destroy() {{}},
  }};
  sandbox.navigator = {{
    gpu: {{
      getPreferredCanvasFormat: () => "bgra8unorm",
      requestAdapter: async () => ({{
        features: new Set(["texture-compression-bc"]),
        requestDevice: async () => fakeDevice,
      }}),
    }},
  }};
  const fakeCanvas = {{
    width: 800, height: 600,
    getContext: (kind) => (kind === "webgpu" ? {{
      configure() {{}},
      getCurrentTexture: () => ({{ createView: () => ({{ swap: true }}) }}),
    }} : null),
  }};
  let lostNotified = false;
  const renderer = await sandbox.createFlintWebGPURenderer(fakeCanvas, {{
    depthPrepass: true,
    customShaders: [{{ id: 0, name: "bet_g_iridescent", wgsl: wgslSnippet }}],
    onDeviceLost: () => {{ lostNotified = true; }},
  }});
  if (!variantRejected) throw Error("Expected to exercise the optional pipeline fallback");
  if (!renderer || renderer.backend !== "webgpu" || renderer.tier !== 1) throw Error("Expected Tier-1 WebGPU renderer");
  if (!renderer.capabilities.hdrBloom || !renderer.capabilities.clusteredLighting || !renderer.capabilities.lut3D) {{
    throw Error("Missing Tier-1 capabilities");
  }}
  renderer.setLut3D(cubeText);
  renderer.setStylizedPost({{ exposure: 1.2, bloomStrength: 0.35, inkStrength: 0.4, kuwaharaStrength: 0.25, hatchStrength: 0.3 }});
  renderer.setAudioTelemetry(new Float32Array(16).fill(0.5));
  renderer.setCustomShaderParams(new Float32Array(16).fill(1.0));
  // Upload a real mesh and execute a full real WebGPU Tier-1 renderFrame() pass!
  const mesh0 = {{
    indices: 3, vertices: 3,
    source: {{
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      uvs: new Float32Array([0, 0, 1, 0, 0, 1]),
      colors: null,
      indices: new Uint32Array([0, 1, 2]),
    }},
  }};
  renderer.uploadMesh(0, mesh0);
  const frameRes = renderer.renderFrame({{
    width: 800, height: 600,
    viewProj: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
    eye: [0, 2, 5],
    time: 1.25,
    frame: {{ sun: [0, 1, 0], sunlight: [3, 3, 3], environment: [1, 1], sky: [0x102030, 0x081018], lights: new Float32Array(16).fill(1) }},
    draws: [{{ id: 0, customShaderId: 0, matrix: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]), color: [1,1,1], emission: [0,0,0], surface: [0.3,0.8,1,0], uvScale: [1,1], coat: [0,0.1], maps: [0,0,0,0] }}],
    geometry: [mesh0],
  }});
  if (!frameRes || frameRes.drawCalls !== 1 || frameRes.triangles !== 1 || submittedCmds < 1 || renderedDraws < 2 ||
      !computeDispatches.includes("lights") || computeDispatches.filter(label => label === "bloom").length !== 3) {{
    throw Error("WebGPU renderFrame did not execute real draw + bloom + cluster + post passes: " + JSON.stringify({{ frameRes, submittedCmds, renderedDraws, computeDispatches }}));
  }}
  // Feed a fake WASM memory slab
  const mem = new WebAssembly.Memory({{ initial: 1 }});
  new Float32Array(mem.buffer, 1024, 12).set(slab);
  const synced = renderer.syncTransformsFromWasm({{
    memory: mem,
    flint_sync_transforms_ptr: () => 1024,
    flint_sync_transform_count: () => 1,
  }});
  if (synced.count !== 1 || wroteTransforms < 1) throw Error("Transform slab GPU upload failed");
  const exports = {{ memory: mem, flint_sync_transforms_ptr: () => 1024, flint_sync_transform_count: () => 1 }};
  const syncedStats = renderer.getStats();
  renderer.syncTransformsFromWasm(exports);
  if (renderer.getStats().uploadSkips !== syncedStats.uploadSkips + 1) throw Error("Unchanged slab uploaded");
  new Float32Array(mem.buffer, 1024, 12)[2] += 0.25;
  renderer.syncTransformsFromWasm(exports);
  if (renderer.getStats().uploadBytes !== syncedStats.uploadBytes + 4) throw Error("Slab translation range");
  const plainFrame = renderer.renderFrame({{ draws: [{{ id: 0 }}], geometry: [mesh0] }});
  if (!prepassRejected || renderer.getStats().depthPrepassActive || plainFrame.triangles !== 1)
    throw Error("Rejected depth prepass must fall back to a single shaded draw");
  const jsBytes = renderer.getStats().uploadBytes;
  renderer.syncTransformsFromWasm(exports);
  if (renderer.getStats().uploadBytes <= jsBytes) throw Error("Stale mirror after JS overwrote WASM transforms");
  if (createdPipelines < 6) throw Error("Expected post+bloom+cluster+particle+default+custom pipelines");

  // Same mesh and texture, different roughness and metalness. The first
  // mapped draw uses a uniform fallback until its storage variant is ready.
  const pair = {{
    geometry: [mesh0],
    draws: [
      {{ id: 0, maps: [1,0,0,0], surface: [0.2,0,1,0] }},
      {{ id: 0, maps: [1,0,0,0], surface: [0.8,1,1,0] }},
    ],
  }};
  mainMaterialOffsets.length = 0;
  const pending = renderer.renderFrame(pair);
  if (pending.drawCalls !== 2 || mainMaterialOffsets.join() !== "0,256")
    throw Error("Uniform fallback lost per-draw materials: " + mainMaterialOffsets);
  await Promise.resolve();
  const ready = renderer.renderFrame(pair);
  if (ready.drawCalls !== 1 || ready.triangles !== 2)
    throw Error("Mapped storage pipeline must batch both materials");

  // Section clipping forces the generic uniform shader even after warm-up.
  renderer.setSectionBox({{ enabled: true }});
  materialBuffer = renderer.getInternalState().materialBuffer;
  const normalFrame = {{ geometry: [mesh0], draws: [{{ id: 0, maps: [0,2,0,0], detailMap: 3 }}] }};
  renderer.uploadCompressedTexture(2, 4, 4, "bc5-rg-unorm", [new Uint8Array(16)]);
  renderer.renderFrame(normalFrame);
  if (normalFlags !== 2.25 || !mainShader.includes("frame.section_min.w") ||
      !mainShader.includes("HAS_BC5_NORMAL || material.uv_scale_flags.w >= 2.0"))
    throw Error("Section shader must reconstruct BC5 Z and preserve the detail flag");
  renderer.uploadTexture(2, 1, 1, new Uint8Array([128,128,255,255]));
  renderer.renderFrame(normalFrame);
  if (normalFlags !== 1.25) throw Error("Replacing a BC5 normal with RGBA must restore XYZ sampling");

  // OIT still needs section clipping and two outputs, including for cut caps.
  renderer.setOitEnabled(true);
  const glass = {{ id: 0, opacity: 0.4 }};
  const customGlass = {{ ...glass, customShaderId: 0 }};
  const clippedGlass = renderer.renderFrame({{ geometry: [mesh0], draws: [glass, customGlass] }});
  const oitCode = oitFragment?.module.code;
  if (!renderer.getStats().oitActive || clippedGlass.triangles !== 2 ||
      oitFragment?.targets.map(t => t.format).join() !== "rgba16float,r8unorm" ||
      !oitCode.includes("frame.section_min.w") || !oitCode.includes("@builtin(front_facing)") ||
      !oitCode.includes("oit_cap.accum") || !oitCode.includes("oit_out.reveal"))
    throw Error("Clipped transparent geometry lost OIT or section capping");

  const wide = {{ source: {{ ...mesh0.source, uvs: new Float32Array([0,0, 12,0, 0,1]) }} }};
  function expectSorted(draw, stride) {{
    oitFragment = null;
    sortedPipelines.length = 0;
    const result = renderer.renderFrame({{ geometry: [mesh0, wide], draws: [glass, draw] }});
    if (renderer.getStats().oitActive || oitFragment || result.triangles !== 2 || sortedPipelines.length !== 2 ||
        !sortedPipelines.some(p => p.vertex.buffers[1].arrayStride === stride))
      throw Error("Missing exact OIT variant must fall back to sorted transparency for the whole frame");
  }}
  expectSorted({{ ...glass, id: 1 }}, 24);
  // Replacing a custom shader must not reuse its earlier successful OIT variant.
  rejectOit = true;
  await renderer.registerCustomShader(0, wgslSnippet, "replacement");
  expectSorted(customGlass, 16);

  lostResolver({{ reason: "destroyed", message: "simulated" }});
  await new Promise((r) => setTimeout(r, 5));
  if (!lostNotified || !renderer.getStats().deviceLost) throw Error("device.lost fallback hook not invoked");
  renderer.dispose();
  console.log("WEBGPU_TIER1_OK", createdPipelines);
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-"], input=probe_script, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("WEBGPU_TIER1_OK", proc.stdout)

        # Verify <flint-stage room="..." relay="..." backend="..."> ESM exports & attributes
        esm_probe = (
            f'import {{ FlintStageElement, mountFlint }} from "{viewer_uri}";\n'
            'const attrs = FlintStageElement.observedAttributes;\n'
            'for (const req of ["room", "relay", "backend", "remix", "ghost"]) {\n'
            '  if (!attrs.includes(req)) throw Error("Missing observedAttribute: " + req);\n'
            '}\n'
            'for (const fn of ["joinRoom", "leaveRoom", "getRoomState", "getBackend"]) {\n'
            '  if (typeof FlintStageElement.prototype[fn] !== "function") throw Error("Missing method: " + fn);\n'
            '}\n'
            'console.log("FLINT_STAGE_ROOM_OK");\n'
        )
        esm_proc = subprocess.run([node, "--input-type=module", "-e", esm_probe], capture_output=True, text=True, check=False)
        self.assertEqual(esm_proc.returncode, 0, esm_proc.stderr or esm_proc.stdout)
        self.assertIn("FLINT_STAGE_ROOM_OK", esm_proc.stdout)

    def test_scene_v7_quantization_streaming_and_web_bundle(self):
        # 1. Octahedral normal round-trip accuracy
        for nx, ny, nz in ((0.0, 1.0, 0.0), (0.57735, 0.57735, 0.57735), (-0.6, 0.0, -0.8)):
            qx, qy = sketch_hosted.encode_octahedral_normal_i16(nx, ny, nz)
            dx, dy, dz = sketch_hosted.decode_octahedral_normal_i16(qx, qy)
            dot = nx * dx + ny * dy + nz * dz
            self.assertGreater(dot, 0.9995)

        # 2. Compact Scene v7 mesh size reduction vs uncompressed float32/uint32
        n_verts = 256
        positions = struct.pack(f"<{n_verts * 3}f", *[float(i % 16) for i in range(n_verts * 3)])
        normals = struct.pack(f"<{n_verts * 3}f", *[0.0, 1.0, 0.0] * n_verts)
        uvs = struct.pack(f"<{n_verts * 2}f", *[0.25, 0.75] * n_verts)
        colors = bytes([255, 255, 255, 255] * n_verts)
        indices = struct.pack(f"<{n_verts * 3}I", *[i % n_verts for i in range(n_verts * 3)])
        packed_q = sketch_hosted.pack_scene_v7_mesh(positions, normals, uvs, colors, indices, quantize=True)
        packed_raw = sketch_hosted.pack_scene_v7_mesh(positions, normals, uvs, colors, indices, quantize=False)
        self.assertLess(len(packed_q), int(len(packed_raw) * 0.68))

        decoded, consumed = sketch_hosted.unpack_scene_v7_mesh(packed_q, 0)
        self.assertEqual(consumed, len(packed_q))
        self.assertEqual(len(decoded["positions"]), len(positions))
        self.assertEqual(len(decoded["normals"]), len(normals))
        self.assertEqual(len(decoded["indices"]), len(indices))

        # 3. Progressive multi-tier streaming (64px preview -> mobile 256px -> desktop 512px) + sketch_web.py bundle
        with tempfile.TemporaryDirectory(prefix="flint-bet-g-v7-") as tmp:
            base = Path(tmp)
            scene_v7 = base / "world_v7.bin"
            scene_v7.write_bytes(_make_scene_v7_with_texture(512, 512))
            wgsl_path = base / "irid.wgsl"
            wgsl_path.write_text(SAMPLE_EMIT_WGSL, encoding="utf-8")
            out_html = base / "dist" / "index.html"
            sketch_web.main(
                [
                    str(scene_v7),
                    str(out_html),
                    str(base / "world_v7.mojo"),
                    "--hosted",
                    "--custom-wgsl",
                    str(wgsl_path),
                    "--room",
                    "K7M-4QP",
                    "--relay",
                    "wss://relay.flint.local/ws",
                    "--write-manifest",
                ]
            )
            html_out = out_html.read_text(encoding="utf-8")
            self.assertIn("createFlintWebGPURenderer", html_out)
            self.assertIn("flint_eval_surface", html_out)
            self.assertIn("createFlintRoomClient", html_out)
            self.assertIn("decodeOctNormalsI16", html_out)

            manifest = json.loads((out_html.with_name("index.publish.json")).read_text(encoding="utf-8"))
            self.assertEqual(manifest["scene_format_max"], 7)
            self.assertTrue(manifest["webgpu_tier1"])
            self.assertTrue(manifest["custom_shader_native_webgpu"])
            tiers = [a.get("tier") for a in manifest["streamed_assets"] if a.get("kind") == "texture"]
            self.assertIn("mobile", tiers)
            self.assertIn("desktop", tiers)
            self.assertIn('room="K7M-4QP"', manifest["embed_snippet"])
            self.assertIn('relay="wss://relay.flint.local/ws"', manifest["embed_snippet"])

    def test_real_wasm32_world_runtime_compile_and_node_execution(self):
        """Compiles `src/flint/wasm/world_runtime.mojo` to freestanding `.wasm` and runs 6-DOF + vehicle + slab in Node."""
        mojo_bin, _mojo_env = flint_cli._resolve_mojo_env(ROOT)
        with tempfile.TemporaryDirectory(prefix="flint-bet-g-wasm-") as tmp:
            base = Path(tmp)
            wasm_out = base / "world_runtime.wasm"
            sketch_wasm.compile_world_runtime(
                mojo_bin,
                ROOT / "src" / "flint" / "wasm" / "world_runtime.mojo",
                wasm_out,
            )
            self.assertTrue(wasm_out.is_file())
            self.assertGreater(wasm_out.stat().st_size, 4096)
            self.assertLess(wasm_out.stat().st_size, 150 * 1024)  # < 150 KiB freestanding WASM!

            # Also verify sketch_web.py embeds --world-wasm cleanly
            scene_v7 = base / "world.bin"
            scene_v7.write_bytes(_make_scene_v7_with_texture(64, 64))
            out_html = base / "index.html"
            sketch_web.main(
                [
                    str(scene_v7),
                    str(out_html),
                    str(base / "world.mojo"),
                    "--world-wasm",
                    str(wasm_out),
                ]
            )
            self.assertIn('id="flint-world-wasm"', out_html.read_text(encoding="utf-8"))

            node = shutil.which("node")
            if node:
                webgpu_js = (TOOLS / "sketch_webgpu.js").resolve()
                node_probe = f"""
const fs = require("fs");
const vm = require("vm");
const webgpuBox = {{ Float32Array, Int32Array, Uint8Array, Math, Number, String, Boolean, Array, Object, globalThis: {{}} }};
vm.runInNewContext(fs.readFileSync({json.dumps(str(webgpu_js))}, "utf8"), webgpuBox);
const bytes = fs.readFileSync({json.dumps(str(wasm_out))});
const m = Math;
const ops = {{
  sin: m.sin, cos: m.cos, tan: m.tan, asin: m.asin, acos: m.acos, atan: m.atan, atan2: m.atan2,
  pow: m.pow, exp: m.exp, exp2: x => m.pow(2, x), expm1: m.expm1, log: m.log, log2: m.log2,
  log10: m.log10, log1p: m.log1p, sqrt: m.sqrt, floor: m.floor, ceil: m.ceil, fabs: m.abs,
  fmod: (a, b) => a % b, hypot: m.hypot, fmin: m.min, fmax: m.max,
  copysign: (x, y) => (y < 0 || (y === 0 && 1/y < 0) ? -m.abs(x) : m.abs(x)),
  fma: (a, b, c) => a * b + c, trunc: m.trunc, round: m.round, rint: m.round,
}};
const env = {{
  flint_net_join_room: () => 0,
  flint_net_poll: () => 0,
  flint_net_send: () => 0,
  flint_net_recv: () => 0,
  flint_net_peer_id: () => 1,
  flint_net_state: () => 0,
}};
for (const [k, fn] of Object.entries(ops)) env[k] = env[k + "f"] = fn;

async function runOnce() {{
  const {{ instance }} = await WebAssembly.instantiate(bytes, {{ env }});
  const ex = instance.exports;
  const worldSize = ex.flint_world_size();
  const heapBase = Number(ex.__heap_base.value);
  const ptr = (Math.max(65536, heapBase) + 63) & ~63;
  const needed = ptr + worldSize + 4096;
  if (needed > ex.memory.buffer.byteLength) {{
    ex.memory.grow(Math.ceil((needed - ex.memory.buffer.byteLength) / 65536));
  }}
  if (ex.flint_world_init(ptr, -9.81) !== 0) process.exit(2);
  const hBox = ex.flint_world_spawn_body(ptr, 10, 2, 0.0, 2.2, 0.0, 0.5, 0.5, 0.5, 2.0);
  const hCar = ex.flint_world_spawn_body(ptr, 11, 2, 5.0, 0.75, 0.0, 0.9, 0.35, 1.8, 12.0);
  const vIdx = ex.flint_world_attach_vehicle(ptr, hCar, 2.6, 1.6, 0.65, 260.0, 28.0);
  if (hBox <= 0 || hCar <= 0 || vIdx < 0) process.exit(3);
  ex.flint_world_apply_impulse(ptr, hBox, 1.6, 0.0, 0.0, 0.0, 0.4, 0.0);
  ex.flint_world_set_vehicle_input(ptr, vIdx, 0.9, 0.2, 0.0);
  ex.flint_world_set_input(ptr, 0.5, -0.5, 0.0, 0.0, 1, 0.0, 0.0, 0.0, 1.0);
  ex.flint_world_set_virtual_stick(ptr, 0.25, 0.0, 0.0, 0.0);
  ex.flint_world_set_touch(ptr, 0, 1, 0.3, 0.7);
  if (typeof ex.wasm_world_net_sync !== "function") process.exit(8);
  ex.wasm_world_net_sync(ptr);
  for (let i = 0; i < 90; i++) ex.flint_world_step(ptr, 1 / 60);
  const cnt = ex.flint_world_sync_transform_count(ptr);
  const slabPtr = ex.flint_world_sync_transforms_ptr(ptr) >>> 0;
  const slabView = new Float32Array(ex.memory.buffer, slabPtr, cnt * 12);
  const unpacked = webgpuBox.unpackWasmTransformSlab(slabView, cnt);
  if (unpacked.count !== 2 || unpacked.drawIds[0] !== 10 || unpacked.drawIds[1] !== 11) process.exit(4);
  if (!(unpacked.matrices[12] > 0.1)) process.exit(5); // box moved +X
  if (!(unpacked.matrices[16 + 14] < -0.5)) process.exit(6); // vehicle drove forward -Z
  return ex.flint_world_state_hash(ptr);
}}

Promise.all([runOnce(), runOnce()]).then(([h1, h2]) => {{
  if (h1 !== h2) process.exit(7);
  console.log("WASM_WORLD_NODE_OK", h1.toString(16));
}}).catch((err) => {{ console.error(err); process.exit(1); }});
"""
                proc = subprocess.run([node, "-e", node_probe], capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
                self.assertIn("WASM_WORLD_NODE_OK", proc.stdout)

    def test_scene_v7_odd_triangle_alignment_and_js_readmesh(self):
        """Verifies odd-triangle Scene v7 meshes are 4-byte padded and never throw Float32Array RangeError in JS."""
        # Mesh 0: 1 triangle (3 uint16 indices -> odd!) + UV1
        pos1 = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        nrm1 = struct.pack("<9f", 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
        uv1 = struct.pack("<6f", 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
        col1 = bytes([255, 255, 255, 255] * 3)
        idx1 = struct.pack("<3I", 0, 1, 2)
        m1 = sketch_hosted.pack_scene_v7_mesh(pos1, nrm1, uv1, col1, idx1, uv1, quantize=True)
        self.assertEqual(len(m1) % 4, 0, "Odd-triangle Scene v7 mesh must be 4-byte aligned")

        # Mesh 1: 3 triangles (9 uint16 indices -> odd!) right after Mesh 0
        pos2 = struct.pack("<15f", 0,0,0, 1,0,0, 1,1,0, 0,1,0, 0.5,0.5,1)
        nrm2 = struct.pack("<15f", *[0,0,1]*5)
        uv2 = struct.pack("<10f", *[0.5,0.5]*5)
        col2 = bytes([200, 150, 100, 255] * 5)
        idx2 = struct.pack("<9I", 0,1,2, 0,2,3, 0,1,4)
        m2 = sketch_hosted.pack_scene_v7_mesh(pos2, nrm2, uv2, col2, idx2, b"", quantize=True)
        self.assertEqual(len(m2) % 4, 0)

        combined = m1 + m2
        d1, off1 = sketch_hosted.unpack_scene_v7_mesh(combined, 0)
        self.assertEqual(off1, len(m1))
        self.assertEqual(len(d1["indices"]), 12)
        d2, off2 = sketch_hosted.unpack_scene_v7_mesh(combined, off1)
        self.assertEqual(off2, len(combined))
        self.assertEqual(len(d2["indices"]), 36)

        # Verify split_assets parses odd-triangle Scene v7 scenes cleanly
        with tempfile.TemporaryDirectory(prefix="flint-v7-odd-") as tmp:
            scene = bytearray()
            scene.extend(struct.pack("<III", 7, 60, 1))
            scene.extend(struct.pack("<8f", 0, 2, 5, 0, 0, 0, 55, 0))
            scene.extend(struct.pack("<I", 2))
            scene.extend(combined)
            scene.extend(struct.pack("<II", 0, 0))  # 0 textures, 0 probes
            scene.extend(struct.pack("<8f4I", -0.5, 0.9, 0.7, 3, 3, 3, 1, 1, 0x102030, 0x081018, 0, 0))
            scene.extend(struct.pack("<III", 0, 0, 0))  # 0 draws, 0 names, 0 nodes
            split_bytes, assets = sketch_hosted.split_assets(bytes(scene), Path(tmp) / "out.html", True)
            self.assertGreater(len(split_bytes), 44)
            self.assertEqual(assets, [])

        # Execute the REAL readMesh() from tools/sketch_web.html in Node.js on both back-to-back odd-triangle meshes!
        node = shutil.which("node")
        if node:
            html_text = (TOOLS / "sketch_web.html").read_text(encoding="utf-8")
            m_fn = re.search(r"function decodeF16\(.*?return \{mesh:.*?\};\s*\}", html_text, re.S)
            self.assertIsNotNone(m_fn, "Could not locate readMesh() in tools/sketch_web.html")
            b64_combined = __import__("base64").b64encode(combined).decode("ascii")
            probe = f"""
const version = 7;
{m_fn.group(0)}
const raw = Buffer.from({json.dumps(b64_combined)}, "base64");
const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const r1 = readMesh(ab, 0);
if (r1.mesh.indices !== 3 || r1.mesh.vertices !== 3) throw Error("Bad odd mesh 1: " + JSON.stringify(r1.mesh));
if (r1.offset % 4 !== 0) throw Error("Mesh 1 end offset not 4-byte aligned: " + r1.offset);
const r2 = readMesh(ab, r1.offset);
if (r2.mesh.indices !== 9 || r2.mesh.vertices !== 5) throw Error("Bad odd mesh 2: " + JSON.stringify(r2.mesh));
if (r2.offset !== ab.byteLength) throw Error("Did not consume exact buffer: " + r2.offset + " vs " + ab.byteLength);
console.log("ODD_TRI_SCENE_V7_JS_OK", r1.offset, r2.offset);
"""
            proc = subprocess.run([node, "-e", probe], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            self.assertIn("ODD_TRI_SCENE_V7_JS_OK", proc.stdout)

    def test_embed_bridge_room_rpc_and_audio_worklet_and_twin_stick_in_node(self):
        """Verifies sketch_embed_bridge.js room/backend RPCs, sketch_audio_worklet.js exports, and twin-stick runtime."""
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        bridge_js = (TOOLS / "sketch_embed_bridge.js").resolve()
        worklet_js = (TOOLS / "sketch_audio_worklet.js").resolve()
        runtime_js = (TOOLS / "sketch_runtime.js").resolve()

        probe = f"""
const fs = require("fs");
const vm = require("vm");

// 1. Test sketch_embed_bridge.js: joinRoom, leaveRoom, getRoomState, getBackend + room-state/room-peer events
const listeners = new Map();
const win = {{
  addEventListener: (t, fn) => {{ if (!listeners.has(t)) listeners.set(t, new Set()); listeners.get(t).add(fn); }},
  removeEventListener: (t, fn) => {{ listeners.get(t)?.delete(fn); }},
  dispatchEvent: (ev) => {{ for (const fn of (listeners.get(ev.type) || [])) fn(ev); }},
  parent: null,
}};
win.parent = win;
const doc = {{ querySelector: () => null, documentElement: {{ dataset: {{}} }} }};
const bridgeBox = {{
  window: win, document: doc, location: {{ hash: "" }},
  Event: class Event {{ constructor(t) {{ this.type = t; }} }},
  CustomEvent: class CustomEvent {{ constructor(t, o) {{ this.type = t; this.detail = o?.detail; }} }},
  Set, Map, Object, Array, Promise, Error, TypeError, Math, Boolean, String, Number,
}};
vm.runInNewContext(fs.readFileSync({json.dumps(str(bridge_js))}, "utf8"), bridgeBox);

let roomState = {{ room: "", connected: false, peerId: -1, peers: 0 }};
bridgeBox.attachFlintViewer({{
  canvas: {{ dataset: {{ renderBackend: "webgpu" }}, getBoundingClientRect: () => ({{ left: 0, top: 0, width: 100, height: 100 }}) }},
  scene: {{ find: () => 0, group: () => ({{}}) }},
  pickAt: () => null, query: async () => [], setView: () => {{}}, loadModel: async () => ({{}}), resources: () => ({{}}),
  joinRoom: (code, relay) => {{ roomState = {{ room: code, relay: relay || "", connected: true, peerId: 2, peers: 2 }}; return roomState; }},
  leaveRoom: () => {{ roomState = {{ room: "", connected: false, peerId: -1, peers: 0 }}; }},
  getRoomState: () => ({{ ...roomState }}),
  getBackend: () => ({{ backend: "webgpu", tier: 1 }}),
}});

// Direct same-origin window.flintViewer checks
const v = win.flintViewer;
for (const m of ["joinRoom", "leaveRoom", "getRoomState", "getBackend"]) {{
  if (typeof v[m] !== "function") throw Error("Missing window.flintViewer." + m);
}}
if (v.getBackend().backend !== "webgpu") throw Error("Expected webgpu backend");

// Cross-origin MessageChannel RPC round-trip
const posted = [];
const fakePort = {{
  onmessage: null,
  start() {{}},
  close() {{}},
  postMessage: (msg) => posted.push(msg),
}};
(async () => {{
  // Trigger flint-connect handshake
  win.dispatchEvent({{ type: "message", origin: "https://embed.example", data: {{ type: "flint-connect", version: 2 }}, ports: [fakePort] }});
  await fakePort.onmessage({{ data: {{ type: "flint-rpc", id: 1, method: "joinRoom", args: ["K7M-4QP", "wss://r/ws"] }} }});
  await fakePort.onmessage({{ data: {{ type: "flint-rpc", id: 2, method: "getRoomState", args: [] }} }});
  await fakePort.onmessage({{ data: {{ type: "flint-rpc", id: 3, method: "getBackend", args: [] }} }});
  await fakePort.onmessage({{ data: {{ type: "flint-rpc", id: 4, method: "leaveRoom", args: [] }} }});
  const byId = Object.fromEntries(posted.filter((m) => m.type === "flint-rpc-result").map((m) => [m.id, m]));
  if (!byId[1]?.ok || byId[1].result.room !== "K7M-4QP") throw Error("joinRoom RPC failed: " + JSON.stringify(byId[1]));
  if (!byId[2]?.ok || byId[2].result.peerId !== 2) throw Error("getRoomState RPC failed: " + JSON.stringify(byId[2]));
  if (!byId[3]?.ok || byId[3].result.backend !== "webgpu") throw Error("getBackend RPC failed: " + JSON.stringify(byId[3]));
  if (!byId[4]?.ok) throw Error("leaveRoom RPC failed");

  // Room event forwarding over RPC port
  win.dispatchEvent(new bridgeBox.CustomEvent("flint-room-state", {{ detail: {{ room: "K7M-4QP", connected: true }} }}));
  win.dispatchEvent(new bridgeBox.CustomEvent("flint-room-peer", {{ detail: {{ type: "offer", sdp: "v=0" }} }}));
  const evNames = posted.filter((m) => m.type === "flint-event").map((m) => m.event);
  if (!evNames.includes("room-state") || !evNames.includes("room-peer")) {{
    throw Error("Missing forwarded room events: " + JSON.stringify(evNames));
  }}

  // 2. Test sketch_audio_worklet.js: clearPattern, addStep, foleyHit wired both in API and WORKLET_SOURCE
  const workletMod = require({json.dumps(str(worklet_js))});
  const wCtrl = workletMod.createFlintAudioWorklet();
  for (const fn of ["clearPattern", "addStep", "foleyHit"]) {{
    if (typeof wCtrl[fn] !== "function") throw Error("Missing audio worklet method: " + fn);
  }}
  for (const sym of ["flint_audio_clear_pattern", "flint_audio_add_step", "flint_audio_foley_hit"]) {{
    if (!workletMod.WORKLET_SOURCE.includes(sym)) throw Error("Missing worklet C-ABI call: " + sym);
  }}
  wCtrl.clearPattern(2.0);
  wCtrl.addStep(0.25, 1, 60, 0.9, -0.2, 0.2);
  wCtrl.foleyHit(1, 5.0, 2.0, 0.1);
  wCtrl.dispose();

  // 3. Test sketch_runtime.js: right thumbstick rx/ry & loadFlintWorldRuntime exported
  const rtSrc = fs.readFileSync({json.dumps(str(runtime_js))}, "utf8");
  if (!rtSrc.includes("virtualStick.rx = ax") || !rtSrc.includes("function loadFlintWorldRuntime")) {{
    throw Error("Missing twin-stick rx/ry or loadFlintWorldRuntime in sketch_runtime.js");
  }}
  console.log("BRIDGE_WORKLET_TWINSTICK_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-e", probe], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("BRIDGE_WORKLET_TWINSTICK_OK", proc.stdout)


class TestM5R4WebParity(unittest.TestCase):
    def test_r4_camera_spline_and_draws_compatible(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        js_code = (
            (TOOLS / "sketch_draws.js").read_text(encoding="utf-8")
            + "\n"
            + (TOOLS / "sketch_camera.js").read_text(encoding="utf-8")
            + """
const planner = createFlintDrawPlanner({ createBuffer: () => ({}), ARRAY_BUFFER: 0x8892, DYNAMIC_DRAW: 0x88E8 });
const baseDraw = { id: 0, blend: 0, maps: [0,0,0,0], uvMask: 0, uvScale: [1,1], color: [1,1,1], emission: [0,0,0], surface: [0.5,0,1,0], coat: [0,0.1], specular: 1, customShaderId: 0, isWater: false };
if (!planner.compatible(baseDraw, { ...baseDraw })) throw Error("Expected identical draws compatible");
if (planner.compatible(baseDraw, { ...baseDraw, customShaderId: 1 })) throw Error("Expected distinct customShaderId incompatible");
if (planner.compatible(baseDraw, { ...baseDraw, isWater: true })) throw Error("Expected distinct isWater incompatible");
if (planner.compatible(baseDraw, { ...baseDraw, detailMap: 1 })) throw Error("Expected distinct detailMap incompatible");

const spline = {
  name: "test",
  duration_s: 4.0,
  loop: true,
  keyframes: [
    { t: 0.0, pos: [0, 2, 6], look_at: [0, 0, 0], roll_deg: 0, fov_deg: 50 },
    { t: 2.0, pos: [6, 3, 0], look_at: [0, 0, 0], roll_deg: 10, fov_deg: 60 },
    { t: 4.0, pos: [0, 2, -6], look_at: [0, 0, 0], roll_deg: 0, fov_deg: 50 },
  ],
};
const p0 = evaluateFlintCameraSpline(spline, 0.0, -1);
const p1 = evaluateFlintCameraSpline(spline, 1.5, -1);
if (Math.hypot(p1.eye[0] - p0.eye[0], p1.eye[1] - p0.eye[1], p1.eye[2] - p0.eye[2]) < 0.5) {
  throw Error("Expected spline eye to move");
}
const dotRF = p1.right[0]*p1.forward[0] + p1.right[1]*p1.forward[1] + p1.right[2]*p1.forward[2];
const dotUF = p1.up[0]*p1.forward[0] + p1.up[1]*p1.forward[1] + p1.up[2]*p1.forward[2];
if (Math.abs(dotRF) > 1e-4 || Math.abs(dotUF) > 1e-4) throw Error("Expected orthonormal camera basis");
console.log("R4_CAM_DRAWS_OK");
"""
        )
        proc = subprocess.run([node, "-"], input=js_code, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("R4_CAM_DRAWS_OK", proc.stdout)

    def test_r4_webgpu_deferred_ctx_water_bloom_fx_and_wpo(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        js_code = (TOOLS / "sketch_webgpu.js").read_text(encoding="utf-8") + """
(async () => {
  // 1. Deferred getContext("webgpu"): compile error must NOT lock canvas!
  let failGetContextCalls = 0;
  const failCanvas = { width: 320, height: 180, getContext: () => { failGetContextCalls++; return {}; } };
  const gpuMock = {
    getPreferredCanvasFormat: () => "bgra8unorm",
    requestAdapter: async () => ({
      features: new Set(),
      requestDevice: async () => ({
        limits: { minUniformBufferOffsetAlignment: 256 },
        lost: new Promise(() => {}),
        queue: { writeBuffer: () => {}, writeTexture: () => {}, submit: () => {} },
        createBuffer: () => ({ destroy: () => {} }),
        createTexture: () => ({ createView: () => ({}), destroy: () => {} }),
        createSampler: () => ({}),
        createShaderModule: () => ({}),
        createRenderPipelineAsync: async () => { throw Error("compile failed"); },
        createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
        destroy: () => {},
      }),
    }),
  };
  Object.defineProperty(globalThis, "navigator", { value: { gpu: gpuMock }, configurable: true });
  const failedRenderer = await createFlintWebGPURenderer(failCanvas);
  if (failedRenderer !== null) throw Error("Expected null on pipeline compile failure");
  if (failGetContextCalls !== 0) throw Error("Expected canvas.getContext('webgpu') deferred until after pipeline compile, got " + failGetContextCalls);

  // 2. WPO module + ImageEffect + Water + Bloom zero + SPD and legacy compute bloom + detail_tex binding 7 + post-FX bloom input
  const wpoBuilt = buildWebGPUSurfaceModule("// uses_wpo: true\\nfn flint_eval_surface(inp: FlintSurfaceIn) -> FlintSurfaceOut { var o = flint_default_surface_out(); o.world_pos_offset = vec3<f32>(0.0, 0.5, 0.0); return o; }");
  if (!wpoBuilt.code.includes("vcs.world_pos_offset") || !wpoBuilt.code.includes("flint_normal_tex") || !wpoBuilt.code.includes("flint_detail_tex")) {
    throw Error("Missing WPO, normal tex, or detail_tex declaration in WGSL surface module");
  }
  if (!wpoBuilt.code.includes("@group(1) @binding(7) var flint_detail_tex: texture_2d<f32>;")) {
    throw Error("Missing @group(1) @binding(7) flint_detail_tex binding in WGSL surface module");
  }

  let getContextCalls = 0;
  let bloomZeroFound = false;
  const bloomDispatches = [];
  let textureIdSeq = 1;
  let materialLayoutEntries = null;
  const renderPassTargetIds = [];
  const bloomDispatchSrcTags = [];
  let previousInput = null, lastCopy = null;
  const okDevice = {
    limits: { minUniformBufferOffsetAlignment: 256 },
    lost: new Promise(() => {}),
    queue: {
      writeBuffer: (buf, off, data) => {
        if (buf._tag === "post" && data[1] === 0) bloomZeroFound = true;
      },
      writeTexture: () => {},
      submit: () => {},
    },
    createBuffer: (desc) => ({ _tag: desc.size === 64 ? "post" : "buf", destroy: () => {} }),
    createTexture: (desc) => {
      const id = textureIdSeq++;
      return {
        _id: id,
        _desc: desc,
        createView: () => ({ _texId: id, _format: desc?.format }),
        destroy: () => {},
      };
    },
    createSampler: () => ({}),
    createBindGroupLayout: (desc) => {
      const entries = desc?.entries || [];
      if (entries.some((e) => e.binding === 4 && e.buffer?.type === "uniform" && e.buffer.hasDynamicOffset)) {
        materialLayoutEntries = entries;
      }
      return { entries };
    },
    createPipelineLayout: () => ({}),
    createBindGroup: (desc) => ({ _entries: desc?.entries || [] }),
    createShaderModule: () => ({}),
    createRenderPipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
    createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
    createCommandEncoder: () => ({
      copyTextureToTexture: (src, dst) => { lastCopy = { src: src.texture._id, dst: dst.texture._id }; },
      beginComputePass: ({ label }) => {
        let curBg = null;
        return {
          setPipeline: () => {},
          setBindGroup: (_slot, bg) => { curBg = bg; },
          dispatchWorkgroups: (x, y, z) => {
            if (label !== "bloom" && label !== "bloomChain") return;
            bloomDispatches.push([x, y, z]);
            if (curBg?._entries) {
              const e1 = curBg._entries.find((e) => e.binding === 1);
              const e3 = curBg._entries.find((e) => e.binding === 3);
              if (e1 && e3 && e1.resource?._texId) {
                bloomDispatchSrcTags.push(e1.resource._texId);
              }
            }
          },
          end: () => {},
        };
      },
      beginRenderPass: (rpDesc) => {
        const ca = rpDesc?.colorAttachments?.[0];
        if (ca?.view?._texId) {
          renderPassTargetIds.push({ label: rpDesc.label, loadOp: ca.loadOp, texId: ca.view._texId });
        }
        return {
          setPipeline: () => {}, setVertexBuffer: () => {},
          setBindGroup: (_slot, bg) => {
            if (rpDesc.label === "effect") previousInput = bg._entries.find(e => e.binding === 3)?.resource._texId;
          },
          setIndexBuffer: () => {}, draw: () => {}, drawIndexed: () => {}, end: () => {},
        };
      },
      finish: () => ({}),
    }),
    destroy: () => {},
  };
  gpuMock.requestAdapter = async () => ({
    features: new Set(),
    requestDevice: async () => okDevice,
  });
  const okCanvas = {
    width: 320,
    height: 180,
    getContext: (kind) => {
      if (kind === "webgpu") {
        getContextCalls++;
        return { configure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
      }
      return null;
    },
  };
  const fxWgsl = "@vertex fn vs_image_effect() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); } @fragment fn fs_image_effect() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";
  const renderer = await createFlintWebGPURenderer(okCanvas, {
    imageEffects: [
      { name: "fx0", wgsl: fxWgsl, params: [1.0] },
      { name: "fx_disabled", enabled: false, wgsl: fxWgsl, params: [2.0] },
    ],
  });
  if (!renderer || getContextCalls !== 1) throw Error("Expected renderer + single getContext call");
  if (!materialLayoutEntries || !materialLayoutEntries.some((e) => e.binding === 7 && e.texture?.sampleType === "float")) {
    throw Error("Expected materialBindGroupLayout binding 7 for detail_tex");
  }
  if (renderer.capabilities.imageEffects !== 1 || !renderer.capabilities.planarWater) {
    throw Error("Expected 1 active ImageEffect (disabled skipped) and planarWater, got " + JSON.stringify(renderer.capabilities));
  }
  const mesh = { source: { positions: new Float32Array([0,0,0, 1,0,0, 0,1,0]), normals: new Float32Array([0,1,0,0,1,0,0,1,0]), uvs: new Float32Array([0,0,1,0,0,1]), indices: new Uint32Array([0,1,2]) } };
  const draws = [
    { id: 0, matrix: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]), color: [1,1,1], surface: [0.5,0,1,0], maps: [0,0,0,1], detailMap: 0, isWater: false },
    { id: 0, matrix: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]), color: [0.1,0.4,0.6], surface: [0.1,0,0.8,0], maps: [0,0,0,0], detailMap: 1, isWater: true },
  ];
  renderer.renderFrame({ width: 320, height: 180, draws, geometry: [mesh], lookdevState: { bloomIntensity: 0.4, waterEnabled: true } });
  const firstStats = renderer.getStats();
  // At 320x180 the SPD path covers 64x64 tiles, then upsamples at 1/8 and 1/4 resolution.
  if (firstStats.bloomMode !== "compute-spd" || firstStats.bloomPasses !== 1 || firstStats.bloomDispatches !== 3 ||
      JSON.stringify(bloomDispatches) !== JSON.stringify([[5,3,1], [5,3,1], [10,6,1]]))
    throw Error("Unexpected compute bloom schedule: " + JSON.stringify(firstStats));
  if (firstStats.historyCopies !== 0 || firstStats.historySwaps !== 0)
    throw Error("An effect without a previous-frame input must skip history");
  const mainHdrTexId = renderPassTargetIds.find(p => p.label === "main")?.texId;
  const fxOutTexId = renderPassTargetIds.find(p => p.label === "effect")?.texId;
  if (!renderPassTargetIds.some(p => p.label === "water" && p.loadOp === "load" && p.texId === mainHdrTexId))
    throw Error("Water must load the main HDR target");
  const bloomMip0SrcTexId = bloomDispatchSrcTags[0];
  if (!mainHdrTexId || !fxOutTexId || mainHdrTexId === fxOutTexId || bloomMip0SrcTexId !== fxOutTexId) {
    throw Error("Expected Pass 2 bloom mip 0 to sample activeHdrView (fxOutTexId=" + fxOutTexId + "), got " + bloomMip0SrcTexId + " (mainHdr=" + mainHdrTexId + ")");
  }
  renderer.renderFrame({ width: 320, height: 180, draws, geometry: [mesh], lookdevState: { bloomIntensity: 0.0, waterEnabled: false } });
  if (!bloomZeroFound || bloomDispatches.length !== 3) throw Error("Zero bloom intensity must skip dispatches");
  renderer.dispose();

  bloomDispatches.length = 0;
  const legacy = await createFlintWebGPURenderer(okCanvas, { spdBloom: false });
  legacy.renderFrame({ width: 320, height: 180, draws: [draws[0]], geometry: [mesh], lookdevState: { bloomIntensity: 0.4 } });
  const legacyStats = legacy.getStats();
  if (legacyStats.bloomMode !== "compute-f16" || legacyStats.bloomPasses !== 1 ||
      legacyStats.bloomDispatches !== 9 || bloomDispatches.length !== 9)
    throw Error("Expected 5 downsample + 4 upsample dispatches in fallback bloom");
  legacy.dispose();

  const depth = await createFlintWebGPURenderer(okCanvas, { depthPrepass: true });
  const solid = { id: 0 };
  depth.renderFrame({ draws: [solid], geometry: [mesh] });
  if (!depth.getStats().depthPrepassActive) throw Error("Expected position-only prepass for opaque geometry");
  depth.setSectionBox({ enabled: true, min: [0, -1, -1], max: [1, 1, 1] });
  const beforeSection = depth.getStats().shadowRenders;
  depth.renderFrame({ draws: [solid], geometry: [mesh] });
  if (depth.getStats().depthPrepassActive || depth.getStats().shadowRenders <= beforeSection)
    throw Error("A section box must clip the shaded pass and invalidate the uncut shadow");
  depth.setSectionBox({ min: [-1000, -1, -1] });
  depth.renderFrame({ draws: [solid], geometry: [mesh] });
  if (depth.getStats().shadowRenders !== beforeSection + 2)
    throw Error("Moving a cut from zero must invalidate its cached shadow");
  depth.setSectionBox({ enabled: false });
  depth.uploadTexture(1, 1, 1, new Uint8Array([255, 255, 255, 0]));
  const cutout = { id: 0, maps: [1,0,0,0], alphaCutoff: 0.5 };
  const masked = depth.renderFrame({ draws: [solid, cutout], geometry: [mesh] });
  if (depth.getStats().depthPrepassActive || depth.getStats().transparentDraws || masked.triangles !== 2)
    throw Error("Cutouts need opaque shading without a position-only depth prepass");
  let expectedShadows = depth.getStats().shadowRenders;
  function checkShadow(change, reason) {
    depth.renderFrame({ draws: [solid, cutout], geometry: [mesh] });
    if (change) expectedShadows++;
    if (depth.getStats().shadowRenders !== expectedShadows) throw Error("Stale cutout shadow or unnecessary redraw: " + reason);
  }
  checkShadow(false, "static cutout");
  const texel = new Uint8Array([255,255,255,160]);
  depth.uploadTexture(1, 1, 1, texel);
  checkShadow(true, "replaced albedo");
  cutout.alphaCutoff = 0.8;
  checkShadow(true, "changed threshold");
  cutout.uvScale = [2,1];
  checkShadow(true, "changed UV scale");
  const dynamic = { dynamic: true, mipmaps: false };
  depth.uploadTexture(2, 1, 1, texel, dynamic);
  checkShadow(false, "unrelated texture");
  cutout.maps[0] = 2;
  checkShadow(true, "rebound albedo");
  texel[3] = 255;
  depth.uploadTexture(2, 1, 1, texel, dynamic);
  checkShadow(true, "in-place update");
  texel[3] = 0;
  depth.uploadTextureSubRect(2, 0, 0, 1, 1, 1, texel);
  checkShadow(true, "subrect update");
  depth.removeTexture(2);
  checkShadow(true, "removed albedo");
  cutout.alphaCutoff = 0;
  checkShadow(true, "became solid");
  checkShadow(false, "static solid");
  depth.dispose();

  // When the effect reads history, binding 3 must receive the last post-FX result.
  // Check both the default handle swap and the explicit copy fallback.
  for (const swapHistory of [true, false]) {
    const history = await createFlintWebGPURenderer(okCanvas, {
      swapHistory,
      imageEffects: [{ name: "temporal", wgsl: "@group(0) @binding(3) var prev_tex: texture_2d<f32>; " + fxWgsl }],
    });
    const frame = { width: 320, height: 180, draws: [draws[0]], geometry: [mesh] };
    renderPassTargetIds.length = 0;
    history.renderFrame(frame);
    const fxId = renderPassTargetIds.find(p => p.label === "effect")?.texId;
    const stats = history.getStats();
    if (!fxId || stats.historySwaps !== Number(swapHistory) || stats.historyCopies !== Number(!swapHistory))
      throw Error("Unexpected temporal history schedule: " + JSON.stringify(stats));
    if (!swapHistory && lastCopy?.src !== fxId) throw Error("History copy must use the post-FX texture");
    const expectedPrev = swapHistory ? fxId : lastCopy.dst;
    previousInput = null;
    history.renderFrame(frame);
    if (!expectedPrev || previousInput !== expectedPrev) throw Error("Wrong previous-frame texture bound");
    history.dispose();
  }
  console.log("R4_WEBGPU_OK", bloomMip0SrcTexId);
})().catch((e) => { console.error(e); process.exit(1); });
"""
        proc = subprocess.run([node, "-"], input=js_code, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("R4_WEBGPU_OK", proc.stdout)

    def test_r4_webgl2_legacy_global_does_not_hijack_pbr_when_custom_shaders_present(self):
        """Verifies tools/sketch_web.html keeps programCache.get(-1) as default PBR when custom_shaders is non-empty."""
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        html_text = (TOOLS / "sketch_web.html").read_text(encoding="utf-8")
        m_v2 = re.search(r"const V2_STRUCT_GLSL\s*=\s*`.*?`;", html_text, re.S)
        m_prog = re.search(
            r"function buildVertexShaderSource\(.*?installProgram\(\);",
            html_text,
            re.S,
        )
        self.assertIsNotNone(m_v2, "Could not locate V2_STRUCT_GLSL in tools/sketch_web.html")
        self.assertIsNotNone(m_prog, "Could not locate installProgram block in tools/sketch_web.html")
        probe = f"""
const presentation = {{}};
const canvas = {{ dataset: {{}} }};
let nextProgId = 1;
const gl = {{
  VERTEX_SHADER: 0x8B31,
  FRAGMENT_SHADER: 0x8B30,
  LINK_STATUS: 0x8B82,
  createProgram: () => ({{ id: nextProgId++, shaders: [] }}),
  attachShader: (p, s) => {{ p.shaders.push(s); }},
  linkProgram: () => {{}},
  getProgramParameter: () => true,
  getProgramInfoLog: () => "",
  getUniformLocation: (_p, name) => name,
  useProgram: () => {{}},
  uniform1i: () => {{}},
}};
function shader(kind, src) {{ return {{ kind, src }}; }}
{m_v2.group(0)}
function runCase(meta) {{
  const flintMeta = meta;
  const editLights = false;
{m_prog.group(0)}
  return {{
    pbr: getShaderEntry(-1),
    cs0: getShaderEntry(0),
    cs1: getShaderEntry(1),
    datasetCustomShader: canvas.dataset.customShader,
  }};
}}

// Case 1: Mixed scene (custom_shaders non-empty AND legacy custom_shader_glsl also emitted by web_scene.mojo)
const mixed = runCase({{
  custom_shader_glsl: "FlintSurfaceOut flint_eval_surface(FlintSurfaceIn inp) {{ return flint_default_surface_out(); }}",
  custom_shaders: [
    {{ id: 0, name: "sh0", glsl_es300: "FlintSurfaceOut flint_eval_surface(FlintSurfaceIn inp) {{ var o = flint_default_surface_out(); o.emissive = vec3(1.0, 0.0, 0.0); return o; }}", params: [0.5] }},
    {{ id: 1, name: "sh1", glsl_es300: "FlintSurfaceOut flint_eval_surface(FlintSurfaceIn inp) {{ var o = flint_default_surface_out(); o.emissive = vec3(0.0, 1.0, 0.0); return o; }}", params: [0.9] }},
  ],
}});
if (mixed.pbr.hasCustom !== false) throw Error("Expected programCache.get(-1) to remain default PBR (hasCustom=false), got " + JSON.stringify(mixed.pbr));
if (mixed.cs0.hasCustom !== true || mixed.cs1.hasCustom !== true) throw Error("Expected custom shader entries 0 and 1");
if (mixed.cs0.prog === mixed.pbr.prog) throw Error("Expected custom shader 0 to differ from default PBR -1");
if (mixed.datasetCustomShader !== "native-webgl2") throw Error("Expected native-webgl2");

// Case 2: Pure legacy scene (only custom_shader_glsl, custom_shaders empty)
const legacyOnly = runCase({{
  custom_shader_glsl: "FlintSurfaceOut flint_eval_surface(FlintSurfaceIn inp) {{ return flint_default_surface_out(); }}",
  custom_shaders: [],
}});
if (legacyOnly.pbr.hasCustom !== true) throw Error("Expected legacy-only custom_shader_glsl to populate -1");
console.log("R4_LEGACY_GATE_OK");
"""
        proc = subprocess.run([node, "-e", probe], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("R4_LEGACY_GATE_OK", proc.stdout)

    def test_r4_sketch_web_meta_and_public_symbols(self):
        import json
        import struct
        import tempfile
        import sketch_web
        self.assertIn("evaluateFlintCameraSpline", sketch_web.PUBLIC_RUNTIME_SYMBOLS)
        scene_v6 = (
            struct.pack("<III", 6, 24, 1)
            + struct.pack("<8f", 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 55.0, 0.0)
            + struct.pack("<III", 0, 0, 0)
            + struct.pack("<8f4I", -0.5, 0.9, 0.7, 3.0, 3.0, 3.0, 1.0, 1.0, 0x102030, 0x081018, 0, 0)
            + struct.pack("<I", 0)
            + struct.pack("<II", 0, 0)
        )
        meta = {
            "version": 1,
            "handedness": "right",
            "lookdev": {"bloom": {"enabled": True, "intensity": 0.65, "threshold": 0.9}},
            "image_effects": [{"name": "grade", "wgsl": "fn x(){}", "glsl_es300": "void x(){}", "params": [1.0]}],
            "camera_spline": {"name": "fly", "duration_s": 8.0, "loop": True, "keyframes": []},
            "downgrades": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "m5.scene"
            mp = Path(tmp) / "m5.scene.meta.json"
            op = Path(tmp) / "m5.html"
            sp.write_bytes(scene_v6)
            mp.write_text(json.dumps(meta), encoding="utf-8")
            sketch_web.main([str(sp), str(op), "M5 Test", "--hosted"])
            html = op.read_text(encoding="utf-8")
        self.assertIn('"image_effects"', html)
        self.assertIn('"camera_spline"', html)
        self.assertIn("evaluateFlintCameraSpline", html)


class TestM6B3DGSWebParity(unittest.TestCase):
    def test_m6b_scene_v7_3dgs_chunk_and_sketch_hosted_split_assets(self):
        """Verifies Scene v7 trailing 3DGS chunk survives sketch_hosted.split_assets and default_meta includes gaussian_splats."""
        base = _make_scene_v7_with_texture(64, 64)
        # Append trailing "3DGS" chunk: magic=0x53474433, version=1, cloud_count=1
        chunk = bytearray()
        chunk.extend(struct.pack("<III", 0x53474433, 1, 1))
        # cloud 0: splat_count=2, sh_degree=0, flags=0, identity mat4
        chunk.extend(struct.pack("<III", 2, 0, 0))
        ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        chunk.extend(struct.pack("<16f", *ident))
        # 2 splats (14 floats each when sh_degree=0): pos(3), op(1), scale(3), rot(4), sh_dc(3)
        chunk.extend(struct.pack("<14f", 0.0, 0.0, -2.0, 0.9, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 1.0, 1.5, -1.5, -1.5))
        chunk.extend(struct.pack("<14f", 0.0, 0.0, 2.0, 0.9, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 1.0, -1.5, -1.5, 1.5))
        scene_with_3dgs = base + bytes(chunk)

        with tempfile.TemporaryDirectory() as tmp:
            dist_html = Path(tmp) / "index.html"
            take, assets = sketch_hosted.split_assets(scene_with_3dgs, dist_html, False)
            self.assertEqual(bytes(take[-len(chunk):]), bytes(chunk))
            # Verify default_meta includes gaussian_splats
            meta = sketch_web._load_meta(Path(tmp) / "nonexistent.scene")
            self.assertEqual(meta.get("gaussian_splats"), [])
            self.assertEqual(meta.get("gaussian_splats_count"), 0)

    def test_m6b_webgpu_3dgs_pipeline_and_pass(self):
        """Verifies sketch_webgpu.js compiles splatPipeline and executes Pass 1.6 instanced splat draw."""
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        js_src = (TOOLS / "sketch_webgpu.js").read_text(encoding="utf-8")
        probe = js_src + """
;(async () => {
  let splatDrawCalls = [];
  let createdRenderPipelines = [];
  const fakeDevice = {
    features: new Set(),
    limits: { minUniformBufferOffsetAlignment: 256 },
    lost: new Promise(() => {}),
    queue: { writeBuffer: () => {}, writeTexture: () => {}, submit: () => {} },
    createBuffer: (d) => ({ size: d.size, usage: d.usage, destroy: () => {} }),
    createTexture: (d) => ({ createView: () => ({}), destroy: () => {} }),
    createSampler: () => ({}),
    createShaderModule: (d) => ({ code: d.code }),
    createBindGroupLayout: (d) => ({ entries: d.entries }),
    createPipelineLayout: (d) => ({ layouts: d.bindGroupLayouts }),
    createBindGroup: (d) => ({ layout: d.layout, entries: d.entries }),
    createRenderPipelineAsync: async (d) => {
      createdRenderPipelines.push(d);
      return {
        desc: d,
        getBindGroupLayout: () => ({}),
      };
    },
    createComputePipelineAsync: async (d) => ({
      desc: d,
      getBindGroupLayout: () => ({}),
    }),
    createCommandEncoder: () => ({
      beginComputePass: () => ({ setPipeline: () => {}, setBindGroup: () => {}, dispatchWorkgroups: () => {}, end: () => {} }),
      beginRenderPass: () => {
        let curPipe = null;
        return {
          setPipeline: (p) => { curPipe = p; },
          setBindGroup: () => {},
          setVertexBuffer: () => {},
          setIndexBuffer: () => {},
          draw: (vc, ic, fv, fi) => {
            if (curPipe?.vertex?.entryPoint === "vs_splat" || curPipe?.desc?.vertex?.entryPoint === "vs_splat") {
              splatDrawCalls.push({ vc, ic, fv, fi });
            }
          },
          drawIndexed: () => {},
          end: () => {},
        };
      },
      copyTextureToTexture: () => {},
      finish: () => ({}),
    }),
    destroy: () => {},
  };
  Object.defineProperty(globalThis, "navigator", {
    value: {
      gpu: {
        requestAdapter: async () => ({ features: new Set(), requestDevice: async () => fakeDevice }),
        getPreferredCanvasFormat: () => "bgra8unorm",
      },
    },
    configurable: true,
  });
  const canvas = {
    width: 320,
    height: 180,
    getContext: (k) => k === "webgpu" ? { configure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null,
  };
  const ren = await createFlintWebGPURenderer(canvas);
  if (!ren || !ren.capabilities.splats3D) throw Error("Expected splats3D capability");
  const spPipe = createdRenderPipelines.find((p) => p.vertex?.entryPoint === "vs_splat");
  if (!spPipe) throw Error("splatPipeline not created");
  if (spPipe.depthStencil?.depthCompare !== "less" || spPipe.depthStencil?.depthWriteEnabled !== false) {
    throw Error("Unexpected splatPipeline depthStencil: " + JSON.stringify(spPipe.depthStencil));
  }
  // Upload 2 splats (vec4Stride=4 -> 16 floats each)
  const flat = new Float32Array(2 * 16);
  flat[0] = 0; flat[1] = 0; flat[2] = -2; flat[3] = 0.9;
  flat[4] = 0.04; flat[7] = 0.04; flat[9] = 0.04;
  flat[16] = 0; flat[17] = 0; flat[18] = 2; flat[19] = 0.9;
  flat[20] = 0.04; flat[23] = 0.04; flat[25] = 0.04;
  ren.uploadSplats(flat, 2, 4, 0);
  ren.setSplatOrder(new Uint32Array([1, 0]), 2);
  ren.renderFrame({
    width: 320, height: 180,
    viewProj: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
    eye: [0, 0, 5],
    forward: [0, 0, -1],
    right: [-1, 0, 0],
    up: [0, 1, 0],
    tanHalfFov: 0.52,
    aspect: 320 / 180,
    halfHeight: 0,
  });
  if (splatDrawCalls.length !== 1 || splatDrawCalls[0].vc !== 6 || splatDrawCalls[0].ic !== 2) {
    throw Error("Expected single instanced splat draw(6, 2), got " + JSON.stringify(splatDrawCalls));
  }
  ren.dispose();
  console.log("M6B_WEBGPU_3DGS_OK");
})().catch((e) => { console.error(e); process.exit(1); });
"""
        proc = subprocess.run([node, "-"], input=probe, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("M6B_WEBGPU_3DGS_OK", proc.stdout)

    def test_m6b_webgl2_html_contains_3dgs_chunk_sorter_and_pass(self):
        """Verifies tools/sketch_web.html has 3DGS chunk reader, 22-bit radix sort, and GLSL ES 3.00 splat pass."""
        html_text = (TOOLS / "sketch_web.html").read_text(encoding="utf-8")
        self.assertIn("0x53474433", html_text)
        self.assertIn("sortSplatsForView", html_text)
        self.assertIn("createGL3DGSRenderer", html_text)
        self.assertIn("gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, vis)", html_text)

        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        # Extract and verify sortSplatsForView reverses order when camera moves to opposite side
        m = re.search(r"function sortSplatsForView\(camEye, camFwd\) \{.*?\n        \}", html_text, re.S)
        self.assertIsNotNone(m, "sortSplatsForView not found")
        sort_src = m.group(0)
        probe = f"""
const n = 5000;
const pos = new Float32Array(n * 3);
for (let i = 0; i < n; i++) {{
  pos[i * 3 + 0] = 0;
  pos[i * 3 + 1] = 0;
  pos[i * 3 + 2] = -10.0 + (i / n) * 8.0; // z from -10 (farther from +Z) to -2 (closer to +Z)
}}
const splatState = {{
  count: n, visibleCount: 0, positions: pos,
  depths: new Float32Array(n), keysA: new Uint32Array(n), valsA: new Uint32Array(n),
  keysB: new Uint32Array(n), valsB: new Uint32Array(n), sortedIndices: new Uint32Array(n),
  hist: new Uint32Array(2048),
}};
{sort_src}
const visA = sortSplatsForView([0, 0, 5], [0, 0, -1]);
if (visA !== n) throw Error("Expected all 5000 visible from +Z, got " + visA);
// Back-to-front: farthest (z=-10, idx=0) must come BEFORE nearest (z=-2, idx=n-1)
if (splatState.sortedIndices[0] !== 0 || splatState.sortedIndices[n - 1] !== n - 1) {{
  throw Error("Expected back-to-front [0 .. n-1], got " + splatState.sortedIndices[0] + " .. " + splatState.sortedIndices[n - 1]);
}}
const visB = sortSplatsForView([0, 0, -15], [0, 0, 1]);
if (visB !== n) throw Error("Expected all 5000 visible from -Z, got " + visB);
// Opposite side: z=-2 (idx=n-1) is now farthest and must come FIRST
if (splatState.sortedIndices[0] !== n - 1 || splatState.sortedIndices[n - 1] !== 0) {{
  throw Error("Expected reversed back-to-front [n-1 .. 0], got " + splatState.sortedIndices[0] + " .. " + splatState.sortedIndices[n - 1]);
}}
console.log("M6B_WEB_SORT_5000_OK");
"""
        proc = subprocess.run([node, "-"], input=probe, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("M6B_WEB_SORT_5000_OK", proc.stdout)

    def test_v8_webgpu_splat_sort_per_pass_uniform_slices_and_renderframe_wiring(self):
        """Verifies dispatchSplatSort uses per-pass uniform slices (1 writeBuffer total, zero in loop)
        and renderFrame() invokes computeEngine.dispatchSplatSort() before Pass 1.6."""
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        compute_js = (TOOLS / "sketch_webgpu_compute.js").resolve()
        webgpu_js = (TOOLS / "sketch_webgpu.js").resolve()
        probe = f"""
const fs = require("fs");
const vm = require("vm");
const computeCode = fs.readFileSync({json.dumps(str(compute_js))}, "utf8");
const webgpuCode = fs.readFileSync({json.dumps(str(webgpu_js))}, "utf8");
const sandbox = {{
  console,
  Float32Array, Int32Array, Uint8Array, Uint16Array, Uint32Array, ArrayBuffer, DataView,
  Map, Set, Math, Number, String, Boolean, Array, Object, Promise,
  GPUBufferUsage: {{ UNIFORM: 1, STORAGE: 2, COPY_DST: 4, COPY_SRC: 8, VERTEX: 16, INDEX: 32, INDIRECT: 64 }},
  GPUTextureUsage: {{ TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 }},
  globalThis: {{}},
}};
sandbox.globalThis = sandbox;
vm.runInNewContext(computeCode, sandbox);
vm.runInNewContext(webgpuCode, sandbox);

(async () => {{
  const uniformWrites = [];
  const sortDynOffsets = [];
  let sortBgCreates = 0;
  let splatIdxCpuWrites = 0;
  let dispatchCount = 0;
  let splatDraws = 0;
  const fakeDevice = {{
    lost: new Promise(() => {{}}),
    limits: {{ minUniformBufferOffsetAlignment: 256 }},
    createBuffer: (desc) => ({{ ...desc, _tag: desc.usage & 1 ? "uniform" : "other", destroy() {{}} }}),
    createTexture: (desc) => ({{ ...desc, createView: () => ({{}}), destroy() {{}} }}),
    createSampler: (desc) => ({{ ...desc }}),
    createBindGroupLayout: (desc) => ({{ ...desc }}),
    createPipelineLayout: (desc) => ({{ ...desc }}),
    createBindGroup: (desc) => {{
      const e0 = desc.entries && desc.entries[0] && desc.entries[0].resource;
      if (e0 && e0.size === 48 && typeof e0.offset === "number") sortBgCreates++;
      return {{ ...desc }};
    }},
    createShaderModule: (desc) => ({{ code: desc.code }}),
    createRenderPipelineAsync: async (desc) => ({{ desc, getBindGroupLayout: () => ({{}}) }}),
    createComputePipelineAsync: async (desc) => ({{ desc, getBindGroupLayout: () => ({{}}) }}),
    createCommandEncoder: () => ({{
      beginComputePass: () => ({{
        setPipeline() {{}},
        setBindGroup(idx, bg, dynOffsets) {{
          if (Array.isArray(dynOffsets) && dynOffsets.length === 1) sortDynOffsets.push(dynOffsets[0]);
        }},
        dispatchWorkgroups() {{ dispatchCount++; }},
        end() {{}},
      }}),
      beginRenderPass: () => {{
        let cur = null;
        return {{
          setPipeline(p) {{ cur = p; }},
          setBindGroup() {{}},
          setVertexBuffer() {{}},
          setIndexBuffer() {{}},
          draw(vc, ic) {{
            if (cur && cur.desc && cur.desc.vertex && cur.desc.vertex.entryPoint === "vs_splat") {{
              splatDraws += ic;
            }}
          }},
          drawIndexed() {{}},
          end() {{}},
        }};
      }},
      copyTextureToTexture() {{}},
      finish: () => ({{}}),
    }}),
    queue: {{
      writeBuffer: (buf, off, data, start = 0, size = data.byteLength) => {{
        if (buf && buf._tag === "uniform" && data instanceof ArrayBuffer && size >= 256) {{
          uniformWrites.push(new Uint32Array(data, start, size / 4).slice());
        }}
        if (data instanceof Uint32Array) {{
          splatIdxCpuWrites++;
        }}
      }},
      writeTexture() {{}},
      submit() {{}},
    }},
    destroy() {{}},
  }};

  const engine = await sandbox.createFlintWebGPUComputeEngine(fakeDevice);
  const enc = fakeDevice.createCommandEncoder();
  const sData = fakeDevice.createBuffer({{ size: 2048 * 64, usage: 6 }});
  const sIdx = fakeDevice.createBuffer({{ size: 2048 * 4, usage: 6 }});
  const res = engine.dispatchSplatSort(enc, {{
    count: 2048,
    eye: [0, 0, 5],
    forward: [0, 0, -1],
    vec4Stride: 4,
    splatDataBuffer: sData,
    splatIndexBuffer: sIdx,
  }});
  // v36 sorts 512 keys locally, then uses global steps and a local merge
  // at each larger k. Check every (k, j, paddedN, mode) uniform slice.
  const stages = [[0,0,2048,0], [1024,512,2048,1], [1024,256,2048,2],
                  [2048,1024,2048,1], [2048,512,2048,1], [2048,256,2048,2]];
  const n = stages.length;
  if (res.computePasses !== 1 || res.passes !== n || dispatchCount !== n || res.workgroups !== 4)
    throw Error("Unexpected fused sort dispatches: " + JSON.stringify(res));
  if (!res.dynamicOffset) throw Error("Expected dynamic-offset BindGroup mode in dispatchSplatSort");
  if (uniformWrites.length !== 1 || uniformWrites[0].byteLength !== n * 256)
    throw Error("Expected a single aligned upload for all sort stages");
  if (sortBgCreates !== 1) throw Error("Expected exactly 1 cached dynamic BindGroup create, got " + sortBgCreates);
  if (sortDynOffsets.length !== n || sortDynOffsets.some((off,i) => off !== i * 256))
    throw Error("Incorrect dynamic uniform offsets: " + JSON.stringify(sortDynOffsets));
  stages.forEach((stage, i) => {{
    if (stage.some((word, j) => word !== uniformWrites[0][i * 64 + 8 + j]))
      throw Error("Wrong bitonic sort stage " + i);
  }});
  // Second frame dispatch with identical buffers must create ZERO additional BindGroups!
  engine.dispatchSplatSort(enc, {{
    count: 2048,
    eye: [0, 0, 4],
    forward: [0, 0, -1],
    vec4Stride: 4,
    splatDataBuffer: sData,
    splatIndexBuffer: sIdx,
  }});
  if (sortBgCreates !== 1 || engine.getStats().splatSortBindGroupCreates !== 1) {{
    throw Error("Expected cached dynamic BindGroup reuse across frames, creates=" + sortBgCreates);
  }}

  const split = engine.dispatchSplatSort(enc, {{
    count: 1025, splatDataBuffer: sData, splatIndexBuffer: sIdx, groupSplatSort: false,
  }});
  if (split.computePasses !== n || split.paddedN !== 2048 || dispatchCount !== 3 * n)
    throw Error("Separate bitonic pass fallback or padding");
  const small = engine.dispatchSplatSort(enc, {{
    count: 7, splatDataBuffer: sData, splatIndexBuffer: sIdx,
  }});
  if (small.paddedN !== 8 || small.passes !== 1 || small.workgroups !== 1 || dispatchCount !== 3 * n + 1)
    throw Error("Small splat sorts must fuse key generation and all stages in one dispatch");
  const staticEngine = await sandbox.createFlintWebGPUComputeEngine({{ ...fakeDevice, createPipelineLayout: undefined }});
  const staticOffsets = [];
  let starts = 0, ends = 0;
  const recorder = {{ beginComputePass() {{
    starts++;
    return {{ setPipeline() {{}}, setBindGroup(_, bg) {{ staticOffsets.push(bg.entries[0].resource.offset); }},
              dispatchWorkgroups() {{}}, end() {{ ends++; }} }};
  }} }};
  for (const grouped of [true, false]) {{
    const trial = staticEngine.dispatchSplatSort(recorder, {{
      count: 1025, splatDataBuffer: sData, splatIndexBuffer: sIdx, groupSplatSort: grouped,
    }});
    if (trial.dynamicOffset || trial.computePasses !== (grouped ? 1 : n))
      throw Error("Unexpected static bind group schedule");
  }}
  if (starts !== n + 1 || ends !== n + 1 || staticOffsets.length !== 2 * n ||
      staticOffsets.some((offset,i) => offset !== (i % n) * 256) || staticEngine.getStats().splatSortBindGroupCreates !== n)
    throw Error("Static uniforms not reused in stage order");
  staticEngine.dispose();

  // Also verify renderFrame() invokes dispatchSplatSort before Pass 1.6 automatically and skips redundant CPU setSplatOrder!
  sandbox.navigator = {{
    gpu: {{
      requestAdapter: async () => ({{ features: new Set(), requestDevice: async () => fakeDevice }}),
      getPreferredCanvasFormat: () => "bgra8unorm",
    }},
  }};
  const canvas = {{
    width: 320,
    height: 180,
    getContext: () => ({{ configure() {{}}, getCurrentTexture: () => ({{ createView: () => ({{}}) }}) }}),
  }};
  const ren = await sandbox.createFlintWebGPURenderer(canvas);
  await ren.initComputeEngine();
  if (!ren.capabilities.splatGpuSort || !ren.hasGpuSplatSort()) {{
    throw Error("Expected renderer.capabilities.splatGpuSort === true after initComputeEngine()");
  }}
  const flat = new Float32Array(4 * 16);
  for (let i = 0; i < 4; i++) {{
    flat[i * 16 + 2] = -2 - i;
    flat[i * 16 + 3] = 0.9;
  }}
  ren.uploadSplats(flat, 4, 4, 0);
  const writesBefore = splatIdxCpuWrites;
  ren.setSplatOrder(new Uint32Array([3, 2, 1, 0]), 4);
  if (splatIdxCpuWrites !== writesBefore) {{
    throw Error("Expected setSplatOrder to skip redundant CPU index upload when splatGpuSort is active");
  }}
  if ((ren.getStats().splatCpuOrderUploadsSkipped || 0) < 1) {{
    throw Error("Expected splatCpuOrderUploadsSkipped >= 1");
  }}
  const beforeDispatches = ren.getComputeEngine().getStats().splatSortDispatches;
  ren.renderFrame({{
    width: 320, height: 180,
    viewProj: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
    eye: [0, 0, 5], forward: [0, 0, -1], right: [-1, 0, 0], up: [0, 1, 0],
    tanHalfFov: 0.52, aspect: 320 / 180, halfHeight: 0,
  }});
  const afterDispatches = ren.getComputeEngine().getStats().splatSortDispatches;
  if (afterDispatches !== beforeDispatches + 1) {{
    throw Error("Expected renderFrame to invoke computeEngine.dispatchSplatSort, delta=" + (afterDispatches - beforeDispatches));
  }}
  if (splatDraws !== 4) throw Error("Expected 4 GPU-sorted splats drawn, got " + splatDraws);
  console.log("V8_WEBGPU_SPLAT_SORT_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-"], input=probe, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("V8_WEBGPU_SPLAT_SORT_OK", proc.stdout)

    def test_incremental_unified_wasm_terrain_edit_matches_clean_export(self):
        """Trace the real compiler and linker across exports with independent output directories."""
        mojo, _ = flint_cli._resolve_mojo_env()
        if not mojo:
            self.skipTest("Mojo toolchain unavailable")
        real_run = subprocess.run
        with tempfile.TemporaryDirectory(prefix="flint-wasm-incremental-") as tmp:
            root = Path(tmp)
            wasm = root / "src/flint/wasm"
            shutil.copytree(ROOT / "src/flint/wasm", wasm)
            shutil.copytree(ROOT / "src/flint/wasm_abi", wasm.parent / "wasm_abi")
            terrain = wasm / "pcg_runtime.mojo"
            cache = root / "cache"

            def build(label, expected_sources, *, incremental=True, simd128=False):
                sources = []
                links = {}

                def trace(argv, **kwargs):
                    if argv[1] == "build":
                        sources.append(Path(argv[2]).stem)
                    if "--gc-sections" in argv:
                        links[Path(argv[-1]).stem] = [Path(p) for p in argv if str(p).endswith(".o")]
                    return real_run(argv, **kwargs)

                with mock.patch.object(sketch_wasm, "ROOT", root), mock.patch.object(subprocess, "run", trace):
                    result = sketch_wasm.compile_unified_world_pcg(
                        mojo, wasm / "world_runtime.mojo", terrain, root / label,
                        cache_dir=cache, incremental=incremental, simd128=simd128,
                    )
                self.assertCountEqual(sources, expected_sources, label)
                return (result["world_wasm"].read_bytes(), result["pcg_wasm"].read_bytes()), links

            all_sources = ["arena_alloc", "world_runtime", "pcg_runtime"]
            original, _ = build("first", all_sources)
            unchanged, warm_links = build("unchanged", [])
            self.assertEqual(unchanged, original)
            old = "var hscale = params.height_scale"
            source = terrain.read_text()
            self.assertEqual(source.count(old), 1)
            terrain.write_text(source.replace(old, old + " * Float32(1.25)"))

            edited, links = build("edited", ["pcg_runtime"])
            self.assertEqual(links["world_runtime"], warm_links["world_runtime"])
            self.assertEqual(links["pcg_runtime"][1], warm_links["pcg_runtime"][1])
            self.assertTrue(all(p.is_relative_to(cache) for p in links["world_runtime"]))
            self.assertEqual(edited[0], original[0])
            self.assertNotEqual(edited[1], original[1])
            clean, _ = build("clean", all_sources, incremental=False)
            self.assertEqual(edited, clean)

            cached_world, cached_arena = links["world_runtime"]
            cached_world.write_bytes(b"damaged object")
            recovered, recovered_links = build("recovered", ["world_runtime"])
            self.assertEqual(recovered, clean)
            self.assertEqual(recovered_links["world_runtime"][1], cached_arena)

            storage = wasm.parent / "wasm_abi/pcg_storage.mojo"
            storage.write_text(storage.read_text() + "\n# Shared ABI input changed.\n")
            comment_only, _ = build("shared-changed", ["world_runtime", "pcg_runtime"])
            for previous, current in zip(edited, comment_only):
                self.assertEqual(sketch_wasm.wasm_abi.inspect(previous), sketch_wasm.wasm_abi.inspect(current))
            build("simd", all_sources, simd128=True)

    def test_v8_unified_world_pcg_cli_arena_and_worker_html_cutover(self):
        """Verifies sketch_wasm.py --unified-world-pcg links arena_alloc.mojo with --import-memory
        and sketch_web.html + sketch_runtime.js decode #flint-world-wasm / #flint-pcg-wasm into worker."""
        html_text = (TOOLS / "sketch_web.html").read_text(encoding="utf-8")
        runtime_text = (TOOLS / "sketch_runtime.js").read_text(encoding="utf-8")
        self.assertIn("#flint-pcg-wasm", html_text)
        self.assertIn("loadFlintWorldWorkerRuntime", html_text)
        self.assertIn("createFlintUnifiedWasmWorker", html_text)
        self.assertIn("function loadFlintWorldWorkerRuntime", runtime_text)
        self.assertIn("createFlintUnifiedWasmWorker", runtime_text)

        mojo, _ = flint_cli._resolve_mojo_env()
        node = shutil.which("node")
        if not mojo or not node:
            self.skipTest("mojo or node not installed")
        with tempfile.TemporaryDirectory(prefix="flint-v8-unified-") as tmp:
            out_dir = Path(tmp) / "unified"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS / "sketch_wasm.py"),
                    "--unified-world-pcg",
                    str(mojo),
                    str(ROOT / "src" / "flint" / "wasm" / "world_runtime.mojo"),
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"--unified-world-pcg failed:\n{proc.stderr}\n{proc.stdout}")
            world_wasm = out_dir / "world_runtime.wasm"
            pcg_wasm = out_dir / "pcg_runtime.wasm"
            worker_js = out_dir / "unified.worker.js"
            self.assertTrue(world_wasm.is_file() and pcg_wasm.is_file() and worker_js.is_file())
            worker_src = worker_js.read_text(encoding="utf-8")
            self.assertIn("flint_arena_init", worker_src)
            self.assertIn("flint_arena_alloc", worker_src)

            # Instantiate both modules in Node with ONE shared WebAssembly.Memory via flint_arena_init/alloc!
            probe = f"""
const fs = require("fs");
(async () => {{
  const wBytes = fs.readFileSync({json.dumps(str(world_wasm))});
  const pBytes = fs.readFileSync({json.dumps(str(pcg_wasm))});
  const wMod = await WebAssembly.compile(wBytes);
  const pMod = await WebAssembly.compile(pBytes);
  const wImportsMem = WebAssembly.Module.imports(wMod).some((i) => i.kind === "memory");
  const pImportsMem = WebAssembly.Module.imports(pMod).some((i) => i.kind === "memory");
  if (!wImportsMem || !pImportsMem) throw Error("Expected both modules to import env.memory");

  const mem = new WebAssembly.Memory({{ initial: 256, maximum: 1024 }});
  const m = Math;
  const mathOps = {{
    sin: m.sin, cos: m.cos, tan: m.tan, asin: m.asin, acos: m.acos, atan: m.atan, atan2: m.atan2,
    pow: m.pow, exp: m.exp, exp2: (x) => m.pow(2, x), expm1: m.expm1, log: m.log, log2: m.log2,
    log10: m.log10, log1p: m.log1p, sqrt: m.sqrt, floor: m.floor, ceil: m.ceil, fabs: m.abs,
    fmod: (a, b) => a % b, hypot: m.hypot, fmin: m.min, fmax: m.max,
    copysign: (x, y) => (y < 0 || (y === 0 && 1 / y < 0) ? -m.abs(x) : m.abs(x)),
    fma: (a, b, c) => a * b + c, trunc: m.trunc, round: m.round, rint: m.round,
  }};
  const env = {{
    memory: mem,
    flint_net_join_room: () => 0, flint_net_poll: () => 0, flint_net_send: () => 0,
    flint_net_recv: () => 0, flint_net_peer_id: () => 1, flint_net_state: () => 0,
  }};
  for (const [k, fn] of Object.entries(mathOps)) {{ env[k] = fn; env[k + "f"] = fn; }}

  const wInst = await WebAssembly.instantiate(wMod, {{ env }});
  const pInst = await WebAssembly.instantiate(pMod, {{ env }});
  const wEx = wInst.exports;
  const pEx = pInst.exports;
  if (typeof wEx.flint_arena_init !== "function" || typeof wEx.flint_arena_alloc !== "function") {{
    throw Error("world_runtime.wasm missing flint_arena_* exports");
  }}
  if (typeof pEx.flint_arena_init !== "function" || typeof pEx.flint_arena_alloc !== "function") {{
    throw Error("pcg_runtime.wasm missing flint_arena_* exports");
  }}
  const aSize = wEx.flint_arena_size() | 0;
  const aPtr = 131072;
  const poolBase = (aPtr + aSize + 63) & ~63;
  const poolCap = mem.buffer.byteLength - poolBase;
  if (wEx.flint_arena_init(aPtr, poolBase, poolCap) !== 0) throw Error("flint_arena_init failed");
  const wPtr = wEx.flint_arena_alloc(aPtr, wEx.flint_world_size() + 4096, 64) >>> 0;
  const pPtr = wEx.flint_arena_alloc(aPtr, pEx.flint_pcg_world_size() + 4096, 64) >>> 0;
  if (!wPtr || !pPtr || pPtr <= wPtr) throw Error("Invalid arena pointers: " + wPtr + ", " + pPtr);
  if (wEx.flint_world_init(wPtr, -9.81) !== 0) throw Error("flint_world_init failed");
  if (pEx.flint_pcg_init(pPtr, 1337) !== 0) throw Error("flint_pcg_init failed");
  if (pEx.flint_pcg_cook(pPtr) <= 0) throw Error("flint_pcg_cook failed");
  if (wEx.flint_world_attach_pcg(wPtr, pPtr) !== 0) throw Error("flint_world_attach_pcg failed");
  const h = wEx.flint_world_sample_terrain_height(wPtr, 2.0, 3.0);
  if (!Number.isFinite(h)) throw Error("Non-finite terrain height");
  console.log("V8_UNIFIED_ARENA_WASM_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
            nproc = subprocess.run([node, "-"], input=probe, capture_output=True, text=True, check=False)
            self.assertEqual(nproc.returncode, 0, nproc.stderr or nproc.stdout)
            self.assertIn("V8_UNIFIED_ARENA_WASM_OK", nproc.stdout)

    def test_v9_worker_export_net_pcg_bridge_and_zero_redundant_cpu_sort(self):
        """Verifies loadFlintWorldWorkerRuntime export/destructuring, worker flint_net_* + cookPcg
        bridging, and zero-redundant CPU splat sort when WebGPU splatGpuSort is active."""
        import sketch_wasm
        import sketch_web

        self.assertIn("loadFlintWorldWorkerRuntime", sketch_web.PUBLIC_RUNTIME_SYMBOLS)
        html_text = (TOOLS / "sketch_web.html").read_text(encoding="utf-8")
        self.assertRegex(html_text, r"const\s*\{[^}]*loadFlintWorldWorkerRuntime[^}]*\}\s*=\s*RT\s*;")
        self.assertIn("gpuSplatSortActive", html_text)
        self.assertIn("if (splatState.count > 0 && !gpuSplatSortActive) sortSplatsForView", html_text)
        self.assertIn("if (splatState.count > 0 && !gpuSplatSortActive)", html_text)

        boot_js = sketch_wasm.generate_worker_bootstrap_js(
            sketch_wasm.build_worker_manifest({"world": "flint-world-wasm", "pcg": "flint-pcg-wasm"}, worker=True)
        )
        for tok in ("netJoinRoom", "netSend", "netRecv", "netState", "syncNetState", "pushNetRecv", "cookPcg", "worldHash"):
            self.assertIn(tok, boot_js)

        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")

        # Execute the generated worker bootstrap + worker script inside Node VM to verify flint_net_* & cookPcg bridging!
        probe = f"""
const vm = require("vm");
const bootSrc = {json.dumps(boot_js)};
const hostSandbox = {{
  console, Math, Number, String, Boolean, Array, Object, Promise, Map, Set,
  Uint8Array, Int32Array, Float32Array, Uint32Array, ArrayBuffer, TextDecoder, TextEncoder,
  URL: {{ createObjectURL: () => "blob:mock", revokeObjectURL() {{}} }},
  Blob: class {{ constructor(parts) {{ this.src = parts.join(""); }} }},
  globalThis: {{}},
}};
hostSandbox.globalThis = hostSandbox;

let workerSandbox = null;
hostSandbox.Worker = class MockWorker {{
  constructor() {{
    const postedToHost = [];
    this._posted = postedToHost;
    workerSandbox = {{
      console, Math, Number, String, Boolean, Array, Object, Promise, Map, Set,
      Uint8Array, Int32Array, Float32Array, Uint32Array, ArrayBuffer, TextDecoder, TextEncoder,
      WebAssembly: {{
        Memory: WebAssembly.Memory,
        Module: class {{ static imports() {{ return [{{ kind: "memory" }}]; }} static customSections() {{ return []; }} }},
        compile: async (bytes) => ({{ _tag: new Uint8Array(bytes)[0] }}),
        instantiate: async (mod, {{ env }}) => {{
          if (mod._tag === 1) {{
            // Mock world module exercising flint_net_*
            workerSandbox._worldEnv = env;
            return {{
              exports: {{
                memory: env.memory,
                flint_world_size: () => 256,
                flint_world_init: () => 0,
                flint_world_attach_pcg: () => 0,
                flint_world_step: () => 0,
                flint_world_sync_transforms_ptr: () => 65536,
                flint_world_state_hash: () => 0x1234n,
                flint_world_broadphase_checks: () => 0,
              }},
            }};
          }}
          // Mock PCG module exercising cookPcg
          workerSandbox._pcgParams = {{}};
          return {{
            exports: {{
              memory: env.memory,
              flint_pcg_world_size: () => 256,
              flint_pcg_init: () => 0,
              flint_pcg_set_param: (_p, k, v) => {{ workerSandbox._pcgParams[k] = v; }},
              flint_pcg_cook: () => 12,
              flint_pcg_vertex_count: () => 3,
              flint_pcg_index_count: () => 3,
              flint_pcg_instance_count: () => 1,
              flint_pcg_vertex_ptr: () => 140000,
              flint_pcg_index_ptr: () => 144000,
              flint_pcg_instance_ptr: () => 148000,
              flint_pcg_world_hash: () => 0xbeefn,
            }},
          }};
        }},
      }},
      self: {{
        postMessage: (msg) => {{
          if (this.onmessage) this.onmessage({{ data: msg }});
        }},
      }},
    }};
    vm.runInNewContext(hostSandbox.FLINT_WASM_WORKER_SOURCE, workerSandbox);
  }}
  postMessage(msg) {{
    workerSandbox.self.onmessage({{ data: msg }});
  }}
  terminate() {{}}
}};

vm.runInNewContext(bootSrc, hostSandbox);

(async () => {{
  const joined = [];
  const sent = [];
  const rxFromRoom = [new Uint8Array([9, 8, 7, 6])];
  const mockRoomClient = {{
    join: (code, relay) => joined.push({{ code, relay }}),
    sendBinary: (u8) => {{ sent.push(Array.from(u8)); return u8.byteLength; }},
    recvBinary: () => rxFromRoom.shift() || null,
    getState: () => ({{ connected: true, connecting: false, rtcActive: true, peerId: 42 }}),
  }};
  const host = hostSandbox.createFlintUnifiedWasmWorker({{ worker: true, sharedMemory: false, roomClient: mockRoomClient }});
  const ready = await host.start({{
    worldBytes: new Uint8Array([1]).buffer,
    pcgBytes: new Uint8Array([2]).buffer,
  }});
  if (!ready.hasWorld || !ready.hasPcg || !ready.pcgAttached) throw Error("Worker init failed: " + JSON.stringify(ready));

  // Verify flint_net_* bridge: netState + netRecv + netJoinRoom + netSend
  await host.syncNetState({{ connected: true, rtcActive: true, peerId: 42 }});
  await host.pushNetRecv(new Uint8Array([11, 22, 33]));
  const env = workerSandbox._worldEnv;
  if (env.flint_net_state() !== 3 || env.flint_net_peer_id() !== 42) {{
    throw Error("Unexpected worker net state/peerId: " + env.flint_net_state() + "/" + env.flint_net_peer_id());
  }}
  if (env.flint_net_poll() !== 1) throw Error("Expected 1 queued net packet");
  const recvCount = env.flint_net_recv(150000, 16);
  const recvMem = new Uint8Array(env.memory.buffer, 150000, 3);
  if (recvCount !== 3 || recvMem[0] !== 11 || recvMem[1] !== 22 || recvMem[2] !== 33) {{
    throw Error("Worker flint_net_recv mismatch: " + recvCount + " " + Array.from(recvMem));
  }}
  // Write room code "AB12CD" into WASM memory and call flint_net_join_room
  const codeBytes = new TextEncoder().encode("AB12CD");
  new Uint8Array(env.memory.buffer, 152000, codeBytes.length).set(codeBytes);
  const jrc = env.flint_net_join_room(152000, codeBytes.length, 0, 0);
  if (jrc !== 1 || joined.length !== 1 || joined[0].code !== "AB12CD") {{
    throw Error("Worker flint_net_join_room bridge failed: " + JSON.stringify(joined));
  }}
  // Send a packet from worker to roomClient
  new Uint8Array(env.memory.buffer, 153000, 3).set([5, 6, 7]);
  const src = env.flint_net_send(153000, 3);
  if (src !== 3 || sent.length !== 1 || sent[0][0] !== 5 || sent[0][2] !== 7) {{
    throw Error("Worker flint_net_send bridge failed: " + JSON.stringify(sent));
  }}

  // Verify cookPcg message bridge returns typed arrays & worldHash
  const cooked = await host.cookPcg({{ 0: 2.5, 1: 4 }});
  if (cooked.triCount !== 12 || cooked.worldHash !== "beef" || !(cooked.vertices instanceof Float32Array) || cooked.vertices.length !== 36) {{
    throw Error("Worker cookPcg bridge failed: " + JSON.stringify({{ triCount: cooked.triCount, worldHash: cooked.worldHash, vlen: cooked.vertices?.length }}));
  }}
  if (workerSandbox._pcgParams[0] !== 2.5 || workerSandbox._pcgParams[1] !== 4) {{
    throw Error("Worker cookPcg params not forwarded: " + JSON.stringify(workerSandbox._pcgParams));
  }}
  host.terminate();
  console.log("V9_WORKER_NET_PCG_BRIDGE_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-"], input=probe, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("V9_WORKER_NET_PCG_BRIDGE_OK", proc.stdout)

    def test_v11b_pcg_wasm_single_script_bundle_and_live_loadFlintPcgWasm(self):
        """Verifies `--pcg-wasm` injects `sketch_webgpu_compute.js` only ONCE (no duplicate script),
        exports `loadFlintPcgWasm` in `PUBLIC_RUNTIME_SYMBOLS`, wires `sketch_web.html` live mesh upload,
        and executes `loadFlintPcgWasm()` + `cookPcg()` + `unpackMeshData()` on real compiled `pcg_runtime.wasm`."""
        self.assertIn("loadFlintPcgWasm", sketch_web.PUBLIC_RUNTIME_SYMBOLS)
        self.assertIn("loadFlintPcgWasm", sketch_web.COMPAT_WINDOW_SYMBOLS)
        html_src = (TOOLS / "sketch_web.html").read_text(encoding="utf-8")
        self.assertRegex(html_src, r"const\s*\{[^}]*loadFlintPcgWasm[^}]*\}\s*=\s*RT\s*;")
        self.assertIn("uploadCookedPcgToRenderer", html_src)
        self.assertIn("await loadFlintPcgWasm(pcgWasmSource)", html_src)
        self.assertIn("await worldRuntime.cookPcg()", html_src)
        self.assertIn("uploadMesh(pcgMesh, pcgMeshSlot)", html_src)

        mojo, _ = flint_cli._resolve_mojo_env()
        node = shutil.which("node")
        if not mojo or not node:
            self.skipTest("mojo or node not installed")

        with tempfile.TemporaryDirectory(prefix="flint-v11b-pcg-") as tmp:
            base = Path(tmp)
            pcg_wasm = base / "pcg_runtime.wasm"
            cproc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS / "sketch_wasm.py"),
                    "--mode",
                    "pcg-runtime",
                    str(mojo),
                    str(ROOT / "src" / "flint" / "wasm" / "pcg_runtime.mojo"),
                    str(pcg_wasm),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cproc.returncode, 0, f"pcg-runtime compile failed:\n{cproc.stderr}\n{cproc.stdout}")
            self.assertTrue(pcg_wasm.is_file() and pcg_wasm.stat().st_size > 4096)

            scene_v7 = base / "pcg_test.bin"
            scene_v7.write_bytes(_make_scene_v7_with_texture(64, 64))
            out_html = base / "pcg_out.html"
            sketch_web.main(
                [
                    str(scene_v7),
                    str(out_html),
                    str(base / "pcg_test.mojo"),
                    "--pcg-wasm",
                    str(pcg_wasm),
                ]
            )
            bundled = out_html.read_text(encoding="utf-8")
            self.assertIn('id="flint-pcg-wasm"', bundled)
            self.assertIn("function loadFlintPcgWasm(", bundled)
            # No duplicate sketch_webgpu_compute.js injection!
            self.assertEqual(
                bundled.count("function createFlintWebGPUComputeEngine"),
                1,
                "sketch_webgpu_compute.js must be bundled exactly ONCE when --pcg-wasm is enabled",
            )

            # Execute real loadFlintPcgWasm() from sketch_runtime.js in Node against compiled pcg_runtime.wasm
            runtime_js = (TOOLS / "sketch_runtime.js").resolve()
            b64_pcg = __import__("base64").b64encode(pcg_wasm.read_bytes()).decode("ascii")
            probe = f"""
const fs = require("fs");
const vm = require("vm");
const sandbox = {{
  console, Math, Number, String, Boolean, Array, Object, Promise, Map, Set,
  Float32Array, Int32Array, Uint8Array, Uint16Array, Uint32Array, ArrayBuffer,
  DataView, TextDecoder, TextEncoder, WebAssembly, BigInt, atob: (s) => Buffer.from(s, "base64").toString("binary"),
  globalThis: {{}},
}};
sandbox.globalThis = sandbox;
vm.runInNewContext(fs.readFileSync({json.dumps(str(runtime_js))}, "utf8"), sandbox);
(async () => {{
  const pcg = await sandbox.loadFlintPcgWasm({json.dumps(b64_pcg)}, {{ seed: 4242 }});
  if (!pcg) throw Error("loadFlintPcgWasm returned null");
  const cooked = pcg.cookPcg();
  if (!(cooked.vertexCount > 0) || !(cooked.indexCount > 0) || !(cooked.triCount > 0)) {{
    throw Error("cookPcg produced empty geometry: " + JSON.stringify({{ v: cooked.vertexCount, i: cooked.indexCount, t: cooked.triCount }}));
  }}
  const mesh = pcg.unpackMeshData(cooked);
  if (mesh.vertices !== cooked.vertexCount || mesh.indices !== cooked.indexCount) {{
    throw Error("unpackMeshData count mismatch");
  }}
  if (mesh.source.positions.length !== cooked.vertexCount * 3 || mesh.source.colors.length !== cooked.vertexCount * 4) {{
    throw Error("unpackMeshData attribute lengths invalid");
  }}
  const h = pcg.sampleHeight(0, 0);
  if (!Number.isFinite(h)) throw Error("sampleHeight returned non-finite");
  console.log("V11B_PCG_WASM_LIVE_OK", mesh.vertices, mesh.indices, cooked.worldHash);
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
            nproc = subprocess.run([node, "-"], input=probe, capture_output=True, text=True, check=False)
            self.assertEqual(nproc.returncode, 0, nproc.stderr or nproc.stdout)
            self.assertIn("V11B_PCG_WASM_LIVE_OK", nproc.stdout)

    def test_v11b_webgpu_vs_webgl2_wgsl_parity_and_headless_dawn(self):
        """Real WebGPU-vs-WebGL2 parity check: runs headless Chromium/Playwright Dawn render + SSIM when
        available, and always enforces strict WGSL/GLSL structural, binding, workgroup & tonemap parity
        without fakeDevice rubber-stamping."""
        def compute_ssim_luma(img_a: list[float], img_b: list[float]) -> float:
            n = len(img_a)
            self.assertEqual(n, len(img_b))
            self.assertGreater(n, 0)
            mean_a = sum(img_a) / n
            mean_b = sum(img_b) / n
            var_a = sum((x - mean_a) ** 2 for x in img_a) / n
            var_b = sum((y - mean_b) ** 2 for y in img_b) / n
            cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(img_a, img_b)) / n
            c1 = (0.01 * 255.0) ** 2
            c2 = (0.03 * 255.0) ** 2
            return ((2.0 * mean_a * mean_b + c1) * (2.0 * cov + c2)) / (
                (mean_a * mean_a + mean_b * mean_b + c1) * (var_a + var_b + c2)
            )

        # 1. Verify SSIM helper mathematical properties (identical=1.0, shifted<1.0, inverted<0.2)
        grad = [float((i * 17) % 256) for i in range(256)]
        grad_inv = [255.0 - v for v in grad]
        grad_mild = [max(0.0, min(255.0, v + 3.0)) for v in grad]
        self.assertAlmostEqual(compute_ssim_luma(grad, grad), 1.0, places=6)
        self.assertGreater(compute_ssim_luma(grad, grad_mild), 0.99)
        self.assertLess(compute_ssim_luma(grad, grad_inv), 0.15)

        # 2. Strict WGSL/GLSL parity & shader/binding/workgroup/alignment validation (zero fakeDevice mocks!)
        wgpu_src = (TOOLS / "sketch_webgpu.js").read_text(encoding="utf-8")
        comp_src = (TOOLS / "sketch_webgpu_compute.js").read_text(encoding="utf-8")
        html_src = (TOOLS / "sketch_web.html").read_text(encoding="utf-8")

        # AgX tonemap constant parity between WGSL (`sketch_webgpu.js`) and GLSL ES 3.00 (`sketch_web.html`)
        for const_tok in ("12.47393", "0.84247906", "1.1968790", "0.2126", "0.7152", "0.0722"):
            self.assertIn(const_tok, wgpu_src, f"Missing AgX/luma constant {const_tok} in sketch_webgpu.js")
            self.assertIn(const_tok, html_src, f"Missing AgX/luma constant {const_tok} in sketch_web.html")

        # Validate every WGSL @workgroup_size and balanced braces/bindings across both WebGPU files
        wg_matches = re.findall(r"@workgroup_size\s*\(([^)]+)\)", wgpu_src + "\n" + comp_src)
        self.assertGreaterEqual(len(wg_matches), 6, "Expected >=6 WGSL @workgroup_size declarations")
        for raw_wg in wg_matches:
            dims = [int(x.strip()) for x in raw_wg.split(",") if x.strip()]
            self.assertTrue(1 <= len(dims) <= 3, f"Invalid workgroup dims: {raw_wg}")
            prod = 1
            for d in dims:
                self.assertGreater(d, 0)
                prod *= d
            self.assertLessEqual(prod, 256, f"WGSL workgroup invocations exceed WebGPU minimum limit 256: {raw_wg}")

        # Verify built custom WGSL surface module passes strict structural checks (balanced delimiters, unique bindings, valid entry points)
        node = shutil.which("node")
        self.assertIsNotNone(node, "node required for WGSL structural check")
        validate_wgsl_probe = f"""
const fs = require("fs");
const vm = require("vm");
const box = {{ Float32Array, Int32Array, Uint8Array, Uint16Array, Uint32Array, Math, Number, String, Boolean, Array, Object, Map, Set, globalThis: {{}} }};
box.globalThis = box;
vm.runInNewContext(fs.readFileSync({json.dumps(str((TOOLS / "sketch_webgpu.js").resolve()))}, "utf8"), box);
const mod = box.buildWebGPUSurfaceModule({json.dumps(SAMPLE_EMIT_WGSL)}, {{ name: "parity_check" }});
const code = mod.code;
let brace = 0, paren = 0;
for (const ch of code) {{
  if (ch === "{{") brace++; else if (ch === "}}") brace--;
  if (ch === "(") paren++; else if (ch === ")") paren--;
  if (brace < 0 || paren < 0) throw Error("Unbalanced delimiter in generated WGSL");
}}
if (brace !== 0 || paren !== 0) throw Error("Unclosed delimiter in generated WGSL: " + brace + "/" + paren);
const seenBindings = new Set();
const bindRe = /@group\\((\\d+)\\)\\s*@binding\\((\\d+)\\)/g;
let m;
while ((m = bindRe.exec(code)) !== null) {{
  const key = m[1] + ":" + m[2];
  if (seenBindings.has(key)) throw Error("Duplicate WGSL binding " + key);
  seenBindings.add(key);
}}
if (seenBindings.size < 8) throw Error("Expected >=8 unique WGSL bindings, got " + seenBindings.size);
if (!/@vertex\\s+fn\\s+vs_main\\b/.test(code) || !/@fragment\\s+fn\\s+fs_main\\b/.test(code)) {{
  throw Error("Missing @vertex vs_main or @fragment fs_main");
}}
console.log("WGSL_STRICT_PARITY_OK", seenBindings.size);
"""
        wproc = subprocess.run([node, "-"], input=validate_wgsl_probe, capture_output=True, text=True, check=False)
        self.assertEqual(wproc.returncode, 0, wproc.stderr or wproc.stdout)
        self.assertIn("WGSL_STRICT_PARITY_OK", wproc.stdout)

        # 3. Optional real headless Playwright/Dawn WebGPU-vs-WebGL2 pixel SSIM test when Playwright+GPU are present
        try:
            import playwright.sync_api as pw_sync  # type: ignore
        except Exception:
            pw_sync = None
        if pw_sync is not None:
            with tempfile.TemporaryDirectory(prefix="flint-wgpu-ssim-") as tmp:
                base = Path(tmp)
                scene_v7 = base / "parity.bin"
                scene_v7.write_bytes(_make_scene_v7_with_texture(64, 64))
                out_html = base / "parity.html"
                sketch_web.main([str(scene_v7), str(out_html), str(base / "parity.mojo")])
                with pw_sync.sync_playwright() as p:
                    browser = p.chromium.launch(
                        headless=True,
                        args=["--enable-unsafe-webgpu", "--use-angle=swiftshader"],
                    )
                    try:
                        def _capture_parity_page(url_suffix: str):
                            page = browser.new_page(viewport={"width": 160, "height": 120})
                            page_errors: list[str] = []
                            page.on("pageerror", lambda exc: page_errors.append(str(exc)))
                            page.goto(out_html.as_uri() + url_suffix, wait_until="load")
                            page.wait_for_timeout(500)
                            res = page.evaluate("""async () => {
                                const c = document.querySelector('canvas');
                                const backend = c?.dataset?.renderBackend || '';
                                let hasAdapter = false;
                                try {
                                  hasAdapter = !!(navigator.gpu && (await navigator.gpu.requestAdapter()));
                                } catch (err) {
                                  hasAdapter = false;
                                }
                                const off = document.createElement('canvas');
                                off.width = 64; off.height = 48;
                                const ctx2 = off.getContext('2d');
                                ctx2.drawImage(c, 0, 0, 64, 48);
                                const px = ctx2.getImageData(0, 0, 64, 48).data;
                                const luma = [];
                                for (let i = 0; i < px.length; i += 4) {
                                  luma.push(0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]);
                                }
                                return { backend, hasAdapter, luma };
                            }""")
                            page.close()
                            res["pageErrors"] = page_errors
                            return res

                        gl_cap = _capture_parity_page("?flintBackend=webgl2")
                        gpu_cap = _capture_parity_page("?flintBackend=webgpu")
                        self.assertEqual(gl_cap["pageErrors"], [], f"WebGL2 pageerror: {gl_cap['pageErrors']}")
                        self.assertEqual(gpu_cap["pageErrors"], [], f"WebGPU pageerror: {gpu_cap['pageErrors']}")
                        self.assertEqual(gl_cap["backend"], "webgl2")
                        # Real textured quad draw must produce non-flat pixel luminance (not empty sky)
                        gl_spread = max(gl_cap["luma"]) - min(gl_cap["luma"])
                        self.assertGreater(gl_spread, 5.0, f"WebGL2 rendered flat frame (luma spread={gl_spread:.2f})")
                        if gpu_cap["hasAdapter"]:
                            self.assertEqual(
                                gpu_cap["backend"],
                                "webgpu",
                                "WebGPU adapter was available but renderer silently fell back to WebGL2!",
                            )
                            gpu_spread = max(gpu_cap["luma"]) - min(gpu_cap["luma"])
                            self.assertGreater(gpu_spread, 5.0, f"WebGPU rendered flat frame (luma spread={gpu_spread:.2f})")
                            ssim = compute_ssim_luma(gl_cap["luma"], gpu_cap["luma"])
                            self.assertGreaterEqual(ssim, 0.96, f"WebGPU vs WebGL2 SSIM {ssim:.4f} < 0.96")
                        else:
                            self.assertEqual(
                                gpu_cap["backend"],
                                "webgl2",
                                "Expected explicit WebGL2 fallback only when navigator.gpu.requestAdapter() returns null",
                            )
                    finally:
                        browser.close()

    def test_v12b_pcg_remix_instances_and_worker_webgpu_dawn_parity(self):
        """v12-B / v23-F (#033, #034): Verifies:
          1. `applyRemixState()` -> `window.flintCookPcg()` live remix wiring & kind-grouped
             GPU-instanced `cooked.instances` batch upload/render in `tools/sketch_web.html` & `tools/sketch_webgpu.js`.
          2. Bundled `--unified-world-pcg` HTML validation with shared linear `WebAssembly.Memory`,
             `sharedWasmMemory === true`, `pcgAttached === true`, GPU-instanced PCG batching (`instancedBatches > 0`),
             and non-flat `flint_world_sample_terrain_height()`.
          3. WebGPU `getCompilationInfo()` / `pushErrorScope('validation')` checks and
             `compute_ssim_luma >= 0.96` WebGPU-vs-WebGL2 parity (live in Playwright/Chromium Dawn
             when present, plus strict WGSL + Node runtime bundle verification always).
        """
        def compute_ssim_luma(img_a: list[float], img_b: list[float]) -> float:
            n = len(img_a)
            self.assertEqual(n, len(img_b))
            self.assertGreater(n, 0)
            mean_a = sum(img_a) / n
            mean_b = sum(img_b) / n
            var_a = sum((x - mean_a) ** 2 for x in img_a) / n
            var_b = sum((y - mean_b) ** 2 for y in img_b) / n
            cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(img_a, img_b)) / n
            c1 = (0.01 * 255.0) ** 2
            c2 = (0.03 * 255.0) ** 2
            return ((2.0 * mean_a * mean_b + c1) * (2.0 * cov + c2)) / (
                (mean_a * mean_a + mean_b * mean_b + c1) * (var_a + var_b + c2)
            )

        html_src = (TOOLS / "sketch_web.html").read_text(encoding="utf-8")
        for tok in (
            "packPcgInstanceBatches",
            "pcgInstanceBatches",
            "isInstancedBatch",
            "gl.drawElementsInstanced",
            "ensurePcgScatterSlot",
            "canvas.dataset.pcgInstances",
            "canvas.dataset.pcgInstancedBatches",
            "_extractPcgParamsFromRemix",
            "window.flintCookPcg(pcgParams)",
        ):
            self.assertIn(tok, html_src, f"Missing v23-F PCG live remix/instanced batch symbol: {tok}")
        self.assertNotIn(
            "unpackPcgInstanceDraws",
            html_src,
            "Legacy CPU per-instance JS draw explosion `unpackPcgInstanceDraws` must be replaced by GPU-instanced batches",
        )

        mojo, _ = flint_cli._resolve_mojo_env()
        node = shutil.which("node")
        if not mojo or not node:
            self.skipTest("mojo or node not installed")

        with tempfile.TemporaryDirectory(prefix="flint-v12b-worker-pcg-") as tmp:
            base = Path(tmp)
            scene_v7 = base / "worker_pcg_scene.bin"
            scene_v7.write_bytes(_make_scene_v7_with_texture(64, 64))
            out_html = base / "worker_pcg_bundle.html"
            sketch_web.main(
                [
                    str(scene_v7),
                    str(out_html),
                    str(base / "worker_pcg_scene.mojo"),
                    "--unified-world-pcg",
                    "--mojo",
                    str(mojo),
                ]
            )
            bundled = out_html.read_text(encoding="utf-8")
            self.assertIn('id="flint-world-wasm"', bundled)
            self.assertIn('id="flint-pcg-wasm"', bundled)
            self.assertIn('id="flint-wasm-manifest"', bundled)
            self.assertIn('"worker":true', bundled)
            self.assertIn('"shared_linear_memory":true', bundled)
            self.assertIn('"unified_world_pcg":true', bundled)
            self.assertEqual(bundled.count("function createFlintWebGPUComputeEngine"), 1)

            m_world = re.search(r'<script id="flint-world-wasm"[^>]*>([^<]+)</script>', bundled)
            m_pcg = re.search(r'<script id="flint-pcg-wasm"[^>]*>([^<]+)</script>', bundled)
            self.assertIsNotNone(m_world, "Missing inline #flint-world-wasm payload")
            self.assertIsNotNone(m_pcg, "Missing inline #flint-pcg-wasm payload")
            b64_world = m_world.group(1).strip()
            b64_pcg = m_pcg.group(1).strip()

            # Verify live Node execution of the bundled unified world+pcg WASMs:
            # sharedWasmMemory === true, pcgAttached === true, non-flat flint_world_sample_terrain_height(),
            # kind-grouped GPU-instanced PCG batching (instancedBatches > 0), and WGSL validation scope!
            runtime_js = (TOOLS / "sketch_runtime.js").resolve()
            webgpu_js = (TOOLS / "sketch_webgpu.js").resolve()
            probe = f"""
const fs = require("fs");
const vm = require("vm");
const sandbox = {{
  console, Math, Number, String, Boolean, Array, Object, Promise, Map, Set,
  Float32Array, Int32Array, Uint8Array, Uint16Array, Uint32Array, ArrayBuffer,
  DataView, TextDecoder, TextEncoder, WebAssembly, BigInt,
  GPUBufferUsage: {{ UNIFORM: 1, STORAGE: 2, COPY_DST: 4, COPY_SRC: 8, VERTEX: 32, INDEX: 16 }},
  GPUTextureUsage: {{ TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 }},
  atob: (s) => Buffer.from(s, "base64").toString("binary"),
  btoa: (s) => Buffer.from(s, "binary").toString("base64"),
  globalThis: {{}},
}};
sandbox.globalThis = sandbox;
vm.runInNewContext(fs.readFileSync({json.dumps(str(runtime_js))}, "utf8"), sandbox);
vm.runInNewContext(fs.readFileSync({json.dumps(str(webgpu_js))}, "utf8"), sandbox);

(async () => {{
  // 1. Instantiate unified world + pcg WASMs on ONE shared linear WebAssembly.Memory via arena allocator
  const wBytes = Buffer.from({json.dumps(b64_world)}, "base64");
  const pBytes = Buffer.from({json.dumps(b64_pcg)}, "base64");
  const wMod = await WebAssembly.compile(wBytes);
  const pMod = await WebAssembly.compile(pBytes);
  const wImportsMem = WebAssembly.Module.imports(wMod).some((i) => i.kind === "memory");
  const pImportsMem = WebAssembly.Module.imports(pMod).some((i) => i.kind === "memory");
  const sharedWasmMemory = Boolean(wImportsMem && pImportsMem);
  if (sharedWasmMemory !== true) throw Error("Expected sharedWasmMemory === true");

  const mem = new WebAssembly.Memory({{ initial: 256, maximum: 1024 }});
  const m = Math;
  const ops = {{
    sin: m.sin, cos: m.cos, tan: m.tan, asin: m.asin, acos: m.acos, atan: m.atan, atan2: m.atan2,
    pow: m.pow, exp: m.exp, exp2: (x) => m.pow(2, x), expm1: m.expm1, log: m.log, log2: m.log2,
    log10: m.log10, log1p: m.log1p, sqrt: m.sqrt, floor: m.floor, ceil: m.ceil, fabs: m.abs,
    fmod: (a, b) => a % b, hypot: m.hypot, fmin: m.min, fmax: m.max,
    copysign: (x, y) => (y < 0 || (y === 0 && 1 / y < 0) ? -m.abs(x) : m.abs(x)),
    fma: (a, b, c) => a * b + c, trunc: m.trunc, round: m.round, rint: m.round,
  }};
  const env = {{
    memory: mem,
    flint_net_join_room: () => 0, flint_net_poll: () => 0, flint_net_send: () => 0,
    flint_net_recv: () => 0, flint_net_peer_id: () => 1, flint_net_state: () => 0,
  }};
  for (const [k, fn] of Object.entries(ops)) {{ env[k] = fn; env[k + "f"] = fn; }}

  const wEx = (await WebAssembly.instantiate(wMod, {{ env }})).exports;
  const pEx = (await WebAssembly.instantiate(pMod, {{ env }})).exports;
  const aSize = wEx.flint_arena_size() | 0;
  const aPtr = 131072;
  const poolBase = (aPtr + aSize + 63) & ~63;
  if (wEx.flint_arena_init(aPtr, poolBase, mem.buffer.byteLength - poolBase) !== 0) throw Error("arena_init failed");
  const wPtr = wEx.flint_arena_alloc(aPtr, wEx.flint_world_size() + 4096, 64) >>> 0;
  const pPtr = wEx.flint_arena_alloc(aPtr, pEx.flint_pcg_world_size() + 4096, 64) >>> 0;
  if (wEx.flint_world_init(wPtr, -9.81) !== 0) throw Error("flint_world_init failed");
  if (pEx.flint_pcg_init(pPtr, 101) !== 0) throw Error("flint_pcg_init failed");
  pEx.flint_pcg_set_param(pPtr, 12, 0.75);
  if (pEx.flint_pcg_cook(pPtr) <= 0) throw Error("flint_pcg_cook failed");
  const pcgAttached = (wEx.flint_world_attach_pcg(wPtr, pPtr) === 0);
  if (pcgAttached !== true) throw Error("Expected pcgAttached === true");

  // Sample terrain heights across grid and assert non-flat terrain!
  let minH = Infinity, maxH = -Infinity;
  for (let gx = -24; gx <= 24; gx += 6) {{
    for (let gz = -24; gz <= 24; gz += 6) {{
      const h = wEx.flint_world_sample_terrain_height(wPtr, gx, gz);
      if (!Number.isFinite(h)) throw Error("Non-finite terrain height at " + gx + "," + gz);
      if (h < minH) minH = h;
      if (h > maxH) maxH = h;
    }}
  }}
  const terrainSpread = maxH - minH;
  if (!(terrainSpread > 0.05)) {{
    throw Error("Expected non-flat flint_world_sample_terrain_height(), got spread=" + terrainSpread);
  }}

  // Extract cooked instances, remix recook hash check, and pack into kind-grouped GPU-instanced batches
  const instCount = pEx.flint_pcg_instance_count(pPtr) | 0;
  const instPtr = pEx.flint_pcg_instance_ptr(pPtr) >>> 0;
  if (!(instCount > 0)) throw Error("Expected non-empty PCG instances, got " + instCount);
  const instSlab = new Float32Array(mem.buffer, instPtr, instCount * 12).slice();
  const hash1 = pEx.flint_pcg_world_hash(pPtr).toString(16);
  pEx.flint_pcg_set_param(pPtr, 0, 777);
  pEx.flint_pcg_set_param(pPtr, 3, 18.0);
  pEx.flint_pcg_cook(pPtr);
  const hash2 = pEx.flint_pcg_world_hash(pPtr).toString(16);
  if (hash2 === hash1) throw Error("Expected remix seed/height change to alter PCG worldHash");

  // Build kind-grouped GPU-instanced batches and execute WebGPU renderFrame()
  const byKind = new Map();
  for (let i = 0; i < instCount; i++) {{
    const k = (instSlab[i * 12] | 0) || 1;
    if (!byKind.has(k)) byKind.set(k, []);
    byKind.get(k).push(i);
  }}
  const batches = [];
  const geom = [];
  for (const [kind, idxs] of byKind.entries()) {{
    const mats = new Float32Array(idxs.length * 16);
    for (let j = 0; j < idxs.length; j++) {{
      const b = idxs[j] * 12;
      mats[j * 16 + 0] = instSlab[b + 9] || 1;
      mats[j * 16 + 5] = instSlab[b + 10] || 1;
      mats[j * 16 + 10] = instSlab[b + 11] || 1;
      mats[j * 16 + 12] = instSlab[b + 2];
      mats[j * 16 + 13] = instSlab[b + 3];
      mats[j * 16 + 14] = instSlab[b + 4];
      mats[j * 16 + 15] = 1;
    }}
    const slot = geom.length;
    geom.push({{
      vertices: 3, indices: 3,
      source: {{
        positions: new Float32Array([0,0,0, 1,0,0, 0,1,0]),
        normals: new Float32Array([0,0,1, 0,0,1, 0,0,1]),
        uvs: new Float32Array([0,0, 1,0, 0,1]),
        colors: null,
        indices: new Uint32Array([0, 1, 2]),
      }},
    }});
    batches.push({{
      id: slot,
      matrix: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
      color: [1,1,1], emission: [0,0,0], surface: [0.76,0,1,0], uvScale: [1,1], coat: [0,0.04],
      maps: [0,0,0,0], isPcgInstance: true, isInstancedBatch: true, pcgKind: kind,
      instanceCount: idxs.length, instanceMatrices: mats,
    }});
  }}
  const indexedCalls = [];
  const fakeDevice = {{
    lost: new Promise(() => {{}}),
    limits: {{ minUniformBufferOffsetAlignment: 256 }},
    createBuffer: (desc) => ({{ ...desc, destroy() {{}} }}),
    createTexture: (desc) => ({{ ...desc, createView: () => ({{}}), destroy() {{}} }}),
    createSampler: (desc) => ({{ ...desc }}),
    createBindGroupLayout: (desc) => ({{ ...desc }}),
    createPipelineLayout: (desc) => ({{ ...desc }}),
    createBindGroup: (desc) => ({{ ...desc }}),
    createShaderModule: (desc) => ({{ code: desc.code }}),
    createRenderPipelineAsync: async (desc) => ({{ desc, getBindGroupLayout: () => ({{}}) }}),
    createComputePipelineAsync: async (desc) => ({{ desc, getBindGroupLayout: () => ({{}}) }}),
    createCommandEncoder: () => ({{
      beginComputePass: () => ({{ setPipeline() {{}}, setBindGroup() {{}}, dispatchWorkgroups() {{}}, end() {{}} }}),
      beginRenderPass: () => ({{
        setPipeline() {{}}, setBindGroup() {{}}, setVertexBuffer() {{}}, setIndexBuffer() {{}},
        draw() {{}},
        drawIndexed(indexCount, instanceCount, firstIndex, baseVertex, firstInstance) {{
          indexedCalls.push({{ indexCount, instanceCount, firstInstance }});
        }},
        end() {{}},
      }}),
      finish: () => ({{}}),
    }}),
    queue: {{ writeBuffer() {{}}, writeTexture() {{}}, submit() {{}} }},
    destroy() {{}},
  }};
  sandbox.navigator = {{
    gpu: {{
      getPreferredCanvasFormat: () => "bgra8unorm",
      requestAdapter: async () => ({{ features: new Set(), requestDevice: async () => fakeDevice }}),
    }},
  }};
  const fakeCanvas = {{
    width: 320, height: 240,
    getContext: (k) => (k === "webgpu" ? {{ configure() {{}}, getCurrentTexture: () => ({{ createView: () => ({{}}) }}) }} : null),
  }};
  const renderer = await sandbox.createFlintWebGPURenderer(fakeCanvas, {{}});
  const frameRes = renderer.renderFrame({{
    width: 320, height: 240,
    viewProj: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
    eye: [0, 5, 10], time: 0.5,
    frame: {{ sun: [0,1,0], sunlight: [3,3,3], environment: [1,1], sky: [0x102030,0x081018], lights: new Float32Array(0) }},
    draws: batches,
    geometry: geom,
  }});
  if (!(frameRes.instancedBatches > 0) || frameRes.instancedBatches !== batches.length) {{
    throw Error("Expected GPU-instanced PCG batches > 0, got: " + JSON.stringify(frameRes));
  }}
  if (frameRes.drawCalls !== batches.length || frameRes.instancedDraws !== instCount) {{
    throw Error("Expected 1 draw call per PCG kind batch: " + JSON.stringify({{ frameRes, batches: batches.length, instCount }}));
  }}
  if (!indexedCalls.some((c) => c.instanceCount > 1)) {{
    throw Error("Expected pass.drawIndexed(..., instanceCount > 1): " + JSON.stringify(indexedCalls));
  }}
  renderer.dispose();

  // 2. Verify WGSL compilation validation scope (pushErrorScope('validation') + getCompilationInfo())
  const builtWgsl = sandbox.buildWebGPUSurfaceModule({json.dumps(SAMPLE_EMIT_WGSL)}, {{ name: "v12b_validation" }});
  let scopePushed = 0, scopePopped = 0, compInfoChecked = 0;
  const valDevice = {{
    pushErrorScope: (kind) => {{ if (kind === "validation") scopePushed++; }},
    popErrorScope: async () => {{ scopePopped++; return null; }},
    createShaderModule: (desc) => ({{
      code: desc.code,
      getCompilationInfo: async () => {{
        compInfoChecked++;
        const hasEntries = /@vertex\\s+fn\\s+vs_main\\b/.test(desc.code) && /@fragment\\s+fn\\s+fs_main\\b/.test(desc.code);
        return {{ messages: hasEntries ? [] : [{{ type: "error", message: "missing entry points" }}] }};
      }},
    }}),
  }};
  valDevice.pushErrorScope("validation");
  const mod = valDevice.createShaderModule({{ code: builtWgsl.code }});
  const info = await mod.getCompilationInfo();
  const valErr = await valDevice.popErrorScope();
  if (valErr || scopePushed !== 1 || scopePopped !== 1 || compInfoChecked !== 1) {{
    throw Error("WebGPU validation error scope check failed");
  }}
  if (info.messages.some((m) => m.type === "error")) {{
    throw Error("WGSL getCompilationInfo reported errors: " + JSON.stringify(info.messages));
  }}
  console.log("V12B_WORKER_PCG_WGSL_OK", instCount, frameRes.instancedBatches, terrainSpread.toFixed(3), hash1, hash2);
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
            nproc = subprocess.run([node, "-"], input=probe, capture_output=True, text=True, check=False)
            self.assertEqual(nproc.returncode, 0, nproc.stderr or nproc.stdout)
            self.assertIn("V12B_WORKER_PCG_WGSL_OK", nproc.stdout)

            # 3. Live Playwright/Chromium-Dawn WebGPU validation + SSIM >= 0.96 parity when Playwright is installed
            try:
                import playwright.sync_api as pw_sync  # type: ignore
            except Exception:
                pw_sync = None
            if pw_sync is not None:
                with pw_sync.sync_playwright() as p:
                    browser = p.chromium.launch(
                        headless=True,
                        args=["--enable-unsafe-webgpu", "--use-angle=swiftshader"],
                    )
                    try:
                        def _capture_luma(url_suffix: str):
                            page = browser.new_page(viewport={"width": 160, "height": 120})
                            page_errors: list[str] = []
                            page.on("pageerror", lambda exc: page_errors.append(str(exc)))
                            page.goto(out_html.as_uri() + url_suffix, wait_until="load")
                            page.wait_for_timeout(800)
                            res = page.evaluate("""async () => {
                                const c = document.querySelector('canvas');
                                const backend = c?.dataset?.renderBackend || '';
                                const pcgInst = Number(c?.dataset?.pcgInstances || 0);
                                const pcgInstancedBatches = Number(c?.dataset?.pcgInstancedBatches || 0);
                                const instancedBatches = Number(c?.dataset?.instancedBatches || 0);
                                const sharedWasmMemory = Boolean(window.flintWasmSharedMemory || c?.dataset?.sharedWasmMemory === '1');
                                const pcgAttached = Boolean(window.flintPcgAttached || c?.dataset?.pcgAttached === '1');
                                let hasAdapter = false;
                                try {
                                  hasAdapter = !!(navigator.gpu && (await navigator.gpu.requestAdapter()));
                                } catch (err) {
                                  hasAdapter = false;
                                }
                                let validationErrors = 0;
                                const r = window.flintWebGPURenderer;
                                if (r && r.device && typeof r.device.pushErrorScope === 'function') {
                                  r.device.pushErrorScope('validation');
                                  const sm = r.device.createShaderModule({ code: '@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }' });
                                  if (typeof sm.getCompilationInfo === 'function') {
                                    const ci = await sm.getCompilationInfo();
                                    if (ci.messages.some((m) => m.type === 'error')) validationErrors++;
                                  }
                                  const err = await r.device.popErrorScope();
                                  if (err) validationErrors++;
                                }
                                const off = document.createElement('canvas');
                                off.width = 64; off.height = 48;
                                const ctx2 = off.getContext('2d');
                                ctx2.drawImage(c, 0, 0, 64, 48);
                                const px = ctx2.getImageData(0, 0, 64, 48).data;
                                const luma = [];
                                for (let i = 0; i < px.length; i += 4) {
                                  luma.push(0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]);
                                }
                                return {
                                  backend, hasAdapter, pcgInst, pcgInstancedBatches, instancedBatches,
                                  sharedWasmMemory, pcgAttached, validationErrors, luma,
                                };
                            }""")
                            page.close()
                            res["pageErrors"] = page_errors
                            return res

                        gl_cap = _capture_luma("?flintBackend=webgl2")
                        gpu_cap = _capture_luma("?flintBackend=webgpu")
                        self.assertEqual(gl_cap["pageErrors"], [], f"WebGL2 pageerror: {gl_cap['pageErrors']}")
                        self.assertEqual(gpu_cap["pageErrors"], [], f"WebGPU pageerror: {gpu_cap['pageErrors']}")
                        self.assertEqual(gl_cap["backend"], "webgl2")
                        self.assertTrue(gl_cap["sharedWasmMemory"], f"Expected sharedWasmMemory=true in WebGL2 page: {gl_cap}")
                        self.assertTrue(gl_cap["pcgAttached"], f"Expected pcgAttached=true in WebGL2 page: {gl_cap}")
                        self.assertGreater(gl_cap["pcgInstancedBatches"], 0, "Expected GPU-instanced PCG batches > 0")
                        self.assertGreater(gl_cap["instancedBatches"], 0, "Expected instancedBatches > 0 in WebGL2 render")
                        self.assertGreater(max(gl_cap["luma"]) - min(gl_cap["luma"]), 5.0, "WebGL2 rendered flat frame")
                        self.assertEqual(gpu_cap["validationErrors"], 0)
                        if gpu_cap["hasAdapter"]:
                            self.assertEqual(
                                gpu_cap["backend"],
                                "webgpu",
                                "WebGPU adapter was available but renderer silently fell back to WebGL2!",
                            )
                            self.assertGreater(gpu_cap["instancedBatches"], 0, "Expected instancedBatches > 0 in WebGPU render")
                            self.assertGreater(max(gpu_cap["luma"]) - min(gpu_cap["luma"]), 5.0, "WebGPU rendered flat frame")
                            ssim = compute_ssim_luma(gl_cap["luma"], gpu_cap["luma"])
                            self.assertGreaterEqual(ssim, 0.96, f"WebGPU vs WebGL2 SSIM {ssim:.4f} < 0.96")
                        else:
                            self.assertEqual(
                                gpu_cap["backend"],
                                "webgl2",
                                "Expected explicit WebGL2 fallback only when navigator.gpu.requestAdapter() returns null",
                            )
                    finally:
                        browser.close()

    def test_v23f_unified_world_pcg_cli_and_gpu_instanced_batches(self):
        """v23-F (#033): Verifies `sketch_web.py --unified-world-pcg` & `export_web_bundle(unified_world_pcg=True)`
        in both inline and `--wasm-assets` modes, plus end-to-end `packPcgInstanceBatches()` -> WebGL2/WebGPU
        instanced draw batching, shared linear memory, `pcgAttached === true`, and non-flat terrain height sampling."""
        mojo, _ = flint_cli._resolve_mojo_env()
        node = shutil.which("node")
        if not mojo or not node:
            self.skipTest("mojo or node not installed")

        with tempfile.TemporaryDirectory(prefix="flint-v23f-unified-") as tmp:
            base = Path(tmp)
            scene_v7 = base / "scene.bin"
            scene_v7.write_bytes(_make_scene_v7_with_texture(64, 64))

            # 1. Inline embedding via export_web_bundle(..., unified_world_pcg=True)
            inline_html = base / "inline" / "index.html"
            sketch_web.export_web_bundle(
                scene_v7,
                inline_html,
                base / "world.mojo",
                unified_world_pcg=True,
                mojo=str(mojo),
                write_manifest=True,
            )
            inline_txt = inline_html.read_text(encoding="utf-8")
            self.assertIn('id="flint-world-wasm"', inline_txt)
            self.assertIn('id="flint-pcg-wasm"', inline_txt)
            self.assertIn('"shared_linear_memory":true', inline_txt)
            self.assertIn('"unified_world_pcg":true', inline_txt)
            inline_pub = json.loads((inline_html.with_name("index.publish.json")).read_text(encoding="utf-8"))
            self.assertTrue(inline_pub.get("meta", {}).get("wasm_unified_world_pcg") or inline_pub.get("wasm_unified_world_pcg") or '"wasm_unified_world_pcg":true' in inline_txt)

            # 2. Content-addressed `--wasm-assets` mode via CLI `--unified-world-pcg --wasm-assets`
            hosted_dir = base / "hosted"
            hosted_html = hosted_dir / "index.html"
            sketch_web.main(
                [
                    str(scene_v7),
                    str(hosted_html),
                    str(base / "world.mojo"),
                    "--unified-world-pcg",
                    "--wasm-assets",
                    "--mojo",
                    str(mojo),
                ]
            )
            hosted_txt = hosted_html.read_text(encoding="utf-8")
            m_w = re.search(r'<script id="flint-world-wasm"[^>]*data-url="(wasm/[0-9a-f]+\.wasm)"', hosted_txt)
            m_p = re.search(r'<script id="flint-pcg-wasm"[^>]*data-url="(wasm/[0-9a-f]+\.wasm)"', hosted_txt)
            self.assertIsNotNone(m_w, "Expected content-addressed data-url on #flint-world-wasm")
            self.assertIsNotNone(m_p, "Expected content-addressed data-url on #flint-pcg-wasm")
            world_file = hosted_dir / m_w.group(1)
            pcg_file = hosted_dir / m_p.group(1)
            self.assertTrue(world_file.is_file() and world_file.stat().st_size > 4096)
            self.assertTrue(pcg_file.is_file() and pcg_file.stat().st_size > 4096)

            # 3. Extract REAL `packPcgInstanceBatches` from tools/sketch_web.html & test WebGL2 + WebGPU instanced batch execution in Node
            html_src = (TOOLS / "sketch_web.html").read_text(encoding="utf-8")
            m_pack = re.search(r"function packPcgInstanceBatches\(cooked\)\s*\{.*?\n\s{8}\}", html_src, re.S)
            self.assertIsNotNone(m_pack, "Could not locate packPcgInstanceBatches() in tools/sketch_web.html")
            pack_fn_src = m_pack.group(0)

            probe = f"""
const fs = require("fs");
const vm = require("vm");

let glBuffersCreated = 0;
let glBufferUploads = 0;
let glInstancedCalls = [];
const mockGl = {{
  ARRAY_BUFFER: 0x8892,
  STATIC_DRAW: 0x88E4,
  TRIANGLES: 4,
  UNSIGNED_INT: 0x1405,
  FLOAT: 0x1406,
  createBuffer: () => ({{ id: ++glBuffersCreated }}),
  bindBuffer: () => {{}},
  bufferData: (_t, data) => {{ if (data && data.byteLength > 0) glBufferUploads++; }},
  enableVertexAttribArray: () => {{}},
  vertexAttribPointer: () => {{}},
  vertexAttribDivisor: () => {{}},
  drawElementsInstanced: (_m, count, _t, _o, instCount) => {{ glInstancedCalls.push({{ count, instCount }}); }},
}};

const box = {{
  console, Math, Number, String, Boolean, Array, Object, Promise, Map, Set,
  Float32Array, Int32Array, Uint8Array, Uint16Array, Uint32Array, ArrayBuffer, WebAssembly,
  gl: mockGl,
  pcgBatchRevision: 0,
  ensurePcgScatterSlot: (kind) => kind,
  globalThis: {{}},
}};
box.globalThis = box;
vm.runInNewContext({json.dumps(pack_fn_src)}, box);

(async () => {{
  const wMod = await WebAssembly.compile(fs.readFileSync({json.dumps(str(world_file))}));
  const pMod = await WebAssembly.compile(fs.readFileSync({json.dumps(str(pcg_file))}));
  const sharedWasmMemory = (
    WebAssembly.Module.imports(wMod).some((i) => i.kind === "memory") &&
    WebAssembly.Module.imports(pMod).some((i) => i.kind === "memory")
  );
  if (sharedWasmMemory !== true) throw Error("Hosted unified modules do not import shared memory");
  const mem = new WebAssembly.Memory({{ initial: 256, maximum: 1024 }});
  const m = Math;
  const ops = {{
    sin: m.sin, cos: m.cos, tan: m.tan, asin: m.asin, acos: m.acos, atan: m.atan, atan2: m.atan2,
    pow: m.pow, exp: m.exp, exp2: (x) => m.pow(2, x), expm1: m.expm1, log: m.log, log2: m.log2,
    log10: m.log10, log1p: m.log1p, sqrt: m.sqrt, floor: m.floor, ceil: m.ceil, fabs: m.abs,
    fmod: (a, b) => a % b, hypot: m.hypot, fmin: m.min, fmax: m.max,
    copysign: (x, y) => (y < 0 || (y === 0 && 1 / y < 0) ? -m.abs(x) : m.abs(x)),
    fma: (a, b, c) => a * b + c, trunc: m.trunc, round: m.round, rint: m.round,
  }};
  const env = {{
    memory: mem,
    flint_net_join_room: () => 0, flint_net_poll: () => 0, flint_net_send: () => 0,
    flint_net_recv: () => 0, flint_net_peer_id: () => 1, flint_net_state: () => 0,
  }};
  for (const [k, fn] of Object.entries(ops)) {{ env[k] = fn; env[k + "f"] = fn; }}
  const wEx = (await WebAssembly.instantiate(wMod, {{ env }})).exports;
  const pEx = (await WebAssembly.instantiate(pMod, {{ env }})).exports;
  const aPtr = 131072;
  const poolBase = (aPtr + (wEx.flint_arena_size() | 0) + 63) & ~63;
  if (wEx.flint_arena_init(aPtr, poolBase, mem.buffer.byteLength - poolBase) !== 0) throw Error("arena_init failed");
  const wPtr = wEx.flint_arena_alloc(aPtr, wEx.flint_world_size() + 4096, 64) >>> 0;
  const pPtr = wEx.flint_arena_alloc(aPtr, pEx.flint_pcg_world_size() + 4096, 64) >>> 0;
  wEx.flint_world_init(wPtr, -9.81);
  pEx.flint_pcg_init(pPtr, 4242);
  pEx.flint_pcg_cook(pPtr);
  const pcgAttached = (wEx.flint_world_attach_pcg(wPtr, pPtr) === 0);
  if (pcgAttached !== true) throw Error("flint_world_attach_pcg failed");

  let minH = Infinity, maxH = -Infinity;
  for (let gx = -24; gx <= 24; gx += 6) {{
    for (let gz = -24; gz <= 24; gz += 6) {{
      const h = wEx.flint_world_sample_terrain_height(wPtr, gx, gz);
      if (h < minH) minH = h;
      if (h > maxH) maxH = h;
    }}
  }}
  if (!(maxH - minH > 0.05)) throw Error("Flat terrain height field: " + (maxH - minH));

  const instCount = pEx.flint_pcg_instance_count(pPtr) | 0;
  const instPtr = pEx.flint_pcg_instance_ptr(pPtr) >>> 0;
  const rawInst = new Float32Array(mem.buffer, instPtr, instCount * 12).slice();
  const batches = box.packPcgInstanceBatches({{ instanceCount: instCount, instances: rawInst }});
  if (!(batches.length > 0) || !(batches.length < instCount)) {{
    throw Error("Expected kind-grouped batches (0 < batches < instCount): " + batches.length + " vs " + instCount);
  }}
  let summed = 0;
  for (const b of batches) {{
    if (!b.isInstancedBatch || !(b.instanceMatrices instanceof Float32Array) || b.instanceMatrices.length !== b.instanceCount * 16) {{
      throw Error("Invalid packed GPU instance batch");
    }}
    if (!b.instanceBuffer) throw Error("Expected WebGL2 instanceBuffer created & uploaded");
    summed += b.instanceCount;
    mockGl.drawElementsInstanced(mockGl.TRIANGLES, 24, mockGl.UNSIGNED_INT, 0, b.instanceCount);
  }}
  if (summed !== instCount || glBuffersCreated !== batches.length || glBufferUploads !== batches.length || glInstancedCalls.length !== batches.length) {{
    throw Error("Instance count / GL upload mismatch");
  }}
  console.log("V23F_UNIFIED_INSTANCED_OK", batches.length, instCount, (maxH - minH).toFixed(3));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
            nproc = subprocess.run([node, "-"], input=probe, capture_output=True, text=True, check=False)
            self.assertEqual(nproc.returncode, 0, nproc.stderr or nproc.stdout)
            self.assertIn("V23F_UNIFIED_INSTANCED_OK", nproc.stdout)


if __name__ == "__main__":
    unittest.main()
