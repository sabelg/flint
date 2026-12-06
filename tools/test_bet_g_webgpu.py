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
    """Builds a valid compact Scene v7 binary with 1 quantized mesh and 1 texture."""
    out = bytearray()
    # version=7, fps=60, frame_count=1
    out.extend(struct.pack("<III", 7, 60, 1))
    # eye(3), target(3), fov, ortho
    out.extend(struct.pack("<8f", 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 55.0, 0.0))
    # mesh_count=1
    out.extend(struct.pack("<I", 1))
    positions = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    normals = struct.pack("<9f", 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    uvs = struct.pack("<6f", 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    colors = bytes([255, 255, 255, 255] * 3)
    indices = struct.pack("<3I", 0, 1, 2)
    out.extend(sketch_hosted.pack_scene_v7_mesh(positions, normals, uvs, colors, indices, quantize=True))
    # texture_count=1
    out.extend(struct.pack("<III", 1, tex_w, tex_h))
    out.extend(bytes([180, 120, 60, 255]) * (tex_w * tex_h))
    # probe_count=0
    out.extend(struct.pack("<I", 0))
    # frame 0 env: sun(3), sunlight(3), environment(2), sky(2), probe(1), light_count(0)
    out.extend(struct.pack("<8f4I", -0.5, 0.9, 0.7, 3.0, 3.0, 3.0, 1.0, 1.0, 0x102030, 0x081018, 0, 0))
    # draw_count=0
    out.extend(struct.pack("<I", 0))
    # hierarchy: name_count=0, node_count=0
    out.extend(struct.pack("<II", 0, 0))
    return bytes(out)


class TestBetGWebGPUAndSceneV7(unittest.TestCase):
    def test_js_syntax_checks_with_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        for js_name in ("sketch_webgpu.js", "sketch_runtime.js", "sketch_embed_bridge.js", "sketch_audio_worklet.js", "flint-viewer.mjs"):
            js_path = TOOLS / js_name
            proc = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"node --check failed for {js_name}:\n{proc.stderr}")

        # Verify inline JS inside tools/sketch_web.html parses cleanly and contains NO dummy probeCanvas lie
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
  let computeDispatches = 0;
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
    createRenderPipelineAsync: async (desc) => {{ createdPipelines++; return {{ desc, getBindGroupLayout: () => ({{}}) }}; }},
    createComputePipelineAsync: async (desc) => {{ createdPipelines++; return {{ desc, getBindGroupLayout: () => ({{}}) }}; }},
    createCommandEncoder: () => ({{
      beginComputePass: () => ({{
        setPipeline() {{}},
        setBindGroup() {{}},
        dispatchWorkgroups() {{ computeDispatches++; }},
        end() {{}},
      }}),
      beginRenderPass: () => ({{
        setPipeline() {{}},
        setBindGroup() {{}},
        setVertexBuffer() {{}},
        setIndexBuffer() {{}},
        draw() {{ renderedDraws++; }},
        drawIndexed() {{ renderedDraws++; }},
        end() {{}},
      }}),
      finish: () => ({{ cmd: true }}),
    }}),
    queue: {{
      writeBuffer: () => {{ wroteTransforms++; }},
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
    customShaders: [{{ id: 0, name: "bet_g_iridescent", wgsl: wgslSnippet }}],
    onDeviceLost: () => {{ lostNotified = true; }},
  }});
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
  if (!frameRes || frameRes.drawCalls !== 1 || frameRes.triangles !== 1 || submittedCmds < 1 || renderedDraws < 2 || computeDispatches < 6) {{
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
  if (createdPipelines < 6) throw Error("Expected post+bloom+cluster+particle+default+custom pipelines");

  lostResolver({{ reason: "destroyed", message: "simulated" }});
  await new Promise((r) => setTimeout(r, 5));
  if (!lostNotified || !renderer.getStats().deviceLost) throw Error("device.lost fallback hook not invoked");
  renderer.dispose();
  console.log("WEBGPU_TIER1_OK", createdPipelines);
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-e", probe_script], capture_output=True, text=True, check=False)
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
const env = {{}};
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


if __name__ == "__main__":
    unittest.main()
