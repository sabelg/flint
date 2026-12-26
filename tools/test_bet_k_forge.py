"""End-to-end verification tests for Flint Engine v5 Wave 3B (`Bet K`):
  1. Zero-npm JS syntax verification (`node --check`) for `tools/sketch_webgpu_compute.js`
     and `tools/flint_forge/forge.js`, plus zero-COOP/COEP / Art Gallery link verification.
  2. Real freestanding `src/flint/wasm/pcg_runtime.mojo` -> `.wasm` compilation
     (`--mode pcg-runtime`), `<120 KiB` size gate, deterministic Node.js execution, and
     live `tools/sketch_webgpu_compute.js` GPU buffer upload + foliage / 64K particles /
     LBS & DQS skinning compute dispatches.
  3. Real freestanding `src/flint/audio/wasm_worklet.mojo` -> `.wasm` compilation
     (`--mode audio-worklet`), `<55 KiB` size gate, and live Node.js Spatial AudioWorklet v2
     FOA rotation panning + biome/vehicle stereo PCM verification.
  4. Zero-backend `tools/flint_forge/` `#remix=` sharing, `.flrp` V4 `#ghost=` race loading,
     30-second DVR scrub + "Fork Here", and `<flint-stage>` live embed generation.
"""
from __future__ import annotations

import json
import shutil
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


class TestBetKWebGPUForgeAndWasm(unittest.TestCase):
    def test_js_syntax_zero_npm_and_art_gallery_link(self):
        node = shutil.which("node")
        self.assertIsNotNone(node, "node must be installed for Bet K verification")
        for js_path in (TOOLS / "sketch_webgpu_compute.js", TOOLS / "flint_forge" / "forge.js"):
            self.assertTrue(js_path.is_file(), f"Missing {js_path}")
            proc = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"node --check failed for {js_path}:\n{proc.stderr}")
            text = js_path.read_text(encoding="utf-8")
            self.assertNotIn("SharedArrayBuffer", text)
            self.assertNotIn("THREE.", text)

        forge_html = (TOOLS / "flint_forge" / "index.html").read_text(encoding="utf-8")
        self.assertIn("sketch_webgpu_compute.js", forge_html)
        self.assertIn("forge.js", forge_html)
        self.assertIn("btn-fork-here", forge_html)
        self.assertIn("btn-load-demo-ghost", forge_html)

        gallery_html = (ROOT / "examples" / "art_gallery" / "index.html").read_text(encoding="utf-8")
        self.assertIn("tools/flint_forge/index.html", gallery_html)

    def test_real_pcg_runtime_wasm_under_120kib_and_compute_dispatches_in_node(self):
        mojo_bin, _mojo_env = flint_cli._resolve_mojo_env(ROOT)
        node = shutil.which("node")
        self.assertIsNotNone(node, "node must be installed")
        with tempfile.TemporaryDirectory(prefix="flint-bet-k-pcg-") as tmp:
            wasm_out = Path(tmp) / "pcg_runtime.wasm"
            sketch_wasm.compile_pcg_runtime(
                mojo_bin,
                ROOT / "src" / "flint" / "wasm" / "pcg_runtime.mojo",
                wasm_out,
            )
            self.assertTrue(wasm_out.is_file())
            wasm_bytes = wasm_out.stat().st_size
            self.assertGreater(wasm_bytes, 4096)
            self.assertLess(wasm_bytes, 120 * 1024, f"pcg_runtime.wasm exceeded 120 KiB: {wasm_bytes} B")

            compute_js = (TOOLS / "sketch_webgpu_compute.js").resolve()
            probe = f"""
const fs = require("fs");
const compute = require({json.dumps(str(compute_js))});
const wasmBytes = fs.readFileSync({json.dumps(str(wasm_out))});

(async () => {{
  const pcgA = await compute.loadFlintPcgWasm(wasmBytes, {{ seed: 1337 }});
  const pcgB = await compute.loadFlintPcgWasm(wasmBytes, {{ seed: 1337 }});
  if (pcgA.paramsSize <= 0 || pcgA.paramsSize > 256) throw Error("paramsSize > 256 B: " + pcgA.paramsSize);

  const r1 = pcgA.cook({{ grid_res: 24, rock_count: 8, arch_count: 2, scatter_density: 0.7 }});
  const r2 = pcgB.cook({{ grid_res: 24, rock_count: 8, arch_count: 2, scatter_density: 0.7 }});
  if (r1.worldHash !== r2.worldHash) throw Error("Non-deterministic PCG WASM hash: " + r1.worldHash + " vs " + r2.worldHash);
  if (r1.triCount < 1000 || r1.vertexCount < 700 || r1.instanceCount < 20) {{
    throw Error("Unexpected PCG counts: " + JSON.stringify({{ tris: r1.triCount, verts: r1.vertexCount, inst: r1.instanceCount }}));
  }}
  for (let i = 0; i < r1.vertices.length; i++) {{
    if (!Number.isFinite(r1.vertices[i])) throw Error("Non-finite PCG vertex float at " + i);
  }}
  const h0 = pcgA.sampleHeight(0, 0);
  const sdfSky = pcgA.evalSdf(0, h0 + 20, 0);
  if (!Number.isFinite(h0) || !(sdfSky > 5.0)) throw Error("Bad height/SDF query: " + h0 + ", " + sdfSky);

  // Slider drag remix update changes world hash
  const rRemix = pcgA.cook({{ biome_id: 1, height_scale: 21.0, river_meander: 0.65 }});
  if (rRemix.worldHash === r1.worldHash) throw Error("Expected #remix= slider update to change worldHash");

  // Exercise WebGPU Compute Engine: live PCG upload + Foliage + 64K Particles + LBS & DQS Skinning
  let writes = 0;
  const dispatches = [];
  const fakeDevice = {{
    createShaderModule: (d) => ({{ code: d.code }}),
    createComputePipelineAsync: async (d) => ({{ label: d.label, getBindGroupLayout: () => ({{}}) }}),
    createBuffer: (d) => ({{ ...d, destroy() {{}} }}),
    createBindGroup: (d) => ({{ ...d }}),
    queue: {{ writeBuffer: () => {{ writes++; }} }},
  }};
  const fakeEncoder = {{
    beginComputePass: (d) => ({{
      setPipeline() {{}},
      setBindGroup() {{}},
      dispatchWorkgroups(wg) {{ dispatches.push({{ label: d.label, wg }}); }},
      end() {{}},
    }}),
  }};
  const eng = await compute.createFlintWebGPUComputeEngine(fakeDevice, {{ particleCount: 65536 }});
  const gpuMesh = eng.uploadPcgWorldToGpu(rRemix);
  if (gpuMesh.vertexCount !== rRemix.vertexCount || gpuMesh.uploadBytes <= 10000 || writes < 3) {{
    throw Error("Live PCG GPU upload failed");
  }}
  const fRes = eng.dispatchFoliage(fakeEncoder, {{ instanceCount: rRemix.instanceCount, time: 1.5, windStrength: 0.8 }});
  const pRes = eng.dispatchParticles64K(fakeEncoder, {{ count: 65536, dt: 1 / 60, time: 1.5, beatPulse: 0.9 }});
  const sLbs = eng.dispatchSkinning(fakeEncoder, {{ vertexCount: 1024, boneCount: 32, mode: "lbs" }});
  const sDqs = eng.dispatchSkinning(fakeEncoder, {{ vertexCount: 1024, boneCount: 32, mode: "dqs" }});
  if (pRes.workgroups !== 1024) throw Error("Expected 1024 workgroups for 64K particles, got " + pRes.workgroups);
  if (sLbs.mode !== "lbs" || sDqs.mode !== "dqs" || fRes.workgroups < 1) throw Error("Bad compute dispatch results");
  if (dispatches.length !== 4) throw Error("Expected 4 compute dispatches");
  eng.dispose();
  console.log("PCG_WASM_AND_COMPUTE_OK", wasmBytes.length, r1.worldHash, rRemix.worldHash);
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
            proc = subprocess.run([node, "-e", probe], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            self.assertIn("PCG_WASM_AND_COMPUTE_OK", proc.stdout)

    def test_real_spatial_audio_worklet_v2_wasm_under_55kib_and_node_pcm(self):
        mojo_bin, _mojo_env = flint_cli._resolve_mojo_env(ROOT)
        node = shutil.which("node")
        self.assertIsNotNone(node, "node must be installed")
        with tempfile.TemporaryDirectory(prefix="flint-bet-k-audio-") as tmp:
            wasm_out = Path(tmp) / "wasm_worklet.wasm"
            sketch_wasm.compile_audio_worklet(
                mojo_bin,
                ROOT / "src" / "flint" / "audio" / "wasm_worklet.mojo",
                wasm_out,
            )
            self.assertTrue(wasm_out.is_file())
            wasm_bytes = wasm_out.stat().st_size
            self.assertGreater(wasm_bytes, 4096)
            self.assertLess(wasm_bytes, 55 * 1024, f"wasm_worklet.wasm exceeded 55 KiB: {wasm_bytes} B")

            probe = f"""
const fs = require("fs");
const bytes = fs.readFileSync({json.dumps(str(wasm_out))});
const m = Math;
const ops = {{
  sin: m.sin, cos: m.cos, tan: m.tan, asin: m.asin, acos: m.acos, atan: m.atan, atan2: m.atan2,
  pow: m.pow, exp: m.exp, exp2: (x) => m.pow(2, x), expm1: m.expm1, log: m.log, log2: m.log2,
  log10: m.log10, log1p: m.log1p, sqrt: m.sqrt, floor: m.floor, ceil: m.ceil, fabs: m.abs,
  fmod: (a, b) => a % b, hypot: m.hypot, fmin: m.min, fmax: m.max,
  copysign: (x, y) => (y < 0 || (y === 0 && 1 / y < 0) ? -m.abs(x) : m.abs(x)),
  fma: (a, b, c) => a * b + c, trunc: m.trunc, round: m.round, rint: m.round,
}};
const env = {{}};
for (const [k, fn] of Object.entries(ops)) env[k] = env[k + "f"] = fn;

(async () => {{
  const {{ instance }} = await WebAssembly.instantiate(bytes, {{ env }});
  const ex = instance.exports;
  for (const sym of [
    "flint_audio_set_listener_quat", "flint_audio_set_biome",
    "flint_audio_set_vehicle", "flint_audio_foley_3d", "flint_audio_set_room_rt60",
  ]) {{
    if (typeof ex[sym] !== "function") throw Error("Missing AudioWorklet v2 export: " + sym);
  }}
  const engSize = ex.flint_audio_engine_size();
  const base = (Math.max(65536, Number(ex.__heap_base.value)) + 63) & ~63;
  const outL = (base + engSize + 64) & ~63;
  const outR = outL + 512;
  const needed = outR + 4096;
  if (needed > ex.memory.buffer.byteLength) {{
    ex.memory.grow(Math.ceil((needed - ex.memory.buffer.byteLength) / 65536));
  }}

  function renderSpatial(qy, qw) {{
    if (ex.flint_audio_init(base, 48000) !== 0) throw Error("init failed");
    ex.flint_audio_set_param(base, 4, 0.0); // dry reverb for clean pan check
    ex.flint_audio_set_listener_quat(base, 0.0, qy, 0.0, qw);
    if (ex.flint_audio_foley_3d(base, 1, 12.0, 1.0, -1.0, 0.0, 0.0) < 0) throw Error("foley_3d failed");
    let sumL = 0, sumR = 0;
    for (let q = 0; q < 10; q++) {{
      if (ex.flint_audio_render_128(base, outL, outR) !== 128) throw Error("render_128 failed");
      const vl = new Float32Array(ex.memory.buffer, outL, 128);
      const vr = new Float32Array(ex.memory.buffer, outR, 128);
      for (let i = 0; i < 128; i++) {{
        if (!Number.isFinite(vl[i]) || !Number.isFinite(vr[i]) || Math.abs(vl[i]) > 1.05 || Math.abs(vr[i]) > 1.05) {{
          throw Error("Non-finite or unbounded stereo PCM");
        }}
        sumL += vl[i] * vl[i];
        sumR += vr[i] * vr[i];
      }}
    }}
    return [Math.sqrt(sumL / 1280), Math.sqrt(sumR / 1280)];
  }}

  const [lFront, rFront] = renderSpatial(0.0, 1.0);
  const [lTurn, rTurn] = renderSpatial(1.0, 0.0);
  if (!(lFront > rFront * 1.4)) throw Error("Expected left FOA dominance: " + lFront + " vs " + rFront);
  if (!(rTurn > lTurn * 1.4)) throw Error("Expected right FOA dominance after 180 deg turn: " + lTurn + " vs " + rTurn);

  // Biome + Vehicle + Room RT60 channels produce finite non-silent stereo PCM
  ex.flint_audio_init(base, 48000);
  ex.flint_audio_set_biome(base, 16.0, 0.7, 0.8, 1.0, 0.0);
  ex.flint_audio_set_vehicle(base, 3800.0, 0.8, 0.55, 25.0);
  ex.flint_audio_set_room_rt60(base, 2.2, 0.3);
  let envEnergy = 0;
  for (let q = 0; q < 16; q++) {{
    ex.flint_audio_render_128(base, outL, outR);
    const vl = new Float32Array(ex.memory.buffer, outL, 128);
    const vr = new Float32Array(ex.memory.buffer, outR, 128);
    for (let i = 0; i < 128; i++) {{
      if (!Number.isFinite(vl[i]) || !Number.isFinite(vr[i])) throw Error("NaN in biome/vehicle PCM");
      envEnergy += vl[i] * vl[i] + vr[i] * vr[i];
    }}
  }}
  if (!(envEnergy > 0.05)) throw Error("Expected audible biome+vehicle stereo PCM energy");
  console.log("AUDIO_V2_WASM_NODE_OK", bytes.length, lFront.toFixed(4), rTurn.toFixed(4));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
            proc = subprocess.run([node, "-e", probe], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            self.assertIn("AUDIO_V2_WASM_NODE_OK", proc.stdout)

    def test_flint_forge_remix_ghost_dvr_and_embeds_in_node(self):
        node = shutil.which("node")
        self.assertIsNotNone(node)
        forge_js = (TOOLS / "flint_forge" / "forge.js").resolve()
        probe = f"""
const forge = require({json.dumps(str(forge_js))});
const h = forge.encodeForgeRemixHash({{ seed: 4209, biome_id: 1, height_scale: 19.5, look: "painterly_ink" }});
const dec = forge.decodeForgeRemixHash("#remix=" + h);
if (dec.seed !== 4209 || dec.biome_id !== 1 || dec.look !== "painterly_ink") {{
  throw Error("Forge #remix= round-trip failed: " + JSON.stringify(dec));
}}
const gh = forge.encodeSampleGhostHash(4209);
const ghost = forge.decodeFlrpGhostHash("#ghost=" + gh);
if (ghost.version !== 4 || ghost.tracks.length !== 2 || ghost.tracks[0].samples.length !== 24) {{
  throw Error("Forge #ghost= V4 decode failed");
}}
const pose = forge.sampleGhostAt(ghost.tracks[0], 0.75);
if (!Number.isFinite(pose.x) || !Number.isFinite(pose.yaw)) throw Error("Bad ghost sample");

const dvr = forge.createDvrCinemaController({{ tickHz: 20, windowSec: 30, initialTick: 600 }});
const stRew = dvr.rewind(12.5);
if (stRew.isLive || stRew.cursorTick !== 350) throw Error("Bad DVR rewind: " + JSON.stringify(stRew));
const forked = dvr.forkHere(dec);
if (forked.tick !== 350 || !forked.remixHash.startsWith("#remix=")) throw Error("Bad Fork Here output");
const snippet = forge.buildFlintStageEmbedSnippet(forge.FORGE_CATALOG[0], h, gh);
if (!snippet.includes("<flint-stage") || !snippet.includes('backend="webgpu"')) throw Error("Bad embed snippet");
const prev = forge.cookPreviewTerrain(dec);
if (prev.triCount < 200) throw Error("Bad preview terrain");
console.log("FORGE_NODE_OK", h);
"""
        proc = subprocess.run([node, "-e", probe], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("FORGE_NODE_OK", proc.stdout)

        # Cross-verify Python `sketch_hosted.decode_remix_hash` decodes the exact hash emitted by Forge JS!
        emitted_hash = proc.stdout.strip().split()[-1]
        py_dec = sketch_hosted.decode_remix_hash("#remix=" + emitted_hash)
        self.assertEqual(py_dec["seed"], 4209)
        self.assertEqual(py_dec["biome_id"], 1)
        self.assertEqual(py_dec["look"], "painterly_ink")


if __name__ == "__main__":
    unittest.main()
